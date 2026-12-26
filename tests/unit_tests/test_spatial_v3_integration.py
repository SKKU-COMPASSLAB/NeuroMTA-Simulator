"""Runtime adapter and whole-prefix commit checks for V3 STEP 7."""

import unittest
from unittest.mock import patch

import torch
import numpy as np

from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig,
)
from neuromta.system.software.implementation.spatial_v3 import (
    SpatialCompiler, SpatialRuntime, SpatialScheduler,
)
from neuromta.system.software.implementation.spatial_v3.spatial_utils import (
    ActiveResourceScope, SpatialAdmissionPolicy, SpatialResourceSpec,
)
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor, MeshDeviceDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
from neuromta.system.software.utils.scheduler import MeshDeviceScheduler


def _workload(device):
    source = MeshTensorDescriptor((1, 64), (1, 32), torch.bfloat16)
    target = MeshTensorDescriptor((1, 64), (1, 32), torch.bfloat16)
    compiler = SpatialCompiler()
    compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(
        source, target, ops_per_element=1))
    return compiler.compile(MeshDeviceDescriptor(device))


def _scheduler():
    return SpatialScheduler(admission_policy=SpatialAdmissionPolicy(
        lambda_pressure=0, mu_movement=0,
        window_cap=2, seed_probe_budget=0))


class SpatialV3IntegrationTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(
            **MeshAcceleratorConfig.medium()).initialize()

    def test_runtime_dispatches_complete_prefix_and_retires_on_completion(self):
        scheduler = _scheduler()
        observed = []
        scheduler.decision_hook = lambda context, rows: observed.extend(rows)
        runtime = SpatialRuntime(self.device, scheduler=scheduler)
        runtime.submit(_workload(self.device), workload_id="a")
        runtime.submit(_workload(self.device), workload_id="b")

        self.assertEqual(runtime.run(collect_jobs=False), 2)
        self.assertEqual(len(runtime.decision_log), 1)
        self.assertEqual(len(runtime.decision_log[0]["kernels"]), 2)
        self.assertIn("score", runtime.decision_log[0])
        self.assertNotIn("benefit", runtime.decision_log[0])
        self.assertEqual(len(scheduler.completion_profile), 2)
        self.assertFalse(scheduler._active_scopes)
        self.assertTrue(any(row["reason"] == "selected" for row in observed))
        self.assertFalse(any(
            "predicted" in key or "makespan" in key
            for row in observed for key in row))

    def test_write_accept_tail_waits_for_observed_retirement(self):
        scheduler = _scheduler()
        runtime = SpatialRuntime(self.device, scheduler=scheduler)
        spec = SpatialResourceSpec.from_runtime(runtime._device_rt_context)
        execution_id = "a/1/kernel.0"
        service = spec.dma_service_ids[0]
        dma = np.zeros(len(spec.dma_service_ids))
        dma[0] = 128
        scheduler._active_scopes[execution_id] = ActiveResourceScope.from_dispatch(
            execution_id, [[int(spec.ccg_tile_ids[0])]], 64,
            np.zeros(spec.noc_valid_links.shape), dma,
            reference_work_per_second=64)
        scheduler._active_by_kernel[("a", "kernel.0")] = execution_id
        scheduler._dispatch_cycles[execution_id] = 0
        scheduler._write_demands[execution_id] = ((service,), dma.copy())
        runtime._device_rt_context.ccg_kernel_vacancy[spec.ccg_tile_ids[0]] = True
        memory = self.device.mem_context
        memory._simulator._instance_request_completions[service] = [20]

        scheduler.on_complete("a", "kernel.0", 5)
        self.assertFalse(scheduler._active_scopes[execution_id].compute_reserved)
        self.assertEqual(scheduler._transfer_retirement_cycles[execution_id], 20)
        scheduled, suspended = scheduler.schedule_actions(
            runtime._device_rt_context, [], running_kernel_ids=())
        self.assertEqual((scheduled, suspended), ([], []))
        self.assertIn(execution_id, scheduler._active_scopes)

    def test_second_commit_failure_restores_all_placements(self):
        scheduler = _scheduler()
        runtime = SpatialRuntime(self.device, scheduler=scheduler)
        for workload_id in ("a", "b"):
            runtime.submit(_workload(self.device), workload_id=workload_id)
            runtime.warmup(workload_id)
        domain = runtime._device_domain
        actions = []
        for state in runtime.workloads:
            actions.append((state.issue_current_actions()[-1], state, domain))
        context = runtime._device_rt_context
        ccg_before = dict(context.ccg_kernel_vacancy)
        local_before = {key: list(value) for key, value in
                        context.local_cache_vacancy.items()}
        device_before = {key: list(value) for key, value in
                         context.device_memory_vacancy.items()}
        tensors_before = {
            stats: (stats.is_placed, (stats.tile_placement.copy() if stats.is_placed else None))
            for state in runtime.workloads
            for stats in state.compiled_workload.tensor_stats_map.values()}
        original = MeshDeviceScheduler._commit_kernel_plan
        calls = 0

        def fail_second(*args):
            nonlocal calls
            calls += 1
            return original(*args) if calls == 1 else False

        with patch.object(MeshDeviceScheduler, "_commit_kernel_plan",
                          side_effect=fail_second):
            scheduled, suspended = scheduler.schedule_actions(
                context, actions, runtime._persistent_state_placements)

        self.assertEqual(calls, 2)
        self.assertEqual(scheduled, [])
        self.assertEqual(len(suspended), 2)
        self.assertEqual(context.ccg_kernel_vacancy, ccg_before)
        self.assertEqual(context.local_cache_vacancy, local_before)
        self.assertEqual(context.device_memory_vacancy, device_before)
        self.assertFalse(runtime._persistent_state_placements)
        self.assertFalse(scheduler._active_scopes)
        for state in runtime.workloads:
            for stats in state.compiled_workload.kernel_stats_map.values():
                self.assertFalse(stats.is_placed)
        for stats, (was_placed, placement) in tensors_before.items():
            self.assertEqual(stats.is_placed, was_placed)
            self.assertEqual(stats.tile_placement, placement)

        scheduled, _ = scheduler.schedule_actions(
            context, actions, runtime._persistent_state_placements)
        self.assertEqual(len(scheduled), 2)
        self.assertEqual(len(scheduler._active_scopes), 2)
        owned_before = {key: tuple(scope.mesh.flat) for key, scope in
                        scheduler._active_scopes.items()}
        scheduler.schedule_actions(
            context, [], runtime._persistent_state_placements,
            running_kernel_ids=tuple(owned_before))
        self.assertEqual(
            {key: tuple(scope.mesh.flat) for key, scope in
             scheduler._active_scopes.items()}, owned_before)


if __name__ == "__main__":
    unittest.main()
