"""Atomic Spatial V4 commitment and real HostJob ledger lifecycle."""

from compiler_test_utils import bind_kernel_builder

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext,
)
from neuromta.system.software.implementation._common import MeshRoundRobinScheduler
from neuromta.system.software.implementation.spatial import (
    SpatialCompiler, SpatialRuntime, SpatialScheduler,
)
from neuromta.system.software.implementation.spatial_utils import (
    commit_spatial_plan, generate_spatial_schedule,
)
from neuromta.system.software.utils.descriptor import (
    MeshDeviceDescriptor, MeshTensorDescriptor,
)
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


class SpatialV4Step6CommitTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        self.context = MeshAcceleratorRuntimeContext(self.device)
        self.scheduler = SpatialScheduler()
        self.scheduler.bind_runtime_context(self.context)
        self.materializer = bind_kernel_builder(self.scheduler, self.context)
        self.domain = MeshSchedulingDomain(
            "device", self.device.get_ccg_tile_mesh(),
            tuple(self.context.dma_tile_ids))

    def workload(self, *, manual=None):
        source = MeshTensorDescriptor((4, 8), (4, 4), torch.bfloat16)
        target = MeshTensorDescriptor((4, 8), (4, 4), torch.bfloat16)
        compiler = SpatialCompiler(manual_ccg_tile_mesh=manual)
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source.to_device_memory(),
                                                    target))
        return compiler.compile(MeshDeviceDescriptor(self.device))

    def provisional(self, count=2):
        actions = {}
        for index in range(count):
            actions[f"e{index}"] = (
                SimpleNamespace(kernel_id="kernel.0"),
                SimpleNamespace(workload_id=f"w{index}", cursor=0,
                                compiled_workload=self.workload()),
                self.domain, None)
        plan = generate_spatial_schedule(
            tuple(actions), actions, self.context, {}, self.scheduler.ledger,
            self.scheduler.spatial_policy, scheduler=self.scheduler)
        self.assertEqual(len(plan), count)
        return actions, plan

    def test_commit_rolls_back_entire_prefix_on_second_reservation_failure(self):
        actions, plan = self.provisional()
        before_ccg = dict(self.context.ccg_kernel_vacancy)
        before_local = {key: list(value) for key, value in
                        self.context.local_cache_vacancy.items()}
        before_device = {key: list(value) for key, value in
                         self.context.device_memory_vacancy.items()}
        original = self.scheduler._commit_kernel_plan
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            return False if calls == 2 else original(*args, **kwargs)

        persistent = {}
        with patch.object(self.scheduler, "_commit_kernel_plan",
                          side_effect=fail_second):
            self.assertFalse(commit_spatial_plan(
                plan, actions, self.context, persistent, self.scheduler))
        self.assertEqual(calls, 2)
        self.assertEqual(self.context.ccg_kernel_vacancy, before_ccg)
        self.assertEqual(self.context.local_cache_vacancy, before_local)
        self.assertEqual(self.context.device_memory_vacancy, before_device)
        self.assertEqual(persistent, {})
        self.assertFalse(self.scheduler._prepared_kernels)
        self.assertFalse(self.scheduler._kernel_prefetch_plans)
        for _, state, _, _ in actions.values():
            self.assertFalse(state.compiled_workload
                             .get_kernel_stats("kernel.0").is_placed)
            self.assertTrue(all(not stats.is_placed for stats in
                                state.compiled_workload.tensor_stats_map.values()))
        self.assertFalse(self.scheduler.ledger.active_kernels)

        self.assertTrue(commit_spatial_plan(
            plan, actions, self.context, persistent, self.scheduler))
        for _, candidate in plan:
            self.assertTrue(all(not self.context.ccg_kernel_vacancy[int(core)]
                                for core in candidate.mesh.flat))
        self.assertFalse(self.scheduler.ledger.active_kernels)

    def test_commit_rejects_a_tensor_moved_after_candidate_mapping(self):
        actions, plan = self.provisional(count=1)
        stats, expected = plan[0][1].tensor_plan.tensor_placements[0]
        moved = expected.copy()
        # A new complete descriptor at another address invalidates the trial.
        moved.base_offset += moved.page_stride_bytes
        stats.place(moved)
        before_ccg = dict(self.context.ccg_kernel_vacancy)
        with self.assertRaisesRegex(ValueError, "moved before commit"):
            commit_spatial_plan(plan, actions, self.context, {}, self.scheduler)
        self.assertEqual(self.context.ccg_kernel_vacancy, before_ccg)
        self.assertTrue(stats.is_placed)
        self.assertEqual(stats.tile_placement, moved)

    def test_two_hostjobs_dispatch_and_retire_their_own_contributions(self):
        scheduler = SpatialScheduler()
        runtime = SpatialRuntime(self.device, scheduler=scheduler)
        runtime.submit(self.workload(), workload_id="w0")
        runtime.submit(self.workload(), workload_id="w1")
        active_at_dispatch = []
        original = scheduler.on_kernel_dispatched

        def record(*args):
            original(*args)
            active_at_dispatch.append(len(scheduler.ledger.active_kernels))

        with patch.object(scheduler, "on_kernel_dispatched", side_effect=record):
            self.assertEqual(runtime.run(collect_jobs=False), 2)
        self.assertEqual(active_at_dispatch, [1, 2])
        self.assertEqual(len(runtime.decision_log[0]["kernels"]), 2)
        self.assertFalse(scheduler.ledger.active_kernels)
        self.assertFalse(scheduler._pending_contributions)
        self.assertFalse(scheduler._active_by_kernel)
        self.assertTrue(all(runtime._device_rt_context.ccg_kernel_vacancy.values()))

    def test_pre_reserved_persistent_tensor_survives_kernel_retirement(self):
        runtime = SpatialRuntime(self.device)
        source = (MeshTensorDescriptor((4, 8), (4, 4), torch.bfloat16)
                  .to_device_memory().as_persistent("state"))
        target = MeshTensorDescriptor((4, 8), (4, 4), torch.bfloat16)
        compiler = SpatialCompiler()
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, target))
        owner = runtime.reserve_state(source)["state"]
        runtime.submit(compiler.compile(MeshDeviceDescriptor(self.device)))
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        self.assertIs(runtime.persistent_state_placements["state"], owner)
        self.assertTrue(owner.is_placed)
        self.assertEqual(runtime.deallocate_state("state"), 1)

    def test_skipped_kernel_remains_pending_after_nonprefix_dispatch(self):
        scheduler = SpatialScheduler()
        runtime = SpatialRuntime(self.device, scheduler=scheduler)
        first_mesh = self.domain.ccg_tile_mesh[:1, :2]
        later_mesh = self.domain.ccg_tile_mesh[:1, 3:5]
        runtime.submit(self.workload(manual=first_mesh), workload_id="w0")
        runtime.submit(self.workload(manual=first_mesh), workload_id="w1")
        runtime.submit(self.workload(manual=later_mesh), workload_id="w2")
        self.assertEqual(runtime.run(collect_jobs=False), 3)
        self.assertEqual(tuple(kernel.split("/")[0] for kernel in
                               runtime.decision_log[0]["kernels"]), ("w0", "w2"))
        self.assertEqual({kernel.split("/")[0] for decision in
                          runtime.decision_log[1:] for kernel in
                          decision["kernels"]}, {"w1"})
        self.assertFalse(scheduler.ledger.active_kernels)

    def test_materialization_failure_restores_policy_and_all_reservations(self):
        policy = MeshRoundRobinScheduler()
        scheduler = SpatialScheduler(policy=policy)
        runtime = SpatialRuntime(self.device, scheduler=scheduler)
        first = self.workload()
        second = self.workload()
        runtime.submit(first, workload_id="w0")
        runtime.submit(second, workload_id="w1")
        materializer = runtime.kernel_materializer
        original = materializer.run_kernel
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected second HostJob failure")
            return original(*args, **kwargs)

        with patch.object(materializer, "run_kernel", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError,
                                        "injected second HostJob failure"):
                runtime.run(collect_jobs=False)
        self.assertEqual(policy._workload_queue, [])
        self.assertFalse(scheduler._pending_contributions)
        self.assertFalse(scheduler._prepared_kernels)
        self.assertFalse(scheduler._kernel_prefetch_plans)
        self.assertFalse(scheduler.ledger.active_kernels)
        self.assertTrue(all(runtime._device_rt_context.ccg_kernel_vacancy.values()))
        for workload in (first, second):
            self.assertFalse(workload.get_kernel_stats("kernel.0").is_placed)
            self.assertTrue(all(not stats.is_placed for stats in
                                workload.tensor_stats_map.values()))
        # The actions remain pending and a later scheduling attempt succeeds.
        self.assertEqual(runtime.run(collect_jobs=False), 2)
        self.assertFalse(scheduler._pending_contributions)


if __name__ == "__main__":
    unittest.main()
