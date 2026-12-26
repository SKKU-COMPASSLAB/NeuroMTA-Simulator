"""Bounded, read-only ordered-subset generation for Spatial V4."""

from compiler_test_utils import bind_kernel_builder

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext,
)
from neuromta.system.software.implementation import spatial_utils
from neuromta.system.software.implementation.spatial import (
    SpatialCompiler, SpatialPolicy, SpatialScheduler,
)
from neuromta.system.software.implementation.spatial_utils import (
    generate_spatial_schedule,
)
from neuromta.system.software.utils.descriptor import (
    MeshDeviceDescriptor, MeshTensorDescriptor,
)
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


class SpatialV4Step5GenerationTest(unittest.TestCase):
    def setUp(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        self.context = MeshAcceleratorRuntimeContext(device)
        self.scheduler = SpatialScheduler()
        self.scheduler.bind_runtime_context(self.context)
        self.materializer = bind_kernel_builder(self.scheduler, self.context)
        self.domain = MeshSchedulingDomain(
            "device", device.get_ccg_tile_mesh(),
            tuple(self.context.dma_tile_ids))
        self.descriptor = MeshDeviceDescriptor(device)

    def action(self, index, *, manual=None):
        source = MeshTensorDescriptor((4, 8), (4, 4), torch.bfloat16)
        target = MeshTensorDescriptor((4, 8), (4, 4), torch.bfloat16)
        compiler = SpatialCompiler(manual_ccg_tile_mesh=manual)
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source.to_device_memory(),
                                                    target))
        workload = compiler.compile(self.descriptor)
        action = SimpleNamespace(kernel_id="kernel.0")
        state = SimpleNamespace(workload_id=f"workload.{index}", cursor=0,
                                compiled_workload=workload)
        return action, state, self.domain, None

    def generate(self, actions, policy=None):
        policy = policy or self.scheduler.spatial_policy
        return generate_spatial_schedule(
            tuple(actions), actions, self.context, {}, self.scheduler.ledger,
            policy, scheduler=self.scheduler)

    def test_maps_two_kernels_without_mutating_live_state(self):
        actions = {f"e{i}": self.action(i) for i in range(2)}
        local_before = {key: list(value) for key, value in
                        self.context.local_cache_vacancy.items()}
        device_before = {key: list(value) for key, value in
                         self.context.device_memory_vacancy.items()}
        base = self.scheduler.ledger.state.copy()
        observed = []
        original_screen = spatial_utils.select_spatial_mesh

        def capture(working, stats, domain, **kwargs):
            observed.append((working.B.copy(), working.U.copy(),
                             working.N.copy()))
            return original_screen(working, stats, domain, **kwargs)

        with patch.object(spatial_utils, "select_spatial_mesh", side_effect=capture):
            plan = self.generate(actions)
        self.assertEqual(tuple(key for key, _ in plan), ("e0", "e1"))
        first, second = (candidate for _, candidate in plan)
        self.assertEqual(first.mesh.size, actions["e0"][1].compiled_workload
                         .get_kernel_stats("kernel.0").fixed_core_count)
        self.assertEqual(second.mesh.size, actions["e1"][1].compiled_workload
                         .get_kernel_stats("kernel.0").fixed_core_count)
        self.assertFalse(set(first.mesh.flat) & set(second.mesh.flat))
        self.assertGreater(first.contribution.noc_bytes.sum(), 0)
        trial = base.copy()
        trial.add_provisional(first.contribution)
        np.testing.assert_array_equal(observed[0][0], base.B)
        np.testing.assert_allclose(observed[1][1], trial.U)
        np.testing.assert_allclose(observed[1][2], trial.N)
        np.testing.assert_array_equal(self.scheduler.ledger.state.B, base.B)
        np.testing.assert_allclose(self.scheduler.ledger.state.U, base.U)
        self.assertFalse(self.scheduler.ledger.active_kernels)
        self.assertTrue(all(self.context.ccg_kernel_vacancy.values()))
        self.assertEqual(self.context.local_cache_vacancy, local_before)
        self.assertEqual(self.context.device_memory_vacancy, device_before)
        for _, state, _, _ in actions.values():
            self.assertFalse(state.compiled_workload
                             .get_kernel_stats("kernel.0").is_placed)

    def test_bypasses_blocked_kernel_without_changing_ready_order(self):
        first_mesh = self.domain.ccg_tile_mesh[:1, :2]
        later_mesh = self.domain.ccg_tile_mesh[:1, 3:5]
        actions = {
            "first": self.action(0, manual=first_mesh),
            "blocked": self.action(1, manual=first_mesh),
            "later": self.action(2, manual=later_mesh),
        }
        plan = self.generate(actions)
        self.assertEqual(tuple(key for key, _ in plan), ("first", "later"))
        self.assertEqual(self.scheduler.decision_metadata['resizing']['blocked']['status'], 'blocked_ownership')
        self.assertEqual(len(self.generate(actions,
                         SpatialPolicy(max_ready_kernels=1))), 1)
        # The later kernel itself is feasible when it is at the head.
        self.assertEqual(len(self.generate({"later": actions["later"]})), 1)

    def test_tensor_memory_failure_does_not_probe_other_positions(self):
        actions = {"head": self.action(0), "later": self.action(1)}
        with patch.object(spatial_utils, "plan_candidate_tensors", return_value=None) as tensors, \
             patch.object(self.scheduler, "_build_kernel", wraps=self.scheduler._build_kernel) as builder:
            self.assertEqual(self.generate(actions), ())
        # Failure does not retry the same kernel, but the next kernel is inspected.
        self.assertEqual(tensors.call_count, 2)
        builder.assert_not_called()

    def test_geometry_admission_does_not_build_or_scan_kernels(self):
        actions = {f"e{i}": self.action(i) for i in range(4)}
        with patch.object(self.scheduler, "_build_kernel", wraps=self.scheduler._build_kernel) as builder, \
             patch.object(spatial_utils, "_collect_stage_bytes", wraps=spatial_utils._collect_stage_bytes) as scan, \
             patch.object(self.scheduler, "_ready_kernel_mappings", wraps=self.scheduler._ready_kernel_mappings) as resize:
            plan = self.generate(actions)
        self.assertEqual(len(plan), 4)
        builder.assert_not_called()
        scan.assert_not_called()
        resize.assert_called_once()

    def test_invalid_estimator_metadata_is_not_treated_as_memory_shortage(self):
        with patch.object(spatial_utils, "estimate_spatial_traffic", side_effect=ValueError("invalid metadata")):
            with self.assertRaisesRegex(ValueError, "invalid metadata"):
                self.generate({"head": self.action(0)})


if __name__ == "__main__":
    unittest.main()
