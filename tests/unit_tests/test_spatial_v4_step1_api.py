"""Spatial V4 public API and strict compiled-mesh boundary (implementation step 1)."""

import unittest

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import spatial as public_spatial
from neuromta.system.software.implementation._common import MeshRoundRobinScheduler
from neuromta.system.software.implementation.spatial import (
    SpatialCompiler, SpatialPolicy, SpatialRuntime, SpatialScheduler, SpatialWeights,
)
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR
from neuromta.system.software.utils.scheduler import (
    MeshReadyKernelInfo, MeshSchedulingContext, MeshSchedulingDomain,
)


class SpatialV4Step1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        cls.device_desc = MeshDeviceDescriptor(cls.device)
        cls.mesh = cls.device.get_ccg_tile_mesh()
        cls.domain = MeshSchedulingDomain(
            "device", cls.mesh,
            tuple(cls.device.global_context.config.dma_tile_ids))

    def compile_one(self, *, sizing_policy="largest_useful", manual=None, target=True):
        source = MeshTensorDescriptor((96, 96), (32, 32), torch.bfloat16)
        output = MeshTensorDescriptor((96, 96), (32, 32), torch.bfloat16)
        compiler = SpatialCompiler(sizing_policy=sizing_policy,
                                   manual_ccg_tile_mesh=manual)
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, output))
        workload = compiler.compile(self.device_desc if target else None)
        return workload, workload.get_kernel_stats("kernel.0")

    def test_public_selector_and_policy_validation(self):
        self.assertIs(public_spatial.SpatialCompiler, SpatialCompiler)
        self.assertIs(public_spatial.SpatialScheduler, SpatialScheduler)
        self.assertIs(public_spatial.SpatialRuntime, SpatialRuntime)
        self.assertIs(public_spatial.SpatialPolicy, SpatialPolicy)
        self.assertIs(public_spatial.SpatialWeights, SpatialWeights)
        self.assertEqual(SpatialPolicy().max_ready_kernels, 16)
        for kwargs in ({"max_ready_kernels": 0}, {"max_ready_kernels": True}):
            with self.assertRaises(ValueError):
                SpatialPolicy(**kwargs)
        self.assertEqual(SpatialWeights().noc, 1)
        self.assertEqual(SpatialWeights(noc=0).noc, 0)
        with self.assertRaises(TypeError):
            SpatialWeights(core=0.5)
        for invalid in (-1, float("inf"), float("nan"), True):
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                SpatialWeights(noc=invalid)
        with self.assertRaises(TypeError):
            SpatialPolicy(weights=(0.3, 0.3, 0.4))

    def test_candidate_window_and_existing_policy_order(self):
        ordering = MeshRoundRobinScheduler(candidate_window=3)
        scheduler = SpatialScheduler(
            policy=ordering, candidate_window=3,
            spatial_policy=SpatialPolicy(), resize_for_ready_kernels=False)
        self.assertTrue(scheduler._use_joint_planning())
        self.assertFalse(scheduler._allow_compiled_core_fallback())
        self.assertEqual(scheduler.candidate_window, 3)
        self.assertEqual(scheduler.spatial_policy.max_ready_kernels, 3)
        self.assertFalse(hasattr(scheduler.spatial_policy, "anchors_per_shape"))
        with self.assertRaises(TypeError):
            SpatialWeights(dma=0.5)
        context = MeshSchedulingContext(
            cycle=0, running_kernel_ids=(),
            ready_kernels=(
                MeshReadyKernelInfo("a/0/kernel.0", "a", 0, 0, 0, 0, 0),
                MeshReadyKernelInfo("b/0/kernel.0", "b", 0, 0, 0, 0, 1),
            ))
        self.assertEqual(scheduler.order_ready(context), ordering.order_ready(context))
        runtime = SpatialRuntime(self.device, scheduler=ordering)
        self.assertIsInstance(runtime.kernel_materializer.scheduler,
                              SpatialScheduler)
        self.assertIs(runtime.kernel_materializer.scheduler.policy, ordering)

    def test_offline_size_selection_and_manual_override(self):
        _, baseline = self.compile_one()
        _, knee = self.compile_one(sizing_policy="efficiency_knee")
        self.assertEqual(baseline.fixed_core_count, 9)
        self.assertEqual(knee.fixed_core_count, 5)
        self.assertEqual(np.prod(knee.preferred_ccg_mesh_shape), knee.fixed_core_count)
        self.assertFalse(hasattr(knee, "legal_reshapes"))
        manual = self.mesh[:2, :4]
        _, manual_knee = self.compile_one(
            sizing_policy="efficiency_knee", manual=manual)
        self.assertEqual(manual_knee.fixed_core_count, 8)
        np.testing.assert_array_equal(manual_knee.ccg_tile_mesh, manual)
        self.assertIsNone(self.compile_one(target=False)[1].fixed_core_count)

    def test_sizing_uses_final_fused_kernel(self):
        source = MeshTensorDescriptor((64, 64), (16, 16), torch.bfloat16)
        weight = MeshTensorDescriptor((64, 64), (16, 16), torch.bfloat16)
        intermediate = MeshTensorDescriptor((64, 64), (16, 16), torch.bfloat16)
        output = MeshTensorDescriptor((64, 64), (16, 16), torch.bfloat16)
        compiler = SpatialCompiler(sizing_policy="efficiency_knee")
        compiler.add_kernel(MESH_KERNEL_LINEAR(source, weight, intermediate))
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(intermediate, output))
        workload = compiler.compile(self.device_desc)
        self.assertEqual(len(workload.kernel_stats_map), 1)
        stats = workload.get_kernel_stats("kernel.0")
        self.assertEqual(len(stats.kernel_desc.fused_operations), 1)
        self.assertEqual(stats.fixed_core_count, 8)

    def test_structural_errors_and_transient_occupancy(self):
        scheduler = SpatialScheduler(resize_for_ready_kernels=False)
        _, stats = self.compile_one()
        self.assertEqual(scheduler._compiled_shape_choices(stats, self.domain),
                         ((3, 3),))
        small = MeshSchedulingDomain(
            "small", self.mesh[:2, :2], self.domain.dma_ids)
        # Domain fit is checked by live placement, where smaller fallback is allowed.
        self.assertTrue(scheduler._compiled_shape_choices(stats, small))
        # Occupancy affects placement, not the compiled set of legal shapes.
        runtime = SpatialRuntime(self.device, scheduler=scheduler)
        for core_id in runtime._device_rt_context.ccg_kernel_vacancy:
            runtime._device_rt_context.ccg_kernel_vacancy[core_id] = False
        self.assertEqual(len(scheduler._compiled_shape_choices(stats, self.domain)), 1)
        stats.place(self.mesh[:2, :2])
        with self.assertRaisesRegex(ValueError, "Manual CCG placement"):
            scheduler._compiled_shape_choices(stats, self.domain)
        untargeted = self.compile_one(target=False)[1]
        with self.assertRaisesRegex(ValueError, "device-targeted"):
            scheduler._compiled_shape_choices(untargeted, self.domain)

    def test_invalid_preferred_rejected_atomically(self):
        scheduler = SpatialScheduler()
        _, stats = self.compile_one()
        original = stats.compiled_plan
        with self.assertRaisesRegex(ValueError, "integer"):
            stats.configure_mapping((3.5, 2))
        self.assertIs(stats.compiled_plan, original)
        self.assertTrue(scheduler._compiled_shape_choices(stats, self.domain))

    def test_valid_ready_work_dispatches_with_joint_schedule(self):
        workload, _ = self.compile_one()
        runtime = SpatialRuntime(self.device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        self.assertFalse(runtime.kernel_materializer.scheduler.ledger.active_kernels)


if __name__ == "__main__":
    unittest.main()
