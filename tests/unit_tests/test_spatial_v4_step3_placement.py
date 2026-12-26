"""Compiled mesh placement and structural fallback contracts for STEP 3."""

import unittest

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import MeshDeviceRuntimeContext, mesh_relu, mesh_tensor
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime, SequentialScheduler
from neuromta.system.software.implementation.preemptive import PreemptiveRuntime
from neuromta.system.software.implementation.virtual import VirtualRuntime
from neuromta.system.software.implementation.spatial_v1.spatial import SpatialScheduler as LegacySpatialScheduler
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_MEMCOPY
from neuromta.system.software.utils.scheduler import MeshKernelAIStats, MeshSchedulingDomain


class StrictCompiledScheduler(SequentialScheduler):
    """Exercise the strict V4 hook before the V4 scheduler is introduced."""

    def _allow_compiled_core_fallback(self):
        return False


class CompiledPlacementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        cls.device_desc = MeshDeviceDescriptor(cls.device)
        cls.mesh = cls.device.get_ccg_tile_mesh()
        cls.full_domain = MeshSchedulingDomain(
            "device", cls.mesh, tuple(cls.device.global_context.config.dma_tile_ids))
        cls.small_domain = MeshSchedulingDomain(
            "small", cls.mesh[:2, :2], tuple(cls.device.global_context.config.dma_tile_ids))

    def workload(self, *, manual=None, memcopy=False):
        source = MeshTensorDescriptor((96, 96), (32, 32), torch.bfloat16)
        destination = MeshTensorDescriptor((96, 96), (32, 32), torch.bfloat16)
        compiler = SequentialCompiler(manual_ccg_tile_mesh=manual)
        compiler.add_kernel(MESH_KERNEL_MEMCOPY(source, destination) if memcopy
                            else MESH_KERNEL_ELEMENTWISE(source, destination))
        workload = compiler.compile(self.device_desc)
        return workload, workload.get_kernel_stats("kernel.0")

    def test_preferred_shape_first_and_legacy_dynamic_search(self):
        workload, stats = self.workload()
        self.assertEqual(stats.fixed_core_count, 8)
        self.assertEqual(stats.preferred_ccg_mesh_shape, (2, 4))
        runtime = SequentialRuntime(self.device)
        plans = runtime.kernel_materializer.scheduler._get_singleton_plans(
            runtime._device_rt_context, workload, stats, {}, self.full_domain)
        self.assertTrue(plans)
        self.assertEqual(plans[0][0].ccg_tile_mesh.shape, (2, 4))
        self.assertTrue(all(plan.ccg_tile_mesh.size == 8 for plan, _ in plans))
        self.assertEqual(stats.fixed_core_count, 8)
        self.assertFalse(stats.is_placed)

        legacy = LegacySpatialScheduler()
        legacy_plans = legacy._get_shape_plans(
            runtime._device_rt_context, workload, stats, {}, self.full_domain)
        self.assertTrue(any(plan.ccg_tile_mesh.size < 8 for plan, _ in legacy_plans))

    def test_equal_area_reshape_when_preferred_shape_is_occupied(self):
        workload, stats = self.workload()
        runtime = SequentialRuntime(self.device)
        context = runtime._device_rt_context
        free = set(self.mesh[:, :2].flat)
        for ccg_id in context.ccg_kernel_vacancy:
            context.ccg_kernel_vacancy[ccg_id] = ccg_id in free
        plans = runtime.kernel_materializer.scheduler._get_shape_plans(
            context, workload, stats, {}, self.full_domain)
        self.assertEqual([plan.ccg_tile_mesh.shape for plan, _ in plans], [(4, 2)])
        self.assertTrue(runtime.kernel_materializer.scheduler._place_kernel(
            context, workload, stats, {}, self.full_domain))
        self.assertEqual(stats.ccg_tile_mesh.shape, (4, 2))
        self.assertEqual(stats.fixed_core_count, 8)

    def test_transient_occupancy_never_shrinks_the_mapping(self):
        workload, stats = self.workload()
        runtime = SequentialRuntime(self.device)
        context = runtime._device_rt_context
        free = set(self.mesh[:2, :2].flat)
        for ccg_id in context.ccg_kernel_vacancy:
            context.ccg_kernel_vacancy[ccg_id] = ccg_id in free
        self.assertEqual(runtime.kernel_materializer.scheduler._get_shape_plans(
            context, workload, stats, {}, self.full_domain), [])
        self.assertFalse(runtime.kernel_materializer.scheduler._place_kernel(
            context, workload, stats, {}, self.full_domain))
        self.assertEqual(stats.fixed_core_count, 8)
        self.assertFalse(stats.is_placed)

    def test_smaller_domain_allows_fallback_but_strict_v4_queues(self):
        workload, stats = self.workload()
        runtime = SequentialRuntime(self.device)
        context = runtime._device_rt_context
        plans = runtime.kernel_materializer.scheduler._get_shape_plans(
            context, workload, stats, {}, self.small_domain)
        self.assertEqual([plan.ccg_tile_mesh.shape for plan, _ in plans], [(2, 2)])
        self.assertTrue(runtime.kernel_materializer.scheduler._place_kernel(
            context, workload, stats, {}, self.small_domain))
        self.assertEqual(stats.ccg_tile_mesh.shape, (2, 2))
        self.assertEqual(stats.fixed_core_count, 8)

        other_workload, other_stats = self.workload()
        strict = StrictCompiledScheduler()
        self.assertEqual(strict._get_shape_plans(
            context, other_workload, other_stats, {}, self.small_domain), [])

    def test_manual_placement_and_commit_validation(self):
        manual = self.mesh[:2, :4]
        workload, stats = self.workload(manual=manual)
        runtime = SequentialRuntime(self.device)
        context = runtime._device_rt_context
        plans = runtime.kernel_materializer.scheduler._get_shape_plans(
            context, workload, stats, {}, self.full_domain)
        self.assertEqual(len(plans), 1)
        np.testing.assert_array_equal(plans[0][0].ccg_tile_mesh, manual)
        self.assertTrue(runtime.kernel_materializer.scheduler._place_kernel(
            context, workload, stats, {}, self.full_domain))
        np.testing.assert_array_equal(stats.ccg_tile_mesh, manual)
        stats.unplace()
        self.assertEqual(stats.fixed_core_count, 8)

        other_workload, other_stats = self.workload()
        invalid = MeshKernelAIStats(1.0, self.mesh[:2, :2], (), (), ())
        before = dict(context.ccg_kernel_vacancy)
        with self.assertRaisesRegex(ValueError, "compiled shape/count"):
            runtime.kernel_materializer.scheduler._commit_kernel_plan(
                context, other_stats, invalid, {}, domain=self.full_domain,
                allowed_shapes=runtime.kernel_materializer.scheduler._compiled_shape_choices(
                    other_stats, self.full_domain))
        self.assertEqual(before, context.ccg_kernel_vacancy)
        outside = MeshKernelAIStats(1.0, self.mesh[2:4, :2], (), (), ())
        with self.assertRaisesRegex(ValueError, "outside its scheduling domain"):
            runtime.kernel_materializer.scheduler._commit_kernel_plan(
                context, other_stats, outside, {}, domain=self.small_domain,
                allowed_shapes=runtime.kernel_materializer.scheduler._compiled_shape_choices(
                    other_stats, self.small_domain))
        self.assertEqual(before, context.ccg_kernel_vacancy)

    def test_memcopy_can_plan_more_than_one_ccg(self):
        # AI sizing defaults to one CCG for zero-work copies; explicitly request
        # eight here to exercise the larger executable placement contract.
        workload, stats = self.workload(memcopy=True, manual=self.mesh[:2, :4])
        runtime = SequentialRuntime(self.device)
        plans = runtime.kernel_materializer.scheduler._get_shape_plans(
            runtime._device_rt_context, workload, stats, {}, self.full_domain)
        self.assertEqual(stats.fixed_core_count, 8)
        self.assertTrue(plans)
        self.assertTrue(all(plan.ccg_tile_mesh.size == 8 for plan, _ in plans))
        runtime.submit(workload)
        self.assertEqual(len(runtime.run()), 1)

    def test_virtual_domain_executes_structural_fallback(self):
        workload, stats = self.workload()
        runtime = VirtualRuntime(self.device, instances=(self.small_domain,),
                                 require_full_coverage=False)
        runtime.submit(workload, domain_id="small")
        self.assertEqual(len(runtime.run()), 1)
        self.assertEqual(stats.fixed_core_count, 8)
        self.assertFalse(stats.is_placed)

    def test_preemptive_uses_the_same_compiled_placement_path(self):
        workload, stats = self.workload()
        runtime = PreemptiveRuntime(self.device)
        runtime.submit(workload)
        self.assertEqual(len(runtime.run()), 1)
        self.assertEqual(stats.fixed_core_count, 8)
        self.assertFalse(stats.is_placed)

    def test_public_sequential_execution_uses_compiled_shape(self):
        with MeshDeviceRuntimeContext(
            self.device, default_tile_shape=(32, 32),
            default_dtype=torch.bfloat16, runtime=SequentialRuntime(self.device),
        ) as context:
            with context.new_compiler_context(compiler=SequentialCompiler()):
                mesh_relu(mesh_tensor(96, 96).as_intermediate())
            stats = context.runtime.workloads[0].compiled_workload.get_kernel_stats("kernel.0")
            self.assertEqual(stats.preferred_ccg_mesh_shape, (2, 4))
            self.assertEqual(len(context.runtime.run()), 1)
            self.assertEqual(stats.fixed_core_count, 8)
            self.assertFalse(stats.is_placed)


if __name__ == "__main__":
    unittest.main()
