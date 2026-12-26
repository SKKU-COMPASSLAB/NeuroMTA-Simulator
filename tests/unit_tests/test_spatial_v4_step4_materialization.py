"""Dispatch-time mapping validation and reservation lifetime for V4 STEP 4."""

import unittest

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime, SequentialScheduler
from neuromta.system.software.implementation.virtual import VirtualRuntime
from neuromta.system.software.implementation.spatial_v1.spatial import SpatialCompiler as LegacyCompiler, SpatialRuntime as LegacyRuntime
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.compiler import MeshDeviceActionType
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


class StrictScheduler(SequentialScheduler):
    def _allow_compiled_core_fallback(self):
        return False


class MaterializationContractTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        self.mesh = self.device.get_ccg_tile_mesh()
        self.descriptor = MeshDeviceDescriptor(self.device)

    def workload(self, *, manual=None, compiler_class=SequentialCompiler):
        source = MeshTensorDescriptor((96, 96), (32, 32), torch.bfloat16)
        output = MeshTensorDescriptor((96, 96), (32, 32), torch.bfloat16)
        compiler = compiler_class(manual_ccg_tile_mesh=manual)
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, output))
        workload = compiler.compile(self.descriptor)
        return workload, workload.get_kernel_stats("kernel.0")

    def test_equal_area_variant_and_manual_mesh_release_only_physical_placement(self):
        manual = self.mesh[:, :2]
        workload, stats = self.workload(manual=manual)
        variants = dict(stats.legal_reshapes)
        runtime = SequentialRuntime(self.device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        np.testing.assert_array_equal(runtime.decision_log[0]["core_meshes"][0], manual)
        self.assertFalse(stats.is_placed)
        self.assertEqual(stats.fixed_core_count, 8)
        self.assertEqual(dict(stats.legal_reshapes), variants)
        self.assertTrue(all(runtime._device_rt_context.ccg_kernel_vacancy.values()))

    def test_equal_area_reshape_materializes_on_the_selected_shape(self):
        workload, stats = self.workload()
        self.assertEqual(stats.preferred_ccg_mesh_shape, (2, 4))
        runtime = SequentialRuntime(self.device)
        free_cores = set(self.mesh[:, :2].flat)
        for core_id in runtime._device_rt_context.ccg_kernel_vacancy:
            runtime._device_rt_context.ccg_kernel_vacancy[core_id] = core_id in free_cores
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        self.assertEqual(runtime.decision_log[0]["core_meshes"][0].shape, (4, 2))
        self.assertEqual(stats.preferred_ccg_mesh_shape, (2, 4))
        self.assertFalse(stats.is_placed)

    def test_post_fusion_kernel_materializes_with_compiled_variant(self):
        source = MeshTensorDescriptor((32, 32), (16, 16), torch.bfloat16)
        weight = MeshTensorDescriptor((32, 32), (16, 16), torch.bfloat16)
        intermediate = MeshTensorDescriptor((32, 32), (16, 16), torch.bfloat16)
        output = MeshTensorDescriptor((32, 32), (16, 16), torch.bfloat16)
        compiler = SequentialCompiler()
        compiler.add_kernel(MESH_KERNEL_LINEAR(source, weight, intermediate))
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(intermediate, output))
        workload = compiler.compile(self.descriptor)
        self.assertEqual(len(workload.kernel_stats_map), 1)
        stats = workload.get_kernel_stats("kernel.0")
        self.assertEqual(len(stats.kernel_desc.fused_operations), 1)
        runtime = SequentialRuntime(self.device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        self.assertFalse(stats.is_placed)

    def test_unknown_variant_rolls_back_and_can_retry(self):
        workload, stats = self.workload()
        good = dict(stats.legal_reshapes)
        original = stats.compiled_plan
        with self.assertRaisesRegex(ValueError, "Unsupported executable mapping variant"):
            stats.configure_mapping(stats.fixed_core_count, stats.preferred_ccg_mesh_shape,
                                    {shape: "unknown-variant" for shape in good})
        self.assertIs(stats.compiled_plan, original)
        self.assertFalse(stats.is_placed)
        runtime = SequentialRuntime(self.device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)

    def test_dictionary_tensor_placement_is_rejected_before_dispatch(self):
        workload, stats = self.workload()
        runtime = SequentialRuntime(self.device)
        workload_id = runtime.submit(workload)
        runtime.warmup(workload_id)
        source = workload.get_tensor_stats(stats.kernel_desc.input_tensors[0])
        self.assertTrue(runtime.kernel_materializer.place_tensor_stats(source))
        first_coord = stats.kernel_desc.input_tensors[0].get_tile_coords()[0]
        bank = source[first_coord]
        placement = source.tile_placement
        vacancy = dict(runtime._device_rt_context.ccg_kernel_vacancy)
        with self.assertRaisesRegex(TypeError, "TensorPlacementDescriptor"):
            source.place({first_coord: bank})
        self.assertIs(source.tile_placement, placement)
        self.assertEqual(runtime._device_rt_context.ccg_kernel_vacancy, vacancy)
        self.assertFalse(stats.is_placed)

    def test_virtual_fallback_and_strict_queue(self):
        domain = MeshSchedulingDomain("small", self.mesh[:2, :2],
                                      tuple(self.device.global_context.config.dma_tile_ids))
        workload, stats = self.workload()
        runtime = VirtualRuntime(self.device, instances=(domain,), require_full_coverage=False)
        runtime.submit(workload, domain_id="small")
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        self.assertEqual(runtime.decision_log[0]["core_meshes"][0].shape, (2, 2))
        self.assertEqual(stats.fixed_core_count, 8)
        self.assertFalse(stats.is_placed)

        strict_workload, strict_stats = self.workload()
        strict_runtime = SequentialRuntime(self.device, scheduler=StrictScheduler())
        workload_id = strict_runtime.submit(strict_workload)
        strict_runtime.warmup(workload_id)
        state = strict_runtime.workloads[0]
        action = next(action for action in strict_workload.main_actions
                      if action.action_type == MeshDeviceActionType.RUN_KERNEL)
        materializer = strict_runtime.kernel_materializer
        materializer.submit_action(action, state, domain)
        _, kernels = materializer.schedule_actions()
        self.assertEqual(kernels, [])
        self.assertFalse(strict_stats.is_placed)
        self.assertFalse(materializer.is_submission_empty())

    def test_smaller_physical_device_remaps_compiled_workload(self):
        source = MeshTensorDescriptor((256, 256), (32, 32), torch.bfloat16)
        output = MeshTensorDescriptor((256, 256), (32, 32), torch.bfloat16)
        compiler = SequentialCompiler()
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, output))
        workload = compiler.compile(self.descriptor)
        stats = workload.get_kernel_stats("kernel.0")
        self.assertEqual(stats.fixed_core_count, 32)
        small_device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = SequentialRuntime(small_device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        self.assertEqual(runtime.decision_log[0]["core_meshes"][0].shape, (4, 2))
        self.assertEqual(stats.fixed_core_count, 32)
        self.assertFalse(stats.is_placed)

    def test_legacy_spatial_keeps_dynamic_mapping(self):
        workload, stats = self.workload(compiler_class=LegacyCompiler)
        runtime = LegacyRuntime(self.device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        self.assertFalse(stats.is_placed)


if __name__ == "__main__":
    unittest.main()
