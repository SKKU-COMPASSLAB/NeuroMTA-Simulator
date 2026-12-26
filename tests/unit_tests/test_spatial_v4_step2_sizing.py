"""Post-fusion compiler sizing for each supported kernel family."""

import math
import unittest
from functools import partial
from unittest.mock import patch

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.sequential import SequentialCompiler
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_CONV2D, MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR,
    MESH_KERNEL_MEMCOPY, MESH_KERNEL_REDUCTION, MESH_KERNEL_SDPA,
)


def tensor(shape, tile_shape):
    return MeshTensorDescriptor(shape, tile_shape, torch.bfloat16)


class StaticMeshSizingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        cls.device_desc = MeshDeviceDescriptor(cls.device)
        cls.wide_device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        cls.wide_desc = MeshDeviceDescriptor(cls.wide_device)

    def compile_one(self, kernel, *, domain=None, manual=None, device_desc=None):
        from neuromta.system.software.utils.compiler_lib import select_kernel_mapping
        compiler = SequentialCompiler(manual_ccg_tile_mesh=manual)
        compiler.add_kernel(kernel)
        # These tests exercise largest-useful sizing, independently of the
        # shared default's later change to arithmetic-intensity sizing.
        with patch("neuromta.system.software.utils.compiler.select_kernel_mapping",
                   partial(select_kernel_mapping, sizing_policy="largest_useful")):
            workload = compiler.compile(
                self.device_desc if device_desc is None else device_desc,
                domain_ccg_tile_mesh=domain)
        return workload.get_kernel_stats("kernel.0")

    def test_elementwise_uses_output_tiles_and_reduction_uses_input_tiles(self):
        output = tensor((64, 128), (32, 32))  # 2 x 4 output tiles
        scalar = tensor((1, 1), (1, 1))
        elementwise = self.compile_one(MESH_KERNEL_ELEMENTWISE(scalar, output))
        self.assertEqual(elementwise.fixed_core_count, 8)
        self.assertEqual(elementwise.preferred_ccg_mesh_shape, (4, 2))
        # The small device has only two mesh columns; the compiler sizes this
        # reduction from eight input tiles rather than its two output tiles.
        reduction_output = tensor((64,), (32,))
        reduction = self.compile_one(MESH_KERNEL_REDUCTION(output, reduction_output))
        self.assertEqual(reduction.fixed_core_count, 8)
        self.assertEqual(reduction.preferred_ccg_mesh_shape, (4, 2))

    def test_memcopy_uses_payload_tile_count(self):
        src = tensor((64, 128), (32, 32))
        dst = tensor((64, 128), (32, 32))
        stat = self.compile_one(MESH_KERNEL_MEMCOPY(src, dst))
        self.assertEqual(stat.fixed_core_count, 8)
        self.assertFalse(hasattr(stat, "legal_reshapes"))
        single = self.compile_one(MESH_KERNEL_MEMCOPY(tensor((32, 32), (32, 32))))
        self.assertEqual(single.fixed_core_count, 1)
        gathered = self.compile_one(MESH_KERNEL_MEMCOPY(
            src, tensor((64, 32), (32, 32)), gather=True))
        self.assertEqual(gathered.fixed_core_count, 2)

    def test_sdpa_uses_independent_buffer_fitting_query_blocks(self):
        q = tensor((1, 2, 128, 64), (1, 1, 32, 64))
        k = tensor((1, 2, 128, 64), (1, 1, 32, 64))
        v = tensor((1, 2, 128, 64), (1, 1, 32, 64))
        out = tensor((1, 2, 128, 64), (1, 1, 32, 64))
        stat = self.compile_one(MESH_KERNEL_SDPA(q, k, v, out))
        self.assertEqual(stat.fixed_core_count, 8)
        self.assertEqual(stat.preferred_ccg_mesh_shape, (4, 2))
        limited = self.compile_one(MESH_KERNEL_SDPA(
            q, k, v, out, max_cores_per_head=1))
        self.assertEqual(limited.fixed_core_count, 2)

    def test_linear_shape_uses_input_and_weight_reuse(self):
        # The nine independent outputs can now use a 3x3 mesh without rounding to eight.
        out_ifm_heavy = tensor((192, 96), (64, 32))
        large_ifm = tensor((192, 1024), (64, 128))
        shared_weight = tensor((96, 1024), (32, 128))
        ifm_heavy = self.compile_one(
            MESH_KERNEL_LINEAR(large_ifm, shared_weight, out_ifm_heavy),
            device_desc=self.wide_desc)
        out_weight_heavy = tensor((96, 192), (32, 64))
        shared_ifm = tensor((96, 1024), (32, 128))
        large_weight = tensor((192, 1024), (64, 128))
        weight_heavy = self.compile_one(
            MESH_KERNEL_LINEAR(shared_ifm, large_weight, out_weight_heavy),
            device_desc=self.wide_desc)
        self.assertEqual(ifm_heavy.fixed_core_count, 9)
        self.assertEqual(weight_heavy.fixed_core_count, 9)
        self.assertEqual(ifm_heavy.preferred_ccg_mesh_shape, (3, 3))
        self.assertEqual(weight_heavy.preferred_ccg_mesh_shape, (3, 3))
        self.assertFalse(hasattr(ifm_heavy, "legal_reshapes"))

    def test_conv2d_shape_uses_spatial_and_channel_reuse(self):
        ifm = tensor((1, 12, 1, 64), (1, 4, 1, 64))
        out = tensor((1, 12, 1, 3), (1, 4, 1, 1))
        small_weight = tensor((1, 1, 3, 64), (1, 1, 3, 64))
        large_weight = tensor((5, 5, 3, 64), (1, 1, 3, 64))
        spatial = self.compile_one(
            MESH_KERNEL_CONV2D(ifm, small_weight, out),
            device_desc=self.wide_desc)
        channels = self.compile_one(
            MESH_KERNEL_CONV2D(ifm, large_weight, out, padding=2),
            device_desc=self.wide_desc)
        self.assertEqual(spatial.fixed_core_count, 9)
        self.assertEqual(channels.fixed_core_count, 9)
        self.assertEqual(spatial.preferred_ccg_mesh_shape, (3, 3))
        self.assertEqual(channels.preferred_ccg_mesh_shape, (3, 3))

    def test_conv2d_and_known_domain_use_largest_useful_rectangle(self):
        ifm = tensor((1, 128, 1, 64), (1, 32, 1, 64))
        weight = tensor((1, 1, 64, 64), (1, 1, 32, 32))
        out = tensor((1, 128, 1, 64), (1, 32, 1, 32))
        kernel = MESH_KERNEL_CONV2D(ifm, weight, out)
        stat = self.compile_one(kernel)
        self.assertEqual(stat.fixed_core_count, 8)
        domain = self.device.get_ccg_tile_mesh()[:2, :]
        stat = self.compile_one(kernel, domain=domain)
        self.assertEqual(stat.fixed_core_count, 4)
        self.assertEqual(stat.preferred_ccg_mesh_shape, (2, 2))

    def test_fusion_precedes_sizing_and_direct_call_defers_without_target(self):
        ifm = tensor((64, 64), (16, 16))
        weight = tensor((64, 64), (16, 16))
        intermediate = tensor((64, 64), (16, 16))
        out = tensor((64, 64), (16, 16))
        compiler = SequentialCompiler()
        compiler.add_kernel(MESH_KERNEL_LINEAR(ifm, weight, intermediate))
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(intermediate, out))
        workload = compiler.compile(self.device_desc)
        self.assertEqual(len(workload.kernel_stats_map), 1)
        stat = workload.get_kernel_stats("kernel.0")
        self.assertEqual(len(stat.kernel_desc.fused_operations), 1)
        self.assertEqual(stat.fixed_core_count, 8)
        self.assertEqual(stat.preferred_ccg_mesh_shape, (4, 2))
        self.assertIsNone(compiler.compile().get_kernel_stats("kernel.0").fixed_core_count)
        irregular = self.device.get_ccg_tile_mesh()[:3, :2]
        stat = self.compile_one(MESH_KERNEL_ELEMENTWISE(ifm, intermediate), manual=irregular)
        self.assertEqual(stat.preferred_ccg_mesh_shape, (3, 2))


if __name__ == "__main__":
    unittest.main()
