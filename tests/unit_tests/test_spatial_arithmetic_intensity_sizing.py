"""Hardware roofline sizing and post-fusion work accounting for Spatial V4."""

import math
from functools import partial
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.spatial import SpatialCompiler, SpatialRuntime
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
from neuromta.system.software.implementation.preemptive import PreemptiveCompiler, PreemptiveRuntime
from neuromta.system.software.implementation.virtual import VirtualCompiler, VirtualRuntime
from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget
from neuromta.system.software.utils.compiler_lib import (
    kernel_arithmetic_intensity, kernel_work_and_io, select_kernel_mapping,
)
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_CONV2D, MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR,
    MESH_KERNEL_MEMCOPY, MESH_KERNEL_POOL2D, MESH_KERNEL_REDUCTION, MESH_KERNEL_SDPA,
)


def tensor(shape, tile_shape=None):
    return MeshTensorDescriptor(shape, tile_shape or (1,) * len(shape), torch.bfloat16)


class ArithmeticIntensitySizingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.small(ccg_ops_per_seconds=5e10)).initialize()
        cls.desc = MeshDeviceDescriptor(cls.device)
        cls.target = MeshDeviceCompileTarget(cls.desc)

    def elementwise(self, ops=1.0):
        return MESH_KERNEL_ELEMENTWISE(tensor((128, 128), (32, 32)),
                                       tensor((128, 128), (32, 32)),
                                       ops_per_element=ops)

    def select(self, kernel=None, **kwargs):
        options = dict(sizing_policy="arithmetic_intensity", ccg_ops_per_seconds=1e12,
                       dma_bw=8e12)
        options.update(kwargs)
        return select_kernel_mapping(self.elementwise() if kernel is None else kernel,
                                     self.target, **options)

    def test_more_intensive_kernels_get_more_cores_with_identical_tile_grids(self):
        self.assertEqual(kernel_arithmetic_intensity(self.elementwise()), 0.25)
        self.assertEqual(math.prod(self.select(self.elementwise(0))), 1)
        self.assertEqual(math.prod(self.select(self.elementwise(1))), 2)
        self.assertEqual(math.prod(self.select(self.elementwise(2))), 4)
        self.assertEqual(math.prod(self.select(self.elementwise(4))), 8)

    def test_roofline_rounding_and_hardware_sensitivity(self):
        # AI=0.25, 12 TB/s, and 1 TOPS/core need exactly three cores.
        self.assertEqual(math.prod(self.select(dma_bw=12e12)), 3)
        self.assertEqual(math.prod(self.select(dma_bw=16e12)), 4)
        self.assertEqual(math.prod(self.select(ccg_ops_per_seconds=5e11)), 4)
        self.assertEqual(math.prod(self.select(ccg_ops_per_seconds=2e12)), 1)

    def test_useful_parallelism_and_domain_bound_the_area(self):
        tiny = MESH_KERNEL_ELEMENTWISE(tensor((32, 64), (32, 32)),
                                      tensor((32, 64), (32, 32)), ops_per_element=100)
        self.assertEqual(math.prod(self.select(tiny)), 2)
        mesh = self.target.ccg_tile_mesh[:2, :2]
        preferred = self.select(self.elementwise(100), ccg_tile_mesh=mesh)
        self.assertEqual(math.prod(preferred), 4)
        self.assertTrue(all(dim <= 2 for dim in preferred))
        compiler = SpatialCompiler(sizing_policy="arithmetic_intensity")
        compiler.add_kernel(self.elementwise(100))
        workload = compiler.compile(self.desc, domain_ccg_tile_mesh=mesh)
        self.assertEqual(workload.get_kernel_stats("kernel.0").fixed_core_count, 4)

    def test_compiler_uses_aggregate_dma_bytes_per_second(self):
        # Four protocol-sized DMA services; preserve fractional bytes/cycle.
        memory = self.device.mem_context
        self.assertAlmostEqual(memory.peak_bandwidth_per_cycle * memory.config.processor_clock_freq,
                               4 * 4_819_277_108.433735)
        compiler = SpatialCompiler(sizing_policy="arithmetic_intensity")
        compiler.add_kernel(self.elementwise(ops=16))
        stats = compiler.compile(self.desc).get_kernel_stats("kernel.0")
        # Aggregate bandwidth needs >1 CCG; accidentally using one DMA yields 1.
        self.assertEqual(stats.fixed_core_count, 2)

    def test_memcopy_has_zero_ai_and_keeps_manual_preplacement(self):
        source, output = tensor((128, 128), (32, 32)), tensor((128, 128), (32, 32))
        for kernel in (MESH_KERNEL_MEMCOPY(source), MESH_KERNEL_MEMCOPY(None, output),
                       MESH_KERNEL_MEMCOPY(source, output)):
            self.assertEqual(kernel_arithmetic_intensity(kernel), 0)
            self.assertEqual(math.prod(self.select(kernel)), 1)
        manual = self.target.ccg_tile_mesh[:2, :2]
        compiler = SpatialCompiler(sizing_policy="arithmetic_intensity",
                                   manual_ccg_tile_mesh=manual)
        compiler.add_kernel(MESH_KERNEL_MEMCOPY(source, output))
        stats = compiler.compile(self.desc).get_kernel_stats("kernel.0")
        self.assertEqual(stats.fixed_core_count, 4)
        np.testing.assert_array_equal(stats.ccg_tile_mesh, manual)

    def test_invalid_hardware_rates_and_physical_mesh_are_rejected(self):
        for key in ("ccg_ops_per_seconds", "dma_bw"):
            for value in (None, True, 0, -1, math.nan, math.inf, "64"):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    self.select(**{key: value})
        with self.assertRaisesRegex(ValueError, "inside the compilation target"):
            self.select(ccg_tile_mesh=np.array([[999]]))
        with self.assertRaisesRegex(ValueError, "distinct nonnegative"):
            self.select(ccg_tile_mesh=np.array([[0, 0]]))

    def test_linear_transposes_and_fused_operands(self):
        source = tensor((32, 16), (8, 8))
        weight = tensor((32, 8), (8, 8))
        out = tensor((16, 8), (8, 8))
        kernel = MESH_KERNEL_LINEAR(source, weight, out,
                                    transpose_ifm=True, transpose_wgt=True)
        macs, ops, byte_count = kernel_work_and_io(kernel)
        self.assertEqual(macs, 16 * 8 * 32)
        self.assertEqual(ops, 2 * macs)
        self.assertEqual(byte_count, (32 * 16 + 32 * 8 + 16 * 8) * 2)

        a, b, intermediate, residual, output = [tensor((32, 32), (8, 8)) for _ in range(5)]
        compiler = SpatialCompiler(sizing_policy="arithmetic_intensity")
        compiler.add_kernel(MESH_KERNEL_LINEAR(a, b, intermediate))
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE([intermediate, residual], output,
                                                    ops_per_element=3))
        workload = compiler.compile(self.desc)
        self.assertEqual(len(workload.kernel_stats_map), 1)
        fused = workload.get_kernel_stats("kernel.0").kernel_desc
        self.assertEqual(fused.base_input_count, 2)  # Residual is not a bias.
        _, ops, byte_count = kernel_work_and_io(fused)
        self.assertEqual(ops, 2 * 32**3 + 3 * 32**2)
        self.assertEqual(byte_count, 4 * 32**2 * 2)

    def test_convolution_groups_padding_and_pooling_work(self):
        conv = MESH_KERNEL_CONV2D(tensor((1, 3, 3, 2)), tensor((3, 3, 4, 2)),
                                  tensor((1, 3, 3, 4)), padding=1)
        # Valid 3x3 windows contain 49 positions total across the padded image.
        self.assertEqual(kernel_work_and_io(conv)[:2], (49 * 4 * 2, 2 * 49 * 4 * 2))
        depthwise = MESH_KERNEL_CONV2D(tensor((1, 3, 3, 4)), tensor((3, 3, 4, 1)),
                                       tensor((1, 3, 3, 4)), groups=4, padding=1)
        self.assertEqual(kernel_work_and_io(depthwise)[:2], (49 * 4, 2 * 49 * 4))
        for mode, expected in (("avg", 58), ("max", 40), ("min", 40)):
            pool = MESH_KERNEL_POOL2D(tensor((1, 3, 3, 1)), tensor((1, 3, 3, 1)),
                                      3, stride=1, padding=1, mode=mode)
            self.assertEqual(kernel_work_and_io(pool)[:2], (0, expected))

    def test_reduction_and_causal_grouped_query_attention_work(self):
        reduction = MESH_KERNEL_REDUCTION(tensor((8, 8)), tensor((8,)),
                                          ops_per_input_element=2,
                                          extra_ops_per_output_element=3)
        self.assertEqual(kernel_work_and_io(reduction)[:2], (0, 152))
        q, k, v, out = [tensor(s, (1, 1, 1, 4)) for s in
                         ((1, 2, 2, 4), (1, 1, 4, 4), (1, 1, 4, 4), (1, 2, 2, 4))]
        for causal, expected in ((True, (112, 430)), (False, (128, 488))):
            attention = MESH_KERNEL_SDPA(q, k, v, out, is_causal=causal)
            self.assertEqual(kernel_work_and_io(attention)[:2], expected)

    def test_new_mappings_dispatch_together_on_the_existing_runtime(self):
        # At the LPDDR4 preset's actual bandwidth, 0.06 TOPS/core gives
        # distinct four-core linear and one-core elementwise mappings.
        device = MeshAccelerator(**MeshAcceleratorConfig.small(ccg_ops_per_seconds=6e10)).initialize()
        desc = MeshDeviceDescriptor(device)
        a, b, out, copied = [tensor((32, 32), (8, 8)) for _ in range(4)]
        runtime = SpatialRuntime(device)
        sizes = []
        for name, kernel in (("compute", MESH_KERNEL_LINEAR(a, b, out)),
                             ("memory", MESH_KERNEL_ELEMENTWISE(a, copied))):
            compiler = SpatialCompiler(sizing_policy="arithmetic_intensity")
            compiler.add_kernel(kernel)
            workload = compiler.compile(desc)
            sizes.append(workload.get_kernel_stats("kernel.0").fixed_core_count)
            runtime.submit(workload, workload_id=name)
        self.assertEqual(sizes, [4, 1])
        self.assertEqual(runtime.run(collect_jobs=False), 2)
        self.assertEqual(len(runtime.decision_log[0]["kernels"]), 2)
        self.assertEqual(sorted(mesh.size for mesh in runtime.decision_log[0]["core_meshes"]),
                         [1, 4])

    def test_shared_default_supplies_hardware_for_every_compiler_and_runtime(self):
        # Reproduce selecting AI as the common function's default: the three
        # baseline compilers previously supplied neither hardware rate.
        select_ai = partial(select_kernel_mapping, sizing_policy="arithmetic_intensity")
        cases = ((SequentialCompiler, SequentialRuntime),
                 (PreemptiveCompiler, PreemptiveRuntime),
                 (VirtualCompiler, VirtualRuntime),
                 (SpatialCompiler, SpatialRuntime))
        for compiler_type, runtime_type in cases:
            with self.subTest(compiler=compiler_type.__name__):
                device = MeshAccelerator(**MeshAcceleratorConfig.small(ccg_ops_per_seconds=5e11)).initialize()
                desc = MeshDeviceDescriptor(device)
                compiler = compiler_type()
                compiler.add_kernel(self.elementwise())
                with patch("neuromta.system.software.utils.compiler.select_kernel_mapping",
                           side_effect=select_ai) as select:
                    workload = compiler.compile(desc)
                kwargs = select.call_args.kwargs
                self.assertEqual(kwargs["ccg_ops_per_seconds"], 5e11)
                self.assertEqual(kwargs["dma_bw"], device.mem_context.peak_bandwidth_per_cycle
                                 * device.mem_context.config.processor_clock_freq)
                np.testing.assert_array_equal(kwargs["ccg_tile_mesh"], desc.ccg_tile_mesh)
                self.assertEqual(workload.get_kernel_stats("kernel.0").fixed_core_count, 1)
                runtime = runtime_type(device)
                runtime.submit(workload)
                self.assertEqual(runtime.run(collect_jobs=False), 1)

    def test_shared_hardware_path_preserves_domain_and_manual_scope(self):
        select_ai = partial(select_kernel_mapping, sizing_policy="arithmetic_intensity")
        mesh = self.target.ccg_tile_mesh[:2, :1]
        for compiler_type in (SequentialCompiler, PreemptiveCompiler,
                              VirtualCompiler, SpatialCompiler):
            with self.subTest(compiler=compiler_type.__name__):
                compiler = compiler_type()
                compiler.add_kernel(self.elementwise(100))
                with patch("neuromta.system.software.utils.compiler.select_kernel_mapping",
                           side_effect=select_ai) as select:
                    workload = compiler.compile(self.desc, domain_ccg_tile_mesh=mesh)
                np.testing.assert_array_equal(select.call_args.kwargs["ccg_tile_mesh"], mesh)
                self.assertEqual(workload.get_kernel_stats("kernel.0").fixed_core_count, 2)
                manual = compiler_type(manual_ccg_tile_mesh=mesh)
                manual.add_kernel(self.elementwise())
                with patch("neuromta.system.software.utils.compiler.select_kernel_mapping",
                           side_effect=select_ai):
                    stats = manual.compile(self.desc).get_kernel_stats("kernel.0")
                np.testing.assert_array_equal(stats.ccg_tile_mesh, mesh)
                self.assertEqual(stats.fixed_core_count, 2)
                # An untargeted compile still defers sizing without reading rates.
                self.assertIsNone(compiler.compile().get_kernel_stats("kernel.0").fixed_core_count)

    def test_explicit_spatial_policy_overrides_the_shared_default(self):
        select_ai = partial(select_kernel_mapping, sizing_policy="arithmetic_intensity")
        for policy, expected in ((None, 1), ("arithmetic_intensity", 1),
                                 ("largest_useful", 8), ("efficiency_knee", 8)):
            with self.subTest(policy=policy):
                compiler = SpatialCompiler(sizing_policy=policy)
                compiler.add_kernel(self.elementwise())
                # The unit-test device has 0.05 TOPS, so use a 0.5 TOPS target
                # where this kernel's AI selects exactly one CCG.
                device = MeshAccelerator(**MeshAcceleratorConfig.small(ccg_ops_per_seconds=5e11)).initialize()
                with patch("neuromta.system.software.utils.compiler.select_kernel_mapping",
                           side_effect=select_ai):
                    workload = compiler.compile(MeshDeviceDescriptor(device))
                self.assertEqual(workload.get_kernel_stats("kernel.0").fixed_core_count, expected)


if __name__ == "__main__":
    unittest.main()
