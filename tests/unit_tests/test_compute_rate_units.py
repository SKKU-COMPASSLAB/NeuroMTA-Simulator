"""Keep raw ops/sec consistent from input parsing through scheduling profiles."""

import unittest

from neuromta.framework.parser_utils import parse_ops_str
from neuromta.component.context.compute_tile_context import ComputeTileConfig, ComputeTileContext
from neuromta.component.profiler import ResourceProfiler
from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext,
)
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor
from neuromta.system.software.utils.compiler_lib import select_kernel_mapping
from neuromta.system.software.implementation.spatial import SpatialCompiler
from test_compiled_kernel_execution import kernels
from unittest.mock import patch


class ComputeRateUnitsTest(unittest.TestCase):
    def test_operation_prefixes_produce_decimal_ops_per_second(self):
        for text, expected in (("1TOPS", 1e12), ("0.25 TOPS", 2.5e11),
                               (" 1gops ", 1e9), ("4MOPS", 4e6),
                               ("2KOPS", 2e3), ("3OPS", 3), ("2e9", 2e9)):
            with self.subTest(text=text):
                self.assertEqual(parse_ops_str(text), expected)
        with self.assertRaises(ValueError):
            parse_ops_str("1invalid")

    def test_raw_rates_preserve_user_defined_cycle_rounding(self):
        config = ComputeTileConfig(processor_clock_freq=1_000_000_000,
                                   ops_per_seconds=2_000_000_000,
                                   tile_x_dim=32, tile_y_dim=32,
                                   local_cache=4096, ld_buffer_size=1024, st_buffer_size=1024)
        context = ComputeTileContext(config)
        self.assertEqual(context.get_compute_cycles(0), 0)
        self.assertEqual(context.get_compute_cycles(1), 1)
        self.assertEqual(context.get_compute_cycles(5), 3)
        config.ops_per_seconds = 1_000_000_000
        self.assertEqual(context.get_compute_cycles(5), 5)

    def test_runtime_descriptors_spatial_and_profiler_use_raw_rate(self):
        clock, rate = 1_000_000_000, 2_000_000_000
        device = MeshAccelerator(**MeshAcceleratorConfig.small(
            processor_clock_freq=clock, ccg_ops_per_seconds=rate)).initialize()
        runtime = MeshAcceleratorRuntimeContext(device)
        descriptor = MeshDeviceDescriptor(device)
        self.assertEqual(descriptor.compute_throughput_per_core, rate)
        self.assertEqual(runtime.total_flops, len(device.ccg_tiles) * rate / clock)
        compiler = SpatialCompiler()
        compiler.add_kernel(kernels()["linear"])
        with patch("neuromta.system.software.utils.compiler.select_kernel_mapping", wraps=select_kernel_mapping) as select:
            compiler.compile(descriptor)
        self.assertEqual(select.call_args.kwargs["ccg_ops_per_seconds"], rate)
        with ResourceProfiler(device, end_cycle=1) as profiler:
            config = profiler.summary()["config"]["ccg"]
            self.assertEqual(config["ops_per_seconds_per_ccg"], rate)
            self.assertNotIn("tops_per_ccg", config)


if __name__ == "__main__":
    unittest.main()
