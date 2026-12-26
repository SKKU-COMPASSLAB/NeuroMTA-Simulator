"""Protocol presets must drive memory service, compiler rates and profiling."""

import configparser
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from neuromta.component.context.mem_context import MemoryConfig, MemorySimulator
from neuromta.component.context.memory_bandwidth import (
    DRAM_PROTOCOL_PEAK_BYTES_PER_SECOND, DRAM_PROTOCOL_REFERENCE_CONFIGS,
    dram_protocol_from_config_name,
)
from neuromta.component.profiler import ResourceProfiler
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig


class LightweightMemoryBandwidthTest(unittest.TestCase):
    def memory(self, **kwargs):
        return MemoryConfig(dramsim3_enable=False, **kwargs)

    def test_case_insensitive_basename_and_protocol_boundaries(self):
        for name, expected in (("HBM2_8Gb_x128", "HBM2"),
                               (Path("/missing/LPDDR4_8Gb_x16_2400.ini"), "LPDDR4"),
                               ("C:\\configs\\lpddr3_custom.INI", "LPDDR3"),
                               ("custom-hbm1-memory.ini", "HBM1"),
                               ("GDDR5X_8Gb_x32.ini", "GDDR5X"),
                               ("/HBM2/unknown.ini", None),
                               ("LPDDR5_custom.ini", None),
                               ("notHBM2config.ini", None),
                               ("HBM2_LPDDR4.ini", None), (None, None)):
            with self.subTest(name=name):
                self.assertEqual(dram_protocol_from_config_name(name), expected)

    def test_fractional_rates_and_aggregate_peak_use_actual_processor_clock(self):
        for protocol, peak in DRAM_PROTOCOL_PEAK_BYTES_PER_SECOND.items():
            for clock in (1_000_000_000, 2_000_000_000, 1_073_741_824):
                with self.subTest(protocol=protocol, clock=clock):
                    config = self.memory(processor_clock_freq=clock, n_instance=4,
                                         n_channel_per_instance=8,
                                         dramsim3_src_config_path=f"/not/a/file/{protocol}_custom.ini")
                    self.assertEqual(config.lightweight_bandwidth_source, "protocol_preset")
                    self.assertAlmostEqual(config.lightweight_channel_bandwidth_bytes_per_cycle, peak / clock)
                    self.assertAlmostEqual(config.peak_bandwidth_per_cycle * clock / (4 * 8), peak)

    def test_missing_or_unknown_names_keep_default_and_explicit_rates_override(self):
        for path in (None, "custom.ini", "future_memory"):
            config = self.memory(dramsim3_src_config_path=path)
            self.assertEqual(config.lightweight_channel_bandwidth_bytes_per_cycle, 64)
            self.assertEqual(config.lightweight_bandwidth_source, "default")
        config = self.memory(dramsim3_src_config_path="HBM2.ini",
                             lightweight_channel_bandwidth_bytes_per_cycle=7.25)
        self.assertEqual(config.lightweight_channel_bandwidth_bytes_per_cycle, 7.25)
        self.assertEqual(config.lightweight_bandwidth_source, "explicit")
        for value in (0, -1, math.nan, math.inf, True, "64"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.memory(lightweight_channel_bandwidth_bytes_per_cycle=value)

    def test_protocol_selection_performs_no_runtime_file_parsing(self):
        with patch("builtins.open", side_effect=AssertionError("Unexpected config file read")):
            config = self.memory(dramsim3_src_config_path="missing/HBM2_custom.ini",
                                 processor_clock_freq=1_000_000_000)
        self.assertEqual(config.lightweight_channel_bandwidth_bytes_per_cycle, 32)
        for clock in (0, -1, math.nan, math.inf, True):
            with self.subTest(clock=clock), self.assertRaises(ValueError):
                self.memory(dramsim3_src_config_path="HBM2.ini", processor_clock_freq=clock)

    def test_channel_serialization_uses_selected_bandwidth(self):
        for name, cycles in (("HBM2.ini", 200), ("unknown.ini", 100)):
            with self.subTest(name=name):
                config = self.memory(dramsim3_src_config_path=name,
                                     processor_clock_freq=1_000_000_000)
                result = MemorySimulator(config).send_request(0, 6400, False)
                self.assertEqual(result["latency_cycles"], cycles)

    def test_factories_and_profiler_share_selected_peak_and_fractional_byte_counts(self):
        for factory, protocol in ((MeshAcceleratorConfig.small, "LPDDR4"),
                                  (MeshAcceleratorConfig.medium, "HBM2")):
            with self.subTest(protocol=protocol):
                device = MeshAccelerator(**factory()).initialize()
                cfg = device.mem_context.config
                peak = DRAM_PROTOCOL_PEAK_BYTES_PER_SECOND[protocol]
                rate = peak / cfg.processor_clock_freq
                self.assertEqual(cfg.lightweight_dram_protocol, protocol)
                self.assertAlmostEqual(cfg.lightweight_channel_bandwidth_bytes_per_cycle, rate)
                self.assertAlmostEqual(device.mem_context.peak_bandwidth_per_cycle,
                                       rate * cfg.n_instance * cfg.n_channel_per_instance)
                with ResourceProfiler(device, end_cycle=1000) as profiler:
                    device.mem_context.simulator.send_request(0, 4096, False)
                    rows = profiler.summary()["dma"]
                    self.assertAlmostEqual(sum(r["bytes"] for r in rows), 4096)
                    self.assertTrue(all(r["peak_bytes_per_cycle"] == rate for r in rows))
                    self.assertTrue(all(0 <= r["avg_utilization"] <= 1 for r in rows))

    def test_real_dramsim_backend_retains_its_own_configured_bandwidth(self):
        with patch("neuromta.component.context.mem_context.PYDRAMSIM3_AVAILABLE", True), \
                patch("neuromta.component.context.mem_context.DRAMSim3Config") as backend:
            backend.return_value.peak_bandwidth.return_value = 123e9
            config = MemoryConfig(processor_clock_freq=1e9)
            self.assertEqual(backend.call_args.kwargs["src_config_path"], "GDDR6_8Gb_x16.ini")
            self.assertEqual(config.peak_bandwidth_per_cycle, 123)

    def test_precomputed_values_match_installed_pydramsim3_reference_configs(self):
        try:
            import pydramsim3
        except ImportError:
            self.skipTest("Optional pydramsim3 is not installed")
        for protocol, name in DRAM_PROTOCOL_REFERENCE_CONFIGS.items():
            with self.subTest(protocol=protocol), tempfile.TemporaryDirectory() as temporary:
                path = pydramsim3.PYDRAMSIM_MSYS_CONFIG_PATH(name)
                parser = configparser.ConfigParser()
                parser.read(path)
                if protocol == "GDDR5X":
                    parser["timing"]["tck"] = parser["timing"]["tck"].split()[0]
                    path = str(Path(temporary) / name)
                    with open(path, "w") as stream:
                        parser.write(stream)
                measured = pydramsim3.get_bandwidth_from_dramsim_config(path)
                per_channel = measured / parser.getint("system", "channels")
                self.assertAlmostEqual(DRAM_PROTOCOL_PEAK_BYTES_PER_SECOND[protocol], per_channel)
