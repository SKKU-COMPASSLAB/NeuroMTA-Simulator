"""NoC throughput options from hardware presets and workload JSON to the simulator."""

from dataclasses import asdict
import inspect
import json
from pathlib import Path
import tempfile
import unittest

from neuromta.system.hardware.mesh_accelerator import MeshAcceleratorConfig
from scripts.dac2027.common.device_setup import create_device, workload_device_options
from scripts.dac2027.common.registry import SCENARIOS
from scripts.dac2027.common.workload import config_from_dict, load_workload_config


SPEEDUPS = {"icnt_channel_speedup": "lightweight_flits_per_cycle_per_channel",
            "icnt_injection_speedup": "lightweight_injection_flits_per_cycle",
            "icnt_egress_speedup": "lightweight_egress_flits_per_cycle"}


class NoCSpeedupConfigTest(unittest.TestCase):
    def test_every_hardware_preset_forwards_independent_rates(self):
        rates = dict(zip(SPEEDUPS, (2, 3, 4)))
        for name in ("small", "medium", "large", "stacked_3d_dram_npu"):
            with self.subTest(preset=name):
                factory = getattr(MeshAcceleratorConfig, name)
                baseline = factory()["icnt_config"]
                actual = factory(**rates)["icnt_config"]
                self.assertEqual(actual.flit_size, baseline.flit_size)
                for field, target in SPEEDUPS.items():
                    self.assertEqual(getattr(baseline, target), 1)
                    self.assertEqual(getattr(actual, target), rates[field])

    def test_create_defaults_preserve_callers_without_speedup_keywords(self):
        arguments = {name: parameter.default for name, parameter in
                     inspect.signature(MeshAcceleratorConfig.small).parameters.items()
                     if name not in SPEEDUPS}
        config = MeshAcceleratorConfig.create(config_name="legacy", **arguments)
        for target in SPEEDUPS.values():
            self.assertEqual(getattr(config["icnt_config"], target), 1)

    def test_workload_json_reaches_each_device_preset(self):
        rates = dict(zip(SPEEDUPS, (2, 3, 4)))
        with tempfile.TemporaryDirectory() as directory:
            for scenario in SCENARIOS:
                values = asdict(load_workload_config(scenario)[0])
                values.update(rates)
                path = Path(directory) / f"{scenario}.json"
                path.write_text(json.dumps(values))
                config, _ = load_workload_config(scenario, path)
                self.assertEqual({name: config.metadata()[name] for name in SPEEDUPS}, rates)
                for preset in ("small", "medium", "large"):
                    with self.subTest(scenario=scenario, preset=preset):
                        options = workload_device_options(config)
                        options["device_config_type"] = preset
                        device = create_device(**options).initialize()
                        for name, target in SPEEDUPS.items():
                            self.assertEqual(getattr(device.icnt_context.config, target), rates[name])
                for field in SPEEDUPS:
                    values.pop(field)
                legacy = config_from_dict(scenario, values)
                self.assertTrue(all(getattr(legacy, field) == 1 for field in SPEEDUPS))

    def test_workload_json_rejects_nonpositive_or_noninteger_speedups(self):
        for scenario in SCENARIOS:
            for field in SPEEDUPS:
                for value in (True, False, 0, -1, 1.5, "4", None):
                    with self.subTest(scenario=scenario, field=field, value=value):
                        with self.assertRaisesRegex(ValueError, field):
                            config_from_dict(scenario, {field: value})

    def test_default_workload_json_exposes_unit_speedups(self):
        for scenario in SCENARIOS:
            config, path = load_workload_config(scenario)
            values = json.loads(path.read_text())
            for field in SPEEDUPS:
                self.assertEqual(values[field], 1)
                self.assertEqual(getattr(config, field), 1)


if __name__ == "__main__":
    unittest.main()
