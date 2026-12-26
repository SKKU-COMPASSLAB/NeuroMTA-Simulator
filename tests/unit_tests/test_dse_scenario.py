"""DSE scenarios: presets, --stream parsing, JSON files, and model graphs."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.dse.scenario_dse import (
    MODELS, PRESETS, Scenario, StreamSpec, build_stream_workload, describe_models, load_scenario,
    parse_stream,
)
from scripts.experiments.common.workload_setup import FSDWorkloadConfig, build_fsd_requests


class ScenarioTest(unittest.TestCase):
    def test_presets_cover_single_request_and_the_e3_release_pattern(self):
        single = PRESETS["camera_single"]
        self.assertEqual([(r["workload_id"], r["arrival_ms"], r["slo_ms"]) for r in single.requests()],
                         [("camera.det.0", 0.0, 50.0)])
        self.assertEqual((single.streams[0].batch, single.shares), (4, (1,)))
        # fsd_periodic reproduces E3's own request generator, including the 2:1:1 domains.
        e3 = build_fsd_requests(FSDWorkloadConfig(camera_batch_size=4))
        periodic = PRESETS["fsd_periodic"]
        self.assertEqual([(r["workload_id"], r["arrival_ms"], r["slo_ms"], r["domain_index"])
                          for r in periodic.requests()],
                         [(r["workload_id"], r["arrival_ms"], r["slo_ms"], r["domain_index"]) for r in e3])
        self.assertEqual(periodic.shares, (2, 1, 1))
        self.assertEqual(len(PRESETS["fsd_burst"].requests()), 3)
        self.assertTrue(all(r["arrival_ms"] == 0 for r in PRESETS["fsd_burst"].requests()))
        independent = PRESETS["camera_independent"]
        self.assertEqual(independent.names, ("camera.front", "camera.left", "camera.right", "camera.rear"))
        self.assertEqual(independent.shares, (1, 1, 1, 1))
        for name in PRESETS:
            self.assertIn(name, describe_models())

    def test_parse_stream_applies_aliases_defaults_and_model_parameters(self):
        stream = parse_stream("camera.det:count=3,period=20,offset=5,slo=30,batch=4,share=2,image_size=320")
        self.assertEqual((stream.name, stream.count, stream.period_ms, stream.offset_ms, stream.slo_ms,
                          stream.batch, stream.share), ("camera.det", 3, 20.0, 5.0, 30.0, 4, 2))
        self.assertEqual(stream.params, {**MODELS["camera.det"].params, "image_size": 320})
        self.assertEqual(stream.arrivals_ms(), [5.0, 25.0, 45.0])
        lane = parse_stream("lane.seg:name=lane.left,image_size=256x512")
        self.assertEqual((lane.name, lane.params["image_size"], lane.period_ms, lane.slo_ms),
                         ("lane.left", (256, 512), 40.0, 40.0))
        self.assertEqual(parse_stream("driver.monitor").params["image_size"], 224)
        synthetic = parse_stream("synthetic.memory:slo=2,hidden_dim=64")
        self.assertEqual((synthetic.slo_ms, synthetic.period_ms, synthetic.params["hidden_dim"]), (2.0, 0.0, 64))
        for text, message in (
                ("vit", "Unknown model kind"), ("camera.det:depth", "key=value"),
                ("camera.det:count=1,count=2", "repeated"), ("camera.det:colour=1", "unknown parameter"),
                ("camera.det:count=0", "count"), ("camera.det:batch=x", "integer"),
                ("camera.det:slo=0", "slo_ms"), ("camera.det:image_size=33", "divisible by 32"),
                ("lane.seg:image_size=160", "lane.seg.image_size"), ("synthetic.compute", "no default SLO"),
                ("synthetic.compute:slo=1,batch=2", "batch=1"), ("camera.det:name=a/b", "Stream name")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                parse_stream(text)
        with self.assertRaisesRegex(ValueError, "unique"):
            Scenario("dup", (StreamSpec("camera.det"), StreamSpec("camera.det", count=2)))

    def test_scenarios_round_trip_through_json_files(self):
        scenario = Scenario("mix", (parse_stream("lane.seg:image_size=192x256,share=2"),
                                    parse_stream("driver.monitor:count=2,period=10")))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mix.json"
            path.write_text(json.dumps(scenario.to_dict()))
            self.assertEqual(load_scenario(str(path)), scenario)
            unnamed = Path(temporary) / "from_stem.json"
            unnamed.write_text(json.dumps({"streams": [{"kind": "camera.det", "batch": 4}]}))
            self.assertEqual(load_scenario(str(unnamed)), Scenario("from_stem", (StreamSpec("camera.det", batch=4),)))
            bad = Path(temporary) / "bad.json"
            bad.write_text(json.dumps({"streams": [], "extra": 1}))
            with self.assertRaisesRegex(ValueError, "Unknown scenario field"):
                load_scenario(str(bad))
        with self.assertRaisesRegex(ValueError, "preset"):
            load_scenario("missing_preset")
        json.dumps(PRESETS["fsd_periodic"].metadata(), allow_nan=False)

    def test_every_model_kind_builds_a_batched_graph(self):
        import torch
        from neuromta.system.software.api import MeshDeviceRuntimeContext
        from scripts.dse.device_setup_dse import DeviceConfigType, create_device
        from scripts.experiments.common.runtime_setup import create_runtime

        scenario = Scenario("tiny", (
            parse_stream("camera.det:batch=2,image_size=32,depth=0.1,width=0.125"),
            parse_stream("lane.seg:batch=2,image_size=192,expansion=1"),
            parse_stream("driver.monitor:batch=2,image_size=32,width=0.25"),
            parse_stream("synthetic.compute:slo=1,image_size=32,num_classes=10"),
            parse_stream("synthetic.memory:slo=1,image_size=32,num_classes=10,hidden_dim=64")))
        device = create_device(DeviceConfigType.SWEEP_1).initialize()
        compiler, runtime, _ = create_runtime(device, "sequential")
        with MeshDeviceRuntimeContext(device, (32, 32), torch.bfloat16, runtime) as context:
            for name in scenario.names:
                with context.new_compiler_context(compiler(), workload_id=name):
                    build_stream_workload(name, scenario)
        self.assertEqual([state.workload_id for state in runtime.workloads], list(scenario.names))
        for state, batch in zip(runtime.workloads, (2, 2, 2, 1, 1)):
            inputs = [t.shape for s in state.compiled_workload.kernel_stats_map.values()
                      for t in s.kernel_desc.input_tensors]
            with self.subTest(workload=state.workload_id):
                self.assertTrue(inputs)
                self.assertEqual(inputs[0][0], batch)


if __name__ == "__main__":
    unittest.main()
