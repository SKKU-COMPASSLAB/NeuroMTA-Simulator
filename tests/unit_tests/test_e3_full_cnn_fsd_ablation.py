"""Placement ablation policy, independent result tags, and plot series."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.experiments import e3_full_cnn_fsd as e3
from scripts.experiments import e3_full_cnn_fsd_ablation as ablation
from scripts.experiments.common.reporting import slo_fields, write_csv
from scripts.experiments.common.runtime_setup import SCHEDULERS, create_runtime
from scripts.experiments.common.workload_setup import FSDWorkloadConfig, build_fsd_requests


class E3PlacementAblationTest(unittest.TestCase):
    def test_factory_supports_the_four_independent_combinations(self):
        from scripts.experiments.common.device_setup import DeviceConfigType, create_device
        from neuromta.system.software.implementation.spatial_utils import build_spatial_pressure

        device = create_device(DeviceConfigType.SMALL).initialize()
        compiler, regular, domains = create_runtime(device, "spatial")
        a = regular.kernel_materializer.scheduler
        self.assertEqual(a.spatial_policy.weights.noc, 1)
        self.assertTrue(a.resize_for_ready_kernels)
        pressure = a.ledger.spec.noc_valid_links.astype(float)
        expected = {"spatial": (False, 0), "spatial_w_resizing": (True, 0),
                    "spatial_w_pap": (False, 1), "respas": (True, 1)}
        for name, (resizing, noc) in expected.items():
            with self.subTest(variant=name):
                variant_compiler, runtime, variant_domains = create_runtime(
                    device, "spatial", **ablation.SPATIAL_VARIANTS[name])
                b = runtime.kernel_materializer.scheduler
                self.assertIs(compiler, variant_compiler)
                self.assertEqual(domains, variant_domains)
                self.assertIs(type(a.policy), type(b.policy))
                for field in ("candidate_window", "starvation_cycles"):
                    self.assertEqual(getattr(a, field), getattr(b, field))
                np.testing.assert_array_equal(a.ledger.state.B, b.ledger.state.B)
                self.assertIs(b.resize_for_ready_kernels, resizing)
                self.assertEqual(b.spatial_policy.weights.noc, noc)
                self.assertEqual(bool(build_spatial_pressure(b.ledger.spec, pressure, b.spatial_policy.weights).any()), bool(noc))

    def test_workers_forward_variant_flags_to_the_spatial_runtime(self):
        config = FSDWorkloadConfig(camera_requests=1, lane_requests=1, driver_requests=1, camera_batch_size=4)
        from dataclasses import asdict
        for name, options in ablation.SPATIAL_VARIANTS.items():
            with self.subTest(variant=name), patch("scripts.experiments.common.simulation.simulate_workloads") as simulate:
                ablation._simulate_case({"scheduler": name, "workload_config": asdict(config)}, Path("/tmp/e3"))
                self.assertEqual(simulate.call_args.kwargs["runtime_scheduler"], "spatial")
                self.assertEqual(simulate.call_args.kwargs["spatial_options"], options)
                self.assertTrue(simulate.call_args.kwargs["profile_requests"])

    def test_cli_defaults_and_visualization_only_do_not_change_e3(self):
        self.assertEqual(SCHEDULERS, ("sequential", "preemptive", "virtual", "spatial"))
        self.assertEqual(e3.parse_args([]).schedulers, SCHEDULERS)
        self.assertEqual(ablation.parse_args([]).schedulers, ablation.ABLATION_SCHEDULERS)
        self.assertEqual(ablation.parse_args(["--schedulers", "spatial"]).schedulers, ["spatial"])
        self.assertEqual(tuple(ablation.SPATIAL_VARIANTS), ("spatial", "spatial_w_resizing", "spatial_w_pap", "respas"))
        self.assertNotEqual(ablation.DEFAULT_OUTPUT_DIR, e3.DEFAULT_OUTPUT_DIR)
        with patch.object(ablation, "main") as main, patch.object(ablation, "visualize") as visualize:
            ablation.run(["--skip-main", "--visualize", "-o", "/tmp/e3_ablation_saved"])
        main.assert_not_called()
        visualize.assert_called_once_with(Path("/tmp/e3_ablation_saved"))

    def test_four_variants_are_profiled_aggregated_and_drawn_as_separate_series(self):
        config = FSDWorkloadConfig(camera_requests=1, lane_requests=1, driver_requests=1, camera_batch_size=4)
        requests = build_fsd_requests(config)
        captured_tasks = []

        def run_tasks(worker, tasks, *, max_parallel):
            self.assertEqual(max_parallel, 2)
            for task in tasks:
                captured_tasks.append(task)
                root = Path(task["output_dir"])
                root.mkdir(parents=True)
                extra = tuple(ablation.SPATIAL_VARIANTS).index(task["scheduler"])
                options = ablation.SPATIAL_VARIANTS[task["scheduler"]]
                (root / "metadata.json").write_text(json.dumps({
                    "scheduler": task["scheduler"], "spatial_weights": {"noc": options["noc_weight"]},
                    "resize_for_ready_kernels": options["resize_for_ready_kernels"]}))
                responses, intervals = [], []
                for index, request in enumerate(requests):
                    response = 10 + index + extra
                    start, end = index*100, index*100 + response*1000
                    responses.append({"workload_id": request["workload_id"],
                        "workload_kind": request["workload_kind"], "start_cycle": start,
                        "completion_cycle": end, "response_ms": response,
                        **slo_fields(response, request["slo_ms"])})
                    resource_dir = f"resources/requests/{index:04d}"
                    (root / resource_dir).mkdir(parents=True)
                    write_csv(root / resource_dir / "noc_summary.csv", [
                        {"avg_bytes_per_cycle": 2+extra, "peak_bytes_per_cycle": 10},
                        {"avg_bytes_per_cycle": 0, "peak_bytes_per_cycle": 10}])
                    intervals.append({"workload_id": request["workload_id"],
                        "workload_kind": request["workload_kind"], "start_cycle": start,
                        "completion_cycle": end, "measurement_cycles": end-start,
                        "resource_dir": resource_dir, "activity_scope": "device_during_request_execution",
                        "ccg_utilization_percent": 25+extra, "noc_utilization_percent": 10+extra,
                        "dma_utilization_percent": 50+extra})
                write_csv(root / "workload_profile.csv", responses)
                write_csv(root / "request_utilization.csv", intervals)

        from scripts.experiments.common import visualization
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            with patch.object(ablation, "run_parallel_tasks", side_effect=run_tasks):
                ablation.main(config, schedulers=tuple(ablation.SPATIAL_VARIANTS), max_parallel=2, output_dir=root)
            self.assertEqual([task["scheduler"] for task in captured_tasks], list(ablation.SPATIAL_VARIANTS))
            self.assertTrue(all(task["workload_config"] == captured_tasks[0]["workload_config"] for task in captured_tasks))
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["experiment"], ablation.EXPERIMENT)
            self.assertEqual([run["spatial_weights"]["noc"] for run in manifest["runs"]], [0, 0, 1, 1])
            self.assertEqual([run["resize_for_ready_kernels"] for run in manifest["runs"]], [False, True, False, True])
            for name in ("response_times", "slo_profile", "summary", "request_utilization"):
                rows = visualization.read_profile_csv(root / f"{name}.csv")
                self.assertEqual({row["scheduler"] for row in rows}, set(ablation.SPATIAL_VARIANTS))

            legends = {}
            def save(figure, path, **kwargs):
                legends[path.name] = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
            with patch("matplotlib.figure.Figure.savefig", new=save), \
                 patch.object(visualization, "plot_grouped_bars", wraps=visualization.plot_grouped_bars) as bars, \
                 patch.object(visualization, "plot_grouped_boxplots", wraps=visualization.plot_grouped_boxplots) as boxes:
                paths = ablation.visualize(root)
            self.assertEqual(len(paths), 5)
            self.assertEqual(len(bars.call_args_list), 4)
            for call in bars.call_args_list:
                self.assertEqual(set(call.args[2]), set(ablation.SPATIAL_VARIANTS))
                self.assertEqual(len({tuple(values) for values in call.args[2].values()}), 4)
            self.assertEqual(boxes.call_args.args[2],
                             {name: [[20 + index*10, 0]]*3 for index, name in enumerate(ablation.SPATIAL_VARIANTS)})
            for labels in legends.values():
                for label in ("Spatial", "Spatial + resizing", "Spatial + PAP", "RESPAS"):
                    self.assertIn(label, labels)
            manifest["runs"][0]["resize_for_ready_kernels"] = True
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Incorrect Spatial variant settings"):
                ablation.visualize(root)


if __name__ == "__main__":
    unittest.main()
