"""SLO ratios, completed-request ablations, validation and automation."""

import csv
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.dac2027.common.registry import VARIANTS, WORKLOAD_LABELS
from scripts.dac2027 import visualize_slo_violation as visualization


class SLOVisualizationTest(unittest.TestCase):
    def make_profile(self, root):
        cases, rows, requests = [], [], []
        for scenario, kinds in WORKLOAD_LABELS.items():
            for index, scheduler in enumerate(VARIANTS):
                cases.append({"scenario": scenario, "scheduler": scheduler, "status": "completed"})
                for kind in kinds:
                    rows.append({"scenario": scenario, "scheduler": scheduler, "workload_kind": kind,
                                 "requests": 10, "violations": index})
                    for request_index in range(10):
                        requests.append({"scenario": scenario, "scheduler": scheduler, "workload_kind": kind,
                            "workload_id": f"{kind}.{request_index}",
                            "status": "SLO_VIOLATED" if request_index < index else "COMPLETED",
                            "response_ms": None if request_index < index else request_index + 1,
                            "slo_ms": 100 if request_index == 9 else 20})
                rows.append({"scenario": scenario, "scheduler": scheduler, "workload_kind": "__all__",
                             "requests": 10 * len(kinds), "violations": index * len(kinds)})
        (root / "manifest.json").write_text(json.dumps({"request_contract": "periodic_serial_deadline_abort", "cases": cases}))
        with (root / "slo_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (root / "slo_requests.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(requests[0]))
            writer.writeheader()
            writer.writerows(requests)
        return rows

    def test_five_figures_preserve_metrics_layout_and_scheduler_sets(self):
        from matplotlib.axes import Axes
        from matplotlib.figure import Figure
        from PIL import Image
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_profile(root)
            bars, figures = [], {}
            original_bar, original_save = Axes.bar, Figure.savefig

            def record_bar(axis, x, height, *args, **kwargs):
                bars.append((list(height), kwargs.get("hatch")))
                return original_bar(axis, x, height, *args, **kwargs)

            def record_save(fig, filename, *args, **kwargs):
                fig.canvas.draw()
                legend_bounds = fig.legends[0].get_window_extent(fig.canvas.get_renderer())
                figures[Path(filename).stem] = {
                    "axes": len(fig.axes),
                    "legends": [[text.get_text() for text in legend.get_texts()] for legend in fig.legends],
                    "label_rotation": fig.axes[0].yaxis.label.get_rotation(),
                    "ylabel": fig.axes[0].get_ylabel(),
                    "ylim": fig.axes[0].get_ylim(),
                    "zero_axis": fig.axes[0].spines["bottom"].get_position(),
                    "separators": [line.get_xdata()[0] for line in fig.axes[0].lines],
                    "legend_inside": legend_bounds.x0 >= 0 and legend_bounds.x1 <= fig.bbox.width,
                }
                return original_save(fig, filename, *args, **kwargs)

            with patch.object(Axes, "bar", record_bar), patch.object(Figure, "savefig", record_save):
                paths = visualization.main({"profile_dir": root})
            self.assertEqual(len(paths), 10)
            self.assertEqual(set(figures), {"fig1_slack_and_deadline_miss_ratio",
                                          "fig2_ablation_throughput", "fig3_ablation_response_time",
                                          "fig4_speedup_comparison", "fig5_slack_analysis"})
            self.assertEqual(set(root.glob("*.png")) | set(root.glob("*.pdf")), set(paths))
            ratio = figures["fig1_slack_and_deadline_miss_ratio"]
            self.assertEqual(ratio["axes"], 1)
            self.assertEqual(ratio["label_rotation"], 0)
            self.assertEqual(ratio["zero_axis"], ("data", 0))
            self.assertEqual(ratio["separators"], [2.75, 5.25])
            self.assertEqual(ratio["legends"], [["Sequential", "Preemptive", "Static", "RESPAS"],
                                              ["Positive Slack Ratio", "Deadline Miss Ratio"]])
            for name in ("fig2_ablation_throughput", "fig3_ablation_response_time"):
                self.assertEqual(figures[name]["axes"], 3 if name == "fig2_ablation_throughput" else 1)
                self.assertEqual(figures[name]["legends"], [["Static", "Dynamic", "Dynamic+Resize", "Dynamic+Placement", "RESPAS"]])
            speedup = figures["fig3_ablation_response_time"]
            self.assertTrue(speedup["legend_inside"])
            self.assertEqual(speedup["separators"], [0, 2.75, 5.25])
            comparison = figures["fig4_speedup_comparison"]
            self.assertEqual(comparison["axes"], 3)
            self.assertEqual(comparison["ylabel"], "Response time (ms)")
            self.assertEqual(comparison["separators"], [])
            self.assertEqual(comparison["legends"], [["Sequential", "Preemptive", "Static", "RESPAS"]])
            slack = figures["fig5_slack_analysis"]
            self.assertEqual(slack["axes"], 1)
            self.assertEqual(slack["ylim"], (0, 1))
            self.assertEqual(slack["ylabel"], "Positive Slack Ratio")
            self.assertEqual(slack["separators"], [2.75, 5.25])
            self.assertEqual(slack["legends"], [["Sequential", "Preemptive", "Static", "RESPAS"]])
            self.assertEqual(len(bars), 75)
            for start, task_count in ((0, 3), (7, 2), (14, 5)):
                self.assertEqual(bars[start][0], [.55] * task_count)
                for offset, rate in ((1, .1), (3, .2), (5, .6)):
                    self.assertEqual(bars[start + offset][0], [0.] * task_count)
                    self.assertEqual(bars[start + offset + 1][0], [-rate] * task_count)
            for heights, hatch in bars:
                self.assertEqual(set(hatch) if hatch else None, {'/'} if any(value < 0 for value in heights) else None)
            for index, first_response in enumerate(range(3, 8)):
                self.assertAlmostEqual(bars[21 + index][0][0],
                                       math.fsum(25.052 * 1000 / response for response in range(first_response, 11)) / (11 - first_response))
            for start, task_count in ((36, 3), (41, 2), (46, 5)):
                self.assertEqual([heights for heights, _ in bars[start:start + 5]],
                                 [[6.5 / mean] * task_count for mean in (6.5, 7, 7.5, 8, 8.5)])
            for start, task_count in ((51, 3), (55, 2), (59, 5)):
                self.assertEqual([heights for heights, _ in bars[start:start + 4]],
                                 [[mean] * task_count for mean in (5.5, 6, 6.5, 8.5)])
            for start, task_count in ((63, 3), (67, 2), (71, 5)):
                self.assertEqual([heights for heights, _ in bars[start:start + 4]],
                                 [[.55] * task_count] + [[0.] * task_count] * 3)
            for path in paths:
                self.assertGreater(path.stat().st_size, 0)
                if path.suffix == ".png":
                    with Image.open(path) as image:
                        height = 780 if path.stem == "fig1_slack_and_deadline_miss_ratio" else 600
                        self.assertEqual(image.size, (2100, height))

    def test_speedup_handles_faster_responses_and_missing_static_baselines(self):
        from matplotlib.axes import Axes
        from matplotlib.figure import Figure
        with TemporaryDirectory() as directory:
            root = Path(directory)
            means = {
                ("adas", "virtual"): {"object.det": 10, "road.seg": None, "driver.monitor": 12},
                ("adas", "respas"): {"object.det": 5, "road.seg": 3, "driver.monitor": None},
                ("vr", "respas"): {"hand.track": 4, "eye.pipeline": 6},
            }
            bars, figures = [], []
            original_bar = Axes.bar

            def record_bar(axis, x, height, *args, **kwargs):
                bars.append(list(height))
                return original_bar(axis, x, height, *args, **kwargs)

            def record_save(fig, *args, **kwargs):
                figures.append(fig)

            with patch.object(Axes, "bar", record_bar), patch.object(Figure, "savefig", record_save):
                paths = visualization.plot_fig3(root, means)
            self.assertEqual(len(paths), 2)
            self.assertEqual(bars, [[1., 1.], [2.]])
            axes = figures[0].axes
            self.assertEqual(len(axes), 1)
            self.assertEqual(axes[0].get_ylabel(), "Speedup")
            self.assertEqual(sum(text.get_text() == "N/A" for text in axes[0].texts), 5)
            self.assertEqual(list(axes[0].lines[0].get_ydata()), [1, 1])

    def test_aborted_and_empty_cohorts_are_distinct(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = self.make_profile(root)
            path = root / "slo_requests.csv"
            with path.open(newline="") as stream:
                requests = list(csv.DictReader(stream))
            for row in requests:
                if row['scheduler'] == 'respas':
                    row['status'], row['response_ms'] = 'SLO_VIOLATED', '9999'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(requests[0]))
                writer.writeheader()
                writer.writerows(requests)
            for row in rows:
                if row['scheduler'] == 'respas':
                    row['violations'] = row['requests']
            with (root / 'slo_summary.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            _, counts = visualization.load_slo_results(root)
            slack, rate, means, throughput = visualization.load_request_metrics(root, counts)
            self.assertEqual(slack['adas', 'respas']['object.det'], 0)
            self.assertEqual(rate['adas', 'respas']['object.det'], 1)
            self.assertIsNone(means['adas', 'respas']['object.det'])
            self.assertIsNone(throughput['adas', 'respas']['object.det'])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(len(visualization.main({'profile_dir': root})), 10)
            path.write_text('scenario,scheduler,workload_id,status\n')
            for row in rows:
                row['requests'], row['violations'] = 0, 0
            with (root / 'slo_summary.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            _, counts = visualization.load_slo_results(root)
            for metric in visualization.load_request_metrics(root, counts):
                self.assertTrue(all(value is None for tasks in metric.values() for value in tasks.values()))

    def test_dependency_failure_has_zero_slack_without_counting_as_violation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_profile(root)
            path = root / 'slo_requests.csv'
            with path.open(newline='') as stream:
                requests = list(csv.DictReader(stream))
            for row in requests:
                if row['scheduler'] == 'sequential' and row['workload_id'].endswith('.0'):
                    row['status'], row['response_ms'] = 'DEPENDENCY_FAILED', ''
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(requests[0]))
                writer.writeheader()
                writer.writerows(requests)
            _, counts = visualization.load_slo_results(root)
            slack, rates, means, throughput = visualization.load_request_metrics(root, counts)
            self.assertEqual(slack['adas', 'sequential']['object.det'], 0)
            self.assertEqual(rates['adas', 'sequential']['object.det'], 0)
            self.assertEqual(means['adas', 'sequential']['object.det'], 6)
            self.assertAlmostEqual(throughput['adas', 'sequential']['object.det'],
                                   math.fsum(25.052 * 1000 / response for response in range(2, 11)) / 9)

    def test_cache_lookup_partial_profiles_and_invalid_counts(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            root = cache / "saved"
            root.mkdir()
            rows = self.make_profile(root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["cases"][0]["status"] = "failed"
            manifest_path.write_text(json.dumps(manifest))
            with patch.object(visualization, "CACHE_DIR", cache):
                loaded_root, results = visualization.load_slo_results("saved")
            self.assertEqual(loaded_root, root)
            self.assertNotIn(("adas", "sequential"), results)
            self.assertEqual(results["ar", "respas"]["speech.pipeline"], 6)
            with self.assertRaises(FileNotFoundError):
                visualization.load_slo_results(root / "missing")
            # Missing summaries must not silently appear as zero-violation bars.
            with (root / "slo_summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows[:-2])
            with self.assertRaisesRegex(ValueError, "Incomplete task summaries"):
                visualization.load_slo_results(root)
            self.make_profile(root)
            path = root / "slo_summary.csv"
            path.write_text(path.read_text().replace(",10,6", ",10,11"))
            with self.assertRaisesRegex(ValueError, "Invalid request/violation counts"):
                visualization.load_slo_results(root)
            manifest["request_contract"] = "single_shot_zero_arrival"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "periodic SLO"):
                visualization.load_slo_results(root)

    def test_automation_runs_visualizer_only_after_successful_profile(self):
        script = Path(visualization.__file__).with_name("autorun_slo_violation.sh")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "calls.jsonl"
            python = root / "python"
            python.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                              "with open(os.environ['CALL_LOG'], 'a') as stream: stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                              "sys.exit(9 if os.environ.get('FAIL_PROFILE') and sys.argv[1].endswith('run_slo_violation.py') else 0)\n")
            python.chmod(0o755)
            env = {**os.environ, "PYTHON": str(python), "CALL_LOG": str(log), "PROFILE_NAME": "test_slo",
                   "DURATION_MS": "500", "MAX_PARALLEL": "2"}
            env.pop("FAIL_PROFILE", None)
            subprocess.run(["bash", str(script)], cwd=root, env=env, check=True)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(len(calls), 2)
            self.assertEqual(Path(calls[0][0]).name, "run_slo_violation.py")
            self.assertEqual(calls[0][calls[0].index("--duration-ms") + 1], "500")
            self.assertEqual(calls[1], [str(script.with_name("visualize_slo_violation.py")),
                                      "--profile-dir", str(script.parent / ".cache/test_slo")])
            log.unlink()
            result = subprocess.run(["bash", str(script)], cwd=root, env={**env, "FAIL_PROFILE": "1"})
            self.assertEqual(result.returncode, 9)
            self.assertEqual(len(log.read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
