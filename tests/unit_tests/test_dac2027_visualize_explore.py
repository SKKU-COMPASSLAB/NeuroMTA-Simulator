"""Exploration overlays aggregate request-weighted misses and geometric-mean request slack."""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.dac2027 import visualize_explore as visualization


class ExplorationVisualizationTest(unittest.TestCase):
    def make_exploration(self, root):
        kinds = ["speech.pipeline", "plane.det"]
        names = ["sequential", "virtual", "respas"]
        profiles, records = [], []
        # Deliberately use nonnumeric input order to test x-axis sorting.
        for channels in (4, 1):
            for rate in (10**12, 32 * 10**9, 512 * 10**9):
                config = f"ar_{rate}_dma_{channels}.json"
                profiles.append({"config_name": config, "ccg_ops_per_seconds": rate,
                                 "dma_ch_per_instance": channels,
                                 "config": {"slo_ms": {kind: 100 for kind in kinds}},
                                 "cases": [{"scheduler": name, "summarized": True} for name in names]})
                for index, name in enumerate(names):
                    record = {"config_name": config, "ccg_ops_per_seconds": rate,
                              "dma_ch_per_instance": channels, "scheduler": name}
                    for task_index, kind in enumerate(kinds):
                        requests = (task_index + 1) * 10
                        violations = 3 * task_index + 1 if name == "virtual" else 0
                        record[f"{kind}_requests"] = requests
                        record[f"{kind}_successes"] = requests - violations
                        record[f"{kind}_violations"] = violations
                        record[f"{kind}_dependency_failures"] = 0
                        record[f"{kind}_worst_response_ms"] = (rate / 1e12 * 50 if task_index == 0 else 25) / (index + 1)
                    record["total_positive_slack_geomean"] = 0 if name == "virtual" else (.5 * rate / 1e12 if name == "sequential" else .8 + .1 * rate / 1e12)
                    record["total_positive_slack_mean"] = .35 if name == "virtual" else record["total_positive_slack_geomean"] + .05
                    records.append(record)
        manifest = {"schema_version": 1, "experiment": "dac2027_slo_exploration",
                    "response_time_unit": "ms", "workloads": kinds, "schedulers": names,
                    "profiles": profiles, "row_count": len(records), "summary_file": "exploration_result.csv"}
        (root / "manifest.json").write_text(json.dumps(manifest))
        self.write_csv(root, records)
        return records

    def write_csv(self, root, records):
        with (root / "exploration_result.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    def test_both_graph_versions_preserve_violations_and_select_the_correct_slack_mean(self):
        from matplotlib.figure import Figure
        import numpy as np
        from PIL import Image
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_exploration(root)
            figures = {}
            original_save = Figure.savefig

            def record_save(fig, filename, *args, **kwargs):
                figures[Path(filename).stem] = fig
                return original_save(fig, filename, *args, **kwargs)

            with patch.object(Figure, "savefig", record_save), redirect_stdout(io.StringIO()):
                paths = visualization.main({"profile_dir": root})
            self.assertEqual({path.name for path in paths}, {
                f"fig_{mode}_exploration_dma_{channels}.{extension}"
                for mode in ("gmean", "mean") for channels in (1, 4) for extension in ("png", "pdf")})
            for mode in ("gmean", "mean"):
                for channels in (1, 4):
                    fig = figures[f"fig_{mode}_exploration_dma_{channels}"]
                    self.assertEqual(len(fig.axes), 2)  # One plot with a second y-axis.
                    counts, slacks = fig.axes
                    self.assertEqual(counts.get_ylabel(), "SLO violation ratio")
                    self.assertEqual([tick.get_text() for tick in counts.get_xticklabels()], ["32G", "512G", "1T"])
                    self.assertEqual(slacks.get_ylim(), (0, 1))
                    self.assertEqual(counts.get_ylim(), (0, 1))
                    # (1 + 4) / (10 + 20), rather than the mean of the two task rates.
                    self.assertEqual([bar.get_height() for bar in counts.patches], [0] * 3 + [5 / 30] * 3 + [0] * 3)
                    extra = 0 if mode == "gmean" else .05
                    np.testing.assert_allclose(slacks.lines[0].get_ydata(),
                                               [.5 * rate + extra for rate in (.032, .512, 1)])
                    np.testing.assert_allclose(slacks.lines[1].get_ydata(), [0, 0, 0] if mode == "gmean" else [.35] * 3)
                    np.testing.assert_allclose(slacks.lines[2].get_ydata(),
                                               [.8 + .1 * rate + extra for rate in (.032, .512, 1)])
                    self.assertEqual([text.get_text() for text in fig.legends[0].get_texts()], ["Sequential", "Static", "RESPAS"])
            for path in paths:
                self.assertGreater(path.stat().st_size, 0)
                if path.suffix == ".png":
                    with Image.open(path) as image:
                        self.assertEqual(image.width, 2100)

    def test_invalid_metrics_and_inconsistent_inventory_are_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = self.make_exploration(root)
            for field, value in (("speech.pipeline_violations", -1),
                                 ("total_positive_slack_geomean", "nan"),
                                 ("total_positive_slack_geomean", -1),
                                 ("total_positive_slack_mean", "nan"),
                                 ("total_positive_slack_mean", 1.1)):
                with self.subTest(field=field, value=value):
                    changed = [dict(record) for record in records]
                    changed[0][field] = value
                    self.write_csv(root, changed)
                    with self.assertRaisesRegex(ValueError, "Invalid"):
                        visualization.load_exploration(root)
            self.write_csv(root, records[:-1])
            with self.assertRaisesRegex(ValueError, "do not match"):
                visualization.load_exploration(root)
            self.write_csv(root, records + [records[0]])
            with self.assertRaisesRegex(ValueError, "duplicate config/scheduler"):
                visualization.load_exploration(root)

    def test_zero_and_empty_tasks_and_dependency_failures(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = self.make_exploration(root)
            # An empty task contributes neither failures nor a zero to the geometric mean.
            for record in records:
                for field in ("requests", "successes", "violations", "dependency_failures"):
                    record[f"plane.det_{field}"] = 0
                record["plane.det_worst_response_ms"] = ""
            self.write_csv(root, records)
            _, _, points = visualization.load_exploration(root)
            self.assertAlmostEqual(points[1][10**12, "sequential"]["slack_geomean"], .5)
            self.assertEqual(points[1][10**12, "virtual"]["violations"], 1)
            self.assertEqual(points[1][10**12, "virtual"]["violation_ratio"], .1)
            self.assertEqual(points[1][10**12, "virtual"]["slack_geomean"], 0)

            row = next(record for record in records if record["scheduler"] == "sequential")
            key = row["dma_ch_per_instance"], row["ccg_ops_per_seconds"], row["scheduler"]
            row["speech.pipeline_successes"] -= 1
            row["speech.pipeline_dependency_failures"] = 1
            row["total_positive_slack_geomean"] = 0
            self.write_csv(root, records)
            _, _, points = visualization.load_exploration(root)
            self.assertEqual(points[key[0]][key[1:]]["slack_geomean"], 0)
            self.assertEqual(points[key[0]][key[1:]]["violations"], 0)
            self.assertEqual(points[key[0]][key[1:]]["violation_ratio"], 0)

            for field in ("requests", "successes", "violations", "dependency_failures"):
                row[f"speech.pipeline_{field}"] = 0
            row["speech.pipeline_worst_response_ms"] = ""
            row["total_positive_slack_geomean"] = ""
            row["total_positive_slack_mean"] = ""
            self.write_csv(root, records)
            _, _, points = visualization.load_exploration(root)
            self.assertIsNone(points[key[0]][key[1:]]["slack_geomean"])
            self.assertIsNone(points[key[0]][key[1:]]["slack_mean"])
            self.assertIsNone(points[key[0]][key[1:]]["violation_ratio"])

    def test_missing_request_geomean_requires_regenerating_the_summary(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = self.make_exploration(root)
            for row in records:
                del row["total_positive_slack_geomean"]
            self.write_csv(root, records)
            with self.assertRaisesRegex(ValueError, "rerun run_explore.py"):
                visualization.load_exploration(root)

    def test_missing_directory_is_rejected(self):
        with TemporaryDirectory() as temporary:
            with self.assertRaises(FileNotFoundError):
                visualization.load_exploration(Path(temporary) / "missing")


if __name__ == "__main__":
    unittest.main()
