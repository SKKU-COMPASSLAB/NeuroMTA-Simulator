"""Hardware-sweep summaries preserve task counts and saved configuration units."""

from contextlib import redirect_stdout
import csv
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.dac2027.run_explore import main, summarize_exploration


class ExploreSummaryTest(unittest.TestCase):
    def make_profile(self, root, name, rate, channels):
        directory = root / name
        directory.mkdir()
        manifest = {
            "request_contract": "periodic_serial_deadline_abort",
            "scenarios": {"ar": {
                "config_path": f"/unavailable/configs/{name}.json",
                "config": {"ccg_ops_per_seconds": rate, "dma_ch_per_instance": channels},
                "workloads": ["speech.pipeline", "plane.det"],
            }},
            "cases": [{"scenario": "ar", "scheduler": scheduler, "status": "completed"}
                      for scheduler in ("virtual", "respas")],
        }
        (directory / "manifest.json").write_text(json.dumps(manifest))
        rows = []
        for scheduler in ("virtual", "respas"):
            # One dependency failure must not become an additional SLO violation.
            for kind, requests, successes, violations, dependency_failures in (
                    ("speech.pipeline", 4, 2, 1, 1), ("plane.det", 0, 0, 0, 0),
                    ("__all__", 4, 2, 1, 1)):
                rows.append({"scenario": "ar", "scheduler": scheduler, "workload_kind": kind,
                             "requests": requests, "successes": successes, "violations": violations,
                             "dependency_failures": dependency_failures, "slo_violation_rate": "unused",
                             "mean_response_ms": 15 if successes else "",
                             "p95_response_ms": 19.5 if successes else "",
                             "worst_response_ms": 20 if successes else ""})
        self.write_summary(directory, rows)
        return directory, manifest, rows

    def write_summary(self, directory, rows):
        with (directory / "slo_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        requests = []
        for row in rows:
            if row["workload_kind"] == "__all__":
                continue
            for status, field in (("COMPLETED", "successes"), ("SLO_VIOLATED", "violations"), ("DEPENDENCY_FAILED", "dependency_failures")):
                for index in range(row[field]):
                    requests.append({"scenario": "ar", "scheduler": row["scheduler"],
                                     "workload_kind": row["workload_kind"],
                                     "workload_id": f"{row['workload_kind']}.{status}.{index}",
                                     "status": status, "slo_ms": 100,
                                     "response_ms": (10 * (index + 1) if row["successes"] == 2 else row["mean_response_ms"]) if status == "COMPLETED" else ""})
        with (directory / "slo_requests.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["scenario", "scheduler", "workload_kind", "workload_id", "status", "slo_ms", "response_ms"])
            writer.writeheader()
            writer.writerows(requests)

    def test_config_scheduler_rows_units_counts_and_zero_request_rates(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_profile(root, "ar_1tops_dma_1", "1TOPS", 1)
            self.make_profile(root, "ar_512gops_dma_4", 512e9, 4)
            (root / "pid_table.csv").write_text("config,pid\n")
            (root / "irrelevant.log").write_text("not a profile")
            with redirect_stdout(io.StringIO()):
                output = main({"profile_dir": root})
            self.assertEqual(output, root / "exploration_result.csv")
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            inventory = json.loads((root / "manifest.json").read_text())
            self.assertEqual(inventory["profile_count"], 2)
            self.assertEqual(inventory["row_count"], 4)
            self.assertEqual(inventory["status"], "completed")
            self.assertEqual(inventory["summary_file"], output.name)
            self.assertEqual(inventory["response_time_unit"], "ms")
            self.assertEqual(inventory["schedulers"], ["virtual", "respas"])
            self.assertEqual(inventory["columns"], list(rows[0]))
            for profile in inventory["profiles"]:
                self.assertTrue((root / profile["manifest_file"]).is_file())
                self.assertTrue((root / profile["summary_file"]).is_file())
                self.assertTrue(all(case["summarized"] for case in profile["cases"]))
                self.assertNotIn("profiles", json.loads((root / profile["manifest_file"]).read_text()))
            for row in rows:
                expected = 10**12 if row["dma_ch_per_instance"] == "1" else 512 * 10**9
                self.assertEqual(int(row["ccg_ops_per_seconds"]), expected)
                self.assertTrue(row["config_name"].endswith(".json"))
                self.assertIn(row["scheduler"], ("virtual", "respas"))
                self.assertEqual(row["speech.pipeline_successes"], "2")
                self.assertEqual(row["speech.pipeline_requests"], "4")
                self.assertEqual(row["speech.pipeline_dependency_failures"], "1")
                self.assertEqual(float(row["speech.pipeline_slo_violation_rate"]), .25)
                self.assertEqual(row["plane.det_requests"], "0")
                self.assertEqual(row["plane.det_slo_violation_rate"], "")
                self.assertEqual(row["total_successes"], "2")
                self.assertEqual(row["total_requests"], "4")
                self.assertEqual(float(row["total_slo_violation_rate"]), .25)
                self.assertEqual(float(row["speech.pipeline_mean_response_ms"]), 15)
                self.assertEqual(float(row["speech.pipeline_p95_response_ms"]), 19.5)
                self.assertEqual(float(row["speech.pipeline_worst_response_ms"]), 20)
                self.assertEqual(row["plane.det_mean_response_ms"], "")
                self.assertEqual(row["plane.det_p95_response_ms"], "")
                self.assertEqual(row["plane.det_worst_response_ms"], "")
                self.assertEqual(float(row["total_mean_response_ms"]), 15)
                self.assertEqual(float(row["total_positive_slack_geomean"]), 0)
                # Failed requests remain in the arithmetic mean's denominator.
                self.assertAlmostEqual(float(row["total_positive_slack_mean"]), (.9 + .8 + 0 + 0) / 4)
                self.assertEqual(row["plane.det_positive_slack_geomean"], "")
                self.assertEqual(row["plane.det_positive_slack_mean"], "")
            # The parent inventory must not be mistaken for a per-config profile on reruns.
            self.assertEqual(summarize_exploration(root), output)
            self.assertEqual(json.loads((root / "manifest.json").read_text())["profile_count"], 2)

    def test_incomplete_cases_are_skipped_instead_of_reported_as_success(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, manifest, _ = self.make_profile(root, "partial", "256GOPS", 2)
            manifest["cases"][1]["status"] = "running"
            (directory / "manifest.json").write_text(json.dumps(manifest))
            with self.assertWarnsRegex(UserWarning, "Skipping partial/respas: running"):
                output = summarize_exploration(root)
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["scheduler"] for row in rows], ["virtual"])
            inventory = json.loads((root / "manifest.json").read_text())
            self.assertEqual(inventory["status"], "partial")
            self.assertEqual(inventory["row_count"], 1)
            self.assertEqual(inventory["profiles"][0]["cases"][1]["status"], "running")
            self.assertFalse(inventory["profiles"][0]["cases"][1]["summarized"])

    def test_total_latency_uses_pooled_summary_and_aborted_only_is_blank(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, _, records = self.make_profile(root, "pooled", "128GOPS", 1)
            for record in records:
                if record["scheduler"] == "respas":
                    if record["requests"]:
                        record.update(successes=0, violations=3, dependency_failures=1)
                    # Aborted requests must not contribute even if latency fields contain values.
                    record.update(mean_response_ms=999, p95_response_ms=999, worst_response_ms=999)
                elif record["workload_kind"] == "plane.det":
                    record.update(requests=1, successes=1, mean_response_ms=30, p95_response_ms=30, worst_response_ms=30)
                elif record["workload_kind"] == "__all__":
                    record.update(requests=5, successes=3, mean_response_ms=20, p95_response_ms=29, worst_response_ms=30)
            self.write_summary(directory, records)
            output = summarize_exploration(root)
            with output.open(newline="") as stream:
                rows = {row["scheduler"]: row for row in csv.DictReader(stream)}
            self.assertEqual(float(rows["virtual"]["total_mean_response_ms"]), 20)
            self.assertEqual(float(rows["virtual"]["total_p95_response_ms"]), 29)
            self.assertEqual(float(rows["virtual"]["total_worst_response_ms"]), 30)
            for field in ("mean_response_ms", "p95_response_ms", "worst_response_ms"):
                self.assertEqual(rows["respas"][f"speech.pipeline_{field}"], "")
                self.assertEqual(rows["respas"][f"total_{field}"], "")
            self.assertEqual(float(rows["respas"]["total_positive_slack_geomean"]), 0)
            self.assertEqual(float(rows["respas"]["total_positive_slack_mean"]), 0)

    def test_invalid_latency_does_not_overwrite_outputs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, _, records = self.make_profile(root, "latency", "64GOPS", 2)
            output = summarize_exploration(root)
            csv_before = output.read_bytes()
            manifest_before = (root / "manifest.json").read_bytes()
            for value in ("", "nan", "inf", -1):
                with self.subTest(value=value):
                    records[0]["mean_response_ms"] = value
                    self.write_summary(directory, records)
                    with self.assertRaisesRegex(ValueError, "mean_response_ms"):
                        summarize_exploration(root)
                    self.assertEqual(output.read_bytes(), csv_before)
                    self.assertEqual((root / "manifest.json").read_bytes(), manifest_before)

    def test_slack_geomean_weights_every_request_instead_of_task_extrema(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, _, records = self.make_profile(root, "slack", "128GOPS", 1)
            for record in records:
                if record["workload_kind"] == "speech.pipeline":
                    record.update(requests=2, successes=2, violations=0, dependency_failures=0)
                elif record["workload_kind"] == "plane.det":
                    record.update(requests=1, successes=1, violations=0, dependency_failures=0,
                                  mean_response_ms=60, p95_response_ms=60, worst_response_ms=60)
                else:
                    record.update(requests=3, successes=3, violations=0, dependency_failures=0)
            self.write_summary(directory, records)
            # Request-level SLOs may differ, and must come from each request record.
            with (directory / "slo_requests.csv").open(newline="") as stream:
                requests = list(csv.DictReader(stream))
            for request in requests:
                if request["workload_kind"] == "plane.det":
                    request["slo_ms"] = 120
            with (directory / "slo_requests.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(requests[0]))
                writer.writeheader()
                writer.writerows(requests)
            output = summarize_exploration(root)
            with output.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    self.assertAlmostEqual(float(row["speech.pipeline_positive_slack_geomean"]), math.sqrt(.9 * .8))
                    self.assertAlmostEqual(float(row["plane.det_positive_slack_geomean"]), .5)
                    self.assertAlmostEqual(float(row["total_positive_slack_geomean"]), (.9 * .8 * .5) ** (1 / 3))
                    self.assertAlmostEqual(float(row["speech.pipeline_positive_slack_mean"]), (.9 + .8) / 2)
                    self.assertAlmostEqual(float(row["plane.det_positive_slack_mean"]), .5)
                    self.assertAlmostEqual(float(row["total_positive_slack_mean"]), (.9 + .8 + .5) / 3)
                    self.assertNotAlmostEqual(float(row["total_positive_slack_mean"]), ((.9 + .8) / 2 + .5) / 2)
                    self.assertNotAlmostEqual(float(row["total_positive_slack_geomean"]), math.sqrt(.8 * .5))
            # Missing request rows must not silently bias the mean toward surviving requests.
            with (directory / "slo_requests.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(requests[0]))
                writer.writeheader()
                writer.writerows(requests[:-1])
            with self.assertRaisesRegex(ValueError, "Request counts do not match"):
                summarize_exploration(root)

    def test_invalid_or_incomplete_summaries_do_not_overwrite_existing_result(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory, _, rows = self.make_profile(root, "invalid", "64GOPS", 1)
            output = summarize_exploration(root)
            previous = output.read_bytes()
            self.write_summary(directory, rows[:-2])
            with self.assertRaisesRegex(ValueError, "Incomplete task summaries"):
                summarize_exploration(root)
            self.assertEqual(output.read_bytes(), previous)
            rows[0]["successes"] = 4
            self.write_summary(directory, rows)
            with self.assertRaisesRegex(ValueError, "Inconsistent request counts"):
                summarize_exploration(root)
            self.assertEqual(output.read_bytes(), previous)

    def test_missing_directory_or_profiles_raise(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                summarize_exploration(root / "missing")
            with self.assertRaisesRegex(ValueError, "No completed AR SLO cases"):
                summarize_exploration(root)


if __name__ == "__main__":
    unittest.main()
