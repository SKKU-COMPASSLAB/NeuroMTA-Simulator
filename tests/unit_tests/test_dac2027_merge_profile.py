"""Merge saved scenario trees without running or importing a simulation engine."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts.dac2027 import merge_profile
from scripts.dac2027.common.registry import (
    SCHEMA_VERSION, WORKLOAD_LABELS, COMPILER_MESH_POLICY, SPATIAL_RESIZE_POLICY,
    SPATIAL_ADMISSION_POLICY, SPATIAL_PLACEMENT_POLICY, SPATIAL_LOCALITY_MODEL, scheduler_variants,
)
from scripts.dac2027.common.reporting import aggregate_profiles, write_csv, write_json
from scripts.dac2027.common.visualization import (
    load_profile_results, load_resource_results, read_profile_csv, visualize_profile,
)
from scripts.dac2027.common.workload import load_workload_config, get_workload


class MergeProfileTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.cache = Path(self.temporary.name)

    def source(self, name, scenarios, schedulers=("virtual", "respas"), threshold=.5, locality=1):
        root = self.cache / name
        root.mkdir()
        variants = scheduler_variants(locality, threshold)
        manifest = {"schema_version": SCHEMA_VERSION, "request_contract": "single_shot_zero_arrival",
            "compiler_mesh_policy": COMPILER_MESH_POLICY, "spatial_resize_policy": SPATIAL_RESIZE_POLICY,
            "spatial_admission_policy": SPATIAL_ADMISSION_POLICY, "spatial_placement_policy": SPATIAL_PLACEMENT_POLICY,
            "schedulers": list(schedulers), "variants": {s: variants[s] for s in schedulers},
            "settings": {"candidate_window": 16, "starvation_cycles": 200000,
                         "spatial_locality_weight": locality, "spatial_resize_threshold": threshold},
            "scenarios": {}, "cases": [], "status": "completed"}
        for scenario in scenarios:
            config, path = load_workload_config(scenario)
            module = get_workload(scenario)
            snapshot = {"config_path": str(path), "config": asdict(config), "metadata": config.metadata(),
                        "workloads": list(module.WORKLOADS), "labels": WORKLOAD_LABELS[scenario],
                        "domain_ids": list(getattr(module, "DOMAIN_IDS", module.WORKLOADS)),
                        "requests": module.build_requests(config)}
            manifest["scenarios"][scenario] = snapshot
            for scheduler in schedulers:
                directory = root / scenario / scheduler
                directory.mkdir(parents=True)
                variant = variants[scheduler]
                spatial = variant["runtime_scheduler"] == "spatial"
                requests, windows = [], []
                for index, kind in enumerate(module.WORKLOADS):
                    identifier, end = f"{kind}.0", 10 + index
                    relative = f"resources/requests/{index:04d}"
                    resources = directory / relative
                    resources.mkdir(parents=True)
                    write_json(resources / "config.json", {"start_cycle": 0, "end_cycle": end})
                    write_csv(resources / "ccg_summary.csv", [{"core_id": 0, "utilization": .25}])
                    write_csv(resources / "noc_summary.csv", [{"avg_bytes_per_cycle": 4, "peak_bytes_per_cycle": 16}])
                    write_csv(resources / "dma_summary.csv", [{"instance_id": 0, "channel_id": 0,
                                                              "avg_bytes_per_cycle": 2, "peak_bytes_per_cycle": 8}])
                    requests.append({"workload_id": identifier, "workload_kind": kind, "arrival_cycle": 0,
                        "start_cycle": 0, "completion_cycle": end, "response_cycles": end, "response_ms": end})
                    windows.append({"workload_id": identifier, "workload_kind": kind, "start_cycle": 0,
                        "completion_cycle": end, "measurement_cycles": end,
                        "activity_scope": "device_during_request_execution", "resource_dir": relative,
                        "ccg_utilization_percent": 25, "noc_utilization_percent": 25, "dma_utilization_percent": 25})
                write_csv(directory / "workload_profile.csv", requests)
                write_csv(directory / "request_utilization.csv", windows)
                write_csv(directory / "kernel_profile.csv", [{"source": name}])
                (directory / "resources/timeseries.csv").write_text("cycle,bytes\n0,16\n")
                metadata = {"schema_version": SCHEMA_VERSION, "request_contract": "single_shot_zero_arrival",
                    "scenario": scenario, "scheduler": scheduler, "workload": scenario,
                    "runtime_scheduler": variant["runtime_scheduler"], "workload_config": snapshot["metadata"],
                    "compiler_mesh_policy": COMPILER_MESH_POLICY,
                    "spatial_resize_policy": SPATIAL_RESIZE_POLICY if spatial else None,
                    "spatial_admission_policy": SPATIAL_ADMISSION_POLICY if spatial else None,
                    "spatial_placement_policy": SPATIAL_PLACEMENT_POLICY if spatial else None,
                    "resize_threshold": threshold if spatial else None,
                    "resize_for_ready_kernels": variant.get("resize_for_ready_kernels"),
                    "candidate_window": 16, "starvation_cycles": 200000,
                    "device_config": config.device_config, "clock_hz": 1000,
                    "hardware": {"source": name, **{field: getattr(config, field) for field in
                        ("icnt_channel_speedup", "icnt_injection_speedup", "icnt_egress_speedup")}},
                    "compile_wall_seconds": 1, "simulation_wall_seconds": 2,
                    "completion_cycle": 10 + len(module.WORKLOADS) - 1, "submitted_workloads": len(requests),
                    "requests": [{"workload_id": row["workload_id"], "workload_kind": row["workload_kind"],
                                  "arrival_cycle": 0, "domain_id": snapshot["domain_ids"][i] if scheduler == "virtual" else None}
                                 for i, row in enumerate(requests)],
                    "domains": [{"domain_id": identifier} for identifier in snapshot["domain_ids"]] if scheduler == "virtual" else []}
                if spatial:
                    metadata.update(spatial_weights={"noc": variant["noc_weight"], "locality": variant["locality_weight"]},
                                    spatial_locality_model=SPATIAL_LOCALITY_MODEL)
                write_json(directory / "metadata.json", metadata)
                manifest["cases"].append({"case_id": f"{scenario}.{scheduler}", "scenario": scenario,
                    "scheduler": scheduler, "directory": f"{scenario}/{scheduler}", "status": "completed"})
        aggregate_profiles(root, manifest)
        return root

    def merge(self, **args):
        with redirect_stdout(io.StringIO()):
            return merge_profile.main(args, cache_dir=self.cache)

    def test_sources_settings_full_trees_and_rebuilt_csvs(self):
        a = self.source("adas_run", ("adas",), threshold=.1, locality=0)
        v = self.source("vr_run", ("vr",), schedulers=("respas",), threshold=.75)
        r = self.source("ar_run", ("ar",), schedulers=("sequential", "respas"), locality=2)
        # Stale root summaries must never be concatenated into the merged bundle.
        (a / "response_times.csv").write_text("stale\nincorrect\n")
        original = (a / "manifest.json").read_bytes()
        output = self.merge(adas=a.name, vr=str(v), ar=r.name, output_dir="combined")
        _, manifest, results = load_profile_results(output)
        self.assertEqual(set(results), {("adas", "virtual"), ("adas", "respas"), ("vr", "respas"),
                                       ("ar", "sequential"), ("ar", "respas")})
        self.assertEqual(manifest["scenario_settings"]["adas"]["settings"]["spatial_resize_threshold"], .1)
        self.assertEqual(manifest["scenario_settings"]["vr"]["settings"]["spatial_resize_threshold"], .75)
        self.assertEqual(manifest["scenario_settings"]["ar"]["settings"]["spatial_locality_weight"], 2)
        self.assertEqual(manifest["merge_sources"]["adas"], str(a))
        self.assertEqual((a / "manifest.json").read_bytes(), original)
        for filename in ("response_times.csv", "request_utilization.csv", "summary.csv"):
            rows = read_profile_csv(output / filename)
            self.assertEqual(len(rows), 18)
            self.assertEqual({row["scenario"] for row in rows}, {"adas", "vr", "ar"})
        for row in read_profile_csv(output / "request_utilization.csv"):
            self.assertTrue((output / row["resource_dir"] / "config.json").is_file())
        self.assertEqual((output / "vr/respas/resources/timeseries.csv").read_bytes(),
                         (v / "vr/respas/resources/timeseries.csv").read_bytes())
        self.assertEqual(len(load_resource_results(output, results)), 5)
        with redirect_stdout(io.StringIO()):
            paths = visualize_profile(output)
        self.assertEqual(len(paths), 8)
        self.assertFalse(any(path.name.startswith('fig_2_') for path in paths))
        self.assertTrue(all(path.is_file() for path in paths))

    def test_remerge_and_automatic_names(self):
        source = self.source("profile_0", ("ar", "vr"), threshold=.1)
        merged = self.merge(ar=source.name, vr=source.name)
        self.assertEqual(merged.name, "profile_1")
        again = self.merge(ar=merged.name)
        self.assertEqual(again.name, "profile_2")
        _, manifest, results = load_profile_results(again)
        self.assertEqual(set(manifest["scenarios"]), {"ar"})
        self.assertEqual(len(results), 2)
        self.assertFalse((again / "vr").exists())

    def test_partial_source_keeps_status_and_aggregates_completed_cases(self):
        source = self.source("partial", ("vr",))
        manifest = json.loads((source / "manifest.json").read_text())
        manifest["cases"][0]["status"] = "failed"
        manifest["status"] = "failed"
        write_json(source / "manifest.json", manifest)
        output = self.merge(vr=source.name)
        _, manifest, results = load_profile_results(output)
        self.assertEqual(manifest["status"], "partial")
        self.assertEqual(set(results), {("vr", "respas")})
        self.assertEqual(len(read_profile_csv(output / "summary.csv")), 2)

    def test_unused_scenario_is_not_validated_or_copied(self):
        source = self.source("unused_bad", ("adas", "vr"))
        (source / "vr/respas/metadata.json").write_text("broken")
        output = self.merge(adas=source.name)
        self.assertFalse((output / "vr").exists())
        self.assertEqual(len(load_profile_results(output)[2]), 2)

    def test_invalid_sources_and_existing_output_do_not_overwrite(self):
        source = self.source("existing", ("vr",))
        before = set(self.cache.iterdir())
        for args, error in (({}, ValueError), ({"ar": source.name}, ValueError),
                            ({"vr": "missing"}, FileNotFoundError),
                            ({"vr": source.name, "output_dir": source.name}, FileExistsError)):
            with self.subTest(args=args), self.assertRaises(error):
                self.merge(**args)
            self.assertEqual(set(self.cache.iterdir()), before)
        (source / "vr/respas/resources/requests/0000/noc_summary.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            self.merge(vr=source.name)
        self.assertEqual(set(self.cache.iterdir()), before)

    def test_copy_failure_removes_only_new_output(self):
        source = self.source("copy_source", ("adas", "vr"))
        original = shutil.copytree
        calls = 0
        def copy(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                destination = Path(args[1])
                destination.mkdir()
                (destination / "partial.csv").write_text("incomplete")
                raise OSError("copy failed")
            return original(*args, **kwargs)
        before = set(self.cache.iterdir())
        with patch.object(merge_profile.shutil, "copytree", side_effect=copy):
            with self.assertRaisesRegex(OSError, "copy failed"):
                self.merge(adas=source.name, vr=source.name)
        self.assertEqual(set(self.cache.iterdir()), before)
        self.assertEqual(len(load_profile_results(source)[2]), 4)

    def test_output_cannot_be_nested_in_source_scenario(self):
        source = self.source("nested_source", ("vr",))
        with self.assertRaisesRegex(ValueError, "inside a source"):
            merge_profile.main({"vr": source, "output_dir": "nested"}, cache_dir=source / "vr")
        self.assertFalse((source / "vr/nested").exists())
        self.assertEqual(len(load_profile_results(source)[2]), 2)

    def test_cli_requires_sources_and_accepts_aliases(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            merge_profile.parse_arguments([])
        options = merge_profile.parse_arguments(["--ar-profile", "profile_9", "--vr", "/tmp/profile", "-o", "merged"])
        self.assertEqual(options["ar"], Path("profile_9"))
        self.assertEqual(options["vr"], Path("/tmp/profile"))
        self.assertEqual(options["output_dir"], "merged")


if __name__ == "__main__":
    unittest.main()
