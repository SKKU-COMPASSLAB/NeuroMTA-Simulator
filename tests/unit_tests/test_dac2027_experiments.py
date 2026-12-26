"""Single-shot matrix, spawn isolation, profile bundles and independent figures."""

from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.dac2027.common import experiment
from scripts.dac2027.common.cli import parse_profile_arguments, profile_options
from scripts.dac2027.common.execution import run_parallel_tasks
from scripts.dac2027.common.registry import FIGURES, SCENARIOS, VARIANTS, WORKLOAD_LABELS, SPATIAL_ADMISSION_POLICY, SPATIAL_RESIZE_POLICY, SPATIAL_PLACEMENT_POLICY, scheduler_variants
from scripts.dac2027.common.reporting import write_json
from scripts.dac2027.common.visualization import load_profile_results, plot_response_comparison, read_profile_csv, visualize_profile
from scripts.dac2027.common.workload import config_from_dict, get_workload, load_workload_config


def _small_builder(kind, config):
    """A cheap real graph for orchestration tests, not a model performance proxy."""
    from neuromta.system.software.api import mesh_tensor, mesh_add, mesh_store
    from neuromta.system.software.utils.descriptor import MeshMemoryType
    x = mesh_tensor(1, 4, 32, preferred_mem=MeshMemoryType.DEVICE_MEMORY)
    y = mesh_add(x, 1.)
    if kind in ("speech.pipeline", "eye.pipeline"):
        y = mesh_add(y, 2.)
    return mesh_store(y, mesh_tensor(*y.shape, preferred_mem=MeshMemoryType.DEVICE_MEMORY))


def _smoke_worker(task):
    # Patches are applied in each fresh spawned child, not inherited from the parent.
    module = get_workload(task["scenario"])
    with patch.object(module, "build_workload", _small_builder):
        if hasattr(module, "create_workload_builder"):
            with patch.object(module, "create_workload_builder", lambda config: _small_builder):
                experiment._run_case(task)
        else:
            experiment._run_case(task)


def _pid_worker(task):
    Path(task["file"]).write_text(str(os.getpid()))
    if task.get("fail"):
        raise SystemExit(7)


class DACOptionsTest(unittest.TestCase):
    def test_prefetch_reserve_cli_applies_to_every_scheduler(self):
        self.assertEqual(parse_profile_arguments([])["prefetch_cache_reserve_ratio"], 0.25)
        self.assertEqual(profile_options()["prefetch_cache_reserve_ratio"], 0.25)
        self.assertEqual(parse_profile_arguments(["--prefetch-cache-reserve-ratio", "0"])["prefetch_cache_reserve_ratio"], 0)
        options = parse_profile_arguments(["--prefetch-cache-reserve-ratio", "0.25"])
        snapshots = {name: {"config_path": "unused", "config": {}} for name in SCENARIOS}
        tasks = experiment.build_profile_tasks(options, snapshots, Path("/tmp/not-executed"))
        self.assertEqual(len(tasks), 21)
        self.assertTrue(all(task["prefetch_cache_reserve_ratio"] == 0.25 for task in tasks))
        for value in (True, None, "0.25", -1, 1.01, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "prefetch_cache_reserve_ratio"):
                profile_options({"prefetch_cache_reserve_ratio": value})

    def test_cli_modes_filters_and_config_alias(self):
        default = parse_profile_arguments([])
        self.assertEqual(default["scenarios"], SCENARIOS)
        self.assertEqual(default["schedulers"], tuple(VARIANTS))
        for tokens in (["ADAS,", "Ar"], ["adas, ar"], ["adas", "ar"]):
            self.assertEqual(parse_profile_arguments(["--disable-scenario", *tokens])["scenarios"], ("vr",))
        options = parse_profile_arguments(["--disable-scenario", "adas,ar", "--workload-config", "/tmp/vr.json", "--no-parallel"])
        self.assertEqual(options["workload_vr_config"], Path("/tmp/vr.json"))
        self.assertTrue(options["no_parallel"])
        for values in ({"disable_scenario": SCENARIOS}, {"disable_scheduler": tuple(VARIANTS)},
                       {"disable_scenario": ["bad"]}, {"max_parallel": 0},
                       {"max_parallel": 4, "no_parallel": True}, {"workload_config": "x"},
                       {"output_dir": "../old"}, {"output_dir": "/tmp/out"}, {"output_dir": "a/b"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                profile_options(values)

    def test_locality_cli_and_variants(self):
        self.assertEqual(profile_options()['spatial_locality_weight'],1)
        self.assertEqual(parse_profile_arguments([])['spatial_locality_weight'],1)
        self.assertEqual(parse_profile_arguments(['--spatial-locality-weight','0.75'])['spatial_locality_weight'],.75)
        for value in (True, None, '1', -1, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError,'locality'):
                profile_options({'spatial_locality_weight':value})
        snapshots = {name:{'config_path':'unused','config':{}} for name in SCENARIOS}
        for weight in (0, 0.75, 1, 2):
            options = profile_options({'spatial_locality_weight':weight})
            tasks = experiment.build_profile_tasks(options,snapshots,Path('/tmp/not-executed'))
            for task in tasks:
                with self.subTest(weight=weight, scheduler=task['scheduler']):
                    if task['variant']['runtime_scheduler']=='spatial':
                        expected = weight if task['scheduler'] in ('spatial_pressure','respas') else 0
                        self.assertEqual(task['variant']['locality_weight'],expected)
                    else:
                        self.assertNotIn('locality_weight',task['variant'])
        defaults = scheduler_variants()
        self.assertEqual(defaults['spatial']['locality_weight'],0)
        self.assertEqual(defaults['spatial_resizing']['locality_weight'],0)
        self.assertTrue(all('locality_weight' not in settings for settings in VARIANTS.values()))

    def test_resize_threshold_cli_and_task_snapshots(self):
        self.assertEqual(profile_options()["spatial_resize_threshold"], 0.1)
        self.assertEqual(parse_profile_arguments([])["spatial_resize_threshold"], 0.1)
        for flag in ("--spatial-resize-threshold", "--resize-threshold"):
            self.assertEqual(parse_profile_arguments([flag, "0.75"])["spatial_resize_threshold"], 0.75)
        for value in (True, None, "0.5", 0, -0.5, 1.01, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "resize_threshold"):
                profile_options({"spatial_resize_threshold": value})
        options = profile_options({"spatial_resize_threshold": 1.0})
        snapshots = {name: {"config_path": "unused", "config": {}} for name in SCENARIOS}
        tasks = experiment.build_profile_tasks(options, snapshots, Path("/tmp/not-executed"))
        for task in tasks:
            if task["variant"]["runtime_scheduler"] == "spatial":
                self.assertEqual(task["variant"]["resize_threshold"], 1.0)
            else:
                self.assertNotIn("resize_threshold", task["variant"])
        self.assertTrue(all(settings.get("resize_threshold", 0.5) == 0.5 for settings in VARIANTS.values()))

    def test_locality_is_limited_to_pressure_variants_in_runtimes_and_profiles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root/'adas.json'
            config.write_text(json.dumps(asdict(load_workload_config('adas')[0])))
            def launch(worker,tasks,*,max_parallel,on_event):
                run_parallel_tasks(_smoke_worker,tasks,max_parallel=2,on_event=on_event)
            with patch.object(experiment,'run_parallel_tasks',side_effect=launch), redirect_stdout(io.StringIO()):
                output = experiment.run_profile({'disable_scenario':['vr','ar'],
                    'disable_scheduler':['sequential','preemptive','virtual'],
                    'workload_adas_config':config,'spatial_locality_weight':0.75,
                    'spatial_resize_threshold':0.75, 'prefetch_cache_reserve_ratio':0.25},cache_dir=root)
            self.assertEqual(len(load_profile_results(output)[2]),4)
            manifest = json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['settings']['spatial_resize_threshold'],0.75)
            self.assertEqual(manifest['settings']['prefetch_cache_reserve_ratio'],0.25)
            for scheduler in ('spatial', 'spatial_resizing', 'spatial_pressure', 'respas'):
                metadata = json.loads((output/'adas'/scheduler/'metadata.json').read_text())
                self.assertEqual(metadata['prefetch_cache_reserve_ratio'],0.25)
                self.assertEqual(metadata['prefetch_packing_policy'],'stable_source_order_round_robin')
            for name in manifest['schedulers']:
                metadata = json.loads((output/'adas'/name/'metadata.json').read_text())
                expected = 0.75 if name in ('spatial_pressure','respas') else 0
                self.assertEqual(metadata['spatial_weights']['locality'],expected)
                self.assertEqual(manifest['variants'][name]['locality_weight'],expected)
                self.assertEqual(metadata['spatial_placement_policy'],SPATIAL_PLACEMENT_POLICY)
                self.assertEqual(manifest['variants'][name]['resize_threshold'],0.75)
                self.assertEqual(metadata['resize_threshold'],0.75)
                self.assertEqual(metadata['spatial_resize_policy'], SPATIAL_RESIZE_POLICY)
                self.assertEqual(metadata['spatial_admission_policy'], SPATIAL_ADMISSION_POLICY)
                rows = read_profile_csv(output/'adas'/name/'kernel_profile.csv')
                has_locality = any('endpoint_count' in json.loads(r['locality']) for r in rows if r.get('locality'))
                self.assertEqual(has_locality,expected>0)
            metadata['spatial_weights']['locality']=0
            write_json(output/'adas'/name/'metadata.json',metadata)
            with self.assertRaisesRegex(ValueError,'locality'):
                load_profile_results(output)
            # Archived bundles retain their recorded all-variant locality policy.
            manifest['spatial_placement_policy']='noc_bank_distance'
            for name in manifest['schedulers']:
                manifest['variants'][name]['locality_weight']=0.75
                path=output/'adas'/name/'metadata.json'
                metadata=json.loads(path.read_text())
                metadata['spatial_placement_policy']='noc_bank_distance'
                metadata['spatial_weights']['locality']=0.75
                write_json(path,metadata)
            write_json(output/'manifest.json',manifest)
            self.assertEqual(len(load_profile_results(output)[2]),4)

    def test_single_shot_configs_and_removed_fields(self):
        for scenario, size in zip(SCENARIOS, (3, 2, 5)):
            config, path = load_workload_config(scenario)
            module = get_workload(scenario)
            self.assertEqual(json.loads(path.read_text()), json.loads(json.dumps(asdict(config))))
            rows = module.build_requests(config)
            self.assertEqual(len(rows), size)
            self.assertEqual(len({r["workload_id"] for r in rows}), size)
            self.assertTrue(all(r["arrival_ms"] == 0 and r["workload_id"].endswith(".0") for r in rows))
            for old in ("arrival_mode", "periods_ms", "start_offsets_ms", "requests"):
                with self.subTest(scenario=scenario, old=old), self.assertRaises(ValueError):
                    config_from_dict(scenario, {old: 1})
            self.assertIsNone(config_from_dict(scenario, {"slo_ms": None}).slo_ms)
        self.assertEqual(load_workload_config("adas")[0].object_batch_size, 4)

    def test_atomic_directory_names_and_disabled_config_not_loaded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(experiment.allocate_profile_directory(cache_dir=root).name, "profile_0")
            self.assertEqual(experiment.allocate_profile_directory(cache_dir=root).name, "profile_1")
            with self.assertRaises(FileExistsError):
                experiment.allocate_profile_directory("profile_0", cache_dir=root)
            original = Path.cwd()
            try:
                os.chdir(root)
                result = experiment.allocate_profile_directory("named", cache_dir=original / temporary)
            finally:
                os.chdir(original)
            self.assertEqual(result, root / "named")
            with patch.object(experiment, "run_parallel_tasks") as launch:
                def finish(worker, tasks, *, max_parallel, on_event):
                    self.assertEqual(max_parallel, 32)
                    self.assertEqual(len(tasks), 7)
                    for task in tasks:
                        on_event(task, "failed", 1, 1)
                launch.side_effect = finish
                with self.assertRaises(RuntimeError):
                    experiment.run_profile({"disable_scenario": ["adas", "ar"], "workload_ar_config": "/missing/config"}, cache_dir=root)
                path = root / "profile_2"
            self.assertTrue((path / "manifest.json").exists())
            before = set(root.iterdir())
            with self.assertRaises(ValueError):
                experiment.run_profile({"workload_ar_config": "/missing/config"}, cache_dir=root)
            self.assertEqual(set(root.iterdir()), before)

    def test_spawn_pid_failure_and_serial_modes(self):
        for limit in (1, 2, None):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as temporary:
                tasks = [{"name": str(i), "file": str(Path(temporary) / str(i))} for i in range(3)]
                events = []
                run_parallel_tasks(_pid_worker, tasks, max_parallel=limit, on_event=lambda *event: events.append(event))
                self.assertEqual(len({Path(t["file"]).read_text() for t in tasks}), 3)
                self.assertEqual(sum(e[1] == "completed" for e in events), 3)
        with tempfile.TemporaryDirectory() as temporary:
            tasks = [{"name": str(i), "file": str(Path(temporary) / str(i)), "fail": i == 1} for i in range(3)]
            events = []
            with self.assertRaises(RuntimeError):
                run_parallel_tasks(_pid_worker, tasks, max_parallel=1, on_event=lambda *event: events.append(event))
            self.assertEqual([e[1] for e in events], ["running", "completed", "running", "failed"])
            self.assertFalse(Path(tasks[2]["file"]).exists())

    def test_profile_process_mode_forwarding(self):
        for mode, expected in (({}, 32), ({"no_parallel": True}, 1), ({"no_process_limit": True}, None), ({"max_parallel": 8}, 8)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                def launch(worker, tasks, *, max_parallel, on_event):
                    self.assertEqual(max_parallel, expected)
                    raise RuntimeError("stop before simulation")
                with patch.object(experiment, "run_parallel_tasks", launch), self.assertRaises(RuntimeError):
                    experiment.run_profile(mode, cache_dir=temporary)


class DACResponseVisualizationTest(unittest.TestCase):
    def test_ablation_speedup_uses_task_baselines_without_total(self):
        import matplotlib.figure
        series = ('spatial', 'respas')
        results = {('vr', 'spatial'): {'hand.track': 8., 'eye.pipeline': 4.},
                   ('vr', 'respas'): {'hand.track': 4., 'eye.pipeline': 8.}}
        captured = []
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(matplotlib.figure.Figure, 'savefig', lambda figure, *args, **kwargs: captured.append(figure)):
                paths = plot_response_comparison(root, {}, results, 'fig_2_ablation_study', series, baseline='spatial')
            axes = captured[0].axes[0]
            self.assertEqual([bar.get_height() for bar in axes.patches], [1., 1., 2., .5])
            self.assertEqual([tick.get_text() for tick in axes.get_xticklabels()], ['HT', 'ES/GE'])
            self.assertEqual(list(axes.lines[0].get_ydata()), [1, 1])
            self.assertAlmostEqual(axes.get_ylim()[1], 2.24)
            # Missing baselines must not produce fabricated speedups or stale figures.
            for path in paths:
                path.touch()
            with redirect_stdout(io.StringIO()):
                missing = plot_response_comparison(root, {}, {('vr', 'respas'): results['vr', 'respas']},
                                                  'fig_2_ablation_study', series, baseline='spatial')
            self.assertEqual(missing, [])
            self.assertTrue(all(not path.exists() for path in paths))


class DACBundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        paths = {}
        for scenario in SCENARIOS:
            config = asdict(load_workload_config(scenario)[0])
            config.update(ccg_ops_per_seconds="4TOPS", slo_ms=None,
                          icnt_channel_speedup=2, icnt_injection_speedup=3, icnt_egress_speedup=4)
            # Hardware may differ across scenarios, but must match within one scenario.
            if scenario == "vr":
                config["device_config"] = "large"
            path = root / f"{scenario}.json"
            path.write_text(json.dumps(config))
            paths[f"workload_{scenario}_config"] = path
        cls.config_paths = paths
        def launch(worker, tasks, *, max_parallel, on_event):
            cls.requested_limit = max_parallel
            cls.task_count = len(tasks)
            run_parallel_tasks(_smoke_worker, tasks, max_parallel=4, on_event=on_event)
        with patch.object(experiment, "run_parallel_tasks", side_effect=launch), redirect_stdout(io.StringIO()):
            cls.output = experiment.run_profile(paths, cache_dir=root)
        cls.manifest = json.loads((cls.output / "manifest.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_mesh_policy_metadata_and_legacy_bundles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = json.loads(json.dumps(self.manifest))
            for case in manifest["cases"]:
                case["status"] = "completed" if (case["scenario"],case["scheduler"]) == ("ar","respas") else "pending"
            case_dir = root / "ar/respas"
            case_dir.mkdir(parents=True)
            for name in ("metadata.json","workload_profile.csv"):
                shutil.copy(self.output/"ar/respas"/name,case_dir/name)
            write_json(root/"manifest.json",manifest)
            self.assertEqual(len(load_profile_results(root)[2]),1)
            metadata=json.loads((case_dir/"metadata.json").read_text())
            current_policy = manifest["spatial_resize_policy"]
            metadata["spatial_admission_policy"] = "incorrect"
            write_json(case_dir/"metadata.json",metadata)
            with self.assertRaisesRegex(ValueError,"admission"):
                load_profile_results(root)
            # Saved area-fallback runs retain their own recorded policy identity.
            manifest["spatial_resize_policy"] = metadata["spatial_resize_policy"] = "bounded_area_shapes"
            metadata["spatial_admission_policy"] = SPATIAL_ADMISSION_POLICY
            write_json(root/"manifest.json",manifest); write_json(case_dir/"metadata.json",metadata)
            self.assertEqual(len(load_profile_results(root)[2]),1)
            # Archived full-area-first results keep their recorded sizing semantics.
            manifest["spatial_resize_policy"] = metadata["spatial_resize_policy"] = "full_area_first_bounded_shapes"
            metadata["spatial_admission_policy"] = SPATIAL_ADMISSION_POLICY
            write_json(root/"manifest.json",manifest); write_json(case_dir/"metadata.json",metadata)
            self.assertEqual(len(load_profile_results(root)[2]),1)
            metadata.pop("spatial_admission_policy")
            manifest.pop("spatial_admission_policy")
            manifest["spatial_resize_policy"] = metadata["spatial_resize_policy"] = "bounded_axis_shrink"
            write_json(root/"manifest.json",manifest); write_json(case_dir/"metadata.json",metadata)
            self.assertEqual(len(load_profile_results(root)[2]),1)
            manifest["spatial_resize_policy"] = metadata["spatial_resize_policy"] = current_policy
            manifest["spatial_admission_policy"] = metadata["spatial_admission_policy"] = SPATIAL_ADMISSION_POLICY
            write_json(root/"manifest.json",manifest)
            metadata["resize_threshold"] = .75
            write_json(case_dir/"metadata.json",metadata)
            with self.assertRaisesRegex(ValueError,"threshold"):
                load_profile_results(root)
            # An old bundle stays old; missing settings are never inferred as 0.5.
            manifest.pop("spatial_placement_policy")
            manifest.pop("spatial_admission_policy")
            metadata.pop("spatial_admission_policy")
            manifest["settings"].pop("spatial_locality_weight")
            for settings in manifest["variants"].values(): settings.pop("locality_weight",None)
            metadata.pop("spatial_placement_policy"); metadata.pop("spatial_locality_model")
            metadata["spatial_weights"].pop("locality")
            manifest.pop("compiler_mesh_policy"); manifest.pop("spatial_resize_policy")
            for settings in manifest["variants"].values(): settings.pop("resize_threshold",None)
            for key in ("compiler_mesh_policy","spatial_resize_policy","resize_threshold"): metadata.pop(key)
            write_json(root/"manifest.json",manifest); write_json(case_dir/"metadata.json",metadata)
            self.assertEqual(len(load_profile_results(root)[2]),1)
            metadata["compiler_mesh_policy"]="integer_dimensions"
            write_json(case_dir/"metadata.json",metadata)
            with self.assertRaisesRegex(ValueError,"compiler mesh policy"):
                load_profile_results(root)

    def test_21_cases_70_responses_and_profile_only(self):
        self.assertEqual((self.requested_limit, self.task_count), (32, 21))
        self.assertEqual(self.manifest["actual_parallelism"], 21)
        self.assertEqual(self.manifest["status"], "completed")
        self.assertEqual(len({case["pid"] for case in self.manifest["cases"]}), 21)
        rows = read_profile_csv(self.output / "response_times.csv")
        self.assertEqual(len(rows), 70)
        self.assertEqual(len({(r["scenario"], r["scheduler"], r["workload_id"]) for r in rows}), 70)
        self.assertTrue(all(int(r["arrival_cycle"]) == 0 for r in rows))
        self.assertEqual(len(read_profile_csv(self.output / "request_utilization.csv")), 70)
        self.assertFalse(list(self.output.glob("*.png")))
        for row in read_profile_csv(self.output / "request_utilization.csv"):
            self.assertTrue((self.output / row["resource_dir"] / "ccg_summary.csv").is_file())
        _, _, values = load_profile_results(self.output)
        self.assertEqual(len(values), 21)
        for case in self.manifest["cases"]:
            directory = self.output / case["directory"]
            metadata = json.loads((directory / "metadata.json").read_text())
            resource_config = json.loads((directory / "resources/config.json").read_text())
            for name, rate, field in (("icnt_channel_speedup", 2, "lightweight_flits_per_cycle_per_channel"),
                                      ("icnt_injection_speedup", 3, "lightweight_injection_flits_per_cycle"),
                                      ("icnt_egress_speedup", 4, "lightweight_egress_flits_per_cycle")):
                self.assertEqual(self.manifest["scenarios"][case["scenario"]]["config"][name], rate)
                self.assertEqual(metadata["hardware"][name], rate)
                self.assertEqual(resource_config["noc"][field], rate)

    def test_figures_bar_values_titles_and_saved_settings(self):
        import matplotlib.figure
        for path in self.config_paths.values():
            path.unlink(missing_ok=True)
        captured = {}
        save = matplotlib.figure.Figure.savefig
        def record(figure, path, **kwargs):
            self.assertEqual(kwargs['bbox_inches'], None if Path(path).name.startswith('fig_') else 'tight')
            self.assertEqual(kwargs['pad_inches'], 0)
            captured[Path(path).name] = figure
            return save(figure, path, **kwargs)
        with patch.object(matplotlib.figure.Figure, "savefig", record):
            paths = visualize_profile(self.output)
        self.assertEqual(len(paths), 10)
        for filename, series in FIGURES.items():
            figure = captured[f"{filename}.png"]
            self.assertEqual(tuple(figure.get_size_inches()), (7, 2))
            self.assertTrue(all(text.get_fontsize() == 10 for text in figure.legends[0].get_texts()))
            self.assertEqual([ax.get_xlabel() for ax in figure.axes], [s.upper() for s in SCENARIOS])
            self.assertEqual([len(ax.patches) for ax in figure.axes], [12, 8, 20])
            speedup = filename == 'fig_2_ablation_study'
            self.assertEqual([ax.get_ylabel() for ax in figure.axes], ['Speedup (×)' if speedup else 'Response time (ms)', '', ''])
            self.assertTrue(all(ax.get_title() == "" for ax in figure.axes))
            self.assertFalse(figure._suptitle)
            for ax, scenario in zip(figure.axes, SCENARIOS):
                self.assertEqual(ax.xaxis.label.get_fontsize(), 10)
                self.assertEqual(ax.yaxis.label.get_fontsize(), 10)
                self.assertTrue(all(tick.get_fontsize() == 10 for tick in ax.get_xticklabels() + ax.get_yticklabels()))
                kinds = list(self.manifest["scenarios"][scenario]["workloads"])
                _, _, results = load_profile_results(self.output)
                expected = []
                for name in series:
                    responses = results[scenario, name]
                    values = [responses[kind] for kind in kinds]
                    if speedup:
                        reference = results[scenario, 'spatial']
                        reference_values = [reference[kind] for kind in kinds]
                        values = [base / value for base, value in zip(reference_values, values)]
                    expected.extend(values)
                self.assertEqual([p.get_height() for p in ax.patches], expected)
                self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], list(WORKLOAD_LABELS[scenario].values()))
                self.assertTrue(any(tick.get_visible() for tick in ax.get_yticklabels()))
                self.assertEqual(len(ax.get_shared_y_axes().get_siblings(ax)), 1)
                maximum = max(expected)
                self.assertAlmostEqual(ax.get_ylim()[1], max(1e-6, maximum * 1.12))
        # The saved-result entry point does not import torch or any neuromta module.
        code = "from scripts.dac2027.common.visualization import load_profile_results; import sys; load_profile_results(sys.argv[1]); assert 'torch' not in sys.modules; assert not any(n.startswith('neuromta') for n in sys.modules)"
        subprocess.run([sys.executable, "-c", code, str(self.output)], check=True)

    def test_partial_cases_and_corruption(self):
        manifest = json.loads((self.output / "manifest.json").read_text())
        original = json.loads(json.dumps(manifest))
        try:
            for case in manifest["cases"]:
                if (case["scenario"], case["scheduler"]) != ("ar", "spatial"):
                    case["status"] = "failed"
            write_json(self.output / "manifest.json", manifest)
            paths = visualize_profile(self.output)
            self.assertEqual([p.name for p in paths], ["fig_2_ablation_study.png", "fig_2_ablation_study.pdf",
                "ccg_utilization.png", "ccg_utilization.pdf", "noc_utilization.png", "noc_utilization.pdf",
                "dma_utilization.png", "dma_utilization.pdf"])
            _, _, values = load_profile_results(self.output)
            self.assertEqual(set(values), {("ar", "spatial")})
            path = self.output / "ar/spatial/workload_profile.csv"
            contents = path.read_text()
            path.write_text(contents + contents.splitlines()[1] + "\n")
            try:
                with self.assertRaises(ValueError):
                    load_profile_results(self.output)
            finally:
                path.write_text(contents)
        finally:
            write_json(self.output / "manifest.json", original)

    def test_failed_profile_preserves_completed_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "adas.json"
            config.write_text(json.dumps(self.manifest["scenarios"]["adas"]["config"]))
            def fail_after_first(worker, tasks, *, max_parallel, on_event):
                shutil.copytree(self.output / "adas/sequential", tasks[0]["output_dir"])
                on_event(tasks[0], "completed", 1, 0)
                on_event(tasks[1], "failed", 2, 7)
                raise RuntimeError("child failed")
            with patch.object(experiment, "run_parallel_tasks", fail_after_first), self.assertRaises(RuntimeError):
                experiment.run_profile({"disable_scenario": ["vr", "ar"], "disable_scheduler": [name for name in VARIANTS if name not in ("sequential", "preemptive")], "workload_adas_config": config}, cache_dir=root)
            output = root / "profile_0"
            _, manifest, values = load_profile_results(output)
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual([case["status"] for case in manifest["cases"]], ["completed", "failed"])
            self.assertEqual(set(values), {("adas", "sequential")})
            self.assertEqual(len(read_profile_csv(output / "response_times.csv")), 3)

    def test_visualization_without_resource_or_root_csv(self):
        # Only response files/metadata are needed. Hide one interval file temporarily.
        path = self.output / "ar/respas/request_utilization.csv"
        hidden = path.with_suffix(".hidden")
        path.rename(hidden)
        try:
            load_profile_results(self.output)
        finally:
            hidden.rename(path)


if __name__ == "__main__":
    unittest.main()
