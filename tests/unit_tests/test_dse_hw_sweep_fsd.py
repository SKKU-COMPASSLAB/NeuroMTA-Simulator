"""DSE E0 staged sweep: parameters, plans, worker, preflight, aggregation, and plotting."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.dse import e0_hw_sweep_fsd as e0
from scripts.dse import device_setup_dse
from scripts.dse.device_setup_dse import DEVICE_CONFIGS, DeviceConfigType
from scripts.dse.hw_params_dse import PARAMS, build_config, dma_tile_coords, hardware_values, parse_value
from scripts.dse.plan_dse import load_plan, parse_assignment, resolve_stage
from scripts.dse.reporting_dse import format_report, knee_points, minimal_points
from scripts.dse.scenario_dse import PRESETS, Scenario, build_stream_workload, parse_stream
from scripts.experiments.common.reporting import write_csv
from scripts.experiments.common.runtime_setup import SCHEDULERS
from scripts.experiments.common.visualization import read_profile_csv


CLOCK_HZ = 1_000_000_000
# Two streams: two camera requests (SLO 50 ms) and one driver request (SLO 25 ms).
SCENARIO = Scenario("pair", (parse_stream("camera.det:count=2,period=0,share=1"),
                             parse_stream("driver.monitor:share=1")))
# LARGE places DMA tiles on CCG column 17 (stride=(2, 17) over an 8x18 mesh); see scripts/dse/doc_hw_sweep.md.
BROKEN_DEVICES = {"large"}


def _latency_ms(task, index):
    """Synthetic latency: hardware term, queueing by request order, scheduler offset."""
    base = 300 / (task["ccg_ops_per_second"] / 1e9) + 40 / task["noc_flit_bytes"] + 8 / task["dma_cores"] - 1
    return base * (0.5 + 0.25 * index) + SCHEDULERS.index(task["scheduler"])


def _fake_run_parallel_tasks(worker, tasks, *, max_parallel=4):
    """Write the per-task files simulate_workloads would produce, without simulating."""
    for task in tasks:
        directory = Path(task["output_dir"])
        (directory / "resources").mkdir(parents=True, exist_ok=True)
        requests = Scenario.from_dict(task["scenario"]).requests()
        latencies = [_latency_ms(task, index) for index in range(len(requests))]
        completion = round(max(latencies) * CLOCK_HZ / 1000)
        write_csv(directory / "workload_profile.csv", [{
            "workload_id": r["workload_id"], "workload_kind": r["stream"], "arrival_cycle": 0,
            "response_ms": latency, "initial_wait_cycles": 1000 * index, "kernel_count": 159}
            for index, (r, latency) in enumerate(zip(requests, latencies))])
        write_csv(directory / "request_utilization.csv", [{
            "workload_id": r["workload_id"], "ccg_utilization_percent": 40 + index,
            "noc_utilization_percent": 2, "dma_utilization_percent": 8} for index, r in enumerate(requests)])
        write_csv(directory / "resources" / "ccg_summary.csv", [{"utilization": 0.5}, {"utilization": 0.25}])
        for target, average in (("noc", 1), ("dma", 3)):
            write_csv(directory / "resources" / f"{target}_summary.csv",
                      [{"peak_bytes_per_cycle": 10, "avg_bytes_per_cycle": average}])
        (directory / "metadata.json").write_text(json.dumps({
            "experiment": e0.EXPERIMENT, "scheduler": task["scheduler"], "clock_hz": CLOCK_HZ,
            "completion_cycle": completion, "compile_wall_seconds": 0.1, "simulation_wall_seconds": 1.0}))


def _same_config(test, built, base, path):
    """Compare two configs attribute by attribute, recursing into nested config objects."""
    for key, value in vars(base).items():
        other = vars(built)[key]
        if hasattr(value, "__dict__"):
            _same_config(test, other, value, f"{path}.{key}")
        else:
            test.assertEqual(other, value, f"{path}.{key}")


def _write_plan(directory, **changes):
    plan = {"name": "toy", "scenario": "camera_single", "devices": ["sweep_1", "sweep_2"],
            "stages": [
                {"name": "a", "sweep": {"ccg_ops": {"sweep_1": ["4GOPS", "8GOPS"], "sweep_2": ["2GOPS"]}},
                 "chosen": {"ccg_ops": {"sweep_1": "8GOPS", "sweep_2": None}}},
                {"name": "b", "sweep": {"flit": ["8B", "16B"]}, "fixed": {"dma_ch": 4}},
                {"name": "c", "sweep": {"dma_ch": [1, 2], "dma_cores": {"sweep_1": [2, 8], "sweep_2": [16]}}}]}
    plan.update(changes)
    path = Path(directory) / "toy.json"
    path.write_text(json.dumps(plan))
    return path


def _quiet():
    return redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO())


class HardwareParamsTest(unittest.TestCase):
    def test_rebuilt_base_devices_match_the_registry(self):
        for device in e0.DEVICE_NAMES:
            with self.subTest(device=device):
                if device in BROKEN_DEVICES:
                    with self.assertRaisesRegex(ValueError, "both a CCG and a DMA core"):
                        build_config(device)
                    continue
                built, base = build_config(device), DEVICE_CONFIGS[DeviceConfigType(device)]
                for key in base:
                    _same_config(self, built[key], base[key], f"{device}.{key}")

    def test_dma_core_formula_and_overrides_on_a_rebuilt_copy(self):
        self.assertEqual(dma_tile_coords((4, 6), 2), [(0, 0), (0, 5)])
        self.assertEqual(dma_tile_coords((4, 6), 4), [(0, 0), (0, 5), (3, 0), (3, 5)])
        self.assertEqual(len(dma_tile_coords((4, 6), 8)), 8)
        self.assertEqual([c[0] for c in dma_tile_coords((8, 10), 8)[::2]], [0, 2, 4, 6])
        self.assertEqual(len(dma_tile_coords((8, 10), 16)), 16)
        for shape, count in (((4, 6), 6), ((4, 6), 16), ((8, 10), 12), ((4, 6), 1)):
            with self.subTest(shape=shape, count=count), self.assertRaises(ValueError):
                dma_tile_coords(shape, count)

        base = DEVICE_CONFIGS[DeviceConfigType.SWEEP_1]
        before = hardware_values(base)
        config = build_config("sweep_1", {"ccg_ops": "16GOPS", "flit": "8B", "dma_ch": 2, "dma_cores": "4"})
        self.assertEqual(hardware_values(config), {**before, "ccg_ops_per_second": 16e9, "noc_flit_bytes": 8,
                                                   "dma_ch_per_instance": 2, "dma_cores": 4})
        self.assertEqual(hardware_values(base), before)
        system, memory = config["global_config"], config["mem_config"]
        self.assertEqual((memory.n_instance, len(memory._instance_dma_map)), (4, 4))
        self.assertEqual(config["icnt_config"]._core_id_to_coord_map[system.dma_tile_ids[-1]], (3, 5))
        self.assertEqual(len(system.ccg_tile_ids), 16)
        for name, value in (("dma_ch", 1.5), ("flit", "0B"), ("ccg_ops", "fast"), ("unknown", 1)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                parse_value(name, value)


class PlanTest(unittest.TestCase):
    def test_stages_inherit_chosen_values_and_cli_overrides(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan = load_plan(_write_plan(temporary), e0.DEVICE_NAMES)
            first = resolve_stage(plan, "a", ("sweep_1", "sweep_2"))
            self.assertEqual(first["sweep_1"], {"fixed": {}, "sweep": {"ccg_ops": [4e9, 8e9]}})
            self.assertEqual(first["sweep_2"]["sweep"], {"ccg_ops": [2e9]})
            # sweep_1 inherits its chosen rate; sweep_2 has none yet.
            self.assertEqual(resolve_stage(plan, "b", ("sweep_1",))["sweep_1"],
                             {"fixed": {"ccg_ops": 8e9, "dma_ch": 4}, "sweep": {"flit": [8, 16]}})
            with self.assertRaisesRegex(ValueError, r"sweep_2: ccg_ops \(swept in stage a\)") as context:
                resolve_stage(plan, "b", ("sweep_1", "sweep_2"))
            self.assertIn("--fix sweep_2:ccg_ops=VALUE", str(context.exception))
            second = resolve_stage(plan, "b", ("sweep_1", "sweep_2"), fix=[parse_assignment("sweep_2:ccg_ops=4GOPS")])
            self.assertEqual(second["sweep_2"]["fixed"]["ccg_ops"], 4e9)
            # Stage c needs flit from stage b too; shared --fix, device-specific --fix wins, --fix drops an axis.
            third = resolve_stage(plan, "c", ("sweep_1", "sweep_2"), sweep=[parse_assignment("sweep_1:dma_ch=1,4")],
                                  fix=[parse_assignment(t) for t in ("flit=16B", "sweep_2:flit=32B",
                                                                     "sweep_2:ccg_ops=2GOPS", "sweep_2:dma_cores=4")])
            # Stage b's own "fixed" applies to stage b only; only "chosen" values carry forward.
            self.assertEqual(third["sweep_1"], {"fixed": {"ccg_ops": 8e9, "flit": 16},
                                                "sweep": {"dma_ch": [1, 4], "dma_cores": [2, 8]}})
            self.assertEqual(third["sweep_2"], {"fixed": {"ccg_ops": 2e9, "flit": 32, "dma_cores": 4},
                                                "sweep": {"dma_ch": [1, 2]}})
            for kwargs in ({"fix": [parse_assignment("flit=8B")], "sweep": [parse_assignment("flit=4B,8B")]},
                           {"fix": [parse_assignment("flit=8B,16B")]},
                           {"fix": [parse_assignment("medium:flit=8B")]}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    resolve_stage(plan, "a", ("sweep_1",), **kwargs)
            with self.assertRaisesRegex(ValueError, "Unknown stage"):
                resolve_stage(plan, "z", ("sweep_1",))

    def test_invalid_plans_are_rejected_on_load(self):
        broken = (
            {"devices": ["sweep_9"]},
            {"stages": [{"name": "a", "sweep": {"ccg_ops": ["4GOPS", "4000MOPS"]}}]},
            {"stages": [{"name": "a", "sweep": {"warp": [1]}}]},
            {"stages": [{"name": "a", "sweep": {"ccg_ops": {"medium": ["4GOPS"]}}}]},
            {"stages": [{"name": "a"}, {"name": "a"}]},
            {"stages": [{"name": "a", "chosen": {"flit": "huge"}}]},
            {"stages": [{"name": "a", "extra": 1}]},
            {"stages": []},
        )
        with tempfile.TemporaryDirectory() as temporary:
            for changes in broken:
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    load_plan(_write_plan(temporary, **changes), e0.DEVICE_NAMES)
            with self.assertRaisesRegex(ValueError, "camera_stages"):
                load_plan("missing_plan", e0.DEVICE_NAMES)

    def test_bundled_camera_plan_matches_the_requested_stages(self):
        plan = load_plan("camera_stages", e0.DEVICE_NAMES)
        devices = ("sweep_1", "sweep_2")
        first = resolve_stage(plan, "s1_ccg", devices)
        self.assertEqual(first["sweep_1"]["sweep"], {"ccg_ops": [4e9, 8e9, 16e9, 32e9]})
        self.assertEqual(first["sweep_2"]["sweep"], {"ccg_ops": [2e9, 4e9, 8e9, 16e9]})
        fix = [parse_assignment(t) for t in ("ccg_ops=8GOPS", "flit=16B")]
        self.assertEqual(resolve_stage(plan, "s2_flit", devices, fix=fix[:1])["sweep_2"]["sweep"],
                         {"flit": [4, 8, 16, 32, 64, 128]})
        third = resolve_stage(plan, "s3_dma", devices, fix=fix)
        self.assertEqual(third["sweep_1"]["sweep"], {"dma_ch": [1, 2, 4, 8, 16], "dma_cores": [2, 4, 8]})
        self.assertEqual(third["sweep_2"]["sweep"]["dma_cores"], [2, 4, 8, 16])
        self.assertEqual(third["sweep_2"]["fixed"], {"ccg_ops": 8e9, "flit": 16})


class HardwareSweepTest(unittest.TestCase):
    def test_cli_resolves_plan_stages_and_dispatches(self):
        args = e0.parse_args([])
        self.assertEqual((args.device_configs, [p["point"] for p in args.points]), (("sweep_1",), ["sweep_1_base"]))
        self.assertEqual(args.workload, PRESETS["camera_single"])
        args = e0.parse_args(["--plan", "camera_stages", "--stage", "s1_ccg"])
        self.assertEqual(args.device_configs, ("sweep_1", "sweep_2"))
        self.assertEqual([p["point"] for p in args.points[:4]],
                         [f"sweep_1_ccg_ops{v}GOPS" for v in (4, 8, 16, 32)])
        self.assertEqual([p["ccg_ops_per_second"] for p in args.points[4:]], [2e9, 4e9, 8e9, 16e9])
        self.assertEqual({p["noc_flit_bytes"] for p in args.points}, {32})
        self.assertEqual(args.output_dir, e0.CACHE_DIR / "camera_stages" / "s1_ccg")
        self.assertEqual(args.stage_info["stage"], "s1_ccg")
        args = e0.parse_args(["--plan", "camera_stages", "--stage", "s3_dma", "--device-configs", "sweep_1",
                              "--fix", "sweep_1:ccg_ops=8GOPS", "--fix", "sweep_2:ccg_ops=4GOPS",
                              "--fix", "flit=16B", "-o", "/tmp/e0_custom", "--scenario", "fsd_burst"])
        self.assertEqual(len(args.points), 15)
        self.assertEqual(args.points[1]["point"], "sweep_1_dma_ch1_dma_cores4")
        self.assertEqual((args.points[-1]["dma_ch_per_instance"], args.points[-1]["dma_cores"],
                          args.points[-1]["ccg_ops_per_second"]), (16, 8, 8e9))
        self.assertEqual((args.output_dir, args.workload), (Path("/tmp/e0_custom"), PRESETS["fsd_burst"]))
        points = e0.parse_args(["--device-configs", "medium", "small", "--sweep", "ccg_ops=1TOPS,500MOPS",
                                "--fix", "flit=64B"]).points
        self.assertEqual([p["point"] for p in points],
                         ["medium_ccg_ops500MOPS", "medium_ccg_ops1TOPS", "small_ccg_ops500MOPS",
                          "small_ccg_ops1TOPS"])
        self.assertEqual({p["noc_flit_bytes"] for p in points}, {64})
        for argv in (["--device-configs", "unknown"], ["--device-configs", "small", "small"],
                     ["--sweep", "ccg_ops=5GOPS,5000MOPS"], ["--sweep", "ccg_ops=fast"], ["--sweep", "flit=0B"],
                     ["--sweep", "warp=1"], ["--sweep", "dma_cores=6"], ["--fix", "flit"],
                     ["--plan", "camera_stages"], ["--stage", "s1_ccg"],
                     ["--plan", "camera_stages", "--stage", "s2_flit"],
                     ["--plan", "camera_stages", "--stage", "s1_ccg", "--device-configs", "medium"],
                     ["--scenario", "fsd_burst", "--stream", "camera.det"], ["--scenario", "unknown"],
                     ["--stream", "camera.det:batch=0"], ["--knee-percent", "-1"], ["--parallel-configs", "0"]):
            out, err = _quiet()
            with self.subTest(argv=argv), self.assertRaises(SystemExit), out, err:
                e0.parse_args(argv)
        with patch.object(e0, "main") as main, patch.object(e0, "visualize") as visualize:
            e0.run(["-o", "/tmp/e0_saved", "--skip-main", "--visualize"])
            main.assert_not_called()
            visualize.assert_called_once_with(Path("/tmp/e0_saved"))
            with redirect_stdout(io.StringIO()) as stdout:
                e0.run(["--list-models"])
                e0.run(["--list-params"])
                e0.run(["--plan", "camera_stages", "--stage", "s2_flit", "--fix", "ccg_ops=8GOPS", "--dry-run",
                        "--parallel-configs", "4", "--max-parallel", "100"])
            main.assert_not_called()
            e0.run(["--sweep", "ccg_ops=8GOPS", "--knee-percent", "10", "--schedulers", "spatial",
                    "--parallel-configs", "3"])
            self.assertEqual(main.call_args.args[-2:], (10, 3))
            self.assertEqual(main.call_args.args[5], e0.DEFAULT_MAX_PARALLEL)
        text = stdout.getvalue()
        self.assertIn("lane.seg", text)
        self.assertIn("Base sweep_1 (NoC 4x6): ccg_ops=4 GOPS, flit=32 B, dma_ch=16 ch, dma_cores=8 DMA", text)
        self.assertIn("Stage s2_flit of plan camera_stages", text)
        self.assertIn("sweep: flit = 4 B, 8 B, 16 B, 32 B, 64 B, 128 B", text)
        self.assertIn("fixed: ccg_ops=8 GOPS", text)
        self.assertIn("12 point(s) x 4 scheduler(s) = 48 simulation(s)", text)
        self.assertIn("Parallel: 16 process(es) at once (--parallel-configs 4 x 4 scheduler(s), --max-parallel 100)",
                      text)
        self.assertIn("Preflight passed.", text)

    def test_points_of_every_device_share_one_bounded_process_pool(self):
        self.assertEqual(e0.concurrency(4, 4), min(16, e0.DEFAULT_MAX_PARALLEL))
        self.assertEqual(e0.concurrency(8, 4, None, 128), 32)
        self.assertEqual(e0.concurrency(8, 4, 4, 128), 16)      # 4 configs x 4 schedulers
        self.assertEqual(e0.concurrency(8, 4, 20, 128), 32)     # more configs than points
        self.assertEqual(e0.concurrency(8, 4, 4, 10), 10)       # --max-parallel caps
        self.assertEqual(e0.concurrency(3, 1, 2, 128), 2)
        points = (e0.sweep_points("sweep_1", {"ccg_ops": ["4GOPS", "8GOPS"]})
                  + e0.sweep_points("sweep_2", {"ccg_ops": ["2GOPS", "4GOPS"]}))
        launched = []

        def record(worker, tasks, *, max_parallel):
            launched.append((max_parallel, [(t["point"], t["scheduler"]) for t in tasks]))
            _fake_run_parallel_tasks(worker, tasks)

        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(e0, "run_parallel_tasks", side_effect=record), redirect_stdout(io.StringIO()):
            rows, _ = e0.main(PRESETS["camera_single"], points, output_dir=temporary, parallel_configs=2,
                              max_parallel=64)
            manifest = json.loads((Path(temporary) / "manifest.json").read_text())
        (jobs, order), = launched
        self.assertEqual(jobs, 8)
        # One pool for both devices; 64-CCG sweep_2 points start first, all schedulers of a point together.
        self.assertEqual(order[:4], [("sweep_2_ccg_ops2GOPS", s) for s in SCHEDULERS])
        self.assertEqual(order[8:12], [("sweep_1_ccg_ops4GOPS", s) for s in SCHEDULERS])
        # Results keep point order regardless of launch order.
        self.assertEqual([r["point"] for r in rows[::4]], [p["point"] for p in points])
        self.assertEqual((manifest["parallel_configs"], manifest["parallel_jobs"]), (2, 8))
        with self.assertRaises(ValueError):
            e0.main(PRESETS["camera_single"], points, parallel_configs=0)

    def test_worker_runs_the_whole_scenario_on_the_rebuilt_device(self):
        from scripts.experiments.common import simulation

        scenario = PRESETS["fsd_periodic"]
        point = e0.sweep_points("sweep_1", {"dma_cores": [4]}, {"ccg_ops": "8GOPS", "flit": "4B", "dma_ch": 2})[0]
        task = json.loads(json.dumps({**point, "scenario": scenario.to_dict()}))  # as a spawned worker sees it
        seen = {}

        def simulate(task, output_dir, **kwargs):
            # simulate_workloads builds the device through this module-level name.
            seen["create_device"] = simulation.create_device
            seen["device"] = device_setup_dse.DEVICE_CONFIGS[kwargs["device_config"]]
            seen.update(kwargs)
            return "done"

        # The common registry has no DSE enum members, so its create_device would reject them.
        self.assertNotIn(DeviceConfigType.SWEEP_1, simulation.create_device.__globals__["DEVICE_CONFIGS"])
        with patch.dict(device_setup_dse.DEVICE_CONFIGS), \
                patch.object(simulation, "create_device", simulation.create_device), \
                patch.object(simulation, "simulate_workloads", side_effect=simulate):
            self.assertEqual(e0._simulate_case(task, Path("/tmp/e0_case")), "done")
        self.assertIs(seen["create_device"], device_setup_dse.create_device)
        self.assertEqual(hardware_values(seen["device"]), {**hardware_values(build_config("sweep_1")),
                                                           "ccg_ops_per_second": 8e9, "noc_flit_bytes": 4,
                                                           "dma_ch_per_instance": 2, "dma_cores": 4})
        self.assertEqual(seen["device_config"], DeviceConfigType.SWEEP_1)
        self.assertEqual(seen["config"], scenario)
        self.assertIs(seen["build_workload"], build_stream_workload)
        requests = scenario.requests()
        self.assertEqual(seen["requests"], [(r["workload_id"], r["stream"]) for r in requests])
        self.assertEqual(seen["arrivals_ms"]["driver.monitor.7"], 175.0)
        self.assertEqual(seen["slo_ms"]["lane.seg.0"], 40.0)
        self.assertEqual((seen["domain_size_ratio"], seen["domain_ids"]),
                         ((2, 1, 1), ("camera.det", "lane.seg", "driver.monitor")))
        self.assertEqual(seen["workload_domains"]["driver.monitor.3"], 2)
        self.assertTrue(seen["profile_requests"])
        self.assertEqual(hardware_values(DEVICE_CONFIGS[DeviceConfigType.SWEEP_1])["dma_cores"], 8)

    def test_registered_devices_pass_preflight(self):
        for name in e0.DEVICE_NAMES:
            if name not in BROKEN_DEVICES:
                with self.subTest(device=name):
                    e0.preflight(e0.sweep_points(name), SCHEDULERS, PRESETS["camera_single"])
        for count in (2, 4):
            e0.preflight(e0.sweep_points("sweep_1", {"dma_cores": [count]}), SCHEDULERS, PRESETS["camera_single"])

    def test_preflight_reports_every_invalid_pair_before_simulation(self):
        points = e0.sweep_points("sweep_1", {"ccg_ops": ["5GOPS", "10GOPS"]}, {"flit": "16B"})
        uneven = Scenario("uneven", (parse_stream("camera.det:share=2"), parse_stream("lane.seg")))
        with self.assertRaises(ValueError) as context:
            e0.preflight(points, SCHEDULERS, uneven)
        message = str(context.exception)
        self.assertIn("sweep_1_ccg_ops5GOPS/virtual: ValueError: domain_size_ratio", message)
        self.assertIn("sweep_1_ccg_ops10GOPS/virtual", message)
        self.assertIn("Hint: Virtual", message)
        self.assertNotIn("/spatial", message)
        with patch.object(e0, "run_parallel_tasks") as run, tempfile.TemporaryDirectory() as temporary, \
                self.assertRaises(ValueError):
            e0.main(uneven, points=points, output_dir=temporary)
        run.assert_not_called()

    def test_candidates_are_pareto_fronts_over_any_number_of_axes(self):
        def row(rate, flit, met, latency=10.0):
            return {"ccg_ops_per_second": rate, "noc_flit_bytes": flit, "slo_met": str(met),
                    "worst_latency_ms": latency}

        axes = ("ccg_ops", "flit")
        rows = [row(5, 32, False), row(8, 4, False), row(8, 8, True), row(8, 16, True),
                row(10, 8, True), row(15, 4, True), row(20, 4, True)]
        self.assertEqual([(r["ccg_ops_per_second"], r["noc_flit_bytes"]) for r in minimal_points(rows, axes)],
                         [(8, 8), (15, 4)])
        self.assertEqual(minimal_points([row(5, 4, False)], axes), [])
        line = [row(rate, 32, rate >= 8, 100 / rate + 40) for rate in (2, 4, 8, 16, 32)]
        self.assertEqual([r["ccg_ops_per_second"] for r in minimal_points(line, ("ccg_ops",))], [8])
        # Latencies 90, 65, 52.5, 46.25, 43.125 ms: 5% admits only 32, 10% (47.44 ms) admits 16.
        self.assertEqual([r["ccg_ops_per_second"] for r in knee_points(line, ("ccg_ops",), 5)], [32])
        self.assertEqual([r["ccg_ops_per_second"] for r in knee_points(line, ("ccg_ops",), 10)], [16])
        self.assertEqual(knee_points([], ("ccg_ops",), 5), [])

    def test_two_axis_grid_aggregates_per_stream_slo_results_and_plots(self):
        points = e0.sweep_points("sweep_1", {"ccg_ops": ["5GOPS", "8GOPS", "15GOPS"], "flit": ["4B", "8B"]})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "summary.md").write_text("stale")
            with patch.object(e0, "run_parallel_tasks", side_effect=_fake_run_parallel_tasks), \
                    redirect_stdout(io.StringIO()) as stdout:
                rows, stream_rows = e0.main(SCENARIO, points, output_dir=root)
            report = (root / "summary.md").read_text()
            self.assertNotEqual(report, "stale")
            self.assertIn(report, stdout.getvalue())
            self.assertIn("## `sweep_1`", report)
            self.assertIn("|ccg_ops|flit|sequential|preemptive|virtual|spatial|", report)
            self.assertIn("### `driver.monitor` worst latency (ms), SLO 25 ms", report)
            self.assertIn("|sweep_1|4x6|4x4 (16)|LPDDR4_8Gb_x16_2400|**swept**|**swept**|16 ch|8 DMA|", report)
            self.assertNotIn("Single request", report)

            requests = SCENARIO.requests()
            saved = read_profile_csv(root / "results.csv")
            self.assertEqual([(r["point"], r["scheduler"]) for r in saved],
                             [(p["point"], s) for p in points for s in SCHEDULERS])
            for row in saved:
                task = {**next(p for p in points if p["point"] == row["point"]), "scheduler": row["scheduler"]}
                latency = [_latency_ms(task, i) for i in range(len(requests))]
                slack = [r["slo_ms"] - value for r, value in zip(requests, latency)]
                self.assertEqual(int(row["deadline_misses"]), sum(s < 0 for s in slack))
                self.assertEqual(row["slo_met"], str(min(slack) >= 0))
                self.assertAlmostEqual(float(row["worst_slack_ms"]), min(slack))
                self.assertAlmostEqual(float(row["worst_latency_ms"]), max(latency))
                self.assertAlmostEqual(float(row["makespan_ms"]), max(latency), places=4)
                self.assertAlmostEqual(float(row["ccg_utilization_percent"]), 37.5)
                self.assertAlmostEqual(float(row["dma_utilization_percent"]), 30)
                self.assertEqual((row["dma_cores"], row["dma_ch_per_instance"]), ("8", "16"))
            streams = read_profile_csv(root / "stream_results.csv")
            self.assertEqual(len(streams), len(saved) * 2)
            camera = next(r for r in streams if r["point"] == points[0]["point"] and r["scheduler"] == "spatial"
                          and r["stream"] == "camera.det")
            self.assertAlmostEqual(float(camera["worst_latency_ms"]), _latency_ms({**points[0], "scheduler": "spatial"}, 1))
            self.assertAlmostEqual(float(camera["mean_initial_wait_ms"]), 0.0005)
            self.assertAlmostEqual(float(camera["ccg_utilization_percent"]), 40.5)
            self.assertEqual({r["slo_met"] for r in rows}, {True, False})
            self.assertIn("|sequential|`ccg_ops=15 GOPS, flit=8 B` slack +0.00 ms|", report)
            self.assertIn("|spatial|none|", report)
            self.assertIn("`--fix sweep_1:ccg_ops=15GOPS --fix sweep_1:flit=8B`", report)

            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["scenario"], SCENARIO.to_dict())
            self.assertEqual((manifest["axes"], manifest["fixed"]), ({"sweep_1": ["ccg_ops", "flit"]}, {"sweep_1": {}}))

            captured = {}

            def capture(fig, path, **kwargs):
                captured[path.name] = [[(line.get_label(), list(line.get_ydata())) for line in ax.get_lines()]
                                       for ax in fig.axes]

            with patch("matplotlib.figure.Figure.savefig", new=capture), redirect_stdout(io.StringIO()):
                paths = e0.visualize(root)
            self.assertEqual(len(paths), 6)
            self.assertEqual(set(captured), {
                "fig_e0_sweep_1_camera_det_latency.png", "fig_e0_sweep_1_driver_monitor_latency.png",
                "fig_e0_sweep_1_slo_misses.png", "fig_e0_sweep_1_ccg_utilization.png",
                "fig_e0_sweep_1_noc_utilization.png", "fig_e0_sweep_1_dma_utilization.png"})
            driver = captured["fig_e0_sweep_1_driver_monitor_latency.png"]
            self.assertEqual(len(driver), len(SCHEDULERS))
            self.assertEqual([label for label, _ in driver[0]], ["flit=4 B", "flit=8 B", "SLO 25 ms"])
            expected = [_latency_ms({**p, "scheduler": "sequential"}, 2) for p in points if p["noc_flit_bytes"] == 4]
            for got, want in zip(driver[0][0][1], expected):
                self.assertAlmostEqual(got, want, places=4)

            write_csv(root / "stream_results.csv", streams[1:])
            with self.assertRaisesRegex(ValueError, "Incomplete E0 results"):
                e0.visualize(root)
            del manifest["axes"]
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "staged, scenario-based E0"):
                e0.visualize(root)

    def test_one_axis_stage_reports_candidates_and_plots_one_line_per_scheduler(self):
        args = e0.parse_args(["--plan", "camera_stages", "--stage", "s2_flit", "--device-configs", "sweep_1",
                              "--fix", "ccg_ops=8GOPS"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(e0, "run_parallel_tasks", side_effect=_fake_run_parallel_tasks), \
                    redirect_stdout(io.StringIO()):
                e0.main(args.workload, args.points, output_dir=root, stage=args.stage_info, knee_percent=5)
            report = (root / "summary.md").read_text()
            self.assertIn("# e0_hw_sweep_fsd: stage `s2_flit` of plan `camera_stages`", report)
            self.assertIn("Single request", report)
            self.assertIn("|sweep_1|4x6|4x4 (16)|LPDDR4_8Gb_x16_2400|**8 GOPS**|**swept**|16 ch|8 DMA|", report)
            self.assertIn("|flit|sequential|preemptive|virtual|spatial|", report)
            # (37.5 + 40/flit) / 2 ms plus the scheduler offset, all under 50 ms: the smallest flit passes.
            self.assertIn("|4 B|23.75 ✓|24.75 ✓|25.75 ✓|26.75 ✓|", report)
            self.assertIn("|sequential|`flit=4 B` slack +26.25 ms|`flit=32 B` 19.38 ms|", report)
            self.assertIn("`--fix sweep_1:flit=4B`", report)
            self.assertNotIn("worst latency (ms), SLO", report)
            captured = {}

            def capture(fig, path, **kwargs):
                captured[path.name] = [[line.get_label() for line in ax.get_lines()] for ax in fig.axes]

            with patch("matplotlib.figure.Figure.savefig", new=capture), redirect_stdout(io.StringIO()):
                e0.visualize(root)
            self.assertEqual(len(captured), 4)
            self.assertEqual(captured["fig_e0_sweep_1_camera_det_latency.png"],
                             [["Sequential", "Preemptive", "Virtual", "Spatial", "SLO 50 ms"]])

    def test_report_formats_units(self):
        from scripts.dse.reporting_dse import binary_bytes, si

        self.assertEqual(si(5e9, "OPS"), "5 GOPS")
        self.assertEqual(si(2 ** 30, "Hz"), "1.074 GHz")
        self.assertEqual(binary_bytes(1 << 20), "1 MiB")
        self.assertEqual([PARAMS[n].token(v) for n, v in (("ccg_ops", 8e9), ("flit", 16), ("dma_ch", 4))],
                         ["8GOPS", "16B", "4"])


if __name__ == "__main__":
    unittest.main()
