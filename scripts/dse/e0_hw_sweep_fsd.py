"""DSE E0: staged hardware sweep under a request scenario.

Each run sweeps some hardware parameters (hw_params_dse.PARAMS: CCG compute
rate, NoC flit size, DMA channels and cores, ...) of one or more base devices
(device_setup_dse) with everything else fixed. What a run sweeps and fixes
comes from a plan stage (--plan/--stage, plan_dse; e.g. plans/single_scenario.json
sweeps the CCG rate, then the flit size, then the DMA configuration) and/or
from --sweep and --fix. Every point runs one request scenario (a preset, a JSON
file, or --stream specs; scenario_dse) once per scheduler, each (point,
scheduler) pair in an independent process. Points of every device share one
process pool: --parallel-configs points run at once with all their schedulers,
capped at --max-parallel processes. Latency against the SLO, utilization, and
candidate settings for the next stage are reported.
"""

from __future__ import annotations

import argparse
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "srcs"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from scripts.dse.device_setup_dse import DEVICE_CONFIGS, DeviceConfigType
from scripts.dse.hw_params_dse import (
    HW_COLUMNS, PARAMS, build_config, describe_params, format_value, hardware_values, parse_value, value_token,
)
from scripts.dse.plan_dse import load_plan, parse_assignment, resolve_stage
from scripts.dse.reporting_dse import UTILIZATION_TARGETS, format_report, minimal_points, plot_sweep
from scripts.dse.scenario_dse import (
    DEFAULT_SCENARIO, PRESETS, Scenario, build_stream_workload, describe_models, load_scenario, parse_stream,
)
from scripts.experiments.common.cli import add_common_arguments, validate_common_arguments
from scripts.experiments.common.execution import run_logged_task, run_parallel_tasks
from scripts.experiments.common.reporting import write_csv
from scripts.experiments.common.runtime_setup import SCHEDULERS


__all__ = ["main", "visualize", "hardware_profile", "preflight", "sweep_config", "sweep_points",
           "minimal_points", "concurrency", "DEVICE_NAMES"]
EXPERIMENT = "e0_hw_sweep_fsd"
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
DEFAULT_OUTPUT_DIR = CACHE_DIR / EXPERIMENT
DEVICE_NAMES = tuple(t.value for t in DeviceConfigType if t in DEVICE_CONFIGS)
DEFAULT_DEVICE_CONFIGS = ("sweep_1",)
DEFAULT_KNEE_PERCENT = 5.0
DEFAULT_MAX_PARALLEL = os.cpu_count() or 1
ROOT_FILES = ("manifest.json", "hardware_configs.csv", "results.csv", "stream_results.csv", "summary.md")


def sweep_points(device, sweep=None, fixed=None):
    """Every combination of the swept values (ascending, first axis slowest) on one base device.

    sweep maps parameter names to value lists and fixed maps names to single
    values; strings use the parameter's parser ('8GOPS', '16B'). Each point
    records its overrides and the hardware values actually built.
    """
    sweep = {name: [parse_value(name, value) for value in values] for name, values in (sweep or {}).items()}
    fixed = {name: parse_value(name, value) for name, value in (fixed or {}).items()}
    for name, values in sweep.items():
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{device}: values of {name} must be nonempty and must not repeat.")
    if set(sweep) & set(fixed):
        raise ValueError(f"{device}: {sorted(set(sweep) & set(fixed))} cannot be both swept and fixed.")
    axes = list(sweep)
    points = []
    for combo in product(*(sorted(sweep[name]) for name in axes)):
        overrides = {**fixed, **dict(zip(axes, combo))}
        name = device + ("".join(f"_{n}{value_token(n, v)}" for n, v in zip(axes, combo)) or "_base")
        points.append({"point": name, "device_config": device, "axes": axes, "overrides": overrides,
                       **hardware_values(build_config(device, overrides))})
    return points


def sweep_config(point):
    """The base device rebuilt with the point's overrides (hw_params_dse.build_config)."""
    return build_config(point["device_config"], point["overrides"])


def _create_device(point):
    from neuromta.system.hardware.mesh_accelerator import MeshAccelerator

    return MeshAccelerator(**sweep_config(point))


def _load_scenario(text, plan):
    """A preset, a JSON path, or a JSON path relative to the plan file."""
    if plan and text not in PRESETS and not Path(text).exists():
        candidate = Path(plan["path"]).parent / text
        if candidate.exists():
            text = str(candidate)
    return load_scenario(text)


def parse_args(argv=None):
    """Expose the plan stage, sweep axes, fixed values, base devices, and scenario."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, DEFAULT_OUTPUT_DIR)
    parser.set_defaults(max_parallel=DEFAULT_MAX_PARALLEL)
    parser.add_argument("--parallel-configs", type=int, metavar="N",
                        help="Hardware points simulated at once, each with all selected schedulers: up to "
                             "N x schedulers processes (default: every point of the run). --max-parallel "
                             f"caps the total (default: CPU count, {DEFAULT_MAX_PARALLEL}).")
    parser.add_argument("--plan", metavar="NAME|FILE.json",
                        help="Staged sweep plan: a file or a name under scripts/dse/plans/.")
    parser.add_argument("--stage", help="Plan stage to run (required with --plan).")
    parser.add_argument("--device-configs", nargs="+", choices=DEVICE_NAMES,
                        help=f"Base devices (default: the plan's devices, else {' '.join(DEFAULT_DEVICE_CONFIGS)}).")
    parser.add_argument("--sweep", action="append", default=[], metavar="[DEVICE:]NAME=V1,V2,...",
                        help="Sweep a hardware parameter; repeat for a grid. Adds to or replaces the plan's "
                             "axes. Example: --sweep sweep_1:ccg_ops=4GOPS,8GOPS")
    parser.add_argument("--fix", action="append", default=[], metavar="[DEVICE:]NAME=VALUE",
                        help="Fix a hardware parameter; overrides the plan. Example: --fix flit=16B")
    parser.add_argument("--knee-percent", type=float, default=DEFAULT_KNEE_PERCENT,
                        help="Knee candidate: smallest setting within this percent of the best latency.")
    parser.add_argument("--list-params", action="store_true",
                        help="Print the hardware parameters and the base devices' values, then exit.")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--scenario", metavar="PRESET|FILE.json",
                          help=f"Scenario preset or JSON file (default: the plan's, else {DEFAULT_SCENARIO}).")
    workload.add_argument("--stream", action="append", metavar="KIND[:key=value,...]",
                          help="Custom stream; repeat for several. Example: "
                               "camera.det:count=4,period=50,batch=4,share=2,image_size=416")
    parser.add_argument("--list-models", action="store_true", help="Print model kinds and presets, then exit.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the requests and grid, run preflight, and exit without simulating.")
    args = parser.parse_args(argv)
    validate_common_arguments(parser, args)
    if args.knee_percent < 0:
        parser.error("--knee-percent must be nonnegative.")
    if args.parallel_configs is not None and args.parallel_configs < 1:
        parser.error("--parallel-configs must be positive.")
    try:
        plan = load_plan(args.plan, DEVICE_NAMES) if args.plan else None
        if plan and not args.stage:
            raise ValueError(f"--plan needs --stage, one of {[s['name'] for s in plan['stages']]}.")
        if args.stage and not plan:
            raise ValueError("--stage needs --plan.")
        devices = tuple(args.device_configs or (plan["devices"] if plan else DEFAULT_DEVICE_CONFIGS))
        if len(set(devices)) != len(devices):
            raise ValueError("Duplicate device configs would overwrite the same output directory.")
        if plan and set(devices) - set(plan["devices"]):
            raise ValueError(f"Plan {plan['name']} covers devices {plan['devices']}, not "
                             f"{sorted(set(devices) - set(plan['devices']))}.")
        resolved = resolve_stage(plan, args.stage, devices, [parse_assignment(t) for t in args.sweep],
                                 [parse_assignment(t) for t in args.fix])
        args.device_configs = devices
        args.points = [point for device in devices
                       for point in sweep_points(device, resolved[device]["sweep"], resolved[device]["fixed"])]
        stage = next(s for s in plan["stages"] if s["name"] == args.stage) if plan else {}
        args.stage_info = {"plan": plan["name"] if plan else None, "plan_path": plan["path"] if plan else None,
                           "stage": args.stage, "description": stage.get("description", "")}
        args.workload = (Scenario("custom", tuple(parse_stream(text) for text in args.stream)) if args.stream
                         else _load_scenario(args.scenario or (plan or {}).get("scenario") or DEFAULT_SCENARIO,
                                             plan))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    if plan and args.output_dir == DEFAULT_OUTPUT_DIR:
        args.output_dir = CACHE_DIR / plan["name"] / args.stage
    return args


def hardware_profile(point):
    """Summarize the static parameters of one grid point."""
    config = sweep_config(point)
    system, noc, ccg, memory = (config[key] for key in
                                ("global_config", "icnt_config", "ccg_config", "mem_config"))
    ccg_tiles = len(system.ccg_tile_ids)
    coords = noc._core_id_to_coord_map
    return {"point": point["point"], "device_config": point["device_config"], **hardware_values(config),
            "noc_mesh": "x".join(map(str, noc.shape)), "noc_subnets": noc.subnets,
            "ccg_mesh": "x".join(map(str, _create_device(point).get_ccg_tile_mesh().shape)),
            "ccg_tiles": ccg_tiles, "peak_ops_per_second": ccg.ops_per_seconds * ccg_tiles,
            "dma_coords": " ".join(f"{y},{x}" for y, x in (coords[i] for i in system.dma_tile_ids)),
            "dma_channels": memory.n_instance * memory.n_channel_per_instance,
            "memory_model": memory.dramsim3_src_config_path, "dramsim3_enable": memory.dramsim3_enable}


def preflight(points, schedulers, scenario):
    """Construct every (point, scheduler) runtime, which takes milliseconds.

    Invalid configurations (overlapping tile coordinates, Virtual shares that
    cannot split the CCG mesh) then fail together before a long sweep starts.
    """
    from scripts.experiments.common.runtime_setup import create_runtime

    errors = []
    for point in points:
        for scheduler in schedulers:
            try:
                create_runtime(_create_device(point).initialize(), scheduler,
                               domain_size_ratio=scenario.shares, domain_ids=scenario.names)
            except Exception as error:
                errors.append(f"{point['point']}/{scheduler}: {type(error).__name__}: {error}")
    if any("/virtual: " in error for error in errors):
        errors.append("Hint: Virtual gives each stream one rectangular domain; stream shares must sum to a "
                      f"power of two that divides the CCG count (current shares {scenario.shares}).")
    if errors:
        raise ValueError("Invalid sweep configuration:\n  " + "\n  ".join(errors))


def _simulate_case(task, output_dir):
    """Run the whole scenario in one device simulation on the task's grid point."""
    from scripts.dse import device_setup_dse
    from scripts.experiments.common import simulation

    # A spawned worker owns its module state: replacing the base entry affects
    # only this run. simulate_workloads binds the common create_device, whose
    # registry lacks the DSE configs, so the worker points it at the DSE one.
    device_type = DeviceConfigType(task["device_config"])
    device_setup_dse.DEVICE_CONFIGS[device_type] = sweep_config(task)
    simulation.create_device = device_setup_dse.create_device
    scenario = Scenario.from_dict(task["scenario"])
    requests = scenario.requests()
    return simulation.simulate_workloads(
        task, output_dir, experiment=EXPERIMENT, device_config=device_type, config=scenario,
        requests=[(r["workload_id"], r["stream"]) for r in requests], build_workload=build_stream_workload,
        slo_ms={r["workload_id"]: r["slo_ms"] for r in requests},
        arrivals_ms={r["workload_id"]: r["arrival_ms"] for r in requests},
        domain_size_ratio=scenario.shares, domain_ids=scenario.names,
        workload_domains={r["workload_id"]: r["domain_index"] for r in requests}, profile_requests=True)


def _run_case(task):
    """Spawn entry point with isolated progress and error logs."""
    return run_logged_task(task, _simulate_case)


def _result_rows(task, scenario):
    """One run row (all requests) and one row per stream for a finished task."""
    from scripts.experiments.common.visualization import read_profile_csv, resource_utilization

    directory = Path(task["output_dir"])
    with (directory / "metadata.json").open() as stream:
        metadata = json.load(stream)
    responses = {r["workload_id"]: r for r in read_profile_csv(directory / "workload_profile.csv")}
    windows = {r["workload_id"]: r for r in read_profile_csv(directory / "request_utilization.csv")}
    requests = scenario.requests()
    if set(responses) != {r["workload_id"] for r in requests} or set(windows) != set(responses):
        raise ValueError(f"Unexpected workloads in {directory}.")
    tags = {key: task[key] for key in ("point", "device_config", "scheduler", *HW_COLUMNS)}
    clock_ms = metadata["clock_hz"] / 1000
    latency = {r["workload_id"]: float(responses[r["workload_id"]]["response_ms"]) for r in requests}
    slack = {r["workload_id"]: r["slo_ms"] - latency[r["workload_id"]] for r in requests}
    stream_rows = []
    for spec in scenario.streams:
        ids = [r["workload_id"] for r in requests if r["stream"] == spec.name]
        misses = sum(slack[i] < 0 for i in ids)
        stream_rows.append({
            **tags, "stream": spec.name, "kind": spec.kind, "batch_size": spec.batch, "requests": len(ids),
            "slo_ms": spec.slo_ms, "mean_latency_ms": sum(latency[i] for i in ids) / len(ids),
            "worst_latency_ms": max(latency[i] for i in ids), "worst_slack_ms": min(slack[i] for i in ids),
            "deadline_misses": misses, "slo_met": misses == 0,
            "mean_initial_wait_ms": sum(int(responses[i]["initial_wait_cycles"]) for i in ids) / len(ids) / clock_ms,
            "kernel_count": int(responses[ids[0]]["kernel_count"]),
            "utilization_scope": "mean_of_request_execution_windows",
            **{f"{t}_utilization_percent": sum(float(windows[i][f"{t}_utilization_percent"]) for i in ids) / len(ids)
               for t in UTILIZATION_TARGETS}})
    misses = sum(value < 0 for value in slack.values())
    run_row = {
        **tags, "scenario": scenario.name, "requests": len(requests), "deadline_misses": misses,
        "slo_met": misses == 0, "worst_slack_ms": min(slack.values()),
        "worst_latency_ms": max(latency.values()), "mean_latency_ms": sum(latency.values()) / len(latency),
        "makespan_ms": metadata["completion_cycle"] / clock_ms,
        "utilization_scope": "whole_device_whole_run",
        **{f"{t}_utilization_percent": value for t, value in resource_utilization(directory / "resources").items()},
        "compile_wall_seconds": metadata["compile_wall_seconds"],
        "simulation_wall_seconds": metadata["simulation_wall_seconds"]}
    return run_row, stream_rows


def concurrency(n_points, n_schedulers, parallel_configs=None, max_parallel=DEFAULT_MAX_PARALLEL):
    """Simultaneous processes: parallel_configs points (default all) x schedulers, capped by max_parallel."""
    configs = n_points if parallel_configs is None else min(parallel_configs, n_points)
    return min(configs * n_schedulers, max_parallel)


def _launch_order(tasks, profiles):
    """Points with more CCGs (slower to simulate) first, so they do not start last; stable otherwise."""
    tiles = {p["point"]: p["ccg_tiles"] for p in profiles}
    return sorted(tasks, key=lambda task: -tiles[task["point"]])


def _validate(points, schedulers, window_cycles, max_parallel, parallel_configs=None):
    if not schedulers or len(set(schedulers)) != len(schedulers) or any(s not in SCHEDULERS for s in schedulers):
        raise ValueError("schedulers must contain unique supported scheduler names.")
    if (not points or len({p["point"] for p in points}) != len(points)
            or any(p["device_config"] not in DEVICE_NAMES for p in points)):
        raise ValueError(f"points must be unique and use registered devices from {DEVICE_NAMES}.")
    for point in points:
        if point["axes"] != next(p["axes"] for p in points if p["device_config"] == point["device_config"]):
            raise ValueError(f"{point['point']}: points of one device must sweep the same axes.")
    for name, value in (("window_cycles", window_cycles), ("max_parallel", max_parallel),
                        ("parallel_configs", 1 if parallel_configs is None else parallel_configs)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")


def _axes_and_fixed(points):
    """Per device: the swept axes and the {name: value} fixed on top of the base device."""
    axes, fixed = {}, {}
    for point in points:
        device = point["device_config"]
        axes.setdefault(device, list(point["axes"]))
        fixed.setdefault(device, {n: v for n, v in point["overrides"].items() if n not in point["axes"]})
    return axes, fixed


def describe(scenario, points, schedulers, stage=None, parallel_configs=None, max_parallel=DEFAULT_MAX_PARALLEL):
    """Plain-text plan printed by --dry-run."""
    lines = []
    if stage and stage.get("stage"):
        lines.append(f"Stage {stage['stage']} of plan {stage['plan']}: {stage['description']}")
    lines.append(f"Scenario {scenario.name}: {len(scenario.requests())} request(s), "
                 f"Virtual shares {scenario.shares}")
    lines.extend(f"  {r['workload_id']:<24} {r['kind']:<18} arrival {r['arrival_ms']:>8.2f} ms  "
                 f"SLO {r['slo_ms']:g} ms" for r in scenario.requests())
    axes, fixed = _axes_and_fixed(points)
    for device in axes:
        values = {name: sorted({p["overrides"][name] for p in points if p["device_config"] == device})
                  for name in axes[device]}
        base = hardware_values(build_config(device))
        lines.append(f"{device}:")
        lines.append("  sweep: " + ("; ".join(f"{n} = {', '.join(format_value(n, v) for v in vs)}"
                                               for n, vs in values.items()) or "none (base point)"))
        lines.append("  fixed: " + (", ".join(f"{n}={format_value(n, v)}" for n, v in fixed[device].items())
                                    or "none"))
        lines.append("  base:  " + ", ".join(f"{n}={format_value(n, base[PARAMS[n].column])}" for n in PARAMS
                                             if n not in values and n not in fixed[device]))
    lines.append(f"Grid: {len(points)} point(s) x {len(schedulers)} scheduler(s) = "
                 f"{len(points) * len(schedulers)} simulation(s): " + ", ".join(p["point"] for p in points))
    jobs = concurrency(len(points), len(schedulers), parallel_configs, max_parallel)
    lines.append(f"Parallel: {jobs} process(es) at once "
                 f"(--parallel-configs {parallel_configs or 'all'} x {len(schedulers)} scheduler(s), "
                 f"--max-parallel {max_parallel})")
    return "\n".join(lines)


def main(scenario=None, points=None, window_cycles=100_000, save_timeseries=False,
         schedulers=SCHEDULERS, max_parallel=DEFAULT_MAX_PARALLEL, output_dir=DEFAULT_OUTPUT_DIR,
         stage=None, knee_percent=DEFAULT_KNEE_PERCENT, parallel_configs=None):
    """Run the scenario on every point and export latency, utilization, and candidates."""
    scenario = load_scenario(DEFAULT_SCENARIO) if scenario is None else scenario
    points = sweep_points(DEFAULT_DEVICE_CONFIGS[0]) if points is None else list(points)
    stage = stage or {}
    schedulers = tuple(schedulers)
    _validate(points, schedulers, window_cycles, max_parallel, parallel_configs)
    preflight(points, schedulers, scenario)
    profiles = [hardware_profile(point) for point in points]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [{**point, "name": f"e0.{point['point']}.{scheduler}", "scheduler": scheduler,
              "output_dir": str(output_dir / point["point"] / scheduler),
              "scenario": scenario.to_dict(),
              "window_cycles": window_cycles, "save_timeseries": save_timeseries,
              "progress_interval": 50}
             for point in points for scheduler in schedulers]
    for filename in ROOT_FILES:
        (output_dir / filename).unlink(missing_ok=True)
    axes, fixed = _axes_and_fixed(points)
    jobs = concurrency(len(points), len(schedulers), parallel_configs, max_parallel)
    print(f"Running {len(tasks)} independent simulations ({len(points)} hardware points x "
          f"{len(schedulers)} schedulers, scenario {scenario.name} with {len(scenario.requests())} "
          f"request(s)), {jobs} at once ({parallel_configs or 'all'} point(s) x {len(schedulers)} "
          f"scheduler(s), cap {max_parallel}). Output: {output_dir}", flush=True)
    started = time.perf_counter()
    run_parallel_tasks(_run_case, _launch_order(tasks, profiles), max_parallel=jobs)
    wall_seconds = time.perf_counter() - started
    rows, stream_rows = [], []
    for task in tasks:
        run_row, streams = _result_rows(task, scenario)
        rows.append(run_row)
        stream_rows.extend(streams)
    write_csv(output_dir / "hardware_configs.csv", profiles)
    write_csv(output_dir / "results.csv", rows)
    write_csv(output_dir / "stream_results.csv", stream_rows)
    with (output_dir / "manifest.json").open("w") as stream:
        json.dump({"experiment": EXPERIMENT, "stage": stage, "axes": axes, "fixed": fixed,
                   "knee_percent": knee_percent, "scenario": scenario.to_dict(), "requests": scenario.requests(),
                   "points": points, "schedulers": schedulers, "hardware": profiles,
                   "window_cycles": window_cycles, "save_timeseries": save_timeseries,
                   "max_parallel": max_parallel, "parallel_configs": parallel_configs, "parallel_jobs": jobs,
                   "wall_seconds": wall_seconds}, stream,
                  indent=2, allow_nan=False)
    report = format_report(EXPERIMENT, scenario.to_dict(), schedulers, profiles, rows, stream_rows, axes,
                           stage=stage, fixed=fixed, knee_percent=knee_percent)
    (output_dir / "summary.md").write_text(report)
    print(report, flush=True)
    return rows, stream_rows


def _read_complete(path, points, schedulers, key):
    """Index selected CSV rows by (point, scheduler[, stream]), rejecting duplicates."""
    from scripts.experiments.common.visualization import read_profile_csv

    rows = {}
    for row in read_profile_csv(path):
        index = key(row)
        if index[0] not in points or index[1] not in schedulers:
            continue
        if index in rows:
            raise ValueError(f"Duplicate record {index} in {path}.")
        rows[index] = row
    return rows


def visualize(output_dir: Path):
    """Per base device: per-stream latency, SLO misses, and utilization versus the swept axes."""
    output_dir = Path(output_dir).resolve()
    with (output_dir / "manifest.json").open() as stream:
        manifest = json.load(stream)
    if manifest["experiment"] != EXPERIMENT or "scenario" not in manifest or "axes" not in manifest:
        raise ValueError("Expected a staged, scenario-based E0 manifest; rerun the sweep.")
    scenario = Scenario.from_dict(manifest["scenario"])
    points, active = [p["point"] for p in manifest["points"]], manifest["schedulers"]
    if not points or len(set(points)) != len(points):
        raise ValueError("The manifest must contain unique sweep points.")
    if not active or len(set(active)) != len(active) or any(s not in SCHEDULERS for s in active):
        raise ValueError("The manifest must contain unique supported schedulers.")
    schedulers = [s for s in SCHEDULERS if s in active]
    runs = _read_complete(output_dir / "results.csv", points, schedulers, lambda r: (r["point"], r["scheduler"]))
    streams = _read_complete(output_dir / "stream_results.csv", points, schedulers,
                             lambda r: (r["point"], r["scheduler"], r["stream"]))
    if (set(runs) != {(p, s) for p in points for s in schedulers}
            or set(streams) != {(p, s, n) for p in points for s in schedulers for n in scenario.names}):
        raise ValueError("Incomplete E0 results; rerun the sweep.")
    label = (manifest.get("stage") or {}).get("stage") or "E0"
    paths = []
    for device in dict.fromkeys(p["device_config"] for p in manifest["points"]):
        axes = manifest["axes"][device]
        device_runs = [row for row in runs.values() if row["device_config"] == device]
        for spec in scenario.streams:
            paths.append(plot_sweep(
                output_dir / f"fig_e0_{device}_{spec.name.replace('.', '_')}_latency.png",
                [row for row in streams.values() if row["device_config"] == device and row["stream"] == spec.name],
                schedulers, axes, metric="worst_latency_ms", ylabel="Worst latency (ms)", slo=spec.slo_ms,
                title=f"{label} {device}: {spec.name} worst latency ({spec.count} request(s), batch {spec.batch})"))
        if len(scenario.requests()) > 1:
            paths.append(plot_sweep(
                output_dir / f"fig_e0_{device}_slo_misses.png", device_runs, schedulers, axes,
                metric="deadline_misses", ylabel="Missed requests", integer=True,
                title=f"{label} {device}: SLO misses in {scenario.name} ({len(scenario.requests())} requests)"))
        for target in UTILIZATION_TARGETS:
            paths.append(plot_sweep(
                output_dir / f"fig_e0_{device}_{target}_utilization.png", device_runs, schedulers, axes,
                metric=f"{target}_utilization_percent", ylabel="Average utilization (%)", percentage=True,
                title=f"{label} {device}: {target.upper()} device utilization over the run"))
    print(f"Saved {len(paths)} E0 figures to {output_dir}", flush=True)
    return paths


def run(argv=None):
    """Simulate, or only redraw figures from saved results with --skip-main."""
    args = parse_args(argv)
    if args.list_models:
        print(describe_models())
        return None
    if args.list_params:
        print(describe_params(args.device_configs))
        return None
    if args.dry_run:
        print(f"Output: {args.output_dir}")
        print(describe(args.workload, args.points, args.schedulers, args.stage_info, args.parallel_configs,
                       args.max_parallel))
        try:
            preflight(args.points, args.schedulers, args.workload)
        except ValueError as error:
            raise SystemExit(str(error)) from None
        print("Preflight passed.")
        return None
    results = None
    if not args.skip_main:
        results = main(args.workload, args.points, args.window_cycles, args.save_timeseries, args.schedulers,
                       args.max_parallel, args.output_dir, args.stage_info, args.knee_percent,
                       args.parallel_configs)
    if args.visualize:
        visualize(args.output_dir)
    return results


if __name__ == "__main__":
    run()
