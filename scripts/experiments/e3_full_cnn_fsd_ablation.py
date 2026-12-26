"""E3 ablation: compare Spatial resizing and pressure-aware placement (PAP).

The default 200 ms release interval contains four batch-four camera requests,
five lane requests, and eight driver requests. Four Spatial variants isolate
resizing and PAP; RESPAS enables both. Every variant runs in its own process.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "srcs"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from scripts.experiments.common.cli import add_common_arguments, validate_common_arguments
from scripts.experiments.common.execution import run_logged_task, run_parallel_tasks
from scripts.experiments.common.reporting import (
    response_summary, save_experiment_results, save_slo_profile, slo_fields, write_csv,
)
from scripts.experiments.common.runtime_setup import SCHEDULERS
from scripts.experiments.common.workload_setup import (
    FSD_DOMAIN_SIZE_RATIO, FSD_SLO_MS, FSD_WORKLOADS, FSDWorkloadConfig,
    build_fsd_requests, build_fsd_workload,
)


__all__ = ["main", "visualize"]
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / ".cache" / "e3_full_cnn_fsd_ablation"
CAMERA_BATCH_SIZE = 4
SPATIAL_VARIANTS = {
    "spatial": {"resize_for_ready_kernels": False, "noc_weight": 0.0},
    "spatial_w_resizing": {"resize_for_ready_kernels": True, "noc_weight": 0.0},
    "spatial_w_pap": {"resize_for_ready_kernels": False, "noc_weight": 1.0},
    "respas": {"resize_for_ready_kernels": True, "noc_weight": 1.0},
}
ABLATION_SCHEDULERS = tuple(s for s in SCHEDULERS if s != "spatial") + tuple(SPATIAL_VARIANTS)
EXPERIMENT = "e3_full_cnn_fsd_ablation"


def parse_args(argv=None):
    """Expose the shared execution flags and explicit model/release overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, DEFAULT_OUTPUT_DIR, schedulers=ABLATION_SCHEDULERS)
    defaults = FSDWorkloadConfig(camera_batch_size=CAMERA_BATCH_SIZE)
    parser.set_defaults(camera_batch_size=CAMERA_BATCH_SIZE)
    for name in ("camera_image_size", "lane_expansion", "driver_image_size",
                 "camera_requests", "lane_requests", "driver_requests"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=getattr(defaults, name))
    for name in ("camera_depth", "camera_width", "driver_width"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=getattr(defaults, name))
    parser.add_argument("--lane-image-size", nargs=2, type=int, default=defaults.lane_image_size,
                        metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--arrival-mode", choices=("periodic", "simultaneous"), default="periodic")
    args = parser.parse_args(argv)
    validate_common_arguments(parser, args)
    try:
        args.workload_config = FSDWorkloadConfig(**{name: getattr(args, name) for name in asdict(defaults)})
    except ValueError as error:
        parser.error(str(error))
    return args


def _simulate_case(task, output_dir):
    """Keep all streams in one device simulation to capture resource contention."""
    from scripts.experiments.common.device_setup import DeviceConfigType
    from scripts.experiments.common.simulation import simulate_workloads

    config = FSDWorkloadConfig(**task["workload_config"])
    requests = build_fsd_requests(config)
    spatial_options = SPATIAL_VARIANTS.get(task["scheduler"])
    return simulate_workloads(
        task, output_dir, experiment=EXPERIMENT, device_config=DeviceConfigType.MEDIUM,
        config=config, requests=[(r["workload_id"], r["workload_kind"]) for r in requests],
        build_workload=build_fsd_workload,
        slo_ms={r["workload_id"]: r["slo_ms"] for r in requests},
        arrivals_ms={r["workload_id"]: r["arrival_ms"] for r in requests},
        domain_size_ratio=FSD_DOMAIN_SIZE_RATIO, domain_ids=FSD_WORKLOADS,
        workload_domains={r["workload_id"]: r["domain_index"] for r in requests},
        profile_requests=True, runtime_scheduler="spatial" if spatial_options is not None else None,
        spatial_options=spatial_options)


def _run_case(task):
    """Spawn entry point with isolated progress and error logs."""
    return run_logged_task(task, _simulate_case)


def main(workload_config=None, window_cycles=100_000, save_timeseries=False,
         schedulers=ABLATION_SCHEDULERS, max_parallel=min(4, os.cpu_count() or 1),
         output_dir=DEFAULT_OUTPUT_DIR):
    """Run separate scheduler variants and export request/resource comparisons."""
    from scripts.experiments.common.visualization import read_profile_csv

    config = replace(FSDWorkloadConfig() if workload_config is None else workload_config,
                     camera_batch_size=CAMERA_BATCH_SIZE)
    schedulers = tuple(schedulers)
    if not schedulers or len(set(schedulers)) != len(schedulers) or any(s not in ABLATION_SCHEDULERS for s in schedulers):
        raise ValueError("schedulers must contain unique supported scheduler names.")
    for name, value in (("window_cycles", window_cycles), ("max_parallel", max_parallel)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [{"name": f"e3.ablation.{scheduler}", "scheduler": scheduler,
              "output_dir": str(output_dir / scheduler), "workload_config": asdict(config),
              "window_cycles": window_cycles, "save_timeseries": save_timeseries,
              "progress_interval": 50} for scheduler in schedulers]
    for filename in ("manifest.json", "response_times.csv", "slo_profile.csv", "summary.csv",
                     "request_utilization.csv"):
        (output_dir / filename).unlink(missing_ok=True)
    print(f"Running {len(tasks)} independent simulations with up to "
          f"{min(max_parallel, len(tasks))} parallel processes. Output: {output_dir}", flush=True)
    started = time.perf_counter()
    run_parallel_tasks(_run_case, tasks, max_parallel=max_parallel)
    results, responses = save_experiment_results(
        output_dir, tasks, EXPERIMENT,
        settings={"workload_config": asdict(config), "slo_ms": FSD_SLO_MS,
                  "domain_size_ratio": FSD_DOMAIN_SIZE_RATIO, "domain_ids": FSD_WORKLOADS,
                  "window_cycles": window_cycles, "save_timeseries": save_timeseries,
                  "utilization_scope": "device_during_request_execution",
                  "ablation": SPATIAL_VARIANTS,
                  "max_parallel": max_parallel}, wall_seconds=time.perf_counter() - started)
    save_slo_profile(output_dir, responses)
    summaries, request_utilization = [], []
    for scheduler in schedulers:
        utilization = read_profile_csv(output_dir / scheduler / "request_utilization.csv")
        request_utilization.extend({"scheduler": scheduler, **row} for row in utilization)
        for kind in FSD_WORKLOADS:
            rows = [row for row in responses if row["scheduler"] == scheduler and row["workload_kind"] == kind]
            intervals = [row for row in utilization if row["workload_kind"] == kind]
            summaries.append({"scheduler": scheduler, "workload_kind": kind, "slo_ms": FSD_SLO_MS[kind],
                              **response_summary(rows),
                              "utilization_scope": "mean_of_request_execution_windows",
                              **{f"{target}_utilization_percent": sum(
                                  float(row[f"{target}_utilization_percent"]) for row in intervals
                              ) / len(intervals) for target in ("ccg", "noc", "dma")}})
    write_csv(output_dir / "request_utilization.csv", request_utilization)
    write_csv(output_dir / "summary.csv", summaries)
    return results


def visualize(output_dir: Path):
    """Overlay response bars, pair mean/worst slack, and plot request utilization."""
    from scripts.experiments.common.visualization import (
        plot_grouped_bars, profile_number, read_profile_csv,
        noc_link_utilization, plot_grouped_boxplots,
    )

    output_dir = Path(output_dir).resolve()
    with (output_dir / "manifest.json").open() as stream:
        manifest = json.load(stream)
    if manifest["experiment"] != EXPERIMENT:
        raise ValueError("Expected an E3 ablation experiment manifest.")
    active = [run["scheduler"] for run in manifest["runs"]]
    if not active or len(set(active)) != len(active) or any(s not in ABLATION_SCHEDULERS for s in active):
        raise ValueError("The manifest must contain unique supported schedulers.")
    for run in manifest["runs"]:
        expected_options = SPATIAL_VARIANTS.get(run["scheduler"])
        if expected_options is not None and (
                run.get("resize_for_ready_kernels") is not expected_options["resize_for_ready_kernels"]
                or run.get("spatial_weights", {}).get("noc") != expected_options["noc_weight"]):
            raise ValueError(f"Incorrect Spatial variant settings for {run['scheduler']}; rerun the ablation.")
    schedulers = [s for s in ABLATION_SCHEDULERS if s in active]
    config = FSDWorkloadConfig(**manifest["workload_config"])
    expected = {r["workload_id"]: r for r in build_fsd_requests(config)}
    responses = {s: {} for s in schedulers}
    path = output_dir / "response_times.csv"
    for row in read_profile_csv(path):
        scheduler = row["scheduler"]
        if scheduler not in responses:
            continue
        workload_id = row["workload_id"]
        if workload_id not in expected or workload_id in responses[scheduler]:
            raise ValueError(f"Unexpected or duplicate response: {scheduler}/{workload_id}.")
        if row["workload_kind"] != expected[workload_id]["workload_kind"]:
            raise ValueError(f"Incorrect workload kind: {workload_id}.")
        response = profile_number(row, "response_ms", path)
        budget = profile_number(row, "slo_ms", path)
        if budget != expected[workload_id]["slo_ms"]:
            raise ValueError(f"Incorrect response SLO: {workload_id}.")
        responses[scheduler][workload_id] = {**row, "response_ms": response, **slo_fields(response, budget)}
    for scheduler in schedulers:
        if set(responses[scheduler]) != set(expected):
            raise ValueError(f"Incomplete E3 response set for {scheduler}.")
    summaries = {(s, kind): response_summary([r for r in responses[s].values() if r["workload_kind"] == kind])
                 for s in schedulers for kind in FSD_WORKLOADS}
    # Full-run summaries cannot recover the request windows. Never silently
    # substitute them when visualizing results collected before this feature.
    utilization = {s: {} for s in schedulers}
    noc_distributions = {s: {} for s in schedulers}
    path = output_dir / "request_utilization.csv"
    if not path.is_file():
        raise ValueError("Per-request utilization is missing; rerun E3 to collect request execution windows.")
    for row in read_profile_csv(path):
        scheduler = row["scheduler"]
        if scheduler not in utilization:
            continue
        workload_id = row["workload_id"]
        if workload_id not in expected or workload_id in utilization[scheduler]:
            raise ValueError(f"Unexpected or duplicate utilization: {scheduler}/{workload_id}.")
        if (row["workload_kind"] != expected[workload_id]["workload_kind"]
                or row["activity_scope"] != "device_during_request_execution"):
            raise ValueError(f"Incorrect utilization scope or workload kind: {workload_id}.")
        start = profile_number(row, "start_cycle", path)
        end = profile_number(row, "completion_cycle", path)
        response = responses[scheduler][workload_id]
        if (end <= start or profile_number(row, "measurement_cycles", path) != end - start
                or start != float(response["start_cycle"])
                or end != float(response["completion_cycle"])):
            raise ValueError(f"Incorrect request measurement interval: {workload_id}.")
        utilization[scheduler][workload_id] = {
            target: profile_number(row, f"{target}_utilization_percent", path)
            for target in ("ccg", "noc", "dma")}
        # Each request's resource directory contains links measured only in
        # that execution window. Never substitute the full-run distribution.
        noc_distributions[scheduler][workload_id] = noc_link_utilization(
            output_dir / scheduler / row["resource_dir"])
    for scheduler in schedulers:
        if set(utilization[scheduler]) != set(expected):
            raise ValueError(f"Incomplete E3 utilization set for {scheduler}.")
    counts = [sum(r["workload_kind"] == kind for r in expected.values()) for kind in FSD_WORKLOADS]
    groups = [f"{label}\n({count} requests)" for label, count in zip(
        ("Camera detection", "Lane segmentation", "Driver monitoring"), counts)]
    if config.camera_batch_size > 1:
        groups[0] = f"Camera detection\n({counts[0]} requests, batch={config.camera_batch_size})"
    paths = []
    for metric, ylabel, filename in (
        ("response", "Response time (ms)", "fig_e3_ablation_response_time.png"),
        ("slack", "SLO slack (ms)", "fig_e3_ablation_slo_slack.png"),
    ):
        mean = {s: [summaries[s, kind][f"mean_{metric}_ms"] for kind in FSD_WORKLOADS] for s in schedulers}
        worst = {s: [summaries[s, kind][f"worst_{metric}_ms"] for kind in FSD_WORKLOADS] for s in schedulers}
        paths.append(plot_grouped_bars(
            output_dir / filename, groups, mean, worst_series=worst,
            title=f"E3 ablation: Mean and worst {metric}" + (" (worst = minimum slack)" if metric == "slack" else " time"),
            ylabel=ylabel, zero_line=metric == "slack", higher_is_better=metric == "slack"))
    request_ids = [r["workload_id"] for kind in FSD_WORKLOADS
                   for r in expected.values() if r["workload_kind"] == kind]
    request_labels = [name.rsplit(".", 1)[0] + "\nrequest " + name.rsplit(".", 1)[1]
                      for name in request_ids]
    for target in ("ccg", "noc", "dma"):
        if target == "noc":
            paths.append(plot_grouped_boxplots(
                output_dir / "fig_e3_ablation_noc_utilization.png", request_labels,
                {s: [noc_distributions[s][request_id] for request_id in request_ids] for s in schedulers},
                title="E3 ablation: NoC link utilization distribution during each request's execution",
                ylabel="Per-link average utilization (%)"))
            continue
        paths.append(plot_grouped_bars(
            output_dir / f"fig_e3_ablation_{target}_utilization.png", request_labels,
            {s: [utilization[s][request_id][target] for request_id in request_ids]
             for s in schedulers},
            title=f"E3 ablation: {target.upper()} device utilization during each request's execution",
            ylabel="Average utilization (%)", percentage=True))
    print(f"Saved {len(paths)} E3 ablation figures to {output_dir}", flush=True)
    return paths


def run(argv=None):
    """Match E1/E2 simulation and visualization-only dispatch behavior."""
    args = parse_args(argv)
    results = None
    if not args.skip_main:
        results = main(args.workload_config, args.window_cycles, args.save_timeseries,
                       args.schedulers, args.max_parallel, args.output_dir)
    if args.visualize:
        visualize(args.output_dir)
    return results


if __name__ == "__main__":
    run()
