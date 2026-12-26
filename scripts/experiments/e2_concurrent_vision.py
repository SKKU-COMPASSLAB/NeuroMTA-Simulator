"""E2: four concurrent YOLOXNano camera requests on the SMALL accelerator.

Each selected scheduler runs in a separate process. Response SLOs are measured
from arrival, including queueing; slack is SLO minus response time in ms.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
from scripts.experiments.common.workload_setup import CAMERAS, VisionWorkloadConfig, build_vision_workload


__all__ = ["main", "visualize"]
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / ".cache" / "e2_concurrent_vision"
DEFAULT_SLO_MS = 50.0


def parse_args(argv=None):
    """Expose the E1 execution flags together with detector/SLO overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--depth", type=float, default=0.33)
    parser.add_argument("--width", type=float, default=0.25)
    parser.add_argument("--slo-ms", type=float, default=DEFAULT_SLO_MS)
    args = parser.parse_args(argv)
    validate_common_arguments(parser, args)
    try:
        args.workload_config = VisionWorkloadConfig(args.image_size, args.num_classes, args.depth, args.width)
        slo_fields(0, args.slo_ms)
    except ValueError as error:
        parser.error(str(error))
    return args


def _simulate_case(task, output_dir):
    """Keep all four cameras in one simulation to measure their contention."""
    from scripts.experiments.common.device_setup import DeviceConfigType
    from scripts.experiments.common.simulation import simulate_workloads

    config = VisionWorkloadConfig(**task["workload_config"])
    requests = [(f"camera.{camera}", "yolox_nano") for camera in CAMERAS]
    return simulate_workloads(
        task, output_dir, experiment="e2_concurrent_vision", device_config=DeviceConfigType.SMALL,
        config=config, requests=requests, build_workload=lambda kind, config: build_vision_workload(config),
        slo_ms=task["slo_ms"])


def _run_case(task):
    """Spawn entry point with a per-scheduler progress and error log."""
    return run_logged_task(task, _simulate_case)


def main(workload_config=None, window_cycles=100_000, save_timeseries=False,
         schedulers=SCHEDULERS, max_parallel=min(4, os.cpu_count() or 1),
         output_dir=DEFAULT_OUTPUT_DIR, slo_ms=DEFAULT_SLO_MS):
    """Run selected schedulers and export responses, SLOs, and run summaries."""
    config = VisionWorkloadConfig() if workload_config is None else workload_config
    schedulers = tuple(schedulers)
    if not schedulers or len(set(schedulers)) != len(schedulers) or any(s not in SCHEDULERS for s in schedulers):
        raise ValueError("schedulers must contain unique supported scheduler names.")
    if isinstance(max_parallel, bool) or not isinstance(max_parallel, int) or max_parallel < 1:
        raise ValueError("max_parallel must be a positive integer.")
    if isinstance(window_cycles, bool) or not isinstance(window_cycles, int) or window_cycles < 1:
        raise ValueError("window_cycles must be a positive integer.")
    slo_fields(0, slo_ms)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [{"name": f"e2.{scheduler}", "scheduler": scheduler,
              "output_dir": str(output_dir / scheduler), "workload_config": asdict(config),
              "slo_ms": slo_ms, "window_cycles": window_cycles,
              "save_timeseries": save_timeseries, "progress_interval": 25}
             for scheduler in schedulers]
    for filename in ("manifest.json", "response_times.csv", "slo_profile.csv", "summary.csv"):
        (output_dir / filename).unlink(missing_ok=True)
    print(f"Running {len(tasks)} independent simulations with up to "
          f"{min(max_parallel, len(tasks))} parallel processes. Output: {output_dir}", flush=True)
    started = time.perf_counter()
    run_parallel_tasks(_run_case, tasks, max_parallel=max_parallel)
    results, responses = save_experiment_results(
        output_dir, tasks, "e2_concurrent_vision",
        settings={"cameras": CAMERAS, "slo_ms": slo_ms, "window_cycles": window_cycles,
                  "save_timeseries": save_timeseries, "max_parallel": max_parallel},
        wall_seconds=time.perf_counter() - started)
    save_slo_profile(output_dir, responses)

    from scripts.experiments.common.visualization import resource_utilization
    summaries = []
    for result in results:
        scheduler = result["scheduler"]
        rows = [row for row in responses if row["scheduler"] == scheduler]
        utilization = resource_utilization(output_dir / scheduler / "resources")
        summaries.append({
            "scheduler": scheduler, "slo_ms": slo_ms, **response_summary(rows),
            "min_slack_ms": min(float(row["slack_ms"]) for row in rows),
            **{f"{target}_utilization_percent": value for target, value in utilization.items()},
        })
    write_csv(output_dir / "summary.csv", summaries)
    return results


def visualize(output_dir: Path):
    """Plot camera responses/slack, NoC link distributions, and resource means."""
    from scripts.experiments.common.visualization import (
        plot_grouped_bars, profile_number, read_profile_csv, resource_utilization,
        noc_link_utilization, plot_grouped_boxplots,
    )

    output_dir = Path(output_dir).resolve()
    with (output_dir / "manifest.json").open() as stream:
        manifest = json.load(stream)
    if manifest["experiment"] != "e2_concurrent_vision":
        raise ValueError("Expected an E2 experiment manifest.")
    active = [run["scheduler"] for run in manifest["runs"]]
    if not active or len(set(active)) != len(active) or any(s not in SCHEDULERS for s in active):
        raise ValueError("The manifest must contain unique supported schedulers.")
    schedulers = [s for s in SCHEDULERS if s in active]
    responses = {s: {} for s in schedulers}
    path = output_dir / "response_times.csv"
    for row in read_profile_csv(path):
        scheduler = row["scheduler"]
        if scheduler not in responses:
            continue  # Ignore stale output outside the current manifest.
        workload_id = row["workload_id"]
        if workload_id in responses[scheduler]:
            raise ValueError(f"Duplicate response for {scheduler}/{workload_id}.")
        response = profile_number(row, "response_ms", path)
        budget = profile_number(row, "slo_ms", path)
        responses[scheduler][workload_id] = {"response_ms": response, **slo_fields(response, budget)}
    expected = {f"camera.{camera}" for camera in CAMERAS}
    for scheduler, rows in responses.items():
        if set(rows) != expected:
            raise ValueError(f"Expected one completed response per camera for {scheduler}.")
    utilization = {s: resource_utilization(output_dir / s / "resources") for s in schedulers}
    noc_distributions = {s: [noc_link_utilization(output_dir / s / "resources")] for s in schedulers}
    budgets = {row["slo_ms"] for rows in responses.values() for row in rows.values()}
    if len(budgets) != 1:
        raise ValueError("E2 cameras must share the same SLO budget.")
    budget = budgets.pop()
    paths = []
    for metric, title, ylabel, filename in (
        ("response_ms", "Per-camera response time", "Response time (ms)", "fig_e2_response_time.png"),
        ("slack_ms", "SLO slack (negative = deadline miss)", "SLO slack (ms)", "fig_e2_slo_slack.png"),
    ):
        series = {s: [responses[s][f"camera.{camera}"][metric] for camera in CAMERAS] for s in schedulers}
        paths.append(plot_grouped_bars(
            output_dir / filename, [camera.capitalize() for camera in CAMERAS], series,
            title=f"E2: {title}", ylabel=ylabel, zero_line=metric == "slack_ms",
            higher_is_better=metric == "slack_ms",
            reference=(budget, f"SLO: {budget:g} ms") if metric == "response_ms" else None))
    for target in ("ccg", "noc", "dma"):
        if target == "noc":
            paths.append(plot_grouped_boxplots(
                output_dir / "fig_e2_noc_utilization.png", ["Four concurrent cameras"],
                noc_distributions, title="E2: NoC link utilization distribution",
                ylabel="Per-link average utilization (%)"))
            continue
        paths.append(plot_grouped_bars(
            output_dir / f"fig_e2_{target}_utilization.png", ["Four concurrent cameras"],
            {s: [utilization[s][target]] for s in schedulers},
            title=f"E2: {target.upper()} utilization", ylabel="Average utilization (%)", percentage=True))
    print(f"Saved {len(paths)} E2 figures to {output_dir}", flush=True)
    return paths


def run(argv=None):
    """Run simulations unless skipped, then optionally visualize saved results."""
    args = parse_args(argv)
    results = None
    if not args.skip_main:
        results = main(args.workload_config, args.window_cycles, args.save_timeseries,
                       args.schedulers, args.max_parallel, args.output_dir, args.slo_ms)
    if args.visualize:
        visualize(args.output_dir)
    return results


if __name__ == "__main__":
    run()
