"""E1: run three synthetic workload pairs under four scheduling variants.

Each pair/scheduler combination runs in its own spawned process. Use
--max-parallel to bound concurrent memory use and --save-timeseries to export
resource windows in addition to the always-enabled resource summaries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

# Support the documented direct invocation without requiring an editable install.
ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "srcs"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from scripts.experiments.common.cli import add_common_arguments, validate_common_arguments
from scripts.experiments.common.execution import run_logged_task, run_parallel_tasks
from scripts.experiments.common.runtime_setup import SCHEDULERS
from scripts.experiments.common.workload_setup import (
    SyntheticWorkloadConfig, WORKLOAD_PAIRS, build_synthetic_workload,
)


__all__ = ["main", "visualize"]


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / ".cache" / "e1_synthetic_workload"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cases", nargs="+", choices=tuple(WORKLOAD_PAIRS), default=tuple(WORKLOAD_PAIRS))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--cnn-channels", nargs=4, type=int, default=(32, 64, 128, 256))
    parser.add_argument("--mlp-hidden-dim", type=int, default=1024)
    args = parser.parse_args(argv)
    validate_common_arguments(parser, args)
    if len(set(args.cases)) != len(args.cases) or len(set(args.schedulers)) != len(args.schedulers):
        parser.error("Duplicate cases or schedulers would overwrite the same output directory.")
    try:
        args.workload_config = SyntheticWorkloadConfig(
            args.image_size, args.num_classes, tuple(args.cnn_channels), args.mlp_hidden_dim)
    except ValueError as error:
        parser.error(str(error))
    return args


def _simulate_case(task, output_dir):
    """Build an E1 pair using the shared finite simulation workflow."""
    from scripts.experiments.common.device_setup import DeviceConfigType
    from scripts.experiments.common.simulation import simulate_workloads

    config = SyntheticWorkloadConfig(**task["workload_config"])
    requests = [(f"{kind}.{i}", kind) for i, kind in enumerate(WORKLOAD_PAIRS[task["case"]])]
    return simulate_workloads(
        task, output_dir, experiment="e1_synthetic_workload",
        device_config=DeviceConfigType.SMALL, config=config, requests=requests,
        build_workload=build_synthetic_workload)


def _run_case(task):
    """Process entry: preserve a separate progress/traceback log for each run."""
    return run_logged_task(task, _simulate_case)


def visualize(output_dir: Path):
    """Save response/resource charts, including link-level NoC box plots.

    Responses retain both workloads. Resource utilization includes idle cores,
    links, and channels over each run's measurement interval. NoC boxes retain
    individual links; DMA means are weighted by peak bandwidth capacity.
    """
    import matplotlib

    # Import plotting only in the parent, and support machines without a display.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    output_dir = Path(output_dir).resolve()

    from scripts.experiments.common.visualization import (
        SCHEDULER_COLORS, profile_number as number, read_profile_csv as read_csv,
        resource_utilization, noc_link_utilization, plot_grouped_boxplots,
    )

    with (output_dir / "manifest.json").open() as stream:
        manifest = json.load(stream)
    # The manifest identifies this invocation's subset; ignore stale run folders.
    runs = {(run["case"], run["scheduler"]) for run in manifest["runs"]}
    if not runs or any(case not in WORKLOAD_PAIRS or scheduler not in SCHEDULERS
                       for case, scheduler in runs):
        raise ValueError("The manifest must contain supported E1 cases and schedulers.")
    cases = [case for case in WORKLOAD_PAIRS if any(c == case for c, _ in runs)]
    schedulers = [scheduler for scheduler in SCHEDULERS
                  if any(s == scheduler for _, s in runs)]
    responses = {run: {} for run in runs}
    response_path = output_dir / "response_times.csv"
    for row in read_csv(response_path):
        run = row["case"], row["scheduler"]
        if run in runs:
            if row["workload_id"] in responses[run]:
                raise ValueError(f"Duplicate workload response in {response_path}: {run}.")
            responses[run][row["workload_id"]] = number(row, "response_ms", response_path)

    utilization = {target: {} for target in ("ccg", "noc", "dma")}
    noc_distributions = {}
    # Load and validate every selected run before writing any figures.
    for case, scheduler in sorted(runs):
        expected = {f"{kind}.{index}" for index, kind in enumerate(WORKLOAD_PAIRS[case])}
        if set(responses[case, scheduler]) != expected:
            raise ValueError(f"Expected two workload responses for {case}/{scheduler}.")
        values = resource_utilization(output_dir / case / scheduler / "resources")
        noc_distributions[case, scheduler] = noc_link_utilization(
            output_dir / case / scheduler / "resources")
        for target, value in values.items():
            utilization[target][case, scheduler] = value

    labels = {"compute_compute": "Compute + Compute",
              "memory_memory": "Memory + Memory", "compute_memory": "Compute + Memory"}
    colors = SCHEDULER_COLORS
    kinds = {"compute_intensive": "Compute (CNN)", "memory_intensive": "Memory (MLP)"}
    paths = []

    def style_axis(ax, ylabel):
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.18)

    def save(fig, filename):
        path = output_dir / filename
        try:
            fig.savefig(path, dpi=200, bbox_inches="tight")
        finally:
            plt.close(fig)
        paths.append(path)

    with plt.rc_context({"font.size": 10, "axes.titlesize": 12}):
        fig, axes = plt.subplots(1, len(cases), figsize=(5.2 * len(cases), 4.8),
                                 sharey=True, squeeze=False, layout="constrained")
        fig.suptitle("E1: Per-workload response time (lower is better)")
        for ax, case in zip(axes[0], cases):
            selected = [s for s in schedulers if (case, s) in runs]
            for index, kind in enumerate(WORKLOAD_PAIRS[case]):
                bars = ax.bar([x + (index - 0.5) * 0.36 for x in range(len(selected))],
                              [responses[case, s][f"{kind}.{index}"] for s in selected],
                              width=0.36, color=[colors[s] for s in selected],
                              edgecolor="black", linewidth=0.6,
                              hatch="" if index == 0 else "///")
                ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
            ax.set_title(labels[case])
            ax.set_xticks(range(len(selected)), [s.capitalize() for s in selected], rotation=15)
            ax.legend(handles=[Patch(facecolor="white", edgecolor="black",
                                     hatch="" if i == 0 else "///",
                                     label=f"W{i + 1}: {kinds[kind]}")
                               for i, kind in enumerate(WORKLOAD_PAIRS[case])],
                      loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8,
                      frameon=False)
            style_axis(ax, "Response time (ms)" if ax is axes[0, 0] else "")
        # Shared axes must use the full batch's range, including later panels.
        axes[0, 0].set_ylim(0, max(0.001, max(value for workloads in responses.values()
                                            for value in workloads.values()) * 1.16))
        # Keep the requested filename spelling for downstream scripts.
        save(fig, "fig_e1_resopnse_time.png")

        for target, values in utilization.items():
            if target == "noc":
                paths.append(plot_grouped_boxplots(
                    output_dir / "fig_e1_noc_utilization.png", [labels[case] for case in cases],
                    {s: [noc_distributions.get((case, s)) for case in cases] for s in schedulers},
                    title="E1: NoC link utilization distribution",
                    ylabel="Per-link average utilization (%)"))
                continue
            title = {"ccg": "CCG compute utilization", "noc": "NoC bandwidth utilization",
                     "dma": "DMA bandwidth utilization"}[target]
            fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
            width = 0.8 / len(schedulers)
            for index, scheduler in enumerate(schedulers):
                selected = [(x, case) for x, case in enumerate(cases) if (case, scheduler) in runs]
                bars = ax.bar([x + (index - (len(schedulers) - 1) / 2) * width
                               for x, _ in selected],
                              [values[case, scheduler] for _, case in selected],
                              width=width, color=colors[scheduler], label=scheduler.capitalize(),
                              edgecolor="black", linewidth=0.6)
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
            ax.set_title(f"E1: {title}")
            ax.set_xticks(range(len(cases)), [labels[case] for case in cases])
            style_axis(ax, "Average utilization (%)")
            ax.set_ylim(0, max(100, max(values.values()) * 1.18))
            ax.legend(loc="upper center", ncol=len(schedulers), frameon=False)
            save(fig, f"fig_e1_{target}_utilization.png")

    print(f"Saved {len(paths)} E1 figures to {output_dir}", flush=True)
    return paths


def main(
    workload_config: SyntheticWorkloadConfig,
    window_cycles: int, 
    save_timeseries: bool,
    cases: list[str], 
    schedulers: list[str], 
    max_parallel: int,
    output_dir: Path,
):
    """Execute all selected pair/scheduler cases and aggregate response records."""
    from dataclasses import asdict
    from scripts.experiments.common.reporting import save_experiment_results

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [{"name": f"{case}.{scheduler}", "case": case, "scheduler": scheduler,
              "output_dir": str(output_dir / case / scheduler),
              "workload_config": asdict(workload_config),
              "window_cycles": window_cycles, "save_timeseries": save_timeseries}
             for case in cases for scheduler in schedulers]
    started = time.perf_counter()
    for filename in ("manifest.json", "response_times.csv"):
        (output_dir / filename).unlink(missing_ok=True)
    print(f"Running {len(tasks)} independent simulations with up to "
          f"{min(max_parallel, len(tasks))} parallel processes. Output: {output_dir}", flush=True)
    run_parallel_tasks(_run_case, tasks, max_parallel=max_parallel)
    results, _ = save_experiment_results(
        output_dir, tasks, "e1_synthetic_workload",
        settings={"window_cycles": window_cycles, "save_timeseries": save_timeseries,
                  "max_parallel": max_parallel}, wall_seconds=time.perf_counter() - started)

    return results


def run(argv=None):
    args = parse_args(argv)
    
    if not args.skip_main:
        results = main(
            workload_config=args.workload_config,
            window_cycles=args.window_cycles, 
            save_timeseries=args.save_timeseries,
            cases=args.cases, 
            schedulers=args.schedulers, 
            max_parallel=args.max_parallel,
            output_dir=args.output_dir
        )
    else:
        results = None
    
    
    if args.visualize:
        visualize(args.output_dir)
    
    return results


if __name__ == "__main__":
    run()
