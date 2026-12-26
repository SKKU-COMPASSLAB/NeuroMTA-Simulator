"""CSV aggregation and comparison plots shared by experiment visualizations."""

import csv
import math
from pathlib import Path

from .runtime_setup import SCHEDULERS


SCHEDULER_COLORS = dict(zip(SCHEDULERS, ("#8C8C8C", "#F28E2B", "#4C78A8", "#59A14F")))
SCHEDULER_COLORS.update({"spatial_w_resizing": "#B07AA1", "spatial_w_pap": "#76B7B2", "respas": "#E15759"})
SCHEDULER_LABELS = {"spatial_w_resizing": "Spatial + resizing", "spatial_w_pap": "Spatial + PAP", "respas": "RESPAS"}


def read_profile_csv(path):
    """Reject missing/empty profiles instead of plotting them as zero."""
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No profiling records in {path}.")
    return rows


def profile_number(row, key, path):
    """Read a nonnegative finite profiling measurement with source context."""
    value = float(row[key])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {key} in {path}: {row[key]}.")
    return value


def resource_utilization(resource_dir):
    """Return CCG/NoC/DMA mean utilization percentages including idle resources.

    CCG cores are equally weighted. Link/channel bandwidth is capacity weighted;
    combined DMA bandwidth already accounts for both reads and writes.
    """
    values = {}
    for target in ("ccg", "noc", "dma"):
        path = Path(resource_dir) / f"{target}_summary.csv"
        rows = read_profile_csv(path)
        if target == "ccg":
            average = sum(profile_number(row, "utilization", path) for row in rows) / len(rows)
        else:
            peak = sum(profile_number(row, "peak_bytes_per_cycle", path) for row in rows)
            if peak <= 0:
                raise ValueError(f"No positive bandwidth capacity in {path}.")
            average = sum(profile_number(row, "avg_bytes_per_cycle", path) for row in rows) / peak
        values[target] = average * 100
    return values


def noc_link_utilization(resource_dir):
    """Return one time-averaged utilization percentage per physical link.

    Normalize each link by its own peak bandwidth and retain unused links.
    The directory may describe a full run or a single request's interval.
    """
    path = Path(resource_dir) / "noc_summary.csv"
    values = []
    for row in read_profile_csv(path):
        peak = profile_number(row, "peak_bytes_per_cycle", path)
        if peak <= 0:
            raise ValueError(f"No positive link bandwidth capacity in {path}.")
        values.append(100 * profile_number(row, "avg_bytes_per_cycle", path) / peak)
    return values


def plot_grouped_boxplots(path, groups, series, *, title, ylabel):
    """Compare link distributions; each sample is one link, not a time window.

    Boxes show Q1/Q3, lines show medians, diamonds show means, and whiskers
    cover the full min/max range so isolated busy links remain visible.
    A None entry denotes a missing scheduler/case in a sparse manifest.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    values = []
    for measurements in series.values():
        if len(measurements) != len(groups):
            raise ValueError("Each box series must contain one distribution per group.")
        for samples in measurements:
            if samples is None:
                continue
            if not samples or any(not math.isfinite(v) or v < 0 for v in samples):
                raise ValueError("Link distributions must contain nonnegative finite values.")
            values.extend(samples)
    if not values:
        raise ValueError("No link utilization distributions to plot.")

    with plt.rc_context({"font.size": 10}):
        fig, ax = plt.subplots(figsize=(max(10, 1.5 * len(groups)), 5), layout="constrained")
        try:
            width = 0.8 / len(series)
            handles = []
            for index, (scheduler, measurements) in enumerate(series.items()):
                selected = [(x, samples) for x, samples in enumerate(measurements) if samples is not None]
                if not selected:
                    continue
                color = SCHEDULER_COLORS[scheduler]
                ax.boxplot(
                    [samples for _, samples in selected],
                    positions=[x + (index - (len(series) - 1) / 2) * width for x, _ in selected],
                    widths=width * 0.8, manage_ticks=False, patch_artist=True,
                    whis=(0, 100), showfliers=False, showmeans=True,
                    boxprops={"facecolor": color, "edgecolor": "black", "linewidth": 0.7},
                    medianprops={"color": "black", "linewidth": 1.2},
                    meanprops={"marker": "D", "markerfacecolor": "white",
                               "markeredgecolor": "black", "markersize": 3})
                handles.append(Patch(facecolor=color, edgecolor="black",
                                     label=SCHEDULER_LABELS.get(scheduler, scheduler.capitalize())))
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xticks(range(len(groups)), groups)
            ax.set_xlabel("Box: Q1–Q3; line: median; diamond: mean; whiskers: min–max (idle links included)",
                          fontsize=8, labelpad=12)
            ax.set_ylim(0, max(0.001, max(values) * 1.12))
            ax.set_axisbelow(True)
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22),
                      ncol=len(handles), frameon=False)
            fig.savefig(path, dpi=200, bbox_inches="tight")
        finally:
            plt.close(fig)
    return Path(path)


def plot_grouped_bars(path, groups, series, *, title, ylabel, percentage=False,
                      zero_line=False, reference=None, worst_series=None,
                      higher_is_better=None):
    """Plot metric-aware comparisons while retaining negative slack values.

    Lower-is-better comparisons overlay mean bars on larger hatched worst bars.
    Higher-is-better comparisons place mean (left) and worst (right) side by
    side, since worst slack may be smaller than mean or cross zero. None leaves
    the metric direction unspecified, as for resource utilization charts.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    values = [value for measurements in series.values() for value in measurements]
    if worst_series is not None:
        if set(worst_series) != set(series) or any(len(v) != len(groups) for v in worst_series.values()):
            raise ValueError("Worst series must match every scheduler and group in the mean series.")
        values.extend(value for measurements in worst_series.values() for value in measurements)
    if not values or any(len(measurements) != len(groups) for measurements in series.values()):
        raise ValueError("Each bar series must contain one value per group.")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Bar values must be finite.")
    paired = worst_series is not None and higher_is_better is True
    figure_width = max(10, 1.5 * len(groups), 3.5 * len(series) if paired else 0)
    with plt.rc_context({"font.size": 10}):
        fig, ax = plt.subplots(figsize=(figure_width, 5), layout="constrained")
        try:
            width = 0.8 / len(series)
            for index, (scheduler, measurements) in enumerate(series.items()):
                positions = [x + (index - (len(series) - 1) / 2) * width for x in range(len(groups))]
                mean_positions = [x - width / 4 for x in positions] if paired else positions
                worst_positions = [x + width / 4 for x in positions] if paired else positions
                bar_width = width * 0.45 if paired else width
                if worst_series is not None:
                    worst_bars = ax.bar(worst_positions, worst_series[scheduler], width=bar_width,
                                       facecolor="none", hatch="///", edgecolor=SCHEDULER_COLORS[scheduler],
                                       linewidth=1, zorder=2)
                    ax.bar_label(worst_bars, fmt="W %.2f", padding=3, fontsize=7,
                                 color=SCHEDULER_COLORS[scheduler])
                bars = ax.bar(mean_positions, measurements, width=bar_width,
                              color=SCHEDULER_COLORS[scheduler], label=SCHEDULER_LABELS.get(scheduler, scheduler.capitalize()),
                              edgecolor="black", linewidth=0.6, hatch=None, zorder=3)
                if zero_line and worst_series is None:
                    for bar, value in zip(bars, measurements):
                        if value < 0:
                            bar.set_hatch("///")
                ax.bar_label(bars, fmt="M %.2f" if worst_series is not None else "%.1f" if percentage else "%.2f",
                             padding=3 if paired else 0, fontsize=7 if worst_series is not None else 8,
                             label_type="center" if worst_series is not None and not paired else "edge")
            if reference is not None:
                value, label = reference
                ax.axhline(value, color="firebrick", linestyle="--", linewidth=1, label=label)
                values.append(value)
            if zero_line:
                ax.axhline(0, color="firebrick", linestyle="--", linewidth=1)
            if higher_is_better is not None:
                title += " (higher is better)" if higher_is_better else " (lower is better)"
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xticks(range(len(groups)), groups)
            ax.set_axisbelow(True)
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(min(0, min(values) * 1.2),
                        max(100 if percentage else 0.001, max(values) * 1.2))
            handles, labels = ax.get_legend_handles_labels()
            if worst_series is not None:
                handles.extend((Patch(facecolor="gray", label="Mean (M)"),
                                Patch(facecolor="none", edgecolor="gray", hatch="///", label="Worst (W)")))
                labels.extend(("Mean (M)", "Worst (W)"))
            ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.12),
                      ncol=len(series) + int(reference is not None), frameon=False)
            fig.savefig(path, dpi=200, bbox_inches="tight")
        finally:
            plt.close(fig)
    return Path(path)
