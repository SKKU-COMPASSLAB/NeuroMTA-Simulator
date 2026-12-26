"""Plot SLO violation ratios with geometric and arithmetic mean request slack ratios."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dac2027.common.registry import COLORS, LABELS


def load_exploration(profile_dir):
    """Read violation ratios and both mean slack ratios across individual requests."""
    root = Path(profile_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Exploration directory not found: {root}.")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or manifest.get("experiment") != "dac2027_slo_exploration":
        raise ValueError(f"Expected an exploration inventory in {root / 'manifest.json'}.")
    if manifest.get("response_time_unit") != "ms":
        raise ValueError("Exploration response times must be in milliseconds.")
    kinds = manifest["workloads"]
    if not kinds or len(set(kinds)) != len(kinds):
        raise ValueError("Exploration workload kinds must be nonempty and unique.")
    if not manifest["schedulers"] or set(manifest["schedulers"]) - set(LABELS):
        raise ValueError("Exploration contains unknown or missing schedulers.")
    profiles = {}
    expected = set()
    for profile in manifest["profiles"]:
        name = profile["config_name"]
        if name in profiles:
            raise ValueError(f"Duplicate config name in exploration inventory: {name}.")
        profiles[name] = profile
        expected.update((name, case["scheduler"]) for case in profile["cases"] if case["summarized"])

    required = {"config_name", "scheduler", "ccg_ops_per_seconds", "dma_ch_per_instance"}
    count_fields = ("requests", "successes", "violations", "dependency_failures")
    required.update(f"{kind}_{field}" for kind in kinds for field in count_fields)
    required.update(("total_positive_slack_geomean", "total_positive_slack_mean"))
    points, seen = {}, set()
    with (root / manifest["summary_file"]).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Exploration CSV is missing required metric columns; rerun run_explore.py to summarize request-level slack.")
        for row in reader:
            identity = row["config_name"], row["scheduler"]
            if identity not in expected or identity in seen:
                raise ValueError(f"Unexpected or duplicate config/scheduler row: {identity}.")
            seen.add(identity)
            profile = profiles[row["config_name"]]
            rate, channels = int(row["ccg_ops_per_seconds"]), int(row["dma_ch_per_instance"])
            if rate < 1 or channels < 1 or rate != profile["ccg_ops_per_seconds"] or channels != profile["dma_ch_per_instance"]:
                raise ValueError(f"CSV hardware values differ from the inventory: {identity}.")
            group = points.setdefault(channels, {})
            key = rate, row["scheduler"]
            if key in group:
                raise ValueError(f"Multiple configs share the same DMA/CCG/scheduler point: {channels}/{key}.")
            total_violations, total_requests = 0, 0
            for kind in profile.get("workloads", kinds):
                counts = {field: int(row[f"{kind}_{field}"]) for field in count_fields}
                if any(value < 0 for value in counts.values()) or counts["requests"] != counts["successes"] + counts["violations"] + counts["dependency_failures"]:
                    raise ValueError(f"Invalid request counts for {identity}/{kind}.")
                total_violations += counts["violations"]
                total_requests += counts["requests"]
            slacks = {}
            for field in ("geomean", "mean"):
                raw_slack = row[f"total_positive_slack_{field}"]
                slack = float(raw_slack) if raw_slack else None
                if (total_requests and (slack is None or not math.isfinite(slack) or not 0 <= slack <= 1)) or (not total_requests and slack is not None):
                    raise ValueError(f"Invalid request-level positive slack {field} for {identity}.")
                slacks[f"slack_{field}"] = slack
            group[key] = {"violations": total_violations, "requests": total_requests,
                          "violation_ratio": total_violations / total_requests if total_requests else None,
                          **slacks}
    if seen != expected or len(seen) != manifest["row_count"]:
        raise ValueError("Exploration CSV rows do not match the inventory's summarized cases.")
    if not points:
        raise ValueError("No summarized exploration data to visualize.")
    return root, manifest, points


def plot_exploration(root, manifest, points, *, slack_average="gmean"):
    """Save one graph per DMA channel count using the selected request slack mean."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import numpy as np

    if slack_average == "gmean":
        slack_field, average_label = "slack_geomean", "Geomean"
    elif slack_average == "mean":
        slack_field, average_label = "slack_mean", "Mean"
    else:
        raise ValueError(f"Unknown slack average: {slack_average}.")
    present_names = {name for group in points.values() for _, name in group}
    names = [name for name in LABELS if name in present_names]
    paths = []
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        for channels, group in sorted(points.items()):
            rates = sorted({rate for rate, _ in group})
            tick_labels = [f"{rate / 1e12:g}T" if rate >= 1e12 else f"{rate / 1e9:g}G" for rate in rates]
            x = np.arange(len(rates))
            width = .8 / len(names)
            fig, ax = plt.subplots(figsize=(7, 2.2), layout="constrained")
            fig.get_layout_engine().set(rect=(0, 0, 1, .86), w_pad=0, h_pad=0)
            try:
                slack_axis = ax.twinx()
                slack_axis.spines["right"].set_visible(True)
                slack_axis.set_zorder(ax.get_zorder() + 1)
                slack_axis.patch.set_visible(False)
                for column, name in enumerate(names):
                    values = [group.get((rate, name), {}) for rate in rates]
                    violations = [value.get("violation_ratio") for value in values]
                    slacks = [value[slack_field] if value.get(slack_field) is not None else np.nan for value in values]
                    positions = x + (column - (len(names) - 1) / 2) * width
                    present = [i for i, value in enumerate(violations) if value is not None]
                    if present:
                        ax.bar(positions[present], [violations[i] for i in present], width=width,
                               color=COLORS[name], alpha=.45, edgecolor="black", linewidth=.4)
                    slack_axis.plot(x, slacks, color=COLORS[name], marker="o",
                                    markersize=3, linestyle="--", linewidth=1.2)
                ax.set_ylim(0, 1)
                ax.set_yticks([0, .5, 1])
                ax.set_ylabel("SLO violation ratio")
                ax.set_xticks(x, tick_labels, rotation=0)
                ax.set_xlim(-.5, len(rates) - .5)
                ax.set_xlabel("Compute tile throughput (OPS/s)")
                slack_axis.set_ylabel(f"Positive slack ratio")
                slack_axis.set_ylim(0, 1)
                slack_axis.set_yticks([0, .5, 1])
                ax.grid(axis="y", linestyle=":", alpha=.4)
                ax.set_axisbelow(True)
                fig.legend(handles=[Patch(facecolor=COLORS[name], label=LABELS[name]) for name in names],
                           loc="upper center", bbox_to_anchor=(.5, 1), ncol=len(names), frameon=False,
                           borderaxespad=0, borderpad=0)
                fig.legend(handles=[Patch(facecolor="gray", alpha=.45, edgecolor="black", label="SLO violation ratio"),
                                    Line2D([], [], color="black", marker="o", linestyle="--", label=f"{average_label} positive slack ratio")],
                           loc="upper center", bbox_to_anchor=(.5, .91), ncol=2, frameon=False,
                           borderaxespad=0, borderpad=0)
                for extension in ("png", "pdf"):
                    path = root / f"fig_{slack_average}_exploration_dma_{channels}.{extension}"
                    fig.savefig(path, dpi=300, bbox_inches=None, pad_inches=0)
                    paths.append(path)
            finally:
                plt.close(fig)
    return paths


def main(args=None):
    """Read an exploration directory and save figures alongside its summary files."""
    if args is None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("-p", "--profile-dir", type=Path, required=True,
                            help="Directory containing exploration manifest.json and exploration_result.csv.")
        args = vars(parser.parse_args())
    root, manifest, points = load_exploration(args["profile_dir"])
    paths = plot_exploration(root, manifest, points, slack_average="gmean")
    paths.extend(plot_exploration(root, manifest, points, slack_average="mean"))
    for path in paths:
        print(f"Saved {path}")
    return paths


if __name__ == "__main__":
    main()
