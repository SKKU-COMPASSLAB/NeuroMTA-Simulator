"""Plot slack/deadline-miss ratios and throughput/response-time ablations."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dac2027.common.cli import CACHE_DIR
from scripts.dac2027.common.registry import COLORS, LABELS, SCENARIOS, WORKLOAD_LABELS
from scripts.dac2027.common.visualization import read_profile_csv


SCHEDULERS = ("sequential", "preemptive", "virtual", "respas")
# Shared order and labels for throughput and response-time ablations.
ABLATION_SCHEDULERS = ("virtual", "spatial", "spatial_resizing", "spatial_pressure", "respas")
ABLATION_LABELS = {"virtual": "Static", "spatial": "Dynamic", "spatial_resizing": "Dynamic+Resize",
                     "spatial_pressure": "Dynamic+Placement", "respas": "RESPAS"}
# Per-request logical operations from .dev/dev_sh.md, "Roofline — 현재 코드 기준" (MAC = 2 ops).
TASK_GOPS = {
    "adas": {"object.det": 25.052, "road.seg": 12.975, "driver.monitor": .445},
    "vr": {"hand.track": 3.249, "eye.pipeline": 2.324},
    "ar": {"speech.pipeline": 24.961, "semantic.seg": 5.750, "object.det": 6.312,
           "depth.est": 6.648, "plane.det": 90.628},
}


def load_slo_results(profile_dir, *, schedulers=None):
    """Read completed cases only; distinguish missing cases from zero violations."""
    root = Path(profile_dir).expanduser()
    if not root.is_dir():
        cached = CACHE_DIR / root.name
        if not cached.is_dir():
            raise FileNotFoundError(f"Profile directory not found: {root} or {cached}.")
        root = cached
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("request_contract") != "periodic_serial_deadline_abort":
        raise ValueError("SLO visualization requires a periodic SLO violation profile.")
    completed = {(case["scenario"], case["scheduler"]) for case in manifest["cases"]
                 if case["status"] == "completed" and (schedulers is None or case["scheduler"] in schedulers)}
    if not completed:
        raise ValueError("No completed SLO profiling cases to visualize.")
    results = {key: {} for key in completed}
    path = root / "slo_summary.csv"
    for row in read_profile_csv(path):
        key = row["scenario"], row["scheduler"]
        kind = row["workload_kind"]
        if key not in completed or kind == "__all__":
            continue
        if key[0] not in WORKLOAD_LABELS or key[1] not in LABELS or kind not in WORKLOAD_LABELS[key[0]] or kind in results[key]:
            raise ValueError(f"Unexpected or duplicate task summary in {path}: {key}, {kind}.")
        try:
            requests, violations = int(row["requests"]), int(row["violations"])
        except (KeyError, ValueError) as error:
            raise ValueError(f"Invalid request/violation counts in {path}: {key}, {kind}.") from error
        if not 0 <= violations <= requests:
            raise ValueError(f"Invalid request/violation counts in {path}: {key}, {kind}.")
        results[key][kind] = violations
    for (scenario, scheduler), values in results.items():
        if scenario not in WORKLOAD_LABELS or scheduler not in LABELS or set(values) != set(WORKLOAD_LABELS[scenario]):
            raise ValueError(f"Incomplete task summaries in {path}: {scenario}/{scheduler}.")
    return root, results


def load_request_metrics(root, counts):
    """Return worst slack ratios, violation rates and completed-request means."""
    responses = {key: {kind: [] for kind in tasks} for key, tasks in counts.items()}
    slack_ratios = {key: {kind: None for kind in tasks} for key, tasks in counts.items()}
    totals = {key: {kind: 0 for kind in tasks} for key, tasks in counts.items()}
    violations = {key: {kind: 0 for kind in tasks} for key, tasks in counts.items()}
    identifiers = set()
    path = root / "slo_requests.csv"
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["scenario"], row["scheduler"]
            if key not in counts:
                continue
            kind = row["workload_kind"]
            identifier = (*key, row["workload_id"])
            if kind not in counts[key] or identifier in identifiers:
                raise ValueError(f"Unexpected or duplicate request in {path}: {identifier}.")
            identifiers.add(identifier)
            totals[key][kind] += 1
            status = row["status"]
            if status in ("SLO_VIOLATED", "DEPENDENCY_FAILED"):
                violations[key][kind] += int(status == "SLO_VIOLATED")
                slack = 0.0
            elif status == "COMPLETED":
                try:
                    response, budget = float(row["response_ms"]), float(row["slo_ms"])
                except (KeyError, ValueError) as error:
                    raise ValueError(f"Missing response time or SLO in {path}: {identifier}.") from error
                if not math.isfinite(response) or not math.isfinite(budget) or response < 0 or budget <= 0:
                    raise ValueError(f"Invalid response time or SLO in {path}: {identifier}.")
                if response == 0:
                    raise ValueError(f"Throughput requires positive response times: {key}, {kind}.")
                responses[key][kind].append(response)
                slack = (budget - response) / budget
            else:
                raise ValueError(f"Nonterminal or unknown request status in {path}: {identifier}.")
            previous = slack_ratios[key][kind]
            slack_ratios[key][kind] = slack if previous is None else min(previous, slack)
    for row in read_profile_csv(root / "slo_summary.csv"):
        key = row["scenario"], row["scheduler"]
        kind = row["workload_kind"]
        if key in counts and kind != "__all__":
            if totals[key][kind] != int(row["requests"]) or violations[key][kind] != counts[key][kind]:
                raise ValueError(f"Request counts do not match the SLO summary: {key}, {kind}.")
    violation_rates = {key: {kind: violations[key][kind] / total if total else None
                             for kind, total in tasks.items()} for key, tasks in totals.items()}
    mean_responses = {key: {kind: math.fsum(values) / len(values) if values else None
                            for kind, values in tasks.items()} for key, tasks in responses.items()}
    throughputs = {key: {kind: math.fsum(TASK_GOPS[key[0]][kind] * 1000 / response for response in values)
                         / len(values) if values else None for kind, values in tasks.items()}
                   for key, tasks in responses.items()}
    return slack_ratios, violation_rates, mean_responses, throughputs


def plot_fig1(root, slack_ratios, violation_rates):
    """Save positive slack and downward deadline-miss bars on one shared axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    filename = "fig1_slack_and_deadline_miss_ratio"
    scenarios = [scenario for scenario in SCENARIOS if any((scenario, name) in slack_ratios for name in SCHEDULERS)]
    names = [name for name in SCHEDULERS if any((scenario, name) in slack_ratios for scenario in scenarios)]
    if not scenarios:
        for extension in ("png", "pdf"):
            (root / f"{filename}.{extension}").unlink(missing_ok=True)
        return []
    violation_hatch = "////"
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": .4}):
        fig, ax = plt.subplots(figsize=(7, 2.6), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, .8), w_pad=0, h_pad=0)
        try:
            width = .8 / len(names)
            task_positions, task_labels, scenario_groups = [], [], []
            offset = 0
            for scenario in scenarios:
                labels = WORKLOAD_LABELS[scenario]
                x = np.arange(len(labels)) + offset
                task_positions.extend(x)
                task_labels.extend(labels.values())
                scenario_groups.append((scenario, x[0], x[-1]))
                offset = x[-1] + 1.5
                for column, name in enumerate(names):
                    if (scenario, name) not in slack_ratios:
                        continue
                    values = [slack_ratios[scenario, name][kind] for kind in labels]
                    positions = x + (column - (len(names) - 1) / 2) * width
                    present = [i for i, value in enumerate(values) if value is not None]
                    if present:
                        ax.bar(positions[present], [values[i] for i in present], width=width,
                               color=COLORS[name], edgecolor="black", linewidth=.4)
                    for i in set(range(len(values))) - set(present):
                        ax.text(positions[i], .03, "N/A", transform=ax.get_xaxis_transform(),
                                ha="center", va="bottom", rotation=90, fontsize=7, color="red")
                    rates = [violation_rates[scenario, name][kind] for kind in labels]
                    violated = [i for i, rate in enumerate(rates) if rate is not None and rate > 0]
                    if violated:
                        ax.bar(positions[violated], [-rates[i] for i in violated], width=width,
                               color=COLORS[name], edgecolor="black", linewidth=.4, hatch=violation_hatch)
                    for i in violated:
                        ax.text(positions[i], .03, "Violated", color="red", ha="center", va="bottom",
                                rotation=90, fontsize=7)
            ax.set_ylabel("Positive\nSlack\nRatio\n\n\nDeadline\nMiss\nRatio",
                          rotation=0, ha="center", va="center", labelpad=24)
            ax.set_ylim(-1, 1)
            # Negative bar lengths encode positive violation rates.
            ax.set_yticks([-1, -.5, 0, .5, 1], ["1", "0.5", "0", "0.5", "1"])
            ax.spines["bottom"].set_position(("data", 0))
            # Keep task labels below the bars while retaining the zero-axis line.
            ax.set_xticks(task_positions)
            ax.tick_params(axis="x", labelbottom=False)
            task_axis = ax.secondary_xaxis("bottom")
            task_axis.set_xticks(task_positions, task_labels, rotation=0, ha="center")
            task_axis.tick_params(axis="x", length=0)
            task_axis.spines["bottom"].set_visible(False)
            for index, (scenario, start, end) in enumerate(scenario_groups):
                if index:
                    boundary = (scenario_groups[index - 1][2] + start) / 2
                    ax.axvline(boundary, color="black", linewidth=.6)
                ax.annotate(scenario.upper(), xy=((start + end) / 2, 0),
                            xycoords=ax.get_xaxis_transform(), xytext=(0, -22),
                            textcoords="offset points", ha="center", va="top", annotation_clip=False)
            ax.set_xlim(task_positions[0] - .5, task_positions[-1] + .5)
            ax.set_xlabel("")
            ax.grid(axis="y", linestyle=":", alpha=.4)
            ax.set_axisbelow(True)
            fig.legend(handles=[Patch(facecolor=COLORS[name], edgecolor="black", label=LABELS[name]) for name in names],
                       loc="upper center", bbox_to_anchor=(.5, 1), ncol=len(names), frameon=False, borderaxespad=0)
            fig.legend(handles=[Patch(facecolor="white", edgecolor="black", label="Positive Slack Ratio"),
                                Patch(facecolor="white", edgecolor="black", hatch=violation_hatch, label="Deadline Miss Ratio")],
                       loc="upper center", bbox_to_anchor=(.5, .9), ncol=2, frameon=False, borderaxespad=0)
            paths = []
            for extension in ("png", "pdf"):
                path = root / f"{filename}.{extension}"
                fig.savefig(path, dpi=300, bbox_inches=None, pad_inches=0)
                paths.append(path)
            return paths
        finally:
            plt.close(fig)


def plot_fig2(root, throughputs):
    """Save mean-throughput ablations as grouped bars on separate scenario axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    filename = "fig2_ablation_throughput"
    scenarios = [scenario for scenario in SCENARIOS if any((scenario, name) in throughputs for name in ABLATION_SCHEDULERS)]
    names = [name for name in ABLATION_SCHEDULERS if any((scenario, name) in throughputs for scenario in scenarios)]
    if not scenarios:
        for extension in ("png", "pdf"):
            (root / f"{filename}.{extension}").unlink(missing_ok=True)
        return []
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, len(scenarios), figsize=(7, 2), sharey=False, squeeze=False,
                                 layout="constrained", gridspec_kw={"width_ratios": [len(WORKLOAD_LABELS[s]) for s in scenarios]})
        fig.get_layout_engine().set(rect=(0, 0, 1, .9), w_pad=0, h_pad=0)
        try:
            width = .8 / len(names)
            for index, (ax, scenario) in enumerate(zip(axes[0], scenarios)):
                labels = WORKLOAD_LABELS[scenario]
                x = np.arange(len(labels))
                minimum, maximum = 0.0, 0.0
                for column, name in enumerate(names):
                    if (scenario, name) not in throughputs:
                        continue
                    values = [throughputs[scenario, name][kind] for kind in labels]
                    positions = x + (column - (len(names) - 1) / 2) * width
                    present = [i for i, value in enumerate(values) if value is not None]
                    if present:
                        samples = [values[i] for i in present]
                        minimum, maximum = min(minimum, min(samples)), max(maximum, max(samples))
                        ax.bar(positions[present], samples, width=width,
                               color=COLORS[name], edgecolor="black", linewidth=.4)
                    for i in set(range(len(values))) - set(present):
                        ax.text(positions[i], .03, "N/A", transform=ax.get_xaxis_transform(),
                                ha="center", va="bottom", rotation=90, fontsize=7, color="red")
                ax.set_xticks(x, list(labels.values()))
                ax.set_xlabel(scenario.upper())
                if index == 0:
                    ax.set_ylabel("Throughput (GOPS)")
                ax.set_ylim(minimum * 1.12, max(1, maximum * 1.12))
                ax.grid(axis="y", linestyle=":", alpha=.4)
                ax.set_axisbelow(True)
            fig.legend(handles=[Patch(facecolor=COLORS[name], edgecolor="black", label=ABLATION_LABELS[name]) for name in names],
                       loc="upper center", bbox_to_anchor=(.5, 1), ncol=len(names), frameon=False, borderaxespad=0)
            paths = []
            for extension in ("png", "pdf"):
                path = root / f"{filename}.{extension}"
                fig.savefig(path, dpi=300, bbox_inches=None, pad_inches=0)
                paths.append(path)
            return paths
        finally:
            plt.close(fig)


def plot_fig3(root, mean_responses):
    """Save Static-relative speedups on one shared axis with scenario separators."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    filename = "fig3_ablation_response_time"
    scenarios = [scenario for scenario in SCENARIOS if any((scenario, name) in mean_responses for name in ABLATION_SCHEDULERS)]
    names = [name for name in ABLATION_SCHEDULERS if any((scenario, name) in mean_responses for scenario in scenarios)]
    if not scenarios:
        for extension in ("png", "pdf"):
            (root / f"{filename}.{extension}").unlink(missing_ok=True)
        return []
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(7, 2), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, .9), w_pad=0, h_pad=0)
        try:
            width = .8 / len(names)
            task_positions, task_labels, scenario_groups = [], [], []
            offset, maximum = 0, 1.0
            for scenario in scenarios:
                labels = WORKLOAD_LABELS[scenario]
                x = np.arange(len(labels)) + offset
                task_positions.extend(x)
                task_labels.extend(labels.values())
                scenario_groups.append((scenario, x[0], x[-1]))
                offset = x[-1] + 1.5
                baseline = mean_responses.get((scenario, "virtual"), {})
                for column, name in enumerate(names):
                    if (scenario, name) not in mean_responses:
                        continue
                    values = []
                    for kind in labels:
                        reference = baseline.get(kind)
                        response = mean_responses[scenario, name][kind]
                        values.append(reference / response if reference is not None and reference > 0
                                      and response is not None and response > 0 else None)
                    positions = x + (column - (len(names) - 1) / 2) * width
                    present = [i for i, value in enumerate(values) if value is not None]
                    if present:
                        samples = [values[i] for i in present]
                        maximum = max(maximum, max(samples))
                        ax.bar(positions[present], samples, width=width,
                               color=COLORS[name], edgecolor="black", linewidth=.4)
                    for i in set(range(len(values))) - set(present):
                        ax.text(positions[i], .03, "N/A", transform=ax.get_xaxis_transform(),
                                ha="center", va="bottom", rotation=90, fontsize=7, color="red")
            ax.set_ylabel("Speedup")
            ax.axhline(1, color="gray", linestyle="--", linewidth=.7)
            ax.set_ylim(0, maximum * 1.12)
            ax.set_xticks(task_positions, task_labels, rotation=0, ha="center")
            for index, (scenario, start, end) in enumerate(scenario_groups):
                if index:
                    boundary = (scenario_groups[index - 1][2] + start) / 2
                    ax.axvline(boundary, color="black", linewidth=.6)
                ax.annotate(scenario.upper(), xy=((start + end) / 2, 0),
                            xycoords=ax.get_xaxis_transform(), xytext=(0, -22),
                            textcoords="offset points", ha="center", va="top", annotation_clip=False)
            ax.set_xlim(task_positions[0] - .5, task_positions[-1] + .5)
            ax.set_xlabel("")
            ax.grid(axis="y", linestyle=":", alpha=.4)
            ax.set_axisbelow(True)
            fig.legend(handles=[Patch(facecolor=COLORS[name], edgecolor="black", label=ABLATION_LABELS[name]) for name in names],
                       loc="upper center", bbox_to_anchor=(.5, 1), ncol=len(names), frameon=False, borderaxespad=0,
                       columnspacing=.9, handletextpad=.4, handlelength=1.4)
            paths = []
            for extension in ("png", "pdf"):
                path = root / f"{filename}.{extension}"
                fig.savefig(path, dpi=300, bbox_inches=None, pad_inches=0)
                paths.append(path)
            return paths
        finally:
            plt.close(fig)


def plot_fig4(root, mean_responses):
    """Save mean completed-request response times in milliseconds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    filename = "fig4_speedup_comparison"
    scenarios = [scenario for scenario in SCENARIOS if any((scenario, name) in mean_responses for name in SCHEDULERS)]
    names = [name for name in SCHEDULERS if any((scenario, name) in mean_responses for scenario in scenarios)]
    if not scenarios:
        for extension in ("png", "pdf"):
            (root / f"{filename}.{extension}").unlink(missing_ok=True)
        return []
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, len(scenarios), figsize=(7, 2), sharey=False, squeeze=False,
                                 layout="constrained", gridspec_kw={"width_ratios": [len(WORKLOAD_LABELS[s]) for s in scenarios]})
        fig.get_layout_engine().set(rect=(0, 0, 1, .9), w_pad=0, h_pad=0)
        try:
            width = .8 / len(names)
            for index, (ax, scenario) in enumerate(zip(axes[0], scenarios)):
                labels = WORKLOAD_LABELS[scenario]
                x = np.arange(len(labels))
                maximum = 0.0
                for column, name in enumerate(names):
                    if (scenario, name) not in mean_responses:
                        continue
                    values = [mean_responses[scenario, name][kind] for kind in labels]
                    positions = x + (column - (len(names) - 1) / 2) * width
                    present = [i for i, value in enumerate(values) if value is not None]
                    if present:
                        samples = [values[i] for i in present]
                        maximum = max(maximum, max(samples))
                        ax.bar(positions[present], samples, width=width,
                               color=COLORS[name], edgecolor="black", linewidth=.4)
                    for i in set(range(len(values))) - set(present):
                        ax.text(positions[i], .03, "N/A", transform=ax.get_xaxis_transform(),
                                ha="center", va="bottom", rotation=90, fontsize=7, color="red")
                ax.set_xticks(x, list(labels.values()))
                ax.set_xlabel(scenario.upper())
                if index == 0:
                    ax.set_ylabel("Response time (ms)")
                ax.set_ylim(0, maximum * 1.12 if maximum > 0 else 1)
                ax.grid(axis="y", linestyle=":", alpha=.4)
                ax.set_axisbelow(True)
            fig.legend(handles=[Patch(facecolor=COLORS[name], edgecolor="black", label=LABELS[name]) for name in names],
                       loc="upper center", bbox_to_anchor=(.5, 1.02), ncol=len(names), frameon=False, borderaxespad=0)
            paths = []
            for extension in ("png", "pdf"):
                path = root / f"{filename}.{extension}"
                fig.savefig(path, dpi=300, bbox_inches=None, pad_inches=0)
                paths.append(path)
            return paths
        finally:
            plt.close(fig)


def plot_fig5(root, slack_ratios):
    """Save worst-case positive slack ratios on one shared scenario-grouped axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    filename = "fig5_slack_analysis"
    scenarios = [scenario for scenario in SCENARIOS if any((scenario, name) in slack_ratios for name in SCHEDULERS)]
    names = [name for name in SCHEDULERS if any((scenario, name) in slack_ratios for scenario in scenarios)]
    if not scenarios:
        for extension in ("png", "pdf"):
            (root / f"{filename}.{extension}").unlink(missing_ok=True)
        return []
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(7, 2), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, .9), w_pad=0, h_pad=0)
        try:
            width = .8 / len(names)
            task_positions, task_labels, scenario_groups = [], [], []
            offset = 0
            for scenario in scenarios:
                labels = WORKLOAD_LABELS[scenario]
                x = np.arange(len(labels)) + offset
                task_positions.extend(x)
                task_labels.extend(labels.values())
                scenario_groups.append((scenario, x[0], x[-1]))
                offset = x[-1] + 1.5
                for column, name in enumerate(names):
                    if (scenario, name) not in slack_ratios:
                        continue
                    values = [slack_ratios[scenario, name][kind] for kind in labels]
                    positions = x + (column - (len(names) - 1) / 2) * width
                    present = [i for i, value in enumerate(values) if value is not None]
                    if present:
                        ax.bar(positions[present], [values[i] for i in present], width=width,
                               color=COLORS[name], edgecolor="black", linewidth=.4)
                    for i in set(range(len(values))) - set(present):
                        ax.text(positions[i], .03, "N/A", transform=ax.get_xaxis_transform(),
                                ha="center", va="bottom", rotation=90, fontsize=7, color="red")
            ax.set_ylabel("Positive Slack Ratio", ha="center", va="center")
            ax.set_ylim(0, 1)
            ax.set_yticks([0, .5, 1])
            ax.set_xticks(task_positions, task_labels, rotation=0, ha="center")
            for index, (scenario, start, end) in enumerate(scenario_groups):
                if index:
                    boundary = (scenario_groups[index - 1][2] + start) / 2
                    ax.axvline(boundary, color="black", linewidth=.6)
                ax.annotate(scenario.upper(), xy=((start + end) / 2, 0),
                            xycoords=ax.get_xaxis_transform(), xytext=(0, -22),
                            textcoords="offset points", ha="center", va="top", annotation_clip=False)
            ax.set_xlim(task_positions[0] - .5, task_positions[-1] + .5)
            ax.set_xlabel("")
            ax.grid(axis="y", linestyle=":", alpha=.4)
            ax.set_axisbelow(True)
            fig.legend(handles=[Patch(facecolor=COLORS[name], edgecolor="black", label=LABELS[name]) for name in names],
                       loc="upper center", bbox_to_anchor=(.5, 1), ncol=len(names), frameon=False, borderaxespad=0)
            paths = []
            for extension in ("png", "pdf"):
                path = root / f"{filename}.{extension}"
                fig.savefig(path, dpi=300, bbox_inches=None, pad_inches=0)
                paths.append(path)
            return paths
        finally:
            plt.close(fig)


def main(args):
    """Save the ratio, ablation and scheduler comparison figures as PNG and PDF."""
    root, counts = load_slo_results(args["profile_dir"], schedulers=SCHEDULERS + ABLATION_SCHEDULERS)
    slack_ratios, violation_rates, mean_responses, throughputs = load_request_metrics(root, counts)
    paths = []
    paths.extend(plot_fig1(root, slack_ratios, violation_rates))
    paths.extend(plot_fig2(root, throughputs))
    paths.extend(plot_fig3(root, mean_responses))
    paths.extend(plot_fig4(root, mean_responses))
    paths.extend(plot_fig5(root, slack_ratios))
    for path in paths:
        print(f"Saved {path}")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--profile-dir", type=Path, required=True,
                        help="Profile directory path, or a name below scripts/dac2027/.cache.")
    main(vars(parser.parse_args()))
