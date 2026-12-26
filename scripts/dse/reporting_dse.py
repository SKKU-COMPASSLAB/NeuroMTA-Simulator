"""Markdown summaries and sweep figures for staged hardware DSE results.

Rows are results.csv / stream_results.csv records. A sweep has zero or more
axes (hw_params_dse.PARAMS names); every axis value is read from the row's
CSV column, so the same code serves 1-D stages and multi-axis grids.
"""

from __future__ import annotations

from scripts.dse.hw_params_dse import PARAMS, binary_bytes, format_value, si, value_token


__all__ = ["si", "binary_bytes", "markdown_table", "axis_key", "minimal_points", "knee_points",
           "format_report", "plot_sweep"]
# Categorical slots 1-4 of the reference palette, in SCHEDULERS order.
SCHEDULER_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
SCHEDULER_STYLES = ("-", "--", "-.", ":")
# Ordinal blue ramp (steps 250 ... 700): darker means a larger value of the line axis.
ORDINAL_RAMP = ("#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
                "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
UTILIZATION_TARGETS = ("ccg", "noc", "dma")


def markdown_table(header, rows):
    """Render a GitHub-flavored Markdown table."""
    lines = ["|" + "|".join(header) + "|", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("|" + "|".join(str(cell) for cell in row) + "|" for row in rows)
    return "\n".join(lines)


def _passed(row):
    return str(row["slo_met"]) == "True"


def axis_key(row, axes):
    """Values of the swept axes, in axis order."""
    return tuple(float(row[PARAMS[name].column]) for name in axes)


def _pareto(rows, axes):
    """Rows not dominated by a smaller-or-equal row on every axis (smaller = cheaper)."""
    keys = [axis_key(r, axes) for r in rows]
    return sorted((r for r, k in zip(rows, keys) if not any(
        q != k and all(a <= b for a, b in zip(q, k)) for q in keys)), key=lambda r: axis_key(r, axes))


def minimal_points(rows, axes):
    """Pareto-minimal points at which every request meets its SLO (one device and scheduler)."""
    return _pareto([r for r in rows if _passed(r)], axes)


def knee_points(rows, axes, tolerance_percent):
    """Pareto-minimal points whose worst latency is within tolerance of the sweep's best."""
    if not rows:
        return []
    best = min(float(r["worst_latency_ms"]) for r in rows)
    return _pareto([r for r in rows if float(r["worst_latency_ms"]) <= best * (1 + tolerance_percent / 100)],
                   axes)


def _number(value, digits=2):
    return f"{float(value):.{digits}f}"


def _mark(row):
    return "✓" if _passed(row) else "✗"


def _values(row, axes):
    return [format_value(name, row[PARAMS[name].column]) for name in axes]


def _setting(row, axes):
    return "`" + ", ".join(f"{name}={value}" for name, value in zip(axes, _values(row, axes))) + "`" if axes \
        else "`base`"


def _fix(device, row, axes):
    return " ".join(f"--fix {device}:{name}={value_token(name, row[PARAMS[name].column])}" for name in axes)


def _arrivals(stream):
    if stream["count"] == 1:
        return f"{stream['offset_ms']:g}"
    return f"{stream['offset_ms']:g} + {stream['period_ms']:g}·i (i < {stream['count']})"


def _params(params):
    return ", ".join(f"{k}={'x'.join(map(str, v)) if isinstance(v, list) else v}" for k, v in params.items())


def _scenario_section(scenario):
    streams = scenario["streams"]
    requests = sum(s["count"] for s in streams)
    lines = [
        f"Scenario `{scenario['name']}`: {requests} request(s) in {len(streams)} stream(s). "
        "A point passes when every request meets its stream's SLO.", "",
        markdown_table(("Stream", "Model", "Parameters", "Batch", "Requests", "Arrival (ms)", "SLO (ms)",
                        "Virtual share"),
                       [(s["name"], s["kind"], _params(s["params"]), s["batch"], s["count"], _arrivals(s),
                         f"{s['slo_ms']:g}", s["share"]) for s in streams]), ""]
    if requests == 1:
        lines.extend([
            "> Single request: its kernels run strictly in program order, so Sequential, Preemptive, and "
            "Virtual are identical by construction; only Spatial (kernel resizing) can differ. Use a "
            "multi-request scenario to compare schedulers.", ""])
    return lines


def _hardware_section(profiles, axes, fixed):
    """One row per device: static layout, then every parameter (swept, fixed by the stage, or base)."""
    devices = {}
    for profile in profiles:
        devices.setdefault(profile["device_config"], profile)

    def cell(device, name, profile):
        if name in axes.get(device, ()):
            return "**swept**"
        value = format_value(name, profile[PARAMS[name].column])
        return f"**{value}**" if name in fixed.get(device, {}) else value

    return [
        "## Hardware", "",
        "Swept parameters vary per point; **bold** values are fixed by the plan, earlier stages, or `--fix`; "
        "the rest are the base device's values.", "",
        markdown_table(("Device", "NoC mesh", "CCG mesh", "Memory", *PARAMS),
                       [(device, p["noc_mesh"], f"{p['ccg_mesh']} ({p['ccg_tiles']})", p["memory_model"],
                         *(cell(device, name, p) for name in PARAMS)) for device, p in devices.items()]), ""]


def _grid(rows, schedulers, axes, render):
    """Table rows: axis values, then one rendered cell per scheduler."""
    cells = {(axis_key(r, axes), r["scheduler"]): r for r in rows}
    keys = sorted({axis_key(r, axes) for r in rows})
    sample = {axis_key(r, axes): r for r in rows}
    return markdown_table(
        (*(axes or ("point",)), *schedulers),
        [(*(_values(sample[key], axes) or ["base"]),
          *(render(cells[key, s]) if (key, s) in cells else "-" for s in schedulers)) for key in keys])


def format_report(experiment, scenario, schedulers, profiles, rows, stream_rows, axes, *, stage=None,
                  fixed=None, knee_percent=5.0):
    """Markdown: stage, scenario, hardware, then per device latency, utilization, and recommendations.

    axes maps each device to its swept parameter names; fixed maps each device
    to {name: value} set by the plan, earlier stages, or --fix.
    """
    fixed = fixed or {}
    stage = stage or {}
    title = f"# {experiment}" + (f": stage `{stage['stage']}` of plan `{stage['plan']}`" if stage.get("stage") else "")
    sections = [title, ""]
    if stage.get("description"):
        sections.extend([stage["description"], ""])
    sections.extend(_scenario_section(scenario))
    sections.extend(_hardware_section(profiles, axes, fixed))
    multi = sum(s["count"] for s in scenario["streams"]) > 1
    for device in dict.fromkeys(r["device_config"] for r in rows):
        device_axes = tuple(axes.get(device, ()))
        device_rows = [r for r in rows if r["device_config"] == device]
        swept = ", ".join(f"`{name}` ({PARAMS[name].label})" for name in device_axes) or "nothing (base point)"
        sections.extend([
            f"## `{device}`", "", f"Swept: {swept}.", "",
            "### Worst request latency (ms) and SLO", "",
            "✓ = every request meets its SLO" + ("; misses/requests follow ✗." if multi else "."), "",
            _grid(device_rows, schedulers, device_axes, lambda r: f"{_number(r['worst_latency_ms'])} {_mark(r)}"
                  + (f" {r['deadline_misses']}/{r['requests']}" if multi and not _passed(r) else "")), "",
            "### Device utilization over the run (%): CCG / NoC / DMA", "",
            _grid(device_rows, schedulers, device_axes, lambda r: " / ".join(
                _number(r[f"{t}_utilization_percent"], 1) for t in UTILIZATION_TARGETS)), ""])
        if multi:
            for spec in scenario["streams"]:
                group = [r for r in stream_rows if r["device_config"] == device and r["stream"] == spec["name"]]
                sections.extend([
                    f"### `{spec['name']}` worst latency (ms), SLO {spec['slo_ms']:g} ms", "",
                    _grid(group, schedulers, device_axes,
                          lambda r: f"{_number(r['worst_latency_ms'])} {_mark(r)}"), ""])
        if device_axes:
            sections.extend([
                "### Candidates (decide manually)", "",
                f"SLO-minimal: the smallest settings at which every request meets its SLO. Knee: the smallest "
                f"settings within {knee_percent:g}% of the sweep's best worst latency. Several entries mean the "
                "axes trade off (Pareto front).", "",
                markdown_table(("Scheduler", "SLO-minimal", "Knee (≤ best + {:g}%)".format(knee_percent)), [
                    (scheduler,
                     "<br>".join(f"{_setting(r, device_axes)} slack {float(r['worst_slack_ms']):+.2f} ms"
                                 for r in minimal_points(group, device_axes)) or "none",
                     "<br>".join(f"{_setting(r, device_axes)} {_number(r['worst_latency_ms'])} ms"
                                 for r in knee_points(group, device_axes, knee_percent)))
                    for scheduler in schedulers
                    for group in [[r for r in device_rows if r["scheduler"] == scheduler]]]), ""])
            choice = next((m for s in reversed(schedulers) for m in minimal_points(
                [r for r in device_rows if r["scheduler"] == s], device_axes)[:1]), None)
            if choice is not None:
                sections.extend([
                    f"To fix the {choice['scheduler']} SLO-minimal setting in the next stage, set it as this "
                    f"stage's `chosen` value in the plan, or pass `{_fix(device, choice, device_axes)}`.", ""])
    sections.extend([
        "Latency is arrival-to-completion of a request, including queueing. Run utilization is whole-device "
        "utilization over [0, last completion), including idle resources; per-stream utilization in "
        "`stream_results.csv` averages each request's [first kernel start, completion) window. Every run is "
        "listed in `results.csv`.", ""])
    return "\n".join(sections)


def plot_sweep(path, rows, schedulers, axes, *, metric, ylabel, title, slo=None, percentage=False,
               integer=False):
    """x = first axis. One axis: one panel, a line per scheduler. More: a panel per scheduler,
    a line per combination of the remaining axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    axes = tuple(axes)
    x_axis, line_axes = (axes[0] if axes else None), axes[1:]
    x_values = sorted({axis_key(r, axes[:1]) for r in rows})
    position = {value: index for index, value in enumerate(x_values)}
    if line_axes:
        panels = [(s.capitalize(), [r for r in rows if r["scheduler"] == s]) for s in schedulers]
        combos = sorted({axis_key(r, line_axes) for r in rows})
        ramp = [ORDINAL_RAMP[i] for i in np.linspace(0, len(ORDINAL_RAMP) - 1, len(combos)).round().astype(int)]
        series = [(", ".join(f"{n}={format_value(n, v)}" for n, v in zip(line_axes, combo)),
                   lambda r, combo=combo: axis_key(r, line_axes) == combo,
                   dict(color=color, linestyle="-", marker=MARKERS[i % len(MARKERS)]))
                  for i, (combo, color) in enumerate(zip(combos, ramp))]
    else:
        panels = [(None, rows)]
        series = [(s.capitalize(), lambda r, s=s: r["scheduler"] == s,
                   dict(color=SCHEDULER_COLORS[i % len(SCHEDULER_COLORS)],
                        linestyle=SCHEDULER_STYLES[i % len(SCHEDULER_STYLES)], marker=MARKERS[i % len(MARKERS)]))
                  for i, s in enumerate(schedulers)]
    surface, muted, ink = "#fcfcfb", "#898781", "#52514e"
    with plt.rc_context({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink}):
        fig, grid = plt.subplots(1, len(panels), figsize=(max(8, 4 * len(panels)), 4.6),
                                 sharey=True, squeeze=False, layout="constrained", facecolor=surface)
        try:
            values = []
            for ax, (panel_title, panel_rows) in zip(grid[0], panels):
                ax.set_facecolor(surface)
                for index, (label, member, style) in enumerate(series):
                    points = sorted((position[axis_key(r, axes[:1])], float(r[metric]))
                                    for r in panel_rows if member(r))
                    if not points:
                        continue
                    x, y = zip(*points)
                    values.extend(y)
                    if integer:
                        # Equal counts would hide each other; dodge lines slightly.
                        y = [v + (index - (len(series) - 1) / 2) * 0.06 for v in y]
                    # Later series get smaller markers, so identical series stay visible as rings.
                    ax.plot(x, y, linewidth=2, markersize=max(11 - 2 * index, 5), markeredgecolor=surface,
                            markeredgewidth=1, label=label, zorder=3 + index, **style)
                if slo is not None:
                    ax.axhline(slo, color="firebrick", linestyle="--", linewidth=1,
                               label=f"SLO {slo:g} ms", zorder=2)
                    values.append(slo)
                ax.set_xticks(range(len(x_values)),
                              [format_value(x_axis, v[0]) for v in x_values] if x_axis else ["base"])
                ax.set_xlabel(f"{PARAMS[x_axis].label} ({x_axis})" if x_axis else "base hardware")
                if panel_title:
                    ax.set_title(panel_title, color=ink)
                ax.grid(axis="y", linestyle=":", color=muted, alpha=0.5)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
                if integer:
                    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            grid[0][0].set_ylabel(ylabel)
            top = max(max(values, default=0) * 1.12, 1)
            grid[0][0].set_ylim(0, min(100, top) if percentage else top)
            handles, labels = grid[0][0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 5), frameon=False,
                       fontsize=9)
            fig.suptitle(title, color="#0b0b0b")
            fig.savefig(path, dpi=150, facecolor=surface)
        finally:
            plt.close(fig)
    return path
