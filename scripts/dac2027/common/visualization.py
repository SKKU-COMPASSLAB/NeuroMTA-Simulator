"""Saved-profile validation and title-free paper figures; no simulator imports."""

import csv
import json
import math
from pathlib import Path

from .registry import (COLORS, FIGURES, LABELS, SCENARIOS, SCHEMA_VERSION, VARIANTS,
                       WORKLOAD_LABELS, COMPILER_MESH_POLICY, SPATIAL_RESIZE_POLICY,
                       SPATIAL_ADMISSION_POLICY, SPATIAL_PLACEMENT_POLICY,
                       SPATIAL_LOCALITY_MODEL, scheduler_variants)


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


def ccg_core_utilization(resource_dir):
    """Return each physical CCG's interval-average utilization, including zeros."""
    path = Path(resource_dir) / "ccg_summary.csv"
    return [100 * profile_number(row, "utilization", path) for row in read_profile_csv(path)]


def dma_channel_utilization(resource_dir):
    """Normalize combined read/write bandwidth for each DMA engine/channel."""
    path = Path(resource_dir) / "dma_summary.csv"
    values = {}
    for row in read_profile_csv(path):
        channel = (int(row["instance_id"]), int(row["channel_id"]))
        if min(channel) < 0 or channel in values:
            raise ValueError(f"Invalid or duplicate DMA engine/channel in {path}: {channel}.")
        peak = profile_number(row, "peak_bytes_per_cycle", path)
        if peak <= 0:
            raise ValueError(f"No positive DMA channel bandwidth capacity in {path}.")
        values[channel] = 100 * profile_number(row, "avg_bytes_per_cycle", path) / peak
    return values


def load_resource_results(root, results):
    """Read device activity during each completed task's execution interval.

    Concurrent tasks contribute to the same physical resources. These interval
    profiles describe device activity, not traffic attributed to a single task.
    """
    resources = {}
    for scenario, name in results:
        directory = root / scenario / name
        path = directory / "request_utilization.csv"
        requests = {row["workload_id"]: row for row in read_profile_csv(directory / "workload_profile.csv")}
        tasks = {}
        for row in read_profile_csv(path):
            kind, identifier = row["workload_kind"], row["workload_id"]
            if kind not in WORKLOAD_LABELS[scenario] or kind in tasks or identifier != f"{kind}.0":
                raise ValueError(f"Unexpected or duplicate task interval in {path}.")
            start, end, length = [profile_number(row, key, path) for key in
                                  ("start_cycle", "completion_cycle", "measurement_cycles")]
            request = requests[identifier]
            if (end <= start or length != end - start or start != float(request["start_cycle"])
                    or end != float(request["completion_cycle"])
                    or row["activity_scope"] != "device_during_request_execution"):
                raise ValueError(f"Incorrect task execution interval in {path}: {identifier}.")
            resource_dir = directory / row["resource_dir"]
            config = json.loads((resource_dir / "config.json").read_text())
            if config["start_cycle"] != start or config["end_cycle"] != end:
                raise ValueError(f"Resource profile does not match task interval: {resource_dir}.")
            tasks[kind] = {"ccg": ccg_core_utilization(resource_dir),
                           "noc": noc_link_utilization(resource_dir),
                           "dma": dma_channel_utilization(resource_dir)}
        if set(tasks) != set(WORKLOAD_LABELS[scenario]):
            raise ValueError(f"Incomplete task resource profiles in {path}.")
        resources[scenario, name] = tasks
    return resources


def _validate_profile_settings(profile):
    """Validate one run's scheduler settings, including a merged scenario's source."""
    schedulers = profile["schedulers"]
    if not schedulers or len(set(schedulers)) != len(schedulers) or set(schedulers) - set(VARIANTS):
        raise ValueError("Invalid scheduler selection in profile settings.")
    compiler_policy = profile.get("compiler_mesh_policy")
    resize_policy = profile.get("spatial_resize_policy")
    admission_policy = profile.get("spatial_admission_policy")
    # Missing admission metadata preserves prefix semantics in saved bundles.
    if ((compiler_policy, resize_policy, admission_policy) not in
            ((None, None, None), (COMPILER_MESH_POLICY, "bounded_axis_shrink", None),
             (COMPILER_MESH_POLICY, "bounded_area_shapes", None),
             (COMPILER_MESH_POLICY, "bounded_area_shapes", SPATIAL_ADMISSION_POLICY),
             (COMPILER_MESH_POLICY, SPATIAL_RESIZE_POLICY, None),
             (COMPILER_MESH_POLICY, SPATIAL_RESIZE_POLICY, SPATIAL_ADMISSION_POLICY),
             (COMPILER_MESH_POLICY, "full_area_first_bounded_shapes", SPATIAL_ADMISSION_POLICY))):
        raise ValueError("Unknown or mixed compiler/Spatial mesh or admission policy in profile.")
    placement_policy = profile.get("spatial_placement_policy")
    if placement_policy not in (None, "noc_bank_distance", SPATIAL_PLACEMENT_POLICY):
        raise ValueError("Unknown Spatial placement policy in profile.")
    locality = profile["settings"].get("spatial_locality_weight", 0.0)
    if (isinstance(locality, bool) or not isinstance(locality, (int, float))
            or not math.isfinite(locality) or locality < 0
            or placement_policy is None and "spatial_locality_weight" in profile["settings"]
            or placement_policy is not None and "spatial_locality_weight" not in profile["settings"]):
        raise ValueError("Incorrect Spatial locality settings in profile.")
    resize_threshold = profile["settings"].get("spatial_resize_threshold", 0.5)
    if (isinstance(resize_threshold, bool) or not isinstance(resize_threshold, (int, float))
            or not math.isfinite(resize_threshold) or not 0 < resize_threshold <= 1):
        raise ValueError("Incorrect Spatial resize threshold in profile.")
    reserve = profile["settings"].get("prefetch_cache_reserve_ratio", 0.0)
    if (isinstance(reserve, bool) or not isinstance(reserve, (int, float))
            or not math.isfinite(reserve) or not 0 <= reserve <= 1):
        raise ValueError("Incorrect prefetch cache reserve ratio in profile.")
    variants = scheduler_variants(locality, resize_threshold)
    if placement_policy == "noc_bank_distance":
        # Archived runs applied the CLI weight to every Spatial variant.
        for settings in variants.values():
            if settings["runtime_scheduler"] == "spatial":
                settings["locality_weight"] = locality
    expected_variants = {name: {key: value for key, value in variants[name].items()
                               if (compiler_policy is not None or key != "resize_threshold")
                               and (placement_policy is not None or key != "locality_weight")}
                         for name in schedulers}
    if profile["variants"] != expected_variants:
        raise ValueError("Incorrect scheduler variant settings in profile.")


def load_profile_results(profile_dir, *, manifest=None):
    """Read completed cases using the saved manifest or a selected merge view."""
    root = Path(profile_dir).expanduser().resolve()
    if manifest is None:
        manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("request_contract") != "single_shot_zero_arrival":
        raise ValueError("Expected a DAC single-shot profile bundle; periodic/E1/E2 caches cannot be combined with it.")
    scenarios, schedulers = manifest["scenarios"], manifest["schedulers"]
    if not scenarios or set(scenarios) - set(SCENARIOS) or not schedulers or len(set(schedulers)) != len(schedulers) or set(schedulers) - set(VARIANTS):
        raise ValueError("Invalid scenario/scheduler selection in manifest.")
    scoped = manifest.get("scenario_settings")
    if scoped is not None and (not isinstance(scoped, dict) or set(scoped) != set(scenarios)):
        raise ValueError("Scenario settings must cover exactly the merged scenarios.")
    profiles = {name: manifest if scoped is None else scoped[name] for name in scenarios}
    for profile in profiles.values():
        _validate_profile_settings(profile)
    if set(schedulers) != {name for profile in profiles.values() for name in profile["schedulers"]}:
        raise ValueError("Merged scheduler selection disagrees with scenario settings.")
    expected_cases = {(scenario, name) for scenario, profile in profiles.items() for name in profile["schedulers"]}
    seen, results, hardware = set(), {}, {}
    for case in manifest["cases"]:
        scenario, scheduler = case["scenario"], case["scheduler"]
        key = (scenario, scheduler)
        if key not in expected_cases or key in seen or case["directory"] != f"{scenario}/{scheduler}" or case["case_id"] != f"{scenario}.{scheduler}":
            raise ValueError("Unexpected or duplicate profile case.")
        seen.add(key)
        if case["status"] not in ("pending", "running", "completed", "failed", "terminated"):
            raise ValueError("Unknown profile case status.")
        if case["status"] != "completed":
            continue
        snapshot = scenarios[scenario]
        if any(snapshot["metadata"].get(name) != value for name, value in snapshot["config"].items()):
            raise ValueError(f"Inconsistent config snapshot for {scenario}.")
        kinds = list(WORKLOAD_LABELS[scenario])
        expected = {f"{kind}.0": kind for kind in kinds}
        requests = {row["workload_id"]: row for row in snapshot["requests"]}
        if snapshot["workloads"] != kinds or snapshot["labels"] != WORKLOAD_LABELS[scenario] or len(snapshot["requests"]) != len(expected) or set(requests) != set(expected):
            raise ValueError(f"Incorrect workload snapshot for {scenario}.")
        if any(row["arrival_ms"] != 0 or row["workload_kind"] != expected[identifier] for identifier, row in requests.items()):
            raise ValueError("A single-shot snapshot must have one zero-arrival request per workload.")
        directory = root / case["directory"]
        metadata = json.loads((directory / "metadata.json").read_text())
        profile = profiles[scenario]
        compiler_policy = profile.get("compiler_mesh_policy")
        resize_policy = profile.get("spatial_resize_policy")
        admission_policy = profile.get("spatial_admission_policy")
        placement_policy = profile.get("spatial_placement_policy")
        settings = profile["variants"][scheduler]
        if metadata.get("schema_version") != SCHEMA_VERSION or metadata.get("request_contract") != "single_shot_zero_arrival" or metadata["scenario"] != scenario or metadata["scheduler"] != scheduler or metadata["workload"] != scenario:
            raise ValueError(f"Incorrect case identity for {key}.")
        if metadata["workload_config"] != snapshot["metadata"] or metadata["runtime_scheduler"] != settings["runtime_scheduler"]:
            raise ValueError(f"Inconsistent configuration/runtime for {key}.")
        if settings["runtime_scheduler"] == "spatial" and (metadata["resize_for_ready_kernels"] is not settings["resize_for_ready_kernels"] or metadata.get("spatial_weights", {}).get("noc") != settings["noc_weight"]):
            raise ValueError(f"Incorrect Spatial options for {key}.")
        is_spatial = settings["runtime_scheduler"] == "spatial"
        if metadata.get("spatial_admission_policy") != (admission_policy if is_spatial else None):
            raise ValueError(f"Inconsistent Spatial admission policy for {key}.")
        if metadata.get("spatial_placement_policy") != (placement_policy if is_spatial else None):
            raise ValueError(f"Inconsistent Spatial placement policy for {key}.")
        if is_spatial:
            recorded_locality = metadata.get("spatial_weights", {}).get("locality", 0.0)
            if (isinstance(recorded_locality, bool) or not isinstance(recorded_locality, (int, float))
                    or not math.isfinite(recorded_locality) or recorded_locality != settings.get("locality_weight", 0.0)
                    or placement_policy is not None and "locality" not in metadata.get("spatial_weights", {})
                    or placement_policy is None and "locality" in metadata.get("spatial_weights", {})
                    or metadata.get("spatial_locality_model") != (SPATIAL_LOCALITY_MODEL if placement_policy is not None else None)):
                raise ValueError(f"Inconsistent Spatial locality settings for {key}.")
        if metadata.get("compiler_mesh_policy") != compiler_policy:
            raise ValueError(f"Inconsistent compiler mesh policy for {key}.")
        expected_resize = resize_policy if settings["runtime_scheduler"] == "spatial" else None
        expected_threshold = settings.get("resize_threshold")
        threshold = metadata.get("resize_threshold")
        if (metadata.get("spatial_resize_policy") != expected_resize or threshold != expected_threshold
                or threshold is not None and (isinstance(threshold, bool)
                    or not isinstance(threshold, (int, float)) or not math.isfinite(threshold)
                    or not 0 < threshold <= 1)):
            raise ValueError(f"Inconsistent resize threshold/policy for {key}.")
        for name in ("candidate_window", "starvation_cycles"):
            if metadata[name] != profile["settings"][name]:
                raise ValueError(f"Inconsistent scheduler policy for {key}.")
        reserve = metadata.get("prefetch_cache_reserve_ratio", 0.0)
        if (isinstance(reserve, bool) or not isinstance(reserve, (int, float))
                or not math.isfinite(reserve) or reserve != profile["settings"].get("prefetch_cache_reserve_ratio", 0.0)):
            raise ValueError(f"Inconsistent prefetch cache reserve ratio for {key}.")
        for name in ("icnt_channel_speedup", "icnt_injection_speedup", "icnt_egress_speedup"):
            speedup = metadata["hardware"].get(name, 1)
            if (isinstance(speedup, bool) or not isinstance(speedup, int) or speedup <= 0
                    or speedup != snapshot["config"].get(name, 1)):
                raise ValueError(f"Inconsistent NoC speedup for {key}: {name}.")
        physical = (metadata["device_config"], metadata["clock_hz"], metadata["hardware"])
        if scenario in hardware and hardware[scenario] != physical:
            raise ValueError(f"Inconsistent hardware within {scenario}.")
        hardware[scenario] = physical
        clock = float(metadata["clock_hz"])
        if not math.isfinite(clock) or clock <= 0:
            raise ValueError("Invalid device clock in metadata.")
        recorded = {row["workload_id"]: row for row in metadata["requests"]}
        if len(metadata["requests"]) != len(expected) or set(recorded) != set(expected):
            raise ValueError(f"Incorrect request metadata for {key}.")
        for identifier, row in recorded.items():
            domain = snapshot["domain_ids"][requests[identifier]["domain_index"]] if scheduler == "virtual" else None
            if row["arrival_cycle"] != 0 or row["workload_kind"] != expected[identifier] or row["domain_id"] != domain or row.get("dependent_workload_ids", []):
                raise ValueError(f"Incorrect single-shot request/domain for {key}/{identifier}.")
        if scheduler == "virtual" and [d["domain_id"] for d in metadata["domains"]] != snapshot["domain_ids"]:
            raise ValueError(f"Incorrect Virtual domains for {key}.")
        values = {}
        path = directory / "workload_profile.csv"
        for row in read_profile_csv(path):
            identifier = row["workload_id"]
            if identifier not in expected or row["workload_kind"] != expected[identifier] or expected[identifier] in values:
                raise ValueError(f"Unexpected/duplicate workload response in {path}.")
            arrival, start, end, cycles, response = [profile_number(row, field, path) for field in ("arrival_cycle", "start_cycle", "completion_cycle", "response_cycles", "response_ms")]
            if arrival != 0 or not start < end or cycles != end - arrival or not math.isclose(response, cycles * 1000 / clock, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"Incorrect response interval in {path}.")
            values[expected[identifier]] = response
        if set(values) != set(kinds) or metadata["submitted_workloads"] != len(kinds):
            raise ValueError(f"Incomplete completed case: {key}.")
        results[key] = values
    if seen != expected_cases:
        raise ValueError("Manifest does not account for every selected case.")
    return root, manifest, results


def plot_response_comparison(root, manifest, results, filename, series, *, baseline=None):
    """Plot task response times or baseline-relative task speedups."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    scenarios = [s for s in SCENARIOS if any((s, name) in results for name in series)]
    if baseline is not None:
        for scenario in scenarios:
            if (scenario, baseline) not in results:
                print(f"Skipped {filename}/{scenario}: no completed {baseline} baseline.", flush=True)
        scenarios = [s for s in scenarios if (s, baseline) in results]
    names = [name for name in series if any((s, name) in results for s in scenarios)]
    if not scenarios:
        for extension in ("png", "pdf"):
            (root / f"{filename}.{extension}").unlink(missing_ok=True)
        print(f"Skipped {filename}: no completed cases for this comparison.", flush=True)
        return []
    sizes = [len(WORKLOAD_LABELS[s]) for s in scenarios]
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, len(scenarios), figsize=(7, 2),
                                 sharey=False, squeeze=False, layout="constrained",
                                 gridspec_kw={"width_ratios": sizes})
        # Reserve an internal legend strip so exports retain the exact canvas size.
        fig.get_layout_engine().set(rect=(0, 0, 1, .9), w_pad=0, h_pad=0)
        try:
            width = .8 / len(names)
            for ax, scenario in zip(axes[0], scenarios):
                labels = WORKLOAD_LABELS[scenario]
                x = np.arange(len(labels))
                maximum = 1.0 if baseline is not None else 0.0
                if baseline is not None:
                    reference = results[scenario, baseline]
                    reference_values = [reference[kind] for kind in labels]
                for index, name in enumerate(names):
                    if (scenario, name) in results:
                        responses = results[scenario, name]
                        values = [responses[kind] for kind in labels]
                        if baseline is not None:
                            values = [reference / value for reference, value in zip(reference_values, values)]
                        maximum = max(maximum, max(values))
                        ax.bar(x + (index - (len(names) - 1) / 2) * width,
                               values, width=width,
                               color=COLORS[name], edgecolor="black", linewidth=.4)
                ax.set_xticks(x, list(labels.values()))
                ax.set_xlabel(scenario.upper())
                if scenario == "adas":
                    ax.set_ylabel("Speedup (×)" if baseline is not None else "Response time (ms)")
                if baseline is not None:
                    ax.axhline(1, color="black", linestyle="--", linewidth=.7)
                ax.set_ylim(0, max(1e-6, maximum * 1.12))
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


def _save_utilization_figure(fig, root, target):
    """Save tightly cropped utilization plots as PNG and PDF."""
    paths = []
    for extension in ("png", "pdf"):
        path = root / f"{target}_utilization.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0)
        paths.append(path)
    return paths


def plot_resource_boxplots(root, resources, target):
    """Compare all core/link distributions for every task and saved scheduler."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    scenarios = [s for s in SCENARIOS if any(key[0] == s for key in resources)]
    names = [name for name in VARIANTS if any((s, name) in resources for s in scenarios)]
    if not scenarios:
        for extension in ("png", "pdf"):
            (root / f"{target}_utilization.{extension}").unlink(missing_ok=True)
        return []
    sizes = [len(WORKLOAD_LABELS[s]) for s in scenarios]
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, len(scenarios), figsize=(max(9, sum(sizes) * 1.1), 3.1),
                                 squeeze=False, sharey=False, layout="constrained",
                                 gridspec_kw={"width_ratios": sizes})
        try:
            width = .8 / len(names)
            for index, (ax, scenario) in enumerate(zip(axes[0], scenarios)):
                labels = WORKLOAD_LABELS[scenario]
                x = np.arange(len(labels))
                for position, name in enumerate(names):
                    if (scenario, name) not in resources:
                        continue
                    samples = [resources[scenario, name][kind][target] for kind in labels]
                    # Whiskers show the full range, retaining every idle resource.
                    ax.boxplot(samples, positions=x + (position - (len(names) - 1) / 2) * width,
                               widths=width * .85, manage_ticks=False, patch_artist=True,
                               whis=(0, 100), showmeans=True, showfliers=False,
                               boxprops={"facecolor": COLORS[name], "edgecolor": "black", "linewidth": .5},
                               medianprops={"color": "black", "linewidth": .8},
                               meanprops={"marker": ".", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 3},
                               whiskerprops={"linewidth": .5}, capprops={"linewidth": .5})
                ax.set_xticks(x, list(labels.values()))
                ax.set_xlim(-.5, len(labels) - .5)
                ax.set_xlabel(scenario.upper())
                if index == 0:
                    ax.set_ylabel(f"{'CCG' if target == 'ccg' else 'NoC bandwidth'} utilization (%)")
                ax.set_ylim(0, 100)
                ax.grid(axis="y", linestyle=":", alpha=.4)
                ax.set_axisbelow(True)
            fig.legend(handles=[Patch(facecolor=COLORS[name], edgecolor="black", label=LABELS[name]) for name in names],
                       loc="upper center", bbox_to_anchor=(.5, 1.08), ncol=len(names), frameon=False)
            return _save_utilization_figure(fig, root, target)
        finally:
            plt.close(fig)


def plot_dma_utilization(root, resources):
    """Plot each engine's channels in task panels, grouped by scheduler."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    scenarios = [s for s in SCENARIOS if any(key[0] == s for key in resources)]
    names = [name for name in VARIANTS if any((s, name) in resources for s in scenarios)]
    if not scenarios:
        for extension in ("png", "pdf"):
            (root / f"dma_utilization.{extension}").unlink(missing_ok=True)
        return []
    columns = max(len(WORKLOAD_LABELS[s]) for s in scenarios)
    channel_count = max(len(task["dma"]) for tasks in resources.values() for task in tasks.values())
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig = plt.figure(figsize=(max(9, columns * max(3.2, channel_count * .3)), 2.8 * len(scenarios)),
                         layout="constrained")
        rows = fig.add_gridspec(len(scenarios), 1)
        try:
            width = .8 / len(names)
            for row, scenario in enumerate(scenarios):
                labels = WORKLOAD_LABELS[scenario]
                panels = rows[row].subgridspec(1, len(labels))
                for column, (kind, label) in enumerate(labels.items()):
                    ax = fig.add_subplot(panels[column])
                    channels = sorted({channel for name in names if (scenario, name) in resources
                                       for channel in resources[scenario, name][kind]["dma"]})
                    x = np.arange(len(channels))
                    for position, name in enumerate(names):
                        if (scenario, name) not in resources:
                            continue
                        values = resources[scenario, name][kind]["dma"]
                        indices = [i for i, channel in enumerate(channels) if channel in values]
                        heights = [values[channels[i]] for i in indices]
                        ax.bar(x[indices] + (position - (len(names) - 1) / 2) * width, heights, width=width,
                               color=COLORS[name], edgecolor="black", linewidth=.3)
                    ax.set_xticks(x, [f"D{engine}/C{channel}" for engine, channel in channels], rotation=60, ha="right", fontsize=7)
                    ax.set_xlabel(f"{scenario.upper()} / {label}")
                    if column == 0:
                        ax.set_ylabel("DMA bandwidth utilization (%)")
                    ax.set_ylim(0, 100)
                    ax.grid(axis="y", linestyle=":", alpha=.4)
                    ax.set_axisbelow(True)
            fig.legend(handles=[Patch(facecolor=COLORS[name], edgecolor="black", label=LABELS[name]) for name in names],
                       loc="upper center", bbox_to_anchor=(.5, 1.04), ncol=len(names), frameon=False)
            return _save_utilization_figure(fig, root, "dma")
        finally:
            plt.close(fig)


def visualize_profile(profile_dir):
    """Generate response comparisons and task-window resource plots without simulation."""
    root, manifest, results = load_profile_results(profile_dir)
    resources = load_resource_results(root, results)
    paths = []
    for filename, series in FIGURES.items():
        paths.extend(plot_response_comparison(root, manifest, results, filename, series,
                                             baseline="spatial" if filename == "fig_2_ablation_study" else None))
    for target in ("ccg", "noc"):
        paths.extend(plot_resource_boxplots(root, resources, target))
    paths.extend(plot_dma_utilization(root, resources))
    print(f"Saved {len(paths)} image files to {root}", flush=True)
    return paths
