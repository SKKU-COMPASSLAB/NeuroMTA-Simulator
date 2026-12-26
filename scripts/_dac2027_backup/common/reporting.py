"""Per-request and per-kernel records for finite simulation experiments."""

import csv
from collections.abc import Mapping
import json
import math
from pathlib import Path


def write_csv(path, rows):
    """Write nonempty records with stable column order."""
    rows = list(rows)
    if not rows:
        raise ValueError(f"No records to write to {path}.")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def slo_fields(response_ms, slo_ms):
    """Evaluate a response budget from arrival, including time spent waiting."""
    if not math.isfinite(slo_ms) or slo_ms <= 0:
        raise ValueError("slo_ms must be positive and finite.")
    if not math.isfinite(response_ms) or response_ms < 0:
        raise ValueError("response_ms must be nonnegative and finite.")
    slack = slo_ms - response_ms
    return {"slo_ms": slo_ms, "slack_ms": slack,
            "deadline_met": slack >= 0, "slo_violation": slack < 0}


def save_runtime_profiles(runtime, output_dir: str, workload_kinds, *, slo_ms=None):
    """Save responses and physical placements, optionally with a response SLO."""
    output_dir = Path(output_dir)
    clock = runtime._device.global_context.config.processor_clock_freq
    selected = {key: details for decision in runtime.decision_log
                for key, details in decision.get("resizing", {}).items()
                if key in decision["kernels"]}
    responses, kernels = [], []
    for state in runtime.workloads:
        if not state.is_completed or state.start_cycle is None or state.completion_cycle is None:
            raise RuntimeError(f"Incomplete workload profile: {state.workload_id}.")
        response = state.completion_cycle - state.arrival_cycle
        responses.append({
            "workload_id": state.workload_id, "workload_kind": workload_kinds[state.workload_id],
            "arrival_cycle": state.arrival_cycle, "start_cycle": state.start_cycle,
            "completion_cycle": state.completion_cycle, "response_cycles": response,
            "response_ms": response / clock * 1000,
            "initial_wait_cycles": state.start_cycle - state.arrival_cycle,
            "kernel_count": len(state.kernel_log),
        })
        if slo_ms is not None:
            budget = slo_ms[state.workload_id] if isinstance(slo_ms, Mapping) else slo_ms
            responses[-1].update(slo_fields(responses[-1]["response_ms"], budget))
        for invocation in state.kernel_log:
            if invocation.start_cycle is None or invocation.completion_cycle is None or invocation.placement is None:
                raise RuntimeError(f"Incomplete invocation profile: {invocation.execution_id}.")
            kernels.append({
                "workload_id": state.workload_id, "execution_id": invocation.execution_id,
                "kernel_type": invocation.compiled_kernel.kernel_desc.kernel_type.value,
                "dispatch_cycle": invocation.dispatch_cycle,
                "start_cycle": invocation.start_cycle, "completion_cycle": invocation.completion_cycle,
                "execution_cycles": invocation.completion_cycle - invocation.start_cycle,
                "compiled_core_count": invocation.compiled_kernel.fixed_core_count,
                "actual_core_count": int(invocation.placement.core_mesh.size),
                "core_mesh": json.dumps(invocation.placement.core_mesh.tolist()),
                **({key: json.dumps(value) if key == "locality" else value
                    for key, value in selected[invocation.execution_id].items()
                    if key not in ("actual_core_count", "compiled_core_count")}
                   if invocation.execution_id in selected else {}),
            })
    write_csv(output_dir / "workload_profile.csv", responses)
    write_csv(output_dir / "kernel_profile.csv", kernels)
    write_csv(output_dir / "scheduler_profile.csv", ({
        "cycle": decision["cycle"], "scheduler": decision["scheduler"],
        "kernel_ids": json.dumps(decision["kernels"]),
        "core_meshes": json.dumps([mesh.tolist() for mesh in decision["core_meshes"]]),
        "resizing": json.dumps(decision.get("resizing", {})),
    } for decision in runtime.decision_log))
    return responses


def write_json(path, value):
    """Publish a complete parent-owned snapshot for concurrent readers."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def aggregate_profiles(output_dir, manifest):
    """Aggregate completed cases using scenario-qualified keys and paths."""
    output_dir = Path(output_dir)
    responses, windows, summaries = [], [], []
    for case in manifest["cases"]:
        if case["status"] != "completed":
            continue
        directory = output_dir / case["directory"]
        metadata = json.loads((directory / "metadata.json").read_text())
        case.update({key: metadata[key] for key in ("compile_wall_seconds", "simulation_wall_seconds", "completion_cycle", "clock_hz")})
        with (directory / "workload_profile.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with (directory / "request_utilization.csv").open(newline="") as stream:
            intervals = {row["workload_id"]: row for row in csv.DictReader(stream)}
        for row in rows:
            tags = {key: case[key] for key in ("scenario", "scheduler")}
            responses.append({**tags, **row})
            window = intervals[row["workload_id"]]
            windows.append({**tags, **window, "resource_dir": f"{case['directory']}/{window['resource_dir']}"})
            summaries.append({**tags, "workload_kind": row["workload_kind"], "requests": 1,
                              "response_ms": float(row["response_ms"]),
                              **{f"{target}_utilization_percent": float(window[f"{target}_utilization_percent"]) for target in ("ccg", "noc", "dma")}})
    if responses:
        write_csv(output_dir / "response_times.csv", responses)
        write_csv(output_dir / "request_utilization.csv", windows)
        write_csv(output_dir / "summary.csv", summaries)
    write_json(output_dir / "manifest.json", manifest)
