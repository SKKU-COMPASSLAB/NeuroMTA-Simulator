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
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_experiment_results(output_dir, tasks, experiment, *, settings, wall_seconds):
    """Aggregate only this invocation's completed tasks into root-level records."""
    output_dir = Path(output_dir)
    results, responses = [], []
    for task in tasks:
        directory = Path(task["output_dir"])
        with (directory / "metadata.json").open() as stream:
            results.append(json.load(stream))
        with (directory / "workload_profile.csv").open(newline="") as stream:
            tags = {key: task[key] for key in ("case", "scheduler") if key in task}
            responses.extend({**tags, **row} for row in csv.DictReader(stream))
    write_csv(output_dir / "response_times.csv", responses)
    with (output_dir / "manifest.json").open("w") as stream:
        json.dump({"experiment": experiment, "runs": results, **settings,
                   "wall_seconds": wall_seconds}, stream, indent=2, allow_nan=False)
    print(f"Saved {len(responses)} workload responses to {output_dir / 'response_times.csv'}", flush=True)
    return results, responses


def slo_fields(response_ms, slo_ms):
    """Evaluate a response budget from arrival, including time spent waiting."""
    if not math.isfinite(slo_ms) or slo_ms <= 0:
        raise ValueError("slo_ms must be positive and finite.")
    if not math.isfinite(response_ms) or response_ms < 0:
        raise ValueError("response_ms must be nonnegative and finite.")
    slack = slo_ms - response_ms
    return {"slo_ms": slo_ms, "slack_ms": slack,
            "deadline_met": slack >= 0, "slo_violation": slack < 0}


def response_summary(rows):
    """Aggregate responses and budgets; worst slack is the minimum slack."""
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot summarize an empty request group.")
    responses = [float(row["response_ms"]) for row in rows]
    fields = [slo_fields(value, float(row["slo_ms"])) for row, value in zip(rows, responses)]
    slacks = [row["slack_ms"] for row in fields]
    misses = sum(row["slo_violation"] for row in fields)
    return {"requests": len(rows), "mean_response_ms": sum(responses) / len(rows),
            "worst_response_ms": max(responses), "mean_slack_ms": sum(slacks) / len(rows),
            "worst_slack_ms": min(slacks), "deadline_misses": misses,
            "slo_violation_rate": misses / len(rows)}


def save_slo_profile(output_dir, responses):
    """Export per-request response budgets, slack, and deadline flags."""
    columns = ("scheduler", "workload_id", "workload_kind", "response_ms", "slo_ms",
               "slack_ms", "deadline_met", "slo_violation")
    write_csv(Path(output_dir) / "slo_profile.csv", ({key: row[key] for key in columns} for row in responses))


def save_runtime_profiles(runtime, output_dir, workload_kinds, *, slo_ms=None):
    """Save responses and physical placements, optionally with a response SLO."""
    output_dir = Path(output_dir)
    clock = runtime._device.global_context.config.processor_clock_freq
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
            })
    write_csv(output_dir / "workload_profile.csv", responses)
    write_csv(output_dir / "kernel_profile.csv", kernels)
    write_csv(output_dir / "scheduler_profile.csv", ({
        "cycle": decision["cycle"], "scheduler": decision["scheduler"],
        "kernel_ids": json.dumps(decision["kernels"]),
        "core_meshes": json.dumps([mesh.tolist() for mesh in decision["core_meshes"]]),
    } for decision in runtime.decision_log))
    return responses
