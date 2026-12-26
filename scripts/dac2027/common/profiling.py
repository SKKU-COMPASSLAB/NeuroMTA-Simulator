"""Request execution windows using the shared physical-resource profiler."""

from pathlib import Path

from .reporting import write_csv
from .visualization import resource_utilization


def save_request_profiles(profiler, workloads, output_dir, workload_kinds, *, include_terminal=False, progress_callback=None):
    """Export whole-device activity between each request's start and completion.

    Collect once, then create independent interval views. This preserves service
    already reserved by another request before this one started. Indexed folders
    keep arbitrary workload IDs out of filesystem paths. All physical resources
    remain in the denominator, including idle cores, links, and DMA channels.
    """
    output_dir = Path(output_dir)
    rows = []
    for index, state in enumerate(workloads):
        end = state.termination_cycle if include_terminal else state.completion_cycle
        if include_terminal and (state.start_cycle is None or end <= state.start_cycle):
            rows.append({"workload_id": state.workload_id, "workload_kind": workload_kinds[state.workload_id],
                         "start_cycle": state.start_cycle, "completion_cycle": end, "measurement_cycles": 0,
                         "activity_scope": "no_execution_interval", "resource_dir": None,
                         **{f"{target}_utilization_percent": None for target in ("ccg", "noc", "dma")}})
            if progress_callback is not None:
                progress_callback(index + 1)
            continue
        if not (state.is_terminal if include_terminal else state.is_completed) or state.start_cycle is None or end <= state.start_cycle:
            raise ValueError(f"No completed execution interval for {state.workload_id}.")
        relative = Path("resources") / "requests" / f"{index:04d}"
        view = profiler.interval(state.start_cycle, end,
                                 output_dir / relative)
        view.save()
        rows.append({
            "workload_id": state.workload_id,
            "workload_kind": workload_kinds[state.workload_id],
            "start_cycle": state.start_cycle, "completion_cycle": end,
            "measurement_cycles": end - state.start_cycle,
            "activity_scope": "device_during_request_execution",
            "resource_dir": relative.as_posix(),
            **{f"{target}_utilization_percent": value for target, value in
               resource_utilization(output_dir / relative).items()},
        })
        if progress_callback is not None:
            progress_callback(index + 1)
    write_csv(output_dir / "request_utilization.csv", rows,
              fieldnames=list(rows[0]) if rows else ["workload_id", "workload_kind", "resource_dir", "measurement_cycles"])
    return rows
