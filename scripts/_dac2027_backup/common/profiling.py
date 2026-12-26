"""Request execution windows using the shared physical-resource profiler."""

from pathlib import Path

from .reporting import write_csv
from .visualization import resource_utilization


def save_request_profiles(profiler, workloads, output_dir, workload_kinds):
    """Export whole-device activity between each request's start and completion.

    Collect once, then create independent interval views. This preserves service
    already reserved by another request before this one started. Indexed folders
    keep arbitrary workload IDs out of filesystem paths. All physical resources
    remain in the denominator, including idle cores, links, and DMA channels.
    """
    output_dir = Path(output_dir)
    rows = []
    for index, state in enumerate(workloads):
        if not state.is_completed or state.start_cycle is None or state.completion_cycle <= state.start_cycle:
            raise ValueError(f"No completed execution interval for {state.workload_id}.")
        relative = Path("resources") / "requests" / f"{index:04d}"
        view = profiler.interval(state.start_cycle, state.completion_cycle,
                                 output_dir / relative)
        view.save()
        rows.append({
            "workload_id": state.workload_id,
            "workload_kind": workload_kinds[state.workload_id],
            "start_cycle": state.start_cycle, "completion_cycle": state.completion_cycle,
            "measurement_cycles": state.completion_cycle - state.start_cycle,
            "activity_scope": "device_during_request_execution",
            "resource_dir": relative.as_posix(),
            **{f"{target}_utilization_percent": value for target, value in
               resource_utilization(output_dir / relative).items()},
        })
    write_csv(output_dir / "request_utilization.csv", rows)
    return rows
