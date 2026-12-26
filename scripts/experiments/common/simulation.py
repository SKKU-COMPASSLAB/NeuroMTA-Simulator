"""Compile, run, and profile a finite group of concurrent inference requests."""

from collections import Counter
import inspect
import json
import os
import time

from .device_setup import create_device
from .reporting import save_runtime_profiles
from .runtime_setup import create_runtime


def simulate_workloads(task, output_dir, *, experiment, device_config, config,
                       requests, build_workload, slo_ms=None, arrivals_ms=None,
                       domain_size_ratio=None, domain_ids=None, workload_domains=None,
                       profile_requests=False, runtime_scheduler=None, spatial_options=None):
    """Run independent (ID, kind) requests with optional arrival times and SLOs.

    The builder emits one graph inside each compiler context. Virtual uses one
    equally sized domain per request by default. Explicit ratios and an ID to
    domain-index map support repeated requests sharing a domain. DMA tiles stay
    shared. Arrival times default to zero and are converted with the device clock.
    profile_requests additionally exports device utilization in each request's
    actual execution interval, using views of the same full-run event collector.
    runtime_scheduler separates an experiment's variant label from its runtime
    implementation; spatial_options configures that runtime's ablation flags.
    This function
    executes inside an isolated worker and never passes live state to a parent.
    """
    import torch
    from neuromta.component.profiler import ResourceProfiler
    from neuromta.framework.logger import LogLevel, logger
    from neuromta.system.software.api import MeshDeviceRuntimeContext
    from neuromta.system.software.utils.compiler_lib import kernel_work_and_io, select_kernel_mapping

    torch.set_num_threads(1)
    logger.set_print_options(log_level=LogLevel.INFO)
    device = create_device(device_config).initialize()
    ratios = tuple(domain_size_ratio) if domain_size_ratio is not None else (1,) * len(requests)
    compiler_type, runtime, domains = create_runtime(
        device, runtime_scheduler or task["scheduler"], domain_size_ratio=ratios, domain_ids=domain_ids,
        **(spatial_options or {}))
    workload_kinds = dict(requests)
    compiled_profiles = []
    compile_start = time.perf_counter()
    with MeshDeviceRuntimeContext(device, default_tile_shape=(32, 32),
                                  default_dtype=torch.bfloat16, runtime=runtime) as context:
        for index, (workload_id, kind) in enumerate(requests):
            domain_index = index if workload_domains is None else workload_domains[workload_id]
            domain_id = domains[domain_index].domain_id if domains else None
            arrival_ms = 0 if arrivals_ms is None else arrivals_ms[workload_id]
            arrival_cycle = round(arrival_ms * device.global_context.config.processor_clock_freq / 1000)
            with context.new_compiler_context(compiler_type(), workload_id=workload_id,
                                              arrival_cycle=arrival_cycle, domain_id=domain_id):
                build_workload(kind, config)
    for state in runtime.workloads:
        stats = tuple(state.compiled_workload.kernel_stats_map.values())
        work = [kernel_work_and_io(item.kernel_desc) for item in stats]
        operations, io_bytes = sum(item[1] for item in work), sum(item[2] for item in work)
        compiled_profiles.append({
            "workload_id": state.workload_id, "kernel_count": len(stats),
            "kernel_types": dict(Counter(item.kernel_desc.kernel_type.value for item in stats)),
            "logical_scalar_ops": operations, "logical_operand_bytes": io_bytes,
            "logical_ops_per_operand_byte": operations / io_bytes if io_bytes else 0,
            "compiled_core_counts": [item.fixed_core_count for item in stats],
        })
    compile_seconds = time.perf_counter() - compile_start
    total_kernels = sum(item["kernel_count"] for item in compiled_profiles)
    print(f"Starting {task['name']}, PID {os.getpid()}, {total_kernels} kernels", flush=True)
    simulation_start = time.perf_counter()

    def progress(completed, cycle):
        print(f"{completed}/{total_kernels} kernels, cycle {cycle}, "
              f"elapsed {time.perf_counter() - simulation_start:.2f} s", flush=True)

    with ResourceProfiler(device, output_dir / "resources",
                          window_cycles=task["window_cycles"],
                          save_timeseries=task["save_timeseries"]) as profiler:
        completed = runtime.run(collect_jobs=False, progress_callback=progress,
                                progress_interval=task.get("progress_interval", 1))
        simulation_seconds = time.perf_counter() - simulation_start
        if completed != total_kernels or not all(state.is_completed for state in runtime.workloads):
            raise RuntimeError("The concurrent workload group did not complete.")
    responses = save_runtime_profiles(runtime, output_dir, workload_kinds, slo_ms=slo_ms)
    request_profiles = []
    if profile_requests:
        from .profiling import save_request_profiles
        request_profiles = save_request_profiles(
            profiler, runtime.workloads, output_dir, workload_kinds)
    mesh = device.get_ccg_tile_mesh()
    split_axis = None
    if domains:
        split_axis = ("y" if all(d.ccg_tile_mesh.shape[1] == mesh.shape[1] for d in domains)
                      else "x" if all(d.ccg_tile_mesh.shape[0] == mesh.shape[0] for d in domains)
                      else "recursive")
    metadata = {
        "experiment": experiment, "scheduler": task["scheduler"], "ordering_policy": "FRFCFS",
        "runtime_scheduler": runtime_scheduler or task["scheduler"],
        **({"case": task["case"]} if "case" in task else {}),
        "process_id": os.getpid(), "device_config": device_config.value,
        "ccg_tile_mesh": mesh.tolist(),
        "dma_tile_ids": list(device.global_context.config.dma_tile_ids),
        "clock_hz": device.global_context.config.processor_clock_freq,
        "dtype": "bfloat16", "tile_shape": [32, 32], "enable_fusion": True,
        "workload_config": config.metadata(), "compiled_workloads": compiled_profiles,
        "compiler": compiler_type.__name__, "compiler_module": compiler_type.__module__,
        "compiler_sizing_policy": inspect.signature(select_kernel_mapping).parameters["sizing_policy"].default,
        "candidate_window": runtime.kernel_materializer.scheduler.candidate_window,
        "starvation_cycles": runtime.kernel_materializer.scheduler.starvation_cycles,
        "resize_for_ready_kernels": getattr(runtime.kernel_materializer.scheduler,
                                            "resize_for_ready_kernels", None),
        "virtual_split_axis": split_axis, "virtual_exclusive_dma": False if domains else None,
        "domain_size_ratio": ratios if domains else None,
        "requests": [{"workload_id": state.workload_id,
                      "workload_kind": workload_kinds[state.workload_id],
                      "arrival_cycle": state.arrival_cycle, "domain_id": state.domain_id}
                     for state in runtime.workloads],
        "domains": [{"domain_id": d.domain_id, "ccg_tile_mesh": d.ccg_tile_mesh.tolist(),
                     "dma_ids": list(d.dma_ids)} for d in domains],
        "submitted_workloads": len(responses), "completed_jobs": completed,
        "completion_cycle": int(device.timestamp), "compile_wall_seconds": compile_seconds,
        "simulation_wall_seconds": simulation_seconds,
        "mean_response_cycles": sum(r["response_cycles"] for r in responses) / len(responses),
        "worst_response_cycles": max(r["response_cycles"] for r in responses),
        "resource_measurement": {"start_cycle": 0, "end_cycle": int(device.timestamp),
                                 "window_cycles": task["window_cycles"],
                                 "save_timeseries": task["save_timeseries"],
                                 "tail_policy": "clip service at last workload completion"},
    }
    spatial_policy = getattr(runtime.kernel_materializer.scheduler, "spatial_policy", None)
    if spatial_policy is not None:
        metadata["spatial_weights"] = {"noc": spatial_policy.weights.noc}
    if profile_requests:
        metadata["resource_measurement"].update(
            primary_scope="request_execution_windows",
            request_summary="request_utilization.csv",
            request_intervals=request_profiles,
            activity_scope="whole device, including concurrent workloads",
            request_boundaries="[first kernel actual start, workload completion)")
    if slo_ms is not None:
        misses = sum(row["slo_violation"] for row in responses)
        metadata.update(slo_ms=slo_ms, deadline_misses=misses,
                        slo_violation_rate=misses / len(responses))
    with (output_dir / "metadata.json").open("w") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
    print(f"Completed {task['name']} at cycle {device.timestamp}", flush=True)
    return metadata
