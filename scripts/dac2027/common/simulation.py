"""Compile, run, and profile a finite group of concurrent inference requests."""

from collections import Counter
from contextlib import nullcontext
import inspect
import json
import os
import time
import math
from decimal import Decimal

from .device_setup import create_device, workload_device_options
from .reporting import save_runtime_profiles
from .runtime_setup import create_runtime
from .registry import (SCHEMA_VERSION, COMPILER_MESH_POLICY,
                       SPATIAL_PLACEMENT_POLICY, SPATIAL_LOCALITY_MODEL)


def simulate_workloads(task, output_dir, *, experiment, config,
                       requests, build_workload, slo_ms=None, arrivals_ms=None,
                       domain_size_ratio=None, domain_ids=None, workload_domains=None,
                       profile_requests=False, runtime_scheduler=None, spatial_options=None,
                       request_dependencies=None, enforce_slo=False, request_records=None):
    """Run a finite (ID, kind) request trace with arrival times and response SLOs.

    The builder emits one graph inside each compiler context. Virtual uses one
    equally sized domain per request by default. Explicit ratios and an ID to
    domain-index map support repeated requests sharing a domain. DMA tiles stay
    shared. Arrival times default to zero and are converted with the device clock.
    profile_requests additionally exports device utilization in each request's
    actual execution interval, using views of the same full-run event collector.
    runtime_scheduler separates an experiment's variant label from its runtime
    implementation; spatial_options configures that runtime's ablation flags.
    The workload configuration supplies the hardware preset and component
    overrides. This function executes inside an isolated worker and never
    passes live state to a parent.
    request_dependencies orders stateful requests; every dependency must name
    an earlier request in this finite trace. SLO experiments disable resource
    collection entirely, including whole-run, request and release windows.
    """
    import torch
    from neuromta.framework.logger import LogLevel, logger
    from neuromta.system.software.api import MeshDeviceRuntimeContext
    from neuromta.system.software.utils.compiler_lib import kernel_work_and_io, select_kernel_mapping

    dependencies = request_dependencies or {}
    known = set()
    if enforce_slo and (slo_ms is None or request_records is None):
        raise ValueError("SLO enforcement requires request records and per-request budgets.")
    if set(dependencies) - {identifier for identifier, _ in requests}:
        raise ValueError("Request dependencies name an unknown request.")
    for identifier, _ in requests:
        if identifier in known or (not enforce_slo and arrivals_ms is not None and arrivals_ms[identifier] != 0):
            raise ValueError("Single-shot profiling requires unique request IDs and zero arrivals.")
        parents = dependencies.get(identifier, ())
        if not isinstance(parents, (tuple, list)) or len(set(parents)) != len(parents) or any(parent not in known for parent in parents):
            raise ValueError("Each request dependency must name a unique earlier request.")
        known.add(identifier)
    torch.set_num_threads(1)
    logger.set_print_options(log_level=LogLevel.INFO)
    device_options = workload_device_options(config)
    device = create_device(**device_options).initialize()
    ratios = tuple(domain_size_ratio) if domain_size_ratio is not None else (1,) * len(requests)
    compiler_type, runtime, domains = create_runtime(
        device, runtime_scheduler or task["scheduler"], domain_size_ratio=ratios, domain_ids=domain_ids,
        starvation_cycles=task["starvation_cycles"], candidate_window=task["candidate_window"],
        prefetch_cache_reserve_ratio=task.get("prefetch_cache_reserve_ratio", 0.0),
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
            clock = device.global_context.config.processor_clock_freq
            arrival_cycle = (math.ceil(Decimal(str(arrival_ms)) * clock / 1000) if enforce_slo
                             else round(arrival_ms * clock / 1000))
            budget = math.ceil(Decimal(str(slo_ms[workload_id])) * clock / 1000) if enforce_slo else None
            with context.new_compiler_context(compiler_type(), workload_id=workload_id,
                                              arrival_cycle=arrival_cycle, domain_id=domain_id,
                                              dependent_workload_ids=tuple(dependencies.get(workload_id, ())),
                                              slo_cycles=budget, dependency_mode="terminal" if enforce_slo else "success"):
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

    if enforce_slo:
        profile_requests = False
        resource_scope = nullcontext()
    else:
        from neuromta.component.profiler import ResourceProfiler
        resource_scope = ResourceProfiler(device, output_dir / "resources",
                                          window_cycles=task["window_cycles"],
                                          save_timeseries=task["save_timeseries"])
    with resource_scope as profiler:
        completed = runtime.run(collect_jobs=False, progress_callback=progress,
                                progress_interval=task.get("progress_interval", 1))
        requests_termination_cycle = int(device.timestamp)
        if enforce_slo:
            release_end = math.ceil(Decimal(str(task["duration_ms"])) * device.global_context.config.processor_clock_freq / 1000)
            if device.timestamp < release_end:
                device.host_run_until(max_timestamp=release_end)
        simulation_seconds = time.perf_counter() - simulation_start
        if (not enforce_slo and completed != total_kernels) or not all(state.is_terminal if enforce_slo else state.is_completed for state in runtime.workloads):
            raise RuntimeError("The concurrent workload group did not complete.")
        print(f"Simulation finished at cycle {device.timestamp}" +
              ("; saving whole-run resource profiles" if profiler is not None else ""), flush=True)
    if profiler is not None:
        print("Saved whole-run resource profiles", flush=True)
    if enforce_slo:
        from .reporting import save_slo_profiles, summarize_slo_requests, write_csv
        responses = save_slo_profiles(runtime, output_dir, workload_kinds, request_records)
        write_csv(output_dir / "slo_summary.csv", summarize_slo_requests(responses, task["duration_ms"],
                  device.global_context.config.processor_clock_freq, config.slo_ms))
    else:
        responses = save_runtime_profiles(runtime, output_dir, workload_kinds, slo_ms=slo_ms)
    request_profiles = []
    if profile_requests:
        from .profiling import save_request_profiles
        request_count = len(runtime.workloads)
        profile_start = time.perf_counter()

        def profile_progress(count):
            if count % 10 == 0 or count == request_count:
                print(f"Saved request resource profiles {count}/{request_count}; "
                      f"elapsed {time.perf_counter() - profile_start:.2f} s", flush=True)

        print(f"Saving request resource profiles 0/{request_count}", flush=True)
        request_profiles = save_request_profiles(
            profiler, runtime.workloads, output_dir, workload_kinds, include_terminal=enforce_slo,
            progress_callback=profile_progress)
    mesh = device.get_ccg_tile_mesh()
    split_axis = None
    if domains:
        split_axis = ("y" if all(d.ccg_tile_mesh.shape[1] == mesh.shape[1] for d in domains)
                      else "x" if all(d.ccg_tile_mesh.shape[0] == mesh.shape[0] for d in domains)
                      else "recursive")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "experiment": experiment, "scheduler": task["scheduler"], "ordering_policy": "FRFCFS",
        "scenario": task["scenario"], "request_contract": "periodic_serial_deadline_abort" if enforce_slo else "single_shot_zero_arrival",
        "runtime_scheduler": runtime_scheduler or task["scheduler"],
        "workload": task["workload"], "workload_config_path": task["workload_config_path"],
        **({"case": task["case"]} if "case" in task else {}),
        "process_id": os.getpid(), "device_config": device_options["device_config_type"].value,
        "ccg_tile_mesh": mesh.tolist(),
        "dma_tile_ids": list(device.global_context.config.dma_tile_ids),
        "clock_hz": device.global_context.config.processor_clock_freq,
        "hardware": {"ccg_ops_per_second": device.ccg_context.config.ops_per_seconds,
                     "ccg_count": int(mesh.size), "noc_shape": device.icnt_context.config.shape,
                     "noc_flit_bytes": device.icnt_context.config.flit_size,
                     "noc_subnets": device.icnt_context.config.subnets,
                     "icnt_channel_speedup": device.icnt_context.config.lightweight_flits_per_cycle_per_channel,
                     "icnt_injection_speedup": device.icnt_context.config.lightweight_injection_flits_per_cycle,
                     "icnt_egress_speedup": device.icnt_context.config.lightweight_egress_flits_per_cycle,
                     "dma_channels_per_engine": device.mem_context.config.n_channel_per_instance,
                     "dram_config": device.mem_context.config.dramsim3_src_config_path,
                     "dma_peak_bytes_per_cycle": device.mem_context.config.peak_bandwidth_per_cycle},
        "dtype": "bfloat16", "tile_shape": [32, 32], "enable_fusion": True,
        "workload_config": config.metadata(), "compiled_workloads": compiled_profiles,
        "compiler": compiler_type.__name__, "compiler_module": compiler_type.__module__,
        "compiler_mesh_policy": COMPILER_MESH_POLICY,
        "spatial_resize_policy": getattr(runtime.kernel_materializer.scheduler, "resize_policy", None),
        "spatial_admission_policy": getattr(runtime.kernel_materializer.scheduler, "admission_policy", None),
        "resize_threshold": getattr(runtime.kernel_materializer.scheduler, "resize_threshold", None),
        "compiler_sizing_policy": inspect.signature(select_kernel_mapping).parameters["sizing_policy"].default,
        "candidate_window": runtime.kernel_materializer.scheduler.candidate_window,
        "starvation_cycles": runtime.kernel_materializer.scheduler.starvation_cycles,
        "prefetch_cache_reserve_ratio": runtime._device_rt_context.prefetch_cache_reserve_ratio,
        "prefetch_packing_policy": "stable_source_order_round_robin",
        "resize_for_ready_kernels": getattr(runtime.kernel_materializer.scheduler,
                                            "resize_for_ready_kernels", None),
        "virtual_split_axis": split_axis, "virtual_exclusive_dma": False if domains else None,
        "domain_size_ratio": ratios if domains else None,
        "requests": [{"workload_id": state.workload_id,
                      "workload_kind": workload_kinds[state.workload_id],
                      "arrival_cycle": state.arrival_cycle, "domain_id": state.domain_id,
                      "dependent_workload_ids": list(state.dependent_workload_ids),
                      **({"slo_cycles": state.slo_cycles, "deadline_cycle": state.deadline_cycle,
                          "dependency_mode": state.dependency_mode} if enforce_slo else {})}
                     for state in runtime.workloads],
        "domains": [{"domain_id": d.domain_id, "ccg_tile_mesh": d.ccg_tile_mesh.tolist(),
                     "dma_ids": list(d.dma_ids)} for d in domains],
        "submitted_workloads": len(responses), "completed_jobs": completed,
        "completion_cycle": int(device.timestamp), "compile_wall_seconds": compile_seconds,
        "simulation_wall_seconds": simulation_seconds,
        "mean_response_cycles": (sum(r["response_cycles"] for r in responses if r["response_cycles"] is not None)
                                 / sum(r["response_cycles"] is not None for r in responses)) if any(r["response_cycles"] is not None for r in responses) else None,
        "worst_response_cycles": max((r["response_cycles"] for r in responses if r["response_cycles"] is not None), default=None),
        "resource_measurement": {"enabled": False} if enforce_slo else {
                                 "enabled": True, "start_cycle": 0, "end_cycle": int(device.timestamp),
                                 "window_cycles": task["window_cycles"],
                                 "save_timeseries": task["save_timeseries"],
                                 "tail_policy": "clip service at last workload completion"},
    }
    spatial_policy = getattr(runtime.kernel_materializer.scheduler, "spatial_policy", None)
    if spatial_policy is not None:
        metadata["spatial_weights"] = {"noc": spatial_policy.weights.noc,
                                       "locality": spatial_policy.weights.locality}
        metadata["spatial_placement_policy"] = SPATIAL_PLACEMENT_POLICY
        metadata["spatial_locality_model"] = dict(SPATIAL_LOCALITY_MODEL)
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
                        slo_violation_rate=misses / len(responses) if responses else None)
    if enforce_slo:
        frequency = device.global_context.config.processor_clock_freq
        release_end = math.ceil(Decimal(str(task["duration_ms"])) * frequency / 1000)
        metadata.update(duration_ms=task["duration_ms"], release_end_cycle=release_end,
                        requests_termination_cycle=requests_termination_cycle,
                        last_deadline_cycle=max((state.deadline_cycle for state in runtime.workloads), default=None),
                        termination_policy="current_command_then_rpc_drain",
                        successful_requests=sum(state.is_completed for state in runtime.workloads))
    with (output_dir / "metadata.json").open("w") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
    print(f"Completed {task['name']} at cycle {device.timestamp}", flush=True)
    return metadata
