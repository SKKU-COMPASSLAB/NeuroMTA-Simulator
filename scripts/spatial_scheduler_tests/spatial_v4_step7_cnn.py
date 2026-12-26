"""Measure two identical YOLOX-Nano arrivals under spatial and virtual schedulers.

Example:
    PYTHONPATH=srcs python scripts/spatial_v4_step7_cnn.py --output /tmp/cnn.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import statistics
import sys
import time

import numpy as np
import torch

from e5_1_small_collocation.common import build_requests, create_device, submit_workloads
from neuromta.system.software.api import MeshDeviceRuntimeContext
from neuromta.system.software.implementation.spatial_v1.spatial import (
    SpatialCompiler as V1Compiler, SpatialRuntime as V1Runtime,
)
from neuromta.system.software.implementation.spatial_v4.spatial import (
    SpatialCompiler as V4Compiler, SpatialRuntime as V4Runtime, SpatialPolicy,
)
from neuromta.system.software.implementation.virtual import VirtualCompiler, VirtualRuntime
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain
from spatial_compare import TimedV1Scheduler, TimedV4Scheduler, _fragmentation


def run_case(version: str, arrival: str, phase_gap: int, *,
             v4_sizing: str = "largest_useful") -> dict:
    """Compile and simulate two CNNs with matching requests and hardware."""
    device = create_device(0.5)
    requests = build_requests()[:2]
    if arrival == "phased":
        requests[1] = replace(requests[1], arrival_cycle=phase_gap)
    elif arrival != "sync":
        raise ValueError(arrival)

    domain_ids = None
    if version == "v1":
        scheduler = TimedV1Scheduler(candidate_window=2)
        runtime = V1Runtime(device, scheduler=scheduler)
        compiler = V1Compiler
    elif version == "v4":
        scheduler = TimedV4Scheduler(SpatialPolicy(max_ready_kernels=2))
        runtime = V4Runtime(device, scheduler=scheduler)
        compiler = lambda: V4Compiler(sizing_policy=v4_sizing)
    elif version == "virtual":
        mesh = device.get_ccg_tile_mesh()
        dma_ids = tuple(device.global_context.config.dma_tile_ids)
        domains = (
            MeshSchedulingDomain("left", mesh[:, :1], dma_ids[:2]),
            MeshSchedulingDomain("right", mesh[:, 1:], dma_ids[2:]),
        )
        scheduler = None
        runtime = VirtualRuntime(device, instances=domains,
                                 require_full_coverage=True, exclusive_dma=True)
        compiler = VirtualCompiler
        domain_ids = dict(zip((r.workload_id for r in requests), ("left", "right")))
    else:
        raise ValueError(version)

    with MeshDeviceRuntimeContext(device=device, default_tile_shape=(32, 32),
                                  default_dtype=torch.bfloat16, runtime=runtime) as context:
        submit_workloads(context, compiler, requests, domain_ids)
        start = time.perf_counter()
        jobs = runtime.run(collect_jobs=False)
        elapsed = time.perf_counter() - start
    if not all(workload.is_completed for workload in runtime.workloads):
        raise RuntimeError("CNN workloads did not complete")
    responses = [state.completion_cycle - state.arrival_cycle
                 for state in runtime.workloads]
    waits = [state.start_cycle - state.arrival_cycle
             for state in runtime.workloads]
    counters = device.mem_context.simulator.service_counters
    decisions = runtime.decision_log
    return {
        "scheduler": version, "arrival": arrival, "phase_gap_cycles": phase_gap,
        "v4_sizing": v4_sizing if version == "v4" else "",
        "jobs": jobs, "completion_cycle": device.timestamp,
        "simulation_wall_seconds": elapsed,
        "scheduler_cpu_seconds": scheduler.search_seconds if scheduler else "",
        "scheduler_wall_seconds": scheduler.search_wall_seconds if scheduler else "",
        "mean_response_cycles": statistics.mean(responses),
        "p95_response_cycles": float(np.percentile(responses, 95)),
        "worst_response_cycles": max(responses),
        "mean_wait_cycles": statistics.mean(waits),
        "completed_jobs_per_cycle": jobs / device.timestamp,
        "mean_fragmentation": _fragmentation(runtime, device),
        "mean_admitted_prefix": statistics.mean(len(row["kernels"])
                                                   for row in decisions),
        "multi_decisions": sum(len(row["kernels"]) > 1 for row in decisions),
        "noc_link_queue_delay_cycles": device.icnt_context.simulator.queue_delay_cycles.get(
            "physical_channel", 0),
        "dma_request_queue_delay_cycles": counters["request_queue_delay_cycles"],
        "dma_channel_queue_delay_cycles": counters["channel_queue_delay_cycles"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", choices=("v1", "v4", "virtual"),
                        default=("v1", "v4", "virtual"))
    parser.add_argument("--arrivals", nargs="+", choices=("sync", "phased"),
                        default=("sync", "phased"))
    parser.add_argument("--phase-gap", type=int, default=250_000)
    parser.add_argument("--v4-sizing", choices=("largest_useful", "efficiency_knee", "arithmetic_intensity"),
                        default="largest_useful")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.phase_gap <= 0:
        parser.error("phase gap must be positive")
    rows = []
    for arrival in args.arrivals:
        for version in args.versions:
            print(f"Running {version} {arrival} ...", file=sys.stderr, flush=True)
            row = run_case(version, arrival, args.phase_gap,
                           v4_sizing=args.v4_sizing)
            rows.append(row)
            print(f"  {row['jobs']} jobs, {row['completion_cycle']} cycles, "
                  f"{row['simulation_wall_seconds']:.1f} s wall time",
                  file=sys.stderr, flush=True)
    stream = open(args.output, "w", newline="") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output:
            stream.close()


if __name__ == "__main__":
    main()
