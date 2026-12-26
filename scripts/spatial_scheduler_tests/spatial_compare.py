"""Compare versioned spatial schedulers on identical small workloads.

Run from the repository root with:
    PYTHONPATH=srcs python scripts/spatial_compare.py --repeats 3
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import (
    MESH_TILE_COORDS, MeshAccelerator, MeshAcceleratorConfig,
)
from neuromta.system.software.api import (
    MeshDeviceRuntimeContext, mesh_copy, mesh_linear, mesh_parameter,
    mesh_relu, mesh_tensor,
)
from neuromta.system.software.implementation.spatial_v1.spatial import (
    SpatialCompiler as SpatialV1Compiler,
    SpatialRuntime as SpatialV1Runtime,
    SpatialScheduler as SpatialV1Scheduler,
)
from neuromta.system.software.implementation.spatial_v2.spatial import (
    SpatialCompiler as SpatialV2Compiler,
    SpatialRuntime as SpatialV2Runtime,
    SpatialScheduler as SpatialV2Scheduler,
)
from neuromta.system.software.implementation.spatial_v3.spatial import (
    SpatialCompiler as SpatialV3Compiler,
    SpatialRuntime as SpatialV3Runtime,
    SpatialScheduler as SpatialV3Scheduler,
)
from neuromta.system.software.implementation.spatial_v4.spatial import (
    SpatialCompiler as SpatialV4Compiler,
    SpatialRuntime as SpatialV4Runtime,
    SpatialScheduler as SpatialV4Scheduler,
    SpatialPolicy, SpatialWeights,
)
from neuromta.system.software.implementation.virtual import (
    VirtualCompiler, VirtualRuntime,
)
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


class TimedV1Scheduler(SpatialV1Scheduler):
    """Measure time spent in V1's matching joint scheduling hook."""

    def __init__(self, candidate_window: int):
        super().__init__(candidate_window=candidate_window)
        self.search_seconds = 0.0
        self.search_wall_seconds = 0.0

    def _schedule_joint_actions(self, *args):
        start = time.process_time()
        wall_start = time.perf_counter()
        try:
            return super()._schedule_joint_actions(*args)
        finally:
            self.search_seconds += time.process_time() - start
            self.search_wall_seconds += time.perf_counter() - wall_start


class TimedV4Scheduler(SpatialV4Scheduler):
    """Measure V4 scheduling CPU and wall time, including commit."""

    def __init__(self, policy: SpatialPolicy, preferred_only=False):
        super().__init__(spatial_policy=policy)
        self.preferred_only = preferred_only
        self.search_seconds = 0.0
        self.search_wall_seconds = 0.0

    def _ready_kernel_mappings(self, ordered_ids, action_map, runtime_context):
        mappings = super()._ready_kernel_mappings(ordered_ids, action_map, runtime_context)
        if self.preferred_only:
            # Restrict the primary runtime shape; capacity fallback stays enabled.
            for key in ordered_ids:
                stats = action_map[key][1].compiled_workload.get_kernel_stats(action_map[key][0].kernel_id)
                shapes = mappings.get(key, (stats.preferred_ccg_mesh_shape,))
                mappings[key] = shapes[:1]
        return mappings

    def schedule_actions(self, *args, **kwargs):
        start = time.process_time()
        wall_start = time.perf_counter()
        try:
            return super().schedule_actions(*args, **kwargs)
        finally:
            self.search_seconds += time.process_time() - start
            self.search_wall_seconds += time.perf_counter() - wall_start


def _fragmentation(runtime, device) -> float:
    """Mean fraction of free CCGs outside the largest free 1D run at dispatch."""
    fragmentation = []
    invocations = [invocation for workload in runtime.workloads
                   for invocation in workload.kernel_log]
    for decision in runtime.decision_log:
        cycle = decision["cycle"]
        occupied = {int(core) for invocation in invocations
                    if invocation.dispatch_cycle <= cycle < invocation.completion_cycle
                    for core in invocation.placement.core_mesh.flat}
        mesh = device.get_ccg_tile_mesh().reshape(-1)
        free = [int(core) not in occupied for core in mesh]
        if not any(free):
            fragmentation.append(0.0)
            continue
        longest = current = 0
        for available in free:
            current = current + 1 if available else 0
            longest = max(longest, current)
        fragmentation.append(1.0 - longest / sum(free))
    return statistics.mean(fragmentation) if fragmentation else 0.0


def run_case(width: int, version: str, repeat: int,
             *, v4_policy: SpatialPolicy | None = None,
             v4_sizing: str = "largest_useful",
             v4_preferred_only: bool = False) -> dict:
    """Build the same four workloads and record one simulator execution."""
    config = MeshAcceleratorConfig.medium(
        icnt_mesh_shape=(1, width + 2),
        ccg_tile_coords=MESH_TILE_COORDS((1, width), offset=(0, 1)),
        dma_tile_coords=MESH_TILE_COORDS(
            (1, width + 2), offset=(0, 0), stride=(1, width + 1)
        ),
    )
    device = MeshAccelerator(**config).initialize()
    if version == "v1":
        scheduler = TimedV1Scheduler(candidate_window=3)
        runtime = SpatialV1Runtime(device, scheduler=scheduler)
        compiler_type = SpatialV1Compiler
    elif version == "v2":
        scheduler = SpatialV2Scheduler(candidate_window=3)
        runtime = SpatialV2Runtime(device, scheduler=scheduler)
        compiler_type = SpatialV2Compiler
    elif version == "v3":
        scheduler = SpatialV3Scheduler(candidate_window=3)
        runtime = SpatialV3Runtime(device, scheduler=scheduler)
        compiler_type = SpatialV3Compiler
    elif version == "v4":
        scheduler = TimedV4Scheduler(v4_policy or SpatialPolicy(max_ready_kernels=3), v4_preferred_only)
        runtime = SpatialV4Runtime(device, scheduler=scheduler)
        compiler_type = lambda: SpatialV4Compiler(sizing_policy=v4_sizing)
    elif version == "virtual":
        core_mesh = device.get_ccg_tile_mesh()
        dma_ids = tuple(device.global_context.config.dma_tile_ids)
        domains = (
            MeshSchedulingDomain("left", core_mesh[:, :width // 2], (dma_ids[0],)),
            MeshSchedulingDomain("right", core_mesh[:, width // 2:], (dma_ids[1],)),
        )
        scheduler = None
        runtime = VirtualRuntime(device, instances=domains,
                                 require_full_coverage=True, exclusive_dma=True)
        compiler_type = VirtualCompiler
    else:
        raise ValueError(f"Unknown scheduler version: {version}")

    with MeshDeviceRuntimeContext(
        device=device, default_tile_shape=(32, 32),
        default_dtype=torch.bfloat16, runtime=runtime,
    ) as context:
        with context.new_compiler_context(
            compiler_type(), workload_id="linear_pipeline",
            domain_id="left" if version == "virtual" else None
        ):
            x = mesh_tensor(32, 64).as_intermediate()
            weight = mesh_parameter(64, 64)
            y = mesh_relu(mesh_linear(x, weight))
            mesh_copy(y)
        with context.new_compiler_context(
            compiler_type(), workload_id="copy_pipeline",
            domain_id="right" if version == "virtual" else None
        ):
            x = mesh_tensor(32, 32).as_intermediate()
            mesh_relu(mesh_copy(x))
        with context.new_compiler_context(
            compiler_type(), workload_id="independent",
            domain_id="left" if version == "virtual" else None
        ):
            mesh_relu(mesh_tensor(32, 32).as_intermediate())
        with context.new_compiler_context(
            compiler_type(), workload_id="dependent",
            dependent_workload_ids=("linear_pipeline",),
            domain_id="right" if version == "virtual" else None,
        ):
            mesh_relu(mesh_tensor(32, 32).as_intermediate())

        start = time.perf_counter()
        jobs = runtime.run()
        simulator_seconds = time.perf_counter() - start

        if len(jobs) != 6 or not all(
            state.is_completed for state in runtime.workloads
        ):
            raise RuntimeError("The comparison workloads did not complete.")
        if (
            runtime.workloads[3].start_cycle
            < runtime.workloads[0].completion_cycle
        ):
            raise RuntimeError("The dependent workload started too early.")
        for decision in runtime.decision_log:
            occupied = [
                int(core_id)
                for mesh in decision["core_meshes"]
                for core_id in mesh.flat
            ]
            if len(occupied) != len(set(occupied)):
                raise RuntimeError("One decision assigned an overlapping CCG.")

        profile = scheduler.profile_log if version in ("v2", "v3") else ()
        responses = [state.completion_cycle - state.arrival_cycle
                     for state in runtime.workloads]
        waits = [state.start_cycle - state.arrival_cycle
                 for state in runtime.workloads]
        occupancy = [int(mesh.size) for decision in runtime.decision_log
                     for mesh in decision["core_meshes"]]
        v3_profile = profile if version == "v3" else ()
        noc_counters = device.icnt_context.simulator.queue_delay_cycles
        memory_counters = device.mem_context.simulator.service_counters
        scheduler_seconds = (sum(row["scheduler_cpu_seconds"] for row in profile)
                             if profile else scheduler.search_seconds
                             if scheduler is not None else "")
        scheduler_wall_seconds = (sum(row["scheduler_wall_seconds"] for row in profile)
                                  if profile else scheduler.search_wall_seconds
                                  if scheduler is not None else "")
        return {
            "mesh_width": width,
            "scheduler": version,
            "repeat": repeat,
            "jobs": len(jobs),
            "completion_cycle": int(device.timestamp),
            "simulator_seconds": simulator_seconds,
            "scheduler_seconds": scheduler_seconds,
            "scheduler_wall_seconds": scheduler_wall_seconds,
            "completed_jobs_per_cycle": len(jobs) / max(1, int(device.timestamp)),
            "mean_response_cycles": statistics.mean(responses),
            "p95_response_cycles": float(np.percentile(responses, 95)),
            "worst_response_cycles": max(responses),
            "mean_wait_cycles": statistics.mean(waits),
            "mean_fragmentation": _fragmentation(runtime, device),
            "mean_admitted_prefix": statistics.mean(
                len(row["kernels"]) for row in runtime.decision_log),
            "response_fairness": (sum(1 / value for value in responses) ** 2 /
                                  (len(responses) * sum(1 / value ** 2
                                                        for value in responses))),
            "mean_occupied_ccgs": statistics.mean(occupancy),
            "noc_link_queue_delay_cycles": noc_counters.get("physical_channel", 0),
            "noc_flit_bytes": device.icnt_context.simulator.scheduled_flit_bytes,
            "dma_request_queue_delay_cycles": memory_counters["request_queue_delay_cycles"],
            "dma_channel_queue_delay_cycles": memory_counters["channel_queue_delay_cycles"],
            "dma_read_bytes": memory_counters["scheduled_read_bytes"],
            "dma_write_bytes": memory_counters["scheduled_write_bytes"],
            "mean_utility": (statistics.mean(row["utility"] for row in v3_profile)
                             if v3_profile else ""),
            "mean_pressure_delta": (statistics.mean(row["pressure_delta"] for row in v3_profile)
                                    if v3_profile else ""),
            "mean_movement": (statistics.mean(row["movement"] for row in v3_profile)
                              if v3_profile else ""),
            "multi_decisions": sum(
                len(row["kernels"]) > 1 for row in runtime.decision_log
            ),
            "windows": sum(row["attempted_windows"] for row in profile),
            "placement_searches": sum(row.get("placement_searches", 0)
                                      for row in profile),
            "scored_trials": sum(row.get("scored_trials", 0)
                                 for row in profile),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-widths", nargs="+", type=int, default=[2, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", help="Optional CSV output path.")
    parser.add_argument("--versions", nargs="+", choices=("v1", "v2", "v3", "v4", "virtual"),
                        default=("v1", "v2", "v3", "v4", "virtual"))
    parser.add_argument("--v4-weights", type=float, default=1.0, metavar="NOC")
    parser.add_argument("--v4-sizing", choices=("largest_useful", "efficiency_knee", "arithmetic_intensity"),
                        default="largest_useful")
    parser.add_argument("--v4-preferred-only", action="store_true")
    args = parser.parse_args()
    if args.repeats <= 0 or any(width not in (2, 4) for width in args.mesh_widths):
        parser.error("repeats must be positive and mesh widths must be 2 or 4.")

    policy = SpatialPolicy(max_ready_kernels=3,
                           weights=SpatialWeights(noc=args.v4_weights))
    rows = [
        run_case(width, version, repeat, v4_policy=policy,
                 v4_sizing=args.v4_sizing,
                 v4_preferred_only=args.v4_preferred_only)
        for width in args.mesh_widths
        for repeat in range(args.repeats)
        for version in args.versions
    ]
    fields = tuple(rows[0])
    if args.output:
        with open(args.output, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    for width in args.mesh_widths:
        for version in args.versions:
            group = [
                row for row in rows
                if row["mesh_width"] == width
                and row["scheduler"] == version
            ]
            scheduler_time = (
                f"{statistics.median(row['scheduler_seconds'] for row in group):.6f} s"
                if version != "virtual" else "not instrumented")
            print(
                f"{width} CCGs, {version}: "
                f"median completion={statistics.median(row['completion_cycle'] for row in group)} cycles, "
                f"median scheduler={scheduler_time}"
            )


if __name__ == "__main__":
    main()
