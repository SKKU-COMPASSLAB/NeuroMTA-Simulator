"""Profile V3 scheduling decisions without overwriting the e4.2 result cache.

Run from the repository root:
    PYTHONPATH=srcs python scripts/e4_2_kernel_scheduling_efficiency/profile_spatial_search.py
Use --all --workers 4 for the full 144 ordered pairs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import math
from pathlib import Path
import statistics
import time

import torch

from common import WORKLOADS, create_device
from neuromta.system.software.api import MeshDeviceRuntimeContext
from neuromta.system.software.implementation.spatial import (
    SpatialCompiler, SpatialRuntime, SpatialScheduler,
)
from neuromta.system.software.implementation.spatial_v3.spatial_utils import (
    SpatialAdmissionPolicy,
)


DEFAULT_PAIRS = (
    ("conv2d_large", "linear_small"),
    ("conv2d_medium", "conv2d_medium"),
    ("linear_large", "linear_large"),
    ("conv2d_medium", "linear_medium"),
    ("elementwise_medium", "elementwise_medium"),
    ("reduction_small", "reduction_small"),
)


def run_pair(task):
    """Run one pair with the same V3 policy as e4.2 and return decision profiles."""
    first, second, repeat, mesh_search_mode, max_mapped_alternatives, compact_anchor = task
    device = create_device()
    scheduler = SpatialScheduler(
        admission_policy=SpatialAdmissionPolicy(
            window_cap=2, seed_probe_budget=0, max_tensor_tiles_per_core=256,
            mesh_search_mode=mesh_search_mode,
            max_mapped_alternatives=max_mapped_alternatives,
            compact_anchor=compact_anchor),
        tensor_modes=("auto",),
        profile_search=True,
    )
    with MeshDeviceRuntimeContext(
        device=device, default_tile_shape=(32, 32),
        default_dtype=torch.bfloat16,
        runtime=SpatialRuntime(device, scheduler=scheduler),
    ) as context:
        for name in (first, second):
            with context.new_compiler_context(compiler=SpatialCompiler()):
                WORKLOADS[name]()
        start = time.perf_counter()
        jobs = context.runtime.run()
        runtime_wall = time.perf_counter() - start
        states = context.runtime.workloads
        if len(jobs) != 2 or any(len(state.kernel_log) != 1 for state in states):
            raise RuntimeError("Expected two single-kernel workloads.")
        start_cycle = min(int(state.kernel_log[0].start_cycle) for state in states)
        end_cycle = max(int(state.kernel_log[0].completion_cycle) for state in states)
        decisions = []
        for index, row in enumerate(scheduler.profile_log):
            decisions.append({
                "index": index,
                "cycle": int(row["cycle"]),
                "scheduler_cpu_seconds": row["scheduler_cpu_seconds"],
                "scheduler_wall_seconds": row["scheduler_wall_seconds"],
                "selected_kernel_ids": row["selected_kernel_ids"],
                "core_meshes": row["core_meshes"],
                "placement_searches": row["placement_searches"],
                "scored_trials": row["scored_trials"],
                **row["search_profile"],
            })
        return {
            "pair": [first, second],
            "repeat": repeat,
            "completion_cycles": end_cycle - start_cycle,
            "runtime_wall_seconds": runtime_wall,
            "decisions": decisions,
        }


def summarize(results):
    """Aggregate self time to avoid counting nested stages more than once."""
    decisions = [decision for result in results for decision in result["decisions"]]
    cpu = sorted(row["scheduler_cpu_seconds"] for row in decisions)
    stages = {}
    counters = {}
    for row in decisions:
        for name, values in row["stages"].items():
            total = stages.setdefault(
                name, {"calls": 0, "cpu_seconds": 0.0, "self_cpu_seconds": 0.0})
            for key in total:
                total[key] += values[key]
        for name, value in row["counters"].items():
            counters[name] = counters.get(name, 0) + value
    return {
        "pairs": len(results),
        "decisions": len(decisions),
        "scheduler_cpu_seconds": sum(cpu),
        "decision_cpu_median_seconds": statistics.median(cpu) if cpu else 0.0,
        "decision_cpu_p95_seconds": cpu[math.ceil(0.95 * len(cpu)) - 1] if cpu else 0.0,
        "decision_cpu_max_seconds": cpu[-1] if cpu else 0.0,
        "simulated_cycles_sum": sum(row["completion_cycles"] for row in results),
        "stages": stages,
        "counters": counters,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Profile all 144 ordered pairs.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--mesh-search-mode", choices=("max_first", "growth"),
                        default="max_first")
    parser.add_argument("--max-mapped-alternatives", type=int, default=2)
    parser.add_argument("--compact-anchor", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).parent / ".cache" / "scheduler_cpu_profile" / "results.json")
    args = parser.parse_args()
    if args.workers < 1 or args.repeats < 1 or args.max_mapped_alternatives < 1:
        parser.error("--workers, --repeats, and --max-mapped-alternatives must be positive")
    pairs = (tuple(itertools.product(WORKLOADS, repeat=2))
             if args.all else DEFAULT_PAIRS)
    tasks = [(first, second, repeat, args.mesh_search_mode,
              args.max_mapped_alternatives, args.compact_anchor)
             for repeat in range(args.repeats)
             for first, second in pairs]
    results = []
    if args.workers == 1:
        iterator = map(run_pair, tasks)
        for index, row in enumerate(iterator, 1):
            results.append(row)
            print(f"{index}/{len(tasks)} {row['pair'][0]} x {row['pair'][1]}: "
                  f"{row['completion_cycles']} cycles", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for index, row in enumerate(executor.map(run_pair, tasks), 1):
                results.append(row)
                print(f"{index}/{len(tasks)} {row['pair'][0]} x {row['pair'][1]}: "
                      f"{row['completion_cycles']} cycles", flush=True)
    payload = {"configuration": {
        "all_pairs": args.all, "workers": args.workers,
        "repeats": args.repeats, "tensor_modes": ["auto"],
        "window_cap": 2, "seed_probe_budget": 0,
        "max_tensor_tiles_per_core": 256,
        "mesh_search_mode": args.mesh_search_mode,
        "max_mapped_alternatives": args.max_mapped_alternatives,
        "compact_anchor": args.compact_anchor,
    }, "summary": summarize(results), "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Profile: {args.output}", flush=True)
    print(json.dumps({key: value for key, value in payload["summary"].items()
                      if key not in ("stages", "counters")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
