"""Calibrate V3 policy on one workload mix and check a held-out mix.

Run from the repository root with:
    PYTHONPATH=srcs python scripts/spatial_v3_policy_sweep.py --repeats 3

The ranking uses simulator completion cycles only on the calibration mix.
The validation mix is run after the winning configuration is fixed.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.spatial_v3.spatial import (
    SpatialCompiler, SpatialRuntime, SpatialScheduler,
)
from neuromta.system.software.implementation.spatial_v3.spatial_utils import SpatialAdmissionPolicy
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor, MeshDeviceDescriptor
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR,
    MESH_KERNEL_REDUCTION, MESH_KERNEL_SDPA,
)


def tensor(shape, tile, *, weight=False):
    desc = MeshTensorDescriptor(shape, tile, torch.bfloat16)
    return desc.as_weight() if weight else desc


def workloads(mix, device):
    """Build fresh descriptors for independent calibration or held-out jobs."""
    if mix == "calibration":
        descriptors = (
            MESH_KERNEL_LINEAR(
                tensor((16, 16), (8, 8)), tensor((16, 16), (8, 8), weight=True),
                tensor((16, 16), (8, 8))),
            MESH_KERNEL_ELEMENTWISE(
                tensor((4, 16), (4, 8), weight=True),
                tensor((4, 16), (4, 8)), ops_per_element=1),
        )
    elif mix == "validation":
        descriptors = (
            MESH_KERNEL_SDPA(
                tensor((1, 1, 8, 8), (1, 1, 4, 8)),
                tensor((1, 1, 8, 8), (1, 1, 4, 8), weight=True),
                tensor((1, 1, 8, 8), (1, 1, 4, 8), weight=True),
                tensor((1, 1, 8, 8), (1, 1, 4, 8)),
                q_chunk_size=4, kv_chunk_size=4, max_cores_per_head=2),
            MESH_KERNEL_REDUCTION(
                tensor((4, 16), (4, 8), weight=True),
                tensor((4, 1), (4, 1))),
        )
    else:
        raise ValueError(mix)
    result = []
    for desc in descriptors:
        compiler = SpatialCompiler()
        compiler.add_kernel(desc)
        result.append(compiler.compile(MeshDeviceDescriptor(device)))
    return result


CONFIGS = {
    "default": {},
    "lower_pressure": {"lambda_pressure": 0.25},
    "lower_movement": {"mu_movement": 0.25},
    "noc_lite": {"noc_class_weight": 0.25},
    "dma_lite": {"dma_class_weight": 0.25},
    "lower_thresholds": {"theta_noc": 0.5, "theta_dma": 0.5},
    "cheap_search": {"window_cap": 2, "seed_probe_budget": 0},
}


def run_case(mix, policy_args, repeat):
    device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
    scheduler = SpatialScheduler(admission_policy=SpatialAdmissionPolicy(**policy_args))
    runtime = SpatialRuntime(device, scheduler=scheduler)
    for index, workload in enumerate(workloads(mix, device)):
        runtime.submit(workload, workload_id=f"job.{index}")
    completed = runtime.run(collect_jobs=False)
    if completed != 2 or not all(state.is_completed for state in runtime.workloads):
        raise RuntimeError("Policy sweep did not complete both jobs.")
    return {
        "mix": mix,
        "repeat": repeat,
        "completion_cycle": int(device.timestamp),
        "scheduler_cpu_seconds": sum(
            row["scheduler_cpu_seconds"] for row in scheduler.profile_log),
        "scheduler_wall_seconds": sum(
            row["scheduler_wall_seconds"] for row in scheduler.profile_log),
        "mean_wait_cycles": statistics.mean(
            state.start_cycle - state.arrival_cycle
            for state in runtime.workloads),
        "selected_meshes": "|".join(
            str(tuple(tuple(row) for row in mesh))
            for decision in runtime.decision_log
            for mesh in decision["core_meshes"]),
        "mean_score": statistics.mean(
            row["score"] for row in scheduler.profile_log
            if row["selected_kernel_ids"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", help="Optional CSV output path")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    rows = []
    calibration = {}
    for name, policy_args in CONFIGS.items():
        group = [run_case("calibration", policy_args, repeat)
                 for repeat in range(args.repeats)]
        calibration[name] = group
        rows.extend({"policy": name, **row} for row in group)
    winner = min(CONFIGS, key=lambda name: (
        statistics.median(row["completion_cycle"] for row in calibration[name]),
        statistics.median(row["scheduler_cpu_seconds"] for row in calibration[name]),
        name))
    for name in dict.fromkeys(("default", winner)):
        rows.extend({"policy": name, **run_case("validation", CONFIGS[name], repeat)}
                    for repeat in range(args.repeats))
    stream = open(args.output, "w", newline="") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output:
            stream.close()
    print(f"Selected on calibration: {winner}", file=sys.stderr)


if __name__ == "__main__":
    main()
