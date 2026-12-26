"""Compare V4 compiler mesh sizes for the unchanged e5_2 models.

Run with ``PYTHONPATH=srcs:scripts python -m
e5_2_cnn_driven_fsd.inspect_spatial_sizing --output-dir /tmp/e5_2_sizing``.
Only compilation runs: preferred meshes are reported without physical anchors.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import torch

from e5_2_cnn_driven_fsd.common import (
    CACHE_DIR, DRIVER_PHASE, build_requests, create_device, submit_workloads,
)
from neuromta.system.software.api import MeshDeviceRuntimeContext
from neuromta.system.software.implementation.spatial_v4.spatial import (
    SpatialCompiler, SpatialRuntime,
)
from neuromta.system.software.utils.compiler_lib import (
    _work_grid, kernel_work_and_io as work_and_bytes,
)


def shape_text(shape) -> str:
    return "x".join(str(value) for value in shape)


def tensor_shapes(tensors, attribute="shape") -> str:
    return "|".join(shape_text(getattr(tensor, attribute)) for tensor in tensors)


def operation_name(descriptor) -> str:
    """Separate depthwise convolution and pooling from the CONV2D family."""
    kind = descriptor.kernel_type.name.lower()
    if kind != "conv2d":
        return kind
    operation = descriptor.get_required_kwargs("operation")
    if (operation == "conv2d"
            and descriptor.get_required_kwargs("groups") > 1
            and descriptor.get_required_kwargs("groups")
            == descriptor.input_tensors[0].shape[3]):
        return "depthwise_conv2d"
    return operation


def compile_models(policy: str, ccg_tops: float):
    """Compile the first four-camera burst and one request of each other class."""
    device = create_device(ccg_tops)
    runtime = SpatialRuntime(device)
    requests = build_requests(DRIVER_PHASE + 1)
    with MeshDeviceRuntimeContext(device=device, default_tile_shape=(32, 32),
                                  default_dtype=torch.bfloat16,
                                  runtime=runtime) as context:
        submit_workloads(context, lambda: SpatialCompiler(sizing_policy=policy),
                         requests)
    by_class = {}
    for state, request in zip(runtime.workloads, requests):
        workload = state.compiled_workload
        signature = tuple(
            (kernel_id, stats.fixed_core_count, stats.preferred_ccg_mesh_shape,
             tensor_shapes(stats.kernel_desc.input_tensors),
             tensor_shapes(stats.kernel_desc.output_tensors),
             json.dumps(stats.kernel_desc.kernel_kwargs, sort_keys=True))
            for kernel_id, stats in workload.kernel_stats_map.items())
        if request.workload_class in by_class:
            # All four camera streams must get exactly the same static mapping.
            assert by_class[request.workload_class][1] == signature
        else:
            by_class[request.workload_class] = (workload, signature)
    assert set(by_class) == {"camera.det", "lane.seg", "driver.monitor"}
    assert device.timestamp == 0  # No kernel execution has taken place.
    return {name: item[0] for name, item in by_class.items()}


def inspect_sizes(ccg_tops: float = 0.5) -> list[dict]:
    largest = compile_models("largest_useful", ccg_tops)
    knee = compile_models("efficiency_knee", ccg_tops)
    arithmetic = compile_models("arithmetic_intensity", ccg_tops)
    rows = []
    for workload_class, workload in largest.items():
        other = knee[workload_class]
        ai_workload = arithmetic[workload_class]
        assert tuple(workload.kernel_stats_map) == tuple(other.kernel_stats_map)
        for kernel_id, stats in workload.kernel_stats_map.items():
            resized = other.get_kernel_stats(kernel_id)
            ai_stats = ai_workload.get_kernel_stats(kernel_id)
            desc = stats.kernel_desc
            assert (desc.kernel_kwargs == resized.kernel_desc.kernel_kwargs
                    and tensor_shapes(desc.input_tensors)
                    == tensor_shapes(resized.kernel_desc.input_tensors)
                    and tensor_shapes(desc.output_tensors)
                    == tensor_shapes(resized.kernel_desc.output_tensors))
            grid = _work_grid(desc, workload.compile_target)
            useful = math.prod(grid)
            limit = max(1, math.ceil(useful / 2))
            # Independently verify the 1/2/4/8-core result on this 4x2 device.
            assert resized.fixed_core_count == max(n for n in (1, 2, 4, 8) if n <= limit)
            assert resized.fixed_core_count <= stats.fixed_core_count
            macs, scalar_ops, logical_bytes = work_and_bytes(desc)
            device = workload.compile_target.device_desc.device
            ccg_ops_per_seconds = device.ccg_context.config.ops_per_seconds
            memory = device.mem_context
            dma_bw = memory.peak_bandwidth_per_cycle * memory.config.processor_clock_freq
            ai = scalar_ops / logical_bytes
            assert ai_stats.fixed_core_count <= stats.fixed_core_count
            rows.append({
                "workload_class": workload_class, "kernel_id": kernel_id,
                "kernel_type": desc.kernel_type.name,
                "operation": operation_name(desc),
                "groups": desc.get_kwargs("groups", default=""),
                "kernel_size": shape_text(desc.get_kwargs("kernel_size", default=())),
                "fused_operation_count": len(desc.fused_operations),
                "input_shapes": tensor_shapes(desc.input_tensors),
                "input_tile_shapes": tensor_shapes(desc.input_tensors, "tile_shape"),
                "output_shapes": tensor_shapes(desc.output_tensors),
                "output_tile_shapes": tensor_shapes(desc.output_tensors, "tile_shape"),
                "sizing_work_grid": shape_text(grid), "sizing_work_units": useful,
                "knee_work_unit_limit": limit,
                "largest_ccgs": stats.fixed_core_count,
                "largest_mesh": shape_text(stats.preferred_ccg_mesh_shape),
                "knee_ccgs": resized.fixed_core_count,
                "knee_mesh": shape_text(resized.preferred_ccg_mesh_shape),
                "knee_preferred_shape": shape_text(resized.preferred_ccg_mesh_shape),
                "resized": int(resized.fixed_core_count < stats.fixed_core_count),
                "ai_ccgs": ai_stats.fixed_core_count,
                "ai_mesh": shape_text(ai_stats.preferred_ccg_mesh_shape),
                "ai_preferred_shape": shape_text(ai_stats.preferred_ccg_mesh_shape),
                "ai_required_ccgs": ai * dma_bw / ccg_ops_per_seconds,
                "ccg_ops_per_seconds": ccg_ops_per_seconds,
                "ccg_tops": ccg_ops_per_seconds / 1e12, "dma_bw_bytes_per_second": dma_bw,
                "useful_macs": macs, "scalar_ops": scalar_ops,
                "logical_tensor_bytes": logical_bytes,
                "tensor_ai_ops_per_byte": scalar_ops / logical_bytes,
                "kernel_kwargs": json.dumps(desc.kernel_kwargs, sort_keys=True),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(CACHE_DIR) / "spatial_sizing")
    parser.add_argument("--ccg-tops", type=float, default=0.5,
                        help="Per-CCG TOPS; defaults to the e5_2 run.py setting.")
    args = parser.parse_args()
    if not math.isfinite(args.ccg_tops) or args.ccg_tops <= 0:
        parser.error("--ccg-tops must be positive and finite")
    rows = inspect_sizes(args.ccg_tops)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "kernels.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for workload_class in dict.fromkeys(row["workload_class"] for row in rows):
        group = [row for row in rows if row["workload_class"] == workload_class]
        before = Counter(row["largest_ccgs"] for row in group)
        after = Counter(row["knee_ccgs"] for row in group)
        ai_counts = Counter(row["ai_ccgs"] for row in group)
        print(f"{workload_class}: {len(group)} kernels; "
              f"largest={dict(sorted(before.items()))}; "
              f"knee={dict(sorted(after.items()))}; "
              f"arithmetic_intensity={dict(sorted(ai_counts.items()))}; "
              f"knee_resized={sum(row['resized'] for row in group)}; "
              f"ai_resized={sum(row['ai_ccgs'] < row['largest_ccgs'] for row in group)}")
        for operation in dict.fromkeys(row["operation"] for row in group):
            subgroup = [row for row in group if row["operation"] == operation]
            for policy, key in (("largest_useful", "largest_ccgs"),
                                ("efficiency_knee", "knee_ccgs"),
                                ("arithmetic_intensity", "ai_ccgs")):
                counts = Counter(row[key] for row in subgroup)
                summary.extend({"workload_class": workload_class,
                                "operation": operation, "policy": policy,
                                "ccgs": count, "kernels": number}
                               for count, number in sorted(counts.items()))
    with (args.output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Per-kernel results: {path}")


if __name__ == "__main__":
    main()
