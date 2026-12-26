"""Measure static sampling geometry independently of packet expansion.

Run from the repository root with python -m tests.compiler_lib_tests.benchmark_nn_sampling.
This benchmark compiles/maps the default Tiny profile; it does not simulate it.
"""

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import MeshDeviceRuntimeContext, mesh_tensor
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
from neuromta.system.software.nn.yolox_tiny import YOLOXTiny
from neuromta.system.software.utils import compiler_lib as lib
from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor, MeshMemoryType
from neuromta.system.software.utils.kernel import MESH_KERNEL_MEMCOPY, MESH_KERNEL_ELEMENTWISE
from neuromta.system.software.utils.runtime_utils import _map_command_groups


def run_benchmark(query_repeats=500):
    device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
    runtime = SequentialRuntime(device)
    start = time.perf_counter()
    with MeshDeviceRuntimeContext(device, (32, 32), torch.bfloat16, runtime) as context:
        with context.new_compiler_context(SequentialCompiler()):
            model = YOLOXTiny()
            output = model.forward(mesh_tensor(*model.image_shape()).to_device_memory())
            output.to_device_memory()
    report = {"compile_seconds": time.perf_counter() - start, "logical_output_bytes": output.get_size()}
    stats = list(runtime.workloads[0].compiled_workload.kernel_stats_map.values())
    report["kernels"] = len(stats)
    report["groups"] = sum(s.compiled_plan.group_count for s in stats)
    mesh = device.get_ccg_tile_mesh()
    start = time.perf_counter()
    with patch.object(lib.ReindexProgram, "samples", side_effect=AssertionError("sample enumeration")), patch.object(lib.ReindexProgram, "packets", side_effect=AssertionError("packet expansion")):
        for kernel in stats:
            placements = [SimpleNamespace(is_placed=True, mem_type=MeshMemoryType.DEVICE_MEMORY) for _ in kernel.kernel_desc.input_tensors]
            height, width = kernel.preferred_ccg_mesh_shape
            _map_command_groups(kernel, mesh[:height, :width], placements)
    report["mapping_seconds"] = time.perf_counter() - start
    report["static_geometry"] = {}
    for kernel in stats:
        plan = kernel.compiled_plan
        if not isinstance(plan.programs[0], lib.ReindexProgram):
            continue
        entry = report["static_geometry"].setdefault(plan.programs[0].operation, dict(kernels=0, groups=0, geometry_seconds=0, estimated_read_bytes=0, materialized_read_bytes=0, materialization_seconds=0))
        entry["kernels"] += 1
        entry["groups"] += plan.group_count
        start = time.perf_counter()
        for group in range(plan.group_count):
            entry["estimated_read_bytes"] += sum(r.transfer_bytes for r in plan.estimate_group_traffic(group) if r.direction == lib.BufferAccess.READ)
        entry["geometry_seconds"] += time.perf_counter() - start
        start = time.perf_counter()
        for group in range(plan.group_count):
            entry["materialized_read_bytes"] += plan.materialize_group(group)._test_params["read_bytes"]
        entry["materialization_seconds"] += time.perf_counter() - start

    target = MeshDeviceCompileTarget(MeshDeviceDescriptor(device))
    report["query_microseconds"] = {}
    for operation in ("nearest_resize", "bilinear_resize", "space_to_depth"):
        report["query_microseconds"][operation] = {}
        for size in (8, 416):
            source = MeshTensorDescriptor((1, size, size, 3), (32, 32), torch.bfloat16)
            shape = (1, size // 2, size // 2, 12) if operation == "space_to_depth" else (1, 2 * size, 2 * size, 3)
            output = MeshTensorDescriptor(shape, (32, 32), torch.bfloat16)
            if operation == "bilinear_resize":
                kernel = MESH_KERNEL_ELEMENTWISE(source, output, operation=operation, coordinate_mode="half_pixel")
            else:
                geometry = {"coordinate_mode": "asymmetric"} if operation == "nearest_resize" else {}
                kernel = MESH_KERNEL_MEMCOPY(source, output, operation=operation, **geometry)
            plan = lib.compile_kernel_plan(kernel, target)
            groups = (0, plan.group_count // 2, plan.group_count - 1)
            start = time.perf_counter()
            for _ in range(query_repeats):
                for group in groups:
                    plan.mapping_metadata(group, 0)
                    plan.estimate_group_traffic(group)
            report["query_microseconds"][operation][size] = (time.perf_counter() - start) * 1e6 / (3 * query_repeats)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-repeats", type=int, default=500)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.query_repeats < 1:
        parser.error("--query-repeats must be positive.")
    result = json.dumps(run_benchmark(args.query_repeats), indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
