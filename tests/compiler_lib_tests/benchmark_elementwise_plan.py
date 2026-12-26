"""Measure compact generation and full expansion separately from simulation.

PYTHONPATH=.:srcs:tests/compiler_lib_tests python \
    tests/compiler_lib_tests/benchmark_elementwise_plan.py --models
"""

import argparse
import gc
import json
from pathlib import Path
import pickle
from statistics import median
import time

import torch

from scripts.experiments.common.device_setup import create_device, DeviceConfigType
from neuromta.system.software.utils import compiler_lib as compact
from tests.compiler_lib_tests import legacy_compiler_reference as legacy
from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshKernelType, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR, MESH_KERNEL_CONV2D,
    MESH_KERNEL_SDPA, MESH_KERNEL_REDUCTION, MESH_KERNEL_MEMCOPY,
)
from test_elementwise_plan import ElementwisePlanTest, group_key


def benchmark(repeats=3, models=False, kernels=("elementwise",), max_output_tiles=None):
    torch.set_num_threads(1)
    device = create_device(DeviceConfigType.MEDIUM).initialize()
    target = MeshDeviceCompileTarget(MeshDeviceDescriptor(device))
    selected = {MeshKernelType(kind) for kind in kernels}
    rows = []
    if models:
        from scripts.experiments.analyze_compiler_patterns import model_graph, structural_key
        checked = {}
        for kind in ("camera.det", "lane.seg", "driver.monitor"):
            graph = model_graph(kind, device)
            count = groups = 0
            for name, stats in graph.kernel_stats_map.items():
                if stats.kernel_desc.kernel_type not in selected:
                    continue
                tensors = stats.kernel_desc.output_tensors or stats.kernel_desc.input_tensors
                if max_output_tiles is not None and tensors[0].get_n_tiles() > max_output_tiles:
                    continue
                key = structural_key(stats.kernel_desc)
                reused = key in checked
                if not reused:
                    plan = ElementwisePlanTest().assert_equivalent(stats.kernel_desc, target)
                    checked[key] = dict(groups=plan.group_count, programs=len(plan.programs), launches=len(plan.launches),
                                        mode=plan._test_params.get("grouping_mode", stats.kernel_desc.kernel_type.value))
                result = checked[key]
                rows.append(dict(model=kind, kernel=name, kind=stats.kernel_desc.kernel_type.value,
                                 measurement_reused=reused, **result))
                count += 1
                groups += result["groups"]
            print(f"{kind}: {count} selected kernels, {groups} Groups matched.", flush=True)
            del graph
            gc.collect()

    def tensor(shape, tile):
        return MeshTensorDescriptor(shape, tile, torch.bfloat16)

    cases = {}
    if "elementwise" in kernels:
        cases.update({
            "regular": MESH_KERNEL_ELEMENTWISE(tensor((1024, 1024), (32, 32)), tensor((1024, 1024), (32, 32))),
            "broadcast": MESH_KERNEL_ELEMENTWISE([tensor((512, 1), (8, 1)), tensor((1, 512), (1, 8))], tensor((512, 512), (8, 8))),
        })
    if "linear" in kernels:
        for label, m, n, k in (("linear.regular", 128, 256, 256), ("linear.prefill", 1024, 2048, 2048),
                                ("linear.decode", 1, 2048, 2048)):
            cases[label] = MESH_KERNEL_LINEAR(tensor((m, k), (32, 32)), tensor((n, k), (32, 32)), tensor((m, n), (32, 32)))
    if "conv2d" in kernels:
        for label, h, w, ci, co, groups in (("conv.padding", 16, 16, 32, 32, 1),
            ("conv.split", 4, 4, 256, 128, 1), ("conv.depthwise", 16, 16, 64, 64, 64)):
            cases[label] = MESH_KERNEL_CONV2D(tensor((1, h, w, ci), (1, 1, 4, 32)),
                tensor((3, 3, co, ci // groups), (1, 1, 32, 1 if groups == ci else 32)),
                tensor((1, h, w, co), (1, 1, 4, 32)), padding=1, groups=groups)
    if "sdpa" in kernels:
        for label, q_len, kv_len, heads, kv_heads, dim, causal in (
            ("sdpa.regular", 128, 128, 4, 4, 64, False),
            ("sdpa.prefill", 1024, 1024, 16, 2, 128, True),
            ("sdpa.decode", 1, 1536, 16, 2, 128, True)):
            tile = (1, 1, 32, 32)
            cases[label] = MESH_KERNEL_SDPA(tensor((1, heads, q_len, dim), tile),
                tensor((1, kv_heads, kv_len, dim), tile), tensor((1, kv_heads, kv_len, dim), tile),
                tensor((1, heads, q_len, dim), tile), is_causal=causal)
    if "reduction" in kernels:
        for label, n_rows, columns in (("reduction.regular", 128, 1024), ("reduction.split", 64, 32768)):
            cases[label] = MESH_KERNEL_REDUCTION(tensor((n_rows, columns), (4, 32)), tensor((n_rows,), (4,)),
                                                 ops_per_input_element=1.0, extra_ops_per_output_element=1.0)
    if "memcopy" in kernels:
        cases["memcopy.regular"] = MESH_KERNEL_MEMCOPY(tensor((512, 512), (32, 32)), tensor((512, 512), (32, 32)))
        cases["memcopy.range"] = MESH_KERNEL_MEMCOPY(tensor((65, 129), (8, 16)), tensor((33, 65), (4, 8)),
            range_aware=True, src_traffic_bytes=15437, dst_traffic_bytes=3771)
        cases["memcopy.gather"] = MESH_KERNEL_MEMCOPY(tensor((128, 128), (16, 16)), tensor((64, 128), (8, 16)),
            metadata_inputs=[tensor((63,), (32,))], gather=True)
    benchmarks = []
    for name, descriptor in cases.items():
        measurements = dict(legacy_compile=[], compact_compile=[], expand=[])
        for repeat in range(repeats):
            gc.collect()
            begin = time.perf_counter()
            original = legacy.compile_kernel_plan(descriptor, target)
            measurements["legacy_compile"].append(time.perf_counter() - begin)
            begin = time.perf_counter()
            plan = compact.compile_kernel_plan(descriptor, target)
            measurements["compact_compile"].append(time.perf_counter() - begin)
            begin = time.perf_counter()
            expanded = tuple(plan.iter_groups())
            measurements["expand"].append(time.perf_counter() - begin)
            assert len(expanded) == len(original.command_groups)
            assert all(group_key(a) == group_key(b) for a, b in zip(expanded, original.command_groups))
            if repeat == 0:
                sizes = dict(legacy_pickle_bytes=len(pickle.dumps(original)), compact_pickle_bytes=len(pickle.dumps(plan)))
                counts = dict(groups=plan.group_count, programs=len(plan.programs), launches=len(plan.launches))
            del original, plan, expanded
        result = dict(case=name, **{key + "_seconds_median": median(values) for key, values in measurements.items()},
                      **sizes, **counts)
        benchmarks.append(result)
        print(result, flush=True)
    return dict(hardware="MEDIUM, 8x8 CCG, LD/ST 128 KiB each", repeats=repeats, max_output_tiles=max_output_tiles,
                simulation_executed=False, model_kernels=rows, benchmarks=benchmarks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--kernels", nargs="+", choices=("elementwise", "linear", "conv2d", "sdpa", "reduction", "memcopy"), default=["elementwise"])
    parser.add_argument("--max-output-tiles", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/compiler_step2_elementwise"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.max_output_tiles is not None and args.max_output_tiles < 1:
        parser.error("--max-output-tiles must be positive")
    result = benchmark(args.repeats, args.models, args.kernels, args.max_output_tiles)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "validation.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
