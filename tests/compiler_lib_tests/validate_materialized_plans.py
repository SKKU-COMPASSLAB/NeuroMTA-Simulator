"""STEP 3 validation through the production materializer and simulator.

Probe and synthetic suites execute HostJobs. --models additionally compares
every distinct CNN kernel after physical binding/materialization, without
executing the complete application graph. --memory records separate Python
allocation peaks; its wall times include tracemalloc overhead.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from scripts.experiments.analyze_compiler_patterns import model_graph, structural_key, synthetic_cases
from scripts.experiments.common.device_setup import create_device, DeviceConfigType
from materialized_plan_validation import cases, compare_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("probes", "synthetic", "memory", "all"), default="all")
    parser.add_argument("--hardware", choices=("small", "medium"), default="medium")
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--simulate-large-prefill", action="store_true",
                        help="Also execute full-size Qwen prefill cases; physical kernels are always compared.")
    parser.add_argument("--ccg-ops-per-second", type=int, default=4_000_000_000_000)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/compiler_step3"))
    args = parser.parse_args()
    if args.ccg_ops_per_second <= 0:
        parser.error("--ccg-ops-per-second must be positive")
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "validation.json").unlink(missing_ok=True)
    rows = []
    with (args.output_dir / "checked.jsonl").open("w") as stream:

        def check(suite, name, factory, **options):
            print(f"Compare {suite}/{name}: {options}", flush=True)
            result = compare_case(factory, hardware=args.hardware, ops_per_second=args.ccg_ops_per_second, verbose=True, **options)
            row = dict(suite=suite, name=name, **result)
            rows.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            return result

        if args.suite in ("probes", "all"):
            for name, factory in cases().items():
                for prefetch in (False, True):
                    check("probes", name, factory, prefetch=prefetch)
            for name in ("linear", "reduction"):
                for shape, anchor in (((1, 1), (1, 1)), ((2, 2), (1, 0)), ((4, 2), (0, 0))):
                    check("folding", name, cases()[name], shape=shape, anchor=anchor, buffers=(64, 128))
            # MEDIUM makes Groups small enough for reusable tiles to span stages.
            if args.hardware == "medium":
                result = check("multistage", "linear.prefetch", cases()["linear.prefetch"], cache_bytes=256)
                assert result["compact"]["prefetch_stages"] > 1
        synthetic = synthetic_cases()
        if args.suite in ("synthetic", "all"):
            for name, descriptor in synthetic.items():
                simulate = args.simulate_large_prefill or ".qwen_prefill" not in name
                check("synthetic", name, lambda desc=descriptor: desc, shape=(2, 2), simulate=simulate)
        if args.models:
            device = create_device(DeviceConfigType(args.hardware)).initialize()
            checked = {}
            for kind in ("camera.det", "lane.seg", "driver.monitor"):
                graph = model_graph(kind, device)
                for name, stats in graph.kernel_stats_map.items():
                    descriptor = stats.kernel_desc
                    key = structural_key(descriptor)
                    if key not in checked:
                        checked[key] = check(kind, name, lambda desc=descriptor: desc, shape=(2, 2), simulate=False)
                    else:
                        row = dict(suite=kind, name=name, comparison_reused=True, **checked[key])
                        rows.append(row)
                        stream.write(json.dumps(row) + "\n")
                        stream.flush()
                del graph
        if args.memory or args.suite == "memory":
            for name in ("linear.qwen_decode", "sdpa.qwen_decode_1536"):
                check("memory", name, lambda desc=synthetic[name]: desc, shape=(2, 2), simulate=False, profile_memory=True)
    result = dict(complete=True, hardware=args.hardware, pairs=len(rows),
        simulated_pairs=sum(row["compact"]["execution"] is not None for row in rows), kernels=rows,
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path("srcs/neuromta/system/software/utils/compiler_lib.py"),
            Path("srcs/neuromta/system/software/utils/compiler.py"),
            Path("srcs/neuromta/system/software/utils/runtime_utils.py"),
            Path("tests/compiler_lib_tests/legacy_compiler_reference.py"))})
    (args.output_dir / "validation.json").write_text(json.dumps(result, indent=2))
    print(f"Matched {result['pairs']} materialized pairs; simulated {result['simulated_pairs']} pairs.", flush=True)


if __name__ == "__main__":
    main()
