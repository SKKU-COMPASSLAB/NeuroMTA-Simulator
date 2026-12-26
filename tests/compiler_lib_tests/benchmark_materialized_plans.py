"""Compare compiler and physical materialization CPU costs without simulation."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median

import torch

from scripts.experiments.analyze_compiler_patterns import synthetic_cases
from materialized_plan_validation import compare_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cases", nargs="+", default=("linear.qwen_decode", "sdpa.qwen_decode_1536"))
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/compiler_step4"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(1)
    descriptors = synthetic_cases()
    unknown = set(args.cases) - descriptors.keys()
    if unknown:
        parser.error(f"Unknown cases: {sorted(unknown)}")
    phases = ("compile_seconds", "placement_seconds", "build_seconds", "host_job_seconds")
    rows = {}
    for name in args.cases:
        samples = []
        for repeat in range(args.repeats):
            gc.collect()
            print(f"{name}: {repeat + 1}/{args.repeats}", flush=True)
            samples.append(compare_case(lambda: descriptors[name], hardware="medium", shape=(2, 2), simulate=False))
        rows[name] = dict(repeats=args.repeats, samples=samples,
            medians={backend: {phase: median(row[backend][phase] for row in samples) for phase in phases}
                     for backend in ("legacy", "compact")})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "cpu_medians.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps({name: row["medians"] for name, row in rows.items()}, indent=2))


if __name__ == "__main__":
    main()
