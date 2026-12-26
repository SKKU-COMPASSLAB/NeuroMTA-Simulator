import argparse
import csv
import itertools
import json
import multiprocessing
import os
import time
from contextlib import nullcontext
from typing import Callable

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator

from common import (
    WORKLOADS,
    create_device,
    execute_workloads_with_sequential,
    execute_workloads_with_virtual,
    execute_workloads_with_preemptive,
    execute_workloads_with_spatial,
    KernelExecutionProfile,
)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(SCRIPT_DIR, ".cache")
TARGETS: dict[str, Callable[[MeshAccelerator, str, str], tuple[tuple[KernelExecutionProfile, ...], int, float]]] = {
    "sequential": execute_workloads_with_sequential,
    "virtual": execute_workloads_with_virtual,
    "preemptive": execute_workloads_with_preemptive,
    "spatial": execute_workloads_with_spatial,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workloads", nargs="+", choices=tuple(WORKLOADS), default=tuple(WORKLOADS))
    parser.add_argument("--spatial-workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="Number of independent spatial workload pairs to run in parallel.")
    args = parser.parse_args(argv)
    if args.spatial_workers < 1:
        parser.error("--spatial-workers must be positive")
    return args


def _run_pair(task):
    """Execute one independent pair; return only serializable result data."""
    target_name, workload_id_1, workload_id_2 = task
    device = create_device()
    decisions = []
    if target_name == "spatial":
        profiles, elapsed_cycles, _ = TARGETS[target_name](
            device, workload_id_1, workload_id_2,
            decision_hook=decisions.append)
    else:
        profiles, elapsed_cycles, _ = TARGETS[target_name](device, workload_id_1, workload_id_2)
    return profiles, elapsed_cycles, decisions


def run_with_collocation(path: str, target_name: str, workload_names: tuple[str, ...],
                         spatial_workers: int = 1) -> float:
    """Run every ordered pair and write each completed result in input order."""
    pairs = tuple(itertools.product(workload_names, repeat=2))
    wall_start = time.perf_counter()
    decision_path = os.path.join(CACHE_DIR, "spatial_scheduling_decisions.csv")
    decision_file_context = open(decision_path, "w", newline="") if target_name == "spatial" else nullcontext()
    with open(path, "w", newline="") as file, decision_file_context as decision_file:
        writer = csv.writer(file)
        writer.writerow(("workload1", "workload2", "core_count1", "core_count2", "execution_cycles1", "execution_cycles2", "collocation_cycles"))
        file.flush()
        decision_writer = csv.writer(decision_file) if decision_file is not None else None
        if decision_writer is not None:
            decision_writer.writerow(("workload1", "workload2", "decision_index", "decision_cycle", "scheduler", "kernel_ids", "core_meshes", "memory_banks"))
            decision_file.flush()

        tasks = ((target_name, *pair) for pair in pairs)
        if target_name == "spatial" and spatial_workers > 1:
            pool = multiprocessing.Pool(processes=min(spatial_workers, len(pairs)))
            results = pool.imap(_run_pair, tasks)
        else:
            pool = None
            results = map(_run_pair, tasks)
        try:
            for index, ((workload_id_1, workload_id_2), result) in enumerate(zip(pairs, results), start=1):
                profiles, elapsed_cycles, decisions = result
                lhs_profile, rhs_profile = profiles
                writer.writerow((workload_id_1, workload_id_2, lhs_profile.core_count, rhs_profile.core_count, lhs_profile.execution_cycles, rhs_profile.execution_cycles, elapsed_cycles))
                file.flush()
                if decision_writer is not None:
                    for decision_index, record in enumerate(decisions):
                        decision_writer.writerow((
                            workload_id_1, workload_id_2, decision_index,
                            record["cycle"], record["scheduler"],
                            json.dumps(record["kernels"]),
                            json.dumps([mesh.tolist() for mesh in record["core_meshes"]]),
                            json.dumps(record["memory_banks"]),
                        ))
                    decision_file.flush()
                if target_name == "spatial":
                    print(f"spatial {index}/{len(pairs)}: {workload_id_1} x {workload_id_2} complete", flush=True)
        except BaseException:
            if pool is not None:
                pool.terminate()
            raise
        else:
            if pool is not None:
                pool.close()
        finally:
            if pool is not None:
                pool.join()

    print(f"Generated collocation results for {target_name} at {path}", flush=True)
    if target_name == "spatial":
        print(f"Generated spatial scheduling decisions at {decision_path}", flush=True)
    return time.perf_counter() - wall_start


def main(argv=None):
    args = parse_args(argv)
    
    workload_names = tuple(args.workloads)
    result_file_path_fmt = os.path.join(CACHE_DIR, "collocation_{target}.csv")
    
    os.makedirs(CACHE_DIR, exist_ok=True)

    total_start = time.perf_counter()
    
    processes = {
        target_name: multiprocessing.Process(target=run_with_collocation, args=(result_file_path_fmt.format(target=target_name), target_name, workload_names, args.spatial_workers), name=f"run_{target_name}")
        for target_name in TARGETS
    }
    for process in processes.values():
        process.start()
    for process in processes.values():
        process.join()

    failures = tuple(f"{target_name} (exitcode={process.exitcode})" for target_name, process in processes.items() if process.exitcode != 0)
    if failures:
        raise RuntimeError(f"Experiments failed: {', '.join(failures)}")

    print(f"Completed {len(TARGETS) * len(workload_names) ** 2} runs in {time.perf_counter() - total_start:.6f} s")


if __name__ == "__main__":
    main()
