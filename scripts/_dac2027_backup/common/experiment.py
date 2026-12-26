"""Build and profile the single-shot scenario x scheduler matrix."""

from dataclasses import asdict
from pathlib import Path
import time

from .cli import CACHE_DIR, MAX_PARALLEL_DEFAULT, profile_options
from .execution import run_logged_task, run_parallel_tasks
from .registry import (SCHEMA_VERSION, WORKLOAD_LABELS, COMPILER_MESH_POLICY,
                       SPATIAL_RESIZE_POLICY, SPATIAL_ADMISSION_POLICY,
                       SPATIAL_PLACEMENT_POLICY, scheduler_variants)
from .reporting import aggregate_profiles, write_json


def allocate_profile_directory(name=None, *, cache_dir=CACHE_DIR):
    """Reserve an unused directory atomically, independently of the caller's cwd."""
    profile_options({"output_dir": name})
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if name is not None:
        result = cache_dir / name
        result.mkdir(exist_ok=False)
        return result.resolve()
    index = 0
    while True:
        result = cache_dir / f"profile_{index}"
        try:
            result.mkdir(exist_ok=False)
            return result.resolve()
        except FileExistsError:
            index += 1


def build_profile_tasks(options, scenarios, output_dir):
    """Produce one isolated child task per selected combination, using snapshots."""
    variants = scheduler_variants(options["spatial_locality_weight"], options["spatial_resize_threshold"])
    return [{"name": f"{scenario}.{scheduler}", "experiment": "dac2027_single_shot",
             "scenario": scenario, "scheduler": scheduler, "workload": scenario,
             "output_dir": str(output_dir / scenario / scheduler),
             "variant": dict(variants[scheduler]),
             "workload_config_path": snapshot["config_path"], "workload_config": snapshot["config"],
             **{key: options[key] for key in ("save_timeseries", "window_cycles", "starvation_cycles", "candidate_window")},
             "progress_interval": 100}
            for scenario, snapshot in scenarios.items() for scheduler in options["schedulers"]]


def _simulate_case(task, output_dir):
    """Construct the real scenario and runtime only in its child process."""
    from .workload import config_from_dict, get_workload
    from .simulation import simulate_workloads

    workload = get_workload(task["scenario"])
    config = config_from_dict(task["scenario"], task["workload_config"])
    requests = workload.build_requests(config)
    if len(requests) != len(workload.WORKLOADS) or len({r["workload_kind"] for r in requests}) != len(requests) or any(r["arrival_ms"] != 0 for r in requests):
        raise ValueError("Each scenario workload must be submitted exactly once at timestamp zero.")
    builder = workload.create_workload_builder(config) if hasattr(workload, "create_workload_builder") else workload.build_workload
    settings = task["variant"]
    spatial = None if settings["runtime_scheduler"] != "spatial" else {
        "resize_for_ready_kernels": settings["resize_for_ready_kernels"], "noc_weight": settings["noc_weight"],
        "resize_threshold": settings["resize_threshold"], "locality_weight": settings["locality_weight"]}
    return simulate_workloads(task, output_dir, experiment=task["experiment"], config=config,
        requests=[(r["workload_id"], r["workload_kind"]) for r in requests], build_workload=builder,
        arrivals_ms={r["workload_id"]: 0. for r in requests},
        slo_ms=None if config.slo_ms is None else {r["workload_id"]: r["slo_ms"] for r in requests},
        domain_size_ratio=config.domain_size_ratio, domain_ids=getattr(workload, "DOMAIN_IDS", workload.WORKLOADS),
        workload_domains={r["workload_id"]: r["domain_index"] for r in requests},
        profile_requests=True, runtime_scheduler=settings["runtime_scheduler"], spatial_options=spatial)


def _run_case(task):
    return run_logged_task(task, _simulate_case)


def run_profile(args=None, *, cache_dir=CACHE_DIR):
    """Run the selected matrix; retain completed cases even if another child fails."""
    from .workload import get_workload, load_workload_config

    options = profile_options(args)
    scenarios = {}
    for name in options["scenarios"]:
        config, path = load_workload_config(name, options[f"workload_{name}_config"])
        module = get_workload(name)
        scenarios[name] = {"config_path": str(path), "config": asdict(config), "metadata": config.metadata(),
                           "workloads": list(module.WORKLOADS), "labels": WORKLOAD_LABELS[name],
                           "domain_ids": list(getattr(module, "DOMAIN_IDS", module.WORKLOADS)),
                           "requests": module.build_requests(config)}
    # All enabled configurations are validated before reserving an output name.
    output_dir = allocate_profile_directory(options["output_dir"], cache_dir=cache_dir)
    tasks = build_profile_tasks(options, scenarios, output_dir)
    variants = scheduler_variants(options["spatial_locality_weight"], options["spatial_resize_threshold"])
    limit = 1 if options["no_parallel"] else None if options["no_process_limit"] else options["max_parallel"] or MAX_PARALLEL_DEFAULT
    manifest = {"schema_version": SCHEMA_VERSION, "request_contract": "single_shot_zero_arrival",
                "compiler_mesh_policy": COMPILER_MESH_POLICY, "spatial_resize_policy": SPATIAL_RESIZE_POLICY,
                "spatial_admission_policy": SPATIAL_ADMISSION_POLICY,
                "spatial_placement_policy": SPATIAL_PLACEMENT_POLICY,
                "scenarios": scenarios, "schedulers": list(options["schedulers"]),
                "variants": {name: variants[name] for name in options["schedulers"]},
                "settings": {key: options[key] for key in ("save_timeseries", "window_cycles", "starvation_cycles", "candidate_window", "spatial_locality_weight", "spatial_resize_threshold")},
                "process_limit": limit, "actual_parallelism": min(limit or len(tasks), len(tasks)),
                "status": "running", "cases": [
                    {"case_id": task["name"], "scenario": task["scenario"], "scheduler": task["scheduler"],
                     "directory": f"{task['scenario']}/{task['scheduler']}", "status": "pending"} for task in tasks]}
    cases = {case["case_id"]: case for case in manifest["cases"]}
    write_json(output_dir / "manifest.json", manifest)
    started = time.perf_counter()

    def case_event(task, status, pid, exitcode):
        cases[task["name"]].update(status=status, pid=pid, exitcode=exitcode)
        write_json(output_dir / "manifest.json", manifest)

    print(f"Running {len(tasks)} simulations with up to {manifest['actual_parallelism']} processes. Output: {output_dir}", flush=True)
    try:
        run_parallel_tasks(_run_case, tasks, max_parallel=limit, on_event=case_event)
        if any(case["status"] != "completed" for case in manifest["cases"]):
            raise RuntimeError("The profile matrix contains incomplete cases.")
        manifest["status"] = "completed"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["wall_seconds"] = time.perf_counter() - started
        write_json(output_dir / "manifest.json", manifest)
        aggregate_profiles(output_dir, manifest)
    return output_dir
