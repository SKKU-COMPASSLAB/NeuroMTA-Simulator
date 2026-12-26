"""Copy selected scenario results into a self-contained, reaggregated profile."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dac2027.common.cli import CACHE_DIR
from scripts.dac2027.common.experiment import allocate_profile_directory
from scripts.dac2027.common.registry import SCENARIOS, VARIANTS
from scripts.dac2027.common.reporting import aggregate_profiles
from scripts.dac2027.common.visualization import load_profile_results, load_resource_results


def parse_arguments(argv=None):
    """Choose one source profile per scenario and a fresh cache output name."""
    parser = argparse.ArgumentParser(description=__doc__)
    for scenario in SCENARIOS:
        parser.add_argument(f"--{scenario}", f"--{scenario}-profile", type=Path,
                            help=f"Source profile directory or cache profile name for {scenario.upper()}.")
    parser.add_argument("-o", "--output-dir", help="New directory name below .cache (default: profile_[index]).")
    args = vars(parser.parse_args(argv))
    if not any(args[name] is not None for name in SCENARIOS):
        parser.error("Specify at least one of --adas, --vr or --ar.")
    return args


def _resolve_source(value, cache_dir):
    """Use an existing directory first, then resolve its name in the cache."""
    source = Path(value).expanduser()
    if source.is_dir():
        return source.resolve()
    cached = Path(cache_dir) / source.name
    if cached.is_dir():
        return cached.resolve()
    raise FileNotFoundError(f"Profile directory not found: {source} or {cached}.")


def main(args=None, *, cache_dir=CACHE_DIR):
    """Copy scenario trees, preserve source settings, and regenerate summaries.

    Sources are read-only. Incomplete case statuses remain recorded, and only
    completed cases contribute to summary CSVs and figures. Failed copies or
    validation remove only the new directory allocated by this invocation.
    """
    args = parse_arguments() if args is None else args
    selected = {name: args[name] for name in SCENARIOS if args.get(name) is not None}
    if not selected:
        raise ValueError("Specify at least one scenario source.")
    sources, scenarios, profiles, cases = {}, {}, {}, []
    profile_fields = ("compiler_mesh_policy", "spatial_resize_policy", "spatial_admission_policy",
                      "spatial_placement_policy", "settings", "schedulers", "variants")
    started = time.perf_counter()
    for scenario, value in selected.items():
        source = _resolve_source(value, cache_dir)
        manifest = json.loads((source / "manifest.json").read_text())
        if scenario not in manifest["scenarios"]:
            raise ValueError(f"Scenario {scenario} is not present in {source}.")
        settings = manifest.get("scenario_settings", {}).get(scenario, manifest)
        # Validate only the selected scenario; unrelated source cases are unused.
        view = {**deepcopy(settings), "schema_version": manifest["schema_version"],
                "request_contract": manifest["request_contract"],
                "scenarios": {scenario: deepcopy(manifest["scenarios"][scenario])},
                "cases": [deepcopy(case) for case in manifest["cases"] if case["scenario"] == scenario]}
        view.pop("scenario_settings", None)
        root, _, results = load_profile_results(source, manifest=view)
        if not results:
            raise ValueError(f"Scenario {scenario} has no completed cases in {source}.")
        load_resource_results(root, results)
        sources[scenario] = source
        scenarios[scenario] = view["scenarios"][scenario]
        profiles[scenario] = {key: deepcopy(view[key]) for key in profile_fields if key in view}
        cases.extend(view["cases"])

    merged = {"schema_version": view["schema_version"], "request_contract": view["request_contract"],
              "scenarios": scenarios, "scenario_settings": profiles,
              "schedulers": [name for name in VARIANTS if any(name in p["schedulers"] for p in profiles.values())],
              "cases": cases, "merge_sources": {name: str(path) for name, path in sources.items()},
              "status": "completed" if all(case["status"] == "completed" for case in cases) else "partial"}
    output_dir = allocate_profile_directory(args.get("output_dir"), cache_dir=cache_dir)
    try:
        if any(output_dir.is_relative_to((source / scenario).resolve()) for scenario, source in sources.items()):
            raise ValueError("Merged output cannot be inside a source scenario directory.")
        for scenario, source in sources.items():
            print(f"Copying {scenario.upper()} from {source}", flush=True)
            shutil.copytree(source / scenario, output_dir / scenario)
        # Root-level source summaries may contain other scenarios or stale rows.
        merged["merge_wall_seconds"] = time.perf_counter() - started
        aggregate_profiles(output_dir, merged)
        root, _, results = load_profile_results(output_dir)
        load_resource_results(root, results)
    except BaseException:
        shutil.rmtree(output_dir)
        raise
    print(f"Merged {len(sources)} scenarios and {len(results)} completed cases into {output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    main(parse_arguments())
