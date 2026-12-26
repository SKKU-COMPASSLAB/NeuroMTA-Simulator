"""Merge selected periodic SLO scenario results and rebuild request summaries."""

from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dac2027.common.cli import CACHE_DIR
from scripts.dac2027.common.experiment import allocate_profile_directory
from scripts.dac2027.common.registry import SCENARIOS, SCHEMA_VERSION, VARIANTS, WORKLOAD_LABELS
from scripts.dac2027.common.reporting import aggregate_slo_profiles
from scripts.dac2027.merge_profile import parse_arguments, _resolve_source


def _validate_scenario(source, manifest, scenario, settings):
    """Validate selected case files, including zero-request cohorts, before copying."""
    snapshot = manifest['scenarios'][scenario]
    if set(snapshot['workloads']) != set(WORKLOAD_LABELS[scenario]):
        raise ValueError(f"Invalid workload kinds for {scenario} in {source}.")
    duration = settings.get('duration_ms')
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid duration_ms for {scenario} in {source}.")
    schedulers = settings['schedulers']
    if not schedulers or len(set(schedulers)) != len(schedulers) or set(schedulers) - set(VARIANTS):
        raise ValueError(f"Invalid scheduler selection for {scenario} in {source}.")
    expected = {row['workload_id']: row['workload_kind'] for row in snapshot['requests']}
    if len(expected) != len(snapshot['requests']) or set(expected.values()) - set(snapshot['workloads']):
        raise ValueError(f"Invalid request trace for {scenario} in {source}.")
    cases = [deepcopy(case) for case in manifest['cases'] if case['scenario'] == scenario]
    seen, completed = set(), 0
    for case in cases:
        scheduler = case['scheduler']
        if scheduler not in schedulers or scheduler in seen or case['directory'] != f'{scenario}/{scheduler}':
            raise ValueError(f"Invalid or duplicate case for {scenario} in {source}.")
        seen.add(scheduler)
        if case['status'] != 'completed':
            continue
        directory = source / case['directory']
        for filename in ('metadata.json', 'workload_profile.csv', 'kernel_profile.csv', 'scheduler_profile.csv'):
            if not (directory / filename).is_file():
                raise FileNotFoundError(f"Missing completed-case file: {directory / filename}.")
        metadata = json.loads((directory / 'metadata.json').read_text())
        if (metadata['scenario'] != scenario or metadata['scheduler'] != scheduler
                or metadata.get('request_contract') != 'periodic_serial_deadline_abort'
                or metadata.get('duration_ms') != duration):
            raise ValueError(f"Case metadata does not match the manifest: {directory}.")
        for field in ('clock_hz', 'compile_wall_seconds', 'simulation_wall_seconds', 'completion_cycle'):
            value = metadata[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (field == 'clock_hz' and value == 0):
                raise ValueError(f"Invalid {field} in {directory / 'metadata.json'}.")
        with (directory / 'workload_profile.csv').open(newline='') as stream:
            reader = csv.DictReader(stream)
            required = {'workload_id', 'workload_kind', 'status', 'completion_cycle', 'response_ms', 'abort_drain_cycles'}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"Missing SLO request fields in {directory / 'workload_profile.csv'}.")
            rows = list(reader)
        actual = {row['workload_id']: row['workload_kind'] for row in rows}
        if len(actual) != len(rows) or actual != expected:
            raise ValueError(f"Request records do not match the manifest: {directory}.")
        for row in rows:
            if row['status'] not in ('COMPLETED', 'SLO_VIOLATED', 'DEPENDENCY_FAILED'):
                raise ValueError(f"Nonterminal or unknown request status in {directory}.")
            fields = ('completion_cycle', 'response_ms') if row['status'] == 'COMPLETED' else ()
            if row['abort_drain_cycles'] != '':
                fields += ('abort_drain_cycles',)
            for field in fields:
                value = float(row[field])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {field} in {directory / 'workload_profile.csv'}.")
        completed += 1
    if seen != set(schedulers):
        raise ValueError(f"Incomplete case list for {scenario} in {source}.")
    if not completed:
        raise ValueError(f"Scenario {scenario} has no completed cases in {source}.")
    return cases


def main(args=None, *, cache_dir=CACHE_DIR):
    """Copy scenario trees without changing sources or requiring utilization files."""
    args = parse_arguments() if args is None else args
    selected = {name: args[name] for name in SCENARIOS if args.get(name) is not None}
    if not selected:
        raise ValueError('Specify at least one scenario source.')
    started = time.perf_counter()
    sources, scenarios, profiles, cases = {}, {}, {}, []
    fields = ('compiler_mesh_policy', 'spatial_resize_policy', 'spatial_admission_policy',
              'spatial_placement_policy', 'settings', 'schedulers', 'variants',
              'duration_ms', 'termination_policy', 'resource_profiling')
    for scenario, value in selected.items():
        source = _resolve_source(value, cache_dir)
        manifest = json.loads((source / 'manifest.json').read_text())
        if manifest.get('schema_version') != SCHEMA_VERSION or manifest.get('request_contract') != 'periodic_serial_deadline_abort':
            raise ValueError(f'A supported periodic SLO profile is required: {source}.')
        if scenario not in manifest['scenarios']:
            raise ValueError(f'Scenario {scenario} is not present in {source}.')
        settings = manifest.get('scenario_settings', {}).get(scenario, manifest)
        cases.extend(_validate_scenario(source, manifest, scenario, settings))
        sources[scenario] = source
        scenarios[scenario] = deepcopy(manifest['scenarios'][scenario])
        profiles[scenario] = {key: deepcopy(settings[key]) for key in fields if key in settings}

    durations = {profile['duration_ms'] for profile in profiles.values()}
    merged = {'schema_version': SCHEMA_VERSION, 'experiment': 'dac2027_slo_violation',
              'request_contract': 'periodic_serial_deadline_abort',
              'duration_ms': next(iter(durations)) if len(durations) == 1 else None,
              'scenarios': scenarios, 'scenario_settings': profiles,
              'schedulers': [name for name in VARIANTS if any(name in profile['schedulers'] for profile in profiles.values())],
              'cases': cases, 'merge_sources': {name: str(path) for name, path in sources.items()},
              'status': 'completed' if all(case['status'] == 'completed' for case in cases) else 'partial'}
    output = allocate_profile_directory(args.get('output_dir'), cache_dir=cache_dir)
    try:
        if any(output.is_relative_to((source / scenario).resolve()) for scenario, source in sources.items()):
            raise ValueError('Merged output cannot be inside a source scenario directory.')
        for scenario, source in sources.items():
            print(f'Copying {scenario.upper()} from {source}', flush=True)
            shutil.copytree(source / scenario, output / scenario)
        # Rebuild both root CSVs and case summaries from the copied request records.
        merged['merge_wall_seconds'] = time.perf_counter() - started
        aggregate_slo_profiles(output, merged)
    except BaseException:
        shutil.rmtree(output)
        raise
    print(f'Merged {len(sources)} scenarios into {output}', flush=True)
    return output


if __name__ == '__main__':
    main(parse_arguments())
