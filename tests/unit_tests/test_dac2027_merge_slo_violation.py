"""SLO profile merging preserves scenario settings and rebuilds cohort counts."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict, replace
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.dac2027 import merge_slo_violation
from scripts.dac2027.common.registry import SCHEMA_VERSION, WORKLOAD_LABELS, scheduler_variants
from scripts.dac2027.common.reporting import aggregate_slo_profiles, write_csv, write_json
from scripts.dac2027.common.workload import build_periodic_requests, load_workload_config
from scripts.dac2027.visualize_slo_violation import load_slo_results, main as visualize


class MergeSLOTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name)

    def source(self, name, scenarios, schedulers=('virtual', 'respas'), duration=1000, empty=False):
        root = self.cache / name
        root.mkdir()
        variants = scheduler_variants(locality_weight=2, resize_threshold=.1)
        manifest = {'schema_version': SCHEMA_VERSION, 'experiment': 'dac2027_slo_violation',
                    'request_contract': 'periodic_serial_deadline_abort', 'duration_ms': duration,
                    'termination_policy': 'current_command_then_rpc_drain', 'resource_profiling': False,
                    'schedulers': list(schedulers), 'variants': {s: variants[s] for s in schedulers},
                    'settings': {'save_timeseries': False, 'spatial_resize_threshold': .1},
                    'scenarios': {}, 'cases': [], 'status': 'completed'}
        for scenario in scenarios:
            config, path = load_workload_config(scenario)
            config = replace(config, period_ms={kind: duration * 2 if empty else duration / 2 for kind in config.period_ms})
            trace = build_periodic_requests(scenario, config, duration)
            manifest['scenarios'][scenario] = {'config_path': str(path), 'config': asdict(config),
                'metadata': config.metadata(), 'workloads': list(WORKLOAD_LABELS[scenario]), 'requests': trace}
            for scheduler in schedulers:
                directory = root / scenario / scheduler
                directory.mkdir(parents=True)
                metadata = {'schema_version': SCHEMA_VERSION, 'request_contract': manifest['request_contract'],
                    'scenario': scenario, 'scheduler': scheduler, 'duration_ms': duration, 'clock_hz': 1000,
                    'compile_wall_seconds': 1, 'simulation_wall_seconds': 2, 'completion_cycle': duration + 100,
                    'resource_measurement': {'enabled': False}, 'hardware': {'source': name}}
                write_json(directory / 'metadata.json', metadata)
                rows = []
                for request in trace:
                    success = request['request_index'] == 1
                    rows.append({'workload_id': request['workload_id'], 'workload_kind': request['workload_kind'],
                        'status': 'COMPLETED' if success else 'SLO_VIOLATED',
                        'completion_cycle': request['arrival_ms'] + 10 if success else None,
                        'response_ms': 10 if success else None, 'abort_drain_cycles': None if success else 2,
                        'slo_ms': request['slo_ms']})
                write_csv(directory / 'workload_profile.csv', rows, fieldnames=[
                    'workload_id', 'workload_kind', 'status', 'completion_cycle', 'response_ms', 'abort_drain_cycles', 'slo_ms'])
                write_csv(directory / 'kernel_profile.csv', [{'source': name}])
                write_csv(directory / 'scheduler_profile.csv', [{'source': name}])
                (directory / 'run.log').write_text('Completed\n')
                manifest['cases'].append({'case_id': f'{scenario}.{scheduler}', 'scenario': scenario,
                    'scheduler': scheduler, 'directory': f'{scenario}/{scheduler}', 'status': 'completed'})
        aggregate_slo_profiles(root, manifest)
        return root

    def merge(self, **args):
        with redirect_stdout(io.StringIO()):
            return merge_slo_violation.main(args, cache_dir=self.cache)

    def rows(self, path):
        with path.open(newline='') as stream:
            return list(csv.DictReader(stream))

    def test_scenario_copy_reaggregation_different_durations_and_visualization(self):
        adas = self.source('adas_run', ('adas',))
        vr = self.source('vr_run', ('vr',), schedulers=('respas',), duration=500)
        ar = self.source('ar_run', ('ar',), schedulers=('sequential', 'respas'), duration=2000)
        (adas / 'slo_requests.csv').write_text('stale\nignored\n')
        (adas / 'slo_summary.csv').write_text('stale\nignored\n')
        before = {p: p.read_bytes() for p in adas.rglob('*') if p.is_file()}
        output = self.merge(adas=adas.name, vr=str(vr), ar=ar.name, output_dir='combined')
        manifest = json.loads((output / 'manifest.json').read_text())
        self.assertIsNone(manifest['duration_ms'])
        self.assertEqual(manifest['scenario_settings']['vr']['duration_ms'], 500)
        self.assertEqual(manifest['scenario_settings']['ar']['duration_ms'], 2000)
        self.assertEqual(manifest['scenario_settings']['adas']['settings']['spatial_resize_threshold'], .1)
        self.assertEqual(manifest['merge_sources']['adas'], str(adas))
        self.assertEqual(len(self.rows(output / 'slo_requests.csv')), 36)
        summaries = self.rows(output / 'slo_summary.csv')
        self.assertEqual(len(summaries), 23)
        for row in summaries:
            self.assertEqual(float(row['slo_violation_rate']), .5)
            if row['workload_kind'] != '__all__':
                self.assertEqual(float(row['cohort_successes_per_second']), 1000 / manifest['scenario_settings'][row['scenario']]['duration_ms'])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertEqual((output / 'ar/respas/run.log').read_bytes(), (ar / 'ar/respas/run.log').read_bytes())
        self.assertFalse(list(output.glob('**/resources')))
        with redirect_stdout(io.StringIO()):
            paths = visualize({'profile_dir': output})
        self.assertEqual(len(paths), 10)

    def test_partial_remerge_and_auto_names(self):
        source = self.source('profile_0', ('ar', 'vr'))
        manifest = json.loads((source / 'manifest.json').read_text())
        next(case for case in manifest['cases'] if case['case_id'] == 'ar.virtual')['status'] = 'failed'
        write_json(source / 'manifest.json', manifest)
        output = self.merge(ar=source.name, vr=source.name)
        self.assertEqual(output.name, 'profile_1')
        merged = json.loads((output / 'manifest.json').read_text())
        self.assertEqual(merged['status'], 'partial')
        self.assertNotIn(('ar', 'virtual'), load_slo_results(output)[1])
        again = self.merge(ar=output.name)
        self.assertEqual(again.name, 'profile_2')
        self.assertFalse((again / 'vr').exists())
        self.assertEqual(set(load_slo_results(again)[1]), {('ar', 'respas')})

    def test_zero_request_cohort_needs_no_utilization(self):
        source = self.source('empty', ('ar',), empty=True)
        output = self.merge(ar=source.name)
        self.assertEqual(self.rows(output / 'slo_requests.csv'), [])
        summaries = self.rows(output / 'slo_summary.csv')
        self.assertEqual(len(summaries), 12)
        self.assertTrue(all(row['requests'] == '0' and row['violations'] == '0' for row in summaries))
        self.assertTrue(all(value == 0 for tasks in load_slo_results(output)[1].values() for value in tasks.values()))

    def test_unselected_invalid_scenario_is_ignored(self):
        source = self.source('unused', ('adas', 'vr'))
        (source / 'vr/respas/metadata.json').write_text('broken')
        output = self.merge(adas=source.name)
        self.assertFalse((output / 'vr').exists())
        self.assertEqual(len(load_slo_results(output)[1]), 2)

    def test_invalid_sources_do_not_allocate_or_overwrite(self):
        source = self.source('existing', ('vr',))
        before = set(self.cache.iterdir())
        for args, error in (({}, ValueError), ({'ar': source}, ValueError), ({'vr': 'missing'}, FileNotFoundError),
                            ({'vr': source, 'output_dir': source.name}, FileExistsError)):
            with self.subTest(args=args), self.assertRaises(error):
                self.merge(**args)
            self.assertEqual(set(self.cache.iterdir()), before)
        path = source / 'vr/respas/workload_profile.csv'
        saved = path.read_text()
        path.write_text(saved.replace('SLO_VIOLATED', 'RUNNING'))
        with self.assertRaisesRegex(ValueError, 'Nonterminal'):
            self.merge(vr=source)
        self.assertEqual(set(self.cache.iterdir()), before)
        path.write_text(saved)
        manifest = json.loads((source / 'manifest.json').read_text())
        manifest['request_contract'] = 'single_shot_zero_arrival'
        write_json(source / 'manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'periodic SLO'):
            self.merge(vr=source)

    def test_copy_failure_and_nested_output_cleanup(self):
        source = self.source('source', ('vr',))
        before = set(self.cache.iterdir())
        with patch.object(merge_slo_violation.shutil, 'copytree', side_effect=OSError('copy failed')):
            with self.assertRaisesRegex(OSError, 'copy failed'):
                self.merge(vr=source)
        self.assertEqual(set(self.cache.iterdir()), before)
        with self.assertRaisesRegex(ValueError, 'inside a source'):
            merge_slo_violation.main({'vr': source, 'output_dir': 'nested'}, cache_dir=source / 'vr')
        self.assertFalse((source / 'vr/nested').exists())

    def test_cli_aliases(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            merge_slo_violation.parse_arguments([])
        args = merge_slo_violation.parse_arguments(['--adas-profile', 'slo_a', '--vr', '/tmp/slo_v', '-o', 'merged'])
        self.assertEqual(args['adas'], Path('slo_a'))
        self.assertEqual(args['vr'], Path('/tmp/slo_v'))


if __name__ == '__main__':
    unittest.main()
