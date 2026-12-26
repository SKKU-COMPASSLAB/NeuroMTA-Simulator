"""Periodic trace contracts and isolated SLO profiling across all variants."""
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import csv
import io
import json
import unittest

from scripts.dac2027.common import experiment
from scripts.dac2027.common.cli import parse_slo_arguments, slo_options
from scripts.dac2027.common.execution import run_parallel_tasks
from scripts.dac2027.common.workload import build_periodic_requests, get_workload, load_workload_config
from scripts.dac2027.common.visualization import load_profile_results
from tests.unit_tests.test_dac2027_experiments import _small_builder, _smoke_worker


class DACSLOTest(unittest.TestCase):
    def test_slo_simulation_never_attaches_resource_profiler(self):
        config = load_workload_config('adas')[0]
        config = replace(config, period_ms={kind: .001 for kind in config.period_ms})
        options = parse_slo_arguments(['--duration-ms', '.003', '--disable-scenario', 'vr', 'ar', '--save-timeseries'])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            task = experiment.build_profile_tasks(options, {'adas': {'config_path': 'unused', 'config': asdict(config)}}, root)[0]
            task.update(duration_ms=.003, experiment='dac2027_slo_violation')
            with patch('neuromta.component.profiler.ResourceProfiler', side_effect=AssertionError('Resource hooks must stay disabled')) as collector, \
                 patch('scripts.dac2027.common.profiling.save_request_profiles', side_effect=AssertionError('No utilization export')), \
                 patch.object(get_workload('adas'), 'create_workload_builder', return_value=_small_builder), \
                 redirect_stdout(io.StringIO()):
                metadata = experiment._simulate_case(task, root)
            collector.assert_not_called()
            self.assertEqual(metadata['resource_measurement'], {'enabled': False})
            self.assertFalse((root / 'resources').exists())
            self.assertFalse((root / 'request_utilization.csv').exists())
            self.assertTrue((root / 'slo_summary.csv').is_file())

    def test_model_parameters_are_shared_but_request_stats_are_independent(self):
        import torch
        from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
        from neuromta.system.software.api import MeshDeviceRuntimeContext
        from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
        from neuromta.system.software.utils.descriptor import MeshTensorType
        from scripts.dac2027.common.workload import get_workload
        config = replace(load_workload_config('adas')[0], driver_image_size=32, driver_width=.25)
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = SequentialRuntime(device)
        builder = get_workload('adas').create_workload_builder(config)
        with MeshDeviceRuntimeContext(device, (32, 32), torch.bfloat16, runtime) as context:
            for index in range(2):
                with context.new_compiler_context(SequentialCompiler(), workload_id=f'r{index}', slo_cycles=100_000):
                    builder('driver.monitor', config)
        first, second = (state.compiled_workload for state in runtime.workloads)
        weights = lambda workload: {stats.tensor_desc.storage_id: stats for stats in workload.tensor_stats_map.values()
                                    if stats.tensor_desc.tensor_type == MeshTensorType.WEIGHT}
        left, right = weights(first), weights(second)
        self.assertTrue(left)
        self.assertEqual(set(left), set(right))
        self.assertTrue(all(left[key] is not right[key] for key in left))
        runtime.warmup('r0')
        resident = len(runtime._resident_weight_placements)
        runtime.warmup('r1')
        self.assertEqual(len(runtime._resident_weight_placements), resident)

    def test_floor_counts_independent_slo_and_serial_dependencies(self):
        config = load_workload_config('adas')[0]
        config = replace(config, period_ms={'object.det': 33., 'road.seg': 30., 'driver.monitor': 50.},
                         slo_ms={'object.det': 50., 'road.seg': 60., 'driver.monitor': 75.})
        rows = build_periodic_requests('adas', config, 100.)
        by_kind = {kind: [r for r in rows if r['workload_kind'] == kind] for kind in config.period_ms}
        self.assertEqual([len(by_kind[k]) for k in config.period_ms], [3, 3, 2])
        self.assertEqual([r['arrival_ms'] for r in by_kind['object.det']], [0, 33, 66])
        self.assertEqual(by_kind['object.det'][1]['dependent_workload_ids'], ('object.det.0',))
        self.assertEqual(by_kind['object.det'][1]['arrival_ms'] + by_kind['object.det'][1]['slo_ms'], 83)
        self.assertEqual(build_periodic_requests('adas', config, 1.), [])
        with self.assertRaises(ValueError):
            build_periodic_requests('adas', replace(config, period_ms=None), 100)
        for value in (True, 0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                slo_options({'duration_ms': value})
        self.assertEqual(parse_slo_arguments(['--duration-ms', '100'])['prefetch_cache_reserve_ratio'], .25)

    def test_real_spawned_slo_matrix_and_empty_cohort(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {}
            for scenario in ('adas', 'vr', 'ar'):
                config = load_workload_config(scenario)[0]
                config = replace(config, period_ms={kind: .001 for kind in config.period_ms},
                                 slo_ms={kind: .00001 for kind in config.slo_ms})
                paths[scenario] = root / f'{scenario}.json'
                paths[scenario].write_text(json.dumps(asdict(config)))
            def launch(worker, tasks, *, max_parallel, on_event):
                run_parallel_tasks(_smoke_worker, tasks, max_parallel=2, on_event=on_event)
            with patch.object(experiment, 'run_parallel_tasks', side_effect=launch), redirect_stdout(io.StringIO()):
                output = experiment.run_slo_profile({'duration_ms': .003, 'save_timeseries': True,
                    **{f'workload_{name}_config': path for name, path in paths.items()}}, cache_dir=root)
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest['request_contract'], 'periodic_serial_deadline_abort')
            self.assertEqual(manifest['status'], 'completed')
            self.assertFalse(manifest['resource_profiling'])
            self.assertFalse(manifest['settings']['save_timeseries'])
            for case in manifest['cases']:
                directory = output / case['directory']
                metadata = json.loads((directory / 'metadata.json').read_text())
                self.assertEqual(metadata['resource_measurement'], {'enabled': False})
                self.assertFalse((directory / 'resources').exists())
                self.assertFalse((directory / 'request_utilization.csv').exists())
                for name in ('workload_profile.csv', 'kernel_profile.csv', 'scheduler_profile.csv', 'slo_summary.csv'):
                    self.assertTrue((directory / name).is_file())
            self.assertEqual(len(manifest['scenarios']['adas']['requests']), 9)
            with (output / 'slo_requests.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 210)
            self.assertTrue(all(row['status'] == 'SLO_VIOLATED' and not row['response_ms'] for row in rows))
            with (output / 'slo_summary.csv').open() as stream:
                summaries = list(csv.DictReader(stream))
            self.assertEqual(len(summaries), 91)
            self.assertTrue(all(float(row['slo_violation_rate']) == 1 for row in summaries))
            with self.assertRaises(ValueError):
                load_profile_results(output)
            with patch.object(experiment, 'run_parallel_tasks', side_effect=launch), redirect_stdout(io.StringIO()):
                empty = experiment.run_slo_profile({'duration_ms': .0001, 'disable_scenario': ['vr', 'ar'],
                    'disable_scheduler': ['preemptive','virtual','spatial','spatial_resizing','spatial_pressure','respas'],
                    'workload_adas_config': paths['adas']}, cache_dir=root)
            metadata = json.loads((empty / 'adas/sequential/metadata.json').read_text())
            self.assertEqual(metadata['submitted_workloads'], 0)
            self.assertIsNone(metadata['slo_violation_rate'])


if __name__ == '__main__':
    unittest.main()
