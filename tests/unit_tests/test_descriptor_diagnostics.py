"""Diagnostic sidecars must not influence mapping, binding, or execution."""

import unittest
from unittest.mock import patch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from neuromta.system.software.utils import runtime_utils
from tests.compiler_lib_tests.legacy_runtime_reference import (
    CommandKind, _CompiledCommand, kernel_work_and_io, runtime_mesh_shapes,
    validate_compiled_plan,
)
from test_compiled_kernel_execution import compile_one, kernels


class DescriptorDiagnosticsTest(unittest.TestCase):
    def test_work_statistics_are_aggregated_only_through_diagnostic_dicts(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        for family, descriptor in kernels().items():
            with self.subTest(family=family):
                _, stats = compile_one(device, descriptor)
                plan = stats.compiled_plan
                macs, n_ops, _ = kernel_work_and_io(descriptor)
                self.assertEqual(sum(group._test_params['n_ops'] for group in plan.iter_groups()), n_ops)
                self.assertEqual(sum(group._test_params['macs'] for group in plan.iter_groups()), macs)
                for group in plan.iter_groups():
                    self.assertNotIn('resource_summary', vars(group))
                    self.assertNotIn('output_regions', vars(group))
                    self.assertEqual(group._test_params['macs'],
                                     sum(command._test_params.get('macs', 0) for command in group.iter_commands()))
                    for command in group.iter_commands():
                        self.assertFalse({'macs', 'valid_pairs'} & vars(command).keys())
                        if command.kind != CommandKind.EX:
                            self.assertEqual(command._test_params, {})
                if family == 'sdpa':
                    self.assertEqual(plan._test_params, {'q_chunk_size': 2, 'kv_chunk_size': 2})
                    self.assertEqual(plan.max_cores_per_head, stats.kernel_desc.get_required_kwargs("max_cores_per_head"))

    def test_constructor_copies_diagnostics_without_making_them_executable_fields(self):
        diagnostics = {'macs': 12, 'valid_pairs': 3}
        command = _CompiledCommand(CommandKind.EX, n_ops=24, _test_params=diagnostics)
        diagnostics['macs'] = 0
        self.assertEqual(command._test_params['macs'], 12)
        command._test_params['macs'] = 'diagnostic value'
        command._test_params['valid_pairs'] = object()
        command.validate()  # Executable validation does not interpret diagnostic values.

    def test_resizing_and_validation_keep_required_metadata_outside_diagnostics(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        _, stats = compile_one(device, kernels()['sdpa'])
        plan = stats.compiled_plan
        before = runtime_mesh_shapes(stats, 2, plan.mesh_bounds)
        plan._test_params.clear()
        for group in plan.iter_groups():
            group._test_params.clear()
            for command in group.iter_commands():
                command._test_params.clear()
        validate_compiled_plan(plan)
        self.assertEqual(runtime_mesh_shapes(stats, 2, plan.mesh_bounds), before)
        self.assertIsNotNone(plan.work_grid)
        self.assertEqual(plan.max_cores_per_head, stats.kernel_desc.get_required_kwargs("max_cores_per_head"))
        self.assertNotIn('metadata', vars(plan))

    def test_clearing_all_diagnostics_preserves_four_runtime_execution_and_prefetch(self):
        for runtime_type in (sequential.SequentialRuntime, preemptive.PreemptiveRuntime,
                             virtual.VirtualRuntime, spatial.SpatialRuntime):
            for family in ('linear', 'sdpa'):
                observations = []
                for strip in (False, True):
                    with self.subTest(runtime=runtime_type.__name__, family=family, strip=strip):
                        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                        descriptor = kernels()[family]
                        if family == 'linear':
                            descriptor.input_tensors[1].as_weight()
                        workload, stats = compile_one(device, descriptor)
                        if strip:
                            stats.compiled_plan._test_params.clear()
                            for group in stats.compiled_plan.iter_groups():
                                group._test_params.clear()
                                for command in group.iter_commands():
                                    command._test_params.clear()
                        runtime = runtime_type(device)
                        runtime.submit(workload)
                        runtime.warmup('workload_0')
                        prepared = []
                        original = runtime_utils._materialize_mesh_kernel_job

                        def capture(device, mesh, kernel):
                            transfers = tuple(kernel.iter_transfers())
                            self.assertFalse({'core_mesh', 'group_assignments', 'address_map', 'merge_summary'}
                                             & vars(kernel).keys())
                            if strip:
                                kernel._test_params.clear()
                                for groups in kernel.bound_groups.values():
                                    for group in groups:
                                        for command in group:
                                            command._test_params.clear()
                                if kernel.prefetch_plan is not None:
                                    kernel.prefetch_plan._test_params.clear()
                                    for stage in kernel.prefetch_plan.stages:
                                        stage._test_params.clear()
                            self.assertEqual(tuple(kernel.iter_transfers()), transfers)
                            prepared.append((transfers, kernel.prefetch_plan is not None))
                            return original(device, mesh, kernel)

                        with patch.object(runtime_utils, '_materialize_mesh_kernel_job', side_effect=capture):
                            self.assertEqual(runtime.run(collect_jobs=False), 1)
                        self.assertEqual(len(prepared), 1)
                        if family == 'linear':
                            self.assertTrue(prepared[0][1])
                        observations.append((device.timestamp,
                            device.mem_context.simulator._scheduled_read_bytes,
                            device.mem_context.simulator._scheduled_write_bytes, prepared))
                self.assertEqual(observations[0], observations[1])


if __name__ == '__main__':
    unittest.main()
