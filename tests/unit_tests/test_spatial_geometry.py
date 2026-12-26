"""Geometry admission, endpoint distribution, frozen mappings and rollback."""
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.spatial import SpatialCompiler, SpatialRuntime
from neuromta.system.software.implementation import spatial_utils as su
from neuromta.system.software.utils import compiler_lib as lib, runtime_utils as ru
from neuromta.system.software.utils.compiler import MeshDeviceCompiledTensorStats
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshMemoryType, TensorMemoryLayout
from neuromta.system.software.utils.runtime import MeshDeviceRuntimeWorkloadState
from test_compiled_kernel_execution import tensor, kernels


class SpatialGeometryTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        self.runtime = SpatialRuntime(self.device)
        self.scheduler = self.runtime.kernel_materializer.scheduler
        self.context = self.runtime._device_rt_context
        self.domain = self.scheduler._full_device_domain(self.context)
        self.scheduler.bind_runtime_context(self.context)

    def workload(self, family='linear', column=0):
        compiler = SpatialCompiler(manual_ccg_tile_mesh=self.device.get_ccg_tile_mesh()[:1, column:column+1])
        compiler.add_kernel(kernels()[family])
        workload = compiler.compile(MeshDeviceDescriptor(self.device))
        return workload, workload.get_kernel_stats('kernel.0')

    def test_admission_has_no_materialization_address_resolution_or_transfer_scan(self):
        for family in kernels():
            with self.subTest(family=family):
                workload, stats = self.workload(family)
                inventory = su.SpatialTensorInventory.from_runtime(self.context, self.domain, self.scheduler)
                with ExitStack() as guards:
                    for owner, name in ((self.scheduler, '_build_kernel'), (lib.CompiledKernelPlan, 'materialize_group'),
                                        (ru.MeshKernel, 'iter_transfers'), (MeshDeviceCompiledTensorStats, 'resolve_tile')):
                        guards.enter_context(patch.object(owner, name, side_effect=AssertionError(name)))
                    result = su.prepare_spatial_kernel(workload, stats, stats.ccg_tile_mesh, inventory, self.scheduler.ledger.state)
                self.assertFalse(hasattr(result, 'kernel'))
                self.assertFalse(hasattr(result.tensor_plan, 'prefetch_plan'))
                self.assertFalse(self.scheduler._prepared_kernels)
                self.assertFalse(self.scheduler._kernel_prefetch_plans)

    def test_execution_uses_admission_mapping_and_does_not_reestimate_pressure(self):
        workload, stats = self.workload()
        self.runtime.submit(workload)
        mappings, built, expanded = [], [], []
        original_estimate, original_build = su.estimate_spatial_traffic, ru.build_mesh_kernel
        original_materialize = lib.CompiledKernelPlan.materialize_group
        def materialize(plan, group_id):
            expanded.append(group_id)
            return original_materialize(plan, group_id)
        def estimate(*args, **kwargs):
            value = original_estimate(*args, **kwargs)
            mappings.append(value[0])
            return value
        def build(*args, **kwargs):
            self.assertEqual(kwargs['group_assignments'], mappings[-1])
            with patch.object(ru, '_map_command_groups', side_effect=AssertionError('remap')):
                value = original_build(*args, **kwargs)
            built.append(value)
            return value
        with patch.object(su, 'estimate_spatial_traffic', side_effect=estimate), \
             patch.object(ru, 'build_mesh_kernel', side_effect=build), \
             patch.object(lib.CompiledKernelPlan, 'materialize_group', materialize), \
             patch.object(su, '_collect_stage_bytes', side_effect=AssertionError('exact pressure')):
            self.assertEqual(self.runtime.run(collect_jobs=False), 1)
        self.assertEqual(len(built), 1)
        self.assertCountEqual(expanded, range(stats.compiled_plan.group_count))
        self.assertEqual(built[0]._test_params['group_assignments'], mappings[0])
        self.assertFalse(self.scheduler._kernel_group_assignments)
        self.assertFalse(self.scheduler._pending_contributions)

    def test_producer_sharding_and_traffic_share_group_mapping(self):
        workload, stats = self.workload('conv2d')
        inventory = su.SpatialTensorInventory.from_runtime(self.context, self.domain, self.scheduler)
        before = lib.CompiledKernelPlan.mapping_metadata
        with patch.object(ru, '_map_command_groups', wraps=ru._map_command_groups) as mapping, \
             patch.object(lib.CompiledKernelPlan, 'mapping_metadata', autospec=True, side_effect=before) as metadata:
            result = su.prepare_spatial_kernel(workload, stats, stats.ccg_tile_mesh, inventory, self.scheduler.ledger.state)
            self.assertIsNotNone(result)
            self.assertGreaterEqual(mapping.call_count, 2)
            self.assertEqual(metadata.call_count, stats.compiled_plan.group_count)
            assignment, traffic = su.estimate_spatial_traffic(
                workload, stats, stats.ccg_tile_mesh, result.tensor_plan, self.context, self.scheduler.ledger.spec)
            self.assertEqual(assignment, result.group_assignments)
            self.assertEqual(metadata.call_count, stats.compiled_plan.group_count)
            np.testing.assert_array_equal(traffic.noc, result.contribution.noc_bytes)
        # Releasing this plan also releases the cache; the descriptor stays compact.
        self.assertFalse(hasattr(stats.compiled_plan, 'group_mapping_cache'))

    def test_mapping_partition_validation(self):
        _, stats = self.workload()
        plan, mesh = stats.compiled_plan, stats.ccg_tile_mesh
        core = int(mesh.flat[0])
        good = {core: tuple(range(plan.group_count))}
        self.assertEqual(ru.validate_group_assignments(plan, mesh, good), good)
        for bad in ({}, {core: ()}, {core: (-1,)}, {core: tuple(range(plan.group_count)) + (0,)}):
            with self.subTest(mapping=bad), self.assertRaises(ValueError):
                ru.validate_group_assignments(plan, mesh, bad)

    def test_sdpa_mapping_head_limit_without_commands(self):
        _, stats = self.workload('sdpa')
        plan = stats.compiled_plan
        mesh = self.device.get_ccg_tile_mesh()[:1, :2]
        plan.max_cores_per_head = 1
        bad = {int(core): tuple(range(index * plan.group_count // mesh.size,
                                     (index + 1) * plan.group_count // mesh.size))
               for index, core in enumerate(mesh.flat)}
        with self.assertRaisesRegex(ValueError, 'per-head'):
            ru.validate_group_assignments(plan, mesh, bad)

    def test_bank_weights_preserve_mass_and_shard_locality(self):
        descriptor = tensor((8, 8), (1, 1))
        layout = lib._snapshot_tensor(descriptor, {})
        placement = SimpleNamespace(owner_ids=(10, 20, 30, 40), layout=TensorMemoryLayout.INTERLEAVED,
                                    tile_cols=8, tile_rows=8)
        weights = su._traffic_bank_weights(descriptor, placement, layout, ((0, 1), (1, 5)))
        self.assertEqual(weights, (.2, .4, .2, .2))
        placement.layout = TensorMemoryLayout.BLOCK_SHARDED
        placement.shard_rows, placement.shard_cols, placement.column_major = 4, 4, False
        self.assertEqual(su._traffic_bank_weights(descriptor, placement, layout, ((1, 1), (2, 2))), (1, 0, 0, 0))
        weights = su._traffic_bank_weights(descriptor, placement, layout, ((3, 3), (2, 2)))
        self.assertEqual(weights, (.25, .25, .25, .25))

    def test_second_builder_failure_rolls_back_spatial_admission(self):
        materializer = self.runtime.kernel_materializer
        states = []
        for column in (0, 1):
            workload, _ = self.workload(column=column)
            state = MeshDeviceRuntimeWorkloadState(f'w{column}', workload)
            action = next(a for a in workload.main_actions if a.kernel_id == 'kernel.0')
            materializer.submit_action(action, state)
            states.append(state)
        local, device = deepcopy(self.context.local_cache_vacancy), deepcopy(self.context.device_memory_vacancy)
        original = materializer._build_scheduled_kernel
        calls = []
        def fail(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise ValueError('injected materialization failure')
            return original(*args, **kwargs)
        self.scheduler._set_kernel_builder(fail)
        with self.assertRaisesRegex(ValueError, 'injected'):
            materializer.schedule_actions()
        self.assertEqual(len(calls), 2)
        self.assertEqual(local, self.context.local_cache_vacancy)
        self.assertEqual(device, self.context.device_memory_vacancy)
        self.assertTrue(all(self.context.ccg_kernel_vacancy.values()))
        for registry in (self.scheduler._pending_contributions, self.scheduler._kernel_resize_demands,
                         self.scheduler._kernel_group_assignments, self.scheduler._kernel_prefetch_plans,
                         self.scheduler._prepared_kernels):
            self.assertFalse(registry)
        self.scheduler._set_kernel_builder(original)
        _, tokens = materializer.schedule_actions()
        self.assertEqual(len(tokens), 2)


if __name__ == '__main__':
    unittest.main()
