"""Preferred-only metadata, quota-preserving free-space fallback and NoC ablation."""

import pickle
import unittest
from unittest.mock import patch
import numpy as np
import torch

from compiler_test_utils import bind_kernel_builder
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext
from neuromta.system.software.implementation.spatial import SpatialCompiler, SpatialRuntime, SpatialScheduler, SpatialWeights
from neuromta.system.software.implementation import spatial_utils
from neuromta.system.software.implementation.spatial_utils import generate_spatial_schedule, select_spatial_mesh, build_spatial_pressure, commit_spatial_plan
from neuromta.system.software.utils.compiler_lib import runtime_mesh_shapes
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
from neuromta.system.software.utils.runtime import MeshDeviceRuntimeWorkloadState
from neuromta.system.software.utils.compiler import MeshDeviceActionType
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


class SpatialCapacityFallbackTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        self.context = MeshAcceleratorRuntimeContext(self.device)
        self.mesh = self.device.get_ccg_tile_mesh()
        self.scheduler = SpatialScheduler(resize_for_ready_kernels=True)
        self.scheduler.bind_runtime_context(self.context)
        self.materializer = bind_kernel_builder(self.scheduler, self.context)
        self.domain = MeshSchedulingDomain('device', self.mesh, tuple(self.context.dma_tile_ids))

    def workload(self, manual=None, shape=(128, 128)):
        source = MeshTensorDescriptor(shape, (32, 32), torch.bfloat16).to_device_memory()
        output = MeshTensorDescriptor(shape, (32, 32), torch.bfloat16)
        compiler = SpatialCompiler(sizing_policy='largest_useful', manual_ccg_tile_mesh=manual)
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, output))
        return compiler.compile(MeshDeviceDescriptor(self.device))

    def actions(self, count=1, domain=None, manual=None, shape=(128, 128)):
        actions = {}
        for i in range(count):
            workload = self.workload(manual, shape=shape)
            action = next(a for a in workload.main_actions if a.action_type == MeshDeviceActionType.RUN_KERNEL)
            state = MeshDeviceRuntimeWorkloadState(f'w{i}', workload)
            actions[f'e{i}'] = (action, state, domain or self.domain, None)
        return actions

    def reserve(self, busy):
        busy = set(busy)
        for core in self.context.ccg_kernel_vacancy:
            self.context.ccg_kernel_vacancy[core] = core not in busy
        self.scheduler.ledger.rebuild(self.context)

    def generate(self, actions):
        return generate_spatial_schedule(tuple(actions), actions, self.context, {}, self.scheduler.ledger,
                                        self.scheduler.spatial_policy, scheduler=self.scheduler)

    def test_runtime_domain_ranks_shapes_without_reducing_architectural_target(self):
        stats = self.workload().get_kernel_stats('kernel.0')
        shapes = runtime_mesh_shapes(stats, 2, stats.compiled_plan.mesh_bounds,
                                     ranking_bounds=(1, 8))
        self.assertEqual(shapes, ((1, 2), (2, 1)))
        # Ranking dimensions do not filter out shapes that may need fallback.
        self.assertEqual(runtime_mesh_shapes(stats, 8, stats.compiled_plan.mesh_bounds,
                                             ranking_bounds=(1, 8)), ((4, 2),))

    def test_eight_to_six_uses_maximum_free_rectangle_and_one_executor(self):
        self.reserve(self.mesh[-1].flat)
        actions = self.actions()
        stats = actions['e0'][1].compiled_workload.get_kernel_stats('kernel.0')
        original = pickle.dumps(stats.compiled_plan)
        with patch.object(self.scheduler, '_build_kernel', wraps=self.scheduler._build_kernel) as builder, \
             patch.object(spatial_utils, '_collect_stage_bytes', wraps=spatial_utils._collect_stage_bytes) as traffic:
            plan = self.generate(actions)
        self.assertEqual(plan[0][1].mesh.shape, (3, 2))
        self.assertEqual(plan[0][1].target_core_count, 8)
        builder.assert_not_called()
        traffic.assert_not_called()
        self.assertEqual(stats.fixed_core_count, 8)
        self.assertFalse(hasattr(stats, 'legal_reshapes'))
        self.assertFalse(hasattr(stats, '_fixed_core_count'))
        self.assertEqual(pickle.dumps(stats.compiled_plan), original)
        self.assertTrue(commit_spatial_plan(plan, actions, self.context, {}, self.scheduler))
        self.scheduler._prepare_scheduled_kernels(self.context, [(actions['e0'][0], actions['e0'][1])])
        self.materializer.run_kernel(actions['e0'][1], 'kernel.0')
        self.assertFalse(self.scheduler._prepared_kernels)
        self.materializer.release_kernel(actions['e0'][1], 'kernel.0')
        self.assertTrue(all(self.context.ccg_kernel_vacancy[int(c)] for c in self.mesh[:3].flat))
        self.assertTrue(all(not self.context.ccg_kernel_vacancy[int(c)] for c in self.mesh[-1].flat))

    def test_non_power_of_two_fallback_executes_and_releases_only_owned_cores(self):
        scheduler = SpatialScheduler(resize_for_ready_kernels=True)
        runtime = SpatialRuntime(self.device, scheduler=scheduler)
        context = runtime._device_rt_context
        for core in self.mesh[-1].flat:
            context.ccg_kernel_vacancy[int(core)] = False
        workload = self.workload()
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        self.assertEqual(runtime.workloads[0].kernel_log[0].placement.core_mesh.shape, (3, 2))
        self.assertEqual(workload.get_kernel_stats('kernel.0').fixed_core_count, 8)
        self.assertFalse(scheduler.ledger.active_kernels)
        self.assertTrue(all(context.ccg_kernel_vacancy[int(c)] for c in self.mesh[:3].flat))
        self.assertTrue(all(not context.ccg_kernel_vacancy[int(c)] for c in self.mesh[-1].flat))

    def test_smaller_domain_falls_back_when_resizing_is_enabled(self):
        domain = MeshSchedulingDomain('short', self.mesh[:3], self.domain.dma_ids)
        plan = self.generate(self.actions(domain=domain))
        self.assertEqual(plan[0][1].mesh.shape, (3, 2))
        self.assertEqual(plan[0][1].target_core_count, 6)

    def test_disabled_resizing_waits_for_full_area_regardless_of_threshold(self):
        self.scheduler.resize_for_ready_kernels = False
        actions = self.actions()
        stats = actions['e0'][1].compiled_workload.get_kernel_stats('kernel.0')
        before = dict(self.context.local_cache_vacancy)
        for threshold in (0.1, 0.5, 1.0):
            with self.subTest(threshold=threshold):
                self.scheduler.resize_threshold = threshold
                self.reserve(self.mesh[-1].flat)
                self.assertEqual(self.scheduler.minimum_core_count(stats), 8)
                self.assertEqual(self.generate(actions), ())
                info = self.scheduler.decision_metadata['resizing']['e0']
                self.assertEqual((info['minimum_core_count'], info['search_start_count']), (8, 8))
                self.assertEqual(info['status'], 'blocked_ownership')
                self.assertEqual(self.context.local_cache_vacancy, before)
                self.reserve(())
                plan = self.generate(actions)
                self.assertEqual(plan[0][1].mesh.size, 8)

    def test_disabled_resizing_allows_equal_area_reshaping(self):
        self.scheduler.resize_for_ready_kernels = False
        actions = self.actions(shape=(64, 64))
        stats = actions['e0'][1].compiled_workload.get_kernel_stats('kernel.0')
        self.assertEqual(stats.preferred_ccg_mesh_shape, (2, 2))
        self.reserve(self.mesh[:, 1].flat)
        plan = self.generate(actions)
        self.assertEqual(plan[0][1].mesh.shape, (4, 1))
        self.assertEqual(plan[0][1].mesh.size, stats.fixed_core_count)

    def test_disabled_resizing_rejects_intrinsically_undersized_domain(self):
        self.scheduler.resize_for_ready_kernels = False
        domain = MeshSchedulingDomain('short', self.mesh[:3], self.domain.dma_ids)
        with self.assertRaisesRegex(ValueError, 'No threshold-compliant'):
            self.generate(self.actions(domain=domain))

    def test_prepare_and_commit_reject_shrunk_plan_when_resizing_is_disabled(self):
        self.reserve(self.mesh[-1].flat)
        actions = self.actions()
        plan = self.generate(actions)
        self.assertEqual(plan[0][1].mesh.size, 6)
        self.scheduler.resize_for_ready_kernels = False
        inventory = spatial_utils.SpatialTensorInventory.from_runtime(
            self.context, self.domain, self.scheduler)
        workload = actions['e0'][1].compiled_workload
        with self.assertRaisesRegex(ValueError, 'resize threshold'):
            spatial_utils.prepare_spatial_kernel(workload, workload.get_kernel_stats('kernel.0'),
                                                plan[0][1].mesh, inventory, self.scheduler.ledger.state)
        with self.assertRaisesRegex(ValueError, 'compiled mapping'):
            commit_spatial_plan(plan, actions, self.context, {}, self.scheduler)

    def test_policy_quota_is_frozen_and_never_grows_to_six_free_tiles(self):
        self.scheduler.resize_for_ready_kernels = True
        self.reserve(self.mesh[-1].flat)
        plan = self.generate(self.actions(2))
        self.assertEqual([p.mesh.size for _, p in plan], [4])
        self.assertEqual([p.target_core_count for _, p in plan], [4])
        self.assertEqual(self.scheduler.decision_metadata['resizing']['e1']['status'], 'blocked_ownership')

    def test_pressure_does_not_trigger_shrinking_when_target_fits(self):
        actions = self.actions()
        stats = actions['e0'][1].compiled_workload.get_kernel_stats('kernel.0')
        state = self.scheduler.ledger.state.copy()
        state.U[:] = 1e6
        selected = select_spatial_mesh(state, stats, self.domain)
        self.assertEqual(np.prod(selected[0]), 8)
        # The other orientation fits without any decrease in area.
        shapes = runtime_mesh_shapes(stats, 4, stats.compiled_plan.mesh_bounds)
        self.reserve(self.mesh[:, 1].flat)
        selected = select_spatial_mesh(self.scheduler.ledger.state, stats, self.domain, shapes)
        self.assertEqual(selected[0], (4, 1))

    def test_fragmentation_and_empty_ownership_do_not_cross_busy_cores(self):
        self.reserve((self.mesh[1, 0], self.mesh[2, 1]))
        plan = self.generate(self.actions())
        # The remaining rectangles have fewer than the required four CCGs.
        self.assertEqual(plan, ())
        self.reserve(self.mesh.flat)
        self.assertEqual(self.generate(self.actions()), ())

    def test_manual_placement_does_not_fallback(self):
        self.reserve(self.mesh[-1].flat)
        self.assertEqual(self.generate(self.actions(manual=self.mesh)), ())

    def test_zero_noc_coefficient_changes_only_pressure_ranking(self):
        actions = self.actions()
        stats = actions['e0'][1].compiled_workload.get_kernel_stats('kernel.0')
        state = self.scheduler.ledger.state.copy()
        y, x = state.spec.ccg_noc_coords[int(self.mesh[0, 0])]
        # At least one incident directed edge is charged at the preferred origin.
        direction = next(i for i, valid in enumerate(state.spec.noc_valid_links[y, x]) if valid)
        state.N[y, x, direction] = 10
        shapes = runtime_mesh_shapes(stats, 4, stats.compiled_plan.mesh_bounds)
        state.U = build_spatial_pressure(state.spec, state.N, SpatialWeights(noc=1))
        ranked = select_spatial_mesh(state, stats, self.domain, shapes)
        state.U = build_spatial_pressure(state.spec, state.N, SpatialWeights(noc=0))
        off = select_spatial_mesh(state, stats, self.domain, shapes)
        self.assertEqual(np.prod(ranked[0]), 4)
        self.assertEqual(np.prod(off[0]), 4)
        self.assertEqual(off[:2], (shapes[0], (0, 0)))
        self.assertNotEqual(ranked[:2], off[:2])
        state.U = build_spatial_pressure(state.spec, state.N, SpatialWeights(noc=3))
        self.assertEqual(select_spatial_mesh(state, stats, self.domain, shapes)[:2], ranked[:2])


if __name__ == '__main__':
    unittest.main()
