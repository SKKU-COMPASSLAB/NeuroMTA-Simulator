"""Ready bypass changes admission while preserving compiler-weighted resizing."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.spatial import SpatialCompiler, SpatialRuntime, SpatialScheduler
from neuromta.system.software.implementation import spatial_utils as su
from neuromta.system.software.utils.compiler import MeshDeviceActionType
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain, MeshWorkloadSchedulingHint


class SpatialReadyBypassTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        self.scheduler = SpatialScheduler(starvation_cycles=None)
        self.runtime = SpatialRuntime(self.device, scheduler=self.scheduler)
        self.context = self.runtime._device_rt_context
        self.mesh = self.device.get_ccg_tile_mesh()
        self.domain = self.scheduler._full_device_domain(self.context)

    def workload(self, *, shape=(128, 64), manual=None, ops=1):
        compiler = SpatialCompiler(sizing_policy='largest_useful', manual_ccg_tile_mesh=manual)
        source = MeshTensorDescriptor(shape, (32, 32), torch.bfloat16).to_device_memory()
        output = MeshTensorDescriptor(shape, (32, 32), torch.bfloat16)
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, output, ops_per_element=ops))
        return compiler.compile(MeshDeviceDescriptor(self.device))

    def action(self, name, *, domain=None, **kwargs):
        state = SimpleNamespace(workload_id=name, cursor=0, compiled_workload=self.workload(**kwargs))
        return SimpleNamespace(kernel_id='kernel.0'), state, domain or self.domain, None

    def generate(self, actions, protected=None):
        self.scheduler.ledger.rebuild(self.context)
        return su.generate_spatial_schedule(tuple(actions), actions, self.context, {}, self.scheduler.ledger,
                                            self.scheduler.spatial_policy, scheduler=self.scheduler,
                                            protected_execution_id=protected)

    def test_original_area_is_not_restored_when_quota_is_smaller(self):
        actions = {'small': self.action('small', shape=(32, 64)),
                   'large0': self.action('large0'), 'large1': self.action('large1')}
        plan = self.generate(actions)
        self.assertEqual(plan[0][0], 'small')
        # Even an idle grid uses the unchanged quota rule, not full-area preference.
        self.assertEqual(plan[0][1].mesh.size, 1)
        info = self.scheduler.decision_metadata['resizing']['small']
        self.assertEqual(info['sharing_quota'], 1)
        self.assertEqual(info['search_start_count'], 1)
        self.assertEqual(plan[0][1].target_core_count, 1)
        self.assertEqual(actions['small'][1].compiled_workload.get_kernel_stats('kernel.0').fixed_core_count, 2)
        self.assertEqual(self.scheduler.resize_policy, 'bounded_area_shapes_strict_disable')

    def test_skip_does_not_recompute_later_quota(self):
        actions = {'blocked': self.action('blocked', manual=self.mesh[:2]),
                   'later': self.action('later')}
        self.context.ccg_kernel_vacancy[int(self.mesh[0, 0])] = False
        plan = self.generate(actions)
        self.assertEqual([key for key, _ in plan], ['later'])
        # Both original demands remain in the denominator after the head is skipped.
        self.assertEqual(self.scheduler.decision_metadata['resizing']['later']['sharing_quota'], 16/3)
        self.assertEqual(plan[0][1].target_core_count, 4)
        self.assertEqual(plan[0][1].mesh.size, 4)

    def test_protected_failure_blocks_only_intersecting_domains(self):
        left = MeshSchedulingDomain('left', self.mesh[:2], self.domain.dma_ids)
        right = MeshSchedulingDomain('right', self.mesh[2:], self.domain.dma_ids)
        self.context.ccg_kernel_vacancy[int(self.mesh[0, 0])] = False
        actions = {'head': self.action('head', manual=left.ccg_tile_mesh, domain=left),
                   'same': self.action('same', manual=self.mesh[1:2, :1], domain=left),
                   'other': self.action('other', manual=self.mesh[2:3, :1], domain=right)}
        self.assertEqual([key for key, _ in self.generate(actions, protected='head')], ['other'])
        info = self.scheduler.decision_metadata['resizing']
        self.assertTrue(info['head']['protected'])
        self.assertEqual(info['head']['status'], 'blocked_ownership')
        self.assertEqual(info['same']['status'], 'deferred_protection')
        # An alias for the same physical domain must not bypass the guard.
        alias = MeshSchedulingDomain('alias', left.ccg_tile_mesh, self.domain.dma_ids)
        action, state, _, key = actions['same']
        actions['same'] = action, state, alias, key
        self.assertEqual([key for key, _ in self.generate(actions, protected='head')], ['other'])

    def test_memory_failure_leaves_no_state_and_allows_bypass(self):
        actions = {'head': self.action('head', shape=(32, 32)),
                   'later': self.action('later', shape=(32, 32))}
        original = su.plan_candidate_tensors
        def reject_head(workload, *args):
            return None if workload is actions['head'][1].compiled_workload else original(workload, *args)
        before = dict(self.context.ccg_kernel_vacancy)
        local = {owner: list(ranges) for owner, ranges in self.context.local_cache_vacancy.items()}
        dram = {owner: list(ranges) for owner, ranges in self.context.device_memory_vacancy.items()}
        with patch.object(su, 'plan_candidate_tensors', side_effect=reject_head) as allocate:
            self.assertEqual([key for key, _ in self.generate(actions)], ['later'])
            self.assertEqual(allocate.call_count, 2)
        with patch.object(su, 'plan_candidate_tensors', side_effect=reject_head) as allocate:
            self.assertEqual(self.generate(actions, protected='head'), ())
            self.assertEqual(allocate.call_count, 1)
        self.assertEqual(self.context.ccg_kernel_vacancy, before)
        self.assertEqual(self.context.local_cache_vacancy, local)
        self.assertEqual(self.context.device_memory_vacancy, dram)
        self.assertFalse(self.scheduler.ledger.state.B.any())
        self.assertFalse(self.scheduler.ledger.state.N.any())

    def test_aged_kernel_runs_despite_new_higher_priority_small_arrivals(self):
        self.scheduler.resize_threshold = 1
        self.runtime.submit(self.workload(manual=self.mesh[:1, :1], ops=100_000), workload_id='running')
        self.runtime.submit(self.workload(), workload_id='waiting',
                            scheduling_hint=MeshWorkloadSchedulingHint(max_wait_cycles=5))
        self.runtime.submit(self.workload(manual=self.mesh[1:2, :1], shape=(32, 32)),
                            workload_id='early', arrival_cycle=1)
        for index in range(3):
            self.runtime.submit(self.workload(shape=(32, 32)), workload_id=f'late{index}',
                                arrival_cycle=10+index,
                                scheduling_hint=MeshWorkloadSchedulingHint(priority=100))
        self.assertEqual(self.runtime.run(collect_jobs=False), 6)
        logs = {state.workload_id: state.kernel_log[0] for state in self.runtime.workloads}
        self.assertEqual(logs['early'].dispatch_cycle, 1)
        self.assertGreater(logs['running'].completion_cycle, 12)
        self.assertGreaterEqual(logs['waiting'].dispatch_cycle, logs['running'].completion_cycle)
        for index in range(3):
            self.assertGreaterEqual(logs[f'late{index}'].dispatch_cycle, logs['waiting'].completion_cycle)
        decision = next(d for d in self.runtime.decision_log if d['cycle'] == 10)
        info = {key.split('/')[0]: value for key, value in decision['resizing'].items()}
        self.assertTrue(info['waiting']['protected'])
        self.assertEqual(info['waiting']['waiting_cycles'], 10)
        self.assertEqual(info['late0']['status'], 'deferred_protection')
        self.assertFalse(self.scheduler.ledger.active_kernels)

    def test_window_excluded_work_keeps_its_ready_age(self):
        self.scheduler.spatial_policy = type(self.scheduler.spatial_policy)(max_ready_kernels=2)
        self.scheduler.candidate_window = 2
        for name, mesh in [('a', self.mesh[:1, :1]), ('b', self.mesh[:1, :1]), ('c', self.mesh[1:2, :1])]:
            self.runtime.submit(self.workload(manual=mesh, shape=(32, 32)), workload_id=name)
        self.assertEqual(self.runtime.run(collect_jobs=False), 3)
        first = self.runtime.decision_log[0]
        info = {key.split('/')[0]: value for key, value in first['resizing'].items()}
        self.assertEqual(info['c']['status'], 'not_examined')
        self.assertEqual([key.split('/')[0] for key in first['kernels']], ['a'])
        log = next(state for state in self.runtime.workloads if state.workload_id == 'c').kernel_log[0]
        selected = next(d['resizing'][log.execution_id] for d in self.runtime.decision_log if log.execution_id in d['kernels'])
        self.assertEqual(selected['waiting_cycles'], log.dispatch_cycle)
        self.assertGreater(selected['waiting_cycles'], 0)

    def test_commit_conflict_keeps_skipped_and_selected_actions(self):
        self.scheduler.resize_threshold = 1
        for name, shape in [('a', (64, 64)), ('b', (128, 64)), ('c', (32, 32))]:
            self.runtime.submit(self.workload(shape=shape), workload_id=name)
        actions = [(next(a for a in state.compiled_workload.main_actions
                         if a.action_type == MeshDeviceActionType.RUN_KERNEL), state)
                   for state in self.runtime.workloads]
        with patch('neuromta.system.software.implementation.spatial.commit_spatial_plan', return_value=False):
            selected, suspended = self.scheduler.schedule_actions(self.context, actions)
        self.assertEqual(selected, [])
        self.assertEqual([state.workload_id for _, state, _ in suspended], ['a', 'b', 'c'])
        self.assertEqual(len(self.scheduler._ready_cycles), 3)
        self.assertTrue(all(cycle == 0 for cycle in self.scheduler._ready_cycles.values()))
        self.assertFalse(self.scheduler._pending_contributions)
        self.assertTrue(all(self.context.ccg_kernel_vacancy.values()))

    def test_nonprefix_hostjob_failure_restores_ready_and_resize_records(self):
        self.scheduler.resize_threshold = 1
        workloads = [self.workload(shape=(64, 64)), self.workload(), self.workload(shape=(32, 32))]
        for name, workload in zip(('a', 'b', 'c'), workloads): self.runtime.submit(workload, workload_id=name)
        original = self.runtime.kernel_materializer.run_kernel
        calls = 0
        def reject_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2: raise RuntimeError('reject second nonprefix HostJob')
            return original(*args, **kwargs)
        with patch.object(self.runtime.kernel_materializer, 'run_kernel', side_effect=reject_second):
            with self.assertRaisesRegex(RuntimeError, 'nonprefix HostJob'):
                self.runtime.run(collect_jobs=False)
        self.assertEqual(calls, 2)
        self.assertFalse(self.scheduler._ready_cycles)
        self.assertFalse(self.scheduler._pending_contributions)
        self.assertFalse(self.scheduler._kernel_resize_demands)
        self.assertFalse(self.scheduler._kernel_group_assignments)
        self.assertTrue(all(self.context.ccg_kernel_vacancy.values()))
        for workload in workloads:
            self.assertFalse(workload.get_kernel_stats('kernel.0').is_placed)
            self.assertTrue(all(not t.is_placed for t in workload.tensor_stats_map.values()))
        self.assertEqual(self.runtime.run(collect_jobs=False), 3)
        self.assertEqual([key.split('/')[0] for key in self.runtime.decision_log[0]['kernels']], ['a', 'c'])


if __name__ == '__main__':
    unittest.main()
