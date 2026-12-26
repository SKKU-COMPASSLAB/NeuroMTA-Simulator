"""Ready-count resizing must reach real dispatch without changing compiler metadata."""

from compiler_test_utils import bind_kernel_builder

from types import SimpleNamespace
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext,
    MESH_TILE_COORDS,
)
from neuromta.system.software.implementation.spatial import (
    SpatialCompiler, SpatialRuntime, SpatialScheduler,
)
from neuromta.system.software.implementation.spatial_utils import (
    SpatialContribution, commit_spatial_plan, generate_spatial_schedule,
)
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_CONV2D, MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR,
    MESH_KERNEL_MEMCOPY, MESH_KERNEL_POOL2D, MESH_KERNEL_REDUCTION,
    MESH_KERNEL_SDPA,
)
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


class SpatialV4ReadyResizingTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        self.mesh = self.device.get_ccg_tile_mesh()
        self.desc = MeshDeviceDescriptor(self.device)

    def workload(self, *, manual=None, small=False,
                 sizing_policy="largest_useful", ops=1, shape=None):
        if shape is None:
            shape = (32, 32) if small else (128, 128)
        source = MeshTensorDescriptor(shape, (32, 32), torch.bfloat16).to_device_memory()
        target = MeshTensorDescriptor(shape, (32, 32), torch.bfloat16)
        compiler = SpatialCompiler(sizing_policy=sizing_policy,
                                   manual_ccg_tile_mesh=manual)
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, target, ops_per_element=ops))
        return compiler.compile(self.desc)

    def provisional(self, *, count=4, domains=None, scheduler=None):
        context = MeshAcceleratorRuntimeContext(self.device)
        scheduler = scheduler or SpatialScheduler(resize_for_ready_kernels=True)
        scheduler.bind_runtime_context(context)
        bind_kernel_builder(scheduler, context)
        domain = MeshSchedulingDomain("device", self.mesh, tuple(context.dma_tile_ids))
        actions = {f"e{i}": (SimpleNamespace(kernel_id="kernel.0"),
                             SimpleNamespace(workload_id=f"w{i}", cursor=0, compiled_workload=self.workload()),
                             domains[i] if domains else domain, None)
                   for i in range(count)}
        return context, scheduler, actions

    def generate(self, context, scheduler, actions):
        return generate_spatial_schedule(
            tuple(actions), actions, context, {}, scheduler.ledger,
            scheduler.spatial_policy, scheduler=scheduler)

    def test_threshold_validation_and_area_ranked_rectangles(self):
        from neuromta.system.software.implementation.spatial_utils import iter_spatial_mesh_shapes
        self.assertEqual(SpatialScheduler().resize_threshold, .5)
        for invalid in (True, False, None, "0.5", 0, -1, 1.1, math.inf, math.nan):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                SpatialScheduler(resize_threshold=invalid)
        for shape, floor, bounds in (((4,4),8,(8,8)), ((3,5),8,(4,8)),
                                     ((4,8),16,(8,8)), ((1,8),4,(1,8)), ((3,3),9,(3,3))):
            shapes = tuple(iter_spatial_mesh_shapes(shape, floor, bounds))
            expected = {(h,w) for h in range(1,bounds[0]+1) for w in range(1,bounds[1]+1)
                        if floor <= h*w <= math.prod(shape)}
            self.assertEqual(set(shapes), expected)
            self.assertEqual(len(shapes), len(expected))
            self.assertEqual(shapes[0], shape)
            self.assertEqual([math.prod(s) for s in shapes], sorted((h*w for h,w in expected), reverse=True))
        for invalid in (1, "True", None):
            with self.assertRaises(TypeError):
                SpatialScheduler(resize_for_ready_kernels=invalid)

    def test_original_ar_demands_keep_floors_even_when_overcommitted(self):
        scheduler = SpatialScheduler()
        targets = scheduler._weighted_ready_targets((16,32,1,32,64),64)
        self.assertEqual([n/d for n,d in targets],[8,16,1,16,32])
        self.assertEqual(sum(n/d for n,d in targets),73)
        self.assertEqual([n/d for n,d in scheduler._weighted_ready_targets((1,2),8)],[1,2])

    def test_bounded_waves_and_compiler_metadata_survive_dispatch(self):
        for enabled, expected in ((True,4),(False,8)):
            self.setUp()
            scheduler = SpatialScheduler(resize_for_ready_kernels=enabled)
            runtime = SpatialRuntime(self.device,scheduler=scheduler)
            for i in range(4): runtime.submit(self.workload(),workload_id=f"w{i}")
            self.assertEqual(runtime.run(collect_jobs=False),4)
            logs=[state.kernel_log[0] for state in runtime.workloads]
            self.assertEqual([log.placement.core_mesh.size for log in logs],[expected]*4)
            first=[log for log in logs if log.dispatch_cycle==0]
            self.assertEqual(len(first),2 if enabled else 1)
            self.assertGreater(logs[-1].dispatch_cycle,0)
            self.assertTrue(all(log.compiled_kernel.fixed_core_count==8 for log in logs))
            self.assertFalse(scheduler._kernel_resize_demands)
            self.assertFalse(scheduler.ledger.active_kernels)
            self.assertTrue(all(runtime._device_rt_context.ccg_kernel_vacancy.values()))

    def test_compiler_weights_and_whole_domain_quota(self):
        context,scheduler,actions=self.provisional(count=2)
        actions['e0'][1].compiled_workload=self.workload(shape=(64,64))
        for occupied in (0,1,4,7,8):
            for i,core in enumerate(self.mesh.flat): context.ccg_kernel_vacancy[int(core)]=i>=occupied
            mapping=scheduler._ready_kernel_mappings(tuple(actions),actions,context)
            self.assertEqual([math.prod(mapping[k][0]) for k in actions],[3,4])
            quota=scheduler.decision_metadata['resizing']
            self.assertAlmostEqual(quota['e0']['sharing_quota'],8/3)
            self.assertAlmostEqual(quota['e1']['sharing_quota'],16/3)

    def test_quota_rounding_uses_half_up_at_integer_boundaries(self):
        context, scheduler, actions = self.provisional(
            count=1, scheduler=SpatialScheduler(resize_threshold=.1))
        for numerator, denominator, expected in ((149,100,1), (3,2,2), (249,100,2),
                                                  (5,2,3), (251,100,3)):
            with self.subTest(quota=numerator/denominator), patch.object(
                    scheduler, '_weighted_ready_targets', return_value=((numerator,denominator),)):
                mapping = scheduler._ready_kernel_mappings(tuple(actions), actions, context)
                self.assertEqual(math.prod(mapping['e0'][0]), expected)

    def test_two_core_kernel_keeps_near_two_quota_with_downsized_running_kernel(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.medium(
            icnt_mesh_shape=(8,9), ccg_tile_coords=MESH_TILE_COORDS((8,8),offset=(0,1)),
            dma_tile_coords=[(0,0)])).initialize()
        self.mesh = self.device.get_ccg_tile_mesh()
        self.desc = MeshDeviceDescriptor(self.device)
        context, scheduler, actions = self.provisional(
            count=1, scheduler=SpatialScheduler(resize_threshold=.1))
        actions['e0'][1].compiled_workload = self.workload(shape=(32,64))
        owned = tuple(int(core) for core in self.mesh[:, -2:].flat)
        for core in owned:
            context.ccg_kernel_vacancy[core] = False
        spec = scheduler.ledger.spec
        scheduler.ledger.active_kernels['running'] = SpatialContribution(
            'running', owned, np.zeros_like(spec.noc_bytes_capacity),
            np.zeros(len(spec.dma_service_ids)))
        scheduler._kernel_resize_demands['running'] = (tuple(int(c) for c in self.mesh.flat),64)
        scheduler.ledger.rebuild(context)
        plan = self.generate(context, scheduler, actions)
        info = scheduler.decision_metadata['resizing']['e0']
        self.assertAlmostEqual(info['sharing_quota'], 128/66)
        self.assertEqual(info['search_start_count'], 2)
        self.assertEqual([p.mesh.size for _,p in plan], [2])
        self.assertTrue(set(plan[0][1].mesh.flat).isdisjoint(owned))
        # Ownership fallback still permits one CCG when only one is free.
        available = int(self.mesh[0,0])
        for core in context.ccg_kernel_vacancy:
            context.ccg_kernel_vacancy[core] = core == available
        scheduler.ledger.rebuild(context)
        plan = self.generate(context, scheduler, actions)
        self.assertEqual([p.mesh.size for _,p in plan], [1])
        self.assertEqual(plan[0][1].target_core_count, 2)

    def test_eight_core_quota_includes_both_rectangles_and_dispatches_together(self):
        self.device=MeshAccelerator(**MeshAcceleratorConfig.medium(
            icnt_mesh_shape=(4,5),ccg_tile_coords=MESH_TILE_COORDS((4,4),offset=(0,1)),
            dma_tile_coords=[(0,0)])).initialize()
        self.mesh=self.device.get_ccg_tile_mesh(); self.desc=MeshDeviceDescriptor(self.device)
        context,scheduler,actions=self.provisional(count=2)
        for _,state,_,_ in actions.values():
            self.assertEqual(state.compiled_workload.get_kernel_stats('kernel.0').fixed_core_count,16)
        mapping=scheduler._ready_kernel_mappings(tuple(actions),actions,context)
        self.assertEqual([mapping[k] for k in actions],[((2,4),(4,2))]*2)
        info=scheduler.decision_metadata['resizing']['e0']
        self.assertEqual((info['sharing_quota'],info['minimum_core_count'],info['search_start_count']),(8,8,8))
        plan=self.generate(context,scheduler,actions)
        self.assertEqual([mapped.mesh.size for _,mapped in plan],[8,8])
        self.assertEqual(plan[0][1].target_core_count,8)

    def test_unoccupied_smaller_fragment_does_not_override_floor(self):
        context,scheduler,actions=self.provisional(count=2)
        for core in self.mesh.flat: context.ccg_kernel_vacancy[int(core)]=int(core) in set(self.mesh[:1,:].flat)
        scheduler.ledger.rebuild(context)
        self.assertEqual(self.generate(context,scheduler,actions),())
        self.assertEqual(scheduler.decision_metadata['resizing']['e0']['status'],'blocked_ownership')

    def test_unrepresentable_quota_keeps_all_shapes_above_floor(self):
        context, scheduler, actions = self.provisional(count=2)
        stats = SimpleNamespace(
            fixed_core_count=9, preferred_ccg_mesh_shape=(3,3), is_placed=False,
            compiled_plan=SimpleNamespace(mesh_bounds=(3,3)), validate_execution_shape=lambda shape: None)
        for _, state, _, _ in actions.values():
            state.compiled_workload = SimpleNamespace(get_kernel_stats=lambda kernel_id: stats)
        mappings = scheduler._ready_kernel_mappings(tuple(actions), actions, context)
        # A five-core floor is unrepresentable in 3x3, so both six-core shapes survive.
        self.assertEqual(list(mappings.values()), [((2,3),(3,2))]*2)
        info = scheduler.decision_metadata['resizing']['e0']
        self.assertEqual((info['sharing_quota'],info['minimum_core_count'],info['search_start_count']), (5,5,6))

    def test_threshold_one_disables_capacity_fallback(self):
        context,scheduler,actions=self.provisional(count=1,scheduler=SpatialScheduler(resize_threshold=1))
        context.ccg_kernel_vacancy[int(self.mesh[0,0])]=False
        scheduler.ledger.rebuild(context)
        self.assertEqual(self.generate(context,scheduler,actions),())
        self.assertEqual(scheduler._ready_kernel_mappings(tuple(actions),actions,context)['e0'],((4,2),))

    def test_search_window_and_manual_mesh_are_authoritative(self):
        context,scheduler,actions=self.provisional(count=4,scheduler=SpatialScheduler(candidate_window=2))
        actions['e0'][1].compiled_workload=self.workload(manual=self.mesh[:2,:])
        plan=self.generate(context,scheduler,actions)
        self.assertEqual([key for key,_ in plan],['e0','e1'])
        self.assertEqual([mapped.mesh.size for _,mapped in plan],[4,4])
        np.testing.assert_array_equal(plan[0][1].mesh,self.mesh[:2,:])

    def test_domains_and_original_running_weights(self):
        context,scheduler,actions=self.provisional(count=2)
        dma=tuple(context.dma_tile_ids)
        left=MeshSchedulingDomain('left',self.mesh[:2,:],dma)
        right=MeshSchedulingDomain('right',self.mesh[2:,:],dma)
        actions['e0']=(actions['e0'][0],actions['e0'][1],left,None)
        actions['e1']=(actions['e1'][0],actions['e1'][1],right,None)
        scheduler.ledger.active_kernels['running']=SimpleNamespace(owned_core_ids=(int(self.mesh[0,0]),))
        scheduler._kernel_resize_demands['running']=(tuple(int(c) for c in left.ccg_tile_mesh.flat),8)
        scheduler._ready_kernel_mappings(tuple(actions),actions,context)
        info=scheduler.decision_metadata['resizing']
        self.assertEqual([info[k]['minimum_core_count'] for k in actions],[4,4])
        # Use a lower threshold here to expose original weight versus actual ownership.
        scheduler.resize_threshold=.1
        scheduler._ready_kernel_mappings(tuple(actions),actions,context)
        info=scheduler.decision_metadata['resizing']
        self.assertEqual([info[k]['sharing_quota'] for k in actions],[2,4])
        del scheduler.ledger.active_kernels['running']
        del scheduler._kernel_resize_demands['running']
        scheduler._ready_kernel_mappings(tuple(actions),actions,context)
        self.assertEqual(scheduler.decision_metadata['resizing']['e0']['sharing_quota'],4)

    def test_arrival_waits_without_resizing_existing_kernel(self):
        runtime=SpatialRuntime(self.device,scheduler=SpatialScheduler())
        for i in range(2): runtime.submit(self.workload(),workload_id=f'w{i}')
        runtime.submit(self.workload(),workload_id='later',arrival_cycle=1)
        self.assertEqual(runtime.run(collect_jobs=False),3)
        logs=[state.kernel_log[0] for state in runtime.workloads]
        self.assertEqual([log.placement.core_mesh.size for log in logs],[4,4,4])
        self.assertGreater(logs[2].dispatch_cycle,1)
        self.assertEqual(logs[0].dispatch_cycle,0)

    def test_intrinsically_incompatible_domain_raises_instead_of_waiting(self):
        context,scheduler,actions=self.provisional(count=1)
        tiny=MeshSchedulingDomain('tiny',self.mesh[:1,:],tuple(context.dma_tile_ids))
        action,state,_,key=actions['e0']; actions['e0']=(action,state,tiny,key)
        with self.assertRaisesRegex(ValueError,'No threshold-compliant'):
            self.generate(context,scheduler,actions)

    def test_prepare_and_commit_cannot_bypass_threshold(self):
        context,scheduler,actions=self.provisional(count=2)
        plan=self.generate(context,scheduler,actions)
        scheduler.resize_threshold=1
        with self.assertRaisesRegex(ValueError,'compiled mapping'):
            commit_spatial_plan(plan,actions,context,{},scheduler)
        self.assertTrue(all(context.ccg_kernel_vacancy.values()))

    def test_failed_materialization_removes_pending_resize_demands(self):
        scheduler = SpatialScheduler(resize_for_ready_kernels=True)
        runtime = SpatialRuntime(self.device, scheduler=scheduler)
        workload = self.workload()
        runtime.submit(workload, workload_id="rejected")
        with patch.object(runtime.kernel_materializer, "materialize_kernel", side_effect=RuntimeError("rejected job")):
            with self.assertRaisesRegex(RuntimeError, "rejected job"):
                runtime.run(collect_jobs=False)
        self.assertFalse(scheduler._kernel_resize_demands)
        self.assertFalse(scheduler._pending_contributions)
        self.assertFalse(scheduler.ledger.active_kernels)
        self.assertTrue(all(runtime._device_rt_context.ccg_kernel_vacancy.values()))
        self.assertFalse(workload.get_kernel_stats("kernel.0").is_placed)

    def test_reduced_mappings_execute_for_every_kernel_family(self):
        def tensor(shape, tile):
            return MeshTensorDescriptor(shape, tile, torch.bfloat16).to_device_memory()

        kernels = {
            "linear": MESH_KERNEL_LINEAR(
                tensor((4, 8), (4, 4)), tensor((8, 8), (4, 4)),
                tensor((4, 8), (4, 4))),
            "conv2d": MESH_KERNEL_CONV2D(
                tensor((1, 4, 4, 4), (1, 1, 2, 4)),
                tensor((1, 1, 4, 4), (1, 1, 4, 4)),
                tensor((1, 4, 4, 4), (1, 1, 2, 4))),
            "pool": MESH_KERNEL_POOL2D(
                tensor((1, 4, 4, 4), (1, 1, 2, 4)),
                tensor((1, 4, 4, 4), (1, 1, 2, 4)),
                kernel_size=3, stride=1, padding=1, mode="max"),
            "sdpa": MESH_KERNEL_SDPA(
                tensor((1, 1, 8, 8), (1, 1, 4, 8)),
                tensor((1, 1, 8, 8), (1, 1, 4, 8)),
                tensor((1, 1, 8, 8), (1, 1, 4, 8)),
                tensor((1, 1, 8, 8), (1, 1, 4, 8)),
                q_chunk_size=4, kv_chunk_size=4, max_cores_per_head=2),
            "elementwise": MESH_KERNEL_ELEMENTWISE(
                tensor((4, 8), (4, 4)), tensor((4, 8), (4, 4))),
            "reduction": MESH_KERNEL_REDUCTION(
                tensor((4, 8), (4, 4)), tensor((4, 1), (4, 1))),
            "memcopy": MESH_KERNEL_MEMCOPY(
                tensor((4, 8), (4, 4)), tensor((4, 8), (4, 4))),
        }
        for name, kernel in kernels.items():
            with self.subTest(kernel=name):
                self.setUp()
                runtime = SpatialRuntime(self.device, scheduler=SpatialScheduler(
                    resize_for_ready_kernels=True))
                for index in range(8):
                    compiler = SpatialCompiler(sizing_policy="largest_useful")
                    compiler.add_kernel(kernel)
                    workload = compiler.compile(self.desc)
                    self.assertGreater(workload.get_kernel_stats("kernel.0").fixed_core_count, 1)
                    runtime.submit(workload, workload_id=f"w{index}")
                self.assertEqual(runtime.run(collect_jobs=False), 8)
                for state in runtime.workloads:
                    log = state.kernel_log[0]
                    self.assertGreaterEqual(log.placement.core_mesh.size, math.ceil(log.compiled_kernel.fixed_core_count * .5))
                    self.assertLessEqual(log.placement.core_mesh.size, log.compiled_kernel.fixed_core_count)

    def test_failed_commit_restores_reduced_placements_and_original_metadata(self):
        context, scheduler, actions = self.provisional()
        plan = self.generate(context, scheduler, actions)
        before_ccg = dict(context.ccg_kernel_vacancy)
        before_local = {owner: list(ranges) for owner, ranges in context.local_cache_vacancy.items()}
        before_memory = {owner: list(ranges) for owner, ranges in context.device_memory_vacancy.items()}
        original = scheduler._commit_kernel_plan
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            return False if calls == 2 else original(*args, **kwargs)

        with patch.object(scheduler, "_commit_kernel_plan", side_effect=fail_second):
            self.assertFalse(commit_spatial_plan(plan, actions, context, {}, scheduler))
        self.assertEqual(context.ccg_kernel_vacancy, before_ccg)
        self.assertEqual(context.local_cache_vacancy, before_local)
        self.assertEqual(context.device_memory_vacancy, before_memory)
        for _, state, _, _ in actions.values():
            stats = state.compiled_workload.get_kernel_stats("kernel.0")
            self.assertFalse(stats.is_placed)
            self.assertEqual(stats.fixed_core_count, 8)
        self.assertTrue(commit_spatial_plan(plan, actions, context, {}, scheduler))


if __name__ == '__main__':
    unittest.main()
