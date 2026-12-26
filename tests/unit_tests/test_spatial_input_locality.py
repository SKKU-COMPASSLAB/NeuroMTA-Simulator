"""Bank-only locality, additive placement costs and real dispatch contracts."""

from copy import deepcopy
from types import SimpleNamespace
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.spatial import SpatialCompiler, SpatialRuntime, SpatialScheduler, SpatialPolicy, SpatialWeights
from neuromta.system.software.implementation import spatial_utils as su
from neuromta.system.software.utils.compiler import MeshDeviceCompiledWorkload, MeshDeviceCompiledTensorStats
from neuromta.system.software.utils.compiler_lib import CompiledKernelPlan
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor, MeshMemoryType
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


class SpatialInputLocalityTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        self.runtime = SpatialRuntime(self.device)
        self.scheduler = self.runtime.kernel_materializer.scheduler
        self.context = self.runtime._device_rt_context
        self.scheduler.bind_runtime_context(self.context)
        self.state = self.scheduler.ledger.state.copy()
        self.mesh = self.device.get_ccg_tile_mesh()
        self.domain = self.scheduler._full_device_domain(self.context)
        self.inventory = su.SpatialTensorInventory.from_runtime(self.context, self.domain, self.scheduler)

    def tensor(self, shape=(4,4), *, dram=False):
        result = MeshTensorDescriptor(shape, (2,2), torch.bfloat16)
        return result.to_device_memory() if dram else result

    def inputs(self, *tensors):
        workload = MeshDeviceCompiledWorkload()
        for index, tensor in enumerate(dict.fromkeys(tensors)):
            workload.add_tensor_stats(str(index), tensor)
        return workload, SimpleNamespace(input_tensors=tensors)

    def placement(self, tensor, owners, *, local=True):
        result = self.context.plan_tensor_storage(tensor, owners, local=local)
        self.assertIsNotNone(result)
        return result

    def point(self, core):
        return tuple(self.device.icnt_context.core_id_to_coord(int(core)))

    def stats(self, preferred=(2,2), manual=None):
        return SimpleNamespace(fixed_core_count=math.prod(preferred), compiled_plan=SimpleNamespace(mesh_bounds=self.mesh.shape),
            preferred_ccg_mesh_shape=preferred, validate_execution_shape=lambda shape: None,
            is_placed=manual is not None, ccg_tile_mesh=manual)

    def test_weights_are_independent_and_validated(self):
        self.assertEqual(SpatialWeights().locality, 1)
        self.assertEqual(SpatialWeights(noc=0, locality=1).locality, 1)
        for value in (True, None, "1", -1, math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SpatialWeights(locality=value)

    def test_bank_weights_follow_logical_input_bytes_and_actual_storage(self):
        a, b = self.tensor(), self.tensor((8,4))
        workload, desc = self.inputs(a,b,a)
        workload.get_tensor_stats(a).place(self.placement(a, [int(self.mesh[0,0])]))
        dma = self.domain.dma_ids[-1]
        # Actual DRAM placement overrides the tensor's LOCAL_CACHE preference.
        workload.get_tensor_stats(b).place(self.placement(b, [dma], local=False))
        weights, details = su._input_bank_weights(workload, desc, self.inventory)
        self.assertEqual(weights, {self.point(self.mesh[0,0]):2*a.get_size(), self.point(dma):b.get_size()})
        self.assertEqual(details, {"fallback_inputs":0,"unknown_inputs":0,"endpoint_count":2})

    def test_provisional_root_and_persistent_sources_precede_fallback(self):
        root = self.tensor()
        view = self.tensor().bind_view(root, "reshape")
        workload, desc = self.inputs(view,root)
        first = self.placement(root, [int(self.mesh[0,0])])
        second = self.placement(root, [int(self.mesh[-1,-1])])
        workload.get_tensor_stats(root).place(first)
        self.inventory.provisional_placements[workload.get_tensor_stats(root)] = second
        weights, _ = su._input_bank_weights(workload, desc, self.inventory)
        self.assertEqual(weights, {self.point(self.mesh[-1,-1]):root.get_size()+view.get_size()})
        root.as_persistent("state")
        workload.get_tensor_stats(root).unplace()
        self.inventory.provisional_placements.clear()
        self.inventory.persistent_placements["state"] = MeshDeviceCompiledTensorStats(root).place(first)
        weights, _ = su._input_bank_weights(workload, desc, self.inventory)
        self.assertEqual(weights, {self.point(self.mesh[0,0]):2*root.get_size()})

    def test_unplaced_dram_uses_only_domain_dma_and_local_input_is_skipped(self):
        a, b = self.tensor(dram=True), self.tensor()
        workload, desc = self.inputs(a,b)
        self.inventory.domain = MeshSchedulingDomain("half", self.mesh, self.domain.dma_ids[:2])
        weights, details = su._input_bank_weights(workload, desc, self.inventory)
        self.assertEqual(weights, {self.point(d):a.get_size()/2 for d in self.domain.dma_ids[:2]})
        self.assertEqual((details['fallback_inputs'],details['unknown_inputs']), (1,1))

    def test_sources_and_distances_do_not_allocate_or_resolve_tiles(self):
        a = self.tensor(dram=True)
        workload, desc = self.inputs(a)
        before = deepcopy(self.context.local_cache_vacancy), deepcopy(self.context.device_memory_vacancy)
        with patch.object(self.context, 'plan_tensor_storage', side_effect=AssertionError('allocate')), \
             patch.object(MeshDeviceCompiledTensorStats, 'resolve_tile', side_effect=AssertionError('tile')), \
             patch.object(CompiledKernelPlan, 'materialize_group', side_effect=AssertionError('command')):
            weights, _ = su._input_bank_weights(workload, desc, self.inventory)
            distance = su.build_input_distance_map(self.state.spec, self.domain, weights)
        self.assertEqual(before, (self.context.local_cache_vacancy,self.context.device_memory_vacancy))
        self.assertFalse(workload.get_tensor_stats(a).is_placed)
        for position, core in np.ndenumerate(self.mesh):
            expected = sum(w*sum(abs(x-y) for x,y in zip(self.point(core),p)) for p,w in weights.items())/sum(weights.values())
            self.assertAlmostEqual(distance[position], expected)

    def test_actual_dram_address_is_resolved_to_dma_endpoint(self):
        tensor = self.tensor(dram=True)
        workload, desc = self.inputs(tensor)
        dma = self.domain.dma_ids[-1]
        placement = self.placement(tensor, [dma], local=False)
        workload.get_tensor_stats(tensor).place(placement)
        with patch.object(self.device.mem_context, 'get_dma_id_with_address', wraps=self.device.mem_context.get_dma_id_with_address) as lookup:
            weights, _ = su._input_bank_weights(workload, desc, self.inventory)
        lookup.assert_called_once_with(placement.bank_origins[0]+placement.base_offset)
        self.assertEqual(weights, {self.point(dma):tensor.get_size()})

    def test_source_outside_domain_is_not_silently_ignored(self):
        tensor = self.tensor()
        workload, desc = self.inputs(tensor)
        workload.get_tensor_stats(tensor).place(self.placement(tensor,[int(self.mesh[-1,-1])]))
        self.inventory.domain = MeshSchedulingDomain("first",self.mesh[:1],self.domain.dma_ids)
        with self.assertRaisesRegex(ValueError, 'outside'):
            su._input_bank_weights(workload,desc,self.inventory)
        workload.get_tensor_stats(tensor).place(self.placement(tensor,[self.domain.dma_ids[-1]],local=False))
        self.inventory.domain = MeshSchedulingDomain("dma",self.mesh,self.domain.dma_ids[:1])
        with self.assertRaisesRegex(ValueError, 'DMA outside'):
            su._input_bank_weights(workload,desc,self.inventory)

    def test_empty_and_missing_domain_cells(self):
        mesh = self.mesh.copy();mesh[1,0] = -1
        domain = MeshSchedulingDomain("hole",mesh,self.domain.dma_ids)
        self.assertFalse(su.build_input_distance_map(self.state.spec,domain,{}).any())
        distance = su.build_input_distance_map(self.state.spec,domain,{self.point(self.mesh[0,0]):1})
        self.assertEqual(distance[1,0],0)
        self.assertGreater(distance[-1,-1],0)

    def test_combined_prefix_matches_exhaustive_search_and_preserves_noc_weight(self):
        rng = np.random.default_rng(19)
        self.state.weights = SpatialWeights(noc=2,locality=.7)
        stats = self.stats()
        shapes = tuple(su.iter_spatial_mesh_shapes((2,2),2,self.mesh.shape))
        for _ in range(20):
            self.state.U[:] = 2*rng.random(self.mesh.shape)
            self.state.B[:] = rng.random(self.mesh.shape) < .15
            distance = rng.random(self.mesh.shape)
            cost = 2*self.state.U/self.state.U.max() + .7*distance/distance.max()
            candidates = []
            for rank,(h,w) in enumerate(shapes):
                for y in range(self.mesh.shape[0]-h+1):
                    for x in range(self.mesh.shape[1]-w+1):
                        if not self.state.B[y:y+h,x:x+w].any():
                            candidates.append((-h*w,float(cost[y:y+h,x:x+w].sum()),rank,y,x))
            selected = su.select_spatial_mesh(self.state,stats,self.domain,input_distance=distance)
            if not candidates:
                self.assertIsNone(selected)
            else:
                _,score,rank,y,x = min(candidates)
                self.assertEqual(selected[:2],(shapes[rank],(y,x)))
                self.assertAlmostEqual(selected[2],score)

    def test_locality_off_exactly_reproduces_existing_score(self):
        self.state.weights = SpatialWeights(locality=0)
        self.state.U[:] = np.arange(self.mesh.size).reshape(self.mesh.shape)/7
        original = su.select_spatial_mesh(self.state,self.stats(),self.domain)
        self.assertEqual(su.select_spatial_mesh(self.state,self.stats(),self.domain,input_distance=np.ones(self.mesh.shape)),original)
        self.state.weights = SpatialWeights(locality=1)
        self.assertEqual(su.select_spatial_mesh(self.state,self.stats(),self.domain),original)

    def test_distance_only_selects_near_bank_and_largest_area(self):
        self.state.weights = SpatialWeights(noc=0,locality=1)
        distance = su.build_input_distance_map(self.state.spec,self.domain,{self.point(self.mesh[-1,-1]):1})
        selected = su.select_spatial_mesh(self.state,self.stats(preferred=(1,2)),self.domain,input_distance=distance)
        self.assertEqual(math.prod(selected[0]),2)
        self.assertEqual(selected[1][0],self.mesh.shape[0]-1)
        self.assertEqual(selected[0],(1,2))
        # A smaller one-core window would have zero cost, but area still wins.
        self.assertGreater(selected[2],0)

    def test_exact_manual_mesh_is_not_changed_by_distance(self):
        self.state.weights = SpatialWeights(locality=1)
        stats = self.stats(manual=self.mesh[:2,:2])
        self.assertEqual(su.select_spatial_mesh(self.state,stats,self.domain,input_distance=np.ones(self.mesh.shape)),
                         ((2,2),(0,0),0.0))
        self.state.B[0,0] = True
        self.assertIsNone(su.select_spatial_mesh(self.state,stats,self.domain,input_distance=np.ones(self.mesh.shape)))

    def test_real_dispatch_and_disabled_fast_path(self):
        for weight in (0,1):
            self.setUp()
            scheduler = SpatialScheduler(spatial_policy=SpatialPolicy(weights=SpatialWeights(locality=weight)))
            runtime = SpatialRuntime(self.device,scheduler=scheduler)
            for index in range(4):
                compiler = SpatialCompiler(sizing_policy='largest_useful')
                source = MeshTensorDescriptor((64,64),(32,32),torch.bfloat16).to_device_memory()
                output = MeshTensorDescriptor((64,64),(32,32),torch.bfloat16)
                compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source,output))
                runtime.submit(compiler.compile(MeshDeviceDescriptor(self.device)),workload_id=f'w{index}')
            effect = None if weight else AssertionError('disabled locality queried sources')
            with patch.object(su,'_input_bank_weights', wraps=su._input_bank_weights,side_effect=effect) as sources:
                self.assertEqual(runtime.run(collect_jobs=False),4)
            self.assertEqual(sources.call_count>0,bool(weight))
            self.assertTrue(all(runtime._device_rt_context.ccg_kernel_vacancy.values()))
            self.assertFalse(scheduler.ledger.active_kernels)


if __name__ == '__main__':
    unittest.main()
