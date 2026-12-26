"""Domain-wide tensor storage without expanding computation ownership."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from neuromta.system.software.implementation import spatial_utils as su
from neuromta.system.software.utils.compiler_lib import CompiledKernelPlan
from neuromta.system.software.utils.descriptor import (
    MeshDeviceDescriptor, MeshMemoryType, MeshTensorDescriptor, TensorMemoryLayout,
)
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR
from neuromta.system.software.utils.runtime import MeshDeviceRuntimeWorkloadState
from neuromta.system.software.utils.runtime_utils import build_mesh_kernel
from neuromta.system.software.utils.scheduler import MeshKernelAIStats, MeshSchedulingDomain


class TensorPlacementExpansionTest(unittest.TestCase):
    def setUp(self):
        # Leave exactly 1 MiB per bank after the fixed execution buffers.
        self.device = MeshAccelerator(**MeshAcceleratorConfig.small(
            ccg_local_cache=1280 * 1024)).initialize()
        self.runtime = sequential.SequentialRuntime(self.device)
        self.materializer = self.runtime.kernel_materializer
        self.scheduler = self.materializer.scheduler
        self.context = self.runtime._device_rt_context
        self.mesh = self.device.get_ccg_tile_mesh()
        self.execution_mesh = self.mesh[:1]
        self.domain = self.scheduler._full_device_domain(self.context)

    def workload(self, shape=(1024, 2048), *, source=None, destination=None):
        source = (MeshTensorDescriptor(shape, (32, 32), torch.bfloat16).to_device_memory()
                  if source is None else source)
        destination = (MeshTensorDescriptor(shape, (32, 32), torch.bfloat16)
                       if destination is None else destination)
        compiler = sequential.SequentialCompiler(manual_ccg_tile_mesh=self.execution_mesh)
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, destination))
        workload = compiler.compile(MeshDeviceDescriptor(self.device))
        return workload, workload.get_kernel_stats('kernel.0')

    def plan(self, workload, stats, **options):
        options.setdefault('producer_sharding', False)
        return self.scheduler._plan_tensor_placements(
            self.context, workload, stats.kernel_desc, self.execution_mesh, {},
            options.pop('domain', self.domain), **options)

    def storage(self, workload, stats, planned, index=1):
        descriptor = (stats.kernel_desc.input_tensors + stats.kernel_desc.output_tensors)[index]
        return dict(planned[0])[workload.get_tensor_stats(descriptor)]

    def test_mesh_fit_preserves_existing_placement_and_skips_domain_retry(self):
        workload, stats = self.workload((128, 128))
        with patch.object(self.context, 'plan_tensor_storage', wraps=self.context.plan_tensor_storage) as allocator:
            planned = self.plan(workload, stats, producer_sharding=True)
        local_calls = [call for call in allocator.call_args_list if call.kwargs['local']]
        self.assertEqual(len(local_calls), 1)
        placement = self.storage(workload, stats, planned)
        self.assertTrue(set(placement.owner_ids).issubset(self.execution_mesh.flat))
        self.assertEqual(placement.layout, TensorMemoryLayout.WIDTH_SHARDED)

    def test_four_mib_retries_whole_storage_over_all_eight_banks(self):
        workload, stats = self.workload()
        before = deepcopy(self.context.local_cache_vacancy)
        ownership = dict(self.context.ccg_kernel_vacancy)
        with patch.object(CompiledKernelPlan, 'materialize_group', side_effect=AssertionError('command expansion')), \
             patch.object(self.context, 'plan_tensor_storage', wraps=self.context.plan_tensor_storage) as allocator:
            planned = self.plan(workload, stats)
        placement = self.storage(workload, stats, planned)
        self.assertEqual(placement.mem_type, MeshMemoryType.LOCAL_CACHE)
        self.assertEqual(placement.layout, TensorMemoryLayout.INTERLEAVED)
        self.assertEqual(placement.owner_ids, tuple(self.mesh.flat))
        self.assertEqual(placement.extent_bytes, 512 * 1024)
        local_calls = [call for call in allocator.call_args_list if call.kwargs['local']]
        self.assertEqual([call.args[1] for call in local_calls],
                         [self.execution_mesh.flatten().tolist(), self.mesh.flatten().tolist()])
        self.assertEqual(before, self.context.local_cache_vacancy)
        self.assertEqual(ownership, self.context.ccg_kernel_vacancy)
        self.assertFalse(any(t.is_placed for t in workload.tensor_stats_map.values()))

    def test_interleaving_retains_tile_count_and_padding_rules(self):
        for tile_count, capacity in ((3, 2048), (11, 4096)):
            with self.subTest(tiles=tile_count):
                workload, stats = self.workload((32, 32 * tile_count))
                vacancy = {core: [(ranges[0][0], ranges[0][0] + capacity)]
                           for core, ranges in self.context.local_cache_vacancy.items()}
                planned = self.plan(workload, stats, local_vacancy_snapshot=vacancy)
                placement = self.storage(workload, stats, planned)
                self.assertEqual(placement.owner_ids, tuple(self.mesh.flat)[:min(tile_count, self.mesh.size)])
                self.assertEqual(placement.extent_bytes, capacity)

    def test_unallocated_input_gets_the_same_domain_retry(self):
        source = MeshTensorDescriptor((1024, 2048), (32, 32), torch.bfloat16)
        destination = MeshTensorDescriptor(source.shape, source.tile_shape, source.dtype).to_device_memory()
        workload, stats = self.workload(source=source, destination=destination)
        planned = self.plan(workload, stats)
        self.assertEqual(self.storage(workload, stats, planned, 0).owner_ids, tuple(self.mesh.flat))
        self.assertEqual(self.storage(workload, stats, planned).mem_type, MeshMemoryType.DEVICE_MEMORY)

    def test_view_uses_root_extent_and_reuses_one_allocation(self):
        root = MeshTensorDescriptor((1024, 2048), (32, 32), torch.bfloat16)
        view = MeshTensorDescriptor((512, 2048), (32, 32), torch.bfloat16).bind_view(
            root, 'slice', ((0, 0), (0, 0)))
        destination = MeshTensorDescriptor(view.shape, view.tile_shape, view.dtype).to_device_memory()
        workload, stats = self.workload(source=view, destination=destination)
        planned = self.plan(workload, stats)
        placements = dict(planned[0])
        placement = placements[workload.get_tensor_stats(root)]
        self.assertIs(placement, placements[workload.get_tensor_stats(view)])
        self.assertEqual(placement.owner_ids, tuple(self.mesh.flat))
        self.assertEqual(sum(bank.size for bank in placement.iter_allocations()), root.get_size())
        self.assertEqual(sum(bank.mem_type == MeshMemoryType.LOCAL_CACHE for bank in planned[1]), 8)

    def test_provisional_storage_is_reused_without_migration(self):
        workload, stats = self.workload()
        first = self.plan(workload, stats)
        with patch.object(self.context, 'plan_tensor_storage', side_effect=AssertionError('reallocation')):
            second = self.plan(workload, stats, existing_placements=dict(first[0]))
        self.assertEqual(second, ((), (), ()))

    def test_virtual_domain_expands_within_its_own_banks_only(self):
        workload, stats = self.workload()
        domain = MeshSchedulingDomain('partition', self.mesh[:2], self.domain.dma_ids)
        placement = self.storage(workload, stats, self.plan(workload, stats, domain=domain))
        self.assertEqual(placement.owner_ids, tuple(domain.ccg_tile_mesh.flat))
        self.assertEqual(placement.extent_bytes, 1024 * 1024)
        # Other-domain space cannot compensate for a short bank in this domain.
        self.context.local_cache_vacancy[int(self.mesh[1, 0])] = []
        placement = self.storage(workload, stats, self.plan(workload, stats, domain=domain))
        self.assertEqual(placement.mem_type, MeshMemoryType.DEVICE_MEMORY)

    def test_short_bank_retries_remaining_banks_without_partial_reservation(self):
        workload, stats = self.workload()
        self.context.local_cache_vacancy[int(self.mesh[-1, -1])] = []
        before = deepcopy(self.context.local_cache_vacancy)
        placement = self.storage(workload, stats, self.plan(workload, stats))
        self.assertEqual(placement.mem_type, MeshMemoryType.LOCAL_CACHE)
        self.assertEqual(placement.owner_ids, tuple(self.mesh.flat)[:-1])
        self.assertEqual(placement.extent_bytes, 293 * 2048)
        self.assertEqual(before, self.context.local_cache_vacancy)

    def test_insufficient_remaining_capacity_still_falls_back_to_dram(self):
        workload, stats = self.workload()
        for core in self.mesh[1:].flat:
            self.context.local_cache_vacancy[int(core)] = []
        before = deepcopy(self.context.local_cache_vacancy)
        placement = self.storage(workload, stats, self.plan(workload, stats))
        self.assertEqual(placement.mem_type, MeshMemoryType.DEVICE_MEMORY)
        self.assertEqual(before, self.context.local_cache_vacancy)

    def test_domain_missing_cell_is_not_a_storage_bank(self):
        workload, stats = self.workload()
        domain_mesh = self.mesh.copy()
        excluded = int(domain_mesh[-1, -1])
        domain_mesh[-1, -1] = -1
        domain = MeshSchedulingDomain('missing', domain_mesh, self.domain.dma_ids)
        placement = self.storage(workload, stats, self.plan(workload, stats, domain=domain))
        self.assertEqual(placement.owner_ids, tuple(int(core) for core in domain_mesh.flat if core >= 0))
        self.assertNotIn(excluded, placement.owner_ids)

    def test_local_and_dram_policies_keep_their_existing_restrictions(self):
        workload, stats = self.workload()
        # Both operands need local space under a forced-local policy.
        self.context.local_cache_vacancy[int(self.mesh[-1, -1])] = []
        before = deepcopy(self.context.local_cache_vacancy)
        with patch.object(self.context, 'plan_tensor_storage', wraps=self.context.plan_tensor_storage) as allocator:
            self.assertIsNone(self.plan(workload, stats, memory_policy='local'))
        self.assertTrue(all(call.kwargs['local'] for call in allocator.call_args_list))
        self.assertEqual(before, self.context.local_cache_vacancy)
        with patch.object(self.context, 'plan_tensor_storage', wraps=self.context.plan_tensor_storage) as allocator:
            planned = self.plan(workload, stats, memory_policy='dram')
        self.assertTrue(all(not call.kwargs['local'] for call in allocator.call_args_list))
        self.assertEqual(self.storage(workload, stats, planned).mem_type, MeshMemoryType.DEVICE_MEMORY)

    def test_equal_mesh_and_domain_still_retry_interleaving_after_shard_failure(self):
        workload, stats = self.workload((128, 128))
        domain = MeshSchedulingDomain('same', self.execution_mesh, self.domain.dma_ids)
        original = self.context.plan_tensor_storage

        def allocator(descriptor, banks, **options):
            if options.get('layout', TensorMemoryLayout.INTERLEAVED) != TensorMemoryLayout.INTERLEAVED:
                return None
            return original(descriptor, banks, **options)

        with patch.object(self.context, 'plan_tensor_storage', side_effect=allocator):
            planned = self.plan(workload, stats, domain=domain, producer_sharding=True)
        placement = self.storage(workload, stats, planned)
        self.assertEqual(placement.layout, TensorMemoryLayout.INTERLEAVED)
        self.assertEqual(placement.owner_ids, tuple(self.execution_mesh.flat))

    def test_busy_compute_banks_commit_and_release_independently(self):
        workload, stats = self.workload()
        for core in self.mesh[1:].flat:
            self.context.ccg_kernel_vacancy[int(core)] = False
        memory_before = deepcopy(self.context.local_cache_vacancy)
        ownership_before = dict(self.context.ccg_kernel_vacancy)
        planned = self.plan(workload, stats)
        candidate = MeshKernelAIStats(0., self.execution_mesh, *planned)
        self.assertTrue(self.scheduler._commit_kernel_plan(self.context, stats, candidate, {}))
        self.assertFalse(any(self.context.ccg_kernel_vacancy.values()))
        memory_committed = deepcopy(self.context.local_cache_vacancy)
        state = MeshDeviceRuntimeWorkloadState('test', workload)
        self.materializer.release_kernel(state, 'kernel.0')
        self.assertEqual(memory_committed, self.context.local_cache_vacancy)
        self.assertEqual(ownership_before, self.context.ccg_kernel_vacancy)
        for descriptor in stats.kernel_desc.input_tensors + stats.kernel_desc.output_tensors:
            self.materializer.release_tensor(state, workload.get_tensor_id(descriptor))
        self.assertEqual(memory_before, self.context.local_cache_vacancy)

    def test_commit_failure_restores_reservations_outside_execution_mesh(self):
        workload, stats = self.workload()
        planned = self.plan(workload, stats)
        memory_before = deepcopy(self.context.local_cache_vacancy)
        device_before = deepcopy(self.context.device_memory_vacancy)
        destination_stats = workload.get_tensor_stats(stats.kernel_desc.output_tensors[0])
        with patch.object(destination_stats, 'place', side_effect=ValueError('rejected binding')):
            self.assertFalse(self.scheduler._commit_kernel_plan(
                self.context, stats, MeshKernelAIStats(0., self.execution_mesh, *planned), {}))
        self.assertEqual(memory_before, self.context.local_cache_vacancy)
        self.assertEqual(device_before, self.context.device_memory_vacancy)
        self.assertTrue(all(self.context.ccg_kernel_vacancy.values()))
        self.assertFalse(any(t.is_placed for t in workload.tensor_stats_map.values()))

    def test_spatial_inventory_reserves_domain_banks_and_updates_locality(self):
        scheduler = spatial.SpatialScheduler(resize_for_ready_kernels=False)
        scheduler.bind_runtime_context(self.context)
        inventory = su.SpatialTensorInventory.from_runtime(self.context, self.domain, scheduler)
        working = scheduler.ledger.state
        before = deepcopy(self.context.local_cache_vacancy)
        regions = []
        for _ in range(2):
            workload, stats = self.workload()
            with patch.object(su._PhysicalTraffic, 'emit', autospec=True,
                              side_effect=su._PhysicalTraffic.emit) as emit:
                plan = su.prepare_spatial_kernel(workload, stats, self.execution_mesh, inventory, working)
            self.assertIsNotNone(plan)
            remote_st = sum(call.args[3] for call in emit.call_args_list
                            if call.args[1] in self.execution_mesh and call.args[2] in self.mesh[1:])
            self.assertEqual(remote_st, 3 * 1024 * 1024)
            placement = dict(plan.tensor_plan.tensor_placements)[
                workload.get_tensor_stats(stats.kernel_desc.output_tensors[0])]
            self.assertEqual(placement.owner_ids, tuple(self.mesh.flat))
            regions.append(tuple(placement.iter_allocations()))
            inventory.reserve(plan.tensor_plan)
            # A consumer sees every storage endpoint, not only producer cores.
            consumer = MESH_KERNEL_ELEMENTWISE(stats.kernel_desc.output_tensors[0],
                                               stats.kernel_desc.output_tensors[0])
            weights, _ = su._input_bank_weights(workload, consumer, inventory)
            expected = {tuple(self.device.icnt_context.core_id_to_coord(int(core))) for core in self.mesh.flat}
            self.assertEqual(set(weights), expected)
        for first, second in zip(*regions):
            self.assertEqual(first.owner_id, second.owner_id)
            self.assertLessEqual(first.addr + first.size, second.addr)
        self.assertEqual(before, self.context.local_cache_vacancy)


class TensorPlacementExecutionTest(unittest.TestCase):
    def test_prefetch_uses_only_remaining_execution_mesh_space(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small(
            ccg_local_cache=256 * 1024 + 16 * 1024)).initialize()
        runtime = sequential.SequentialRuntime(device)
        mesh = device.get_ccg_tile_mesh()[:1]
        context = runtime._device_rt_context
        materializer = runtime.kernel_materializer
        scheduler = materializer.scheduler
        source = MeshTensorDescriptor((32, 64), (32, 32), torch.bfloat16).to_device_memory()
        weight = MeshTensorDescriptor((1024, 64), (32, 32), torch.bfloat16).to_device_memory()
        destination = MeshTensorDescriptor((32, 1024), (32, 32), torch.bfloat16)
        compiler = sequential.SequentialCompiler(manual_ccg_tile_mesh=mesh)
        compiler.add_kernel(MESH_KERNEL_LINEAR(source, weight, destination))
        workload = compiler.compile(MeshDeviceDescriptor(device))
        stats = workload.get_kernel_stats('kernel.0')
        planned = scheduler._plan_tensor_placements(context, workload, stats.kernel_desc, mesh, {})
        self.assertTrue(scheduler._commit_kernel_plan(context, stats, MeshKernelAIStats(0., mesh, *planned), {}))
        placement = workload.get_tensor_stats(destination).tile_placement
        self.assertEqual(placement.owner_ids, tuple(device.get_ccg_tile_mesh().flat))
        kernel = build_mesh_kernel(context, workload, stats, materializer.mesh_kernel_class_map, prefetch=True)
        self.assertIsNotNone(kernel.prefetch_plan)
        for bank in kernel.prefetch_plan.allocated_banks:
            self.assertIn(bank.owner_id, mesh)
            self.assertTrue(any(start <= bank.addr and bank.addr + bank.size <= end
                                for start, end in context.local_cache_vacancy[bank.owner_id]))
            for reservation in placement.iter_allocations():
                if reservation.owner_id == bank.owner_id:
                    self.assertTrue(bank.addr >= reservation.addr + reservation.size
                                    or reservation.addr >= bank.addr + bank.size)

    def test_all_schedulers_execute_two_kernels_with_domain_storage_and_remote_reads(self):
        for module, name in ((sequential, 'Sequential'), (preemptive, 'Preemptive'),
                             (virtual, 'Virtual'), (spatial, 'Spatial')):
            with self.subTest(scheduler=name):
                device = MeshAccelerator(**MeshAcceleratorConfig.small(
                    ccg_local_cache=256 * 1024 + 16 * 1024)).initialize()
                mesh = device.get_ccg_tile_mesh()
                runtime = getattr(module, name + 'Runtime')(device)
                source = MeshTensorDescriptor((128, 256), (32, 32), torch.bfloat16).to_device_memory()
                tensors = [source] + [MeshTensorDescriptor(source.shape, source.tile_shape, source.dtype) for _ in range(2)]
                compiler = getattr(module, name + 'Compiler')(
                    enable_fusion=False, manual_ccg_tile_mesh=mesh[:1])
                for first, second in zip(tensors, tensors[1:]):
                    compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(first, second))
                workload = compiler.compile(MeshDeviceDescriptor(device))
                scheduler = runtime.kernel_materializer.scheduler
                context = runtime._device_rt_context
                before = deepcopy(context.local_cache_vacancy)
                captured = []
                original_builder = scheduler._build_kernel

                def build(*args, **kwargs):
                    kernel = original_builder(*args, **kwargs)
                    captured.append(kernel)
                    return kernel

                runtime.submit(workload)
                with patch.object(scheduler, '_build_kernel', side_effect=build):
                    self.assertEqual(runtime.run(collect_jobs=False), 2)
                self.assertEqual(len(captured), 2)
                self.assertTrue(all(kernel.core_ids == tuple(mesh[:1].flat) for kernel in captured))
                ccg_ids = set(mesh.flat)
                for kernel in captured:
                    remote = [(a, b, count) for a, b, count in kernel.iter_transfers()
                              if a in ccg_ids and b in ccg_ids and a != b]
                    self.assertGreater(sum(count for _, _, count in remote), 0)
                self.assertEqual(device.mem_context.simulator._scheduled_write_bytes, 0)
                self.assertEqual(device.mem_context.simulator._scheduled_read_bytes, source.get_size())
                self.assertEqual(before, context.local_cache_vacancy)
                self.assertTrue(all(context.ccg_kernel_vacancy.values()))


if __name__ == '__main__':
    unittest.main()
