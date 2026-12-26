"""Compact storage rules, fragmented allocation, aliases, and execution paths."""
import copy
import itertools
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import (
    MeshDeviceRuntimeContext, mesh_tensor, mesh_narrow, mesh_relu,
)
from neuromta.system.software.utils.compiler import MeshDeviceCompiledTensorStats
from neuromta.system.software.utils.descriptor import (
    MeshDeviceDescriptor, MeshMemoryBankDescriptor, MeshMemoryDescriptor,
    MeshMemoryType, MeshTensorDescriptor, TensorMemoryLayout,
    TensorPlacementDescriptor,
)
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR, MESH_KERNEL_CONV2D,
    MESH_KERNEL_REDUCTION, MESH_KERNEL_MEMCOPY, MESH_KERNEL_SDPA,
)
from neuromta.system.software.utils.runtime_utils import build_mesh_kernel, plan_tensor_storage
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime


def memory(owners=(10, 11, 12, 13), *, origins=None, free=None, alignment=1, size=2**30):
    origins = origins or [0] * len(owners)
    return MeshMemoryDescriptor(MeshMemoryType.LOCAL_CACHE,
        [MeshMemoryBankDescriptor.LOCAL_CACHE(owner, origin, size) for owner, origin in zip(owners, origins)],
        free_ranges=free, alignment=alignment)


def tensor(shape=(128, 128), tile=(32, 32), **kwargs):
    return MeshTensorDescriptor(shape, tile, torch.bfloat16, **kwargs)


def changed_placement(placement, **changes):
    fields = vars(placement).copy()
    fields.update(changes)
    return TensorPlacementDescriptor(**fields)


class TensorMappingDescriptorTest(unittest.TestCase):
    def test_usable_subset_keeps_all_bank_first_fit_when_possible(self):
        desc = tensor((32, 256))
        mem = memory()
        expected = plan_tensor_storage(desc, mem)
        actual = plan_tensor_storage(desc, mem, allow_bank_subset=True)
        self.assertEqual(actual, expected)

    def test_subset_recalculates_extent_until_every_bank_fits(self):
        desc = tensor((32, 384))  # Twelve pages across progressively fewer banks.
        free = {owner: [(0, pages * 2048)] for owner, pages in zip((10, 11, 12, 13), (1, 3, 6, 6))}
        mem = memory(free=free)
        before = copy.deepcopy(mem.free_ranges)
        self.assertIsNone(plan_tensor_storage(desc, mem))
        actual = plan_tensor_storage(desc, mem, allow_bank_subset=True)
        self.assertEqual(actual.owner_ids, (12, 13))
        self.assertEqual(actual.extent_bytes, 6 * 2048)
        self.assertEqual(before, mem.free_ranges)
        for index in range(12):
            bank = actual.resolve_tile((0, index))
            self.assertIn(bank.owner_id, (12, 13))
            self.assertLess(bank.addr, 6 * 2048)

    def test_subset_handles_disjoint_offsets_and_prefers_more_banks(self):
        desc = tensor((32, 128))
        mem = memory((10, 11, 12), free={10: [(0, 8192), (16384, 20480)],
                                      11: [(16384, 20480)], 12: []})
        actual = plan_tensor_storage(desc, mem, allow_bank_subset=True)
        self.assertEqual(actual.owner_ids, (10, 11))
        self.assertEqual(actual.base_offset, 16384)
        self.assertEqual(actual.extent_bytes, 4096)
        # Aggregate capacity alone cannot give the two banks a common base.
        mem = memory((10, 11), free={10: [(0, 8192)], 11: [(8192, 16384)]})
        self.assertIsNone(plan_tensor_storage(desc, mem))
        actual = plan_tensor_storage(desc, mem, allow_bank_subset=True)
        self.assertEqual(actual.owner_ids, (10,))
        self.assertEqual(actual.base_offset, 0)

    def test_subset_skips_empty_prefix_when_tiles_are_fewer_than_banks(self):
        mem = memory(free={10: [], 11: [], 12: [(0, 2048)], 13: [(0, 2048)]})
        actual = plan_tensor_storage(tensor((32, 64)), mem, allow_bank_subset=True)
        self.assertEqual(actual.owner_ids, (12, 13))
        self.assertEqual(actual.extent_bytes, 2048)

    def test_subset_does_not_combine_fragmented_bytes_or_change_sharded_policy(self):
        desc = tensor((32, 256))
        mem = memory((10, 11), free={10: [(0, 4096), (8192, 12288)],
                                    11: [(0, 4096), (8192, 12288)]})
        self.assertIsNone(plan_tensor_storage(desc, mem, allow_bank_subset=True))
        mem = memory(free={10: [], 11: [(0, 8192)], 12: [(0, 8192)], 13: [(0, 8192)]})
        self.assertIsNone(plan_tensor_storage(desc, mem, layout=TensorMemoryLayout.HEIGHT_SHARDED,
                                             allow_bank_subset=True))

    def test_subset_matches_exhaustive_bank_choices_on_small_fragmented_memories(self):
        rng = random.Random(73)
        owners = (10, 11, 12, 13, 14)
        origins = [index * 65536 for index in range(len(owners))]
        for case in range(24):
            tile_count = rng.randrange(1, 17)
            desc = tensor((32, tile_count * 32))
            free = {}
            for owner, origin in zip(owners, origins):
                pages = sorted(index for index in range(8) if rng.random() < .65)
                ranges = []
                for index in pages:
                    start, end = origin + index * 4096 + 1, origin + (index + 1) * 4096
                    if ranges and ranges[-1][1] == start - 1:
                        ranges[-1] = ranges[-1][0], end
                    else:
                        ranges.append((start, end))
                free[owner] = ranges
            mem = memory(owners, origins=origins, free=free, alignment=128)
            original = plan_tensor_storage(desc, mem)
            actual = plan_tensor_storage(desc, mem, allow_bank_subset=True)
            if original is not None:
                self.assertEqual(actual, original)
                continue
            candidates = []
            for count in range(1, min(tile_count, len(owners)) + 1):
                for indices in itertools.combinations(range(len(owners)), count):
                    trial = memory(tuple(owners[i] for i in indices),
                                   origins=[origins[i] for i in indices], free=free, alignment=128)
                    placement = plan_tensor_storage(desc, trial)
                    if placement is not None:
                        candidates.append(placement)
            with self.subTest(case=case):
                if not candidates:
                    self.assertIsNone(actual)
                else:
                    expected = min(candidates, key=lambda p: (-len(p.owner_ids), p.base_offset, p.owner_ids))
                    self.assertEqual(actual, expected)

    def test_stats_placement_state_and_direct_coordinate_lookup(self):
        desc = tensor()
        stats = MeshDeviceCompiledTensorStats(desc)
        self.assertIsNone(stats.tile_placement)
        self.assertFalse(stats.is_placed)
        self.assertIsNone(stats.mem_type)
        with self.assertRaisesRegex(RuntimeError, 'unplaced'):
            stats[(0, 0)]
        placement = plan_tensor_storage(desc, memory())
        stats.place(placement)
        self.assertIs(stats._tile_placement, placement)
        self.assertTrue(stats.is_placed)
        self.assertEqual(stats.mem_type, placement.mem_type)
        self.assertEqual(stats[(2, 1)], placement.resolve_tile((2, 1)))
        for coord in ((4, 0), (0, -1), (1.5, 0), (0, 0, 0)):
            with self.subTest(coord=coord), self.assertRaises(IndexError):
                stats.resolve_tile(coord)
        stats.unplace()
        self.assertIsNone(stats.tile_placement)
        self.assertFalse(stats.is_placed)
        self.assertIsNone(stats.mem_type)

    def test_stats_reject_incompatible_storage_without_rebinding(self):
        desc = tensor()
        placement = plan_tensor_storage(desc, memory())
        stats = MeshDeviceCompiledTensorStats(desc).place(placement)
        other = plan_tensor_storage(tensor((64, 64)), memory())
        with self.assertRaisesRegex(ValueError, 'geometry'):
            stats.place(other)
        with self.assertRaisesRegex(TypeError, 'TensorPlacementDescriptor'):
            stats.place({(0, 0): stats[(0, 0)]})
        self.assertIs(stats.tile_placement, placement)

    def test_layouts_and_documented_addresses(self):
        desc = tensor()
        free = {owner: [(0x1000, 2**30)] for owner in (10, 11, 12, 13)}
        mem = memory(free=free)
        for layout, shard, bank, address in (
                (TensorMemoryLayout.INTERLEAVED, None, 11, 0x2000),
                (TensorMemoryLayout.HEIGHT_SHARDED, (1, 4), 12, 0x1800),
                (TensorMemoryLayout.WIDTH_SHARDED, (4, 1), 11, 0x2000),
                (TensorMemoryLayout.BLOCK_SHARDED, (2, 2), 12, 0x1800)):
            with self.subTest(layout=layout):
                placement = plan_tensor_storage(desc, mem, layout=layout, shard_shape=shard, allocation_id=100)
                self.assertEqual(placement.owner_ids, (10, 11, 12, 13))
                self.assertEqual(placement.bank_origins, (0, 0, 0, 0))
                copied = copy.deepcopy(placement)
                self.assertEqual(placement, copied)
                mapped = MeshDeviceCompiledTensorStats(desc).place(placement)
                self.assertEqual((mapped[(2, 1)].owner_id, mapped[(2, 1)].addr), (bank, address))
                for coord in desc.get_tile_coords():
                    self.assertEqual(mapped[coord], MeshDeviceCompiledTensorStats(desc).place(copied)[coord])
                self.assertEqual(len(tuple(placement.iter_allocations())), 4)

    def test_reserved_nd_padding_and_aligned_stride(self):
        desc = tensor((2, 3, 5), (1, 2, 3), reserved_shape=(3, 6, 9))
        mem = memory((10, 11), alignment=64)
        placement = plan_tensor_storage(desc, mem)
        self.assertEqual((placement.tile_rows, placement.tile_cols), (9, 3))
        self.assertEqual(placement.tile_bytes, 12)
        self.assertEqual(placement.page_stride_bytes, 64)
        mapped = MeshDeviceCompiledTensorStats(desc).place(placement)
        self.assertEqual(placement.tile_rows * placement.tile_cols, 27)
        self.assertEqual(mapped[(1, 1, 0)].addr, 6 * 64)
        self.assertEqual(mapped[(1, 1, 0)].size, 12)
        with self.assertRaises(IndexError):
            mapped[(3, 0, 0)]
        with self.assertRaises(TypeError):
            mapped[(0, 0, 0)] = None

    def test_large_mapping_has_no_tile_table(self):
        desc = tensor((1024 * 32, 1024 * 32))
        placement = plan_tensor_storage(desc, memory(size=2**32))
        with patch.object(desc, 'get_tile_coords', side_effect=AssertionError('eager tile list')):
            stats = MeshDeviceCompiledTensorStats(desc).place(placement)
            self.assertIsInstance(stats._tile_placement, TensorPlacementDescriptor)
            self.assertEqual(len(stats.placement_descriptor.owner_ids), 4)
            self.assertIs(stats.placement_descriptor, placement)
            self.assertIsNotNone(stats.resolve_tile((1000, 1000)))

    def test_invalid_bank_metadata_and_geometry(self):
        placement = plan_tensor_storage(tensor(), memory())
        for changes in (
                {'owner_ids': ()}, {'owner_ids': (10, 10, 12, 13)},
                {'bank_origins': (0,)}, {'bank_origins': (0, 0, -1, 0)},
                {'owner_ids': (10, 11, 12, 13.5)}, {'tile_bytes': 0},
                {'page_stride_bytes': 1}, {'base_offset': -1},
                {'tile_rows': 1.5}, {'extent_bytes': 1},
                {'layout': TensorMemoryLayout.HEIGHT_SHARDED},
                {'shard_rows': 1}, {'mem_type': 'LOCAL_CACHE'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                changed_placement(placement, **changes)

    def test_direct_bank_metadata_is_immutable_and_preserves_order(self):
        owners, origins = [13, 10, 12], [8192, 16384, 24576]
        placement = plan_tensor_storage(tensor(), memory(owners, origins=origins))
        # Direct construction also snapshots caller-owned mutable sequences.
        copied = changed_placement(placement, owner_ids=owners, bank_origins=origins)
        owners[0], origins[0] = 999, 999
        self.assertEqual(copied.owner_ids, (13, 10, 12))
        self.assertEqual(copied.bank_origins, (8192, 16384, 24576))
        self.assertEqual(copied.snapshot_key(), placement.snapshot_key())
        self.assertEqual(copied.resolve_tile((0, 0)).addr, 8192)
        self.assertEqual(copied.resolve_tile((0, 1)).owner_id, 10)
        self.assertEqual(copied.resolve_tile((0, 1)).addr, 16384)
        self.assertEqual([bank.owner_id for bank in copied.iter_allocations()], [13, 10, 12])
        snapshot = copied.copy()
        copied.base_offset += 128
        self.assertNotEqual(snapshot.snapshot_key(), copied.snapshot_key())
        self.assertEqual(snapshot.resolve_tile((0, 0)).addr, 8192)

    def test_bank_addresses_and_handles_have_no_serialization_width_limit(self):
        huge = 1 << 80
        desc = tensor((32, 64))
        mem = memory((huge,), origins=(huge,), size=huge + 8192,
                     free={huge: [(2 * huge, 2 * huge + 8192)]})
        placement = plan_tensor_storage(desc, mem, allocation_id=huge)
        self.assertEqual(placement.allocation_id, huge)
        self.assertEqual(placement.base_offset, huge)
        self.assertEqual(placement.owner_ids, (huge,))
        self.assertEqual(MeshDeviceCompiledTensorStats(desc).place(placement)[(0, 1)].addr, 2 * huge + 2048)

    def test_shard_edges_and_column_major(self):
        desc = tensor((160, 96))  # 5x3 pages, four 3x2 padded shards
        placement = plan_tensor_storage(desc, memory(), layout=TensorMemoryLayout.BLOCK_SHARDED,
                                         shard_shape=(3, 2), column_major=True)
        self.assertEqual(placement.extent_bytes, 6 * 2048)
        self.assertEqual(MeshDeviceCompiledTensorStats(desc).place(placement)[(4, 0)].owner_id, 11)
        self.assertEqual(MeshDeviceCompiledTensorStats(desc).place(placement)[(0, 2)].owner_id, 12)
        stats = MeshDeviceCompiledTensorStats(desc).place(placement)
        addresses = {(stats[coord].owner_id, stats[coord].addr) for coord in desc.get_tile_coords()}
        self.assertEqual(len(addresses), 15)

    def test_fragmentation_requires_common_contiguous_base(self):
        desc = tensor((32, 128))
        free = {10: [(0, 2048), (4096, 6144)], 11: [(2048, 4096), (6144, 8192)]}
        before = copy.deepcopy(free)
        # Each bank has enough aggregate bytes, but neither has a two-page
        # contiguous slab and no common base exists. No per-page fallback.
        self.assertIsNone(plan_tensor_storage(desc, memory((10, 11), free=free)))
        self.assertEqual(free, before)
        origins = [2**55, 2**55 + 100000]
        free = {10: [(origins[0] + 65, origins[0] + 8192)],
                11: [(origins[1] + 129, origins[1] + 8192)]}
        placement = plan_tensor_storage(tensor((32, 64)), memory((10, 11), origins=origins, free=free, alignment=128))
        self.assertEqual(placement.base_offset, 256)  # integer alignment even above 2**53
        self.assertEqual(MeshDeviceCompiledTensorStats(tensor((32, 64))).place(placement)[(0, 1)].addr, origins[1] + 256)

    def test_affine_views_share_allocation_and_resolve_addresses(self):
        root = tensor()
        placement = plan_tensor_storage(root, memory(), allocation_id=7)
        transpose = tensor().bind_view(root, 'permute', ((1, 0),))
        sliced = tensor((64, 64)).bind_view(transpose, 'slice', ((1, 1), (32, 32)))
        expanded = tensor((3, 64, 64), (1, 32, 32)).bind_view(sliced, 'expand')
        for view in (root, transpose, sliced, expanded):
            mapping = MeshDeviceCompiledTensorStats(view).place(placement)
            offset, strides = view.tile_affine_view()
            self.assertIs(mapping.tile_placement, placement)
            for coord in view.get_tile_coords():
                linear = offset + sum(value * stride for value, stride in zip(coord, strides))
                self.assertEqual(mapping[coord], placement.resolve_tile(divmod(linear, placement.tile_cols)))
        bad_slice = tensor((96, 96)).bind_view(root, 'slice', ((0, 0), (1, 1)))
        self.assertTrue(bad_slice.requires_view_materialization)
        self.assertIsNone(bad_slice.tile_affine_view())
        reshape = tensor((64, 256)).bind_view(transpose, 'reshape')
        self.assertTrue(reshape.requires_view_materialization)

    def test_affine_view_rank_is_not_limited_by_a_fixed_header(self):
        root = tensor((32, 64))
        view = tensor((1,) * 8 + root.shape, (1,) * 8 + root.tile_shape).bind_view(root, 'expand')
        self.assertFalse(view.requires_view_materialization)
        placement = plan_tensor_storage(root, memory())
        self.assertEqual(len(view.tile_affine_view()[1]), 10)
        coord = (0,) * 8 + (0, 1)
        self.assertEqual(MeshDeviceCompiledTensorStats(view).place(placement)[coord], placement.resolve_tile((0, 1)))



class TensorMappingRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        self.runtime = SequentialRuntime(self.device)
        self.context = self.runtime._device_rt_context

    def test_slab_reservation_release_and_atomic_failure(self):
        desc = tensor((160, 96))
        stats = MeshDeviceCompiledTensorStats(desc)
        before = copy.deepcopy(self.context.local_cache_vacancy)
        self.assertTrue(self.runtime.kernel_materializer.place_tensor_stats(stats))
        placement = stats.placement_descriptor
        self.assertEqual(placement.owner_ids, tuple(self.context.ccg_tile_ids))
        self.assertEqual(placement.bank_origins, (0,) * len(placement.owner_ids))
        self.assertTrue(all(bank.addr >= self.context.ld_buffer_ptrs[bank.owner_id][1] + self.context.st_buffer_ptrs[bank.owner_id][1]
                            for bank in placement.iter_allocations()))
        after = copy.deepcopy(self.context.local_cache_vacancy)
        with self.assertRaises(ValueError):
            self.context.reserve_tensor_storage(placement)
        self.assertEqual(after, self.context.local_cache_vacancy)
        view = tensor((96, 160)).bind_view(desc, 'reshape')
        view_stats = MeshDeviceCompiledTensorStats(view).place(placement)
        self.runtime.kernel_materializer.release_tensor_stats(view_stats)
        self.assertEqual(after, self.context.local_cache_vacancy)
        self.runtime.kernel_materializer.release_tensor_stats(stats)
        self.assertEqual(before, self.context.local_cache_vacancy)

    def test_scheduler_uses_compact_root_and_shared_view(self):
        source = tensor((128, 128))
        view = tensor((64, 256)).bind_view(source, 'reshape')
        output = tensor((64, 256))
        compiler = SequentialCompiler()
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(view, output))
        workload = compiler.compile(MeshDeviceDescriptor(self.device))
        domain = MeshSchedulingDomain('device', self.device.get_ccg_tile_mesh(), tuple(self.context.dma_tile_ids))
        before = copy.deepcopy(self.context.local_cache_vacancy)
        result = self.runtime.kernel_materializer.scheduler._plan_tensor_placements(
            self.context, workload, workload.get_kernel_stats('kernel.0').kernel_desc,
            domain.ccg_tile_mesh, {}, domain)
        self.assertEqual(before, self.context.local_cache_vacancy)
        maps = dict(result[0])
        self.assertTrue(all(isinstance(mapping, TensorPlacementDescriptor) for mapping in maps.values()))
        self.assertIs(maps[workload.get_tensor_stats(source)],
                      maps[workload.get_tensor_stats(view)])
        self.assertEqual(len(result[1]), 2 * domain.ccg_tile_mesh.size)

    def test_producer_sharding_matches_linear_executor(self):
        source, weight, output = tensor(), tensor(), tensor()
        weight.as_weight()
        descriptor = MESH_KERNEL_LINEAR(source, weight, output)
        compiler = SequentialCompiler(manual_ccg_tile_mesh=self.device.get_ccg_tile_mesh()[:1, :2])
        compiler.add_kernel(descriptor)
        workload = compiler.compile(MeshDeviceDescriptor(self.device))
        stats = workload.get_kernel_stats('kernel.0')
        mesh = self.device.get_ccg_tile_mesh()[:1, :2]
        planned = self.runtime.kernel_materializer.scheduler._plan_tensor_placements(self.context, workload, descriptor, mesh, {})
        maps = dict(planned[0])
        layout = maps[workload.get_tensor_stats(output)].layout
        self.assertEqual(layout, TensorMemoryLayout.HEIGHT_SHARDED)
        kernel = build_mesh_kernel(self.context, workload, stats,
            self.runtime.kernel_materializer.mesh_kernel_class_map, core_mesh=mesh, tensor_placements=maps)
        output_map = MeshDeviceCompiledTensorStats(output).place(maps[workload.get_tensor_stats(output)])
        for core, groups in kernel._test_params["group_assignments"].items():
            for group_id in groups:
                for command in stats.compiled_plan.materialize_group(group_id).iter_commands():
                    if command.kind == "ST":
                        for ref, _ in command.outputs:
                            self.assertEqual(output_map[ref.coord].owner_id, core)

    def test_nonaffine_api_view_records_a_real_copy(self):
        with MeshDeviceRuntimeContext(self.device, (32, 32), torch.bfloat16, self.runtime) as api:
            with api.new_compiler_context(SequentialCompiler()):
                source = mesh_tensor(96, 96)
                sliced = mesh_narrow(source, 0, 1, 65)
                self.assertFalse(sliced.is_view)
                mesh_relu(sliced)
            self.assertEqual(len(self.runtime.workloads[0].compiled_workload.kernel_stats_map), 2)
            self.assertEqual(self.runtime.run(collect_jobs=False), 2)

    def test_weight_key_preserves_bank_order(self):
        desc = tensor().as_weight()
        materializer = self.runtime.kernel_materializer
        key = materializer._weight_residency_key
        owners = list(self.context.dma_tile_ids)
        self.assertNotEqual(key(desc, owners, [0]), key(desc, list(reversed(owners)), [0]))

    def test_weight_and_persistent_requests_share_one_root_allocation(self):
        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                runtime = SequentialRuntime(self.device)
                before = copy.deepcopy(runtime._device_rt_context.device_memory_vacancy)
                for _ in range(2):
                    source = tensor((32, 64)).to_device_memory()
                    if persistent:
                        source.as_persistent('shared-state')
                    else:
                        source.as_weight()
                        source.parameter_id = 'shared-weight'
                    compiler = SequentialCompiler()
                    compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, tensor((32, 64))))
                    runtime.submit(compiler.compile(MeshDeviceDescriptor(self.device)))
                self.assertEqual(runtime.run(collect_jobs=False), 2)
                states = runtime.workloads
                first = states[0].compiled_workload.get_tensor_stats('tensor.0')
                second = states[1].compiled_workload.get_tensor_stats('tensor.0')
                self.assertIs(first.placement_descriptor, second.placement_descriptor)
                if persistent:
                    self.assertEqual(runtime.deallocate_state(), 1)
                else:
                    self.assertEqual(runtime.deallocate_weights(states[0].compiled_workload), 0)
                    self.assertEqual(runtime.deallocate_weights(states[1].compiled_workload), 1)
                self.assertEqual(runtime._device_rt_context.device_memory_vacancy, before)

    def test_fragmented_local_cache_falls_back_to_compact_dram(self):
        owners = list(self.context.ccg_tile_ids[:2])
        # More aggregate local space than needed, but no two-page slab.
        self.context.local_cache_vacancy.update({owner: [(65536, 67584), (69632, 71680)] for owner in owners})
        stats = MeshDeviceCompiledTensorStats(tensor((32, 128)))
        local_before = copy.deepcopy(self.context.local_cache_vacancy)
        self.assertTrue(self.runtime.kernel_materializer.place_tensor_stats(stats, ccg_ids=owners))
        self.assertEqual(stats.mem_type, MeshMemoryType.DEVICE_MEMORY)
        self.assertIsNotNone(stats.placement_descriptor)
        self.assertEqual(local_before, self.context.local_cache_vacancy)


class TensorMappingExecutionTest(unittest.TestCase):
    @staticmethod
    def kernels():
        def t(shape, tile, weight=False):
            result = tensor(shape, tile)
            return result.as_weight() if weight else result
        return {
            'linear': MESH_KERNEL_LINEAR(t((4, 8), (4, 4)), t((8, 8), (4, 4), True), t((4, 8), (4, 4))),
            'conv2d': MESH_KERNEL_CONV2D(t((1, 4, 4, 4), (1, 1, 2, 4)),
                t((1, 1, 4, 4), (1, 1, 4, 4), True), t((1, 4, 4, 4), (1, 1, 2, 4))),
            'sdpa': MESH_KERNEL_SDPA(t((1, 1, 8, 8), (1, 1, 4, 8)),
                t((1, 1, 8, 8), (1, 1, 4, 8), True), t((1, 1, 8, 8), (1, 1, 4, 8), True),
                t((1, 1, 8, 8), (1, 1, 4, 8)), q_chunk_size=4, kv_chunk_size=4, max_cores_per_head=2),
            'elementwise': MESH_KERNEL_ELEMENTWISE(t((4, 8), (4, 4), True), t((4, 8), (4, 4))),
            'reduction': MESH_KERNEL_REDUCTION(t((4, 8), (4, 4), True), t((4, 1), (4, 1), True)),
            'memcopy': MESH_KERNEL_MEMCOPY(t((4, 8), (4, 4), True), t((4, 8), (4, 4), True)),
        }

    def test_all_schedulers_and_six_kernel_categories(self):
        from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
        schedulers = ((sequential, 'Sequential'), (preemptive, 'Preemptive'), (virtual, 'Virtual'),
                      (spatial, 'Spatial'))
        for module, prefix in schedulers:
            for name, descriptor in self.kernels().items():
                with self.subTest(scheduler=module.__name__, kernel=name):
                    device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                    runtime = getattr(module, prefix + 'Runtime')(device)
                    compiler = getattr(module, prefix + 'Compiler')()
                    compiler.add_kernel(descriptor)
                    runtime.submit(compiler.compile(MeshDeviceDescriptor(device)))
                    context = runtime._device_rt_context
                    local = copy.deepcopy(context.local_cache_vacancy)
                    dram = copy.deepcopy(context.device_memory_vacancy)
                    self.assertEqual(runtime.run(collect_jobs=False), 1)
                    runtime.deallocate_weights()
                    runtime.deallocate_state()
                    self.assertEqual(context.local_cache_vacancy, local)
                    self.assertEqual(context.device_memory_vacancy, dram)
                    self.assertTrue(all(context.ccg_kernel_vacancy.values()))

    def test_two_virtual_domains_keep_dma_and_ccg_ownership(self):
        from neuromta.system.software.implementation.virtual import VirtualCompiler, VirtualRuntime
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        mesh, dma = device.get_ccg_tile_mesh(), tuple(device.global_context.config.dma_tile_ids)
        mid = mesh.shape[1] // 2
        domains = [MeshSchedulingDomain('a', mesh[:, :mid], dma[:len(dma)//2]),
                   MeshSchedulingDomain('b', mesh[:, mid:], dma[len(dma)//2:])]
        runtime = VirtualRuntime(device, instances=domains)
        for domain in domains:
            compiler = VirtualCompiler()
            compiler.add_kernel(self.kernels()['linear'])
            workload = compiler.compile(MeshDeviceDescriptor(device), domain_ccg_tile_mesh=domain.ccg_tile_mesh)
            runtime.submit(workload, domain_id=domain.domain_id)
        self.assertEqual(runtime.run(collect_jobs=False), 2)
        for state, domain in zip(runtime.workloads, domains):
            for stats in state.compiled_workload.tensor_stats_map.values():
                if stats.is_placed:
                    allowed = set(domain.ccg_tile_mesh.flat) | set(domain.dma_ids)
                    self.assertTrue(set(stats.placement_descriptor.owner_ids).issubset(allowed))


if __name__ == '__main__':
    unittest.main()
