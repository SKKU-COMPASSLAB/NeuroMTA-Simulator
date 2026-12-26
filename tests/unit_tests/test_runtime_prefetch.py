from tests.compiler_lib_tests.legacy_runtime_reference import expanded_reference
"""Shared DRAM prefetch capacity, actual read reuse, bindings, and execution."""

from copy import deepcopy
from itertools import product
import math
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from neuromta.framework.profiler import CommandTracer
from neuromta.system.hardware.base_accelerator import HostJob
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import sequential, spatial, preemptive, virtual
from neuromta.system.software.implementation.spatial_utils import (
    SpatialTensorInventory, prepare_spatial_kernel, commit_spatial_plan, _PhysicalTraffic,
    _collect_stage_bytes,
)
from tests.compiler_lib_tests.legacy_runtime_reference import (
    CommandKind, BufferRegion, BufferScope, BufferAccess,
    TransferOperand, BufferOperand, flatten_tile_coord, unflatten_tile_index, kernel_tensor,
)

from tests.compiler_lib_tests.legacy_runtime_reference import (
    _CompiledCommand, _CompiledCommandGroup, _CompiledCommandChunk, TileRef, BufferRef,
)
from neuromta.system.software.utils.descriptor import MeshMemoryType, MeshMemoryBankDescriptor
from neuromta.system.software.utils.runtime import MeshDeviceRuntimeWorkloadState
from neuromta.system.software.utils.runtime_utils import (
    _BoundCommand, _plan_kernel_prefetch, _bind_prefetch_groups, build_mesh_kernel,
    _prefetch_storage_region,
    _pack_prefetch_tiles,
)
from neuromta.system.software.utils.compiler_lib import GroupMetadata
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
from test_compiled_kernel_execution import compile_one, kernels, tensor


class PrefetchPlanningTest(unittest.TestCase):
    def test_packing_is_independent_of_discovery_order_and_uses_all_owners(self):
        slots = tuple(tuple(MeshMemoryBankDescriptor(MeshMemoryType.LOCAL_CACHE, core,
                                                     slot * 32768, 8192) for core in (5, 2, 9))
                      for slot in range(2))
        sources = {(1, 99, index * 2048, 2048): MeshMemoryBankDescriptor(
            MeshMemoryType.DEVICE_MEMORY, 99, index * 2048, 2048) for index in range(6)}
        first = _pack_prefetch_tiles(sources, sources, slots)
        second = _pack_prefetch_tiles(reversed(sources), sources, slots)
        signature = lambda packed: {key: tuple((b.owner_id, b.addr, b.size) for b in banks)
                                    for key, banks in packed.items()}
        self.assertEqual(signature(first), signature(second))
        self.assertEqual([banks[0].owner_id for banks in first.values()], [2, 5, 9, 2, 5, 9])
        self.assertTrue(all(a.owner_id == b.owner_id for a, b in first.values()))

    def test_packing_checks_both_fragmented_slots_without_partial_allocations(self):
        bank = lambda core, addr, size: MeshMemoryBankDescriptor(MeshMemoryType.LOCAL_CACHE, core, addr, size)
        slots = ((bank(0, 0, 2048), bank(1, 0, 8192)),
                 (bank(0, 8192, 4096), bank(1, 16384, 8192)))
        sources = {(1, 99, i * 4096, size): MeshMemoryBankDescriptor(
            MeshMemoryType.DEVICE_MEMORY, 99, i * 4096, size)
            for i, size in enumerate((4096, 4096, 2048, 2048))}
        packed = _pack_prefetch_tiles(sources, sources, slots)
        self.assertEqual([banks[0].owner_id for banks in packed.values()], [1, 1, 0])
        # The last tile cannot fit in both slots and must keep its DRAM binding.
        self.assertEqual(len(packed), 3)
        for slot in range(2):
            allocated = [banks[slot] for banks in packed.values()]
            for index, a in enumerate(allocated):
                self.assertEqual(a.addr % a.size, 0)
                self.assertTrue(any(b.owner_id == a.owner_id and b.addr <= a.addr
                                    and a.addr + a.size <= b.addr + b.size for b in slots[slot]))
                for b in allocated[index + 1:]:
                    self.assertTrue(a.owner_id != b.owner_id or a.addr + a.size <= b.addr or b.addr + b.size <= a.addr)

    def test_logical_tile_order_precedes_dram_channel_order(self):
        slots = tuple(tuple(MeshMemoryBankDescriptor(MeshMemoryType.LOCAL_CACHE, core,
                                                     slot * 8192, 4096) for core in (0, 1))
                      for slot in range(2))
        keys = ((1, 99, 0, 2048), (1, 98, 0, 2048))
        sources = {key: MeshMemoryBankDescriptor(MeshMemoryType.DEVICE_MEMORY, key[1], key[2], key[3])
                   for key in keys}
        result = _pack_prefetch_tiles(reversed(keys), sources, slots, {key: i for i, key in enumerate(keys)})
        self.assertEqual(list(result), list(keys))
        self.assertEqual([banks[0].owner_id for banks in result.values()], [0, 1])

    def test_physical_packing_runs_once_per_completed_stage(self):
        with patch("neuromta.system.software.utils.runtime_utils._pack_prefetch_tiles",
                   wraps=_pack_prefetch_tiles) as pack:
            plan, _, _ = self.plan({0: [[0], [0], [0], [0]], 1: [[0], [0], [0]]})
        self.assertEqual(len(plan.stages), 1)
        self.assertEqual(pack.call_count, 1)

    def plan(self, reads, vacancy=None, *, size=2048, persistent=False, inplace=False):
        """Each list entry is one LD; (tile, offset, size) models a partial read."""
        source = tensor((32, 32 * 1024), (32, 32))
        if persistent:
            source.as_persistent("state")
        desc = SimpleNamespace(input_tensors=[source], output_tensors=[source] if inplace else [])
        stats = SimpleNamespace(tensor_desc=source, mem_type=MeshMemoryType.DEVICE_MEMORY,
                                tile_placement=SimpleNamespace(allocation_id=1, tile_bytes=size, tile_cols=1024,
                                    resolve_tile=lambda coord: MeshMemoryBankDescriptor(MeshMemoryType.DEVICE_MEMORY, 99, coord[1] * size, size)))
        addresses, bound = {}, {}
        for core, groups in reads.items():
            bound[core] = []
            for group in groups:
                commands = []
                for spec in group:
                    tile, offset, count = (spec, 0, size) if isinstance(spec, int) else spec
                    full = MeshMemoryBankDescriptor(MeshMemoryType.DEVICE_MEMORY, 99, tile * size, size)
                    addresses[tile] = full
                    command = _CompiledCommand(CommandKind.LD, transfer_operands=tuple((TransferOperand(ref, buffer, byte_offset) for (ref, buffer), byte_offset in zip(((TileRef(0, tile), BufferRef(BufferRegion.LD, 0, count)),), (offset,)))))
                    bank = MeshMemoryBankDescriptor(full.mem_type, full.owner_id, full.addr + offset, count)
                    commands.append(_BoundCommand(command, (bank,), (0,)))
                bound[core].append(tuple(commands))
            bound[core] = tuple(bound[core])
        metadata, assignment = {}, {}
        for core, groups in reads.items():
            assignment[core] = []
            for group in groups:
                tiles = [spec if isinstance(spec, int) else spec[0] for spec in group]
                regions = {0: ((0, min(tiles)), (1, max(tiles) - min(tiles) + 1), True)} if tiles else {}
                group_id = len(metadata)
                assignment[core].append(group_id)
                metadata[group_id] = GroupMetadata(0, 1, regions)
        plan = SimpleNamespace(group_metadata=lambda group_id: metadata[group_id])
        address_map = {0: addresses}
        if vacancy is None:
            vacancy = {core: [(0, 1024 * 1024)] for core in reads}
        before = deepcopy(vacancy)
        result = _plan_kernel_prefetch(desc, assignment, plan, [stats], vacancy)
        self.assertEqual(vacancy, before)
        return result, bound, address_map

    def test_distributed_512_256_kb_slots_and_capacity_boundary(self):
        vacancy = {0: [(0, 512 * 1024)], 1: [(0, 256 * 1024)]}
        shared = list(range(192))
        result, _, _ = self.plan({0: [shared, [192]], 1: [shared, [192]]}, vacancy)
        self.assertEqual([sum(bank.size for bank in slot) for slot in result._test_params["slots"]],
                         [384 * 1024, 384 * 1024])
        self.assertEqual([(stage.start, stage.end, len(stage.addresses)) for stage in result.stages],
                         [(0, 1, 192), (1, 2, 1)])
        owners = [bank.owner_id for bank in result.stages[0].addresses.values()]
        self.assertEqual((owners.count(0), owners.count(1)), (128, 64))
        oversized, _, _ = self.plan({0: [list(range(193))], 1: [list(range(193))]}, vacancy)
        self.assertIsNone(oversized)

    def test_only_distinct_groups_count_as_reuse(self):
        for reads in ({0: [[0], [1]], 1: [[2], [3]]}, {0: [[0, 0, 0]]}):
            result, _, _ = self.plan(reads)
            self.assertIsNone(result)
        # Different Groups reading disjoint bytes of the same tile still share it.
        result, _, _ = self.plan({0: [[(0, 0, 1024)]], 1: [[(0, 1024, 1024)]]})
        self.assertEqual(len(result.stages[0].addresses), 1)

    def test_large_metadata_regions_stop_at_slot_capacity(self):
        source = tensor((32, 32 * 1000000), (32, 32))
        desc = SimpleNamespace(input_tensors=[source], output_tensors=[])
        calls = []
        def resolve(coord):
            calls.append(coord)
            return MeshMemoryBankDescriptor(MeshMemoryType.DEVICE_MEMORY, 99, coord[1] * 2048, 2048)
        stats = SimpleNamespace(tensor_desc=source, mem_type=MeshMemoryType.DEVICE_MEMORY,
            tile_placement=SimpleNamespace(allocation_id=1, tile_bytes=2048, tile_cols=1000000, resolve_tile=resolve))
        metadata = GroupMetadata(0, 1, {0: ((0, 0), (1, 1000000), True)})
        plan = SimpleNamespace(group_metadata=lambda group_id: metadata)
        result = _plan_kernel_prefetch(desc, {0: (0,), 1: (1,)}, plan, [stats],
                                       {0: [(0, 4096)], 1: [(0, 4096)]})
        self.assertIsNone(result)
        self.assertEqual(len(calls), 3)  # Two tiles fit; do not enumerate the million-tile box.

    def test_same_core_reuse_partial_overlap_and_mixed_direct_binding(self):
        result, groups, address_map = self.plan({0: [[(0, 0, 1024), 1], [(0, 512, 1024)]]})
        self.assertEqual(len(result.stages), 1)
        self.assertEqual(len(result.stages[0].addresses), 1)
        rebound = _bind_prefetch_groups(groups[0], result.stages[0], result, address_map)
        first, once, second = rebound[0][0].transfer_regions[0], rebound[0][1].transfer_regions[0], rebound[1][0].transfer_regions[0]
        self.assertEqual(first.mem_type, MeshMemoryType.LOCAL_CACHE)
        self.assertEqual(once.mem_type, MeshMemoryType.DEVICE_MEMORY)
        self.assertEqual(second.addr, first.addr + 512)
        self.assertEqual((first.size, second.size), (1024, 1024))
        self.assertEqual(groups[0][0][0].transfer_regions[0].mem_type, MeshMemoryType.DEVICE_MEMORY)
        self.assertTrue(all(bank.mem_type == MeshMemoryType.DEVICE_MEMORY for bank in address_map[0].values()))

    def test_stage_split_rechecks_reuse_and_uneven_group_counts(self):
        # Slot capacity is one tile. B's first read belongs to the old stage;
        # its single read after the split must stay on DRAM.
        vacancy = {0: [(0, 4096)], 1: []}
        result, _, _ = self.plan({0: [[0, 1], [0], [1], [2], [2]], 1: []}, vacancy)
        self.assertEqual([(stage.start, stage.end) for stage in result.stages], [(0, 2), (2, 5)])
        self.assertEqual([next(iter(stage.addresses))[2] for stage in result.stages], [0, 4096])
        self.assertTrue(all(key[2] != 2048 for stage in result.stages for key in stage.addresses))

    def test_persistent_and_inplace_inputs_stay_direct(self):
        for options in ({"persistent": True}, {"inplace": True}):
            result, _, _ = self.plan({0: [[0, 0]]}, **options)
            self.assertIsNone(result)

    def test_fragmented_slots_do_not_reserve_holes(self):
        vacancy = {0: [(1, 6144), (8192, 12288)], 1: []}
        result, _, _ = self.plan({0: [[0], [0], [1], [1]]}, vacancy)
        self.assertEqual(sum(bank.size for bank in result._test_params["slots"][0]), 4096)
        for bank in result.allocated_banks:
            self.assertTrue(any(start <= bank.addr and bank.addr + bank.size <= end
                                for start, end in vacancy[bank.owner_id]))
            self.assertEqual(bank.addr % 2048, 0)

    def test_aliases_share_one_physical_tile_but_one_group_is_not_reuse(self):
        root = tensor((64, 64), (32, 32))
        view = tensor((64, 64), (32, 32)).bind_view(root, "permute", ((1, 0),))
        desc = SimpleNamespace(input_tensors=[root, view], output_tensors=[])
        full = MeshMemoryBankDescriptor(MeshMemoryType.DEVICE_MEMORY, 99, 4096, 2048)
        placement = SimpleNamespace(allocation_id=7, tile_bytes=2048, tile_cols=2, resolve_tile=lambda coord: full)
        placements = [SimpleNamespace(tensor_desc=source, mem_type=MeshMemoryType.DEVICE_MEMORY,
                                     tile_placement=placement) for source in (root, view)]
        box = ((0, 1), (1, 1), True)
        metadata = {0: GroupMetadata(0, 1, {0: box, 1: box}), 1: GroupMetadata(0, 1, {1: box})}
        plan = SimpleNamespace(group_metadata=lambda group_id: metadata[group_id])
        vacancy = {0: [(0, 8192)], 1: [(0, 8192)]}
        self.assertIsNone(_plan_kernel_prefetch(desc, {0: (0,)}, plan, placements, vacancy))
        result = _plan_kernel_prefetch(desc, {0: (0,), 1: (1,)}, plan, placements, vacancy)
        self.assertEqual(len(result.stages[0].addresses), 1)
        self.assertEqual(sum(len(transfers) for transfers in result.stages[0].transfers.values()), 1)

    def test_same_tile_in_different_stages_has_distinct_slot_bindings(self):
        result, _, _ = self.plan({0: [[0, 1], [1, 2]], 1: [[0, 1], [1, 2]]},
                                 {0: [(0, 8192)], 1: []})
        self.assertEqual(len(result.stages), 2)
        keys = set(result.stages[0].addresses) & set(result.stages[1].addresses)
        self.assertEqual(len(keys), 1)
        key = keys.pop()
        self.assertNotEqual(result.stages[0].addresses[key].addr, result.stages[1].addresses[key].addr)

    def test_storage_aliases_with_different_ranks_share_placement_coordinates(self):
        tensors = (tensor((2, 2, 4), (1, 1, 1)), tensor((4, 4), (1, 1)))
        desc = SimpleNamespace(input_tensors=tensors, output_tensors=[])
        placement = SimpleNamespace(allocation_id=9, tile_bytes=2, tile_cols=4,
            resolve_tile=lambda coord: MeshMemoryBankDescriptor(MeshMemoryType.DEVICE_MEMORY,
                                                               99, (coord[0] * 4 + coord[1]) * 2, 2))
        stats = [SimpleNamespace(tensor_desc=t, mem_type=MeshMemoryType.DEVICE_MEMORY,
                                 tile_placement=placement) for t in tensors]
        metadata = (GroupMetadata(0, 1, {0: ((1, 0, 2), (1, 1, 1), True)}),
                    GroupMetadata(0, 1, {1: ((2, 2), (1, 1), True)}))
        plan = SimpleNamespace(group_metadata=lambda index: metadata[index])
        result = _plan_kernel_prefetch(desc, {0: (0, 1)}, plan, stats, {0: [(0, 64)]})
        self.assertEqual(len(result.stages[0].addresses), 1)
        self.assertEqual(next(iter(result.stages[0].addresses))[2], 20)


class PrefetchStorageGeometryTest(unittest.TestCase):
    def plan(self, grids, regions, capacity_tiles=9, *, tile_cols=1):
        """Use geometry-only inputs; any executable expansion is an error."""
        sources = [tensor(grid, (1,) * len(grid)) for grid in grids]
        desc = SimpleNamespace(input_tensors=sources, output_tensors=[])
        resolved = []

        def resolve(coord):
            flat = coord[0] * tile_cols + coord[1]
            resolved.append(flat)
            return MeshMemoryBankDescriptor(MeshMemoryType.DEVICE_MEMORY, 99, flat * 2048, 2048)

        placement = SimpleNamespace(allocation_id=1, tile_bytes=2048, tile_cols=tile_cols, resolve_tile=resolve)
        stats = [SimpleNamespace(tensor_desc=source, mem_type=MeshMemoryType.DEVICE_MEMORY,
                                 tile_placement=placement) for source in sources]
        metadata = [GroupMetadata(0, 1, region) for region in regions]
        forbidden = Mock(side_effect=AssertionError("Commands must not be expanded."))
        plan = SimpleNamespace(group_metadata=lambda index: metadata[index], materialize_group=forbidden,
                               iter_groups=forbidden)
        vacancy = {0: [(0, 2 * capacity_tiles * 2048)]}
        before = deepcopy(vacancy)
        result = _plan_kernel_prefetch(desc, {0: tuple(range(len(metadata)))}, plan, stats, vacancy)
        forbidden.assert_not_called()
        self.assertEqual(vacancy, before)
        return result, resolved

    def test_depthwise_region_fits_without_prefetching_intermediate_channels(self):
        box = ((0, 0, 0, 0), (3, 3, 1, 1), True)
        result, resolved = self.plan([(3, 3, 12, 1)], [{0: box}, {0: box}])
        self.assertEqual(len(result.stages), 1)
        self.assertEqual(len(result.stages[0].addresses), 9)
        self.assertEqual(resolved, list(range(0, 97, 12)))
        self.assertEqual(sum(bank.size for bank in result._test_params["slots"][0]), 18 * 1024)

    def test_disjoint_channels_have_no_reuse_despite_overlapping_flat_spans(self):
        boxes = [{0: ((0, 0, channel, 0), (3, 3, 1, 1), True)} for channel in (0, 2, 1)]
        result, resolved = self.plan([(3, 3, 12, 1)], boxes, capacity_tiles=108)
        self.assertIsNone(result)
        self.assertEqual(resolved, [])

    def test_partial_overlap_prefetches_only_shared_channel(self):
        boxes = [{0: ((0, 0, channel, 0), (3, 3, 2, 1), True)} for channel in (0, 1)]
        result, resolved = self.plan([(3, 3, 12, 1)], boxes)
        self.assertEqual(len(result.stages[0].addresses), 9)
        self.assertEqual(resolved, list(range(1, 98, 12)))

    def test_capacity_split_preserves_nd_regions_and_slot_switching(self):
        boxes = [{0: ((0, 0, channel, 0), (3, 3, 1, 1), True)} for channel in (0, 0, 1, 1, 1)]
        result, _ = self.plan([(3, 3, 12, 1)], boxes)
        self.assertEqual([(stage.start, stage.end) for stage in result.stages], [(0, 3), (3, 5)])
        self.assertEqual([stage._test_params["slot"] for stage in result.stages], [0, 1])
        self.assertEqual([len(stage.addresses) for stage in result.stages], [9, 9])

    def test_reshaped_alias_preserves_sparse_channel_geometry(self):
        boxes = [{0: ((0, 0, 0, 0), (3, 3, 1, 1), True)},
                 {1: ((0, 0, 0), (9, 1, 1), True)}]
        for grids, regions in (([(3, 3, 12, 1), (9, 12, 1)], boxes),
                               ([(9, 12, 1), (3, 3, 12, 1)], [{1: boxes[0][0]}, {0: boxes[1][1]}])):
            with self.subTest(grids=grids):
                result, resolved = self.plan(grids, regions)
                self.assertEqual(len(result.stages[0].addresses), 9)
                self.assertEqual(resolved, list(range(0, 97, 12)))

    def test_alias_with_different_last_dimension_uses_placement_columns(self):
        boxes = [{0: ((1, 0, 2), (1, 1, 1), True)}, {1: ((1, 2), (1, 1), True)}]
        result, resolved = self.plan([(2, 2, 4), (2, 8)], boxes, tile_cols=8)
        self.assertEqual(len(result.stages[0].addresses), 1)
        self.assertEqual(resolved, [10])

    def test_alias_normalization_contains_source_box_without_tile_expansion(self):
        grids = ((24,), (4, 6), (2, 3, 4), (3, 2, 2, 2))
        for source in grids:
            for target in grids:
                for origin in product(*(range(width) for width in source)):
                    extent = tuple(min(2, width - first) for width, first in zip(source, origin))
                    low, size = _prefetch_storage_region(origin, extent, source, target)
                    self.assertTrue(all(0 <= first < first + length <= width
                                        for first, length, width in zip(low, size, target)))
                    for coord in product(*(range(first, first + length) for first, length in zip(origin, extent))):
                        flat = sum(value * math.prod(source[axis + 1:]) for axis, value in enumerate(coord))
                        canonical = tuple(flat // math.prod(target[axis + 1:]) % width for axis, width in enumerate(target))
                        self.assertTrue(all(first <= value < first + length
                                            for value, first, length in zip(canonical, low, size)))


class PrefetchExecutionTest(unittest.TestCase):
    def prepare(self, *, runtime_type=sequential.SequentialRuntime, rounds=6):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = runtime_type(device)
        mesh = device.get_ccg_tile_mesh()[:1, :2]
        source, output = tensor((32, 32 * rounds * 2), (32, 32)), tensor((32, 32 * rounds * 2), (32, 32))
        workload, stats = compile_one(device, MESH_KERNEL_ELEMENTWISE(source, output), manual=mesh)
        groups = []
        for ordinal in range(rounds):
            for core_index in range(2):
                ref = TileRef(0, ordinal)
                local = BufferRef(BufferRegion.LD, 0, 2048, slot=0)
                store = (TileRef(1, ordinal * 2 + core_index), BufferRef(BufferRegion.ST, 0, 2048, slot=0))
                groups.append(_CompiledCommandGroup((
                    _CompiledCommandChunk(0, (_CompiledCommand(CommandKind.LD, transfer_operands=tuple((TransferOperand(ref, buffer) for ref, buffer in ((ref, local),)))),)),
                    _CompiledCommandChunk(1, (_CompiledCommand(CommandKind.EX, n_ops=(core_index + 1) * 2000000, buffer_operands=tuple((BufferOperand(buffer, BufferAccess.READ) for _, buffer in ((ref, local),))) + tuple((BufferOperand(buffer, BufferAccess.WRITE) for _, buffer in (store,)))),)),
                    _CompiledCommandChunk(0, (_CompiledCommand(CommandKind.ST, transfer_operands=tuple((TransferOperand(ref, buffer) for ref, buffer in (store,)))),)),
                ), input_regions={0: ((0, ordinal), (1, 1), False)}))
        stats._compiled_plan = expanded_reference(stats.compiled_plan)
        stats.compiled_plan.command_groups = tuple(groups)
        context = runtime._device_rt_context
        planned = runtime.kernel_materializer.scheduler._plan_tensor_placements(context, workload, stats.kernel_desc, mesh, {})
        for tensor_stats, placement in planned[0]:
            context.reserve_tensor_storage(placement)
            tensor_stats.place(placement)
        vacancy = {core: list(ranges) for core, ranges in context.local_cache_vacancy.items()}
        # One tile per core per slot -> two rounds fit each prefetch stage.
        for core in mesh.flat:
            base = vacancy[int(core)][0][0]
            vacancy[int(core)] = [(base, base + 4096)]
        return device, runtime, workload, stats, mesh, vacancy

    def test_pipeline_trace_binding_generation_and_actual_dma_bytes(self):
        device, runtime, workload, stats, mesh, vacancy = self.prepare()
        plan_before = pickle.dumps(stats.compiled_plan)
        cache = runtime.kernel_materializer.scheduler._tensor_address_cache
        kernel = build_mesh_kernel(runtime._device_rt_context, workload, stats,
            runtime.kernel_materializer.mesh_kernel_class_map, core_mesh=mesh,
            tensor_address_cache=cache, prefetch=True, local_vacancy_snapshot=vacancy)
        self.assertEqual([(s.start, s.end, s._test_params["slot"]) for s in kernel.prefetch_plan.stages],
                         [(0, 2, 0), (2, 4, 1), (4, 6, 0)])
        originals = {key: dict(value) for key, value in kernel._test_params["address_map"].items()}
        tracer = CommandTracer(device)
        job = HostJob()
        for slot, program in kernel.get_programs().items():
            job.add_program(slot, program)
        job.device, job.core_mesh = device, mesh
        job.dispatch()
        device.host_run_until(stop_condition=lambda: job.is_completed)
        self.assertTrue(job.is_completed)
        self.assertEqual(device.mem_context.simulator._scheduled_read_bytes, 6 * 2048)
        self.assertEqual(device.mem_context.simulator._scheduled_write_bytes, 12 * 2048)
        dma_ids = set(runtime._device_rt_context.dma_tile_ids)
        self.assertEqual(sum(size for source, _, size in kernel.iter_transfers() if source in dma_ids), 6 * 2048)
        computes, loads = [], {}
        for core in mesh.flat:
            commands = [cmd for stream in tracer.command_trace[int(core)].values() for cmd in stream]
            computes.extend(cmd for cmd in commands if cmd.cmd_id == "compute")
            for cmd in commands:
                if cmd.cmd_id == "async_rpc_wait_rsp_msg" and cmd.args[0].cmd_id == "dma_read_memory_batch":
                    for address in cmd.args[0].kwargs["addrs"]:
                        loads[address] = cmd
        table = kernel._test_params["address_map"][0]
        for stage in kernel.prefetch_plan.stages:
            ready_time = max(loads[source.addr].commit_time
                             for transfers in stage.transfers.values() for source, _ in transfers)
            for core in mesh.flat:
                core_computes = sorted((cmd for stream in tracer.command_trace[int(core)].values()
                                        for cmd in stream if cmd.cmd_id == "compute"),
                                       key=lambda cmd: cmd.issue_time)
                self.assertTrue(all(cmd.issue_time >= ready_time
                                    for cmd in core_computes[stage.start:stage.end]))
        next_fill = loads[table[2].addr]
        self.assertTrue(any(cmd.issue_time < next_fill.commit_time and next_fill.issue_time < cmd.commit_time
                            for cmd in computes))
        final_refill = loads[table[4].addr]
        # Both cores have completed their two first-stage groups before slot 0
        # is overwritten; the slower core contributes to the same barrier.
        for core in mesh.flat:
            commands = sorted((cmd for stream in tracer.command_trace[int(core)].values() for cmd in stream
                               if cmd.cmd_id == "compute"), key=lambda cmd: cmd.issue_time)
            self.assertLessEqual(commands[1].commit_time, final_refill.issue_time)
        self.assertEqual(pickle.dumps(stats.compiled_plan), plan_before)
        self.assertEqual({key: dict(value) for key, value in kernel._test_params["address_map"].items()}, originals)

    def test_runtime_all_schedulers_release_reserved_cache_and_keep_weights(self):
        for runtime_type in (sequential.SequentialRuntime, preemptive.PreemptiveRuntime,
                             virtual.VirtualRuntime, spatial.SpatialRuntime):
            with self.subTest(runtime=runtime_type.__name__):
                device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                descriptor = kernels()["linear"]
                descriptor.input_tensors[1].as_weight()
                workload, _ = compile_one(device, descriptor)
                runtime = runtime_type(device, prefetch_cache_reserve_ratio=0.25)
                context = runtime._device_rt_context
                runtime.submit(workload)
                runtime.warmup("workload_0")
                before = deepcopy(context.local_cache_vacancy)
                captured = []
                from neuromta.system.software.utils import runtime_utils
                original = runtime_utils._materialize_mesh_kernel_job
                def capture(device, mesh, kernel):
                    captured.append(kernel)
                    return original(device, mesh, kernel)
                with patch.object(runtime_utils, "_materialize_mesh_kernel_job", side_effect=capture):
                    self.assertEqual(runtime.run(collect_jobs=False), 1)
                self.assertIsNotNone(captured[0].prefetch_plan)
                self.assertFalse(runtime.kernel_materializer.scheduler._kernel_prefetch_plans)
                self.assertFalse(context._prefetch_reserved_bytes)
                self.assertEqual(context.local_cache_vacancy, before)
                self.assertTrue(workload.get_tensor_stats(descriptor.input_tensors[1]).is_placed)

    def test_spatial_defers_prefetch_and_consumes_the_final_reserved_executor(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = spatial.SpatialRuntime(device)
        scheduler, context = runtime.kernel_materializer.scheduler, runtime._device_rt_context
        workload, stats = compile_one(device, kernels()["linear"])
        h, w = stats.preferred_ccg_mesh_shape
        mesh = device.get_ccg_tile_mesh()[:h, :w]
        domain = MeshSchedulingDomain("device", device.get_ccg_tile_mesh(), tuple(context.dma_tile_ids))
        inventory = SpatialTensorInventory.from_runtime(context, domain, scheduler)
        before = deepcopy(context.local_cache_vacancy)
        mapped = prepare_spatial_kernel(workload, stats, mesh, inventory, scheduler.ledger.state.copy(), execution_id="e0")
        self.assertFalse(hasattr(mapped.tensor_plan, "prefetch_plan"))
        self.assertEqual(context.local_cache_vacancy, before)
        state = MeshDeviceRuntimeWorkloadState("w0", workload)
        actions = {"e0": (SimpleNamespace(kernel_id="kernel.0"), state, domain, None)}
        self.assertTrue(commit_spatial_plan((("e0", mapped),), actions, context, {}, scheduler))
        self.assertNotIn(stats, scheduler._kernel_prefetch_plans)
        scheduler._prepare_scheduled_kernels(context, [(actions["e0"][0], state)])
        selected = scheduler._kernel_prefetch_plans[stats]
        self.assertIsNotNone(selected)
        executor = scheduler._prepared_kernels[stats][1]
        self.assertEqual(executor._test_params["group_assignments"], mapped.group_assignments)
        with patch("neuromta.system.software.utils.runtime_utils._plan_kernel_prefetch",
                   side_effect=AssertionError("selected plan must not be recomputed")):
            runtime.kernel_materializer.run_kernel(state, "kernel.0", domain)
        actual = build_mesh_kernel(context, workload, stats, runtime.kernel_materializer.mesh_kernel_class_map,
                                   prefetch_plan=selected)
        traffic = _PhysicalTraffic(context, scheduler.ledger.spec)
        _collect_stage_bytes(actual, traffic)
        self.assertLessEqual(traffic.reads.sum(), mapped.dma_read_bytes.sum())
        for bank in selected.allocated_banks:
            self.assertFalse(any(start <= bank.addr < end for start, end in context.local_cache_vacancy[bank.owner_id]))
        runtime.kernel_materializer.release_kernel(state, "kernel.0")
        self.assertFalse(scheduler._kernel_prefetch_plans)

    def test_selected_plan_rejects_changed_placement_or_buffer_addresses(self):
        _, runtime, workload, stats, mesh, vacancy = self.prepare()
        context = runtime._device_rt_context
        kernel = build_mesh_kernel(context, workload, stats, runtime.kernel_materializer.mesh_kernel_class_map,
                                   core_mesh=mesh, prefetch=True, local_vacancy_snapshot=vacancy)
        base, size = context.ld_buffer_ptrs[int(mesh[0, 0])]
        context.ld_buffer_ptrs[int(mesh[0, 0])] = (base + 4096, size)
        with self.assertRaisesRegex(ValueError, "prefetch bindings changed"):
            build_mesh_kernel(context, workload, stats, runtime.kernel_materializer.mesh_kernel_class_map,
                              core_mesh=mesh, prefetch_plan=kernel.prefetch_plan)

    def test_materialization_failure_rolls_back_every_prefetch_reservation(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = spatial.SpatialRuntime(device, prefetch_cache_reserve_ratio=0.25)
        for index in range(2):
            mesh = device.get_ccg_tile_mesh()[:1, index:index + 1]
            workload, _ = compile_one(device, kernels()["linear"], manual=mesh)
            runtime.submit(workload, workload_id=f"w{index}")
            runtime.warmup(f"w{index}")
        context, materializer = runtime._device_rt_context, runtime.kernel_materializer
        before = deepcopy(context.local_cache_vacancy)
        original, calls = materializer.run_kernel, []
        def fail_second(*args, **kwargs):
            job = original(*args, **kwargs)
            calls.append(job)
            self.assertTrue(any(plan is not None for plan in materializer.scheduler._kernel_prefetch_plans.values()))
            if len(calls) == 2:
                raise ValueError("rejected second job")
            return job
        with patch.object(materializer, "run_kernel", side_effect=fail_second):
            with self.assertRaisesRegex(ValueError, "rejected second job"):
                runtime.run(collect_jobs=False)
        self.assertEqual(len(calls), 2)
        self.assertEqual(context.local_cache_vacancy, before)
        self.assertFalse(materializer.scheduler._kernel_prefetch_plans)
        self.assertFalse(context._prefetch_reserved_bytes)
        self.assertFalse(materializer.scheduler._tensor_address_cache)
        self.assertTrue(all(context.ccg_kernel_vacancy.values()))
        self.assertEqual(device.mem_context.simulator._scheduled_read_bytes, 0)
        self.assertEqual(runtime.run(collect_jobs=False), 2)
        self.assertFalse(context._prefetch_reserved_bytes)


if __name__ == "__main__":
    unittest.main()
