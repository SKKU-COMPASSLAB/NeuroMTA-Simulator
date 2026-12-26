"""Shared runtime implementation for tensor placement and kernel execution.

Schedulers use these helpers to plan storage, map/bind compiled command groups,
and materialize HostJobs. Public runtime interfaces and state stay in runtime.py;
this module imports those state types only for annotations.
"""

from __future__ import annotations

import math
from numbers import Integral
from itertools import product
from dataclasses import dataclass
from abc import ABC
from typing import TYPE_CHECKING

import numpy as np

from neuromta.system.hardware.base_accelerator import HostJob, jit_host_job_prototype
from neuromta.framework import (
    jit_prototype, jit_program_prototype, new_parallel_thread, VariableHandle,
)
from neuromta.system.hardware.mesh_accelerator import MeshAcceleratorRuntimeContext
from neuromta.system.software.utils.compiler import (
    MeshDeviceCompiledWorkload, MeshDeviceCompiledAction, MeshDeviceActionType,
    MeshDeviceCompiledTensorStats, MeshDeviceCompiledKernelStats,
)
from neuromta.system.software.utils.compiler_lib import (
    compiled_mapping_id, CommandKind, BufferRegion, BufferScope, unflatten_tile_index,
    CompiledCommand,
)
from neuromta.system.software.utils.descriptor import (
    MeshKernelType, MeshMemoryType, MeshTensorDescriptor, MeshTensorType,
    MeshMemoryBankDescriptor, TensorMemoryLayout, TensorPlacementDescriptor,
)
from neuromta.system.software.utils.scheduler import MeshDeviceScheduler, MeshSchedulingDomain

if TYPE_CHECKING:
    from neuromta.system.software.utils.runtime import (
        MeshKernelState, MeshDeviceRuntimeWorkloadState,
    )


class _BoundCommand:
    """A compiled command and its pre-resolved tensor/buffer addresses."""

    def __init__(self, plan: CompiledCommand, transfer_regions, buffer_addresses):
        self.plan: CompiledCommand = plan
        self.transfer_regions: tuple[MeshMemoryBankDescriptor, ...] = tuple(transfer_regions)
        self._test_params = {"buffer_addresses": tuple(buffer_addresses)}


def _tensor_bindings(workload, tensors, overrides):
    """Prepare private views of provisional placements without editing stats."""
    result = []
    for tensor in tensors:
        stats = workload.get_tensor_stats(tensor)
        if stats in overrides:
            stats = MeshDeviceCompiledTensorStats(tensor).place(overrides[stats])
        result.append(stats)
    return result


def _tensor_address_key(stats):
    """Identify a placement and its logical view without resolving tile addresses."""
    tensor = stats.tensor_desc
    geometry = []
    view = tensor
    while view is not None:
        geometry.append((view.shape, view.tile_shape, view.reserved_shape,
                         view._view_kind, view._view_params))
        view = view._view_parent
    return stats.tile_placement.snapshot_key(), tensor.storage_id, tuple(geometry)


def _tensor_address_tables(placements, cache):
    """Share tile addresses while placement and logical view geometry match.

    Only the latest placement is retained per tensor. Replacing a cache entry
    leaves any running kernel's old table intact. Trial copies compare by value.
    """
    tables = []
    for stats in placements:
        tensor = stats.tensor_desc
        key = _tensor_address_key(stats)
        entry = cache.get(tensor)
        if entry is None or entry[0] != key:
            entry = (key, {})
            cache[tensor] = entry
        tables.append(entry[1])
    return tables


class _PrefetchStage:
    """Consecutive group rounds and the reusable tiles resident in one slot."""

    def __init__(self, start, end, slot, addresses, sources):
        self.start = start
        self.end = end
        self._test_params = {"slot": slot}
        self.addresses = addresses
        self.transfers = {}
        for key, destination in addresses.items():
            self.transfers.setdefault(destination.owner_id, []).append(
                (sources[key], destination))


class _KernelPrefetchPlan:
    """Private physical cache reservations and stages for one kernel invocation."""

    def __init__(self, slots, stages, allocation_ids):
        self._test_params = {"slots": slots}
        self.stages = tuple(stages)
        self.allocation_ids = allocation_ids
        self.allocated_banks = tuple(bank for slot in slots for bank in slot)
        self.signature = None


def _prefetch_slots(core_ids, vacancy, alignment):
    """Halve each core's aligned free ranges, retaining fragmented segments."""
    slots = ([], [])
    for core in core_ids:
        ranges = [(((start + alignment - 1) // alignment) * alignment,
                   end // alignment * alignment) for start, end in vacancy[core]]
        ranges = [(start, end) for start, end in ranges if start < end]
        capacity = sum(end - start for start, end in ranges) // (2 * alignment) * alignment
        cursor, position = 0, ranges[0][0] if ranges else 0
        for slot in slots:
            remaining = capacity
            while remaining:
                start, end = ranges[cursor]
                size = min(remaining, end - position)
                slot.append(MeshMemoryBankDescriptor(
                    MeshMemoryType.LOCAL_CACHE, core, position, size))
                remaining -= size
                position += size
                if position == end:
                    cursor += 1
                    if cursor < len(ranges):
                        position = ranges[cursor][0]
    return tuple(tuple(slot) for slot in slots)


def _pack_prefetch_tiles(keys, sources, slots, tile_order=None):
    """Pack a completed stage deterministically, rotating among cache owners.

    Both slots use the same owner for a tile. Fragmentation or mixed-size
    alignment may leave a selected tile unpacked; its consumers stay on DRAM.
    """
    banks = [{}, {}]
    offsets = [{}, {}]
    for index, slot in enumerate(slots):
        for bank in slot:
            banks[index].setdefault(bank.owner_id, []).append(bank)
            offsets[index].setdefault(bank.owner_id, []).append(bank.addr)
    owners = sorted(set(banks[0]) & set(banks[1]))
    packed, cursor = {}, 0
    # Larger tiles first limit alignment holes; logical order breaks ties without
    # depending on the order in which geometry intersections were discovered.
    order = (lambda key: key) if tile_order is None else (lambda key: (key[0], tile_order[key]))
    for key in sorted(keys, key=lambda key: (-sources[key].size, order(key), key)):
        size = sources[key].size
        for step in range(len(owners)):
            position = (cursor + step) % len(owners)
            owner = owners[position]
            destinations, updates = [], []
            for slot in range(2):
                for index, bank in enumerate(banks[slot][owner]):
                    start = (offsets[slot][owner][index] + size - 1) // size * size
                    if start + size <= bank.addr + bank.size:
                        destinations.append(MeshMemoryBankDescriptor(
                            MeshMemoryType.LOCAL_CACHE, owner, start, size))
                        updates.append((slot, index, start + size))
                        break
                else:
                    break
            if len(destinations) == 2:
                for slot, index, end in updates:
                    offsets[slot][owner][index] = end
                packed[key] = tuple(destinations)
                cursor = (position + 1) % len(owners)
                break
    return packed


def _add_prefetch_region(regions, box):
    """Coalesce contained/adjacent rectangles without introducing extra holes."""
    low, size = box
    high = tuple(a + b for a, b in zip(low, size))
    index = 0
    while index < len(regions):
        first, extent = regions[index]
        stop = tuple(a + b for a, b in zip(first, extent))
        if all(a <= b and c <= d for a, b, c, d in zip(first, low, high, stop)):
            return
        contains = all(a <= b and c <= d for a, b, c, d in zip(low, first, stop, high))
        different = [axis for axis in range(len(low)) if (low[axis], high[axis]) != (first[axis], stop[axis])]
        adjacent = (len(different) == 1 and low[different[0]] <= stop[different[0]]
                    and first[different[0]] <= high[different[0]])
        if contains or adjacent:
            low = tuple(min(a, b) for a, b in zip(low, first))
            high = tuple(max(a, b) for a, b in zip(high, stop))
            regions.pop(index)
            index = 0
        else:
            index += 1
    regions.append((low, tuple(b - a for a, b in zip(low, high))))


def _prefetch_storage_region(low, extent, grid, storage_grid):
    """Keep N-D boxes; bound reshaped aliases in one allocation coordinate grid.

    Row-major strides that are multiples of an axis period cannot affect that
    axis. Removing them preserves narrow channel regions across rank changes
    without expanding tiles or filling every row between two endpoints.
    """
    if grid == storage_grid:
        return low, extent
    strides, stride = [], 1
    for width in reversed(grid):
        strides.append(stride)
        stride *= width
    strides.reverse()
    first = sum(value * step for value, step in zip(low, strides))
    origin, sizes, period = [], [], math.prod(storage_grid)
    for width in storage_grid:
        step = period // width
        begin = first % period
        span = sum((length - 1) * (stride % period)
                   for length, stride in zip(extent, strides))
        if begin + span >= period:
            origin.append(0)
            sizes.append(width)
        else:
            start = begin // step
            origin.append(start)
            sizes.append((begin + span) // step + 1 - start)
        period = step
    return tuple(origin), tuple(sizes)


def _plan_kernel_prefetch(kernel_desc, assignments, compiled_plan, input_placements, local_vacancy):
    """Prefetch whole tiles shared by distinct Groups using only region metadata.

    Coverage stays as N-D boxes. Only intersections selected for prefetch are
    enumerated, stopping at buffer capacity; Commands and packets are never read.
    """
    written_storage = {tensor.storage_id for tensor in kernel_desc.output_tensors}
    eligible = {index: stats for index, (tensor, stats) in
                enumerate(zip(kernel_desc.input_tensors, input_placements))
                if tensor.storage_id not in written_storage and not tensor.is_persistent
                and stats.mem_type == MeshMemoryType.DEVICE_MEMORY}
    if not eligible:
        return None
    input_grids, storage_grids = {}, {}
    for index, stats in eligible.items():
        grid = tuple(stats.tensor_desc.storage_desc.reserved_tile_grid_shape)
        input_grids[index] = grid
        identity = stats.tile_placement.allocation_id
        current = storage_grids.get(identity)
        # Aliases share a coordinate system; prefer the largest, most detailed grid.
        if current is None or (math.prod(grid), len(grid)) > (math.prod(current), len(current)):
            storage_grids[identity] = grid
    alignment = math.lcm(*(stats.tile_placement.tile_bytes for stats in eligible.values()))
    slots = _prefetch_slots(assignments, local_vacancy, alignment)
    if not slots[0] or not slots[1]:
        return None
    capacity = min(sum(bank.size for bank in slot) for slot in slots)
    stages, sources, start, coverage, selected, checked = [], {}, 0, {}, set(), set()
    tile_order = {}
    selected_bytes = 0
    count = max(map(len, assignments.values()), default=0)

    def finish(end):
        slot = len(stages) % 2
        packed = _pack_prefetch_tiles(selected, sources, slots, tile_order)
        stages.append(_PrefetchStage(start, end, slot,
                      {key: banks[slot] for key, banks in packed.items()}, sources))

    for ordinal in range(count):
        groups = []
        for core, group_ids in assignments.items():
            if ordinal < len(group_ids):
                regions = compiled_plan.group_metadata(group_ids[ordinal]).input_regions
                boxes = []
                for index, (low, extent, _) in regions.items():
                    if index not in eligible:
                        continue
                    stats = eligible[index]
                    grid = storage_grids[stats.tile_placement.allocation_id]
                    box = _prefetch_storage_region(low, extent, input_grids[index], grid)
                    boxes.append((stats, box))
                groups.append(boxes)
        for _ in range(2):
            trial_coverage = {key: list(boxes) for key, boxes in coverage.items()}
            trial_checked, additions = set(checked), {}
            used = selected_bytes
            fits = True
            for group in groups:
                # Apply coverage only after the whole Group: aliases inside one
                # Group must not count as reuse, even if their boxes overlap.
                for stats, (low, extent) in group:
                    placement = stats.tile_placement
                    identity = placement.allocation_id
                    region_key = identity, low, extent
                    if region_key in trial_checked:
                        continue
                    high = tuple(a + b for a, b in zip(low, extent))
                    previous = trial_coverage.get(identity, ())
                    for first, size in previous:
                        origin = tuple(max(a, b) for a, b in zip(low, first))
                        stop = tuple(min(a, b + n) for a, b, n in zip(high, first, size))
                        if any(a >= b for a, b in zip(origin, stop)):
                            continue
                        for coord in product(*(range(a, b) for a, b in zip(origin, stop))):
                            # Convert only selected tiles, after the N-D reuse test.
                            flat = 0
                            for axis, width in zip(coord, storage_grids[identity]):
                                flat = flat * width + axis
                            bank = placement.resolve_tile(divmod(flat, placement.tile_cols))
                            key = identity, bank.owner_id, bank.addr, bank.size
                            tile_order[key] = flat
                            if key in selected or key in additions:
                                continue
                            used += bank.size
                            if used > capacity:
                                fits = False
                                break
                            additions[key] = bank
                        if not fits:
                            break
                    if not fits:
                        break
                    if any(all(a <= b and c <= a + n for a, n, b, c in zip(first, size, low, high))
                           for first, size in previous):
                        trial_checked.add(region_key)
                if not fits:
                    break
                for stats, box in group:
                    _add_prefetch_region(trial_coverage.setdefault(stats.tile_placement.allocation_id, []), box)
            if fits:
                sources.update(additions)
                selected.update(additions)
                selected_bytes = used
                coverage, checked = trial_coverage, trial_checked
                break
            if start == ordinal:
                return None
            finish(ordinal)
            start, coverage, selected, checked, selected_bytes = ordinal, {}, set(), set(), 0
    if count:
        finish(count)
    if not any(stage.addresses for stage in stages):
        return None
    return _KernelPrefetchPlan(slots, stages,
                               tuple(stats.tile_placement.allocation_id for stats in input_placements))


def _bind_prefetch_groups(groups, stage, plan, address_map):
    """Overlay stage-local source addresses; keep EX/ST and canonical tables."""
    bound = []
    for group in groups[stage.start:stage.end]:
        commands = []
        for command in group:
            if command.plan.kind != CommandKind.LD:
                commands.append(command)
                continue
            inputs, changed = [], False
            for operand, original in zip(command.plan.transfer_operands, command.transfer_regions):
                ref = operand.tile
                full = address_map[ref.tensor_index][ref.tile_index]
                key = (plan.allocation_ids[ref.tensor_index], full.owner_id, full.addr, full.size)
                replacement = stage.addresses.get(key)
                if replacement is None:
                    inputs.append(original)
                    continue
                offset = original.addr - full.addr
                inputs.append(replacement if offset == 0 and original.size == replacement.size else
                              MeshMemoryBankDescriptor(MeshMemoryType.LOCAL_CACHE,
                                  replacement.owner_id, replacement.addr + offset, original.size))
                changed = True
            commands.append(_BoundCommand(command.plan, inputs, ()) if changed else command)
        bound.append(tuple(commands))
    return tuple(bound)


def _map_command_groups(kernel_stats, core_mesh, input_placements, *, group_mapping_cache=None):
    """Order compact access regions, then round-robin over a snake core walk."""
    kernel_stats.validate_execution_shape(tuple(core_mesh.shape))
    plan = kernel_stats.compiled_plan
    inputs = kernel_stats.kernel_desc.input_tensors
    if any(not stats.is_placed for stats in input_placements):
        raise ValueError("Group mapping requires placed input tensors.")
    dram = [index for index, stats in enumerate(input_placements)
            if stats.mem_type == MeshMemoryType.DEVICE_MEMORY]
    candidates = dram or list(range(len(inputs)))
    reference = max(candidates, key=lambda index: (inputs[index].get_size(), -index)) if candidates else None
    # A selected placement shares this short-lived cache across sharding and traffic.
    # Mapping depends on the reference input, not on its physical bank addresses.
    if group_mapping_cache is not None:
        cache_key = (plan, tuple(core_mesh.shape), tuple(int(core) for core in core_mesh.flat), reference)
        if cache_key in group_mapping_cache:
            return group_mapping_cache[cache_key]
    # Mapping needs only locality and the head key, not work or buffer lifetimes.
    groups = tuple(plan.mapping_metadata(index, reference) for index in range(plan.group_count))

    def ordering_key(group_id):
        region = groups[group_id].input_regions.get(reference)
        if region is None:
            return (2, (), (), group_id)
        start, extent, _ = region
        # Scheduling uses conservative boxes, including their possible holes.
        return (0, start, extent, group_id)

    order = sorted(range(len(groups)), key=ordering_key) if reference is not None else range(len(groups))
    cores = tuple(int(core) for row_index, row in enumerate(core_mesh)
                  for core in (row if row_index % 2 == 0 else row[::-1]))
    assignments = {int(core): [] for core in core_mesh.flat}
    # SDPA's public max_cores_per_head is an execution constraint. A head's
    # independent query groups round-robin inside its contiguous eligible set.
    head_counts = {}
    for group in groups:
        if group.scheduling_key is not None:
            head_counts[group.scheduling_key] = head_counts.get(group.scheduling_key, 0) + 1
    head_ranges, offset = {}, 0
    head_limit = len(cores) if plan.max_cores_per_head is None else plan.max_cores_per_head
    for key in sorted(head_counts):
        limit = min(len(cores), head_limit, head_counts[key])
        head_ranges[key] = (offset, limit)
        offset += limit
    head_cursors = {}
    for index, group_id in enumerate(order):
        key = groups[group_id].scheduling_key
        if key is None:
            target = index % len(cores)
        else:
            cursor = head_cursors.get(key, 0)
            offset, limit = head_ranges[key]
            target = (offset + cursor % limit) % len(cores)
            head_cursors[key] = cursor + 1
        assignments[cores[target]].append(group_id)
    result = {core: tuple(groups) for core, groups in assignments.items()}
    if group_mapping_cache is not None:
        group_mapping_cache[cache_key] = result
    return result


def validate_group_assignments(plan, core_mesh, assignments):
    """Freeze a complete Group partition and enforce SDPA's head core limit."""
    cores = tuple(int(core) for core in core_mesh.flat)
    if set(assignments) != set(cores):
        raise ValueError("Group mapping must contain exactly the assigned physical cores.")
    seen, heads, frozen = np.zeros(plan.group_count, dtype=bool), {}, {}
    for core in cores:
        groups = tuple(assignments[core])
        for group_id in groups:
            if isinstance(group_id, bool) or not isinstance(group_id, Integral) or not 0 <= group_id < plan.group_count:
                raise ValueError("Group mapping contains an invalid Group ID.")
            if seen[group_id]:
                raise ValueError("Group mapping assigns a Group more than once.")
            seen[group_id] = True
            if plan.max_cores_per_head is not None:
                start, _ = plan.group_call(group_id)
                head = plan.group_program(group_id).query(start)[:2]
                heads.setdefault(head, set()).add(core)
        frozen[core] = groups
    if not seen.all():
        raise ValueError("Group mapping omits compiled Groups.")
    if any(len(owners) > plan.max_cores_per_head for owners in heads.values()):
        raise ValueError("Group mapping exceeds the SDPA per-head core limit.")
    return frozen


@dataclass
class _MeshKernelPlacementSnapshot:
    core_mesh: np.ndarray
    memory_bank_ids: tuple[int, ...]


@dataclass
class _MeshRuntimeKernelInvocation:
    execution_id: str
    compiled_kernel: MeshDeviceCompiledKernelStats
    placement: _MeshKernelPlacementSnapshot
    dispatch_cycle: int
    state: MeshKernelState
    start_cycle: int | None = None
    completion_cycle: int = 0


def runtime_dependencies(states):
    """Validate the request DAG once and return its reverse adjacency."""
    dependents = {key: [] for key in states}
    counts = {}
    for key, state in states.items():
        counts[key] = len(state.dependent_workload_ids)
        for parent in state.dependent_workload_ids:
            if parent not in states:
                raise ValueError(f"Unknown request dependency: {parent}.")
            dependents[parent].append(key)
    ready = [key for key, count in counts.items() if not count]
    visited = 0
    while ready:
        key = ready.pop()
        visited += 1
        for child in dependents[key]:
            counts[child] -= 1
            if not counts[child]:
                ready.append(child)
    if visited != len(states):
        raise ValueError("Request dependencies contain a cycle.")
    return dependents


def release_request_dependencies(state, states, dependents, cycle):
    """Propagate ordering through expired intermediate requests after drain."""
    pending = [state.workload_id]
    while pending:
        current = states[pending.pop()]
        if (current.is_terminal and current.dependency_release_cycle is None
                and all(states[key].dependency_release_cycle is not None for key in current.dependent_workload_ids)):
            current._dependency_release_cycle = cycle
            pending.extend(dependents[current.workload_id])


def finish_aborted_workload(runtime, state, cycle):
    """Free only request-owned live storage, after all physical work drains."""
    workload = state.compiled_workload
    materializer = runtime.kernel_materializer
    owners = {stats.tensor_desc: stats for stats in workload.tensor_stats_map.values()
              if not stats.tensor_desc.is_view}
    for descriptor, stats in owners.items():
        if descriptor.tensor_type == MeshTensorType.WEIGHT:
            continue
        if descriptor.is_persistent:
            key = descriptor.storage_desc.persistent_state_id
            shared = any(other is not state and not other.is_terminal and any(
                item.tensor_desc.storage_desc.persistent_state_id == key
                for item in other.compiled_workload.tensor_stats_map.values()) for other in runtime.workloads)
            if shared:
                continue
            owner = runtime._persistent_state_placements.pop(key, None)
            if owner is not None and owner.is_placed:
                materializer.release_tensor_stats(owner)
            stats.unplace()
        elif stats.is_placed:
            materializer.release_tensor_stats(stats)
    for stats in workload.tensor_stats_map.values():
        if stats.tensor_desc.is_view and stats.tensor_desc.tensor_type != MeshTensorType.WEIGHT:
            stats.unplace()
    materializer.release_workload_bindings(workload)
    state._state = state.ABORTED
    state._completion_cycle = None
    state._termination_cycle = cycle
    materializer.scheduler.on_workload_terminated(state.workload_id, cycle, state.status)
    runtime._on_workload_terminated(state)


def producer_shard_policy(kernel_stats, tensor_desc, mesh, input_placements, *, group_mapping_cache=None):
    """Choose representable rectangular shards from runtime group ownership."""
    if tensor_desc.is_view or tensor_desc.tile_grid_shape != tensor_desc.reserved_tile_grid_shape:
        return {}
    plan = kernel_stats.compiled_plan
    if plan is None:
        raise ValueError("Producer sharding requires compiled command groups.")
    if kernel_stats.kernel_desc.kernel_type == MeshKernelType.MEMCOPY:
        return {}
    rows, cols = math.prod(tensor_desc.tile_grid_shape[:-1]), tensor_desc.tile_grid_shape[-1]
    banks = int(mesh.size)
    assignments = []
    assignment = _map_command_groups(kernel_stats, mesh, input_placements, group_mapping_cache=group_mapping_cache)
    for core in mesh.flat:
        group = []
        indices = (index for group_id in assignment[int(core)] for index in plan.output_tile_indices(group_id))
        for index in indices:
            group.append(divmod(index, cols))
        assignments.append(group)
    nonempty = [group for group in assignments if group]
    if not nonempty:
        return {}
    sr = max(max(row for row, _ in group) - min(row for row, _ in group) + 1 for group in nonempty)
    sc = max(max(col for _, col in group) - min(col for _, col in group) + 1 for group in nonempty)
    ny, nx = math.ceil(rows / sr), math.ceil(cols / sc)
    if ny * nx > banks:
        return {}
    for column_major in (False, True):
        if all((col // sc * ny + row // sr if column_major else row // sr * nx + col // sc) == bank
               for bank, group in enumerate(assignments) for row, col in group):
            layout = (TensorMemoryLayout.HEIGHT_SHARDED if sc == cols else
                      TensorMemoryLayout.WIDTH_SHARDED if sr == rows else TensorMemoryLayout.BLOCK_SHARDED)
            return dict(layout=layout, shard_shape=(sr, sc), column_major=column_major)
    return {}


@jit_host_job_prototype
def _materialize_mesh_kernel_job(device, core_mesh, kernel) -> HostJob:
    """Wrap an already-bound kernel's programs in a dispatchable HostJob."""
    job = HostJob()
    for slot_id, program in kernel.get_programs().items():
        job.add_program(slot_id=slot_id, program=program)
    job._termination_barriers = kernel.termination_barriers
    return job


def _tensor_cache_vacancy(runtime_context, vacancy=None):
    """Hide a per-core prefetch floor from tensor allocation, without reserving it.

    The floor applies to every tensor placement, including warmup and full-domain
    interleaving. Active prefetch allocations already consume that budget.
    """
    source = runtime_context.local_cache_vacancy if vacancy is None else vacancy
    budgets = getattr(runtime_context, "_prefetch_cache_reserve_bytes", {})
    active = getattr(runtime_context, "_prefetch_reserved_bytes", {})
    result = {}
    for core, ranges in source.items():
        remaining = max(0, sum(end - start for start, end in ranges)
                        - max(0, budgets.get(core, 0) - active.get(core, 0)))
        usable = []
        for start, end in ranges:
            size = min(end - start, remaining)
            if size:
                usable.append((start, start + size))
                remaining -= size
        result[core] = usable
    return result


def plan_kernel_tensors(runtime_context, workload, kernel_desc, ccg_tile_mesh,
                        persistent_state_placements, domain=None, *,
                        local_vacancy_snapshot=None, device_vacancy_snapshot=None,
                        existing_placements=None, memory_policy="auto",
                        producer_sharding=True, group_mapping_cache=None):
    """Choose unallocated storage against private mesh/domain free ranges.

    Local allocation tries the mesh, the full domain, then usable domain banks.
    The runtime owns bank selection, memory fallback, and root-storage sharing.
    Return tensor bindings, bank reservations, and new persistent owners. No live
    tensor, vacancy, or persistent registry is changed before commit.
    """
    if memory_policy not in ("auto", "local", "dram"):
        raise ValueError("Tensor memory policy must be auto, local, or dram.")
    domain = MeshDeviceScheduler._full_device_domain(runtime_context) if domain is None else domain
    local_source = runtime_context.local_cache_vacancy if local_vacancy_snapshot is None else local_vacancy_snapshot
    device_source = runtime_context.device_memory_vacancy if device_vacancy_snapshot is None else device_vacancy_snapshot
    local_vacancy = _tensor_cache_vacancy(runtime_context, local_source)
    device_vacancy = {owner_id: list(ranges) for owner_id, ranges in device_source.items()}
    existing_placements = {} if existing_placements is None else existing_placements
    ccg_ids = ccg_tile_mesh.flatten().tolist()
    dma_ids = list(domain.dma_ids)
    domain_ccg_ids = [int(core) for core in domain.ccg_tile_mesh.flat if core >= 0]
    domain_ccg_set = set(domain_ccg_ids)

    owner_placements = {}
    tensor_placements = []
    allocated_banks = []
    persistent_updates = {}
    planned_stats = set()
    group_mapping_cache = {} if group_mapping_cache is None else group_mapping_cache

    def allocate_owner(owner_stats):
        """Reuse a root allocation or choose banks and reserve a private slab."""
        key = id(owner_stats)

        if owner_stats.is_placed or owner_stats in existing_placements:
            placement = existing_placements.get(owner_stats, owner_stats.tile_placement)
            local_owners = set(placement.owner_ids) if placement.mem_type == MeshMemoryType.LOCAL_CACHE else set()
            return placement if local_owners.issubset(domain_ccg_set) else None

        if key in owner_placements:
            return owner_placements[key]

        descriptor = owner_stats.tensor_desc
        # A newly produced L1 tensor may use a rectangular shard when
        # that rule reproduces the executor's compute ownership exactly.
        # Committed inputs always keep their original physical layout.
        policy = {}
        if producer_sharding and descriptor in kernel_desc.output_tensors:
            kernel_stats = next(stats for stats in workload.kernel_stats_map.values()
                                if stats.kernel_desc is kernel_desc or (
                                    stats.kernel_desc.kernel_type == kernel_desc.kernel_type
                                    and stats.kernel_desc.input_tensors == kernel_desc.input_tensors
                                    and stats.kernel_desc.output_tensors == kernel_desc.output_tensors))
            overrides = dict(existing_placements)
            overrides.update(tensor_placements)
            input_bindings = _tensor_bindings(workload, kernel_desc.input_tensors, overrides)
            # An in-place input is allocated before it can be a mapping input.
            if all(stats.is_placed for stats in input_bindings):
                policy = producer_shard_policy(kernel_stats, descriptor, ccg_tile_mesh, input_bindings,
                                              group_mapping_cache=group_mapping_cache)
        try_local = (memory_policy == "local" or
                     memory_policy == "auto" and descriptor.preferred_mem == MeshMemoryType.LOCAL_CACHE)
        storage = (runtime_context.plan_tensor_storage(descriptor, ccg_ids, local=True,
                                                      vacancy=local_vacancy, **policy)
                   if try_local else None)
        if storage is None and try_local:
            # Retry the whole storage, without the execution mesh's shard policy.
            storage = runtime_context.plan_tensor_storage(
                descriptor, domain_ccg_ids, local=True, vacancy=local_vacancy,
                layout=TensorMemoryLayout.INTERLEAVED, allow_bank_subset=True)
        if storage is None and memory_policy != "local":
            storage = runtime_context.plan_tensor_storage(descriptor, dma_ids, local=False,
                                                         vacancy=device_vacancy)
        if storage is None:
            return None
        owner_placements[key] = storage
        allocated_banks.extend(storage.iter_allocations())
        tensor_placements.append((owner_stats, storage))
        planned_stats.add(key)

        return storage

    for tensor_desc in kernel_desc.input_tensors + kernel_desc.output_tensors:
        # STEP 1: Skip tensor placements that are already placed or have been planned in this iteration
        tensor_stats = workload.get_tensor_stats(tensor_desc)
        if tensor_stats.is_placed or tensor_stats in existing_placements or id(tensor_stats) in planned_stats:
            continue

        # STEP 2: Determine the owner of the tensor stats (persistent state, view, or the tensor itself) and allocate its placement
        storage_desc = tensor_desc.storage_desc
        if storage_desc.is_persistent:
            state_id = storage_desc.persistent_state_id
            owner_stats = persistent_state_placements.get(state_id) or persistent_updates.get(state_id)
            if owner_stats is None:
                owner_stats = MeshDeviceCompiledTensorStats(storage_desc)
                persistent_updates[state_id] = owner_stats
        elif tensor_desc.is_view:
            owner_stats = next((stats for stats in workload.tensor_stats_map.values() if stats.tensor_desc is storage_desc), None)
            if owner_stats is None:
                raise RuntimeError("Tensor view storage is not registered in the compiled workload.")
        else:
            owner_stats = tensor_stats

        # STEP 3: Allocate the placement for the owner stats and map the tensor's tile coordinates to the allocated banks
        owner_placement = allocate_owner(owner_stats)
        if owner_placement is None:
            return None
        if tensor_stats is not owner_stats:
            tensor_placements.append((tensor_stats, owner_placement))
            planned_stats.add(id(tensor_stats))

    return tuple(tensor_placements), tuple(allocated_banks), tuple(persistent_updates.items())


def _interleaved_storage_subset(memory, tile_count, stride):
    """Find usable banks at aligned free-range starts, without reserving memory."""
    regions = [tuple((start - bank.addr, end - bank.addr)
                     for start, end in memory.free_ranges[bank.owner_id])
               for bank in memory.banks]
    alignment = memory.alignment
    bases = sorted({(start + alignment - 1) // alignment * alignment
                    for ranges in regions for start, _ in ranges})
    best = None
    best_count = 0
    # A feasible shared interval starts at an aligned free-range boundary.
    for base in bases:
        capacities = [max((end - base for start, end in ranges if start <= base < end), default=0)
                      for ranges in regions]
        indices = [index for index, size in enumerate(capacities) if size >= stride]
        while indices:
            count = min(tile_count, len(indices))
            extent = (tile_count + count - 1) // count * stride
            capable = [index for index in indices if capacities[index] >= extent]
            if len(capable) == len(indices):
                if count > best_count:
                    best = tuple(memory.banks[index] for index in indices[:count]), base, extent
                    best_count = count
                break
            # Removing short banks raises the required extent on remaining banks.
            indices = capable
        if best_count == min(tile_count, len(memory.banks)):
            break
    return best


def plan_tensor_storage(tensor_desc, memory, *, layout=TensorMemoryLayout.INTERLEAVED,
                        shard_shape=None, column_major=False, allocation_id=0,
                        allow_bank_subset=False):
    """Try all banks first, optionally interleaving across a usable subset."""
    root = tensor_desc.storage_desc
    layout = TensorMemoryLayout(layout)
    rows, cols = math.prod(root.reserved_tile_grid_shape[:-1]), root.reserved_tile_grid_shape[-1]
    count = len(memory.banks)
    if not count:
        return None
    size = root.get_tile_size()
    stride = ((size + memory.alignment - 1) // memory.alignment) * memory.alignment
    if layout == TensorMemoryLayout.INTERLEAVED:
        count = min(count, rows * cols)
        sr, sc = 0, 0
        pages = (rows * cols + count - 1) // count
    else:
        if shard_shape is None:
            if layout == TensorMemoryLayout.HEIGHT_SHARDED:
                shard_shape = (math.ceil(rows / count), cols)
            elif layout == TensorMemoryLayout.WIDTH_SHARDED:
                shard_shape = (rows, math.ceil(cols / count))
            else:
                raise ValueError('Block sharding requires an explicit shard_shape.')
        sr, sc = tuple(int(x) for x in shard_shape)
        if sr <= 0 or sc <= 0:
            raise ValueError('Shard dimensions must be positive.')
        if (layout == TensorMemoryLayout.HEIGHT_SHARDED and sc != cols
                or layout == TensorMemoryLayout.WIDTH_SHARDED and sr != rows):
            raise ValueError('Height/width shards must span the other tensor dimension.')
        shards = math.ceil(rows / sr) * math.ceil(cols / sc)
        if shards > count:
            raise ValueError('Shard grid exceeds the selected banks.')
        count = shards
        pages = sr * sc
    extent = pages * stride
    # A bank without a page/shard needs no reservation. This preserves the
    # original prefix-of-banks rule for tensors smaller than the domain.
    banks = memory.banks[:count]
    # Intersect possible aligned base starts, not merely total free bytes.
    starts = None
    for bank in banks:
        origin = bank.addr
        ranges = memory.free_ranges[bank.owner_id]
        valid = [(((start - origin + memory.alignment - 1) // memory.alignment) * memory.alignment,
                  end - origin - extent) for start, end in ranges if end - start >= extent]
        starts = (valid if starts is None else
                  [(max(a, c), min(b, d)) for a, b in starts for c, d in valid if max(a, c) <= min(b, d)])
        if not starts:
            break
    if starts:
        base = min(a for a, _ in starts)
    else:
        if not allow_bank_subset or layout != TensorMemoryLayout.INTERLEAVED:
            return None
        selected = _interleaved_storage_subset(memory, rows * cols, stride)
        if selected is None:
            return None
        banks, base, extent = selected
    placement = TensorPlacementDescriptor(
        mem_type=memory.mem_type, owner_ids=tuple(bank.owner_id for bank in banks),
        bank_origins=tuple(bank.addr for bank in banks), allocation_id=allocation_id,
        base_offset=base, tile_bytes=size, page_stride_bytes=stride,
        tile_rows=rows, tile_cols=cols, layout=layout, shard_rows=sr, shard_cols=sc,
        extent_bytes=extent, column_major=column_major)
    return placement


class MeshDeviceRuntimeKernelMaterialzer:
    """Connect executor preparation and wrap scheduled kernels in transactional HostJobs."""
    class Token:
        DONE = 0
        RUN_SIM = 1
        RETRY = 2

        def __init__(
            self,
            token_type: int,
            action: MeshDeviceCompiledAction,
            workload_state: MeshDeviceRuntimeWorkloadState,
            host_job: HostJob = None,
            retry_message: str = None,
            kernel_invocation: _MeshRuntimeKernelInvocation = None,
        ):
            self.token_type = token_type
            self.action = action
            self.workload_state = workload_state
            self.host_job = host_job
            self.retry_message = retry_message
            self.kernel_invocation = kernel_invocation

        @classmethod
        def done(cls, action: MeshDeviceCompiledAction, workload_state: MeshDeviceRuntimeWorkloadState):  return cls(cls.DONE, action, workload_state)
        @classmethod
        def run_sim(cls, action: MeshDeviceCompiledAction, workload_state: MeshDeviceRuntimeWorkloadState, host_job: HostJob):  return cls(cls.RUN_SIM, action, workload_state, host_job=host_job)
        @classmethod
        def retry(cls, action: MeshDeviceCompiledAction, workload_state: MeshDeviceRuntimeWorkloadState):  return cls(cls.RETRY, action, workload_state)
        @property
        def is_done(self) -> bool:  return self.token_type == self.DONE
        @property
        def is_run_sim(self) -> bool:  return self.token_type == self.RUN_SIM
        @property
        def is_retry(self) -> bool:  return self.token_type == self.RETRY

    def __init__(self, scheduler: MeshDeviceScheduler = None):
        self.scheduler = MeshDeviceScheduler() if scheduler is None else scheduler

        if not isinstance(self.scheduler, MeshDeviceScheduler):
            raise TypeError(f"Expected MeshDeviceScheduler, got {type(scheduler).__name__}.")

        self.mesh_kernel_class_map: dict[MeshKernelType, type[MeshKernel]] = {
            MeshKernelType.SDPA:        MeshSDPAKernel,
            MeshKernelType.LINEAR:      MeshLinearKernel,
            MeshKernelType.CONV2D:      MeshConv2dKernel,
            MeshKernelType.ELEMENTWISE: MeshElementwiseKernel,
            MeshKernelType.REDUCTION:   MeshReductionKernel,
            MeshKernelType.MEMCOPY:     MeshMemCopyKernel,
        }

        self._registered_context: MeshAcceleratorRuntimeContext | None = None
        self._submitted_actions: list[tuple[MeshDeviceCompiledAction, MeshDeviceRuntimeWorkloadState, MeshSchedulingDomain]] = []
        self._persistent_state_placements: dict[str, MeshDeviceCompiledTensorStats] = {}
        self._resident_weight_placements: dict[tuple, MeshDeviceCompiledTensorStats] = {}
        self._resident_weight_users: dict[tuple, set[MeshDeviceCompiledWorkload]] = {}
        self._resident_weight_bindings: dict[MeshDeviceCompiledWorkload, set[tuple]] = {}

    def replace_mesh_kernel_class(self, kernel_type: MeshKernelType, kernel_class: 'type[MeshKernel]') -> None:
        if not issubclass(kernel_class, MeshKernel):
            raise TypeError(f"Expected a subclass of MeshKernel, got {kernel_class.__name__}.")
        self.mesh_kernel_class_map[kernel_type] = kernel_class

    def register_context(self, context: MeshAcceleratorRuntimeContext, *,
                         prefetch_cache_reserve_ratio=0.0) -> None:
        if self._registered_context is not None:
            raise RuntimeError("A context is already registered.")
        ratio = prefetch_cache_reserve_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError("prefetch_cache_reserve_ratio must be a finite number in [0, 1].")
        # Context construction has already removed LD/ST buffers. These bytes
        # are an allocation policy floor, not an additional physical allocation.
        context.prefetch_cache_reserve_ratio = float(ratio)
        context._prefetch_cache_reserve_bytes = {
            core: math.ceil(sum(end - start for start, end in ranges) * ratio)
            for core, ranges in context.local_cache_vacancy.items()}
        context._prefetch_reserved_bytes = {}
        self._registered_context = context
        self.scheduler._set_kernel_builder(self._build_scheduled_kernel)

    def _build_scheduled_kernel(self, workload, kernel_stats, **kwargs):
        """Build an executor with the registered context and current overrides."""
        return build_mesh_kernel(
            self._registered_context, workload, kernel_stats,
            self.mesh_kernel_class_map,
            tensor_address_cache=self.scheduler._tensor_address_cache, **kwargs)

    def submit_action(self, action: MeshDeviceCompiledAction, workload_state: MeshDeviceRuntimeWorkloadState, domain: MeshSchedulingDomain | None = None):
        domain = self.scheduler._full_device_domain(self._registered_context) if domain is None else domain
        self._submitted_actions.append((action, workload_state, domain))

    def schedule_actions(self, running_kernel_ids: tuple[str, ...] = ()) -> tuple[list[Token], list[Token]]:
        _suspended_kernel_actions: list[tuple[MeshDeviceCompiledAction, MeshDeviceRuntimeWorkloadState]] = []
        _suspended_tensor_actions: list[tuple[MeshDeviceCompiledAction, MeshDeviceRuntimeWorkloadState]] = []
        _tensor_placement_tokens: list[MeshDeviceRuntimeKernelMaterialzer.Token] = []
        _kernel_schedule_tokens: list[MeshDeviceRuntimeKernelMaterialzer.Token] = []

        # STEP 1: Run all tensor placement actions and collect kernel actions for scheduling
        for action, workload_state, domain in self._submitted_actions:
            if action.action_type == MeshDeviceActionType.PLACE_TENSOR:
                if self.place_tensor(workload_state, tensor_id=action.tensor_id, dma_ids=list(domain.dma_ids), ccg_ids=domain.ccg_tile_mesh.flatten().tolist()):
                    _tensor_placement_tokens.append(self.Token.done(action, workload_state))
                else:
                    _suspended_tensor_actions.append((action, workload_state, domain))
            else:
                _suspended_kernel_actions.append((action, workload_state, domain))

        # The scheduler owns reservation. Save only the mutable state it can
        # change so a rejected executable leaves the actions available to retry.
        pending = tuple(_suspended_kernel_actions)
        pending_workloads = {state.compiled_workload for _, state, _ in pending}
        old_kernel_meshes = {stats: (None if not stats.is_placed else stats.ccg_tile_mesh.copy())
                             for workload in pending_workloads for stats in workload.kernel_stats_map.values()}
        old_unplaced_tensors = {stats for workload in pending_workloads
                                for stats in workload.tensor_stats_map.values() if not stats.is_placed}
        old_persistent = dict(self._persistent_state_placements)
        old_ccg_vacancy = dict(self._registered_context.ccg_kernel_vacancy)
        old_local_vacancy = {owner: list(ranges) for owner, ranges in self._registered_context.local_cache_vacancy.items()}
        old_prefetch_bytes = dict(self._registered_context._prefetch_reserved_bytes)
        old_device_vacancy = {owner: list(ranges) for owner, ranges in self._registered_context.device_memory_vacancy.items()}
        old_ready = dict(self.scheduler._ready_cycles)
        old_indices = dict(self.scheduler._submission_indices)
        old_next_index = self.scheduler._next_submission_index
        old_decision = dict(self.scheduler._decision_metadata)
        old_scheduler_extension = self.scheduler.snapshot_transaction_state()
        old_prefetch_plans = dict(self.scheduler._kernel_prefetch_plans)
        old_prepared_kernels = dict(self.scheduler._prepared_kernels)
        old_group_assignments = dict(self.scheduler._kernel_group_assignments)
        domains = {(id(state), action.kernel_id): domain for action, state, domain in pending}

        try:
            # STEP 2: Commit physical placement, then build matching jobs.
            _scheduled_kernel_actions, _suspended_kernel_actions = self.scheduler.schedule_actions(
                self._registered_context, _suspended_kernel_actions,
                self._persistent_state_placements, running_kernel_ids)
            for action, workload_state in _scheduled_kernel_actions:
                domain = domains[(id(workload_state), action.kernel_id)]
                job = self.run_kernel(workload_state, action.kernel_id, domain=domain)
                _kernel_schedule_tokens.append(self.Token.run_sim(action, workload_state, host_job=job))
        except Exception:
            # No job has been dispatched yet. Restore all placements from this
            # scheduling call, including other jobs materialized in the batch.
            self._registered_context.ccg_kernel_vacancy.clear()
            self._registered_context.ccg_kernel_vacancy.update(old_ccg_vacancy)
            self._registered_context.local_cache_vacancy.clear()
            self._registered_context.local_cache_vacancy.update(old_local_vacancy)
            self._registered_context._prefetch_reserved_bytes.clear()
            self._registered_context._prefetch_reserved_bytes.update(old_prefetch_bytes)
            self._registered_context.device_memory_vacancy.clear()
            self._registered_context.device_memory_vacancy.update(old_device_vacancy)
            for stats, mesh in old_kernel_meshes.items():
                stats.unplace()
                if mesh is not None:
                    stats.place(mesh)
            for stats in old_unplaced_tensors:
                stats.unplace()
            for state_id, stats in self._persistent_state_placements.items():
                if state_id not in old_persistent:
                    stats.unplace()
            self._persistent_state_placements.clear()
            self._persistent_state_placements.update(old_persistent)
            self.scheduler._ready_cycles = old_ready
            self.scheduler._submission_indices = old_indices
            self.scheduler._next_submission_index = old_next_index
            self.scheduler._decision_metadata = old_decision
            self.scheduler.restore_transaction_state(old_scheduler_extension)
            self.scheduler._kernel_prefetch_plans = old_prefetch_plans
            self.scheduler._prepared_kernels = old_prepared_kernels
            self.scheduler._kernel_group_assignments = old_group_assignments
            # Binding caches reserve no memory; discard trial addresses after
            # rollback rather than retaining a failed candidate's placement.
            self.scheduler._tensor_address_cache.clear()
            raise

        # STEP 3: Retain only actions that did not dispatch.

        # STEP 4: Return the list of tokens for the scheduled and suspended actions
        self._submitted_actions = _suspended_tensor_actions + _suspended_kernel_actions

        return _tensor_placement_tokens, _kernel_schedule_tokens

    def clear_submission(self):
        self._submitted_actions.clear()

    def is_submission_empty(self) -> bool:
        return len(self._submitted_actions) == 0

    @staticmethod
    def _weight_residency_key(tensor_desc: MeshTensorDescriptor, dma_ids: list[int], ccg_ids: list[int]) -> tuple:
        storage_desc = tensor_desc.storage_desc
        parameter_id = getattr(storage_desc, "parameter_id", None)
        identity = ("parameter", parameter_id) if isinstance(parameter_id, str) and parameter_id else ("descriptor", id(storage_desc))
        owner_ids = ccg_ids if storage_desc.preferred_mem == MeshMemoryType.LOCAL_CACHE else dma_ids
        return identity, storage_desc.preferred_mem, (TensorMemoryLayout.INTERLEAVED, tuple(int(owner_id) for owner_id in owner_ids))

    @staticmethod
    def _weight_descriptor_signature(tensor_desc: MeshTensorDescriptor) -> tuple:
        return tensor_desc.shape, tensor_desc.reserved_shape, tensor_desc.tile_shape, tensor_desc.dtype, tensor_desc.tensor_type, tensor_desc.preferred_mem

    def _place_weight_tensor(self, workload_state: MeshDeviceRuntimeWorkloadState, tensor_stats: MeshDeviceCompiledTensorStats, dma_ids: list[int], ccg_ids: list[int]) -> bool:
        descriptor = tensor_stats.tensor_desc
        storage_desc = descriptor.storage_desc
        key = self._weight_residency_key(storage_desc, dma_ids, ccg_ids)
        placement = self._resident_weight_placements.get(key)
        if placement is not None and self._weight_descriptor_signature(placement.tensor_desc) != self._weight_descriptor_signature(storage_desc):
            raise ValueError(f"Weight parameter {key[0]} is already registered with an incompatible descriptor.")
        if placement is None:
            placement = MeshDeviceCompiledTensorStats(storage_desc)
            if not self.place_tensor_stats(placement, dma_ids=dma_ids, ccg_ids=ccg_ids):
                return False
            self._resident_weight_placements[key] = placement
        workload = workload_state.compiled_workload
        self._resident_weight_users.setdefault(key, set()).add(workload)
        self._resident_weight_bindings.setdefault(workload, set()).add(key)
        tensor_stats.place(placement.tile_placement)
        return True

    def place_tensor(self, workload_state: MeshDeviceRuntimeWorkloadState, tensor_id: str, dma_ids: list[int]=None, ccg_ids: list[int]=None) -> bool:
        # STEP 1: Retrieve tensor stats from the workload
        tensor_stats = workload_state.compiled_workload.tensor_stats_map.get(tensor_id, None)

        if dma_ids is None:
            dma_ids = self._registered_context.dma_tile_ids
        if ccg_ids is None:
            ccg_ids = self._registered_context.ccg_tile_ids

        if tensor_stats is None:
            raise ValueError(f"Tensor ID '{tensor_id}' not found in workload tensor stats map.")

        descriptor = tensor_stats.tensor_desc
        if descriptor.is_persistent:
            placement = self._persistent_state_placements.get(descriptor.storage_desc.persistent_state_id)
            if placement is None:
                placement = MeshDeviceCompiledTensorStats(descriptor.storage_desc)
                if not self.place_tensor_stats(placement, dma_ids=dma_ids, ccg_ids=ccg_ids):
                    return False
                self._persistent_state_placements[descriptor.storage_desc.persistent_state_id] = placement
            tensor_stats.place(placement.tile_placement)
            return True
        if descriptor.tensor_type == MeshTensorType.WEIGHT:
            return self._place_weight_tensor(workload_state, tensor_stats, dma_ids, ccg_ids)
        if descriptor.is_view:
            storage_stats = next((stats for stats in workload_state.compiled_workload.tensor_stats_map.values() if stats.tensor_desc is descriptor.storage_desc), None)
            if storage_stats is None:
                raise RuntimeError("Tensor view storage is not registered in the compiled workload.")
            if not storage_stats.is_placed and not self.place_tensor_stats(storage_stats, dma_ids=dma_ids, ccg_ids=ccg_ids):
                return False
            tensor_stats.place(storage_stats.tile_placement)
            return True
        return self.place_tensor_stats(tensor_stats, dma_ids=dma_ids, ccg_ids=ccg_ids)

    def place_tensor_stats(self, tensor_stats: MeshDeviceCompiledTensorStats, dma_ids: list[int]=None, ccg_ids: list[int]=None) -> bool:
        if tensor_stats.is_placed:
            return True
        if dma_ids is None:
            dma_ids = self._registered_context.dma_tile_ids
        if ccg_ids is None:
            ccg_ids = self._registered_context.ccg_tile_ids
        descriptor = tensor_stats.tensor_desc
        attempts = ((True, ccg_ids), (False, dma_ids)) if descriptor.preferred_mem == MeshMemoryType.LOCAL_CACHE else ((False, dma_ids),)
        for local, owners in attempts:
            vacancy = _tensor_cache_vacancy(self._registered_context) if local else None
            placement = self._registered_context.plan_tensor_storage(descriptor, owners, local=local, vacancy=vacancy)
            if placement is None:
                continue
            self._registered_context.reserve_tensor_storage(placement)
            tensor_stats.place(placement)
            return True
        return False

    def release_tensor_stats(self, tensor_stats: MeshDeviceCompiledTensorStats) -> None:
        self.scheduler._tensor_address_cache.pop(tensor_stats.tensor_desc, None)
        if tensor_stats.tensor_desc.is_view:
            # Views borrow their root allocation; only the storage owner frees it.
            tensor_stats.unplace()
            return
        placement = tensor_stats.placement_descriptor
        banks = () if placement is None else placement.iter_allocations()
        for mem_bank_desc in banks:
            if mem_bank_desc.mem_type == MeshMemoryType.DEVICE_MEMORY:
                self._registered_context.deallocate_device_memory(addr=mem_bank_desc.addr, size=mem_bank_desc.size)
            elif mem_bank_desc.mem_type == MeshMemoryType.LOCAL_CACHE:
                self._registered_context.deallocate_local_cache(ccg_id=mem_bank_desc.owner_id, addr=mem_bank_desc.addr, size=mem_bank_desc.size)
        tensor_stats.unplace()

    def release_tensor(self, workload_state: MeshDeviceRuntimeWorkloadState, tensor_id: str) -> None:
        tensor_stats = workload_state.compiled_workload.tensor_stats_map.get(tensor_id, None)

        if tensor_stats is None:
            raise ValueError(f"Tensor ID '{tensor_id}' not found in workload tensor stats map.")

        storage_desc = tensor_stats.tensor_desc.storage_desc
        aliases = [stats for stats in workload_state.compiled_workload.tensor_stats_map.values() if stats.tensor_desc.storage_desc is storage_desc]
        owner = next((stats for stats in aliases if stats.tensor_desc is storage_desc), tensor_stats)
        if not storage_desc.is_persistent and owner.is_placed:
            self.release_tensor_stats(owner)
        for alias in aliases:
            self.scheduler._tensor_address_cache.pop(alias.tensor_desc, None)
            if alias is not owner:
                alias.unplace()

    def release_workload_bindings(self, workload: MeshDeviceCompiledWorkload) -> None:
        """Drop cached addresses, including weights/views, after a request ends."""
        for stats in workload.tensor_stats_map.values():
            self.scheduler._tensor_address_cache.pop(stats.tensor_desc, None)
        for stats in workload.kernel_stats_map.values():
            self.scheduler._prepared_kernels.pop(stats, None)
            self.scheduler._kernel_group_assignments.pop(stats, None)

    def _dispatch_mapping_variant(
        self, kernel_stats: MeshDeviceCompiledKernelStats, domain: MeshSchedulingDomain
    ) -> str | None:
        """Resolve the executable variant for this physical, domain-local mesh."""
        mesh = kernel_stats.ccg_tile_mesh
        if not self.scheduler._is_domain_submesh(mesh, domain):
            raise ValueError("Kernel placement is outside its scheduling domain.")
        if not self.scheduler._use_compiled_mapping() or kernel_stats.fixed_core_count is None:
            return None  # Legacy spatial and untargeted compilation keep dynamic mapping.

        kernel_stats.validate_execution_shape(tuple(mesh.shape))
        if mesh.size > kernel_stats.fixed_core_count:
            raise ValueError("Kernel placement exceeds its compiler preferred demand.")
        # The prepared executor's signature checks the scheduler-selected mesh.
        # Re-enumerating free shapes here would reject its own reservations.
        return compiled_mapping_id(kernel_stats.kernel_desc.kernel_type)

    def run_kernel(self, workload_state: MeshDeviceRuntimeWorkloadState, kernel_id: str,
                   domain: MeshSchedulingDomain | None = None) -> HostJob:
        # STEP 1: Retrieve kernel stats from the workload
        workload = workload_state.compiled_workload
        kernel_stats = workload.kernel_stats_map.get(kernel_id, None)

        if kernel_stats is None:
            raise ValueError(f"Kernel ID '{kernel_id}' not found in workload kernel stats map.")

        if not kernel_stats.is_placed:
            raise RuntimeError(f"Kernel '{kernel_id}' was not placed before materialization.")

        if any(self._registered_context.ccg_kernel_vacancy.get(ccg_id, True) for ccg_id in kernel_stats.ccg_tile_mesh.flatten().tolist()):
            raise RuntimeError(f"Kernel '{kernel_id}' placement was not reserved by the scheduler.")

        domain = self.scheduler._full_device_domain(self._registered_context) if domain is None else domain
        variant_id = self._dispatch_mapping_variant(kernel_stats, domain)
        domain_cores = set(domain.ccg_tile_mesh.flat)
        for tensor_desc in kernel_stats.kernel_desc.input_tensors + kernel_stats.kernel_desc.output_tensors:
            tensor_id = workload.get_tensor_id(tensor_desc)
            tensor_stats = workload.get_tensor_stats(tensor_id)
            if not tensor_stats.is_placed:
                raise RuntimeError(f"Tensor '{tensor_id}' was not placed by the scheduler for kernel '{kernel_id}'.")
            placement = tensor_stats.tile_placement
            placement.validate()
            for bank in placement.iter_allocations():
                if bank.mem_type == MeshMemoryType.LOCAL_CACHE:
                    if bank.owner_id not in domain_cores:
                        raise ValueError(f"Tensor '{tensor_id}' uses local cache outside its scheduling domain.")
                    if bank.addr + bank.size > self._registered_context.device.ccg_context.config.local_cache:
                        raise ValueError(f"Tensor '{tensor_id}' exceeds local cache capacity.")
                else:
                    memory = self._registered_context.device.mem_context
                    owner = memory.get_dma_id_with_address(bank.addr)
                    last_owner = memory.get_dma_id_with_address(bank.addr + bank.size - 1)
                    if owner != bank.owner_id or last_owner != owner or owner not in domain.dma_ids:
                        raise ValueError(f"Tensor '{tensor_id}' uses device memory outside its scheduling domain.")

        job = self.materialize_kernel(self._registered_context, workload, kernel_stats,
                                      mapping_variant_id=variant_id,
                                      execution_key=(workload_state.workload_id, workload_state.cursor, kernel_id))
        job.annotate_schedule(release_timestamp=self._registered_context.device.timestamp)

        return job  # Return the HostJob for simulation execution

    def release_kernel(self, workload_state: MeshDeviceRuntimeWorkloadState, kernel_id: str) -> None:
        workload = workload_state.compiled_workload
        kernel_stats = workload.kernel_stats_map.get(kernel_id, None)

        if kernel_stats is None:
            raise ValueError(f"Kernel ID '{kernel_id}' not found in workload kernel stats map.")

        # Runtime calls this only after the HostJob has joined every prefetch
        # and consumer lane, including the final pipeline drain.
        self.scheduler._prepared_kernels.pop(kernel_stats, None)
        self.scheduler._kernel_group_assignments.pop(kernel_stats, None)
        prefetch = self.scheduler._kernel_prefetch_plans.pop(kernel_stats, None)
        if prefetch is not None:
            for bank in prefetch.allocated_banks:
                self._registered_context.deallocate_local_cache(bank.owner_id, bank.addr, bank.size)
                active = self._registered_context._prefetch_reserved_bytes
                active[bank.owner_id] -= bank.size
                if not active[bank.owner_id]:
                    del active[bank.owner_id]
        self._registered_context.deallocate_ccg_kernel(ccg_tile_mesh=kernel_stats.ccg_tile_mesh)
        kernel_stats.unplace()

    def materialize_kernel(
        self,
        device_rt_context: MeshAcceleratorRuntimeContext,
        workload: MeshDeviceCompiledWorkload,
        kernel_stats: MeshDeviceCompiledKernelStats,
        mapping_variant_id: str | None = None,
        *, execution_key: tuple,
    ) -> HostJob:
        """Wrap the scheduler's executor; never rebuild or reserve memory here."""
        if mapping_variant_id is not None and mapping_variant_id != compiled_mapping_id(kernel_stats.kernel_desc.kernel_type):
            raise ValueError(f"Unsupported executable mapping variant: {mapping_variant_id}")
        prepared = self.scheduler._prepared_kernels.get(kernel_stats)
        if prepared is None:
            raise RuntimeError("The scheduler did not prepare this kernel before materialization.")
        key, kernel = prepared
        if key != execution_key:
            raise RuntimeError("Prepared kernel execution key does not match this invocation.")
        kernel.validate_bindings(device_rt_context, workload, kernel_stats)
        if (kernel_stats not in self.scheduler._kernel_prefetch_plans or
                self.scheduler._kernel_prefetch_plans[kernel_stats] is not kernel.prefetch_plan):
            raise RuntimeError("Prepared kernel prefetch reservation is missing or changed.")
        if kernel.prefetch_plan is not None:
            for bank in kernel.prefetch_plan.allocated_banks:
                if any(max(start, bank.addr) < min(end, bank.addr + bank.size)
                       for start, end in device_rt_context.local_cache_vacancy[bank.owner_id]):
                    raise RuntimeError("Prepared kernel prefetch storage is no longer reserved.")
        job = _materialize_mesh_kernel_job(
            device_rt_context.device, kernel_stats.ccg_tile_mesh, kernel)
        del self.scheduler._prepared_kernels[kernel_stats]
        return job


def _kernel_binding_signature(context, kernel_stats, mesh, inputs, outputs):
    """Describe bindings in O(tensors + cores), without resolving tile addresses."""
    plan = kernel_stats.compiled_plan
    return (id(plan),
            plan.input_count, plan.output_count,
            tuple((region, layout.snapshot_key()) for region, layout in plan.buffer_layout.items()),
            tuple(int(core) for core in mesh.flat), tuple(mesh.shape),
            tuple(_tensor_address_key(stats) for stats in inputs + outputs),
            tuple((int(core), tuple(context.ld_buffer_ptrs[int(core)]),
                   tuple(context.st_buffer_ptrs[int(core)])) for core in mesh.flat))


def build_mesh_kernel(device_rt_context, workload, kernel_stats,
                      mesh_kernel_class_map, *, core_mesh=None,
                      tensor_placements=None, tensor_address_cache=None,
                      prefetch=False, prefetch_plan=None,
                      local_vacancy_snapshot=None, group_assignments=None):
    """Bind trial/final placements before creating a context-free executor."""
    if not kernel_stats.has_compiled_plan:
        raise ValueError("Kernel has no compiled command groups; finalize it with a device target before execution.")
    kernel_class = mesh_kernel_class_map.get(kernel_stats.kernel_desc.kernel_type)
    if kernel_class is None:
        raise ValueError(f"Unsupported kernel type: {kernel_stats.kernel_desc.kernel_type}")
    if core_mesh is None:
        if not kernel_stats.is_placed:
            raise ValueError("Kernel stats must be placed before materialization.")
        core_mesh = kernel_stats.ccg_tile_mesh
    mesh = np.array(core_mesh, copy=True)
    overrides = {} if tensor_placements is None else tensor_placements
    inputs = _tensor_bindings(workload, kernel_stats.kernel_desc.input_tensors, overrides)
    outputs = _tensor_bindings(workload, kernel_stats.kernel_desc.output_tensors, overrides)
    assignment = (_map_command_groups(kernel_stats, mesh, inputs) if group_assignments is None
                  else validate_group_assignments(kernel_stats.compiled_plan, mesh, group_assignments))
    signature = _kernel_binding_signature(device_rt_context, kernel_stats, mesh, inputs, outputs)
    if prefetch or prefetch_plan is not None:
        if prefetch_plan is not None:
            if prefetch_plan.signature != signature:
                raise ValueError("Committed prefetch bindings changed before materialization.")
        else:
            vacancy = (device_rt_context.local_cache_vacancy if local_vacancy_snapshot is None
                       else local_vacancy_snapshot)
            prefetch_plan = _plan_kernel_prefetch(
                kernel_stats.kernel_desc, assignment, kernel_stats.compiled_plan, inputs, vacancy)
            if prefetch_plan is not None:
                prefetch_plan.signature = signature
    # Plan prefetch from geometry before any concrete Group is expanded.
    compiled_groups = {}
    assignment, bound_groups, address_map = bind_compiled_plan(
        device_rt_context, kernel_stats, mesh, inputs, outputs,
        tensor_address_cache=tensor_address_cache, compiled_groups=compiled_groups,
        group_assignments=assignment)
    kernel = kernel_class(device_rt_context.device, kernel_stats.compiled_plan, mesh,
                          assignment, bound_groups, address_map)
    kernel.prefetch_plan = prefetch_plan
    kernel.binding_signature = signature
    if prefetch_plan is None:
        for core, groups in bound_groups.items():
            final, chunks, summary = _merge_bound_groups(groups, assignment[core], kernel.compiled_plan,
                device_rt_context.ld_buffer_ptrs[core][0], device_rt_context.st_buffer_ptrs[core][0],
                compiled_groups=compiled_groups)
            kernel.bound_groups[core] = final
            kernel.bound_chunks[core] = chunks
            kernel._test_params["merge_summary"][core] = summary
    else:
        stage_groups, stage_chunks = [], []
        all_groups = {core: [] for core in bound_groups}
        for stage in prefetch_plan.stages:
            finals, waves = {}, {}
            for core, groups in bound_groups.items():
                overlaid = _bind_prefetch_groups(groups, stage, prefetch_plan, address_map)
                final, chunks, summary = _merge_bound_groups(overlaid, assignment[core][stage.start:stage.end],
                    kernel.compiled_plan, device_rt_context.ld_buffer_ptrs[core][0],
                    device_rt_context.st_buffer_ptrs[core][0], compiled_groups=compiled_groups)
                finals[core], waves[core] = final, chunks
                all_groups[core].extend(final)
                total = kernel._test_params["merge_summary"].setdefault(core, {key: 0 for key in summary})
                for key, count in summary.items():
                    total[key] += count
            stage_groups.append(finals)
            stage_chunks.append(waves)
        kernel.prefetch_groups = tuple(stage_groups)
        kernel.prefetch_chunks = tuple(stage_chunks)
        kernel.bound_groups = {core: tuple(groups) for core, groups in all_groups.items()}
    return kernel


def bind_compiled_plan(device_rt_context, kernel_stats, core_mesh, input_placements,
                       output_placements, *, tensor_address_cache=None, compiled_groups=None,
                       group_assignments=None):
    """Resolve shared external tensor addresses; defer local slots until merging."""
    plan = kernel_stats.compiled_plan
    if plan is None:
        raise ValueError("Kernel has no compiled command groups; finalize it with a device target.")
    mesh = np.asarray(core_mesh)
    if (mesh.ndim != 2 or not mesh.size or not np.issubdtype(mesh.dtype, np.integer)
            or np.any(mesh < 0) or np.unique(mesh).size != mesh.size):
        raise ValueError("Binding requires distinct physical CCG IDs in a rectangular mesh.")
    if any(not stats.is_placed for stats in input_placements + output_placements):
        raise ValueError("All kernel tensors must be placed before binding.")
    assignment = (_map_command_groups(kernel_stats, mesh, input_placements) if group_assignments is None
                  else validate_group_assignments(plan, mesh, group_assignments))
    config = device_rt_context.device.ccg_context.config
    cache = {} if tensor_address_cache is None else tensor_address_cache
    placements = tuple(input_placements) + tuple(output_placements)
    if (len(input_placements) != plan.input_count or len(output_placements) != plan.output_count):
        raise ValueError("Binding placements do not match the compiled tensor namespace.")
    # The same placement/view table is shared across all commands and groups.
    address_map = dict(enumerate(_tensor_address_tables(placements, cache)))
    compiled_groups = {} if compiled_groups is None else compiled_groups
    bound = {}
    for core, group_ids in assignment.items():
        if core not in device_rt_context.ld_buffer_ptrs or core not in device_rt_context.st_buffer_ptrs:
            raise ValueError("Every bound CCG needs reserved LD/ST buffers.")
        ld_addr, ld_size = device_rt_context.ld_buffer_ptrs[core]
        st_addr, st_size = device_rt_context.st_buffer_ptrs[core]
        plan.validate_buffers(ld_size, st_size, compute_tile_shape=(config.tile_y_dim, config.tile_x_dim),
                              buffer_alignment=1)
        if ld_addr % plan.buffer_alignment or st_addr % plan.buffer_alignment:
            raise ValueError("Reserved buffer pointers violate compiled alignment.")

        groups = []
        for group_id in group_ids:
            commands = []
            group = plan.materialize_group(group_id)
            compiled_groups[group_id] = group
            for command in group.iter_commands():
                regions = []
                for operand in command.transfer_operands:
                    ref, buffer = operand.tile, operand.buffer
                    if not 0 <= ref.tensor_index < len(placements):
                        raise ValueError("Compiled tensor index is outside the binding namespace.")
                    table = address_map[ref.tensor_index]
                    bank = table.get(ref.tile_index)
                    stats = placements[ref.tensor_index]
                    if bank is None:
                        coord = unflatten_tile_index(stats.tensor_desc.tile_grid_shape, ref.tile_index)
                        bank = stats.resolve_tile(coord)
                        table[ref.tile_index] = bank
                    offset = operand.tensor_byte_offset
                    if (offset < 0 or offset + buffer.size > stats.tensor_desc.get_tile_size()
                            or offset + buffer.size > bank.size):
                        raise ValueError("Compiled operand exceeds its tensor tile.")
                    regions.append(bank if offset == 0 and buffer.size == bank.size else
                                   MeshMemoryBankDescriptor(bank.mem_type, bank.owner_id,
                                                            bank.addr + offset, buffer.size))
                commands.append(_BoundCommand(command, regions, ()))
            groups.append(tuple(commands))
        bound[core] = tuple(groups)
    return assignment, bound, address_map


def iter_bound_transfers(bound_groups):
    """Yield actual LD/ST transfers from bound regions without runtime lookups."""
    for core, groups in bound_groups.items():
        for group in groups:
            for command in group:
                for bank in command.transfer_regions:
                    if bank.owner_id != core:
                        if command.plan.kind == CommandKind.LD:
                            yield int(bank.owner_id), core, bank.size
                        else:
                            yield core, int(bank.owner_id), bank.size


class _BoundCommandChunk:
    """One executable wave; its commands share a join, not dependency fields."""

    def __init__(self, chunk_type, commands):
        self.chunk_type = chunk_type
        self.commands = tuple(commands)


def _merge_bound_groups(groups, group_ids, plan, ld_base, st_base, *, merge=True, compiled_groups=None):
    """Append independent groups using only boundary types and slot lifetimes.

    Completed prefixes are never copied. At most two tail waves are changed;
    slot occupancy is pruned to that boundary. Physical addresses are bound
    only after an orientation and private-state allocation have been accepted.
    """
    chunks, bound_groups, occupancy = [], [], {}
    counts = {"overlap_2": 0, "overlap_1": 0, "sequential": 0,
              "rejected_type": 0, "rejected_count": 0,
              "rejected_stream": 0, "rejected_state": 0}
    for group_id, external in zip(group_ids, groups):
        group = compiled_groups[group_id] if compiled_groups is not None else plan.materialize_group(group_id)
        boundary = max(0, len(chunks) - 2)
        occupancy = {key: [entry for entry in entries if entry[1] >= boundary]
                     for key, entries in occupancy.items()}
        chosen = None
        for overlap, orientation in ([(h, flip) for h in (2, 1) for flip in (0, 1)] if merge else []) + [(0, 0)]:
            if overlap > min(len(chunks), len(group.chunks)):
                continue
            start = len(chunks) - overlap
            if any(chunks[start + index].chunk_type != (group.chunks[index].chunk_type ^ orientation)
                   for index in range(overlap)):
                counts["rejected_type"] += 1
                continue
            if any(len(chunks[start + index].commands) + len(group.chunks[index].commands) > plan.max_commands_per_chunk
                   for index in range(overlap)):
                counts["rejected_count"] += 1
                continue
            additions, state_blocks = [], {}
            for (region, scope, slot), (first, last) in group.slot_lifetimes.items():
                low, high = start + first, start + last
                if scope == BufferScope.STREAM:
                    key = region, scope, slot ^ orientation
                    if any(low <= end and begin <= high for begin, end in occupancy.get(key, ())):
                        counts["rejected_stream"] += 1
                        break
                else:
                    # State references are offsets inside one group block.
                    # Pick the first free physical block without allocating RAM.
                    capacity = plan.buffer_layout[region].state_blocks
                    blocked = {key[2] for key, entries in occupancy.items()
                               if key[:2] == (region, scope)
                               and any(low <= end and begin <= high for begin, end in entries)}
                    block = 0
                    while block in blocked:
                        block += 1
                    if block >= capacity:
                        counts["rejected_state"] += 1
                        break
                    state_blocks[region] = block
                    key = region, scope, block
                additions.append((key, (low, high)))
            else:
                chosen = start, overlap, orientation, additions, state_blocks
                break
        if chosen is None:
            raise ValueError("A standalone group cannot fit the compiled buffer layout.")
        start, overlap, orientation, additions, state_blocks = chosen
        for key, interval in additions:
            occupancy.setdefault(key, []).append(interval)
        counts["overlap_" + str(overlap) if overlap else "sequential"] += 1
        cursor, bound = 0, []
        for index, compiled_chunk in enumerate(group.chunks):
            commands = []
            for command in external[cursor:cursor + len(compiled_chunk.commands)]:
                addresses = tuple((ld_base if ref.region == BufferRegion.LD else st_base)
                                  + plan.buffer_layout[ref.region].offset(
                                      ref, orientation, state_blocks.get(ref.region, 0))
                                  for ref in command.plan.buffer_refs)
                commands.append(_BoundCommand(command.plan, command.transfer_regions, addresses))
            cursor += len(compiled_chunk.commands)
            bound.extend(commands)
            wave = _BoundCommandChunk(compiled_chunk.chunk_type ^ orientation, commands)
            position = start + index
            if index < overlap:
                wave = _BoundCommandChunk(wave.chunk_type, chunks[position].commands + wave.commands)
                chunks[position] = wave
            else:
                chunks.append(wave)
        if cursor != len(external):
            raise ValueError("External bindings and compiled chunks disagree.")
        bound_groups.append(tuple(bound))
    return tuple(bound_groups), tuple(chunks), counts


class MeshKernel(ABC):
    """Emit bound command groups; placement and address resolution are finished."""

    kernel_type = None

    def __init__(self, device, compiled_plan, core_mesh, group_assignments,
                 bound_groups, address_map):
        if self.kernel_type is not None and self.kernel_type != compiled_plan.kernel_type:
            raise TypeError("Executor kernel type does not match the compiled plan.")
        self.device = device
        self.compiled_plan = compiled_plan
        self.core_ids = tuple(int(core) for core in core_mesh.flat)
        self.bound_groups = bound_groups
        self.prefetch_plan = None
        self.binding_signature = None
        self.prefetch_groups = ()
        self.bound_chunks = {}
        self.prefetch_chunks = ()
        self.termination_barriers = []
        # Mapping traces and merge counters are not needed to run this kernel.
        self._test_params = {"group_assignments": group_assignments,
                             "address_map": address_map, "merge_summary": {}}

    def validate_bindings(self, context, workload, kernel_stats):
        """Reject stale prepared objects instead of silently rematerializing."""
        if not kernel_stats.is_placed or self.device is not context.device:
            raise ValueError("Prepared kernel placement or device changed.")
        inputs = _tensor_bindings(workload, kernel_stats.kernel_desc.input_tensors, {})
        outputs = _tensor_bindings(workload, kernel_stats.kernel_desc.output_tensors, {})
        if any(not stats.is_placed for stats in inputs + outputs):
            raise ValueError("Prepared kernel tensor placement changed before materialization.")
        signature = _kernel_binding_signature(context, kernel_stats, kernel_stats.ccg_tile_mesh, inputs, outputs)
        if (signature != self.binding_signature or
                self.prefetch_plan is not None and self.prefetch_plan.signature != signature):
            raise ValueError("Prepared kernel bindings changed before materialization.")

    def iter_transfers(self):
        if self.prefetch_plan is None:
            yield from iter_bound_transfers(self.bound_groups)
        else:
            for stage, groups in zip(self.prefetch_plan.stages, self.prefetch_groups):
                for transfers in stage.transfers.values():
                    for source, destination in transfers:
                        yield int(source.owner_id), int(destination.owner_id), source.size
                yield from iter_bound_transfers(groups)

    @staticmethod
    @jit_prototype
    def core_command(core, command):
        reads, remote_reads = {}, {}
        for bank in (command.transfer_regions if command.plan.kind == CommandKind.LD else ()):
            if bank.mem_type == MeshMemoryType.DEVICE_MEMORY:
                reads.setdefault(bank.size, []).append(bank.addr)
            elif bank.owner_id != core.core_id:
                remote_reads[bank.owner_id] = remote_reads.get(bank.owner_id, 0) + bank.size
        for size, addresses in reads.items():
            core.dma_read_memory_batch(addresses, size, sync=True)
        if remote_reads:
            core.icnt_recv_data_batch(remote_reads, sync=True)
        if command.plan.n_ops:
            core.compute(n_ops=math.ceil(command.plan.n_ops))
        remote_writes, writes = {}, {}
        for bank in (command.transfer_regions if command.plan.kind == CommandKind.ST else ()):
            if bank.mem_type == MeshMemoryType.DEVICE_MEMORY:
                writes.setdefault(bank.size, []).append(bank.addr)
            elif bank.owner_id != core.core_id:
                remote_writes[bank.owner_id] = remote_writes.get(bank.owner_id, 0) + bank.size
        if remote_writes:
            core.icnt_send_data_batch(remote_writes, sync=True)
        for size, addresses in writes.items():
            core.dma_write_memory_batch(addresses, size, sync=True)

    @staticmethod
    @jit_prototype
    def core_groups(core, chunks):
        for chunk in chunks:
            # LD/ST share one ordered memory lane; EX shares one compute lane.
            # The wave join is the sole per-command dependency mechanism.
            for is_compute in (False, True):
                lane = [command for command in chunk.commands
                        if (command.plan.kind == CommandKind.EX) == is_compute]
                if lane:
                    with new_parallel_thread():
                        for command in lane:
                            MeshKernel.core_command(core, command)
            core.parallel_merge()

    @staticmethod
    @jit_prototype
    def core_prefetch(core, transfers):
        """DMA fills belong to the cache owner; wait for data, not issuance."""
        reads = {}
        for source, destination in transfers:
            reads.setdefault(source.size, []).append(source.addr)
        # Like existing LD/ST, the simulator models traffic/timing rather than
        # payload copies. Destination descriptors determine ownership/binding.
        for size, addresses in reads.items():
            core.dma_read_memory_batch(addresses, size, sync=True)

    @staticmethod
    @jit_prototype
    def core_prefetch_pipeline(core, kernel, arrivals, epoch, participants):
        """Fill first, overlap next fill with this stage, then join across CCGs."""
        stages = kernel.prefetch_plan.stages
        MeshKernel.core_prefetch(core, stages[0].transfers.get(core.core_id, ()))
        core.var_atomic_barrier(arrivals, epoch, participants)
        for index, stage in enumerate(stages):
            if index + 1 < len(stages):
                transfers = stages[index + 1].transfers.get(core.core_id, ())
                if transfers:
                    with new_parallel_thread():
                        MeshKernel.core_prefetch(core, transfers)
            groups = kernel.prefetch_chunks[index][core.core_id]
            if groups:
                with new_parallel_thread():
                    MeshKernel.core_groups(core, groups)
            core.parallel_merge()
            # This join makes slot reuse safe even for a slow remote consumer.
            # Cores with no group still participate when they own cached data.
            core.var_atomic_barrier(arrivals, epoch, participants)

    @staticmethod
    @jit_program_prototype
    def program(device, kernel):
        if kernel.prefetch_plan is None:
            for core_id, chunks in kernel.bound_chunks.items():
                MeshKernel.core_groups(device.get_ccg_tile(core_id), chunks)
        else:
            participants = {core for core, groups in kernel.bound_groups.items() if groups}
            participants.update(core for stage in kernel.prefetch_plan.stages for core in stage.transfers)
            arrivals, epoch = VariableHandle.tmp(), VariableHandle.tmp()
            kernel.termination_barriers.append(epoch)
            for core_id in kernel.core_ids:
                if core_id in participants:
                    MeshKernel.core_prefetch_pipeline(device.get_ccg_tile(core_id), kernel,
                                                     arrivals, epoch, len(participants))

    def get_programs(self):
        return {"commands": self.program(self.device, self)}


class MeshLinearKernel(MeshKernel):
    kernel_type = MeshKernelType.LINEAR


class MeshConv2dKernel(MeshKernel):
    kernel_type = MeshKernelType.CONV2D


class MeshElementwiseKernel(MeshKernel):
    kernel_type = MeshKernelType.ELEMENTWISE


class MeshReductionKernel(MeshKernel):
    kernel_type = MeshKernelType.REDUCTION


class MeshSDPAKernel(MeshKernel):
    kernel_type = MeshKernelType.SDPA


class MeshMemCopyKernel(MeshKernel):
    kernel_type = MeshKernelType.MEMCOPY
