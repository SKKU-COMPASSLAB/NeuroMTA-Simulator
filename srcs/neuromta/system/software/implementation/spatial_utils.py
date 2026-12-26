"""Geometry-estimated resource accounting for Spatial.

Traffic is normalized against each directed link's one-second capacity.
These values measure assigned demand; they are not latency predictions or
measured utilization. Kernel ownership and transfer service are kept separate.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np

from neuromta.system.software.utils.compiler_lib import BufferAccess, _plan_shape, _plan_integer
from neuromta.system.software.utils.descriptor import MeshMemoryType, TensorMemoryLayout
from neuromta.system.software.utils.scheduler import (
    MeshDeviceScheduler, MeshKernelAIStats, MeshSchedulingDomain,
)


NOC_DIRECTIONS = ("top", "bottom", "right", "left")
_CAPACITY_REFERENCE_SECONDS = 1.0


def _readonly_array(value, shape, *, dtype=float, name="array") -> np.ndarray:
    """Copy an array into immutable storage, validating its physical shape."""
    array = np.array(value, dtype=dtype, copy=True)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}.")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(shape)


def _nonnegative_array(value, shape, name: str) -> np.ndarray:
    array = _readonly_array(value, shape, name=name)
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{name} must contain finite nonnegative values.")
    return array


class SpatialResourceSpec:
    """Physical CCG/NoC topology, link capacity, and DMA diagnostic identities."""

    def __init__(self, ccg_mesh, ccg_noc_coords, dma_tile_ids, dma_service_ids,
                 dma_tile_to_service, noc_shape, noc_valid_links,
                 noc_bytes_capacity, dma_writes_can_outlive_job):
        self.ccg_mesh = _readonly_array(ccg_mesh, np.shape(ccg_mesh), dtype=int, name="ccg_mesh")
        self.ccg_noc_coords = dict(ccg_noc_coords)
        self.dma_tile_ids = tuple(dma_tile_ids)
        self.dma_service_ids = tuple(dma_service_ids)
        self.dma_tile_to_service = dict(dma_tile_to_service)
        self.noc_shape = tuple(noc_shape)
        self.noc_valid_links = _readonly_array(noc_valid_links, (*self.noc_shape, 4), dtype=bool, name="noc_valid_links")
        self.noc_bytes_capacity = _nonnegative_array(noc_bytes_capacity, self.noc_valid_links.shape, "noc_bytes_capacity")
        self.dma_writes_can_outlive_job = dma_writes_can_outlive_job
        if self.ccg_mesh.ndim != 2 or not self.ccg_mesh.size:
            raise ValueError("ccg_mesh must be a nonempty two-dimensional grid.")
        ids = self.ccg_mesh[self.ccg_mesh >= 0]
        if len(set(ids)) != len(ids):
            raise ValueError("Physical CCG IDs must be unique.")
        if set(self.ccg_noc_coords) != set(ids) or any(
                not (0 <= y < self.noc_shape[0] and 0 <= x < self.noc_shape[1])
                for y, x in self.ccg_noc_coords.values()):
            raise ValueError("CCG NoC coordinates must match the physical grid.")
        expected = np.zeros_like(self.noc_valid_links)
        expected[1:, :, 0] = expected[:-1, :, 1] = True
        expected[:, :-1, 2] = expected[:, 1:, 3] = True
        if not np.array_equal(self.noc_valid_links, expected):
            raise ValueError("NoC links must match the directed mesh.")
        if (np.any(self.noc_bytes_capacity[expected] <= 0) or
                np.any(self.noc_bytes_capacity[~expected] != 0)):
            raise ValueError("Valid links need positive capacity; invalid links need zero.")
        if (set(self.dma_tile_to_service) != set(self.dma_tile_ids) or
                set(self.dma_tile_to_service.values()) != set(self.dma_service_ids) or
                len(self.dma_tile_ids) != len(self.dma_service_ids) or
                len(set(self.dma_service_ids)) != len(self.dma_service_ids)):
            raise ValueError("Each DMA tile must map to a distinct service.")

    @classmethod
    def from_runtime(cls, runtime_context) -> "SpatialResourceSpec":
        """Read physical capacities from a MeshAcceleratorRuntimeContext."""
        device = runtime_context.device
        ccg = device.ccg_context.config
        noc = device.icnt_context.config
        memory = device.mem_context
        mesh = np.asarray(device.get_ccg_tile_mesh(), dtype=int)
        ccg_ids = tuple(int(core_id) for core_id in runtime_context.ccg_tile_ids)
        dma_ids = tuple(int(tile_id) for tile_id in runtime_context.dma_tile_ids)
        if mesh.ndim != 2 or mesh.size == 0 or set(mesh.flat) - {-1} != set(ccg_ids):
            raise ValueError("The CCG grid and runtime CCG IDs disagree.")
        if len(ccg_ids) != len(set(ccg_ids)) or not dma_ids:
            raise ValueError("CCG and DMA IDs must be distinct and nonempty.")
        if len(set(dma_ids)) != len(dma_ids) or set(ccg_ids) & set(dma_ids):
            raise ValueError("CCG and DMA IDs must not overlap or repeat.")
        shape = tuple(int(dim) for dim in noc.shape)
        coords = {core_id: tuple(map(int, device.icnt_context.core_id_to_coord(core_id)))
                  for core_id in (*ccg_ids, *dma_ids)}
        if len(set(coords.values())) != len(coords) or any(
                not (0 <= y < shape[0] and 0 <= x < shape[1])
                for y, x in coords.values()):
            raise ValueError("Physical tiles have duplicate or invalid NoC coordinates.")
        services = {tile_id: int(memory.get_instance_id_with_dma_id(tile_id))
                    for tile_id in dma_ids}
        service_ids = tuple(sorted(set(services.values())))
        if (len(service_ids) != len(dma_ids)
                or len(service_ids) != memory.config.n_instance
                or any(memory.get_dma_id_with_instance_id(service) != tile_id
                       for tile_id, service in services.items())):
            raise ValueError("Each DMA tile must map to one distinct memory service.")
        clock = float(ccg.processor_clock_freq)
        if (not math.isfinite(clock) or clock <= 0
                or not math.isclose(clock, device.global_context.config.processor_clock_freq)
                or not math.isclose(clock, memory.config.processor_clock_freq)):
            raise ValueError("Device, CCG, and memory clocks must agree.")
        if noc.lightweight_channel_mode != "unidirectional":
            raise ValueError("Directed NoC pressure requires unidirectional links.")
        link_rate = (float(noc.flit_size)
                     * float(noc.lightweight_flits_per_cycle_per_channel)
                     * float(noc.subnets) * clock)
        if not math.isfinite(link_rate) or link_rate <= 0:
            raise ValueError("NoC link rate must be positive and finite.")
        valid = np.zeros((*shape, 4), dtype=bool)
        valid[1:, :, 0] = True   # top
        valid[:-1, :, 1] = True  # bottom
        valid[:, :-1, 2] = True  # right
        valid[:, 1:, 3] = True   # left
        return cls(
            ccg_mesh=mesh,
            ccg_noc_coords={core_id: coords[core_id] for core_id in ccg_ids},
            dma_tile_ids=dma_ids,
            dma_service_ids=service_ids,
            dma_tile_to_service=services,
            noc_shape=shape,
            noc_valid_links=valid,
            noc_bytes_capacity=valid.astype(float) * link_rate
                               * _CAPACITY_REFERENCE_SECONDS,
            dma_writes_can_outlive_job=(
                not memory.config.dramsim3_enable
                and memory.config.lightweight_write_completion_policy == "accept"),
        )

    @cached_property
    def ccg_positions(self):
        """Reuse the immutable physical grid's ID-to-coordinate conversion."""
        return {int(core): position for position, core in np.ndenumerate(self.ccg_mesh) if core >= 0}

    @property
    def ccg_ids(self) -> tuple[int, ...]:
        return tuple(int(core_id) for core_id in self.ccg_mesh.flat if core_id >= 0)


def project_noc_to_ccg(spec: SpatialResourceSpec, noc: np.ndarray) -> np.ndarray:
    """Take the peak valid incoming or outgoing link pressure at each CCG."""
    pressure = np.asarray(noc, dtype=float)
    if pressure.shape != spec.noc_valid_links.shape:
        raise ValueError("NoC pressure shape does not match the physical links.")
    result = np.zeros(spec.ccg_mesh.shape, dtype=float)
    directions = ((-1, 0, 0, 1), (1, 0, 1, 0),
                  (0, 1, 2, 3), (0, -1, 3, 2))
    for (mesh_y, mesh_x), core_id in np.ndenumerate(spec.ccg_mesh):
        if core_id < 0:
            continue
        y, x = spec.ccg_noc_coords[int(core_id)]
        values = []
        for dy, dx, outgoing, incoming in directions:
            if spec.noc_valid_links[y, x, outgoing]:
                values.append(pressure[y, x, outgoing])
            ny, nx = y + dy, x + dx
            if (0 <= ny < spec.noc_shape[0] and 0 <= nx < spec.noc_shape[1]
                    and spec.noc_valid_links[ny, nx, incoming]):
                values.append(pressure[ny, nx, incoming])
        result[mesh_y, mesh_x] = max(values, default=0.0)
    return result


def build_spatial_pressure(spec: SpatialResourceSpec, noc: np.ndarray, weights) -> np.ndarray:
    """Project routed traffic; a zero NoC coefficient disables pressure ranking."""
    return weights.noc * project_noc_to_ccg(spec, noc)


class SpatialTransferContribution:
    """Raw write-service diagnostic retained after its HostJob; no NoC demand."""

    def __init__(self, origin_execution_id, dma_bytes, retirement_cycle=None):
        if not origin_execution_id:
            raise ValueError("A transfer needs its originating execution ID.")
        self.origin_execution_id = origin_execution_id
        self.dma_bytes = _nonnegative_array(dma_bytes, np.shape(dma_bytes), "dma_bytes")
        if retirement_cycle is not None and retirement_cycle < 0:
            raise ValueError("retirement_cycle must be nonnegative.")
        self.retirement_cycle = retirement_cycle


class SpatialContribution:
    """Physical ownership, estimated routed bytes, and DMA-byte diagnostics."""

    def __init__(self, execution_id, owned_core_ids, noc_bytes, dma_bytes,
                 post_completion_transfer=None):
        if not execution_id or not owned_core_ids:
            raise ValueError("A kernel contribution needs an execution ID and owned CCGs.")
        if len(set(owned_core_ids)) != len(owned_core_ids):
            raise ValueError("Kernel ownership contains duplicate CCGs.")
        self.execution_id = execution_id
        self.owned_core_ids = tuple(owned_core_ids)
        self.noc_bytes = _nonnegative_array(noc_bytes, np.shape(noc_bytes), "noc_bytes")
        self.dma_bytes = _nonnegative_array(dma_bytes, np.shape(dma_bytes), "dma_bytes")
        if post_completion_transfer is not None and post_completion_transfer.origin_execution_id != execution_id:
            raise ValueError("Post-completion transfer belongs to another kernel.")
        self.post_completion_transfer = post_completion_transfer


def _normalize(raw: np.ndarray, capacity: np.ndarray) -> np.ndarray:
    return np.divide(raw, capacity, out=np.zeros_like(raw), where=capacity > 0)


@dataclass
class SpatialWorkingState:
    """Private ownership and NoC-only assigned demand for one scheduling call."""

    spec: SpatialResourceSpec
    weights: object
    B: np.ndarray
    N: np.ndarray
    U: np.ndarray

    @classmethod
    def empty_from_runtime(cls, spec, runtime_context, weights):
        vacancy = runtime_context.ccg_kernel_vacancy
        if set(vacancy) != set(spec.ccg_ids):
            raise ValueError("Runtime CCG vacancy does not match the resource specification.")
        occupied = np.array([[core < 0 or not vacancy[int(core)]
                              for core in row] for row in spec.ccg_mesh], dtype=bool)
        noc = np.zeros(spec.noc_valid_links.shape, dtype=float)
        return cls(spec, weights, occupied, noc, build_spatial_pressure(spec, noc, weights))

    def copy(self):
        return SpatialWorkingState(self.spec, self.weights, self.B.copy(), self.N.copy(), self.U.copy())

    def add_provisional(self, contribution):
        """Reserve ownership and charge one selected kernel before the next."""
        _validate_kernel(self.spec, contribution)
        positions = np.isin(self.spec.ccg_mesh, contribution.owned_core_ids)
        if np.any(self.B[positions]):
            raise ValueError("Provisional placement overlaps an occupied CCG.")
        self.B[positions] = True
        self.N += _normalize(contribution.noc_bytes, self.spec.noc_bytes_capacity)
        self.U = build_spatial_pressure(self.spec, self.N, self.weights)


def _validate_transfer(spec, contribution):
    if contribution.dma_bytes.shape != (len(spec.dma_service_ids),):
        raise ValueError("DMA diagnostics must use one entry per engine.")


def _validate_kernel(spec, contribution):
    if (not set(contribution.owned_core_ids).issubset(spec.ccg_ids) or
            contribution.noc_bytes.shape != spec.noc_valid_links.shape or
            contribution.dma_bytes.shape != (len(spec.dma_service_ids),) or
            np.any(contribution.noc_bytes[~spec.noc_valid_links])):
        raise ValueError("Kernel traffic does not match physical resources.")
    transfer = contribution.post_completion_transfer
    if transfer is not None:
        _validate_transfer(spec, transfer)
        if np.any(transfer.dma_bytes > contribution.dma_bytes):
            raise ValueError("A retained transfer cannot exceed its kernel diagnostic.")


class SpatialPressureLedger:
    """Active kernel and independently retiring DMA-transfer contributions."""

    def __init__(self, spec: SpatialResourceSpec, weights):
        self.spec = spec
        self.weights = weights
        self.active_kernels: dict[str, SpatialContribution] = {}
        self.active_transfers: dict[str, SpatialTransferContribution] = {}
        self.state: SpatialWorkingState | None = None

    def register_kernel(self, contribution: SpatialContribution,
                        runtime_context) -> None:
        """Register once after successful physical dispatch, never during search."""
        _validate_kernel(self.spec, contribution)
        key = contribution.execution_id
        if key in self.active_kernels or key in self.active_transfers:
            raise ValueError(f"Duplicate active execution ID: {key}.")
        occupied = {core_id for item in self.active_kernels.values()
                    for core_id in item.owned_core_ids}
        if occupied.intersection(contribution.owned_core_ids):
            raise ValueError("Active kernels cannot own the same CCG.")
        if any(runtime_context.ccg_kernel_vacancy[core_id]
               for core_id in contribution.owned_core_ids):
            raise ValueError("A dispatched kernel must own reserved physical CCGs.")
        self.active_kernels[key] = contribution
        self.rebuild(runtime_context)

    def retire_kernel(self, execution_id: str, runtime_context,
                      *, completion_cycle: int,
                      transfer_retirement_cycle: int | None = None) -> None:
        """Remove one kernel; retain its DRAM service until actual retirement."""
        contribution = self.active_kernels.pop(execution_id)
        transfer = contribution.post_completion_transfer
        if (transfer is not None and transfer_retirement_cycle is not None
                and transfer_retirement_cycle > completion_cycle):
            self.active_transfers[execution_id] = SpatialTransferContribution(
                transfer.origin_execution_id, transfer.dma_bytes, transfer_retirement_cycle)
        self.rebuild(runtime_context)

    def retire_transfers(self, cycle: int, runtime_context) -> None:
        """Discard only transfers whose simulator retirement event has passed."""
        expired = tuple(key for key, transfer in self.active_transfers.items()
                        if transfer.retirement_cycle <= cycle)
        if expired:
            for key in expired:
                del self.active_transfers[key]
            self.rebuild(runtime_context)

    def rebuild(self, runtime_context) -> SpatialWorkingState:
        """Recompute normalized pressure from live records and actual vacancy."""
        state = SpatialWorkingState.empty_from_runtime(
            self.spec, runtime_context, self.weights)
        noc = np.zeros_like(state.N)
        for contribution in self.active_kernels.values():
            noc += contribution.noc_bytes
        # Retained DMA service diagnostics do not add traffic to completed routes.
        state.N = _normalize(noc, self.spec.noc_bytes_capacity)
        state.U = build_spatial_pressure(self.spec, state.N, self.weights)
        self.state = state
        return state

@dataclass
class SpatialTensorInventory:
    """Private memory-vacancy snapshot and committed tensor references."""

    runtime_context: object
    domain: MeshSchedulingDomain
    scheduler: object
    persistent_placements: dict
    local_vacancy: dict[int, list[tuple[int, int]]]
    device_vacancy: dict[int, list[tuple[int, int]]]
    provisional_placements: dict

    @classmethod
    def from_runtime(cls, runtime_context, domain: MeshSchedulingDomain,
                     scheduler, persistent_placements=None) -> "SpatialTensorInventory":
        """Snapshot bank vacancies; keep committed locations by reference."""
        return cls(
            runtime_context, domain, scheduler,
            dict(persistent_placements or {}),
            {owner: list(ranges) for owner, ranges in
             runtime_context.local_cache_vacancy.items()},
            {owner: list(ranges) for owner, ranges in
             runtime_context.device_memory_vacancy.items()},
            {},
        )

    def copy(self) -> "SpatialTensorInventory":
        return SpatialTensorInventory(
            self.runtime_context, self.domain, self.scheduler,
            dict(self.persistent_placements),
            {owner: list(ranges) for owner, ranges in self.local_vacancy.items()},
            {owner: list(ranges) for owner, ranges in self.device_vacancy.items()},
            {stats: placement.copy() for stats, placement in self.provisional_placements.items()},
        )

    def reserve(self, plan: "SpatialTensorPlan") -> None:
        """Apply selected tensor reservations to this private snapshot."""
        runtime = self.runtime_context
        local_trial = {owner: list(ranges) for owner, ranges in
                       self.local_vacancy.items()}
        device_trial = {owner: list(ranges) for owner, ranges in
                        self.device_vacancy.items()}
        for bank in plan.allocated_banks:
            if bank.mem_type == MeshMemoryType.LOCAL_CACHE:
                vacancy = local_trial[bank.owner_id]
            else:
                dma_id = runtime.device.mem_context.get_dma_id_with_address(bank.addr)
                vacancy = device_trial[dma_id]
            runtime._update_memory_allocation_info(vacancy, bank.addr, bank.size)
        self.local_vacancy = local_trial
        self.device_vacancy = device_trial
        self.provisional_placements.update({stats: placement.copy()
                                            for stats, placement in plan.placement_map.items()})
        self.persistent_placements.update(plan.persistent_placements)


class SpatialTensorPlan:
    """Bank-level trial placements and reservations, detached from live stats."""

    def __init__(self, tensor_placements, allocated_banks, persistent_placements,
                 placement_map, dma_service_ids, *, group_mapping_cache=None):
        self.tensor_placements = tuple((stats, placement.copy())
                                       for stats, placement in tensor_placements)
        self.allocated_banks = tuple(bank.copy() for bank in allocated_banks)
        self.persistent_placements = tuple(persistent_placements)
        self.placement_map = {stats: placement.copy()
                              for stats, placement in placement_map.items()}
        self.dma_service_ids = tuple(dma_service_ids)
        # Discarded with this tensor plan; never retained by the compiled descriptor.
        self.group_mapping_cache = {} if group_mapping_cache is None else group_mapping_cache


def plan_candidate_tensors(workload, kernel_desc, mesh: np.ndarray,
                           inventory: SpatialTensorInventory) -> SpatialTensorPlan | None:
    """Plan banks using the shared planner without placing compiled tensors."""
    runtime = inventory.runtime_context
    domain_cores = set(inventory.domain.ccg_tile_mesh.flat)
    domain_dma = set(inventory.domain.dma_ids)
    used_stats = [workload.get_tensor_stats(desc)
                  for desc in kernel_desc.input_tensors + kernel_desc.output_tensors]
    for stats in used_stats:
        placement = (stats.tile_placement if stats.is_placed else
                     inventory.provisional_placements.get(stats))
        if placement is None:
            continue
        descriptor = stats.tensor_desc
        for bank in placement.iter_allocations():
            if bank.addr < 0 or bank.size < descriptor.get_tile_size():
                raise ValueError("A committed tensor has an invalid placement.")
            if bank.mem_type == MeshMemoryType.LOCAL_CACHE:
                if bank.owner_id not in domain_cores:
                    raise ValueError("A committed tensor lies outside the scheduling domain.")
            elif bank.mem_type == MeshMemoryType.DEVICE_MEMORY:
                dma_id = runtime.device.mem_context.get_dma_id_with_address(bank.addr)
                if dma_id not in domain_dma:
                    raise ValueError("A committed tensor uses DMA outside the domain.")
            else:
                raise ValueError("A tensor has unsupported memory placement.")
    group_mapping_cache = {}
    planned = inventory.scheduler._plan_tensor_placements(
        runtime, workload, kernel_desc, mesh,
        inventory.persistent_placements, inventory.domain,
        local_vacancy_snapshot=inventory.local_vacancy,
        device_vacancy_snapshot=inventory.device_vacancy,
        existing_placements=inventory.provisional_placements,
        group_mapping_cache=group_mapping_cache)
    if planned is None:
        return None
    placements, banks, persistent = planned
    overlay = dict(inventory.provisional_placements)
    overlay.update(placements)
    # Capture reused live locations as well as new ones. Commit can then
    # detect a tensor that was released or moved after this candidate mapped.
    for stats in used_stats:
        if stats.is_placed and stats not in overlay:
            overlay[stats] = (stats.tile_placement.copy() if stats.is_placed else None)
    services = set()
    for stats in used_stats:
        tiles = overlay.get(stats) if stats in overlay else stats.tile_placement
        if not tiles:
            return None
        if tiles.mem_type == MeshMemoryType.DEVICE_MEMORY:
            for owner_id in tiles.owner_ids:
                services.add(runtime.device.mem_context.get_instance_id_with_dma_id(owner_id))
    return SpatialTensorPlan(tuple(placements), tuple(banks), tuple(persistent),
                             overlay, tuple(sorted(services)), group_mapping_cache=group_mapping_cache)


class _PhysicalTraffic:
    """Route aggregated estimates or diagnostic transfers over physical links."""

    def __init__(self, runtime_context, spec: SpatialResourceSpec):
        self.runtime = runtime_context
        self.spec = spec
        self.noc = np.zeros(spec.noc_valid_links.shape, dtype=float)
        self.reads = np.zeros(len(spec.dma_service_ids), dtype=float)
        self.writes = np.zeros(len(spec.dma_service_ids), dtype=float)
        self.service_index = {service: index for index, service in
                              enumerate(spec.dma_service_ids)}

    def bank_owner(self, bank) -> int:
        if bank.mem_type == MeshMemoryType.DEVICE_MEMORY:
            return int(self.runtime.device.mem_context.get_dma_id_with_address(bank.addr))
        return int(bank.owner_id)

    def emit(self, source: int, destination: int, size: float) -> None:
        """Record a physical transfer once per link traversed."""
        size = float(size)
        if size <= 0 or source == destination:
            return
        src_service = self.spec.dma_tile_to_service.get(source)
        dst_service = self.spec.dma_tile_to_service.get(destination)
        if src_service is not None:
            self.reads[self.service_index[src_service]] += size
        if dst_service is not None:
            self.writes[self.service_index[dst_service]] += size
        # The current DMA write RPC carries data from DMA to the requester.
        # Match that physical NoC direction while recording write service.
        route_source, route_destination = (
            (destination, source) if dst_service is not None and
            src_service is None else (source, destination))
        icnt = self.runtime.device.icnt_context
        start = icnt.core_id_to_coord(route_source)
        end = icnt.core_id_to_coord(route_destination)
        # Match IcntSimulator.get_xy_route: X hops first, then Y hops.
        y, x = start
        end_y, end_x = end
        while x != end_x:
            direction = 2 if end_x > x else 3
            if not self.spec.noc_valid_links[y, x, direction]:
                raise ValueError("A transfer traverses a nonexistent NoC link.")
            self.noc[y, x, direction] += size
            x += 1 if end_x > x else -1
        while y != end_y:
            direction = 1 if end_y > y else 0
            if not self.spec.noc_valid_links[y, x, direction]:
                raise ValueError("A transfer traverses a nonexistent NoC link.")
            self.noc[y, x, direction] += size
            y += 1 if end_y > y else -1


def _collect_stage_bytes(kernel, traffic: _PhysicalTraffic):
    """Diagnostic only: trace bound transfers for comparison with estimates."""
    for source, destination, size in kernel.iter_transfers():
        traffic.emit(source, destination, size)


def _traffic_storage_region(tensor, region):
    """Transform one logical tile box through a view chain in O(rank * depth)."""
    low, extent = region
    while tensor.parent is not None:
        parent = tensor.parent
        if tensor.view_kind == "permute":
            first, sizes = [0] * len(low), [0] * len(low)
            for axis, parent_axis in enumerate(tensor.view_params[0]):
                first[parent_axis], sizes[parent_axis] = low[axis], extent[axis]
            low, extent = tuple(first), tuple(sizes)
        elif tensor.view_kind == "expand":
            low = tuple(0 if size == 1 else value for size, value in zip(parent.grid, low[-len(parent.grid):]))
            extent = tuple(1 if size == 1 else value for size, value in zip(parent.grid, extent[-len(parent.grid):]))
        elif tensor.view_kind == "slice":
            offsets = (tensor.view_params[1] if len(tensor.view_params) > 1 else
                       tuple(index * tile for index, tile in zip(tensor.view_params[0], parent.tile_shape)))
            first = tuple((offset + index * tile) // parent_tile
                          for offset, index, tile, parent_tile in zip(offsets, low, tensor.tile_shape, parent.tile_shape))
            stop = tuple(min(size, (offset + (index + count) * tile + parent_tile - 1) // parent_tile)
                         for offset, index, count, tile, parent_tile, size in
                         zip(offsets, low, extent, tensor.tile_shape, parent.tile_shape, parent.grid))
            low, extent = first, tuple(end - begin for begin, end in zip(first, stop))
        else:
            # A reshaped/irregular view may scatter inside its root allocation.
            return None
        tensor = parent
    return low, extent


def _traffic_bank_weights(descriptor, placement, tensor, region, *, approximate=False):
    """Distribute a bounded tile box over banks without resolving tile addresses."""
    banks = len(placement.owner_ids)
    uniform = tuple(1.0 / banks for _ in range(banks))
    box = _traffic_storage_region(tensor, region)
    if box is None:
        return uniform
    low, extent = box
    grid = descriptor.storage_desc.reserved_tile_grid_shape
    if len(low) != len(grid) or any(size <= 0 for size in extent):
        return uniform
    # Flatten leading axes using reserved storage strides, not logical view strides.
    first_row, last_row = 0, 0
    for size, begin, number in zip(grid[:-1], low[:-1], extent[:-1]):
        first_row = first_row * size + begin
        last_row = last_row * size + begin + number - 1
    first_col, last_col = low[-1], low[-1] + extent[-1]
    if placement.layout == TensorMemoryLayout.INTERLEAVED:
        first = first_row * placement.tile_cols + first_col
        stop = last_row * placement.tile_cols + last_col
        # Exact bank residues for contiguous regular boxes; otherwise use interleaving.
        if approximate or stop - first != math.prod(extent):
            return uniform
        count = stop - first
        complete, tail = divmod(count, banks)
        return tuple((complete + int((bank - first) % banks < tail)) / count for bank in range(banks))
    ny = (placement.tile_rows + placement.shard_rows - 1) // placement.shard_rows
    nx = (placement.tile_cols + placement.shard_cols - 1) // placement.shard_cols
    counts = []
    for bank in range(banks):
        if placement.column_major:
            sx, sy = divmod(bank, ny)
        else:
            sy, sx = divmod(bank, nx)
        height = max(0, min(last_row + 1, (sy + 1) * placement.shard_rows) - max(first_row, sy * placement.shard_rows))
        width = max(0, min(last_col, (sx + 1) * placement.shard_cols) - max(first_col, sx * placement.shard_cols))
        counts.append(height * width if sy < ny and sx < nx else 0)
    total = sum(counts)
    return tuple(count / total for count in counts) if total else uniform


def estimate_spatial_traffic(workload, kernel_stats, mesh, tensor_plan, runtime_context, spec):
    """Estimate direct-read endpoint bytes from Program geometry and one mapping."""
    from neuromta.system.software.utils.runtime_utils import _tensor_bindings, _map_command_groups

    descriptor = kernel_stats.kernel_desc
    inputs = _tensor_bindings(workload, descriptor.input_tensors, tensor_plan.placement_map)
    assignment = _map_command_groups(kernel_stats, mesh, inputs,
                                    group_mapping_cache=tensor_plan.group_mapping_cache)
    tensors = descriptor.input_tensors + descriptor.output_tensors
    placements = _tensor_bindings(workload, tensors, tensor_plan.placement_map)
    plan, endpoints = kernel_stats.compiled_plan, {}
    traffic = _PhysicalTraffic(runtime_context, spec)
    # Owner tables are per tensor, not per Group or tile.
    owners = []
    for stats in placements:
        placement = stats.tile_placement
        if placement.mem_type == MeshMemoryType.DEVICE_MEMORY:
            ids = tuple(int(runtime_context.device.mem_context.get_dma_id_with_address(origin + placement.base_offset))
                        for origin in placement.bank_origins)
        else:
            ids = tuple(int(owner) for owner in placement.owner_ids)
        owners.append(ids)
    for core, group_ids in assignment.items():
        for group_id in group_ids:
            program = plan.group_program(group_id)
            for record in plan.estimate_group_traffic(group_id):
                index = record.tensor_index
                tensor = program.output if record.direction == BufferAccess.WRITE else program.inputs[index]
                placement = placements[index].tile_placement
                weights = _traffic_bank_weights(tensors[index], placement, tensor, record.region,
                                                approximate=record.approximate)
                for owner, fraction in zip(owners[index], weights):
                    if fraction <= 0 or owner == core:
                        continue
                    pair = (core, owner) if record.direction == BufferAccess.WRITE else (owner, core)
                    endpoints[pair] = endpoints.get(pair, 0.0) + record.transfer_bytes * fraction
    # One route walk per aggregated endpoint pair, including DMA RPC direction.
    for (source, destination), size in endpoints.items():
        traffic.emit(source, destination, size)
    return assignment, traffic


class SpatialKernelPlan:
    """One selected placement, Group mapping, and geometry-estimated demand."""

    def __init__(self, mesh, target_core_count, tensor_plan, contribution,
                 dma_read_bytes, dma_write_bytes, group_assignments):
        self.mesh = np.array(mesh, dtype=int, copy=True)
        self.target_core_count = target_core_count
        self.tensor_plan = tensor_plan
        self.contribution = contribution
        self.dma_read_bytes = np.array(dma_read_bytes, copy=True)
        self.dma_write_bytes = np.array(dma_write_bytes, copy=True)
        self.group_assignments = {int(core): tuple(groups) for core, groups in group_assignments.items()}


def prepare_spatial_kernel(workload, kernel_stats, mesh, tensor_inventory,
                           working_state: SpatialWorkingState, *, execution_id=None, target_core_count=None
                           ) -> SpatialKernelPlan | None:
    """Prepare the selected mesh once without changing live runtime state.

    Return None for temporary ownership or tensor-bank infeasibility. Invalid
    compiled metadata and domain-incompatible placements raise ValueError.
    """
    spec = working_state.spec
    inventory = tensor_inventory
    mesh = np.asarray(mesh)
    if (mesh.ndim != 2 or mesh.size == 0 or
            not np.issubdtype(mesh.dtype, np.integer) or np.any(mesh < 0) or
            len(set(mesh.flat)) != mesh.size):
        raise ValueError("Candidate mesh must contain distinct physical CCG IDs.")
    shape = tuple(mesh.shape)
    if kernel_stats.compiled_plan is None:
        raise ValueError("Candidate requires compiled command groups.")
    kernel_stats.validate_execution_shape(shape)
    if not inventory.scheduler._is_domain_submesh(mesh, inventory.domain):
        raise ValueError("Candidate mesh is outside the scheduling domain.")
    if kernel_stats.is_placed and not np.array_equal(kernel_stats.ccg_tile_mesh, mesh):
        raise ValueError("Candidate changes a manual physical placement.")
    positions = np.isin(spec.ccg_mesh, mesh)
    if positions.sum() != mesh.size:
        raise ValueError("Candidate contains a CCG outside the device.")
    if np.any(working_state.B[positions]):
        return None
    minimum = (inventory.scheduler.minimum_core_count(kernel_stats)
               if hasattr(inventory.scheduler, "minimum_core_count") else
               max(1, math.ceil(0.5 * kernel_stats.fixed_core_count)))
    if mesh.size < minimum:
        raise ValueError("Selected mesh violates the resize threshold.")
    target = kernel_stats.fixed_core_count if target_core_count is None else target_core_count
    if not mesh.size <= target <= kernel_stats.fixed_core_count:
        raise ValueError("Selected mesh exceeds its frozen target or compiler demand.")
    plan = plan_candidate_tensors(workload, kernel_stats.kernel_desc, mesh,
                                  inventory)
    if plan is None:
        return None
    assignment, traffic = estimate_spatial_traffic(
        workload, kernel_stats, mesh, plan, inventory.runtime_context, spec)
    if execution_id is None:
        kernel_id = next(key for key, stats in workload.kernel_stats_map.items()
                         if stats is kernel_stats)
        execution_id = f"candidate/{kernel_id}"
    post_transfer = (SpatialTransferContribution(
        execution_id, traffic.writes)
        if spec.dma_writes_can_outlive_job and np.any(traffic.writes)
        else None)
    contribution = SpatialContribution(
        execution_id, tuple(int(core_id) for core_id in mesh.flat),
        traffic.noc, traffic.reads + traffic.writes,
        post_completion_transfer=post_transfer)
    _validate_kernel(spec, contribution)
    return SpatialKernelPlan(mesh, target, plan, contribution,
                             traffic.reads, traffic.writes, assignment)


def _input_bank_weights(workload, kernel_desc, inventory):
    """Read input storage endpoints without allocating memory or resolving tiles."""
    runtime, domain = inventory.runtime_context, inventory.domain
    domain_cores, domain_dma = set(domain.ccg_tile_mesh.flat), set(domain.dma_ids)
    weights = {}
    details = {"fallback_inputs": 0, "unknown_inputs": 0}
    for tensor in kernel_desc.input_tensors:
        stats = workload.get_tensor_stats(tensor)
        placement = inventory.provisional_placements.get(stats, stats.tile_placement)
        root = tensor.storage_desc
        if placement is None and root is not tensor:
            try:
                owner = workload.get_tensor_stats(root)
            except ValueError:
                owner = None  # Persistent roots may exist only in the shared registry.
            if owner is not None:
                placement = inventory.provisional_placements.get(owner, owner.tile_placement)
        if placement is None and root.is_persistent:
            owner = inventory.persistent_placements.get(root.persistent_state_id)
            if owner is not None:
                placement = inventory.provisional_placements.get(owner, owner.tile_placement)
        if placement is None:
            if root.preferred_mem != MeshMemoryType.DEVICE_MEMORY:
                details["unknown_inputs"] += 1
                continue
            endpoints = tuple(domain.dma_ids)
            details["fallback_inputs"] += 1
        else:
            placement.validate()
            if placement.mem_type == MeshMemoryType.LOCAL_CACHE:
                endpoints = placement.owner_ids
                if any(core not in domain_cores or core not in runtime.ccg_kernel_vacancy for core in endpoints):
                    raise ValueError("An input bank lies outside the scheduling domain.")
            elif placement.mem_type == MeshMemoryType.DEVICE_MEMORY:
                endpoints = tuple(runtime.device.mem_context.get_dma_id_with_address(origin + placement.base_offset)
                                  for origin in placement.bank_origins)
            else:
                raise ValueError("An input bank uses unsupported memory.")
        if not endpoints:
            raise ValueError("Input locality requires at least one storage endpoint.")
        if placement is None or placement.mem_type == MeshMemoryType.DEVICE_MEMORY:
            if any(core not in domain_dma for core in endpoints):
                raise ValueError("An input bank uses DMA outside the scheduling domain.")
        share = tensor.get_size() / len(endpoints)
        for core in endpoints:
            point = tuple(runtime.device.icnt_context.core_id_to_coord(int(core)))
            if (len(point) != 2 or any(not 0 <= v < bound for v, bound in
                                       zip(point, runtime.device.icnt_context.config.shape))):
                raise ValueError("An input bank has invalid physical NoC coordinates.")
            weights[point] = weights.get(point, 0.0) + share
    details["endpoint_count"] = len(weights)
    return weights, details


def build_input_distance_map(spec, domain, bank_weights):
    """Build a domain-shaped mean hop-distance field from compact bank weights."""
    mesh = domain.ccg_tile_mesh
    valid = mesh >= 0
    result = np.zeros(mesh.shape, dtype=float)
    if not bank_weights:
        return result
    total = sum(bank_weights.values())
    if not math.isfinite(total) or total <= 0 or any(not math.isfinite(w) or w < 0 for w in bank_weights.values()):
        raise ValueError("Input bank weights must be finite, nonnegative, and have a positive sum.")
    coords = np.array([spec.ccg_noc_coords[int(core)] for core in mesh[valid]], dtype=float).reshape(-1, 2)
    values = np.zeros(len(coords), dtype=float)
    for point, weight in bank_weights.items():
        if len(point) != 2 or any(not 0 <= v < bound for v, bound in zip(point, spec.noc_shape)):
            raise ValueError("An input bank has invalid physical NoC coordinates.")
        values += (weight / total) * np.abs(coords - point).sum(axis=1)
    result[valid] = values
    return result


def iter_spatial_mesh_shapes(preferred_shape, minimum_core_count, mesh_bounds):
    """Rank bounded integer rectangles by area, then similarity to preferred."""
    preferred = _plan_shape(preferred_shape)
    height, width = _plan_shape(mesh_bounds)
    maximum = math.prod(preferred)
    minimum = _plan_integer(minimum_core_count, "minimum_core_count", 1)
    if minimum > maximum:
        raise ValueError("Minimum CCG count exceeds the preferred mesh area.")
    shapes = [(h, w) for h in range(1, min(height, maximum) + 1)
              for w in range(max(1, (minimum + h - 1) // h), min(width, maximum // h) + 1)]
    # An axis may grow when reshaping; only total area is constrained by demand.
    yield from sorted(shapes, key=lambda shape: (
        -math.prod(shape), shape != preferred,
        abs(shape[0] - preferred[0]) + abs(shape[1] - preferred[1]), shape))


def select_spatial_mesh(working_state: SpatialWorkingState, kernel_stats,
                        domain: MeshSchedulingDomain, shapes=None, *, minimum_core_count=None,
                        input_distance=None):
    """Find the largest feasible area, then its least-pressure shape and anchor.

    With input_distance, score is a normalized pressure/locality sum. Otherwise
    it is the original weighted NoC sum. Area always takes precedence over cost.
    No prospective traffic, address binding, or executor is constructed here.
    """
    spec_mesh, domain_mesh = working_state.spec.ccg_mesh, domain.ccg_tile_mesh
    if (working_state.B.shape != spec_mesh.shape or
            working_state.U.shape != spec_mesh.shape or
            not np.all(np.isfinite(working_state.U))):
        raise ValueError("B and U must match the finite physical CCG grid.")
    fixed = kernel_stats.fixed_core_count
    if fixed is None or kernel_stats.compiled_plan is None:
        raise ValueError("Spatial requires a device-targeted preferred shape and plan.")
    minimum = (max(1, math.ceil(0.5 * fixed)) if minimum_core_count is None else
               _plan_integer(minimum_core_count, "minimum_core_count", 1))
    if shapes is None:
        shapes = ((kernel_stats.preferred_ccg_mesh_shape,) if kernel_stats.is_placed else
                  tuple(iter_spatial_mesh_shapes(kernel_stats.preferred_ccg_mesh_shape, minimum,
                                                 kernel_stats.compiled_plan.mesh_bounds)))
    shapes = tuple(_plan_shape(shape) for shape in shapes)
    if not shapes or any(not minimum <= math.prod(shape) <= fixed for shape in shapes):
        raise ValueError("Placement shapes must respect the compiler count and resize threshold.")
    if any(math.prod(b) > math.prod(a) for a, b in zip(shapes, shapes[1:])):
        raise ValueError("Placement shapes must follow nonincreasing area order.")
    for shape in shapes:
        kernel_stats.validate_execution_shape(shape)
    physical = working_state.spec.ccg_positions
    occupied = np.ones(domain_mesh.shape, dtype=np.int64)
    missing = (domain_mesh < 0).astype(np.int64)
    pressure = np.zeros(domain_mesh.shape, dtype=float)
    for position, core in np.ndenumerate(domain_mesh):
        if core < 0:
            continue
        if int(core) not in physical:
            raise ValueError("Scheduling domain contains a CCG outside the device.")
        source = physical[int(core)]
        occupied[position] = working_state.B[source]
        pressure[position] = working_state.U[source]

    manual = np.asarray(kernel_stats.ccg_tile_mesh) if kernel_stats.is_placed else None
    if manual is not None:
        if shapes != (tuple(manual.shape),) or np.any(manual < 0):
            raise ValueError("Manual placement violates the compiled shape or domain.")
        if not MeshDeviceScheduler._is_domain_submesh(manual, domain):
            raise ValueError("Manual placement is outside the scheduling domain.")
        origin = physical.get(int(manual.flat[0]))
        h, w = manual.shape
        if origin is None or not np.array_equal(spec_mesh[origin[0]:origin[0]+h, origin[1]:origin[1]+w], manual):
            raise ValueError("Manual placement is not a physical CCG rectangle.")

    def prefix(array):
        return np.pad(array.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))

    occupied_sum, missing_sum = prefix(occupied), prefix(missing)
    cost = pressure
    if input_distance is not None and working_state.weights.locality > 0 and manual is None:
        distance = np.asarray(input_distance, dtype=float)
        if distance.shape != domain_mesh.shape or not np.all(np.isfinite(distance)) or np.any(distance < 0):
            raise ValueError("Input distance must match the domain and contain finite nonnegative values.")
        valid = domain_mesh >= 0
        noc_max = np.max(pressure[valid], initial=0.0)
        distance_max = np.max(distance[valid], initial=0.0)
        # U already includes noc; explicitly restore its coefficient after normalization.
        cost = (pressure / noc_max * working_state.weights.noc if noc_max > 0 else np.zeros_like(pressure))
        if distance_max > 0:
            cost = cost + working_state.weights.locality * distance / distance_max
    pressure_sum = prefix(cost.astype(np.longdouble))

    def windows(table, h, w):
        return table[h:, w:] - table[:-h, w:] - table[h:, :-w] + table[:-h, :-w]

    structural_fit, best, best_shape = False, None, None
    for rank, shape in enumerate(shapes):
        # Exhaust equal-area alternatives before returning, but never trade area for pressure.
        if best is not None and math.prod(shape) < math.prod(best_shape):
            return best_shape, best[2:], best[0]
        h, w = shape
        if h > domain_mesh.shape[0] or w > domain_mesh.shape[1]:
            continue
        sums, busy = windows(pressure_sum, h, w), windows(occupied_sum, h, w)
        for y, x in np.argwhere(windows(missing_sum, h, w) == 0):
            y, x = int(y), int(x)
            mesh = domain_mesh[y:y+h, x:x+w]
            if manual is not None and not np.array_equal(mesh, manual):
                continue
            py, px = physical[int(mesh[0, 0])]
            if not np.array_equal(spec_mesh[py:py+h, px:px+w], mesh):
                continue
            structural_fit = True
            if busy[y, x]:
                continue
            key = (float(sums[y, x]), rank, y, x)
            if best is None or key < best:
                best, best_shape = key, shape
    if best is not None:
        return best_shape, best[2:], best[0]
    if not structural_fit:
        raise ValueError("No threshold-compliant rectangle fits the physical scheduling domain.")
    return None


def generate_spatial_schedule(ready_ids, action_map, runtime_context,
                              persistent_tensors, ledger: SpatialPressureLedger,
                              policy, *, scheduler=None, protected_execution_id: str | None = None
                              ) -> tuple[tuple[str, SpatialKernelPlan], ...]:
    """Choose a ready subset using frozen quotas and aging-protected bypass.

    The result is entirely provisional: physical CCG and memory vacancies,
    compiled placements, and the active ledger remain unchanged. The caller
    commits the selected subset before the runtime creates HostJobs. A blocked
    protected ID drains its domain; ordinary failures allow later work to run.
    """
    ordered = tuple(ready_ids)[:policy.max_ready_kernels]
    if not ordered:
        return ()
    if ledger.state is None:
        raise RuntimeError("Rebuild physical pressure before generating a schedule.")
    if scheduler is None:
        scheduler = MeshDeviceScheduler()
    mapping_views = (scheduler._ready_kernel_mappings(
        ordered, action_map, runtime_context)
        if hasattr(scheduler, "_ready_kernel_mappings") else {})
    first_domain = action_map[ordered[0]][2]
    inventory = SpatialTensorInventory.from_runtime(
        runtime_context, first_domain, scheduler, persistent_tensors)
    working = ledger.state.copy()
    # Keep direct generator calls consistent with the supplied policy. In the
    # scheduler path these are already the ledger's configured weights.
    working.weights = policy.weights
    working.U = build_spatial_pressure(
        working.spec, working.N, working.weights)
    selected = []
    protected_cores = set()

    for execution_id in ordered:
        action, workload_state, domain, _ = action_map[execution_id]
        workload = workload_state.compiled_workload
        kernel_stats = workload.get_kernel_stats(action.kernel_id)
        inventory.domain = domain
        diagnostics = scheduler._decision_metadata.get("resizing", {}).get(execution_id)
        if diagnostics is not None:
            diagnostics["protected"] = execution_id == protected_execution_id
        # Physical membership also covers domains with different names that overlap.
        domain_cores = {int(core) for core in domain.ccg_tile_mesh.flat if core >= 0}
        if protected_cores.intersection(domain_cores):
            if diagnostics is not None:
                diagnostics["status"] = "deferred_protection"
            continue
        minimum = (scheduler.minimum_core_count(kernel_stats)
                   if hasattr(scheduler, "minimum_core_count") else
                   max(1, math.ceil(0.5 * kernel_stats.fixed_core_count)))
        distance = None
        if policy.weights.locality > 0 and not kernel_stats.is_placed:
            banks, details = _input_bank_weights(workload, kernel_stats.kernel_desc, inventory)
            if banks:
                distance = build_input_distance_map(working.spec, domain, banks)
            if diagnostics is not None:
                diagnostics["locality"] = details
        placement = select_spatial_mesh(
            working, kernel_stats, domain, shapes=mapping_views.get(execution_id),
            minimum_core_count=minimum, input_distance=distance)
        if placement is None:
            if diagnostics is not None:
                diagnostics["status"] = "blocked_ownership"
            if execution_id == protected_execution_id:
                protected_cores.update(domain_cores)
            continue
        (height, width), (y, x), _ = placement
        mesh = domain.ccg_tile_mesh[y:y + height, x:x + width]
        best = prepare_spatial_kernel(
            workload, kernel_stats, mesh, inventory, working,
            execution_id=execution_id,
            target_core_count=(math.prod(mapping_views[execution_id][0])
                               if execution_id in mapping_views else kernel_stats.fixed_core_count))

        if best is None:
            if diagnostics is not None:
                diagnostics["status"] = "blocked_tensor_memory"
            if execution_id == protected_execution_id:
                protected_cores.update(domain_cores)
            continue
        if diagnostics is not None:
            diagnostics.update(actual_core_count=mesh.size, status="selected")
            if distance is not None:
                diagnostics["locality"].update(
                    distance_sum=float(distance[y:y+height, x:x+width].sum()),
                    placement_cost=placement[2])
        working.add_provisional(best.contribution)
        inventory.reserve(best.tensor_plan)
        selected.append((execution_id, best))

    return tuple(selected)


def commit_spatial_plan(plan: tuple[tuple[str, SpatialKernelPlan], ...],
                        action_map, runtime_context, persistent_tensors,
                        scheduler) -> bool:
    """Atomically reserve a provisional ordered subset with the shared path.

    False means that a physical vacancy changed before commit. Structural
    errors raise after restoring every reservation made by this call.
    HostJob creation has a separate enclosing materializer transaction.
    """
    if not plan:
        return True
    ccg_before = dict(runtime_context.ccg_kernel_vacancy)
    local_before = {owner: list(ranges) for owner, ranges in
                    runtime_context.local_cache_vacancy.items()}
    device_before = {owner: list(ranges) for owner, ranges in
                     runtime_context.device_memory_vacancy.items()}
    persistent_before = dict(persistent_tensors)
    prefetch_before = dict(scheduler._kernel_prefetch_plans)
    prepared_before = dict(scheduler._prepared_kernels)
    mappings_before = dict(scheduler._kernel_group_assignments)
    kernel_before = {}
    tensor_before = {}
    for execution_id, mapped in plan:
        action, state, _, _ = action_map[execution_id]
        workload = state.compiled_workload
        stats = workload.get_kernel_stats(action.kernel_id)
        kernel_before[stats] = (stats.ccg_tile_mesh.copy()
                                if stats.is_placed else None)
        for tensor in workload.tensor_stats_map.values():
            tensor_before[tensor] = (tensor.is_placed,
                                     (tensor.tile_placement.copy() if tensor.is_placed else None))
        for tensor, _ in mapped.tensor_plan.tensor_placements:
            tensor_before.setdefault(tensor, (tensor.is_placed,
                                               (tensor.tile_placement.copy() if tensor.is_placed else None)))
        for _, tensor in mapped.tensor_plan.persistent_placements:
            tensor_before.setdefault(tensor, (tensor.is_placed,
                                               (tensor.tile_placement.copy() if tensor.is_placed else None)))

    def restore() -> None:
        runtime_context.ccg_kernel_vacancy.clear()
        runtime_context.ccg_kernel_vacancy.update(ccg_before)
        runtime_context.local_cache_vacancy.clear()
        runtime_context.local_cache_vacancy.update(local_before)
        runtime_context.device_memory_vacancy.clear()
        runtime_context.device_memory_vacancy.update(device_before)
        for stats, mesh in kernel_before.items():
            stats.unplace()
            if mesh is not None:
                stats.place(mesh, allow_runtime_remap=True)
        for stats, (was_placed, placement) in tensor_before.items():
            stats.unplace()
            if was_placed:
                stats.place(placement)
        persistent_tensors.clear()
        persistent_tensors.update(persistent_before)
        scheduler._kernel_prefetch_plans = dict(prefetch_before)
        scheduler._prepared_kernels = dict(prepared_before)
        scheduler._kernel_group_assignments = dict(mappings_before)

    try:
        seen = set()
        physical = scheduler.ledger.spec.ccg_mesh
        for execution_id, mapped in plan:
            if execution_id in seen:
                raise ValueError("A spatial plan contains a duplicate execution ID.")
            seen.add(execution_id)
            action, state, domain, _ = action_map[execution_id]
            workload = state.compiled_workload
            kernel_stats = workload.get_kernel_stats(action.kernel_id)
            mesh = mapped.mesh
            shape = tuple(mesh.shape)
            kernel_stats.validate_execution_shape(shape)
            minimum = (scheduler.minimum_core_count(kernel_stats)
                       if hasattr(scheduler, "minimum_core_count") else
                       max(1, math.ceil(0.5 * kernel_stats.fixed_core_count)))
            if (not minimum <= mesh.size <= mapped.target_core_count <= kernel_stats.fixed_core_count
                    or mapped.contribution.execution_id != execution_id
                    or tuple(int(core_id) for core_id in mesh.flat)
                    != mapped.contribution.owned_core_ids):
                raise ValueError("A spatial plan disagrees with its compiled mapping.")
            positions = np.argwhere(physical == int(mesh.flat[0]))
            if not len(positions):
                raise ValueError("A spatial plan contains an unknown physical CCG.")
            y, x = map(int, positions[0])
            if not np.array_equal(
                    physical[y:y + shape[0], x:x + shape[1]], mesh):
                raise ValueError("A spatial plan must use a physical CCG rectangle.")
            if not scheduler._is_domain_submesh(mesh, domain):
                raise ValueError("A spatial plan crosses its scheduling domain.")
            memory = runtime_context.device.mem_context
            domain_services = {memory.get_instance_id_with_dma_id(dma_id)
                               for dma_id in domain.dma_ids}
            if not set(mapped.tensor_plan.dma_service_ids).issubset(domain_services):
                raise ValueError("A spatial plan uses DMA outside its domain.")

            # Reused tensors must still exist at the locations read by the
            # mapper. New tensors must be among this candidate's allocations.
            new_tensors = {stats for stats, _ in
                           mapped.tensor_plan.tensor_placements}
            for stats, expected in mapped.tensor_plan.placement_map.items():
                if stats.is_placed:
                    if stats.tile_placement != expected:
                        raise ValueError("A mapped tensor moved before commit.")
                elif stats not in new_tensors:
                    raise ValueError("A mapped tensor was released before commit.")
            for descriptor in (kernel_stats.kernel_desc.input_tensors +
                               kernel_stats.kernel_desc.output_tensors):
                stats = workload.get_tensor_stats(descriptor)
                if not stats.is_placed and stats not in new_tensors:
                    raise ValueError("A kernel tensor has no live or planned placement.")
            for state_id, stats in mapped.tensor_plan.persistent_placements:
                previous = persistent_tensors.get(state_id)
                if previous is not None and previous is not stats:
                    raise ValueError("A persistent tensor owner changed before commit.")

            shared = MeshKernelAIStats(
                0.0, mesh, tuple((stats, tiles.copy()) for stats, tiles in
                                 mapped.tensor_plan.tensor_placements),
                mapped.tensor_plan.allocated_banks,
                mapped.tensor_plan.persistent_placements)
            if not scheduler._commit_kernel_plan(
                    runtime_context, kernel_stats, shared, persistent_tensors,
                    domain=domain, allowed_shapes=(shape,)):
                restore()
                return False
        # Publish frozen mappings after the whole subset has live tensor/CCG reservations.
        for execution_id, mapped in plan:
            action, state, _, _ = action_map[execution_id]
            stats = state.compiled_workload.get_kernel_stats(action.kernel_id)
            if stats in scheduler._prepared_kernels or stats in scheduler._kernel_group_assignments:
                raise RuntimeError("An execution is already prepared for this kernel.")
            key = (state.workload_id, state.cursor, action.kernel_id)
            from neuromta.system.software.utils.runtime_utils import validate_group_assignments
            assignments = validate_group_assignments(stats.compiled_plan, mapped.mesh, mapped.group_assignments)
            scheduler._kernel_group_assignments[stats] = (key, assignments)
        return True
    except Exception:
        restore()
        raise
