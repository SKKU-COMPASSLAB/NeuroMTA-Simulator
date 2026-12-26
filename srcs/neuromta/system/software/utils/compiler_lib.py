"""Compiler sizing and compact address-free kernel programs.

Shared Group programs encode LD/EX/ST operand loops and consecutive call ranges.
The runtime maps calls and plans prefetch from conservative geometry, then expands
each selected Group for address binding and wave merging. Plans retain no Groups.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from enum import IntEnum
from heapq import heappop, heappush
from itertools import chain, islice, product
import math
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np

from neuromta.system.software.utils.descriptor import MeshKernelDescriptor, MeshKernelType, MeshTensorDescriptor

if TYPE_CHECKING:
    from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget


class CommandKind(IntEnum):
    LD = 0
    EX = 1
    ST = 2


class BufferRegion(IntEnum):
    LD = 0
    ST = 1


class BufferScope(IntEnum):
    STREAM = 0
    STATE = 1


class BufferAccess(IntEnum):
    READ = 0
    WRITE = 1
    READ_WRITE = 2


class OperandLoop(IntEnum):
    """Fixed operand-generation rules shared by the compact programs."""

    INPUT_TILES = 0
    LOCAL_BUFFERS = 1
    OUTPUT_TILES = 2


@dataclass(frozen=True)
class TileRef:
    tensor_index: int
    tile_index: int


@dataclass(frozen=True)
class BufferRef:
    region: BufferRegion
    offset: int
    size: int
    slot: int = 0
    scope: BufferScope = BufferScope.STREAM
    alignment: int = 1


@dataclass(frozen=True)
class TransferOperand:
    tile: TileRef
    buffer: BufferRef
    tensor_byte_offset: int = 0


@dataclass(frozen=True)
class BufferOperand:
    buffer: BufferRef
    access: BufferAccess


class CompiledCommand:
    """A concrete command emitted on demand, never one per call in the plan."""

    def __init__(self, kind, *, transfer_operands=(), buffer_operands=(), n_ops=0):
        self.kind = kind
        self.opcode = None  # Currently unused; reserved for future functionality verification.
        self.transfer_operands = tuple(transfer_operands)
        self.buffer_operands = tuple(buffer_operands)
        self.n_ops = n_ops
        self._test_params = {"macs": 0.0} if kind == CommandKind.EX else {}

    @property
    def buffer_refs(self):
        operands = self.buffer_operands if self.kind == CommandKind.EX else self.transfer_operands
        return tuple(operand.buffer for operand in operands)


@dataclass(frozen=True)
class CompiledCommandChunk:
    chunk_type: int
    commands: tuple[CompiledCommand, ...]


class CompiledCommandGroup:
    """Concrete validation output with the same observable fields as a Group."""

    def __init__(self, chunks, metadata):
        self.chunks = tuple(chunks)
        self.input_regions = metadata.input_regions
        self.slot_lifetimes = metadata.slot_lifetimes
        self.scheduling_key = metadata.scheduling_key
        self._test_params = metadata._test_params

    def iter_commands(self):
        for chunk in self.chunks:
            yield from chunk.commands


@dataclass(frozen=True)
class BufferLayout:
    extent: int
    stream_stride: int
    alignment: int = 1
    state_size: int = 0
    state_blocks: int = 0

    def offset(self, ref, orientation=0, state_block=0):
        if ref.scope == BufferScope.STREAM:
            return (ref.slot ^ orientation) * self.stream_stride + ref.offset
        return 2 * self.stream_stride + state_block * self.state_size + ref.offset

    def snapshot_key(self):
        return self.extent, self.stream_stride, self.state_size, self.state_blocks, self.alignment


def _coord(index, grid):
    result = []
    for size in reversed(grid):
        index, value = divmod(index, size)
        result.append(value)
    return tuple(reversed(result))


@dataclass(frozen=True)
class _TensorLayout:
    """Geometry and a bounded view chain, with no tensor IDs or device pointers."""

    shape: tuple[int, ...]
    tile_shape: tuple[int, ...]
    grid: tuple[int, ...]
    tile_bytes: int
    storage_index: int
    parent: "_TensorLayout | None" = None
    view_kind: str | None = None
    view_params: tuple = ()

    def input_coord(self, output_coord):
        aligned = output_coord[len(output_coord) - len(self.grid):]
        return tuple(0 if size == 1 else index for size, index in zip(self.grid, aligned))

    def flat_index(self, coord):
        result = 0
        for size, value in zip(self.grid, coord):
            result = result * size + value
        return result

    def storage_coord(self, coord):
        """Follow the descriptor's tile view semantics without retaining it."""
        if self.parent is None:
            return coord
        if self.view_kind == "reshape":
            parent_coord = _coord(self.flat_index(coord), self.parent.grid)
        elif self.view_kind == "permute":
            parent_coord = [0] * len(coord)
            for axis, parent_axis in enumerate(self.view_params[0]):
                parent_coord[parent_axis] = coord[axis]
            parent_coord = tuple(parent_coord)
        elif self.view_kind == "slice":
            offsets = (self.view_params[1] if len(self.view_params) > 1 else
                       tuple(value * tile for value, tile in zip(self.view_params[0], self.parent.tile_shape)))
            parent_coord = tuple((offset + value * tile) // parent_tile for offset, value, tile, parent_tile
                                 in zip(offsets, coord, self.tile_shape, self.parent.tile_shape))
        elif self.view_kind == "expand":
            aligned = coord[len(coord) - len(self.parent.grid):]
            parent_coord = tuple(0 if size == 1 else value for size, value in zip(self.parent.grid, aligned))
        else:
            raise ValueError("Unsupported tensor view in the compiled program.")
        return self.parent.storage_coord(parent_coord)


def _snapshot_tensor(tensor, roots):
    """Copy geometry once; local storage indices preserve alias relationships."""
    storage_index = roots.setdefault(tensor.storage_id, len(roots))
    parent = _snapshot_tensor(tensor._view_parent, roots) if tensor.is_view else None
    return _TensorLayout(tuple(tensor.shape), tuple(tensor.tile_shape), tuple(tensor.tile_grid_shape),
                         tensor.get_tile_size(), storage_index, parent,
                         tensor._view_kind, tuple(tuple(value) if isinstance(value, (tuple, list)) else value
                                                  for value in (tensor._view_params or ())))


@dataclass(frozen=True)
class GroupRange:
    """Adjacent calls in a program's logical traversal, not storage order."""

    start_tile: int
    tile_count: int
    repeat_count: int
    program_id: int = 0


@dataclass(frozen=True)
class CommandTemplate:
    """A fixed lane and one operand-loop selector, not an expression tree.

    input_tiles packs unique storage tiles in tensor/first-occurrence order;
    local_buffers reads their logical aliases and writes output buffers;
    output_tiles writes consecutive logical output tiles.
    """

    kind: CommandKind
    operand_loop: OperandLoop
    step_index: int = 0


@dataclass(frozen=True)
class ChunkTemplate:
    chunk_type: int
    commands: tuple[CommandTemplate, ...]


@dataclass
class GroupMetadata:
    """Conservative root-storage boxes, computed without expanding a Group.

    Each input has one (origin, extent, conservative) box, never a tile list.
    Execution lifetimes and diagnostics are populated only during materialization.
    """

    start_tile: int
    tile_count: int
    input_regions: dict
    slot_lifetimes: dict = field(default_factory=dict)
    _test_params: dict = field(default_factory=dict)
    scheduling_key: tuple[int, int] | None = None
    chunk_count: int | None = None


@dataclass(frozen=True)
class MappingMetadata:
    """Transient locality and head constraint used by runtime group mapping."""

    input_regions: dict
    scheduling_key: tuple[int, int] | None = None


@dataclass(frozen=True)
class TensorTrafficEstimate:
    """Logical tensor traffic and one tile-coordinate box, without addresses."""

    tensor_index: int
    direction: BufferAccess
    transfer_bytes: float
    unique_bytes: float
    region: tuple[tuple[int, ...], tuple[int, ...]]
    approximate: bool = False


def _traffic_span(grid, start, count):
    """Bound a contiguous traversal in O(rank), including axis wraparound."""
    low, extent, stride = [], [], math.prod(grid)
    last = start + count - 1
    for size in grid:
        stride //= size
        first_axis, last_axis = start // stride, last // stride
        if first_axis // size != last_axis // size:
            first, stop = 0, size
        else:
            first, stop = first_axis % size, last_axis % size + 1
        low.append(first)
        extent.append(stop - first)
    return tuple(low), tuple(extent)


def _traffic_project(tensor, output, region):
    """Project an output element box to broadcast input tiles without enumeration."""
    low, extent = region
    shift = len(output.grid) - len(tensor.grid)
    first, sizes = [], []
    for axis, length in enumerate(tensor.shape):
        out_axis = axis + shift
        begin = 0 if length == 1 else low[out_axis] * output.tile_shape[out_axis]
        end = 1 if length == 1 else min(length, (low[out_axis] + extent[out_axis]) * output.tile_shape[out_axis])
        begin = min(begin, length)
        tile = tensor.tile_shape[axis]
        start, stop = begin // tile, (end + tile - 1) // tile
        first.append(start)
        sizes.append(max(0, stop - start))
    return tuple(first), tuple(sizes)


def _storage_region(tensor, region):
    """Bound a logical tile box through a view chain using only axis arithmetic."""
    low, extent = region
    low = tuple(max(0, min(int(first), size)) for first, size in zip(low, tensor.grid))
    high = tuple(max(first, min(int(origin + length), size))
                 for first, origin, length, size in zip(low, region[0], extent, tensor.grid))
    if any(first >= stop for first, stop in zip(low, high)):
        return None
    while tensor.parent is not None:
        parent = tensor.parent
        if tensor.view_kind == "reshape":
            first = tensor.flat_index(low)
            last = tensor.flat_index(tuple(stop - 1 for stop in high))
            low, extent = _traffic_span(parent.grid, first, last - first + 1)
            high = tuple(first + length for first, length in zip(low, extent))
        elif tensor.view_kind == "permute":
            first, stop = [0] * len(low), [0] * len(high)
            for axis, parent_axis in enumerate(tensor.view_params[0]):
                first[parent_axis], stop[parent_axis] = low[axis], high[axis]
            low, high = tuple(first), tuple(stop)
        elif tensor.view_kind == "slice":
            offsets = (tensor.view_params[1] if len(tensor.view_params) > 1 else
                       tuple(value * tile for value, tile in zip(tensor.view_params[0], parent.tile_shape)))
            low = tuple((offset + value * tile) // parent_tile for offset, value, tile, parent_tile
                        in zip(offsets, low, tensor.tile_shape, parent.tile_shape))
            high = tuple((offset + (stop - 1) * tile) // parent_tile + 1 for offset, stop, tile, parent_tile
                         in zip(offsets, high, tensor.tile_shape, parent.tile_shape))
        elif tensor.view_kind == "expand":
            shift = len(low) - len(parent.grid)
            low = tuple(0 if size == 1 else low[axis + shift] for axis, size in enumerate(parent.grid))
            high = tuple(1 if size == 1 else high[axis + shift] for axis, size in enumerate(parent.grid))
        else:
            raise ValueError("Unsupported tensor view in group access geometry.")
        tensor = parent
    return low, tuple(stop - first for first, stop in zip(low, high)), True


def _group_access_metadata(program, start, count):
    """One conservative box per input; no packets, tiles, or command recipes."""
    if isinstance(program, ElementwiseProgram):
        low, extent = _traffic_span(program.output.grid, start, count)
        regions = {}
        for index, tensor in enumerate(program.inputs):
            shift = len(low) - len(tensor.grid)
            first = tuple(0 if size == 1 else low[axis + shift] for axis, size in enumerate(tensor.grid))
            sizes = tuple(1 if size == 1 else extent[axis + shift] for axis, size in enumerate(tensor.grid))
            regions[index] = first, sizes
    elif isinstance(program, ReindexProgram):
        if count != 1 and program.operation in ("stripe_pack", "stripe_unpack"):
            regions = {index: ((0,) * len(t.grid), t.grid) for index, t in enumerate(program.inputs)}
        else:
            regions = program.input_regions(start, count)
    elif isinstance(program, StaticCopyProgram):
        region, reads, _ = program.source_region(start, count)
        regions = {0: region} if reads else {}
    elif isinstance(program, MemCopyProgram):
        regions = program.input_regions(start, count)
    else:
        regions = {record.tensor_index: record.region for record in program.estimate_traffic(start, count)
                   if record.direction == BufferAccess.READ}
    inputs = {}
    for index, region in regions.items():
        box = _storage_region(program.inputs[index], region)
        if box is not None:
            inputs[index] = box
    key = program.query(start)[:2] if isinstance(program, SDPAProgram) else None
    return GroupMetadata(start, count, inputs, scheduling_key=key)


def _traffic_record(index, tensor, region, *, tiles=None, repeat=1, write=False, approximate=False):
    """Turn a projected box/count into bytes; tile payloads stay padded."""
    unique = math.prod(region[1]) * tensor.tile_bytes if tiles is None else tiles * tensor.tile_bytes
    return TensorTrafficEstimate(index, BufferAccess.WRITE if write else BufferAccess.READ,
        unique * repeat, unique, region, approximate or tensor.parent is not None)


def _traffic_aliases(program, records):
    """Remove identical logical input aliases, keeping complex overlaps approximate."""
    result, seen = [], set()
    for record in records:
        if record.transfer_bytes <= 0:
            continue
        if record.direction == BufferAccess.READ:
            tensor = program.inputs[record.tensor_index]
            key = tensor, record.region, record.transfer_bytes
            if key in seen:
                continue
            seen.add(key)
        result.append(record)
    return tuple(result)


def _split_chunks(steps, load_masks, maximum):
    """Lower one small input-step recipe once, not once per output call."""
    nodes, parents, phases = [], [], []
    for depth in range(len(steps)):
        nodes.append(CommandTemplate(CommandKind.LD, OperandLoop.INPUT_TILES, depth))
        parents.append((2 * depth - 3,) if depth >= 2 else ())
        phases.append((depth % 2,) if any(load_masks[depth]) else (0, 1))
        nodes.append(CommandTemplate(CommandKind.EX, OperandLoop.LOCAL_BUFFERS, depth))
        parents.append((2 * depth,) + ((2 * depth - 1,) if depth else ()))
        phases.append((depth % 2 ^ 1,))
    nodes.append(CommandTemplate(CommandKind.ST, OperandLoop.OUTPUT_TILES, len(steps) - 1))
    parents.append((len(nodes) - 2,))
    phases.append(((len(steps) - 1) % 2,))
    followers = [[] for _ in nodes]
    for child, preceding in enumerate(parents):
        for parent in preceding:
            followers[parent].append(child)
    remaining = [len(preceding) for preceding in parents]
    ready = {(phase, lane): [] for phase in (0, 1) for lane in (0, 1)}

    def enqueue(index):
        for phase in phases[index]:
            heappush(ready[phase, int(nodes[index].kind == CommandKind.EX)], index)

    for index, degree in enumerate(remaining):
        if not degree:
            enqueue(index)
    assigned, chunks = set(), []
    while len(assigned) < len(nodes):
        for heap in ready.values():
            while heap and heap[0] in assigned:
                heappop(heap)
        phase = max((0, 1), key=lambda p: (sum(len(ready[p, lane]) for lane in (0, 1)), -p))
        selected = []
        for turn in range(maximum):
            lane = turn % 2
            if not ready[phase, lane]:
                lane ^= 1
            if not ready[phase, lane]:
                break
            index = heappop(ready[phase, lane])
            if index not in assigned:
                selected.append(index)
                assigned.add(index)
        if not selected:
            raise ValueError("Elementwise input-step recipe contains a dependency cycle.")
        chunks.append(ChunkTemplate(phase, tuple(nodes[index] for index in selected)))
        for index in selected:
            for child in followers[index]:
                remaining[child] -= 1
                if not remaining[child]:
                    enqueue(child)
    return tuple(chunks)


class ElementwiseProgram:
    """One shared Group body parameterized only by output start and count.

    Operand loops encode broadcast projection, first-occurrence alias packing,
    contiguous output buffers, and valid-element work. They do not run a DAG
    scheduler or search for a new batching/slot policy at materialization time.
    """

    kernel_type = MeshKernelType.ELEMENTWISE

    def __init__(self, inputs, output, ops_per_element, *, input_steps=None, load_masks=None, maximum=8):
        self.inputs = tuple(inputs)
        self.output = output
        self.ops_per_element = ops_per_element
        self.input_steps = (tuple(range(len(inputs))),) if input_steps is None else input_steps
        self.load_masks = load_masks
        self.chunks = (
            ChunkTemplate(0, (CommandTemplate(CommandKind.LD, OperandLoop.INPUT_TILES),)),
            ChunkTemplate(1, (CommandTemplate(CommandKind.EX, OperandLoop.LOCAL_BUFFERS),)),
            ChunkTemplate(0, (CommandTemplate(CommandKind.ST, OperandLoop.OUTPUT_TILES),)),
        )
        if len(self.input_steps) > 1:
            self.chunks = _split_chunks(self.input_steps, self.load_masks, maximum)

    @property
    def state_size(self):
        return self.output.tile_bytes if len(self.input_steps) > 1 else 0

    def output_coord(self, index):
        return _coord(index, self.output.grid)

    def input_tiles(self, start, count, input_ids=None):
        """Expand operand loops only; retain logical aliases in the EX operands."""
        transfers, operands, unique, used = [], [], {}, 0
        for tensor_id in range(len(self.inputs)) if input_ids is None else input_ids:
            tensor = self.inputs[tensor_id]
            seen = set()
            for flat in range(start, start + count):
                coord = tensor.input_coord(_coord(flat, self.output.grid))
                if coord in seen:
                    continue
                seen.add(coord)
                key = tensor.storage_index, tensor.storage_coord(coord)
                if key not in unique:
                    unique[key] = used, tensor.tile_bytes
                    transfers.append((tensor_id, tensor.flat_index(coord), used, tensor.tile_bytes, key[1]))
                    used += tensor.tile_bytes
                operands.append(unique[key])
        return transfers, operands, used

    def work(self, start, count):
        """Match the original ordered floating-point sum, including tail tiles."""
        n_ops = 0
        for flat in range(start, start + count):
            coord = _coord(flat, self.output.grid)
            elements = math.prod(min(tile, size - index * tile) for tile, size, index
                                 in zip(self.output.tile_shape, self.output.shape, coord))
            n_ops += float(elements * self.ops_per_element)
        return n_ops

    def estimate_traffic(self, start, count):
        """Project broadcast axes; split input recipes never expand their Commands."""
        region = _traffic_span(self.output.grid, start, count)
        records = []
        for index, tensor in enumerate(self.inputs):
            shift = len(self.output.grid) - len(tensor.grid)
            low = tuple(0 if size == 1 else region[0][axis + shift] for axis, size in enumerate(tensor.grid))
            extent = tuple(1 if size == 1 else region[1][axis + shift] for axis, size in enumerate(tensor.grid))
            axes = tuple(axis + shift for axis, size in enumerate(tensor.grid) if size != 1)
            tiles = _projected_tile_count(self.output.grid, axes, start, count)
            repeats = sum(index in step for step in self.input_steps)
            records.append(_traffic_record(index, tensor, (low, extent), tiles=tiles, repeat=repeats,
                approximate=self.load_masks is not None or math.prod(extent) != tiles))
        records.append(_traffic_record(len(self.inputs), self.output, region, tiles=count, write=True))
        return _traffic_aliases(self, records)

    def metadata(self, start, count):
        return _group_access_metadata(self, start, count)

    def _execution_metadata(self, start, count, transfers=None, used=None, *, n_ops=None):
        if transfers is None:
            transfers = []
            for depth, input_ids in enumerate(self.input_steps):
                step_transfers, _, _ = self.input_tiles(start, count, input_ids)
                mask = self.load_masks[depth] if self.load_masks is not None else (True,) * len(step_transfers)
                transfers.extend(ref for ref, active in zip(step_transfers, mask) if active)
            used = sum(ref[3] for ref in transfers)
        points = {}
        for tensor_id, _, _, _, coord in transfers:
            points.setdefault(tensor_id, set()).add(coord)
        regions = {}
        for tensor_id, coords in points.items():
            low = tuple(min(axis) for axis in zip(*coords))
            extent = tuple(max(axis) - start + 1 for axis, start in zip(zip(*coords), low))
            regions[tensor_id] = low, extent, len(coords) != math.prod(extent)
        if n_ops is None:
            n_ops = sum(self.work(start, count) for _ in self.input_steps)
        lifetimes = {}
        for index, chunk in enumerate(self.chunks):
            for command in chunk.commands:
                slot = command.step_index % 2
                keys = []
                if command.kind == CommandKind.LD:
                    if self.load_masks is None or any(self.load_masks[command.step_index]):
                        keys.append((BufferRegion.LD, BufferScope.STREAM, slot))
                elif command.kind == CommandKind.EX:
                    keys.append((BufferRegion.LD, BufferScope.STREAM, slot))
                    if len(self.input_steps) > 1:
                        keys.append((BufferRegion.ST, BufferScope.STATE, 0))
                    if command.step_index == len(self.input_steps) - 1:
                        keys.append((BufferRegion.ST, BufferScope.STREAM, slot))
                else:
                    keys.append((BufferRegion.ST, BufferScope.STREAM, slot))
                for key in keys:
                    lifetimes[key] = lifetimes.get(key, (index, index))[0], index
        stats = dict(n_ops=n_ops, macs=0.0, read_bytes=used, write_bytes=count * self.output.tile_bytes)
        return GroupMetadata(start, count, regions, lifetimes, stats, chunk_count=len(self.chunks))

    def materialize(self, start, count):
        """Interpret the fixed operand loops into the existing execution shape."""
        n_ops = self.work(start, count)
        commands, all_transfers = {}, []
        slot = (len(self.input_steps) - 1) % 2
        outputs = tuple(TransferOperand(TileRef(len(self.inputs), start + index),
                        BufferRef(BufferRegion.ST, index * self.output.tile_bytes, self.output.tile_bytes, slot=slot))
                        for index in range(count))
        writes = tuple(BufferOperand(operand.buffer, BufferAccess.WRITE) for operand in outputs)
        for depth, input_ids in enumerate(self.input_steps):
            slot, last = depth % 2, depth == len(self.input_steps) - 1
            transfers, local, _ = self.input_tiles(start, count, input_ids)
            mask = self.load_masks[depth] if self.load_masks is not None else (True,) * len(transfers)
            transfers = [ref for ref, active in zip(transfers, mask) if active]
            all_transfers.extend(transfers)
            ld = tuple(TransferOperand(TileRef(tid, flat), BufferRef(BufferRegion.LD, offset, size, slot=slot))
                       for tid, flat, offset, size, _ in transfers)
            reads = tuple(BufferOperand(BufferRef(BufferRegion.LD, offset, size, slot=slot), BufferAccess.READ)
                          for offset, size in local)
            state = ()
            if len(self.input_steps) > 1:
                access = BufferAccess.READ if last else BufferAccess.WRITE if depth == 0 else BufferAccess.READ_WRITE
                state = (BufferOperand(BufferRef(BufferRegion.ST, 0, self.output.tile_bytes, scope=BufferScope.STATE), access),)
            commands[OperandLoop.INPUT_TILES, depth] = CompiledCommand(CommandKind.LD, transfer_operands=ld)
            commands[OperandLoop.LOCAL_BUFFERS, depth] = CompiledCommand(CommandKind.EX, buffer_operands=reads + state + (writes if last else ()), n_ops=n_ops)
        commands[OperandLoop.OUTPUT_TILES, len(self.input_steps) - 1] = CompiledCommand(CommandKind.ST, transfer_operands=outputs)
        chunks = tuple(CompiledCommandChunk(chunk.chunk_type, tuple(commands[command.operand_loop, command.step_index] for command in chunk.commands))
                       for chunk in self.chunks)
        metadata = self._execution_metadata(start, count, all_transfers, sum(ref[3] for ref in all_transfers),
                                 n_ops=sum(n_ops for _ in self.input_steps))
        return CompiledCommandGroup(chunks, metadata)


@dataclass(frozen=True)
class LinearStepRange:
    """Repeated K packets; only the last packet may include external updates."""

    k_start: int
    k_count: int
    repeat_count: int = 1
    include_extras: bool = False


class PipelineChunks:
    """A constant-size LD/EX pipeline recipe, including ping-pong switching.

    LD(0); [LD(d), EX(d-1)] for d=1..N-1; EX(N-1); ST.
    A one-command limit separates the two commands of each middle wave.
    Empty LD commands still participate in this same valid lowering order.
    """

    def __init__(self, step_count, maximum):
        self.step_count = step_count
        self.wave_width = 1 if maximum == 1 else 2

    def __len__(self):
        return 3 + (self.step_count - 1) * (2 if self.wave_width == 1 else 1)

    def load_index(self, depth):
        return 0 if depth == 0 else 1 + (depth - 1) * (2 if self.wave_width == 1 else 1)

    def execute_index(self, depth):
        if depth == self.step_count - 1:
            return len(self) - 2
        return self.load_index(depth + 1) + int(self.wave_width == 1)

    def __iter__(self):
        yield ChunkTemplate(0, (CommandTemplate(CommandKind.LD, OperandLoop.INPUT_TILES, 0),))
        for depth in range(1, self.step_count):
            ld = CommandTemplate(CommandKind.LD, OperandLoop.INPUT_TILES, depth)
            ex = CommandTemplate(CommandKind.EX, OperandLoop.LOCAL_BUFFERS, depth - 1)
            if self.wave_width == 1:
                yield ChunkTemplate(depth % 2, (ld,))
                yield ChunkTemplate(depth % 2, (ex,))
            else:
                yield ChunkTemplate(depth % 2, (ld, ex))
        last = self.step_count - 1
        yield ChunkTemplate(last % 2 ^ 1, (CommandTemplate(CommandKind.EX, OperandLoop.LOCAL_BUFFERS, last),))
        yield ChunkTemplate(last % 2, (CommandTemplate(CommandKind.ST, OperandLoop.OUTPUT_TILES, last),))


def _pack_coordinates(inputs, coordinates):
    """Pack metadata in tensor/first-occurrence order, preserving logical reads."""
    transfers, local, unique, used = [], [], {}, 0
    for tensor_id, coords in coordinates.items():
        tensor = inputs[tensor_id]
        for coord in coords:
            root = tensor.storage_coord(coord)
            key = tensor.storage_index, root
            if key not in unique:
                unique[key] = used, tensor.tile_bytes
                transfers.append((tensor_id, tensor.flat_index(coord), used, tensor.tile_bytes, root))
                used += tensor.tile_bytes
            local.append(unique[key])
    return transfers, local, used


class LinearProgram:
    """Column-first output calls and optional repeated K packets, without a DAG.

    Group boundaries and K packet sizes are compiler decisions. Operand loops
    resolve their fixed geometry, first-occurrence packing, and resident-slot
    reuse; no expression interpreter or Group planning runs during expansion.
    """

    kernel_type = MeshKernelType.LINEAR

    def __init__(self, inputs, output, transpose_ifm, transpose_wgt, base_input_count,
                 extra_ops, *, steps=None, maximum=8):
        self.inputs = tuple(inputs)
        self.output = output
        self.transpose_ifm = transpose_ifm
        self.transpose_wgt = transpose_wgt
        self.base_input_count = base_input_count
        self.extra_ops = extra_ops
        self.ordered_grid = output.grid[:-2] + (output.grid[-1], output.grid[-2])
        self.steps = None if steps is None else tuple(steps)
        self.step_count = 1 if steps is None else sum(step.repeat_count for step in steps)
        self.chunks = PipelineChunks(self.step_count, maximum)

    @property
    def state_size(self):
        return self.output.tile_bytes if self.step_count > 1 else 0

    def output_coord(self, index):
        coord = _coord(index, self.ordered_grid)
        return coord[:-2] + (coord[-1], coord[-2])

    def batch_coord(self, tensor, coord, matrix_rank):
        batch_grid = tensor.grid[:-matrix_rank]
        if len(batch_grid) > len(coord):
            raise ValueError("Input batch rank exceeds output batch rank.")
        actual = coord[-len(batch_grid):] if batch_grid else ()
        expected = self.output.grid[:-matrix_rank][-len(batch_grid):] if batch_grid else ()
        if any(size not in (1, other) for size, other in zip(batch_grid, expected)):
            raise ValueError("Input batch tile grid is incompatible with output batch tile grid.")
        return tuple(0 if size == 1 else index for size, index in zip(batch_grid, actual))

    def source_inputs(self, ordinal, step=None):
        """Enumerate one output's logical references, including fused broadcasts."""
        coord = self.output_coord(ordinal)
        ifm, wgt = self.inputs[:2]
        row_start = coord[-2] * self.output.tile_shape[-2]
        col_start = coord[-1] * self.output.tile_shape[-1]
        row_stop = min(row_start + self.output.tile_shape[-2], self.output.shape[-2])
        col_stop = min(col_start + self.output.tile_shape[-1], self.output.shape[-1])
        ifm_axis, wgt_axis = (-1 if self.transpose_ifm else -2), (-1 if self.transpose_wgt else -2)
        rows = range(row_start // ifm.tile_shape[ifm_axis], (row_stop - 1) // ifm.tile_shape[ifm_axis] + 1)
        columns = range(col_start // wgt.tile_shape[wgt_axis], (col_stop - 1) // wgt.tile_shape[wgt_axis] + 1)
        ifm_batch = self.batch_coord(ifm, coord[:-2], 2)
        wgt_batch = self.batch_coord(wgt, coord[:-2], 2)
        ifm_k = range(ifm.grid[-2 if self.transpose_ifm else -1]) if step is None else range(step.k_start, step.k_start + step.k_count)
        wgt_k = range(wgt.grid[-2 if self.transpose_wgt else -1]) if step is None else ifm_k
        if step is None:
            pairs_ifm = ((row, k) for row in rows for k in ifm_k)
            pairs_wgt = ((column, k) for column in columns for k in wgt_k)
        else:
            # A split packet preserves contribution order: K first, then rows.
            pairs_ifm = ((row, k) for k in ifm_k for row in rows)
            pairs_wgt = ((column, k) for k in wgt_k for column in columns)
        result = {
            0: tuple(ifm_batch + ((k, row) if self.transpose_ifm else (row, k)) for row, k in pairs_ifm),
            1: tuple(wgt_batch + ((k, column) if self.transpose_wgt else (column, k)) for column, k in pairs_wgt),
        }
        if step is None or step.include_extras:
            if self.base_input_count == 3:
                bias = self.inputs[2]
                batch = self.batch_coord(bias, coord[:-1], 1)
                columns = range(col_start // bias.tile_shape[-1], (col_stop - 1) // bias.tile_shape[-1] + 1)
                result[2] = tuple(batch + (column,) for column in columns)
            for index in range(self.base_input_count, len(self.inputs)):
                tensor, axes = self.inputs[index], []
                shift = len(self.output.shape) - len(tensor.shape)
                for axis, size in enumerate(tensor.shape):
                    out_axis = shift + axis
                    start = 0 if size == 1 else coord[out_axis] * self.output.tile_shape[out_axis]
                    stop = 1 if size == 1 else min(size, start + self.output.tile_shape[out_axis])
                    axes.append(range(start // tensor.tile_shape[axis], (stop - 1) // tensor.tile_shape[axis] + 1))
                result[index] = tuple(product(*axes))
        return result

    def input_tiles(self, start, count, step=None):
        return _pack_coordinates(self.inputs, self.packet_inputs(start, count, step))

    def packet_inputs(self, start, count, step=None):
        coordinates = {}
        for ordinal in range(start, start + count):
            for tensor_id, coords in self.source_inputs(ordinal, step).items():
                coordinates.setdefault(tensor_id, {}).update(dict.fromkeys(coords))
        return coordinates

    def iter_packets(self, start, count):
        for step in self.iter_steps():
            yield step, self.packet_inputs(start, count, step)

    def iter_steps(self):
        if self.steps is None:
            yield None
        else:
            for run in self.steps:
                for index in range(run.repeat_count):
                    yield LinearStepRange(run.k_start + index * run.k_count, run.k_count, include_extras=run.include_extras)

    def work(self, start, count, step, last, *, coordinates=None):
        ifm = self.inputs[0]
        axis = -2 if self.transpose_ifm else -1
        ks = range(ifm.grid[axis]) if step is None else range(step.k_start, step.k_start + step.k_count)
        reduction = sum(min(ifm.shape[axis] - index * ifm.tile_shape[axis], ifm.tile_shape[axis]) for index in ks)
        n_ops = macs = 0
        for ordinal in range(start, start + count):
            coord = self.output_coord(ordinal)
            elements = math.prod(min(tile, size - index * tile) for tile, size, index
                                 in zip(self.output.tile_shape, self.output.shape, coord))
            amount = 2 * elements * reduction
            if last and self.base_input_count == 3:
                amount += elements
            if last:
                amount += elements * self.extra_ops
            n_ops += float(amount)
            macs += float(elements * reduction)
        return n_ops, macs

    def estimate_traffic(self, start, count):
        """Bound M/N projections and sum compressed K spans, without K iteration."""
        low, extent = _traffic_span(self.ordered_grid, start, count)
        region = low[:-2] + (low[-1], low[-2]), extent[:-2] + (extent[-1], extent[-2])
        records = []
        irregular = math.prod(extent) != count
        k_low = min((step.k_start for step in self.steps if step.k_count), default=0) if self.steps else 0
        k_stop = max((step.k_start + step.k_count * step.repeat_count for step in self.steps), default=0) if self.steps else None
        for index, tensor in enumerate(self.inputs):
            if index < 2:
                out_axis = -2 if index == 0 else -1
                transpose = self.transpose_ifm if index == 0 else self.transpose_wgt
                tile_axis, k_axis = (-1, -2) if transpose else (-2, -1)
                begin = region[0][out_axis] * self.output.tile_shape[out_axis]
                end = min(self.output.shape[out_axis], (region[0][out_axis] + region[1][out_axis]) * self.output.tile_shape[out_axis])
                first = begin // tensor.tile_shape[tile_axis]
                number = (end + tensor.tile_shape[tile_axis] - 1) // tensor.tile_shape[tile_axis] - first
                k_end = tensor.grid[k_axis] if k_stop is None else min(k_stop, tensor.grid[k_axis])
                k_number = max(0, k_end - k_low)
                shift = len(self.output.grid) - len(tensor.grid)
                batch_low = tuple(0 if size == 1 else region[0][axis + shift] for axis, size in enumerate(tensor.grid[:-2]))
                batch_size = tuple(1 if size == 1 else region[1][axis + shift] for axis, size in enumerate(tensor.grid[:-2]))
                box = (batch_low + ((k_low, first) if transpose else (first, k_low)),
                       batch_size + ((k_number, number) if transpose else (number, k_number)))
            else:
                box = _traffic_project(tensor, self.output, region)
            records.append(_traffic_record(index, tensor, box, approximate=irregular or self.steps is not None))
        records.append(_traffic_record(len(self.inputs), self.output, region, tiles=count, write=True))
        return _traffic_aliases(self, records)

    def metadata(self, start, count):
        return _group_access_metadata(self, start, count)

    def materialize(self, start, count):
        return _resolve_pipeline_group(self, start, count, True)


def _resolve_pipeline_group(program, start, count, concrete):
    commands, points, lifetimes = {}, {}, {}
    stats = dict(n_ops=0, macs=0, read_bytes=0, write_bytes=count * program.output.tile_bytes)
    contents = ({}, {})
    outputs = ()
    last_slot = (program.step_count - 1) % 2
    if concrete:
        outputs = tuple(TransferOperand(TileRef(len(program.inputs), program.output.flat_index(program.output_coord(start + i))),
            BufferRef(BufferRegion.ST, i * program.output.tile_bytes, program.output.tile_bytes, slot=last_slot)) for i in range(count))

    def touch(region, scope, slot, chunk):
        key = region, scope, slot
        lifetimes[key] = lifetimes.get(key, (chunk, chunk))[0], chunk

    for depth, (step, coordinates) in enumerate(program.iter_packets(start, count)):
        slot, last = depth % 2, depth == program.step_count - 1
        transfers, local, _ = _pack_coordinates(program.inputs, coordinates)
        resident, pending = contents[slot], []
        for tensor_id, flat, offset, size, root in transfers:
            key = program.inputs[tensor_id].storage_index, root
            identity = offset, size
            if resident.get(identity) == key:
                continue
            for interval in tuple(resident):
                if interval[0] < offset + size and offset < interval[0] + interval[1]:
                    del resident[interval]
            resident[identity] = key
            pending.append((tensor_id, flat, offset, size, root))
            points.setdefault(tensor_id, set()).add(root)
            stats["read_bytes"] += size
        n_ops, macs = program.work(start, count, step, last, coordinates=coordinates)
        stats["n_ops"] += n_ops
        stats["macs"] += macs
        ld_index, ex_index = program.chunks.load_index(depth), program.chunks.execute_index(depth)
        if pending:
            touch(BufferRegion.LD, BufferScope.STREAM, slot, ld_index)
        if local:
            touch(BufferRegion.LD, BufferScope.STREAM, slot, ex_index)
        if program.state_size:
            touch(BufferRegion.ST, BufferScope.STATE, 0, ex_index)
        if last:
            touch(BufferRegion.ST, BufferScope.STREAM, slot, ex_index)
        if concrete:
            # Transfers and EX operands share immutable references within a packet.
            buffers = {(offset, size): BufferRef(BufferRegion.LD, offset, size, slot=slot)
                       for offset, size in local}
            ld = tuple(TransferOperand(TileRef(tid, flat), buffers[offset, size])
                       for tid, flat, offset, size, _ in pending)
            reads = tuple(BufferOperand(buffers[offset, size], BufferAccess.READ)
                          for offset, size in local)
            state = ()
            if program.state_size:
                access = BufferAccess.READ if last else BufferAccess.WRITE if depth == 0 else BufferAccess.READ_WRITE
                state = (BufferOperand(BufferRef(BufferRegion.ST, 0, program.output.tile_bytes, scope=BufferScope.STATE), access),)
            writes = tuple(BufferOperand(op.buffer, BufferAccess.WRITE) for op in outputs) if last else ()
            commands[OperandLoop.INPUT_TILES, depth] = CompiledCommand(CommandKind.LD, transfer_operands=ld)
            ex = CompiledCommand(CommandKind.EX, buffer_operands=reads + state + writes, n_ops=n_ops)
            ex._test_params["macs"] = macs
            commands[OperandLoop.LOCAL_BUFFERS, depth] = ex
    touch(BufferRegion.ST, BufferScope.STREAM, last_slot, len(program.chunks) - 1)
    regions = {}
    for tensor_id, coords in points.items():
        low = tuple(min(axis) for axis in zip(*coords))
        extent = tuple(max(axis) - start + 1 for axis, start in zip(zip(*coords), low))
        regions[tensor_id] = low, extent, len(coords) != math.prod(extent)
    metadata = GroupMetadata(start, count, regions, lifetimes, stats, chunk_count=len(program.chunks))
    if not concrete:
        return metadata
    commands[OperandLoop.OUTPUT_TILES, program.step_count - 1] = CompiledCommand(CommandKind.ST, transfer_operands=outputs)
    chunks = tuple(CompiledCommandChunk(chunk.chunk_type, tuple(commands[cmd.operand_loop, cmd.step_index] for cmd in chunk.commands))
                   for chunk in program.chunks)
    return CompiledCommandGroup(chunks, metadata)


@dataclass(frozen=True)
class ConvStepRange:
    """Adjacent contribution packets, with an optional final external update."""

    contribution_start: int
    contribution_count: int
    repeat_count: int = 1
    include_extras: bool = False


class Conv2dProgram:
    """NHWC/HWKC operand loops with row-major calls and compact input packets.

    Convolution contributions follow the sorted weight-tile traversal; pooling
    contributions follow sorted input tiles. Packet ranges and Chunk order are
    compiled once. Concrete addresses and commands are not stored here.
    """

    kernel_type = MeshKernelType.CONV2D

    def __init__(self, inputs, output, base_input_count, operation, kernel_size,
                 stride, padding, dilation, groups, extra_ops, *, steps=None, maximum=8):
        self.inputs = tuple(inputs)
        self.output = output
        self.base_input_count = base_input_count
        self.operation = operation
        self.kernel_size = tuple(kernel_size)
        self.stride = tuple(stride)
        self.padding = tuple(padding)
        self.dilation = tuple(dilation)
        self.groups = groups
        self.extra_ops = extra_ops
        self.steps = None if steps is None else tuple(steps)
        self.step_count = 1 if steps is None else sum(step.repeat_count for step in steps)
        self.chunks = PipelineChunks(self.step_count, maximum)

    @property
    def state_size(self):
        return self.output.tile_bytes if self.step_count > 1 else 0

    def output_coord(self, ordinal):
        return _coord(ordinal, self.output.grid)

    def partition_key(self, ordinal):
        """Classify translated receptive fields before choosing any packets.

        Independent root tensors have no cross-input storage collisions. Their
        relative spatial tile sets, output channel tile, and external operand
        counts then determine the same greedy packet boundaries.
        """
        if any(t.parent is not None for t in self.inputs) or len({t.storage_index for t in self.inputs}) != len(self.inputs):
            return None
        ifm, ofm = self.inputs[0], self.output
        if ifm.tile_shape[0] != ofm.tile_shape[0]:
            return None
        coord = self.output_coord(ordinal)
        spatial = []
        for axis, filter_axis, pad_axis in ((1, 0, 0), (2, 1, 2)):
            start = coord[axis] * ofm.tile_shape[axis]
            stop = min(ofm.shape[axis], start + ofm.tile_shape[axis])
            anchor = (start * self.stride[filter_axis] - self.padding[pad_axis]) // ifm.tile_shape[axis]
            patterns = []
            for position in range(self.kernel_size[filter_axis]):
                points = {value * self.stride[filter_axis] + position * self.dilation[filter_axis] - self.padding[pad_axis]
                          for value in range(start, stop)}
                patterns.append(tuple(sorted({value // ifm.tile_shape[axis] - anchor for value in points if 0 <= value < ifm.shape[axis]})))
            spatial.append(tuple(patterns))
        extras = []
        for tensor in self.inputs[self.base_input_count:]:
            counts = []
            shift = len(ofm.shape) - len(tensor.shape)
            for axis, size in enumerate(tensor.shape):
                out_axis = axis + shift
                start = 0 if size == 1 else coord[out_axis] * ofm.tile_shape[out_axis]
                stop = 1 if size == 1 else min(size, start + ofm.tile_shape[out_axis])
                counts.append(max(0, (stop - 1) // tensor.tile_shape[axis] - start // tensor.tile_shape[axis] + 1))
            extras.append(math.prod(counts))
        return coord[3], tuple(spatial), tuple(extras)

    def source_inputs(self, ordinal):
        """Generate one receptive field, preserving sorted logical tile order."""
        batch, row, column, output_channel = self.output_coord(ordinal)
        ifm, ofm = self.inputs[0], self.output
        wgt = self.inputs[1] if self.operation == "conv2d" else None
        row_start, col_start = row * ofm.tile_shape[1], column * ofm.tile_shape[2]
        row_stop, col_stop = min(row_start + ofm.tile_shape[1], ofm.shape[1]), min(col_start + ofm.tile_shape[2], ofm.shape[2])
        channel_start = output_channel * ofm.tile_shape[3]
        channel_stop = min(channel_start + ofm.tile_shape[3], ofm.shape[3])
        # Receptive fields are Cartesian products of independent row/column sets.
        spatial_axes = []
        for axis, low, high in ((0, row_start, row_stop), (1, col_start, col_stop)):
            positions = set()
            for output_index in range(low, high):
                for offset in range(self.kernel_size[axis]):
                    location = output_index * self.stride[axis] + offset * self.dilation[axis] - self.padding[axis * 2]
                    if 0 <= location < ifm.shape[axis + 1]:
                        positions.add((offset, location // ifm.tile_shape[axis + 1]))
            spatial_axes.append(positions)
        spatial = ((kh, kw, row, column) for (kh, row), (kw, column) in product(*spatial_axes))
        spatial = tuple(spatial)
        groups = self.groups if wgt is not None else 1
        inputs_per_group, outputs_per_group = ifm.shape[3] // groups, ofm.shape[3] // groups
        input_tiles, weight_tiles = set(), set()
        for group in range(channel_start // outputs_per_group, (channel_stop - 1) // outputs_per_group + 1):
            low, high = max(channel_start, group * outputs_per_group), min(channel_stop, (group + 1) * outputs_per_group)
            input_start, input_stop = (group * inputs_per_group, (group + 1) * inputs_per_group) if wgt is not None else (low, high)
            channels = range(input_start // ifm.tile_shape[3], (input_stop - 1) // ifm.tile_shape[3] + 1)
            weight_outputs = range(low // wgt.tile_shape[2], (high - 1) // wgt.tile_shape[2] + 1) if wgt is not None else ()
            weight_inputs = range((inputs_per_group - 1) // wgt.tile_shape[3] + 1) if wgt is not None else ()
            for kh, kw, input_row, input_column in spatial:
                input_tiles.update((batch, input_row, input_column, channel) for channel in channels)
                weight_tiles.update((kh, kw, co, ci) for co in weight_outputs for ci in weight_inputs)
        result = {0: tuple(sorted(input_tiles))}
        if wgt is not None:
            result[1] = tuple(sorted(weight_tiles))
            if self.base_input_count == 3:
                bias = self.inputs[2]
                channels = range(channel_start // bias.tile_shape[-1], (channel_stop - 1) // bias.tile_shape[-1] + 1)
                result[2] = tuple((0,) * (len(bias.grid) - 1) + (channel,) for channel in channels)
        for index in range(self.base_input_count, len(self.inputs)):
            tensor, axes = self.inputs[index], []
            output_coord = (batch, row, column, output_channel)
            shift = len(ofm.shape) - len(tensor.shape)
            for axis, size in enumerate(tensor.shape):
                out_axis = axis + shift
                start = 0 if size == 1 else output_coord[out_axis] * ofm.tile_shape[out_axis]
                stop = 1 if size == 1 else min(size, start + ofm.tile_shape[out_axis])
                axes.append(range(start // tensor.tile_shape[axis], (stop - 1) // tensor.tile_shape[axis] + 1))
            result[index] = tuple(product(*axes))
        return result

    def contributions(self, ordinal, source):
        """Yield the legacy atomic contribution order using only coordinates."""
        if self.operation != "conv2d":
            for location in source[0]:
                yield {0: (location,)}
            return
        coord = self.output_coord(ordinal)
        ifm, wgt, ofm = self.inputs[0], self.inputs[1], self.output
        inputs_per_group, outputs_per_group = ifm.shape[3] // self.groups, ofm.shape[3] // self.groups
        rows = range(coord[1] * ofm.tile_shape[1], min(ofm.shape[1], (coord[1] + 1) * ofm.tile_shape[1]))
        columns = range(coord[2] * ofm.tile_shape[2], min(ofm.shape[2], (coord[2] + 1) * ofm.tile_shape[2]))
        output_channels = range(coord[3] * ofm.tile_shape[3], min(ofm.shape[3], (coord[3] + 1) * ofm.tile_shape[3]))
        found = False
        for weight in source[1]:
            kh, kw, co, ci = weight
            groups = {channel // outputs_per_group for channel in output_channels if channel // wgt.tile_shape[2] == co}
            if not groups:
                continue
            spatial = set()
            for row in rows:
                for column in columns:
                    input_row = row * self.stride[0] + kh * self.dilation[0] - self.padding[0]
                    input_column = column * self.stride[1] + kw * self.dilation[1] - self.padding[2]
                    if 0 <= input_row < ifm.shape[1] and 0 <= input_column < ifm.shape[2]:
                        spatial.add((coord[0], input_row // ifm.tile_shape[1], input_column // ifm.tile_shape[2]))
            channels = {channel // ifm.tile_shape[3] for group in groups
                        for channel in range(group * inputs_per_group + ci * wgt.tile_shape[3],
                            min((group + 1) * inputs_per_group, group * inputs_per_group + (ci + 1) * wgt.tile_shape[3]))}
            tiles = tuple(location for location in source[0] if location[:3] in spatial and location[3] in channels)
            if tiles:
                found = True
                yield {0: tiles, 1: (weight,)}
        if not found:
            raise ValueError("Conv2d output has no valid input-weight contributions.")

    def iter_steps(self):
        if self.steps is None:
            yield None
        else:
            for run in self.steps:
                for index in range(run.repeat_count):
                    yield ConvStepRange(run.contribution_start + index * run.contribution_count,
                                        run.contribution_count, include_extras=run.include_extras)

    def iter_packets(self, start, count):
        if self.steps is None:
            merged = {}
            for ordinal in range(start, start + count):
                for tensor_id, coords in self.source_inputs(ordinal).items():
                    merged.setdefault(tensor_id, {}).update(dict.fromkeys(coords))
            yield None, merged
            return
        source = self.source_inputs(start)
        contributions = self.contributions(start, source)
        first_extra = 2 if self.operation == "conv2d" else self.base_input_count
        for step in self.iter_steps():
            merged = {}
            for part in islice(contributions, step.contribution_count):
                for tensor_id, coords in part.items():
                    merged.setdefault(tensor_id, {}).update(dict.fromkeys(coords))
            if step.include_extras:
                for tensor_id, coords in source.items():
                    if tensor_id >= first_extra:
                        merged.setdefault(tensor_id, {}).update(dict.fromkeys(coords))
            yield step, merged

    def input_tiles(self, start, count):
        coordinates = {}
        for _, packet in self.iter_packets(start, count):
            for tensor_id, coords in packet.items():
                coordinates.setdefault(tensor_id, {}).update(dict.fromkeys(coords))
        return _pack_coordinates(self.inputs, coordinates)

    def work(self, start, count, step, last, *, coordinates):
        n_ops = macs = 0
        ifm, ofm = self.inputs[0], self.output
        for ordinal in range(start, start + count):
            coord = self.output_coord(ordinal)
            elements = math.prod(min(tile, size - index * tile) for tile, size, index in zip(ofm.tile_shape, ofm.shape, coord))
            row_start, col_start = coord[1] * ofm.tile_shape[1], coord[2] * ofm.tile_shape[2]
            row_stop, col_stop = min(ofm.shape[1], row_start + ofm.tile_shape[1]), min(ofm.shape[2], col_start + ofm.tile_shape[2])
            amount = muls = 0
            if self.operation == "conv2d":
                wgt = self.inputs[1]
                inputs_per_group, outputs_per_group = ifm.shape[3] // self.groups, ofm.shape[3] // self.groups
                batches = max(0, min(ofm.shape[0], (coord[0] + 1) * ofm.tile_shape[0]) - coord[0] * ofm.tile_shape[0])
                input_tiles = {location[1:] for location in coordinates.get(0, ())}
                weights = tuple(coordinates.get(1, ()))
                spatial_counts = {}
                for kh, kw in {(weight[0], weight[1]) for weight in weights}:
                    positions = {}
                    for row in range(row_start, row_stop):
                        input_row = row * self.stride[0] + kh * self.dilation[0] - self.padding[0]
                        if not 0 <= input_row < ifm.shape[1]:
                            continue
                        for column in range(col_start, col_stop):
                            input_column = column * self.stride[1] + kw * self.dilation[1] - self.padding[2]
                            if 0 <= input_column < ifm.shape[2]:
                                key = input_row // ifm.tile_shape[1], input_column // ifm.tile_shape[2]
                                positions[key] = positions.get(key, 0) + 1
                    spatial_counts[kh, kw] = positions
                for kh, kw, co, ci in weights:
                    for group in range(self.groups):
                        out_start = max(coord[3] * ofm.tile_shape[3], group * outputs_per_group, co * wgt.tile_shape[2])
                        out_stop = min(ofm.shape[3], (coord[3] + 1) * ofm.tile_shape[3], (group + 1) * outputs_per_group, (co + 1) * wgt.tile_shape[2])
                        if out_start >= out_stop:
                            continue
                        input_start = group * inputs_per_group + ci * wgt.tile_shape[3]
                        input_stop = min((group + 1) * inputs_per_group, input_start + wgt.tile_shape[3])
                        for channel in range(input_start // ifm.tile_shape[3], (input_stop - 1) // ifm.tile_shape[3] + 1):
                            positions = sum(number for (row, column), number in spatial_counts[kh, kw].items()
                                            if (row, column, channel) in input_tiles)
                            channels = max(0, min(input_stop, (channel + 1) * ifm.tile_shape[3]) - max(input_start, channel * ifm.tile_shape[3]))
                            muls += batches * (out_stop - out_start) * channels * positions
                amount = 2 * muls
                if last and self.base_input_count == 3:
                    amount += elements
            else:
                # Aggregate equal input-tile references instead of walking every
                # output element/channel for each repeated pooling packet.
                batch_counts, channel_counts = {}, {}
                for batch in range(coord[0] * ofm.tile_shape[0], min(ofm.shape[0], (coord[0] + 1) * ofm.tile_shape[0])):
                    tile = batch // ifm.tile_shape[0]
                    batch_counts[tile] = batch_counts.get(tile, 0) + 1
                for channel in range(coord[3] * ofm.tile_shape[3], min(ofm.shape[3], (coord[3] + 1) * ofm.tile_shape[3])):
                    tile = channel // ifm.tile_shape[3]
                    channel_counts[tile] = channel_counts.get(tile, 0) + 1
                counts, first_counts = [], []
                for axis, low, high in ((0, row_start, row_stop), (1, col_start, col_stop)):
                    samples, firsts = {}, {}
                    for output_index in range(low, high):
                        valid = []
                        for offset in range(self.kernel_size[axis]):
                            location = output_index * self.stride[axis] + offset * self.dilation[axis] - self.padding[axis * 2]
                            if 0 <= location < ifm.shape[axis + 1]:
                                tile = location // ifm.tile_shape[axis + 1]
                                samples[tile] = samples.get(tile, 0) + 1
                                valid.append(tile)
                        if valid:
                            firsts[valid[0]] = firsts.get(valid[0], 0) + 1
                    counts.append(samples)
                    first_counts.append(firsts)
                for batch, row, column, channel in set(coordinates.get(0, ())):
                    copies = batch_counts.get(batch, 0) * channel_counts.get(channel, 0)
                    amount += copies * counts[0].get(row, 0) * counts[1].get(column, 0)
                    if self.operation != "avg_pool2d":
                        amount -= copies * first_counts[0].get(row, 0) * first_counts[1].get(column, 0)
                if self.operation == "avg_pool2d" and last:
                    amount += (sum(batch_counts.values()) * sum(channel_counts.values())
                               * sum(first_counts[0].values()) * sum(first_counts[1].values()))
            if last:
                amount += elements * self.extra_ops
            n_ops += float(amount)
            macs += float(muls)
        return n_ops, macs

    def estimate_traffic(self, start, count):
        """Use clipped receptive-field boxes and bounded split-reload factors."""
        region = _traffic_span(self.output.grid, start, count)
        low, extent = region
        ifm, ofm = self.inputs[0], self.output
        first, sizes = [], []
        for axis in range(4):
            begin = low[axis] * ofm.tile_shape[axis]
            end = min(ofm.shape[axis], (low[axis] + extent[axis]) * ofm.tile_shape[axis])
            if axis in (1, 2):
                spatial = axis - 1
                begin = max(0, begin * self.stride[spatial] - self.padding[2 * spatial])
                end = min(ifm.shape[axis], (end - 1) * self.stride[spatial] - self.padding[2 * spatial] + (self.kernel_size[spatial] - 1) * self.dilation[spatial] + 1)
            elif axis == 3 and self.operation == 'conv2d':
                out_group = ofm.shape[3] // self.groups
                in_group = ifm.shape[3] // self.groups
                begin, end = begin // out_group * in_group, ((end + out_group - 1) // out_group) * in_group
            begin = min(ifm.shape[axis], begin)
            first.append(begin // ifm.tile_shape[axis])
            sizes.append(max(0, (end + ifm.tile_shape[axis] - 1) // ifm.tile_shape[axis] - first[-1]))
        split = self.steps is not None
        # A split packet can reload a stencil; cap multiplicity by packet count.
        reloads = min(self.step_count, math.prod(self.kernel_size)) if split else 1
        records = [_traffic_record(0, ifm, (tuple(first), tuple(sizes)), repeat=reloads, approximate=True)]
        if self.operation == 'conv2d':
            weight = self.inputs[1]
            begin = low[3] * ofm.tile_shape[3]
            end = min(ofm.shape[3], (low[3] + extent[3]) * ofm.tile_shape[3])
            first_co = begin // weight.tile_shape[2]
            co_count = (end + weight.tile_shape[2] - 1) // weight.tile_shape[2] - first_co
            box = (0, 0, first_co, 0), weight.grid[:2] + (co_count, weight.grid[3])
            if sizes[1] and sizes[2]:
                records.append(_traffic_record(1, weight, box, approximate=split or math.prod(extent) != count))
        for index in range(1 if self.operation != 'conv2d' else 2, len(self.inputs)):
            tensor = self.inputs[index]
            records.append(_traffic_record(index, tensor, _traffic_project(tensor, ofm, region), approximate=True))
        records.append(_traffic_record(len(self.inputs), ofm, region, tiles=count, write=True))
        return _traffic_aliases(self, records)

    def metadata(self, start, count):
        return _group_access_metadata(self, start, count)

    def materialize(self, start, count):
        return _resolve_pipeline_group(self, start, count, True)


class CompiledKernelPlan:
    """Shared programs and compact launches, with no concrete Group array."""

    def __init__(self, programs, launches, target, max_commands_per_chunk, ld_used, st_used, grouping_mode,
                 *, state_sizes=None):
        program = programs[0]
        self.kernel_type = program.kernel_type
        self.programs = tuple(programs)
        self.launches: tuple[GroupRange, ...] = tuple(launches)
        self.input_count = len(program.inputs)
        self.output_count = int(program.output is not None)
        self.mesh_bounds = tuple(target.ccg_tile_mesh.shape)
        self.compute_tile_shape = tuple(target.compute_tile_shape)
        self.ld_buffer_size = target.ld_buffer_size
        self.st_buffer_size = target.st_buffer_size
        self.buffer_alignment = target.buffer_alignment
        self.max_commands_per_chunk = max_commands_per_chunk
        self.max_cores_per_head = None
        payload = program.output if program.output is not None else program.inputs[0]
        self.work_grid = (math.prod(payload.grid[:-1]), payload.grid[-1])
        self.buffer_layout = {}
        if state_sizes is None:
            state_sizes = {BufferRegion.ST: max(p.state_size for p in self.programs)}
        for region, size, used in ((BufferRegion.LD, self.ld_buffer_size, ld_used),
                                   (BufferRegion.ST, self.st_buffer_size, st_used)):
            stride = (used + self.buffer_alignment - 1) // self.buffer_alignment * self.buffer_alignment
            state = state_sizes.get(region, 0)
            state_size = (state + self.buffer_alignment - 1) // self.buffer_alignment * self.buffer_alignment
            state_blocks = (size - 2 * stride) // state_size if state_size else 0
            if 2 * stride > size or state_size and state_blocks < 1:
                raise ValueError("Aligned streaming slots exceed the compiled buffer capacity.")
            self.buffer_layout[region] = BufferLayout(size, stride, self.buffer_alignment, state_size, state_blocks)
        self._group_ends = []
        end = 0
        for launch in self.launches:
            end += launch.repeat_count
            self._group_ends.append(end)
        self.group_count = end
        self._test_params = {"grouping_mode": grouping_mode}

    def _launch(self, group_id):
        """Resolve a call by integer arithmetic without expanding earlier Groups."""
        if isinstance(group_id, bool) or not isinstance(group_id, Integral) or not 0 <= group_id < self.group_count:
            raise IndexError("Group index is outside the compiled plan.")
        index = bisect_right(self._group_ends, group_id)
        prior = self._group_ends[index - 1] if index else 0
        launch = self.launches[index]
        return launch, group_id - prior

    def group_call(self, group_id):
        launch, index = self._launch(group_id)
        return launch.start_tile + index * launch.tile_count, launch.tile_count

    def group_program(self, group_id):
        launch, _ = self._launch(group_id)
        return self.programs[launch.program_id]

    def group_metadata(self, group_id):
        """Query conservative access geometry without resolving execution steps."""
        return self.group_program(group_id).metadata(*self.group_call(group_id))

    def mapping_metadata(self, group_id, reference):
        """Use the same conservative storage boxes as prefetch planning."""
        metadata = self.group_metadata(group_id)
        region = metadata.input_regions.get(reference)
        return MappingMetadata({reference: region} if region is not None else {}, metadata.scheduling_key)

    def estimate_group_traffic(self, group_id):
        """Estimate a virtual call without expanding Commands or tile accesses."""
        launch, offset = self._launch(group_id)
        return self.programs[launch.program_id].estimate_traffic(
            launch.start_tile + offset * launch.tile_count, launch.tile_count)

    def materialize_group(self, group_id):
        """Create one caller-owned Group; no implicit persistent expansion cache."""
        return self.group_program(group_id).materialize(*self.group_call(group_id))

    def iter_groups(self):
        for launch in self.launches:
            for index in range(launch.repeat_count):
                yield self.programs[launch.program_id].materialize(launch.start_tile + index * launch.tile_count, launch.tile_count)

    def output_tile_indices(self, group_id):
        """Enumerate output ownership without constructing executable commands."""
        program = self.group_program(group_id)
        start, count = self.group_call(group_id)
        if program.output is None:
            return
        if self.kernel_type == MeshKernelType.SDPA:
            for coord in program.query_tiles(start):
                yield program.output.flat_index(coord)
        elif isinstance(program, StaticCopyProgram):
            yield from range(start, start + count)
        elif self.kernel_type == MeshKernelType.MEMCOPY:
            for first, number in program.iter_batches(start, count):
                for packet_id in range(first, first + number):
                    _, write = program.packet(packet_id)
                    if write is not None:
                        yield write[1]
        else:
            for ordinal in range(start, start + count):
                yield program.output.flat_index(program.output_coord(ordinal))

    def validate_buffers(self, ld_buffer_size, st_buffer_size, *, compute_tile_shape, buffer_alignment=1):
        """Check physical buffer compatibility without expanding any Group."""
        if ld_buffer_size < self.ld_buffer_size or st_buffer_size < self.st_buffer_size:
            raise ValueError("Available LD/ST buffers do not meet the compiled requirements.")
        if tuple(compute_tile_shape) != self.compute_tile_shape:
            raise ValueError("Compute tile shape does not match the compiled plan.")
        if buffer_alignment < 1 or buffer_alignment % self.buffer_alignment:
            raise ValueError("Available buffer alignment does not meet the compiled requirement.")

    def validate(self):
        """Check compact call/layout bounds, without validating an expanded DAG."""
        if not self.programs or not self.launches or not self.group_count:
            raise ValueError("A compiled plan needs programs and Group calls.")
        if len(self.mesh_bounds) != 2 or any(size < 1 for size in self.mesh_bounds):
            raise ValueError("Compiled mesh bounds must be positive and two-dimensional.")
        if self.buffer_alignment < 1 or self.max_commands_per_chunk < 1:
            raise ValueError("Compiled alignment and Chunk limit must be positive.")
        for program in self.programs:
            if program.kernel_type != self.kernel_type or len(program.inputs) != self.input_count:
                raise ValueError("Compiled programs disagree with the kernel namespace.")
        for call in self.launches:
            if call.start_tile < 0 or call.tile_count < 1 or call.repeat_count < 1 or not 0 <= call.program_id < len(self.programs):
                raise ValueError("Invalid compact Group call range.")
        for region, extent in ((BufferRegion.LD, self.ld_buffer_size), (BufferRegion.ST, self.st_buffer_size)):
            layout = self.buffer_layout[region]
            if layout.extent != extent or 2 * layout.stream_stride + layout.state_size * layout.state_blocks > extent:
                raise ValueError("Buffer layout exceeds the compiled capacity.")
        return self

    def validate_tensors(self, descriptor):
        """Reject rebinding an artifact to a different tensor geometry or alias set."""
        roots = {}
        inputs = tuple(_snapshot_tensor(tensor, roots) for tensor in descriptor.input_tensors)
        output = _snapshot_tensor(descriptor.output_tensors[0], roots) if descriptor.output_tensors else None
        if (len(descriptor.output_tensors) != self.output_count or
                any(program.inputs != inputs or program.output != output for program in self.programs)):
            raise ValueError("Compiled tensor namespace or geometry does not match the kernel.")
        return self

    def supports_shape(self, shape):
        return len(shape) == 2 and all(0 < dim <= bound for dim, bound in zip(shape, self.mesh_bounds))

    def iter_shapes(self):
        return product(range(1, self.mesh_bounds[0] + 1), range(1, self.mesh_bounds[1] + 1))


def _append_launch(launches, start, count, program_id=0):
    """Coalesce equal adjacent calls as they are selected, without a call list."""
    if (launches and launches[-1].tile_count == count and launches[-1].program_id == program_id
            and start == launches[-1].start_tile + count * launches[-1].repeat_count):
        prior = launches[-1]
        launches[-1] = GroupRange(prior.start_tile, count, prior.repeat_count + 1, program_id)
    else:
        launches.append(GroupRange(start, count, 1, program_id))


def _validate_aliases(program, launches, programs=None):
    """Check physical tile ownership without creating Commands or addresses."""
    output = program.output
    shared = any(tensor.storage_index == output.storage_index for tensor in program.inputs)
    if output.parent is None and (not shared or program.kernel_type == MeshKernelType.ELEMENTWISE and all(
            tensor.parent is None for tensor in program.inputs if tensor.storage_index == output.storage_index)):
        # A root tensor read in place uses the identical tile grid and owner.
        return
    readers, writers, group_id = {}, {}, 0
    for launch in launches:
        body = program if programs is None else programs[launch.program_id]
        for repeat in range(launch.repeat_count):
            start = launch.start_tile + repeat * launch.tile_count
            if shared:
                packets = body.iter_packets(start, launch.tile_count) if body.kernel_type != MeshKernelType.ELEMENTWISE else None
                transfers_per_packet = (_pack_coordinates(body.inputs, packet)[0] for _, packet in packets) if packets is not None else (body.input_tiles(start, launch.tile_count)[0],)
                for transfers in transfers_per_packet:
                    for tensor_id, _, _, _, coord in transfers:
                        if body.inputs[tensor_id].storage_index != output.storage_index:
                            continue
                        if coord in writers and writers[coord] != group_id:
                            raise ValueError("Cross-group tensor aliases require a separate output allocation.")
                        readers.setdefault(coord, set()).add(group_id)
            for flat in range(start, start + launch.tile_count):
                coord = output.storage_coord(program.output_coord(flat))
                if (coord in writers and writers[coord] != group_id or
                        any(reader != group_id for reader in readers.get(coord, ()))):
                    raise ValueError("Cross-group tensor aliases require a separate output allocation.")
                writers[coord] = group_id
            group_id += 1


def _tile_footprint(program, flat, input_ids=None):
    """Storage identities for a single output, used only to choose batching."""
    output_coord, footprint = _coord(flat, program.output.grid), {}
    for tensor_id in range(len(program.inputs)) if input_ids is None else input_ids:
        tensor = program.inputs[tensor_id]
        coord = tensor.input_coord(output_coord)
        footprint.setdefault((tensor.storage_index, tensor.storage_coord(coord)), tensor.tile_bytes)
    return footprint


def _split_recipe(program, flat, capacity, base_input_count):
    """Select input steps and already-resident LD operands using tile metadata."""
    pieces = [(index,) for index in range(base_input_count)]
    if base_input_count < len(program.inputs):
        pieces.append(tuple(range(base_input_count, len(program.inputs))))
    steps, pending, keys, used = [], [], set(), 0
    for piece in pieces:
        footprint = _tile_footprint(program, flat, piece)
        extra = sum(size for key, size in footprint.items() if key not in keys)
        if pending and used + extra > capacity:
            steps.append(tuple(pending))
            pending, keys, used = [], set(), 0
            extra = sum(footprint.values())
        if used + extra > capacity:
            raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
        pending.extend(piece)
        keys.update(footprint)
        used += extra
    if pending:
        steps.append(tuple(pending))
    contents, masks, maximum_used = ({}, {}), [], 0
    for depth, input_ids in enumerate(steps):
        transfers, _, used = program.input_tiles(flat, 1, input_ids)
        maximum_used = max(maximum_used, used)
        slot, mask = contents[depth % 2], []
        for tensor_id, _, offset, size, coord in transfers:
            identity = offset, size
            key = program.inputs[tensor_id].storage_index, coord
            active = slot.get(identity) != key
            mask.append(active)
            if active:
                for interval in tuple(slot):
                    if interval[0] < offset + size and offset < interval[0] + interval[1]:
                        del slot[interval]
                slot[identity] = key
        masks.append(tuple(mask))
    return (tuple(steps), tuple(masks)), maximum_used


def compile_elementwise_plan(kernel_desc, target, *, max_commands_per_chunk=8):
    """Generate one program and launch ranges directly, without legacy helpers.

    Identity/scalar inputs use a closed-form batch size. General broadcasting
    and views scan only tile identities to retain the exact greedy batch
    boundaries. Neither path builds all Commands, hashes Group bodies, or
    retains per-tile operation dictionaries or per-call argument arrays.
    """
    if kernel_desc.kernel_type != MeshKernelType.ELEMENTWISE:
        raise ValueError("Kernel descriptor must be of type ELEMENTWISE.")
    if len(kernel_desc.output_tensors) != 1 or not kernel_desc.input_tensors:
        raise ValueError("Elementwise requires input tensors and one output tensor.")
    if isinstance(max_commands_per_chunk, bool) or not isinstance(max_commands_per_chunk, Integral) or max_commands_per_chunk < 1:
        raise ValueError("max_commands_per_chunk must be a positive integer.")
    if kernel_desc.get_kwargs("operation", default=None) == "bilinear_resize":
        return _compile_reindex_plan(kernel_desc, target, max_commands_per_chunk)

    # STEP 1: Snapshot geometry and alias relationships, without tensor pointers.
    roots = {}
    inputs = tuple(_snapshot_tensor(tensor, roots) for tensor in kernel_desc.input_tensors)
    output = _snapshot_tensor(kernel_desc.output_tensors[0], roots)
    for tensor in inputs:
        shift = len(output.grid) - len(tensor.grid)
        if shift < 0 or any(size not in (1, output.grid[shift + axis]) for axis, size in enumerate(tensor.grid)):
            raise ValueError("Elementwise input tile grid cannot broadcast to the output tile grid.")
    program = ElementwiseProgram(inputs, output, float(kernel_desc.get_required_kwargs("ops_per_element")))

    # STEP 2: Preserve the independent-work, ST capacity, and LD union limits.
    tile_num = math.prod(output.grid)
    limit = min(math.ceil(tile_num / target.ccg_tile_mesh.size), target.st_slot_size // output.tile_bytes)
    if limit < 1:
        raise ValueError("An output tile cannot fit the compiled ST slot.")
    launches, ld_used, st_used = [], 0, 0
    root_modes, affine = {}, True
    for tensor in inputs:
        padded_grid = (1,) * (len(output.grid) - len(tensor.grid)) + tensor.grid
        mode = "identity" if padded_grid == output.grid else "scalar" if math.prod(tensor.grid) == 1 else None
        if tensor.parent is not None or mode is None:
            affine = False
            break
        root_modes.setdefault(tensor.storage_index, (mode, tensor.tile_bytes))

    # A split output needs private state and reduces the ST batching budget.
    if any(tensor.tile_bytes > target.ld_slot_size for tensor in inputs):
        raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
    root_layouts, variable_aliases = {}, False
    for tensor in inputs:
        if tensor.storage_index in root_layouts and tensor != root_layouts[tensor.storage_index]:
            variable_aliases = True
        root_layouts.setdefault(tensor.storage_index, tensor)
    has_split = (any(sum(_tile_footprint(program, flat).values()) > target.ld_slot_size for flat in range(tile_num))
                 if variable_aliases else sum(tensor.tile_bytes for tensor in root_layouts.values()) > target.ld_slot_size)
    if has_split:
        blocks = 2 if target.st_buffer_size >= 4 * output.tile_bytes else 1
        st_slot_size = (target.st_buffer_size - blocks * output.tile_bytes) // 2
        if st_slot_size < output.tile_bytes:
            raise ValueError("An accumulator and streaming outputs cannot fit the compiled ST buffer.")
        limit = min(limit, st_slot_size // output.tile_bytes)
    programs, recipes = [program], {}

    def split_program(flat):
        recipe, used = _split_recipe(program, flat, target.ld_slot_size, kernel_desc.base_input_count)
        if recipe not in recipes:
            recipes[recipe] = len(programs)
            programs.append(ElementwiseProgram(inputs, output, program.ops_per_element,
                input_steps=recipe[0], load_masks=recipe[1], maximum=max_commands_per_chunk))
        return recipes[recipe], used

    # STEP 3: Emit compact call ranges; the common three-Chunk body is shared.
    if affine and has_split:
        program_id, ld_used = split_program(0)
        launches.append(GroupRange(0, 1, tile_num, program_id))
        st_used = output.tile_bytes
    elif affine:
        per_tile = sum(size for mode, size in root_modes.values() if mode == "identity")
        constant = sum(size for mode, size in root_modes.values() if mode == "scalar")
        if per_tile:
            limit = min(limit, (target.ld_slot_size - constant) // per_tile)
        if limit < 1 or constant + per_tile > target.ld_slot_size:
            raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
        complete, tail = divmod(tile_num, limit)
        if complete:
            launches.append(GroupRange(0, limit, complete))
        if tail:
            launches.append(GroupRange(complete * limit, tail, 1))
        largest = min(tile_num, limit)
        ld_used, st_used = constant + per_tile * largest, output.tile_bytes * largest
    else:
        start, count, used, keys = 0, 0, 0, set()
        for flat in range(tile_num):
            footprint = _tile_footprint(program, flat)
            if sum(footprint.values()) > target.ld_slot_size:
                if count:
                    _append_launch(launches, start, count)
                    ld_used, st_used = max(ld_used, used), max(st_used, count * output.tile_bytes)
                program_id, split_used = split_program(flat)
                _append_launch(launches, flat, 1, program_id)
                ld_used, st_used = max(ld_used, split_used), max(st_used, output.tile_bytes)
                start, count, used, keys = flat + 1, 0, 0, set()
                continue
            extra = sum(size for key, size in footprint.items() if key not in keys)
            if count and (count == limit or used + extra > target.ld_slot_size):
                _append_launch(launches, start, count)
                ld_used, st_used = max(ld_used, used), max(st_used, count * output.tile_bytes)
                start, count, used, keys = flat, 0, 0, set()
                extra = sum(footprint.values())
            if used + extra > target.ld_slot_size:
                raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
            keys.update(footprint)
            used += extra
            count += 1
        if count:
            _append_launch(launches, start, count)
            ld_used, st_used = max(ld_used, used), max(st_used, count * output.tile_bytes)

    # STEP 4: Retain independent ownership and the actual aligned buffer layout.
    _validate_aliases(program, launches)
    used_programs = sorted({launch.program_id for launch in launches})
    remap = {old: new for new, old in enumerate(used_programs)}
    launches = [GroupRange(call.start_tile, call.tile_count, call.repeat_count, remap[call.program_id]) for call in launches]
    return CompiledKernelPlan([programs[index] for index in used_programs], launches, target, max_commands_per_chunk,
                              ld_used, st_used, "affine" if affine else "tile_scan")


def _projected_tile_count(grid, axes, start, count):
    """Count a broadcast projection of a contiguous span without listing tiles.

    Decompose the span into complete suffix boxes, project each to an integer
    interval, and union those intervals. Cost depends on rank, not span length.
    """
    suffix, projected = [1] * (len(grid) + 1), [1] * (len(grid) + 1)
    for axis in reversed(range(len(grid))):
        suffix[axis] = suffix[axis + 1] * grid[axis]
        projected[axis] = projected[axis + 1] * (grid[axis] if axis in axes else 1)
    intervals = []

    def visit(axis, low, high, base):
        if low == 0 and high == suffix[axis]:
            intervals.append((base, base + projected[axis]))
            return
        stride, pstride = suffix[axis + 1], projected[axis + 1]
        first, last = low // stride, (high - 1) // stride
        first_base = base + (first * pstride if axis in axes else 0)
        if first == last:
            visit(axis + 1, low - first * stride, high - first * stride, first_base)
            return
        visit(axis + 1, low - first * stride, stride, first_base)
        if last > first + 1:
            intervals.append((base + (first + 1) * pstride, base + last * pstride) if axis in axes else (base, base + pstride))
        visit(axis + 1, 0, high - last * stride, base + (last * pstride if axis in axes else 0))

    visit(0, start, start + count, 0)
    total, end = 0, -1
    for low, high in sorted(intervals):
        total += max(0, high - max(low, end))
        end = max(end, high)
    return total


def _linear_projections(program):
    """Recognize aligned independent inputs for exact symbolic footprint counts."""
    inputs, output = program.inputs, program.output
    if any(tensor.parent is not None for tensor in inputs) or len({t.storage_index for t in inputs}) != len(inputs):
        return None
    ifm, wgt = inputs[:2]
    if ifm.tile_shape[-1 if program.transpose_ifm else -2] != output.tile_shape[-2]:
        return None
    if wgt.tile_shape[-1 if program.transpose_wgt else -2] != output.tile_shape[-1]:
        return None
    rank = len(output.grid)

    def ordered_axis(axis):
        return rank - 1 if axis == rank - 2 else rank - 2 if axis == rank - 1 else axis

    result = []
    for tensor, transposed, out_axis in ((ifm, program.transpose_ifm, rank - 2), (wgt, program.transpose_wgt, rank - 1)):
        shift = rank - 2 - len(tensor.grid[:-2])
        axes = tuple(axis + shift for axis, size in enumerate(tensor.grid[:-2]) if size > 1)
        axes += (ordered_axis(out_axis),)
        result.append((axes, tensor.grid[-2 if transposed else -1] * tensor.tile_bytes))
    if program.base_input_count == 3:
        bias = inputs[2]
        if bias.tile_shape[-1] != output.tile_shape[-1]:
            return None
        shift = rank - len(bias.grid)
        axes = tuple(ordered_axis(axis + shift) for axis, size in enumerate(bias.grid) if size > 1)
        result.append((axes, bias.tile_bytes))
    for tensor in inputs[program.base_input_count:]:
        shift = rank - len(tensor.shape)
        if shift < 0 or any(size != 1 and (size != output.shape[axis + shift] or tile != output.tile_shape[axis + shift])
                            for axis, (size, tile) in enumerate(zip(tensor.shape, tensor.tile_shape))):
            return None
        axes = tuple(ordered_axis(axis + shift) for axis, size in enumerate(tensor.grid) if size > 1)
        result.append((axes, tensor.tile_bytes))
    return tuple(result)


def _append_linear_step(steps, start, count, extras=False):
    if steps and not extras and not steps[-1].include_extras and steps[-1].k_count == count and start == steps[-1].k_start + count * steps[-1].repeat_count:
        prior = steps[-1]
        steps[-1] = LinearStepRange(prior.k_start, count, prior.repeat_count + 1)
    else:
        steps.append(LinearStepRange(start, count, include_extras=extras))


def _linear_steps(program, ordinal, capacity):
    """Select exact K packet boundaries using metadata, never Command objects."""
    full = program.source_inputs(ordinal)
    _, _, full_bytes = _pack_coordinates(program.inputs, full)
    if full_bytes <= capacity:
        return None, full_bytes
    ifm, wgt = program.inputs[:2]
    k_num = ifm.grid[-2 if program.transpose_ifm else -1]
    if wgt.grid[-2 if program.transpose_wgt else -1] < k_num:
        raise ValueError("Linear reduction tiles have no matching weights.")
    steps, pending, keys, used, maximum = [], False, set(), 0, 0
    start, count = 0, 0
    extras = {index: coords for index, coords in full.items() if index >= 2}
    for k in range(k_num + int(bool(extras))):
        final = k == k_num
        part = extras if final else program.source_inputs(ordinal, LinearStepRange(k, 1))
        footprint = {}
        for tensor_id, coords in part.items():
            tensor = program.inputs[tensor_id]
            for coord in coords:
                footprint.setdefault((tensor.storage_index, tensor.storage_coord(coord)), tensor.tile_bytes)
        extra = sum(size for key, size in footprint.items() if key not in keys)
        if pending and used + extra > capacity:
            _append_linear_step(steps, start, count)
            maximum = max(maximum, used)
            pending, keys, used, start, count = False, set(), 0, k, 0
            extra = sum(footprint.values())
        if used + extra > capacity:
            raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
        keys.update(footprint)
        used += extra
        pending = True
        if not final:
            count += 1
        else:
            _append_linear_step(steps, start, count, True)
            maximum = max(maximum, used)
            pending = False
    if pending:
        _append_linear_step(steps, start, count)
        maximum = max(maximum, used)
    return tuple(steps), maximum


def _regular_linear_steps(program, capacity):
    """Emit full K runs and at most two tails using aligned packet capacities."""
    ifm, wgt = program.inputs[:2]
    k_num = ifm.grid[-2 if program.transpose_ifm else -1]
    if wgt.grid[-2 if program.transpose_wgt else -1] < k_num:
        raise ValueError("Linear reduction tiles have no matching weights.")
    per_k = ifm.tile_bytes + wgt.tile_bytes
    packet_size = capacity // per_k
    if packet_size < 1:
        raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
    complete, tail = divmod(k_num, packet_size)
    steps = []
    if complete:
        steps.append(LinearStepRange(0, packet_size, complete))
    if tail:
        steps.append(LinearStepRange(complete * packet_size, tail))
    extras = sum(t.tile_bytes for t in program.inputs[2:])
    if extras > capacity:
        raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
    maximum = min(k_num, packet_size) * per_k
    if extras:
        last = steps[-1]
        if last.k_count * per_k + extras <= capacity:
            start = last.k_start + (last.repeat_count - 1) * last.k_count
            if last.repeat_count == 1:
                steps.pop()
            else:
                steps[-1] = LinearStepRange(last.k_start, last.k_count, last.repeat_count - 1)
            steps.append(LinearStepRange(start, last.k_count, include_extras=True))
            maximum = max(maximum, last.k_count * per_k + extras)
        else:
            steps.append(LinearStepRange(k_num, 0, include_extras=True))
            maximum = max(maximum, extras)
    return tuple(steps), maximum


def compile_linear_plan(kernel_desc, target, *, max_commands_per_chunk=8):
    """Generate shared Linear recipes and call ranges independently of legacy code."""
    if kernel_desc.kernel_type != MeshKernelType.LINEAR:
        raise ValueError("Kernel descriptor must be of type LINEAR.")
    if isinstance(max_commands_per_chunk, bool) or not isinstance(max_commands_per_chunk, Integral) or max_commands_per_chunk < 1:
        raise ValueError("max_commands_per_chunk must be a positive integer.")

    # STEP 1: Snapshot geometry and retain the column-first sharing traversal.
    roots = {}
    inputs = tuple(_snapshot_tensor(tensor, roots) for tensor in kernel_desc.input_tensors)
    output = _snapshot_tensor(kernel_desc.output_tensors[0], roots)
    arguments = (inputs, output, kernel_desc.get_required_kwargs("transpose_ifm"),
                 kernel_desc.get_required_kwargs("transpose_wgt"), kernel_desc.base_input_count,
                 float(kernel_desc.get_required_kwargs("extra_ops_per_output_element")))
    program = LinearProgram(*arguments, maximum=max_commands_per_chunk)
    program.batch_coord(inputs[0], (0,) * (len(output.grid) - 2), 2)
    program.batch_coord(inputs[1], (0,) * (len(output.grid) - 2), 2)
    if kernel_desc.base_input_count == 3:
        program.batch_coord(inputs[2], (0,) * (len(output.grid) - 1), 1)
    tile_num = math.prod(output.grid)
    limit = min(math.ceil(tile_num / target.ccg_tile_mesh.size), target.st_slot_size // output.tile_bytes)
    if limit < 1:
        raise ValueError("An output tile cannot fit the compiled ST slot.")
    projections = _linear_projections(program)
    programs, recipes, launches = [program], {}, []
    ld_used = st_used = 0

    # STEP 2: Select K packets and reserve the same private-state/ST budget.
    if projections is not None:
        single_bytes = sum(scale for _, scale in projections)
        split_steps, split_used = _regular_linear_steps(program, target.ld_slot_size) if single_bytes > target.ld_slot_size else (None, single_bytes)
        has_state = split_steps is not None and sum(s.repeat_count for s in split_steps) > 1
    else:
        has_state = False
        for ordinal in range(tile_num):
            steps, _ = _linear_steps(program, ordinal, target.ld_slot_size)
            if steps is not None and sum(step.repeat_count for step in steps) > 1:
                has_state = True
                break
    if has_state:
        blocks = 2 if target.st_buffer_size >= 4 * output.tile_bytes else 1
        slot_size = (target.st_buffer_size - blocks * output.tile_bytes) // 2
        if slot_size < output.tile_bytes:
            raise ValueError("An accumulator and streaming outputs cannot fit the compiled ST buffer.")
        limit = min(limit, slot_size // output.tile_bytes)

    def recipe_id(steps):
        if steps not in recipes:
            recipes[steps] = len(programs)
            programs.append(LinearProgram(*arguments, steps=steps, maximum=max_commands_per_chunk))
        return recipes[steps]

    # STEP 3: Emit call ranges, using projected footprint counts when possible.
    if projections is not None and split_steps is not None:
        launches.append(GroupRange(0, 1, tile_num, recipe_id(split_steps)))
        ld_used, st_used = split_used, output.tile_bytes
    elif projections is not None:
        start = 0
        while start < tile_num:
            low, high = 1, min(limit, tile_num - start)
            while low < high:
                count = (low + high + 1) // 2
                used = sum(_projected_tile_count(program.ordered_grid, axes, start, count) * scale for axes, scale in projections)
                if used <= target.ld_slot_size:
                    low = count
                else:
                    high = count - 1
            used = sum(_projected_tile_count(program.ordered_grid, axes, start, low) * scale for axes, scale in projections)
            _append_launch(launches, start, low)
            ld_used, st_used = max(ld_used, used), max(st_used, low * output.tile_bytes)
            start += low
    else:
        start, count, keys, used = 0, 0, set(), 0
        for ordinal in range(tile_num):
            steps, maximum = _linear_steps(program, ordinal, target.ld_slot_size)
            if steps is not None:
                if count:
                    _append_launch(launches, start, count)
                    ld_used, st_used = max(ld_used, used), max(st_used, count * output.tile_bytes)
                _append_launch(launches, ordinal, 1, recipe_id(steps))
                ld_used, st_used = max(ld_used, maximum), max(st_used, output.tile_bytes)
                start, count, keys, used = ordinal + 1, 0, set(), 0
                continue
            footprint = {}
            for tensor_id, coords in program.source_inputs(ordinal).items():
                tensor = inputs[tensor_id]
                for coord in coords:
                    footprint.setdefault((tensor.storage_index, tensor.storage_coord(coord)), tensor.tile_bytes)
            extra = sum(size for key, size in footprint.items() if key not in keys)
            if count and (count == limit or used + extra > target.ld_slot_size):
                _append_launch(launches, start, count)
                ld_used, st_used = max(ld_used, used), max(st_used, count * output.tile_bytes)
                start, count, keys, used = ordinal, 0, set(), 0
                extra = sum(footprint.values())
            keys.update(footprint)
            used += extra
            count += 1
        if count:
            _append_launch(launches, start, count)
            ld_used, st_used = max(ld_used, used), max(st_used, count * output.tile_bytes)

    # STEP 4: Validate independent ownership and keep only referenced programs.
    _validate_aliases(program, launches, programs)
    active = sorted({call.program_id for call in launches})
    remap = {old: new for new, old in enumerate(active)}
    launches = [GroupRange(call.start_tile, call.tile_count, call.repeat_count, remap[call.program_id]) for call in launches]
    return CompiledKernelPlan([programs[index] for index in active], launches, target, max_commands_per_chunk,
                              ld_used, st_used, "projection" if projections is not None else "tile_scan")


def _append_conv_step(steps, start, count, extras=False):
    if steps and not extras and not steps[-1].include_extras and steps[-1].contribution_count == count and start == steps[-1].contribution_start + count * steps[-1].repeat_count:
        previous = steps[-1]
        steps[-1] = ConvStepRange(previous.contribution_start, count, previous.repeat_count + 1)
    else:
        steps.append(ConvStepRange(start, count, include_extras=extras))


def _conv_steps(program, ordinal, capacity):
    """Compile packet boundaries from receptive-field metadata, not Commands."""
    source = program.source_inputs(ordinal)
    _, _, full_bytes = _pack_coordinates(program.inputs, source)
    if full_bytes <= capacity:
        return None, full_bytes
    steps, keys, used, maximum = [], set(), 0, 0
    first, count, contribution_count = 0, 0, 0
    for index, part in enumerate(program.contributions(ordinal, source)):
        footprint = {}
        for tensor_id, coords in part.items():
            tensor = program.inputs[tensor_id]
            for coord in coords:
                footprint.setdefault((tensor.storage_index, tensor.storage_coord(coord)), tensor.tile_bytes)
        extra = sum(size for key, size in footprint.items() if key not in keys)
        if count and used + extra > capacity:
            _append_conv_step(steps, first, count)
            maximum = max(maximum, used)
            first, count, keys, used = index, 0, set(), 0
            extra = sum(footprint.values())
        if used + extra > capacity:
            raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
        keys.update(footprint)
        used += extra
        count += 1
        contribution_count += 1
    first_extra = 2 if program.operation == "conv2d" else program.base_input_count
    extras = {index: coords for index, coords in source.items() if index >= first_extra}
    if extras:
        footprint = {}
        for tensor_id, coords in extras.items():
            tensor = program.inputs[tensor_id]
            for coord in coords:
                footprint.setdefault((tensor.storage_index, tensor.storage_coord(coord)), tensor.tile_bytes)
        extra = sum(size for key, size in footprint.items() if key not in keys)
        if count and used + extra > capacity:
            _append_conv_step(steps, first, count)
            maximum = max(maximum, used)
            first, count, keys, used = contribution_count, 0, set(), 0
            extra = sum(footprint.values())
        if used + extra > capacity:
            raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
        _append_conv_step(steps, first, count, True)
        maximum = max(maximum, used + extra)
    elif count:
        _append_conv_step(steps, first, count)
        maximum = max(maximum, used)
    if not steps:
        raise ValueError("Output has no executable input chunks.")
    return tuple(steps), maximum


def compile_conv2d_plan(kernel_desc, target, *, max_commands_per_chunk=8):
    """Compile Conv2d and its pooling operation modes into shared recipes."""
    if kernel_desc.kernel_type != MeshKernelType.CONV2D:
        raise ValueError("Kernel descriptor must be of type CONV2D.")
    if isinstance(max_commands_per_chunk, bool) or not isinstance(max_commands_per_chunk, Integral) or max_commands_per_chunk < 1:
        raise ValueError("max_commands_per_chunk must be a positive integer.")

    # STEP 1: Snapshot NHWC/HWKC geometry and preserve row-major output order.
    roots = {}
    inputs = tuple(_snapshot_tensor(tensor, roots) for tensor in kernel_desc.input_tensors)
    output = _snapshot_tensor(kernel_desc.output_tensors[0], roots)
    arguments = (inputs, output, kernel_desc.base_input_count, kernel_desc.get_required_kwargs("operation"),
                 kernel_desc.get_required_kwargs("kernel_size"), kernel_desc.get_required_kwargs("stride"),
                 kernel_desc.get_required_kwargs("padding"), kernel_desc.get_required_kwargs("dilation"),
                 kernel_desc.get_required_kwargs("groups"), float(kernel_desc.get_required_kwargs("extra_ops_per_output_element")))
    program = Conv2dProgram(*arguments, maximum=max_commands_per_chunk)
    tile_num = math.prod(output.grid)
    limit = min(math.ceil(tile_num / target.ccg_tile_mesh.size), target.st_slot_size // output.tile_bytes)
    if limit < 1:
        raise ValueError("An output tile cannot fit the compiled ST slot.")
    programs, recipes, launches, partitions = [program], {}, [], {}

    def packet_plan(ordinal):
        key = program.partition_key(ordinal)
        if key is not None and key in partitions:
            return partitions[key]
        result = _conv_steps(program, ordinal, target.ld_slot_size)
        if key is not None:
            partitions[key] = result
        return result

    # STEP 2: Reserve the private accumulator and adjust the global ST budget.
    has_state = False
    for ordinal in range(tile_num):
        steps, _ = packet_plan(ordinal)
        if steps is not None and sum(step.repeat_count for step in steps) > 1:
            has_state = True
            break
    if has_state:
        blocks = 2 if target.st_buffer_size >= 4 * output.tile_bytes else 1
        st_slot_size = (target.st_buffer_size - blocks * output.tile_bytes) // 2
        if st_slot_size < output.tile_bytes:
            raise ValueError("An accumulator and streaming outputs cannot fit the compiled ST buffer.")
        limit = min(limit, st_slot_size // output.tile_bytes)

    # STEP 3: Select metadata-only batches and coalesce adjacent calls directly.
    start, count, keys, used = 0, 0, set(), 0
    ld_used = st_used = 0
    for ordinal in range(tile_num):
        steps, maximum = packet_plan(ordinal)
        if steps is not None:
            if count:
                _append_launch(launches, start, count)
                ld_used, st_used = max(ld_used, used), max(st_used, count * output.tile_bytes)
            if steps not in recipes:
                recipes[steps] = len(programs)
                programs.append(Conv2dProgram(*arguments, steps=steps, maximum=max_commands_per_chunk))
            _append_launch(launches, ordinal, 1, recipes[steps])
            ld_used, st_used = max(ld_used, maximum), max(st_used, output.tile_bytes)
            start, count, keys, used = ordinal + 1, 0, set(), 0
            continue
        footprint = {}
        for tensor_id, coords in program.source_inputs(ordinal).items():
            tensor = inputs[tensor_id]
            for coord in coords:
                footprint.setdefault((tensor.storage_index, tensor.storage_coord(coord)), tensor.tile_bytes)
        extra = sum(size for key, size in footprint.items() if key not in keys)
        if count and (count == limit or used + extra > target.ld_slot_size):
            _append_launch(launches, start, count)
            ld_used, st_used = max(ld_used, used), max(st_used, count * output.tile_bytes)
            start, count, keys, used = ordinal, 0, set(), 0
            extra = sum(footprint.values())
        keys.update(footprint)
        used += extra
        count += 1
    if count:
        _append_launch(launches, start, count)
        ld_used, st_used = max(ld_used, used), max(st_used, count * output.tile_bytes)

    # STEP 4: Check independent ownership and retain only referenced programs.
    _validate_aliases(program, launches, programs)
    active = sorted({call.program_id for call in launches})
    remap = {old: new for new, old in enumerate(active)}
    launches = [GroupRange(call.start_tile, call.tile_count, call.repeat_count, remap[call.program_id]) for call in launches]
    return CompiledKernelPlan([programs[index] for index in active], launches, target, max_commands_per_chunk,
                              ld_used, st_used, "receptive_field")


@dataclass(frozen=True)
class ReductionStepRange:
    """Repeated LD-sized intervals on the last input tile axis."""

    tile_start: int
    tile_count: int
    repeat_count: int = 1


class ReductionProgram:
    """Last-axis reduction calls with a private accumulator for split inputs."""

    kernel_type = MeshKernelType.REDUCTION

    def __init__(self, inputs, output, ops_per_input, extra_ops, *, steps=None, maximum=8):
        self.inputs = tuple(inputs)
        self.output = output
        self.ops_per_input = ops_per_input
        self.extra_ops = extra_ops
        self.keepdim = output.shape == inputs[0].shape[:-1] + (1,)
        self.steps = None if steps is None else tuple(steps)
        self.step_count = 1 if steps is None else sum(step.repeat_count for step in steps)
        self.chunks = PipelineChunks(self.step_count, maximum)

    @property
    def state_size(self):
        return self.output.tile_bytes if self.step_count > 1 else 0

    def output_coord(self, ordinal):
        return _coord(ordinal, self.output.grid)

    def source_inputs(self, ordinal, step=None):
        coord = self.output_coord(ordinal)
        prefix = coord[:-1] if self.keepdim else coord
        columns = range(self.inputs[0].grid[-1]) if step is None else range(step.tile_start, step.tile_start + step.tile_count)
        return {0: tuple(prefix + (column,) for column in columns)}

    def packet_inputs(self, start, count, step=None):
        coordinates = {}
        for ordinal in range(start, start + count):
            coordinates.update(dict.fromkeys(self.source_inputs(ordinal, step)[0]))
        return {0: tuple(coordinates)}

    def iter_steps(self):
        if self.steps is None:
            yield None
        else:
            for step in self.steps:
                for index in range(step.repeat_count):
                    yield ReductionStepRange(step.tile_start + index * step.tile_count, step.tile_count)

    def iter_packets(self, start, count):
        for step in self.iter_steps():
            yield step, self.packet_inputs(start, count, step)

    def work(self, start, count, step, last, *, coordinates=None):
        tensor, total = self.inputs[0], 0
        # Preserve the existing multi-output rule: each output uses the packet union.
        elements = sum(math.prod(min(tile, size - index * tile) for tile, size, index
                       in zip(tensor.tile_shape, tensor.shape, coord)) for coord in coordinates[0])
        for ordinal in range(start, start + count):
            amount = elements * self.ops_per_input
            if last:
                coord = self.output_coord(ordinal)
                amount += math.prod(min(tile, size - index * tile) for tile, size, index
                                    in zip(self.output.tile_shape, self.output.shape, coord)) * self.extra_ops
            total += float(amount)
        return total, 0.0

    def estimate_traffic(self, start, count):
        """A complete input reduction per output; STATE stays local."""
        region = _traffic_span(self.output.grid, start, count)
        prefix_low = region[0][:-1] if self.keepdim else region[0]
        prefix_size = region[1][:-1] if self.keepdim else region[1]
        tensor = self.inputs[0]
        first = min((step.tile_start for step in self.steps), default=0) if self.steps else 0
        stop = max((step.tile_start + step.tile_count * step.repeat_count for step in self.steps), default=0) if self.steps else tensor.grid[-1]
        width = min(stop, tensor.grid[-1]) - first
        box = prefix_low + (first,), prefix_size + (width,)
        return (_traffic_record(0, tensor, box, tiles=count * width, approximate=math.prod(prefix_size) != count),
                _traffic_record(len(self.inputs), self.output, region, tiles=count, write=True))

    def metadata(self, start, count):
        return _group_access_metadata(self, start, count)

    def materialize(self, start, count):
        return _resolve_pipeline_group(self, start, count, True)


def _reduction_steps(program, ordinal, capacity):
    """Choose intervals using storage identities only when views require them."""
    tensor = program.inputs[0]
    if tensor.parent is None:
        count = tensor.grid[-1]
        width = capacity // tensor.tile_bytes
        if width < 1:
            raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
        if count <= width:
            return None, count * tensor.tile_bytes
        complete, tail = divmod(count, width)
        steps = [ReductionStepRange(0, width, complete)]
        if tail:
            steps.append(ReductionStepRange(complete * width, tail))
        return tuple(steps), width * tensor.tile_bytes
    coords = program.source_inputs(ordinal)[0]
    unique = {tensor.storage_coord(coord) for coord in coords}
    if len(unique) * tensor.tile_bytes <= capacity:
        return None, len(unique) * tensor.tile_bytes
    steps, first, count, keys, maximum = [], 0, 0, set(), 0
    for index, coord in enumerate(coords):
        root = tensor.storage_coord(coord)
        if count and (len(keys) + int(root not in keys)) * tensor.tile_bytes > capacity:
            steps.append(ReductionStepRange(first, count))
            maximum = max(maximum, len(keys) * tensor.tile_bytes)
            first, count, keys = index, 0, set()
        keys.add(root)
        if len(keys) * tensor.tile_bytes > capacity:
            raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
        count += 1
    if count:
        steps.append(ReductionStepRange(first, count))
        maximum = max(maximum, len(keys) * tensor.tile_bytes)
    return tuple(steps), maximum


def compile_reduction_plan(kernel_desc, target, *, max_commands_per_chunk=8):
    """Generate last-axis reduction programs without expanding tile operations."""
    if kernel_desc.kernel_type != MeshKernelType.REDUCTION or len(kernel_desc.input_tensors) != 1 or len(kernel_desc.output_tensors) != 1:
        raise ValueError("Kernel descriptor must contain one REDUCTION input and one output.")
    if isinstance(max_commands_per_chunk, bool) or not isinstance(max_commands_per_chunk, Integral) or max_commands_per_chunk < 1:
        raise ValueError("max_commands_per_chunk must be a positive integer.")

    # STEP 1: Snapshot geometry and enforce the preserved-dimension tile contract.
    roots = {}
    inputs = (_snapshot_tensor(kernel_desc.input_tensors[0], roots),)
    output = _snapshot_tensor(kernel_desc.output_tensors[0], roots)
    tensor = inputs[0]
    if output.shape not in (tensor.shape[:-1], tensor.shape[:-1] + (1,)):
        raise ValueError("Reduction output must reduce the last input dimension.")
    if output.grid[:len(tensor.grid) - 1] != tensor.grid[:-1]:
        raise ValueError("Reduction output tiles must align with the preserved input dimensions.")
    arguments = (inputs, output, float(kernel_desc.get_required_kwargs("ops_per_input_element")),
                 float(kernel_desc.get_required_kwargs("extra_ops_per_output_element")))
    program = ReductionProgram(*arguments, maximum=max_commands_per_chunk)
    tile_num = math.prod(output.grid)
    limit = min(math.ceil(tile_num / target.ccg_tile_mesh.size), target.st_slot_size // output.tile_bytes)
    if limit < 1:
        raise ValueError("An output tile cannot fit the compiled ST slot.")

    # STEP 2: Select LD intervals and reserve persistent accumulation if needed.
    regular = tensor.parent is None
    initial = _reduction_steps(program, 0, target.ld_slot_size) if regular else None
    has_state = initial[0] is not None if regular else any(
        _reduction_steps(program, ordinal, target.ld_slot_size)[0] is not None for ordinal in range(tile_num))
    if has_state:
        blocks = 2 if target.st_buffer_size >= 4 * output.tile_bytes else 1
        st_slot = (target.st_buffer_size - blocks * output.tile_bytes) // 2
        if st_slot < output.tile_bytes:
            raise ValueError("An accumulator and streaming outputs cannot fit the compiled ST buffer.")
        limit = min(limit, st_slot // output.tile_bytes)
    programs, launches, recipes = [program], [], {}
    ld_used = st_used = 0

    # STEP 3: Emit arithmetic call ranges; view cases scan tile metadata only.
    if regular:
        steps, ld_used = initial
        if steps is not None:
            programs = [ReductionProgram(*arguments, steps=steps, maximum=max_commands_per_chunk)]
            launches.append(GroupRange(0, 1, tile_num))
            st_used = output.tile_bytes
        else:
            limit = min(limit, target.ld_slot_size // ld_used)
            complete, tail = divmod(tile_num, limit)
            if complete:
                launches.append(GroupRange(0, limit, complete))
            if tail:
                launches.append(GroupRange(complete * limit, tail, 1))
            ld_used *= min(limit, tile_num)
            st_used = min(limit, tile_num) * output.tile_bytes
    else:
        start, count, keys = 0, 0, set()
        for ordinal in range(tile_num):
            steps, used = _reduction_steps(program, ordinal, target.ld_slot_size)
            if steps is not None:
                if count:
                    _append_launch(launches, start, count)
                    ld_used, st_used = max(ld_used, len(keys) * tensor.tile_bytes), max(st_used, count * output.tile_bytes)
                if steps not in recipes:
                    recipes[steps] = len(programs)
                    programs.append(ReductionProgram(*arguments, steps=steps, maximum=max_commands_per_chunk))
                _append_launch(launches, ordinal, 1, recipes[steps])
                ld_used, st_used = max(ld_used, used), max(st_used, output.tile_bytes)
                start, count, keys = ordinal + 1, 0, set()
                continue
            footprint = {tensor.storage_coord(coord) for coord in program.source_inputs(ordinal)[0]}
            if count and (count == limit or len(keys | footprint) * tensor.tile_bytes > target.ld_slot_size):
                _append_launch(launches, start, count)
                ld_used, st_used = max(ld_used, len(keys) * tensor.tile_bytes), max(st_used, count * output.tile_bytes)
                start, count, keys = ordinal, 0, set()
            keys.update(footprint)
            count += 1
        if count:
            _append_launch(launches, start, count)
            ld_used, st_used = max(ld_used, len(keys) * tensor.tile_bytes), max(st_used, count * output.tile_bytes)

    # STEP 4: Retain only referenced bodies and validate independent ownership.
    _validate_aliases(program, launches, programs)
    active = sorted({call.program_id for call in launches})
    remap = {old: new for new, old in enumerate(active)}
    launches = [GroupRange(call.start_tile, call.tile_count, call.repeat_count, remap[call.program_id]) for call in launches]
    plan = CompiledKernelPlan([programs[index] for index in active], launches, target, max_commands_per_chunk,
                              ld_used, st_used, "reduction_axis" if regular else "tile_scan")
    plan.work_grid = math.prod(tensor.grid[:-1]), tensor.grid[-1]
    return plan


class SDPAOperation(IntEnum):
    """Fixed FlashAttention roles; each role resolves one LD/EX/ST command."""

    LOAD_Q = 0
    INITIALIZE = 1
    LOAD_KV = 2
    SCORE = 3
    UPDATE = 4
    ACCUMULATE = 5
    FINALIZE = 6
    STORE = 7


@dataclass(frozen=True)
class SDPAChunks:
    """Arithmetic Chunk schedule, without a stored DAG or KV-sized array.

    STATE-only initialization/update commands use phase zero. A KV load may
    overlap the preceding block's score, but its bank cannot be overwritten
    until the block two positions earlier has finished accumulation.
    """

    block_count: int
    maximum: int

    def __len__(self):
        return (4 if self.maximum == 1 else 3) * self.block_count + 4

    def __iter__(self):
        yield 0, ((SDPAOperation.LOAD_Q, 0),)
        if self.maximum == 1:
            yield 0, ((SDPAOperation.LOAD_KV, 0),)
            if self.block_count > 1:
                yield 1, ((SDPAOperation.LOAD_KV, 1),)
            yield 0, ((SDPAOperation.INITIALIZE, 0),)
        else:
            yield 0, ((SDPAOperation.LOAD_KV, 0), (SDPAOperation.INITIALIZE, 0))
        for block in range(self.block_count):
            phase = block % 2 ^ 1
            score = ((SDPAOperation.SCORE, block),)
            if self.maximum != 1 and block + 1 < self.block_count:
                score = ((SDPAOperation.LOAD_KV, block + 1),) + score
            yield phase, score
            yield 0, ((SDPAOperation.UPDATE, block),)
            yield phase, ((SDPAOperation.ACCUMULATE, block),)
            if self.maximum == 1 and block + 2 < self.block_count:
                yield block % 2, ((SDPAOperation.LOAD_KV, block + 2),)
        yield 1, ((SDPAOperation.FINALIZE, 0),)
        yield 0, ((SDPAOperation.STORE, 0),)


class SDPAProgram:
    """One query-block program with arithmetic Q/head calls and KV repetition.

    Q and scores persist in LD STATE; the online softmax/output accumulator
    persists in ST STATE. K/V/mask use two streaming slots. Geometry and
    integer loop bounds are the complete stored body, including causal tails.
    """

    kernel_type = MeshKernelType.SDPA

    def __init__(self, inputs, output, q_chunk, kv_chunk, causal, head_group_size, softmax_ops, maximum):
        self.inputs = tuple(inputs)
        self.output = output
        self.q_chunk = q_chunk
        self.kv_chunk = kv_chunk
        self.causal = causal
        self.head_group_size = head_group_size
        self.softmax_ops = softmax_ops
        self.maximum = maximum
        q = inputs[0]
        self.ordered_grid = (q.shape[0], math.ceil(q.shape[2] / q_chunk), q.shape[1])

    def query(self, ordinal):
        batch, query, head = _coord(ordinal, self.ordered_grid)
        start = query * self.q_chunk
        return batch, head, start, min(start + self.q_chunk, self.inputs[0].shape[2])

    def block_count(self, ordinal):
        q, k = self.inputs[:2]
        end = self.query(ordinal)[3]
        stop = k.shape[2] - q.shape[2] + end if self.causal else k.shape[2]
        return math.ceil(stop / self.kv_chunk)

    def query_tiles(self, ordinal):
        batch, head, start, end = self.query(ordinal)
        q = self.inputs[0]
        return tuple((batch, head, row, dim) for row in range(start // q.tile_shape[2], (end - 1) // q.tile_shape[2] + 1)
                     for dim in range(q.grid[3]))

    def kv_tiles(self, ordinal, block):
        """Retain logical Q/K/V transfers; only repeated mask refs are folded."""
        batch, head, q_start, q_end = self.query(ordinal)
        q, k = self.inputs[:2]
        start = block * self.kv_chunk
        end = min(start + self.kv_chunk, k.shape[2])
        rows = range(start // k.tile_shape[2], (end - 1) // k.tile_shape[2] + 1)
        refs = [(tensor_id, (batch, head // self.head_group_size, row, dim))
                for tensor_id, tensor in ((1, k), (2, self.inputs[2]))
                for row in rows for dim in range(tensor.grid[3])]
        if len(self.inputs) == 4:
            mask = self.inputs[3]
            query_rows = range(q_start // q.tile_shape[2], (q_end - 1) // q.tile_shape[2] + 1)
            masks = dict.fromkeys(tuple(0 if size == 1 else value for size, value in zip(mask.grid,
                (batch, head, row, column)[-len(mask.grid):])) for row, column in product(query_rows, rows))
            refs.extend((3, coord) for coord in masks)
        return refs

    def valid_pairs(self, ordinal, block):
        """Count clipped causal triangles in constant time, without a row loop."""
        _, _, q_start, q_end = self.query(ordinal)
        q, k = self.inputs[:2]
        start = block * self.kv_chunk
        end = min(start + self.kv_chunk, k.shape[2])
        if not self.causal:
            return (q_end - q_start) * (end - start)
        low = k.shape[2] - q.shape[2] + q_start + 1 - start
        high = k.shape[2] - q.shape[2] + q_end - start
        width = end - start
        first, last = max(1, low), min(width, high)
        triangle = (first + last) * (last - first + 1) // 2 if first <= last else 0
        return triangle + max(0, high - max(width, low - 1)) * width

    def estimate_traffic(self, start, count):
        """Sum Q and the causal KV prefix in O(inputs + rank), not O(KV blocks)."""
        batch, head, begin, end = self.query(start)
        q, k = self.inputs[:2]
        q_first = begin // q.tile_shape[2]
        q_tiles = (end + q.tile_shape[2] - 1) // q.tile_shape[2] - q_first
        q_box = (batch, head, q_first, 0), (1, 1, q_tiles, q.grid[3])
        records = [_traffic_record(0, q, q_box)]
        blocks = self.block_count(start)
        kv_end = min(k.shape[2], blocks * self.kv_chunk)
        kv_tiles = (kv_end + k.tile_shape[2] - 1) // k.tile_shape[2]
        for index in (1, 2):
            tensor = self.inputs[index]
            box = (batch, head // self.head_group_size, 0, 0), (1, 1, kv_tiles, tensor.grid[3])
            records.append(_traffic_record(index, tensor, box))
        if len(self.inputs) == 4:
            mask = self.inputs[3]
            base, sizes = (batch, head, q_first, 0), (1, 1, q_tiles, kv_tiles)
            low = tuple(0 if size == 1 else value for size, value in zip(mask.grid, base[-len(mask.grid):]))
            extent = tuple(1 if size == 1 else value for size, value in zip(mask.grid, sizes[-len(mask.grid):]))
            repeat = blocks if mask.grid[-1] == 1 else 1
            records.append(_traffic_record(3, mask, (low, extent), repeat=repeat, approximate=repeat > 1))
        records.append(_traffic_record(len(self.inputs), self.output, q_box, write=True))
        return tuple(record for record in records if record.transfer_bytes > 0)

    def metadata(self, start, count):
        return _group_access_metadata(self, start, count)

    def materialize(self, start, count):
        return _resolve_sdpa_group(self, start, count, True)


def _resolve_sdpa_group(program, start, count, concrete):
    """Resolve one invocation; metadata never constructs executable objects."""
    batch, head, q_start, q_end = program.query(start)
    q, k = program.inputs[:2]
    q_rows = q_end - q_start
    q_coords = program.query_tiles(start)
    q_bytes = len(q_coords) * q.tile_bytes
    output = program.output
    state_bytes = q_rows * (4 * q.grid[3] * q.tile_shape[3] + 8)
    score_bytes = max(1, q_rows * min(program.kv_chunk, k.shape[2]) * 4)
    # Buffer specs are (region, scope, slot, byte offset, byte size).
    q_buffers = tuple((BufferRegion.LD, BufferScope.STATE, 0, index * q.tile_bytes, q.tile_bytes)
                      for index in range(len(q_coords)))
    score_buffer = (BufferRegion.LD, BufferScope.STATE, 0, q_bytes, score_bytes)
    state_buffer = (BufferRegion.ST, BufferScope.STATE, 0, 0, state_bytes)
    output_buffers = tuple((BufferRegion.ST, BufferScope.STREAM, 0, index * output.tile_bytes, output.tile_bytes)
                           for index in range(len(q_coords)))
    packets, points, lifetimes, chunks = {}, {}, {}, []
    buffer_refs = {}
    stats = dict(n_ops=0, macs=0, read_bytes=0, write_bytes=0)
    recipe = SDPAChunks(program.block_count(start), program.maximum)

    for chunk_index, (phase, roles) in enumerate(recipe):
        commands = []
        for role, block in roles:
            transfers, local, diagnostics, n_ops = (), (), {}, 0
            kind = CommandKind.EX
            if role in (SDPAOperation.LOAD_KV, SDPAOperation.SCORE, SDPAOperation.ACCUMULATE):
                if block not in packets:
                    offset, packed = 0, []
                    for tensor_id, coord in program.kv_tiles(start, block):
                        size = program.inputs[tensor_id].tile_bytes
                        packed.append((tensor_id, coord, (BufferRegion.LD, BufferScope.STREAM, block % 2, offset, size)))
                        offset += size
                    packets[block] = tuple(packed)
                packet = packets[block]
            if role == SDPAOperation.LOAD_Q:
                kind = CommandKind.LD
                transfers = tuple((0, coord, buffer) for coord, buffer in zip(q_coords, q_buffers))
            elif role == SDPAOperation.INITIALIZE:
                local = ((state_buffer, BufferAccess.WRITE),)
                n_ops = 2 * q_rows
            elif role == SDPAOperation.LOAD_KV:
                kind, transfers = CommandKind.LD, packet
            elif role == SDPAOperation.SCORE:
                local = tuple((buffer, BufferAccess.READ) for buffer in q_buffers)
                local += tuple((buffer, BufferAccess.READ) for _, _, buffer in packet)
                local += ((score_buffer, BufferAccess.WRITE),)
                pairs = program.valid_pairs(start, block)
                macs = pairs * q.shape[3]
                n_ops, diagnostics = 2 * macs, {"macs": macs, "valid_pairs": pairs}
            elif role == SDPAOperation.UPDATE:
                local = ((score_buffer, BufferAccess.READ_WRITE), (state_buffer, BufferAccess.READ_WRITE))
                n_ops = program.valid_pairs(start, block) * program.softmax_ops
            elif role == SDPAOperation.ACCUMULATE:
                local = tuple((buffer, BufferAccess.READ) for _, _, buffer in packet)
                local += ((score_buffer, BufferAccess.READ), (state_buffer, BufferAccess.READ_WRITE))
                macs = program.valid_pairs(start, block) * q.shape[3]
                n_ops, diagnostics = 2 * macs, {"macs": macs}
                del packets[block]
            elif role == SDPAOperation.FINALIZE:
                local = ((state_buffer, BufferAccess.READ),)
                local += tuple((buffer, BufferAccess.WRITE) for buffer in output_buffers)
                n_ops = q_rows * q.shape[3]
            else:
                kind = CommandKind.ST
                transfers = tuple((len(program.inputs), coord, buffer) for coord, buffer in zip(q_coords, output_buffers))

            stats["n_ops"] += n_ops
            stats["macs"] += diagnostics.get("macs", 0)
            for tensor_id, coord, buffer in transfers:
                stats["read_bytes" if kind == CommandKind.LD else "write_bytes"] += buffer[4]
                if kind == CommandKind.LD:
                    points.setdefault(tensor_id, set()).add(program.inputs[tensor_id].storage_coord(coord))
            refs = (buffer for _, _, buffer in transfers) if transfers else (buffer for buffer, _ in local)
            for region, scope, slot, _, _ in refs:
                key = region, scope, slot
                lifetimes[key] = lifetimes.get(key, (chunk_index, chunk_index))[0], chunk_index
            if concrete:
                transfer_operands, buffer_operands = [], []
                for tensor_id, coord, spec in transfers:
                    region, scope, slot, offset, size = spec
                    ref = buffer_refs.get(spec)
                    if ref is None:
                        ref = buffer_refs[spec] = BufferRef(region, offset, size, slot=slot, scope=scope)
                    tensor = program.inputs[tensor_id] if kind == CommandKind.LD else output
                    transfer_operands.append(TransferOperand(TileRef(tensor_id, tensor.flat_index(coord)), ref))
                for spec, access in local:
                    ref = buffer_refs.get(spec)
                    if ref is None:
                        region, scope, slot, offset, size = spec
                        ref = buffer_refs[spec] = BufferRef(region, offset, size, slot=slot, scope=scope)
                    buffer_operands.append(BufferOperand(ref, access))
                command = CompiledCommand(kind, transfer_operands=transfer_operands, buffer_operands=buffer_operands, n_ops=n_ops)
                command._test_params = diagnostics
                commands.append(command)
        if concrete:
            chunks.append(CompiledCommandChunk(phase, tuple(commands)))

    regions = {}
    for tensor_id, coords in points.items():
        low = tuple(min(values) for values in zip(*coords))
        extent = tuple(max(values) - first + 1 for values, first in zip(zip(*coords), low))
        regions[tensor_id] = low, extent, len(coords) != math.prod(extent)
    metadata = GroupMetadata(start, count, regions, lifetimes, stats, (batch, head), len(recipe))
    return CompiledCommandGroup(chunks, metadata) if concrete else metadata


def _validate_sdpa_aliases(program):
    """Check unusual shared/view outputs without expanding Commands or Chunks."""
    output = program.output
    shared = any(tensor.storage_index == output.storage_index for tensor in program.inputs)
    if not shared and output.parent is None:
        return
    readers, writers = {}, {}
    for ordinal in range(math.prod(program.ordered_grid)):
        if shared:
            query = ((0, coord) for coord in program.query_tiles(ordinal))
            kv = (ref for block in range(program.block_count(ordinal)) for ref in program.kv_tiles(ordinal, block))
            for tensor_id, coord in chain(query, kv):
                tensor = program.inputs[tensor_id]
                if tensor.storage_index == output.storage_index:
                    readers.setdefault(tensor.storage_coord(coord), set()).add(ordinal)
        for coord in program.query_tiles(ordinal):
            root = output.storage_coord(coord)
            if root in writers and writers[root] != ordinal:
                raise ValueError("Cross-group tensor aliases require a separate output allocation.")
            writers[root] = ordinal
    if any(any(reader != owner for reader in readers.get(coord, ())) for coord, owner in writers.items()):
        raise ValueError("Cross-group tensor aliases require a separate output allocation.")


def compile_sdpa_plan(kernel_desc, target, *, max_commands_per_chunk=8):
    """Compile a shared FlashAttention body and one arithmetic invocation range."""
    if kernel_desc.kernel_type != MeshKernelType.SDPA:
        raise ValueError("Kernel descriptor must be of type SDPA.")
    if isinstance(max_commands_per_chunk, bool) or not isinstance(max_commands_per_chunk, Integral) or max_commands_per_chunk < 1:
        raise ValueError("max_commands_per_chunk must be a positive integer.")

    # STEP 1: Select the same Q/KV blocks using padded dimensions and mask bytes.
    q, k = kernel_desc.input_tensors[:2]
    mask = kernel_desc.input_tensors[3] if len(kernel_desc.input_tensors) == 4 else None
    q_chunk, kv_chunk = kernel_desc.get_required_kwargs("q_chunk_size", "kv_chunk_size")
    padded_dim = q.tile_grid_shape[3] * q.tile_shape[3]
    while True:
        ld_size = (q_chunk + 2 * kv_chunk) * padded_dim * q.dtype.itemsize
        ld_size += q_chunk * kv_chunk * (4 + (mask.dtype.itemsize if mask is not None else 0))
        st_size = q_chunk * (4 * padded_dim + 8)
        if ld_size <= target.ld_slot_size and st_size <= target.st_slot_size:
            break
        if kv_chunk > k.tile_shape[2] and (kv_chunk >= q_chunk or q_chunk == q.tile_shape[2]):
            kv_chunk -= k.tile_shape[2]
        elif q_chunk > q.tile_shape[2]:
            q_chunk -= q.tile_shape[2]
        elif kv_chunk > k.tile_shape[2]:
            kv_chunk -= k.tile_shape[2]
        else:
            raise ValueError("The smallest SDPA Q/K/V tiles do not fit the LD/ST buffer slots.")

    # STEP 2: Snapshot one body; query position determines the causal KV prefix.
    roots = {}
    inputs = tuple(_snapshot_tensor(tensor, roots) for tensor in kernel_desc.input_tensors)
    output = _snapshot_tensor(kernel_desc.output_tensors[0], roots)
    causal, head_group_size, softmax_ops = kernel_desc.get_required_kwargs("is_causal", "head_group_size", "softmax_ops_per_score")
    program = SDPAProgram(inputs, output, q_chunk, kv_chunk, causal, head_group_size, softmax_ops, max_commands_per_chunk)
    launches = (GroupRange(0, 1, math.prod(program.ordered_grid)),)

    # STEP 3: Size the maximum actual STREAM/STATE spans without enumerating calls.
    q_rows, kv_rows = min(q_chunk, q.shape[2]), min(kv_chunk, k.shape[2])
    q_tiles = math.ceil(q_rows / q.tile_shape[2])
    kv_tiles = math.ceil(kv_rows / k.tile_shape[2])
    ld_used = sum(kv_tiles * tensor.grid[3] * tensor.tile_bytes for tensor in inputs[1:3])
    if mask is not None:
        mask_tiles = kv_tiles if inputs[3].grid[-1] != 1 else 1
        if len(inputs[3].grid) >= 2 and inputs[3].grid[-2] != 1:
            mask_tiles *= q_tiles
        ld_used += mask_tiles * inputs[3].tile_bytes
    st_used = q_tiles * output.grid[3] * output.tile_bytes
    state_sizes = {BufferRegion.LD: q_tiles * inputs[0].grid[3] * inputs[0].tile_bytes + max(1, q_rows * kv_rows * 4),
                   BufferRegion.ST: q_rows * (4 * padded_dim + 8)}
    plan = CompiledKernelPlan((program,), launches, target, max_commands_per_chunk, ld_used, st_used,
                              "query_blocks", state_sizes=state_sizes)

    # STEP 4: Preserve head-level mapping limits and independent output ownership.
    plan.max_cores_per_head = kernel_desc.get_required_kwargs("max_cores_per_head")
    plan.work_grid = q.shape[0] * q.shape[1], min(program.ordered_grid[1], plan.max_cores_per_head)
    plan._test_params = {"q_chunk_size": q_chunk, "kv_chunk_size": kv_chunk}
    _validate_sdpa_aliases(program)
    return plan


@dataclass(frozen=True)
class CopyPacketRun:
    """Equal-sized tile items, each split into byte packets by a fixed quantum.

    metadata_index >= 0 identifies a metadata tensor; -1 selects the payload
    address rule. Payload offsets wrap inside the selected tile, whereas
    metadata offsets advance inside the tile without wrapping.
    """

    item_start: int
    item_count: int
    read_bytes: int
    write_bytes: int
    quantum: int
    metadata_index: int = -1

    @property
    def packets_per_item(self):
        return max(1, math.ceil(max(self.read_bytes, self.write_bytes) / self.quantum))

    @property
    def packet_count(self):
        return self.item_count * self.packets_per_item


class StaticCopyProgram:
    """Constant padding with one independent output tile per lazy Group call.

    Only tensor geometry and a bounded transfer size are retained. Contiguous
    inner-axis spans are generated during binding, never stored per pixel.
    """

    kernel_type = MeshKernelType.MEMCOPY
    state_size = 0

    def __init__(self, inputs, output, padding, value, quantum):
        self.inputs = tuple(inputs)
        self.output = output
        self.operation = "pad"
        self.padding = tuple(padding)
        self.value = value
        self.quantum = quantum
        self.element_bytes = output.tile_bytes // math.prod(output.tile_shape)

    def output_coord(self, ordinal):
        return _coord(ordinal, self.output.grid)

    def source_region(self, start, count):
        """Project an output tile box to source geometry in O(tensor rank)."""
        low, extent = _traffic_span(self.output.grid, start, count)
        first, sizes, elements, output_elements = [], [], 1, 1
        source = self.inputs[0]
        for axis, (index, length) in enumerate(zip(low, extent)):
            begin = index * self.output.tile_shape[axis]
            end = min(self.output.shape[axis], (index + length) * self.output.tile_shape[axis])
            output_elements *= end - begin
            source_begin = min(source.shape[axis], max(0, begin - self.padding[axis][0]))
            source_end = min(source.shape[axis], max(0, end - self.padding[axis][0]))
            elements *= source_end - source_begin
            tile = source.tile_shape[axis]
            first.append(source_begin // tile)
            sizes.append((source_end + tile - 1) // tile - first[-1] if source_end > source_begin else 0)
        return (tuple(first), tuple(sizes)), elements * self.element_bytes, output_elements * self.element_bytes

    def estimate_traffic(self, start, count):
        """Estimate valid read/full logical write volumes without walking spans."""
        region, reads, writes = self.source_region(start, count)
        records = []
        if reads:
            records.append(TensorTrafficEstimate(0, BufferAccess.READ, reads, reads, region, self.inputs[0].parent is not None))
        records.append(TensorTrafficEstimate(1, BufferAccess.WRITE, writes, writes,
                                           _traffic_span(self.output.grid, start, count), False))
        return tuple(records)

    def iter_spans(self, ordinal):
        """Yield (source tile or None, source offset, output offset, byte count)."""
        source, output = self.inputs[0], self.output
        tile_coord = self.output_coord(ordinal)
        begin = tuple(index * tile for index, tile in zip(tile_coord, output.tile_shape))
        stop = tuple(min(size, start + tile) for size, start, tile in zip(output.shape, begin, output.tile_shape))
        for prefix in product(*(range(start, end) for start, end in zip(begin[:-1], stop[:-1]))):
            outer = tuple(index - pair[0] for index, pair in zip(prefix, self.padding[:-1]))
            outer_valid = all(0 <= index < size for index, size in zip(outer, source.shape[:-1]))
            column = begin[-1]
            while column < stop[-1]:
                source_column = column - self.padding[-1][0]
                valid = outer_valid and 0 <= source_column < source.shape[-1]
                end = min(stop[-1], column + self.quantum // self.element_bytes)
                source_flat, source_offset = None, 0
                if valid:
                    source_coord = outer + (source_column,)
                    source_tile = tuple(index // tile for index, tile in zip(source_coord, source.tile_shape))
                    source_flat = source.flat_index(source_tile)
                    end = min(end, column + source.tile_shape[-1] - source_column % source.tile_shape[-1], self.padding[-1][0] + source.shape[-1])
                    source_offset = self.source_offset(source_coord)
                    # A permuted/broadcast inner axis need not be contiguous in storage.
                    if end > column + 1 and self.source_offset(outer + (source_column + 1,)) != source_offset + 1:
                        end = column + 1
                elif outer_valid and source_column < 0:
                    end = min(end, self.padding[-1][0])
                output_offset = 0
                for index, start, tile in zip(prefix + (column,), begin, output.tile_shape):
                    output_offset = output_offset * tile + index - start
                yield source_flat, source_offset * self.element_bytes, output_offset * self.element_bytes, (end - column) * self.element_bytes
                column = end

    def source_offset(self, coord, tensor_id=0):
        """Resolve local byte order through tile-preserving view transforms."""
        tensor = self.inputs[tensor_id]
        local = tuple(index % tile for index, tile in zip(coord, tensor.tile_shape))
        while tensor.parent is not None:
            parent = tensor.parent
            if tensor.view_kind == "permute":
                reordered = [0] * len(local)
                for axis, parent_axis in enumerate(tensor.view_params[0]):
                    reordered[parent_axis] = local[axis]
                local = tuple(reordered)
            elif tensor.view_kind == "reshape":
                flat = 0
                for index, tile in zip(local, tensor.tile_shape):
                    flat = flat * tile + index
                local = _coord(flat, parent.tile_shape)
            elif tensor.view_kind == "expand":
                local = tuple(0 if size == 1 else index for index, size in zip(local[-len(parent.shape):], parent.shape))
            # Aligned slices preserve the parent tile's byte order.
            tensor = parent
        flat = 0
        for index, tile in zip(local, tensor.tile_shape):
            flat = flat * tile + index
        return flat

    def metadata(self, start, count):
        return _group_access_metadata(self, start, count)

    def _execution_metadata(self, start, count, *, chunk_count):
        """Return compact locality and conservative slot lifetimes."""
        region, reads, writes = self.source_region(start, count)
        # Each logical row may split at source boundaries and at quantum limits.
        chunks = chunk_count
        lifetimes = {(BufferRegion.LD, BufferScope.STREAM, 0): (0, chunks - 2),
                     (BufferRegion.ST, BufferScope.STREAM, 0): (1, chunks - 1)}
        return GroupMetadata(start, count, {0: (*region, False)} if reads else {}, lifetimes,
                             dict(n_ops=0, macs=0, read_bytes=reads, write_bytes=writes), chunk_count=chunks)

    def materialize(self, start, count):
        """Lower bounded segments; no buffer reuse occurs before its consumer."""
        chunks = []
        for ordinal in range(start, start + count):
            for source_flat, source_offset, output_offset, size in self.iter_spans(ordinal):
                st_buffer = BufferRef(BufferRegion.ST, 0, size)
                operands = (BufferOperand(st_buffer, BufferAccess.WRITE),)
                if source_flat is not None:
                    ld_buffer = BufferRef(BufferRegion.LD, 0, size)
                    load = TransferOperand(TileRef(0, source_flat), ld_buffer, source_offset)
                    chunks.append(CompiledCommandChunk(0, (CompiledCommand(CommandKind.LD, transfer_operands=(load,)),)))
                    operands = (BufferOperand(ld_buffer, BufferAccess.READ),) + operands
                else:
                    chunks.append(CompiledCommandChunk(0, ()))
                # Fill is a local constant write, with no dummy tensor/DRAM read.
                # Like ordinary copies, numeric payload evaluation is outside this timing simulator.
                chunks.append(CompiledCommandChunk(1, (CompiledCommand(CommandKind.EX, buffer_operands=operands),)))
                store = TransferOperand(TileRef(1, ordinal), st_buffer, output_offset)
                chunks.append(CompiledCommandChunk(0, (CompiledCommand(CommandKind.ST, transfer_operands=(store,)),)))
        return CompiledCommandGroup(chunks, self._execution_metadata(start, count, chunk_count=len(chunks)))


class ReindexProgram(StaticCopyProgram):
    """Compact static sampling and logical copy rules with tile reuse.

    One output tile is an independent Group. Its source tiles are packed once,
    split into LD packets, and accumulated into a private output tile. No
    per-sample recipe is retained in the compiled descriptor.
    """

    def __init__(self, inputs, output, operation, capacity, coordinate_mode=None, axis=None, offsets=None, maximum=8, dims=None, window=None, horizontal=None, head_dim=None):
        self.inputs = tuple(inputs)
        self.output = output
        self.operation = operation
        self.capacity = capacity
        self.coordinate_mode = coordinate_mode
        self.axis = axis
        self.offsets = offsets
        self.maximum = maximum
        self.dims = dims
        self.window, self.horizontal, self.head_dim = window, horizontal, head_dim
        self.state_size = output.tile_bytes

    @property
    def irregular_region(self):
        return (self.operation in ("space_to_depth", "logical_reshape", "stripe_pack", "stripe_unpack") or
                any(t.parent is not None for t in self.inputs) or
                self.operation in ("nearest_resize", "bilinear_resize") and
                any(self.inputs[0].shape[a] > self.output.shape[a] for a in (1, 2)))

    def coordinate(self, value, axis):
        """Map an output axis into the clamped source coordinate system."""
        source, output = self.inputs[0].shape[axis], self.output.shape[axis]
        if self.coordinate_mode == "align_corners":
            position = value * (source - 1) / (output - 1) if output > 1 else 0.0
        elif self.coordinate_mode == "half_pixel":
            position = (value + 0.5) * source / output - 0.5
        else:
            position = value * source / output
        return min(source - 1, max(0.0, position))

    def samples(self, coord):
        """Yield source tensor/element coordinates and interpolation weights."""
        if self.operation == "concatenate":
            index = coord[self.axis]
            for tensor_id, tensor in enumerate(self.inputs):
                if index < tensor.shape[self.axis]:
                    yield tensor_id, coord[:self.axis] + (index,) + coord[self.axis + 1:], 1.0
                    return
                index -= tensor.shape[self.axis]
        elif self.operation == "stripe_pack":
            stripe_batch, head, token, dim = coord
            tensor = self.inputs[0]
            stripes = tensor.shape[1 if self.horizontal else 2] // self.window
            batch, stripe = divmod(stripe_batch, stripes)
            if self.horizontal:
                row, column = stripe * self.window + token // tensor.shape[2], token % tensor.shape[2]
            else:
                row, column = token % tensor.shape[1], stripe * self.window + token // tensor.shape[1]
            yield 0, (batch, row, column, head * self.head_dim + dim), 1.0
        elif self.operation == "stripe_unpack":
            batch, row, column, channel = coord
            stripes = self.output.shape[1 if self.horizontal else 2] // self.window
            stripe = (row if self.horizontal else column) // self.window
            token = (row % self.window) * self.output.shape[2] + column if self.horizontal else (column % self.window) * self.output.shape[1] + row
            yield 0, (batch * stripes + stripe, channel // self.head_dim, token, channel % self.head_dim), 1.0
        elif self.operation == "permute":
            source = [0] * len(coord)
            for axis, parent_axis in enumerate(self.dims):
                source[parent_axis] = coord[axis]
            yield 0, tuple(source), 1.0
        elif self.operation == "slice":
            yield 0, tuple(a + b for a, b in zip(coord, self.offsets)), 1.0
        elif self.operation == "logical_reshape":
            flat = 0
            for index, size in zip(coord, self.output.shape):
                flat = flat * size + index
            yield 0, _coord(flat, self.inputs[0].shape), 1.0
        elif self.operation == "space_to_depth":
            batch, row, column, channel = coord
            parity, channel = divmod(channel, self.inputs[0].shape[-1])
            yield 0, (batch, 2 * row + parity % 2, 2 * column + parity // 2, channel), 1.0
        elif self.operation == "nearest_resize":
            batch, row, column, channel = coord
            source = self.inputs[0]
            yield 0, (batch, row * source.shape[1] // self.output.shape[1], column * source.shape[2] // self.output.shape[2], channel), 1.0
        else:
            batch, row, column, channel = coord
            y, x = self.coordinate(row, 1), self.coordinate(column, 2)
            y0, x0 = math.floor(y), math.floor(x)
            y1, x1 = min(y0 + 1, self.inputs[0].shape[1] - 1), min(x0 + 1, self.inputs[0].shape[2] - 1)
            wy, wx = y - y0, x - x0
            for yy, xx, weight in ((y0, x0, (1 - wy) * (1 - wx)), (y0, x1, (1 - wy) * wx), (y1, x0, wy * (1 - wx)), (y1, x1, wy * wx)):
                yield 0, (batch, yy, xx, channel), weight

    def output_elements(self, ordinal):
        """Enumerate only the valid elements of one output storage tile."""
        tile = self.output_coord(ordinal)
        begin = tuple(index * size for index, size in zip(tile, self.output.tile_shape))
        stop = tuple(min(size, first + step) for size, first, step in zip(self.output.shape, begin, self.output.tile_shape))
        yield from product(*(range(first, last) for first, last in zip(begin, stop)))

    def input_regions(self, start, count):
        """Conservative source tile boxes using O(rank + input count) geometry."""
        low, extent = _traffic_span(self.output.grid, start, count)
        begin = tuple(index * tile for index, tile in zip(low, self.output.tile_shape))
        end = tuple(min(size, (index + length) * tile) for size, index, length, tile in zip(self.output.shape, low, extent, self.output.tile_shape))
        boxes = {}
        if self.operation == "concatenate":
            offset = 0
            for tensor_id, tensor in enumerate(self.inputs):
                first, last = list(begin), list(end)
                first[self.axis] = max(0, begin[self.axis] - offset)
                last[self.axis] = min(tensor.shape[self.axis], end[self.axis] - offset)
                if first[self.axis] < last[self.axis]:
                    boxes[tensor_id] = first, last
                offset += tensor.shape[self.axis]
        elif self.operation == "stripe_pack":
            tensor = self.inputs[0]
            stripes = tensor.shape[1 if self.horizontal else 2] // self.window
            batch, stripe = divmod(begin[0], stripes)
            orthogonal = tensor.shape[2 if self.horizontal else 1]
            start_row, start_col = divmod(begin[2], orthogonal)
            last_row, last_col = divmod(end[2] - 1, orthogonal)
            along = (stripe * self.window + start_row, stripe * self.window + last_row + 1)
            across = (start_col, last_col + 1) if start_row == last_row else (0, orthogonal)
            rows, columns = (along, across) if self.horizontal else (across, along)
            c0 = begin[1] * self.head_dim + begin[3]
            c1 = (end[1] - 1) * self.head_dim + end[3]
            boxes[0] = (batch, rows[0], columns[0], c0), (batch + 1, rows[1], columns[1], c1)
        elif self.operation == "stripe_unpack":
            axis, orthogonal = (1, 2) if self.horizontal else (2, 1)
            stripes = self.output.shape[axis] // self.window
            first_stripe, last_stripe = begin[axis] // self.window, (end[axis] - 1) // self.window
            b0 = begin[0] * stripes + first_stripe
            b1 = (end[0] - 1) * stripes + last_stripe + 1
            if first_stripe == last_stripe:
                t0 = (begin[axis] % self.window) * self.output.shape[orthogonal] + begin[orthogonal]
                t1 = ((end[axis] - 1) % self.window) * self.output.shape[orthogonal] + end[orthogonal]
            else:
                t0, t1 = 0, self.inputs[0].shape[2]
            h0, h1 = begin[3] // self.head_dim, (end[3] - 1) // self.head_dim + 1
            d0, d1 = (begin[3] % self.head_dim, (end[3] - 1) % self.head_dim + 1) if h1 == h0 + 1 else (0, self.head_dim)
            boxes[0] = (b0, h0, t0, d0), (b1, h1, t1, d1)
        elif self.operation == "permute":
            first, last = [0] * len(begin), [0] * len(end)
            for axis, parent_axis in enumerate(self.dims):
                first[parent_axis], last[parent_axis] = begin[axis], end[axis]
            boxes[0] = first, last
        elif self.operation == "slice":
            boxes[0] = tuple(a + b for a, b in zip(begin, self.offsets)), tuple(a + b for a, b in zip(end, self.offsets))
        elif self.operation == "logical_reshape":
            first = last = 0
            preserve_channels = self.output.shape[-1] == self.inputs[0].shape[-1]
            axes = len(self.output.shape) - int(preserve_channels)
            for a, b, size in zip(begin[:axes], end[:axes], self.output.shape[:axes]):
                first, last = first * size + a, last * size + b - 1
            source_shape = self.inputs[0].shape[:-1] if preserve_channels else self.inputs[0].shape
            origin, sizes = _traffic_span(source_shape, first, last - first + 1)
            if preserve_channels:
                origin, sizes = origin + (begin[-1],), sizes + (end[-1] - begin[-1],)
            boxes[0] = origin, tuple(a + b for a, b in zip(origin, sizes))
        elif self.operation == "space_to_depth":
            channels = self.inputs[0].shape[-1]
            # At most four parity slices; include holes conservatively in one box.
            pieces = []
            for parity in range(4):
                c0, c1 = max(0, begin[3] - parity * channels), min(channels, end[3] - parity * channels)
                if c0 < c1:
                    pieces.append(((begin[0], 2 * begin[1] + parity % 2, 2 * begin[2] + parity // 2, c0),
                                   (end[0], 2 * (end[1] - 1) + parity % 2 + 1, 2 * (end[2] - 1) + parity // 2 + 1, c1)))
            boxes[0] = tuple(min(p[0][a] for p in pieces) for a in range(4)), tuple(max(p[1][a] for p in pieces) for a in range(4))
        else:
            first, last = list(begin), list(end)
            for axis in (1, 2):
                if self.operation == "nearest_resize":
                    first[axis] = begin[axis] * self.inputs[0].shape[axis] // self.output.shape[axis]
                    last[axis] = (end[axis] - 1) * self.inputs[0].shape[axis] // self.output.shape[axis] + 1
                else:
                    first[axis] = math.floor(self.coordinate(begin[axis], axis))
                    last[axis] = min(self.inputs[0].shape[axis], math.floor(self.coordinate(end[axis] - 1, axis)) + 2)
            boxes[0] = first, last
        regions = {}
        for tensor_id, (first, last) in boxes.items():
            tile = self.inputs[tensor_id].tile_shape
            origin = tuple(a // t for a, t in zip(first, tile))
            sizes = tuple((b + t - 1) // t - a for b, t, a in zip(last, tile, origin))
            regions[tensor_id] = origin, sizes
        return regions

    def estimate_traffic(self, start, count):
        records = [_traffic_record(index, self.inputs[index], region, approximate=True)
                   for index, region in self.input_regions(start, count).items()]
        records.append(_traffic_record(len(self.inputs), self.output, _traffic_span(self.output.grid, start, count), tiles=count, write=True))
        return tuple(records)

    def work(self, start, count):
        if self.operation != "bilinear_resize":
            return 0
        low, extent = _traffic_span(self.output.grid, start, count)
        sizes = tuple(min(size, (index + length) * tile) - index * tile for size, index, length, tile in zip(self.output.shape, low, extent, self.output.tile_shape))
        # Four multiplies/three additions per element; twelve coordinate ops per pixel/channel tile.
        return 7 * math.prod(sizes) + 12 * math.prod(sizes[:-1])

    def packets(self, ordinal):
        """Pack each required source tile once, even across multiple LD packets."""
        tiles = {}
        tile_coord = self.output_coord(ordinal)
        begin = tuple(a * t for a, t in zip(tile_coord, self.output.tile_shape))
        end = tuple(min(size, a + t) for size, a, t in zip(self.output.shape, begin, self.output.tile_shape))
        accesses = []
        if self.operation in ("concatenate", "slice", "permute"):
            # An intersected rectangle touches every tile in its input box.
            for tensor_id, (low, extent) in self.input_regions(ordinal, 1).items():
                accesses.extend((tensor_id, coord, 0) for coord in product(*(range(a, a + n) for a, n in zip(low, extent))))
        elif self.operation == "logical_reshape" and self.output.shape[-1] == self.inputs[0].shape[-1]:
            tensor = self.inputs[0]
            for prefix in product(*(range(a, b) for a, b in zip(begin[:-1], end[:-1]))):
                flat = 0
                for a, size in zip(prefix, self.output.shape[:-1]):
                    flat = flat * size + a
                source_prefix = _coord(flat, tensor.shape[:-1])
                base = tuple(a // t for a, t in zip(source_prefix, tensor.tile_shape[:-1]))
                accesses.extend((0, base + (c,), 0) for c in range(begin[-1] // tensor.tile_shape[-1], (end[-1] - 1) // tensor.tile_shape[-1] + 1))
        elif self.operation in ("nearest_resize", "bilinear_resize", "space_to_depth"):
            tensor = self.inputs[0]
            bands = [(begin[-1], end[-1])]
            if self.operation == "space_to_depth":
                channels = tensor.shape[-1]
                bands = [(max(begin[-1], p * channels), min(end[-1], (p + 1) * channels)) for p in range(4) if max(begin[-1], p * channels) < min(end[-1], (p + 1) * channels)]
            for prefix in product(*(range(a, b) for a, b in zip(begin[:-1], end[:-1]))):
                for first, last in bands:
                    for sample_id, (_, source_coord, _) in enumerate(self.samples(prefix + (first,))):
                        base = tuple(a // t for a, t in zip(source_coord[:-1], tensor.tile_shape[:-1]))
                        c0 = source_coord[-1]
                        c1 = c0 + last - first
                        for c in range(c0 // tensor.tile_shape[-1], (c1 - 1) // tensor.tile_shape[-1] + 1):
                            operations = 0
                            if self.operation == "bilinear_resize":
                                width = min(c1, (c + 1) * tensor.tile_shape[-1]) - max(c0, c * tensor.tile_shape[-1])
                                operations = width * (1 + int(sample_id > 0)) + (12 if sample_id == 0 and c == c0 // tensor.tile_shape[-1] else 0)
                            accesses.append((0, base + (c,), operations))
        else:
            for coord in self.output_elements(ordinal):
                for tensor_id, source_coord, _ in self.samples(coord):
                    tensor = self.inputs[tensor_id]
                    accesses.append((tensor_id, tuple(a // t for a, t in zip(source_coord, tensor.tile_shape)), 0))
        for tensor_id, coord, operations in accesses:
            tensor = self.inputs[tensor_id]
            identity = tensor.storage_index, tensor.storage_coord(coord)
            if identity not in tiles:
                tiles[identity] = [tensor_id, tensor.flat_index(coord), tensor.tile_bytes, 0]
            tiles[identity][3] += operations
        packet, used, work = [], 0, 0
        for tensor_id, flat, size, operations in tiles.values():
            if packet and used + size > self.capacity:
                yield tuple(packet), used, work
                packet, used, work = [], 0, 0
            packet.append((tensor_id, flat, used, size))
            used += size
            work += operations
        if packet:
            yield tuple(packet), used, work

    def _resolve(self, start, count, concrete):
        chunks, lifetimes = [], {}
        reads = writes = n_ops = 0
        chunk_count = 0
        for ordinal in range(start, start + count):
            packets = tuple(self.packets(ordinal))
            for depth, (packet, used, operations) in enumerate(packets):
                slot = depth % 2
                ld_index = chunk_count + (depth if self.maximum > 1 else 2 * depth)
                ex_index = ld_index + 1
                key = BufferRegion.LD, BufferScope.STREAM, slot
                lifetimes[key] = lifetimes.get(key, (ld_index, ld_index))[0], ex_index
                reads += used
                if not concrete:
                    continue
                operands = tuple(TransferOperand(TileRef(tid, flat), BufferRef(BufferRegion.LD, offset, size, slot=slot)) for tid, flat, offset, size in packet)
                load = CompiledCommand(CommandKind.LD, transfer_operands=operands)
                # Each packet contributes to a private accumulator/output tile.
                local = tuple(BufferOperand(op.buffer, BufferAccess.READ) for op in operands)
                state = BufferRef(BufferRegion.ST, 0, self.output.tile_bytes, scope=BufferScope.STATE)
                local += (BufferOperand(state, BufferAccess.WRITE if depth == 0 else BufferAccess.READ_WRITE),)
                execute = CompiledCommand(CommandKind.EX, buffer_operands=local, n_ops=operations)
                if depth == 0 or self.maximum == 1:
                    chunks.append(CompiledCommandChunk(slot, (load,)))
                else:
                    previous = chunks[-1]
                    chunks[-1] = CompiledCommandChunk(previous.chunk_type, (load,) + previous.commands)
                chunks.append(CompiledCommandChunk(slot ^ 1, (execute,)))
            chunk_count += (len(packets) if self.maximum > 1 else 2 * len(packets) - 1) + 2
            writes += self.output.tile_bytes
            n_ops += self.work(ordinal, 1)
            if concrete:
                store = TransferOperand(TileRef(len(self.inputs), ordinal), BufferRef(BufferRegion.ST, 0, self.output.tile_bytes, scope=BufferScope.STATE))
                chunks.append(CompiledCommandChunk(0, (CompiledCommand(CommandKind.ST, transfer_operands=(store,)),)))
        regions = {index: (*region, self.irregular_region) for index, region in self.input_regions(start, count).items()}
        lifetimes[BufferRegion.ST, BufferScope.STATE, 0] = 1, chunk_count - 1
        metadata = GroupMetadata(start, count, regions, lifetimes, dict(n_ops=n_ops, macs=0, read_bytes=reads, write_bytes=writes), chunk_count=chunk_count)
        return CompiledCommandGroup(chunks, metadata) if concrete else metadata

    def metadata(self, start, count):
        return _group_access_metadata(self, start, count)

    def materialize(self, start, count):
        return self._resolve(start, count, True)


class BilinearResizeProgram(ReindexProgram):
    """Weighted spatial sampling under the ordinary ELEMENTWISE executor."""

    kernel_type = MeshKernelType.ELEMENTWISE


def _compile_reindex_plan(kernel_desc, target, maximum):
    """Compile static geometry directly, retaining one Program and call range."""
    if not kernel_desc.input_tensors or len(kernel_desc.output_tensors) != 1:
        raise ValueError("Static reindexing requires inputs and one output tensor.")
    roots = {}
    inputs = tuple(_snapshot_tensor(tensor, roots) for tensor in kernel_desc.input_tensors)
    output = _snapshot_tensor(kernel_desc.output_tensors[0], roots)
    operation = kernel_desc.get_required_kwargs("operation")
    if any(t.dtype != kernel_desc.output_tensors[0].dtype for t in kernel_desc.input_tensors):
        raise ValueError("Static reindexing input/output dtypes must match.")
    if operation == "concatenate":
        axis = kernel_desc.get_required_kwargs("axis")
        if isinstance(axis, bool) or not isinstance(axis, Integral) or not 0 <= axis < len(output.shape):
            raise ValueError("Concatenation axis is outside the output rank.")
        if any(len(t.shape) != len(output.shape) or any(a != b for index, (a, b) in enumerate(zip(t.shape, output.shape)) if index != axis) for t in inputs) or sum(t.shape[axis] for t in inputs) != output.shape[axis]:
            raise ValueError("Concatenation inputs do not partition the logical output.")
    elif operation == "logical_reshape":
        if len(inputs) != 1 or math.prod(inputs[0].shape) != math.prod(output.shape):
            raise ValueError("Logical reshape must preserve the input element count.")
    elif operation == "slice":
        offsets = kernel_desc.get_required_kwargs("offsets")
        if len(inputs) != 1 or len(offsets) != len(output.shape) or len(inputs[0].shape) != len(output.shape) or any(isinstance(a, bool) or not isinstance(a, Integral) or a < 0 or a + size > bound for a, size, bound in zip(offsets, output.shape, inputs[0].shape)):
            raise ValueError("Static slice is outside the input logical shape.")
    elif operation == "permute":
        dims = kernel_desc.get_required_kwargs("dims")
        if len(inputs) != 1 or len(dims) != len(inputs[0].shape) or any(isinstance(i, bool) or not isinstance(i, Integral) for i in dims) or sorted(dims) != list(range(len(dims))) or output.shape != tuple(inputs[0].shape[i] for i in dims):
            raise ValueError("Static permutation must preserve every logical input axis.")
    elif operation in ("stripe_pack", "stripe_unpack"):
        window, horizontal, dimension = kernel_desc.get_required_kwargs("window", "horizontal", "head_dim")
        if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in (window, dimension)) or not isinstance(horizontal, bool) or len(inputs) != 1 or len(inputs[0].shape) != 4 or len(output.shape) != 4:
            raise ValueError("Stripe transforms require positive window/head dimensions and rank-four tensors.")
        spatial = inputs[0] if operation == "stripe_pack" else output
        packed = output if operation == "stripe_pack" else inputs[0]
        axis = 1 if horizontal else 2
        expected = (spatial.shape[0] * (spatial.shape[axis] // window), spatial.shape[3] // dimension, window * spatial.shape[3 - axis], dimension)
        if spatial.shape[axis] % window or spatial.shape[3] % dimension or packed.shape != expected or packed.tile_shape[:2] != (1, 1):
            raise ValueError("Stripe shape must preserve every pixel/channel with untiled batch and head axes.")
    if output.parent is not None or any(t.storage_index == output.storage_index for t in inputs):
        raise ValueError("Static reindexing requires a separate root output allocation.")
    for tensor in inputs:
        while tensor.parent is not None:
            if tensor.view_kind == "slice":
                offsets = tensor.view_params[1] if len(tensor.view_params) > 1 else tuple(a * b for a, b in zip(tensor.view_params[0], tensor.parent.tile_shape))
                if tensor.tile_shape != tensor.parent.tile_shape or any(a % b for a, b in zip(offsets, tensor.parent.tile_shape)):
                    raise ValueError("Static reindexing requires tile-aligned sliced input views.")
            tensor = tensor.parent
    capacity = target.ld_slot_size // target.buffer_alignment * target.buffer_alignment
    if any(t.tile_bytes > capacity for t in inputs) or output.tile_bytes > target.st_buffer_size:
        raise ValueError("SPM cannot hold one input tile per LD slot and one private output tile.")
    cls = BilinearResizeProgram if operation == "bilinear_resize" else ReindexProgram
    program = cls(inputs, output, operation, capacity, kernel_desc.get_kwargs("coordinate_mode"), kernel_desc.get_kwargs("axis"), kernel_desc.get_kwargs("offsets"), maximum, kernel_desc.get_kwargs("dims"), kernel_desc.get_kwargs("window"), kernel_desc.get_kwargs("horizontal"), kernel_desc.get_kwargs("head_dim"))
    return CompiledKernelPlan((program,), (GroupRange(0, 1, math.prod(output.grid)),), target, maximum,
                              capacity, 0, operation, state_sizes={BufferRegion.ST: output.tile_bytes}).validate()


class MemCopyProgram:
    """Byte-copy rules and compact batch intervals, without transfer arrays."""

    kernel_type = MeshKernelType.MEMCOPY
    state_size = 0

    def __init__(self, inputs, output, has_source, gather, item_count, runs):
        self.inputs = tuple(inputs)
        self.output = output
        self.has_source = has_source
        self.gather = gather
        self.item_count = item_count
        self.runs = tuple(runs)
        self.packet_ends = tuple(sum(run.packet_count for run in self.runs[:i + 1]) for i in range(len(self.runs)))
        self.unit_runs = ()
        self.unit_ends = ()
        self.selection = None

    def packet(self, index):
        run_id = bisect_right(self.packet_ends, index)
        run = self.runs[run_id]
        prior = self.packet_ends[run_id - 1] if run_id else 0
        item, part = divmod(index - prior, run.packets_per_item)
        item += run.item_start
        offset = part * run.quantum
        rd = min(run.quantum, max(0, run.read_bytes - offset))
        wr = min(run.quantum, max(0, run.write_bytes - offset))
        read = write = None
        if run.metadata_index >= 0:
            read = (run.metadata_index, item, offset, rd) if rd else None
        else:
            if rd and self.has_source:
                source = self.inputs[0]
                tiles = math.prod(source.grid)
                flat = (item * 1315423911) % tiles if self.gather else min(tiles - 1, item * tiles // self.item_count)
                read = (0, flat, offset % source.tile_bytes, rd)
            if wr and self.output is not None:
                tiles = math.prod(self.output.grid)
                flat = min(tiles - 1, item * tiles // self.item_count)
                write = (len(self.inputs), flat, offset % self.output.tile_bytes, wr)
        return read, write

    def set_units(self, runs):
        self.unit_runs = tuple(runs)
        end, ends = 0, []
        for run in self.unit_runs:
            end += run.repeat_count
            ends.append(end)
        self.unit_ends = tuple(ends)

    def unit_call(self, ordinal):
        index = bisect_right(self.unit_ends, ordinal)
        run = self.unit_runs[index]
        prior = self.unit_ends[index - 1] if index else 0
        return run.start_tile + (ordinal - prior) * run.tile_count, run.tile_count

    def iter_batches(self, start, count):
        spans = self.selection if self.selection is not None else ((start, count),)
        for first, number in spans:
            for ordinal in range(first, first + number):
                yield self.unit_call(ordinal)

    def input_regions(self, start, count):
        """Bound compressed copy runs, using the whole source for gather."""
        regions = {}
        spans = self.selection if self.selection is not None else ((start, count),)
        for first_unit, units in spans:
            first, _ = self.unit_call(first_unit)
            last, number = self.unit_call(first_unit + units - 1)
            stop, prior = last + number, 0
            for run, run_end in zip(self.runs, self.packet_ends):
                low, high = max(first, prior) - prior, min(stop, run_end) - prior
                prior = run_end
                if high <= low or not run.read_bytes or run.metadata_index < 0 and not self.has_source:
                    continue
                index = run.metadata_index if run.metadata_index >= 0 else 0
                tensor = self.inputs[index]
                first_item = run.item_start + low // run.packets_per_item
                last_item = run.item_start + (high - 1) // run.packets_per_item
                tiles = math.prod(tensor.grid)
                if run.metadata_index < 0 and self.gather:
                    box = (0,) * len(tensor.grid), tensor.grid
                else:
                    if run.metadata_index < 0:
                        first_item = min(tiles - 1, first_item * tiles // self.item_count)
                        last_item = min(tiles - 1, last_item * tiles // self.item_count)
                    box = _traffic_span(tensor.grid, first_item, last_item - first_item + 1)
                if index in regions:
                    previous = regions[index]
                    origin = tuple(min(a, b) for a, b in zip(previous[0], box[0]))
                    end = tuple(max(a + n, b + m) for a, n, b, m in zip(*previous, *box))
                    box = origin, tuple(b - a for a, b in zip(origin, end))
                regions[index] = box
        return regions

    def estimate_traffic(self, start, count):
        """Integrate byte-packet runs over batch spans without enumerating packets."""
        totals = {}
        spans = self.selection if self.selection is not None else ((start, count),)
        for first_unit, units in spans:
            first, _ = self.unit_call(first_unit)
            last, number = self.unit_call(first_unit + units - 1)
            stop = last + number
            prior = 0
            for run, run_end in zip(self.runs, self.packet_ends):
                low, high = max(first, prior) - prior, min(stop, run_end) - prior
                prior = run_end
                if high <= low:
                    continue
                packet_count = run.packets_per_item
                for write, amount in ((False, run.read_bytes), (True, run.write_bytes)):
                    if not amount or write and self.output is None or not write and run.metadata_index < 0 and not self.has_source:
                        continue
                    low_items, low_parts = divmod(low, packet_count)
                    high_items, high_parts = divmod(high, packet_count)
                    size = (high_items - low_items) * amount + min(amount, high_parts * run.quantum) - min(amount, low_parts * run.quantum)
                    index = len(self.inputs) if write else run.metadata_index if run.metadata_index >= 0 else 0
                    key = index, write
                    totals[key] = totals.get(key, 0) + size
        records = []
        for (index, write), size in totals.items():
            if size <= 0:
                continue
            tensor = self.output if write else self.inputs[index]
            # Byte totals are exact; source locality is deliberately uniform for copies.
            region = (0,) * len(tensor.grid), tensor.grid
            records.append(TensorTrafficEstimate(index, BufferAccess.WRITE if write else BufferAccess.READ,
                size, min(size, math.prod(tensor.grid) * tensor.tile_bytes), region, True))
        return tuple(records)

    def metadata(self, start, count):
        return _group_access_metadata(self, start, count)

    def materialize(self, start, count):
        return _resolve_copy_group(self, start, count, True)


def _resolve_copy_group(program, start, count, concrete):
    """Resolve copy batches sequentially, retaining their individual buffers."""
    chunks, points, lifetimes = [], {}, {}
    stats = dict(n_ops=0, macs=0, read_bytes=0, write_bytes=0)
    chunk_count = 0
    for first, number in program.iter_batches(start, count):
        reads, writes, ld_used, st_used = [], [], 0, 0
        for packet_id in range(first, first + number):
            read, write = program.packet(packet_id)
            if read is not None:
                tensor_id, flat, byte_offset, size = read
                reads.append((tensor_id, flat, byte_offset, ld_used, size))
                tensor = program.inputs[tensor_id]
                points.setdefault(tensor_id, set()).add(tensor.storage_coord(_coord(flat, tensor.grid)))
                ld_used += size
            if write is not None:
                tensor_id, flat, byte_offset, size = write
                writes.append((tensor_id, flat, byte_offset, st_used, size))
                st_used += size
        stats["read_bytes"] += ld_used
        stats["write_bytes"] += st_used
        if reads:
            key = BufferRegion.LD, BufferScope.STREAM, 0
            lifetimes[key] = lifetimes.get(key, (chunk_count, chunk_count))[0], chunk_count + 1
        if writes:
            key = BufferRegion.ST, BufferScope.STREAM, 0
            lifetimes[key] = lifetimes.get(key, (chunk_count + 1, chunk_count + 1))[0], chunk_count + 2
        if concrete:
            ld = tuple(TransferOperand(TileRef(tid, flat), BufferRef(BufferRegion.LD, offset, size), byte_offset)
                       for tid, flat, byte_offset, offset, size in reads)
            st = tuple(TransferOperand(TileRef(tid, flat), BufferRef(BufferRegion.ST, offset, size), byte_offset)
                       for tid, flat, byte_offset, offset, size in writes)
            local = tuple(BufferOperand(op.buffer, BufferAccess.READ) for op in ld)
            local += tuple(BufferOperand(op.buffer, BufferAccess.WRITE) for op in st)
            ex = CompiledCommand(CommandKind.EX, buffer_operands=local)
            ex._test_params = {}
            chunks.extend((CompiledCommandChunk(0, (CompiledCommand(CommandKind.LD, transfer_operands=ld),)),
                           CompiledCommandChunk(int(bool(local)), (ex,)),
                           CompiledCommandChunk(0, (CompiledCommand(CommandKind.ST, transfer_operands=st),))))
        chunk_count += 3
    regions = {}
    for tensor_id, coords in points.items():
        low = tuple(min(values) for values in zip(*coords))
        extent = tuple(max(values) - first + 1 for values, first in zip(zip(*coords), low))
        regions[tensor_id] = low, extent, len(coords) != math.prod(extent)
    metadata = GroupMetadata(start, count, regions, lifetimes, stats, chunk_count=chunk_count)
    return CompiledCommandGroup(chunks, metadata) if concrete else metadata


def _copy_batches(program, target):
    """Greedy batch limits from byte counts, with closed-form uniform runs."""
    limit = max(1, math.ceil(program.packet_ends[-1] / target.ccg_tile_mesh.size))
    runs, start, count, ld_used, st_used = [], 0, 0, 0, 0
    ld_max = st_max = 0

    def flush():
        nonlocal start, count, ld_used, st_used, ld_max, st_max
        if count:
            _append_launch(runs, start, count)
            ld_max, st_max = max(ld_max, ld_used), max(st_max, st_used)
            start += count
            count, ld_used, st_used = 0, 0, 0

    for run_id, run in enumerate(program.runs):
        first = program.packet_ends[run_id - 1] if run_id else 0
        if run.packets_per_item == 1:
            rd, wr, remaining = run.read_bytes, run.write_bytes, run.item_count
            if count:
                number = min(remaining, limit - count,
                             (target.ld_slot_size - ld_used) // rd if rd else remaining,
                             (target.st_slot_size - st_used) // wr if wr else remaining)
                count, ld_used, st_used = count + number, ld_used + number * rd, st_used + number * wr
                remaining -= number
                if not remaining:
                    continue
                flush()
            width = min(limit, target.ld_slot_size // rd if rd else limit, target.st_slot_size // wr if wr else limit)
            complete, tail = divmod(remaining, width)
            emitted = complete - int(bool(complete) and not tail)
            if emitted:
                _append_launch(runs, start, width)
                previous = runs[-1]
                runs[-1] = GroupRange(previous.start_tile, width, previous.repeat_count + emitted - 1)
                ld_max, st_max = max(ld_max, width * rd), max(st_max, width * wr)
                start += emitted * width
            if complete and not tail:
                tail = width
            count, ld_used, st_used = tail, tail * rd, tail * wr
        else:
            for index in range(first, first + run.packet_count):
                read, write = program.packet(index)
                rd, wr = read[3] if read is not None else 0, write[3] if write is not None else 0
                if count and (count >= limit or ld_used + rd > target.ld_slot_size or st_used + wr > target.st_slot_size):
                    flush()
                count, ld_used, st_used = count + 1, ld_used + rd, st_used + wr
    flush()
    return tuple(runs), ld_max, st_max


def _copy_group_calls(program):
    """Merge conflicting byte intervals using transient metadata, never Commands.

    Common independent copies need no ownership scan. Irregular aliases may
    select nonadjacent batches; those exceptional components retain compact
    spans in an additional body sharing the same geometry and packet rules.
    """
    count = program.unit_ends[-1]
    output = program.output
    if output is None:
        return [program], (GroupRange(0, 1, count),)
    shared = any(tensor.storage_index == output.storage_index for tensor in program.inputs)
    payload_runs = [run for run in program.runs if run.metadata_index < 0]
    if (not shared and output.parent is None and math.prod(output.grid) == program.item_count
            and all(run.write_bytes <= output.tile_bytes for run in payload_runs)):
        return [program], (GroupRange(0, 1, count),)
    leaders = list(range(count))

    def leader(index):
        while leaders[index] != index:
            leaders[index] = leaders[leaders[index]]
            index = leaders[index]
        return index

    accesses = {}
    for ordinal in range(count):
        first, number = program.unit_call(ordinal)
        for packet_id in range(first, first + number):
            for is_write, operand in enumerate(program.packet(packet_id)):
                if operand is None:
                    continue
                tensor_id, flat, low, size = operand
                tensor = output if is_write else program.inputs[tensor_id]
                key = tensor.storage_index, tensor.storage_coord(_coord(flat, tensor.grid))
                prior = accesses.setdefault(key, [])
                for other, start, end, other_write in prior:
                    if (is_write or other_write) and low < end and start < low + size:
                        leaders[leader(ordinal)] = leader(other)
                prior.append((ordinal, low, low + size, is_write))
    groups = {}
    for ordinal in range(count):
        groups.setdefault(leader(ordinal), []).append(ordinal)
    programs, launches = [program], []
    for units in groups.values():
        spans = []
        for ordinal in units:
            if spans and ordinal == spans[-1][0] + spans[-1][1]:
                spans[-1] = spans[-1][0], spans[-1][1] + 1
            else:
                spans.append((ordinal, 1))
        if len(spans) == 1:
            _append_launch(launches, *spans[0])
        else:
            body = MemCopyProgram(program.inputs, output, program.has_source, program.gather, program.item_count, program.runs)
            body.set_units(program.unit_runs)
            body.selection = tuple(spans)
            programs.append(body)
            launches.append(GroupRange(0, 1, 1, len(programs) - 1))
    return programs, tuple(launches)


def compile_memcopy_plan(kernel_desc, target, *, max_commands_per_chunk=8):
    """Compile partial, range/gather, metadata, and repeated byte-copy rules."""
    if kernel_desc.kernel_type != MeshKernelType.MEMCOPY:
        raise ValueError("Kernel descriptor must be of type MEMCOPY.")
    if isinstance(max_commands_per_chunk, bool) or not isinstance(max_commands_per_chunk, Integral) or max_commands_per_chunk < 1:
        raise ValueError("max_commands_per_chunk must be a positive integer.")
    if kernel_desc.get_kwargs("operation", default="copy") in ("nearest_resize", "space_to_depth", "concatenate", "logical_reshape", "slice", "permute", "stripe_pack", "stripe_unpack"):
        return _compile_reindex_plan(kernel_desc, target, max_commands_per_chunk)

    if kernel_desc.get_kwargs("operation", default="copy") == "pad":
        roots = {}
        inputs = tuple(_snapshot_tensor(tensor, roots) for tensor in kernel_desc.input_tensors)
        output = _snapshot_tensor(kernel_desc.output_tensors[0], roots)
        if output.parent is not None or inputs[0].storage_index == output.storage_index:
            raise ValueError("Padding requires a separate root output allocation.")
        tensor = inputs[0]
        while tensor.parent is not None:
            if tensor.view_kind == "slice":
                offsets = tensor.view_params[1] if len(tensor.view_params) > 1 else tuple(index * tile for index, tile in zip(tensor.view_params[0], tensor.parent.tile_shape))
                if tensor.tile_shape != tensor.parent.tile_shape or any(offset % tile for offset, tile in zip(offsets, tensor.parent.tile_shape)):
                    raise ValueError("Padding a sliced view requires tile-aligned offsets and unchanged tile dimensions.")
            tensor = tensor.parent
        element_bytes = output.tile_bytes // math.prod(output.tile_shape)
        quantum = min(target.ld_slot_size, target.st_slot_size) // target.buffer_alignment * target.buffer_alignment
        quantum = quantum // element_bytes * element_bytes
        if quantum < element_bytes:
            raise ValueError("SPM buffers cannot hold one padding transfer element in each streaming slot.")
        program = StaticCopyProgram(inputs, output, kernel_desc.get_required_kwargs("padding"), kernel_desc.get_required_kwargs("value"), quantum)
        used = min(quantum, output.tile_shape[-1] * element_bytes)
        launches = (GroupRange(0, 1, math.prod(output.grid)),)
        return CompiledKernelPlan((program,), launches, target, max_commands_per_chunk, used, used, "static_pad").validate()

    # STEP 1: Snapshot tensors and retain the exact source/destination tile rule.
    roots = {}
    inputs = tuple(_snapshot_tensor(tensor, roots) for tensor in kernel_desc.input_tensors)
    output = _snapshot_tensor(kernel_desc.output_tensors[0], roots) if kernel_desc.output_tensors else None
    has_source = len(inputs) > kernel_desc.get_required_kwargs("metadata_input_count")
    source = inputs[0] if has_source else None
    gather = kernel_desc.get_required_kwargs("gather")
    source_tiles = math.prod(source.grid) if source is not None else 0
    output_tiles = math.prod(output.grid) if output is not None else 0
    item_count = output_tiles if gather else max(source_tiles, output_tiles)
    if not item_count:
        raise ValueError("MemCopy requires a source or destination tile.")

    # STEP 2: Emit metadata and payload packet runs directly from byte budgets.
    runs = []
    for index, total in enumerate(kernel_desc.get_required_kwargs("metadata_traffic_bytes")):
        tensor_id = int(has_source) + index
        tensor = inputs[tensor_id]
        complete, tail = divmod(total, tensor.tile_bytes)
        complete = min(complete, math.prod(tensor.grid))
        if complete:
            runs.append(CopyPacketRun(0, complete, tensor.tile_bytes, 0, target.ld_slot_size, tensor_id))
        if tail and complete < math.prod(tensor.grid):
            runs.append(CopyPacketRun(complete, 1, tail, 0, target.ld_slot_size, tensor_id))
    quantum = min(target.ld_slot_size, target.st_slot_size, source.tile_bytes if source is not None else target.ld_slot_size,
                  output.tile_bytes if output is not None else target.st_slot_size)
    read_total, write_total = kernel_desc.get_required_kwargs("src_traffic_bytes", "dst_traffic_bytes")
    boundaries = {0, item_count - 1, item_count}
    for tensor, total in ((source, read_total), (output, write_total)):
        if tensor is not None:
            full = total // tensor.tile_bytes
            boundaries.update((min(item_count, full), min(item_count, full + 1)))
    ordered = sorted(boundaries)
    for first, end in zip(ordered, ordered[1:]):
        sizes = []
        for tensor, total in ((source, read_total), (output, write_total)):
            amount = min(tensor.tile_bytes, max(0, total - first * tensor.tile_bytes)) if tensor is not None else 0
            if tensor is not None and first == item_count - 1:
                amount += max(0, total - item_count * tensor.tile_bytes)
            sizes.append(amount)
        if any(sizes):
            runs.append(CopyPacketRun(first, end - first, *sizes, quantum))
    if not runs:
        runs.append(CopyPacketRun(0, 1, 0, 0, quantum))
    program = MemCopyProgram(inputs, output, has_source, gather, item_count, runs)

    # STEP 3: Select capacity-limited batches without constructing transfer objects.
    unit_runs, ld_used, st_used = _copy_batches(program, target)
    program.set_units(unit_runs)
    programs, launches = _copy_group_calls(program)

    # STEP 4: Preserve the payload work grid and the real reserved buffer spans.
    plan = CompiledKernelPlan(programs, launches, target, max_commands_per_chunk, ld_used, st_used, "copy_packets")
    payload = output if gather else max((tensor for tensor in (source, output) if tensor is not None), key=lambda tensor: math.prod(tensor.grid))
    plan.work_grid = math.prod(payload.grid[:-1]), payload.grid[-1]
    plan._test_params = {}
    return plan


def compile_kernel_plan(kernel_desc, target, *, max_commands_per_chunk=8):
    """Compile shared address-free programs and repeated independent Group calls."""
    max_commands_per_chunk = _plan_integer(max_commands_per_chunk, "max_commands_per_chunk", 1)
    if kernel_desc.kernel_type == MeshKernelType.ELEMENTWISE:
        return compile_elementwise_plan(kernel_desc, target, max_commands_per_chunk=max_commands_per_chunk)
    if kernel_desc.kernel_type == MeshKernelType.LINEAR:
        return compile_linear_plan(kernel_desc, target, max_commands_per_chunk=max_commands_per_chunk)
    if kernel_desc.kernel_type == MeshKernelType.CONV2D:
        return compile_conv2d_plan(kernel_desc, target, max_commands_per_chunk=max_commands_per_chunk)
    if kernel_desc.kernel_type == MeshKernelType.SDPA:
        return compile_sdpa_plan(kernel_desc, target, max_commands_per_chunk=max_commands_per_chunk)
    if kernel_desc.kernel_type == MeshKernelType.REDUCTION:
        return compile_reduction_plan(kernel_desc, target, max_commands_per_chunk=max_commands_per_chunk)
    if kernel_desc.kernel_type == MeshKernelType.MEMCOPY:
        return compile_memcopy_plan(kernel_desc, target, max_commands_per_chunk=max_commands_per_chunk)
    raise NotImplementedError("Unsupported kernel type for compact plans.")


# Pure sizing helpers share the compact descriptor namespace.

def _plan_integer(value, name, minimum=0):
    """Validate an integer in logical plan metadata without silently truncating."""
    # Most operand fields are ordinary Python ints. Avoid the numeric ABC's
    # instance check on every validation while retaining NumPy integer support.
    if type(value) is int and value >= minimum:
        return value
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _plan_shape(shape):
    shape = tuple(shape)
    if len(shape) != 2:
        raise ValueError("A logical mesh shape must have two dimensions.")
    shape = tuple(_plan_integer(dim, "mesh dimension", 1) for dim in shape)
    return shape


def flatten_tile_coord(grid: tuple[int, ...], coord: tuple[int, ...]) -> int:
    """Flatten a logical tile coordinate, checking each component first."""
    if len(coord) != len(grid) or not grid:
        raise ValueError("Tile coordinate rank must match a nonempty tile grid.")
    flat = 0
    for size, index in zip(grid, coord):
        size = _plan_integer(size, "tile grid dimension", 1)
        index = _plan_integer(index, "tile coordinate")
        if index >= size:
            raise ValueError("Tile coordinate is outside the tensor grid.")
        flat = flat * size + index
    return flat


def unflatten_tile_index(grid: tuple[int, ...], tile_index: int) -> tuple[int, ...]:
    """Recover logical coordinates without assuming a fixed tensor rank."""
    tile_index = _plan_integer(tile_index, "tile index")
    if not grid:
        raise ValueError("A tile grid must be nonempty and positive.")
    for size in grid:
        _plan_integer(size, "tile grid dimension", 1)
    if tile_index >= math.prod(grid):
        raise ValueError("Tile index is outside the tensor grid.")
    coord = []
    for size in reversed(grid):
        tile_index, index = divmod(tile_index, size)
        coord.append(index)
    return tuple(reversed(coord))


def kernel_tensor(descriptor: MeshKernelDescriptor, tensor_index: int) -> MeshTensorDescriptor:
    """Resolve the input-then-output logical namespace, preserving aliases."""
    tensor_index = _plan_integer(tensor_index, "tensor index")
    inputs = len(descriptor.input_tensors)
    if tensor_index < inputs:
        return descriptor.input_tensors[tensor_index]
    if tensor_index - inputs >= len(descriptor.output_tensors):
        raise ValueError("Compiled operand refers to an unknown tensor index.")
    return descriptor.output_tensors[tensor_index - inputs]


def _validated_ccg_mesh(mesh, name: str) -> np.ndarray:
    """Copy a rectangular mesh of distinct physical CCG IDs."""
    array = np.asarray(mesh)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty 2D mesh.")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{name} must contain integer CCG IDs.")
    if np.any(array < 0) or np.unique(array).size != array.size:
        raise ValueError(f"{name} must contain distinct nonnegative CCG IDs.")
    return np.array(array, dtype=int, copy=True)


SIZING_POLICIES = ("largest_useful", "efficiency_knee", "arithmetic_intensity")


def kernel_work_and_io(kernel: MeshKernelDescriptor) -> tuple[int, float, int]:
    """Return useful MACs, scalar operations, and logical input/output bytes.

    A MAC is two scalar operations, matching the hardware TOPS convention.
    Each input/output operand is counted once at its logical size, assuming
    interleaved DMA storage. Fused work and operands are included, but padding,
    mapping replication, cache residency, and synchronization are not modeled.
    """
    io_bytes = sum(tensor.get_size()
                   for tensor in kernel.input_tensors + kernel.output_tensors)
    kind = kernel.kernel_type
    if kind == MeshKernelType.MEMCOPY:
        return 0, 0.0, io_bytes

    output = kernel.output_tensors[0]
    elements = output.get_numel()
    extra = kernel.get_kwargs("extra_ops_per_output_element", default=0.0)
    macs = 0
    if kind == MeshKernelType.LINEAR:
        ifm = kernel.input_tensors[0]
        axis = -2 if kernel.get_required_kwargs("transpose_ifm") else -1
        macs = elements * ifm.shape[axis]
        ops = 2 * macs + elements * (int(kernel.base_input_count == 3) + extra)
    elif kind == MeshKernelType.CONV2D:
        ifm = kernel.input_tensors[0]
        kh, kw = kernel.get_required_kwargs("kernel_size")
        sh, sw = kernel.get_required_kwargs("stride")
        pt, _, pl, _ = kernel.get_required_kwargs("padding")
        dh, dw = kernel.get_required_kwargs("dilation")
        # Count valid windows without iterating every spatial tile or element.
        rows = [sum(0 <= row * sh + k * dh - pt < ifm.shape[1]
                    for k in range(kh)) for row in range(output.shape[1])]
        columns = [sum(0 <= col * sw + k * dw - pl < ifm.shape[2]
                       for k in range(kw)) for col in range(output.shape[2])]
        windows = sum(rows) * sum(columns)
        nonempty = sum(value > 0 for value in rows) * sum(value > 0 for value in columns)
        batch_channels = output.shape[0] * output.shape[3]
        operation = kernel.get_required_kwargs("operation")
        if operation == "conv2d":
            macs = windows * batch_channels * (ifm.shape[3] // kernel.get_required_kwargs("groups"))
            ops = 2 * macs + elements * int(kernel.base_input_count == 3)
        elif operation == "avg_pool2d":
            ops = (windows + nonempty) * batch_channels
        elif operation in ("min_pool2d", "max_pool2d"):
            ops = (windows - nonempty) * batch_channels
        else:
            raise ValueError(f"Unsupported convolution operation: {operation}.")
        ops += elements * extra
    elif kind == MeshKernelType.ELEMENTWISE:
        ops = elements * kernel.get_required_kwargs("ops_per_element")
        if kernel.get_kwargs("operation") == "bilinear_resize":
            ops += 12 * math.prod(output.shape[:-1]) * math.ceil(output.shape[-1] / output.tile_shape[-1])
    elif kind == MeshKernelType.REDUCTION:
        ops = (kernel.input_tensors[0].get_numel()
               * kernel.get_required_kwargs("ops_per_input_element") + elements * extra)
    elif kind == MeshKernelType.SDPA:
        query, key = kernel.input_tensors[:2]
        batch, heads, q_length, head_dim = query.shape
        kv_length = key.shape[2]
        pairs = (q_length * (kv_length - q_length) + q_length * (q_length + 1) // 2
                 if kernel.get_required_kwargs("is_causal") else q_length * kv_length)
        pairs *= batch * heads
        macs = 2 * pairs * head_dim  # QK and probability/value products.
        ops = (2 * macs + pairs * kernel.get_required_kwargs("softmax_ops_per_score")
               + batch * heads * q_length * (2 + head_dim))
    else:
        raise ValueError(f"Unsupported kernel for arithmetic intensity: {kind}.")
    return macs, float(ops), io_bytes


def kernel_arithmetic_intensity(kernel: MeshKernelDescriptor) -> float:
    """Logical scalar operations per DMA byte under the offline storage model."""
    _, ops, io_bytes = kernel_work_and_io(kernel)
    return ops / io_bytes


def _positive_rate(value, name: str) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a positive finite number.")
    return float(value)


def _tensor_grid(tensor) -> tuple[int, int]:
    """Collapse leading tile dimensions while preserving the last axis."""
    grid = tensor.tile_grid_shape
    return math.prod(grid[:-1]), grid[-1]


def _memcopy_payload(kernel: MeshKernelDescriptor):
    if kernel.get_kwargs("operation", default="copy") in ("pad", "nearest_resize", "space_to_depth", "concatenate", "logical_reshape", "slice", "permute", "stripe_pack", "stripe_unpack"):
        return kernel.output_tensors[0]
    metadata_count = kernel.get_required_kwargs("metadata_input_count")
    sources = kernel.input_tensors[:len(kernel.input_tensors) - metadata_count]
    tensors = (*sources, *kernel.output_tensors)
    if not tensors:
        raise ValueError("MEMCOPY has no source or destination tensor.")
    # Gather schedules one copy stage per destination tile; ordinary copies
    # schedule the larger of the source and destination tile counts.
    if kernel.get_required_kwargs("gather"):
        return kernel.output_tensors[0]
    return max(tensors, key=lambda tensor: tensor.get_n_tiles())


def select_sdpa_chunks(
    kernel_desc: MeshKernelDescriptor, ld_slot_bytes: int, st_slot_bytes: int,
) -> tuple[int, int]:
    """Return the same buffer-fitting Q/KV chunks used by the SDPA executor."""
    q, k = kernel_desc.input_tensors[:2]
    mask = kernel_desc.input_tensors[3] if len(kernel_desc.input_tensors) == 4 else None
    q_chunk, kv_chunk = kernel_desc.get_required_kwargs("q_chunk_size", "kv_chunk_size")
    padded_dim = q.tile_grid_shape[3] * q.tile_shape[3]

    def fits(q_rows: int, kv_rows: int) -> bool:
        ld_bytes = (q_rows + 2 * kv_rows) * padded_dim * q.dtype.itemsize
        ld_bytes += q_rows * kv_rows * (4 + (mask.dtype.itemsize if mask else 0))
        st_bytes = q_rows * (4 * padded_dim + 8)
        return ld_bytes <= ld_slot_bytes and st_bytes <= st_slot_bytes

    while not fits(q_chunk, kv_chunk):
        if kv_chunk > k.tile_shape[2] and (kv_chunk >= q_chunk or q_chunk == q.tile_shape[2]):
            kv_chunk -= k.tile_shape[2]
        elif q_chunk > q.tile_shape[2]:
            q_chunk -= q.tile_shape[2]
        elif kv_chunk > k.tile_shape[2]:
            kv_chunk -= k.tile_shape[2]
        else:
            raise ValueError("The smallest SDPA Q/K/V tiles do not fit the LD/ST buffer slots.")
    return q_chunk, kv_chunk


def _sdpa_grid(kernel: MeshKernelDescriptor, target: MeshDeviceCompileTarget) -> tuple[int, int]:
    """Count independent head/query blocks after the executor's SRAM fit."""
    q_chunk, _ = select_sdpa_chunks(
        kernel, target.ld_slot_size, target.st_slot_size)
    query = kernel.input_tensors[0]
    head_count = query.shape[0] * query.shape[1]
    query_chunks = math.ceil(query.shape[2] / q_chunk)
    return head_count, min(query_chunks, kernel.get_required_kwargs("max_cores_per_head"))


def _work_grid(kernel: MeshKernelDescriptor, target: MeshDeviceCompileTarget) -> tuple[int, int]:
    """Pick tile axes relevant to the kernel's independent work."""
    kind = kernel.kernel_type
    if kind == MeshKernelType.SDPA:
        return _sdpa_grid(kernel, target)
    if kind == MeshKernelType.REDUCTION:
        return _tensor_grid(kernel.input_tensors[0])
    if kind == MeshKernelType.MEMCOPY:
        return _tensor_grid(_memcopy_payload(kernel))
    if kind in (MeshKernelType.LINEAR, MeshKernelType.CONV2D, MeshKernelType.ELEMENTWISE):
        return _tensor_grid(kernel.output_tensors[0])
    raise ValueError(f"Unsupported kernel type for static CCG sizing: {kind}.")


def _shape_key(kernel: MeshKernelDescriptor, shape: tuple[int, int],
               grid: tuple[int, int], domain: tuple[int, int]) -> tuple:
    """Rank a fixed-area shape by useful axes, then dataflow replication."""
    height, width = shape
    rows, columns = grid
    # Penalize a split beyond the available logical work on that axis.
    excess = max(0, height - rows) + max(0, width - columns)
    if kernel.kernel_type == MeshKernelType.LINEAR:
        ifm, weight = kernel.input_tensors[:2]
        # Column partitions broadcast IFM; row partitions broadcast weight.
        duplication = ((min(width, columns) - 1) * ifm.get_size()
                       + (min(height, rows) - 1) * weight.get_size())
    elif kernel.kernel_type == MeshKernelType.CONV2D:
        ifm = kernel.input_tensors[0]
        if kernel.get_required_kwargs("operation") == "conv2d":
            weight_bytes = kernel.input_tensors[1].get_size()
        else:
            weight_bytes = 0
        # Channel partitions repeat IFM; spatial partitions repeat weights.
        duplication = ((min(width, columns) - 1) * ifm.get_size()
                       + (min(height, rows) - 1) * weight_bytes)
    else:
        duplication = 0
    aspect_error = abs(math.log2(height / width) - math.log2(rows / columns))
    domain_error = abs(math.log2(height / width) - math.log2(domain[0] / domain[1]))
    return excess, duplication, aspect_error, domain_error, -height, -width


def compiled_mapping_id(kernel_type: MeshKernelType) -> str:
    """Identify the command-group executor family shared by compile and dispatch."""
    return f"{kernel_type.value}:compiled-command-groups"


def select_kernel_mapping(
    kernel: MeshKernelDescriptor,
    target: MeshDeviceCompileTarget,
    manual_shape: tuple[int, int] | None = None,
    *,
    sizing_policy: str = "arithmetic_intensity",
    ccg_tile_mesh: np.ndarray | None = None,
    ccg_ops_per_seconds: float | None = None,
    dma_bw: float | None = None,
) -> tuple[int, int]:
    """Choose one preferred mesh; runtime owns reshaping and work assignment.

    Candidate shapes are temporary compiler search data, never descriptor fields.
    Reduction owns complete outputs and may leave reserved CCGs idle when the
    output has less parallelism than its input tile grid.

    ``ccg_tile_mesh`` bounds the allowed CCGs within the compile target. For
    ``arithmetic_intensity``, supply per-CCG ``ccg_ops_per_seconds`` in ops/sec and aggregate
    ``dma_bw`` in bytes/second across all DMA tiles, assuming interleaving.
    Select the smallest legal area reaching AI * dma_bw / ccg_ops_per_seconds,
    capped by the available mesh and useful work. MemCopy/zero-work kernels
    select one CCG. An explicit manual shape remains authoritative.
    """
    if sizing_policy not in SIZING_POLICIES:
        raise ValueError("Unknown offline sizing policy.")
    mesh = target.ccg_tile_mesh if ccg_tile_mesh is None else np.asarray(ccg_tile_mesh)
    if not target.contains_physical_mesh(mesh):
        raise ValueError("Available CCG mesh must be a rectangle inside the compilation target.")
    if sizing_policy == "arithmetic_intensity":
        ccg_ops_per_seconds = _positive_rate(ccg_ops_per_seconds, "ccg_ops_per_seconds (ops/sec per CCG)")
        dma_bw = _positive_rate(dma_bw, "dma_bw (bytes/second)")
    domain = tuple(int(dim) for dim in mesh.shape)
    grid = _work_grid(kernel, target)
    shapes = tuple((height, width)
                   for height in range(1, domain[0] + 1)
                   for width in range(1, domain[1] + 1))
    if manual_shape is not None:
        manual_shape = _plan_shape(manual_shape)
        if manual_shape not in shapes:
            raise ValueError("Manual CCG mesh must fit inside the compilation target.")
        count = math.prod(manual_shape)
    else:
        useful = math.prod(grid)
        # The preliminary knee proxy only halves the logical tile budget.
        limit = (max(1, math.ceil(useful / 2))
                 if sizing_policy == "efficiency_knee" else useful)
        areas = sorted({height * width for height, width in shapes
                        if height * width <= limit})
        if sizing_policy == "arithmetic_intensity":
            ai = kernel_arithmetic_intensity(kernel)
            required = ai * dma_bw / ccg_ops_per_seconds
            # Round up to reach the bandwidth roofline, or use all useful CCGs
            # when even the largest area remains compute constrained.
            count = next((area for area in areas if area >= required), areas[-1])
        else:
            count = areas[-1]
    legal = [shape for shape in shapes if math.prod(shape) == count]
    preferred = manual_shape if manual_shape is not None else min(
        legal, key=lambda shape: _shape_key(kernel, shape, grid, domain))
    return preferred


def runtime_mesh_shapes(kernel_stats, area, bounds, *, ranking_bounds=None):
    """Generate transient equal-area shapes inside architecture/domain bounds.

    All shapes have positive integer dimensions. Ranking uses the reference
    shape for the original area and the dataflow key for smaller areas. Bounds
    may describe the runtime domain without restricting architectural targets.
    """
    plan = kernel_stats.compiled_plan
    preferred = kernel_stats.preferred_ccg_mesh_shape
    if plan is None or preferred is None:
        raise ValueError("Kernel requires a device-targeted preferred shape and compiled plan.")
    limits = tuple(min(a, b) for a, b in zip(plan.mesh_bounds, bounds))
    heights = range(1, min(area, limits[0]) + 1)
    shapes = tuple((h, area // h) for h in heights
                   if area % h == 0 and 1 <= area // h <= limits[1])
    if area == math.prod(preferred):
        return tuple(sorted(shapes, key=lambda shape: (
            shape != preferred, abs(shape[0] - preferred[0]) + abs(shape[1] - preferred[1]), shape)))
    grid = plan.work_grid
    if grid is None:
        raise ValueError("Runtime resizing requires a compiled work grid.")
    return tuple(sorted(shapes, key=lambda shape: _shape_key(
        kernel_stats.kernel_desc, shape, grid,
        bounds if ranking_bounds is None else ranking_bounds)))


