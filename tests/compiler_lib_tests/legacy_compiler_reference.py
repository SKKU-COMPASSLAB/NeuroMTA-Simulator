"""Logical kernel plans and pure compiler helpers for post-fusion kernels.

Policies select the largest useful area, halve the useful tile budget, or size
from arithmetic intensity and the hardware roofline. Equal-area shapes are then
ranked by mapping costs. Independent command groups are compiled once;
physical group ownership is determined by the runtime.
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING
from types import SimpleNamespace

import numpy as np
from itertools import product

from neuromta.system.software.utils.descriptor import (
    MeshKernelDescriptor, MeshKernelType, MeshTensorDescriptor,
)

if TYPE_CHECKING:
    from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget


def _plan_integer(value, name, minimum=0):
    """Validate an integer in logical plan metadata without silently truncating."""
    # Most operand fields are ordinary Python ints. Avoid the numeric ABC's
    # instance check on every validation while retaining NumPy integer support.
    if type(value) is int and value >= minimum:
        return value
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _plan_shape(shape, *, power_of_two=False):
    shape = tuple(shape)
    if len(shape) != 2:
        raise ValueError("A logical mesh shape must have two dimensions.")
    shape = tuple(_plan_integer(dim, "mesh dimension", 1) for dim in shape)
    if power_of_two and any(dim & (dim - 1) for dim in shape):
        raise ValueError("Logical mesh dimensions must be powers of two.")
    return shape


class CommandKind(IntEnum):
    """Execution lane and transfer direction of a compiled command."""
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


@dataclass(frozen=True)
class TileRef:
    """Two address-free integers in the kernel's logical tensor namespace."""
    tensor_index: int
    tile_index: int

    def validate(self):
        _plan_integer(self.tensor_index, "tensor index")
        _plan_integer(self.tile_index, "tile index")
        return self


def _tile_ref(descriptor: MeshKernelDescriptor, tensor_index: int,
              coord: tuple[int, ...], *, output: bool = False) -> TileRef:
    """Lower a generator's temporary logical coordinate to a compact reference."""
    index = tensor_index + (len(descriptor.input_tensors) if output else 0)
    return TileRef(index, flatten_tile_coord(kernel_tensor(descriptor, index).tile_grid_shape, coord))


class BufferRef:
    """Relative streaming slot or group-private state, without physical pointers."""

    def __init__(self, region: BufferRegion, offset: int, size: int, *, slot: int = 0,
                 scope: BufferScope = BufferScope.STREAM, alignment: int = 1):
        self.region: BufferRegion = region
        self.offset: int = _plan_integer(offset, "buffer offset")
        self.size: int = _plan_integer(size, "buffer size", 1)
        self.slot: int = _plan_integer(slot, "buffer slot")
        self.scope: BufferScope = scope
        self.alignment: int = _plan_integer(alignment, "buffer alignment", 1)
        self.validate()

    def validate(self):
        if not isinstance(self.region, BufferRegion):
            raise ValueError("Buffer region must be a BufferRegion.")
        if not isinstance(self.scope, BufferScope):
            raise ValueError("Buffer scope must be a BufferScope.")
        _plan_integer(self.offset, "buffer offset")
        _plan_integer(self.size, "buffer size", 1)
        _plan_integer(self.slot, "buffer slot")
        _plan_integer(self.alignment, "buffer alignment", 1)
        if self.slot >= (2 if self.scope == BufferScope.STREAM else 1):
            raise ValueError("Streaming slots are 0/1; private state uses logical slot 0.")
        if self.offset % self.alignment:
            raise ValueError("Buffer offset does not satisfy its alignment.")
        return self


class TransferOperand:
    """One LD/ST transfer between a logical tile subregion and a local buffer."""

    def __init__(self, tile: TileRef, buffer: BufferRef, tensor_byte_offset: int = 0):
        self.tile: TileRef = tile
        self.buffer: BufferRef = buffer
        self.tensor_byte_offset: int = _plan_integer(tensor_byte_offset, "tensor byte offset")
        self.validate()

    def validate(self):
        if not isinstance(self.tile, TileRef) or not isinstance(self.buffer, BufferRef):
            raise TypeError("Transfer operands need a TileRef and BufferRef.")
        self.tile.validate()
        self.buffer.validate()
        _plan_integer(self.tensor_byte_offset, "tensor byte offset")
        return self


class BufferOperand:
    """An EX command's read, write, or update of a local buffer region."""

    def __init__(self, buffer: BufferRef, access: BufferAccess):
        self.buffer: BufferRef = buffer
        self.access: BufferAccess = access
        self.validate()

    def validate(self):
        if not isinstance(self.buffer, BufferRef):
            raise TypeError("A local operand needs a BufferRef.")
        self.buffer.validate()
        if not isinstance(self.access, BufferAccess):
            raise ValueError("Buffer access must be a BufferAccess.")
        return self


class _BufferLayout:
    """Two streaming banks and a bounded pool inside one reserved LD/ST region."""

    def __init__(self, extent, stream_stride, state_size=0, *, alignment=1):
        self.extent = _plan_integer(extent, "buffer extent")
        self.alignment = _plan_integer(alignment, "buffer alignment", 1)
        self.stream_stride = _plan_integer(stream_stride, "streaming slot stride")
        self.state_size = _plan_integer(state_size, "state block size")
        if any(size % self.alignment for size in (self.stream_stride, self.state_size)):
            raise ValueError("Compiled slot stride does not satisfy alignment.")
        available = self.extent - 2 * self.stream_stride
        self.state_blocks = available // self.state_size if self.state_size else 0
        if available < 0 or self.state_size and not self.state_blocks:
            raise ValueError("Streaming and private state exceed the compiled capacity.")

    def offset(self, ref: BufferRef, orientation: int = 0, state_block: int = 0) -> int:
        """Resolve a logical reference after group orientation/state allocation."""
        if ref.scope == BufferScope.STREAM:
            return ((ref.slot ^ orientation) * self.stream_stride) + ref.offset
        return 2 * self.stream_stride + state_block * self.state_size + ref.offset

    def snapshot_key(self):
        return self.extent, self.stream_stride, self.state_size, self.state_blocks, self.alignment


class _CompiledCommand:
    """Address-free operation with optional diagnostics outside executable fields."""

    def __init__(self, kind: CommandKind, *,
                 transfer_operands=(), buffer_operands=(), n_ops: Real = 0,
                 _test_params: dict | None = None):
        self.kind: CommandKind = kind
        self.opcode = None  # Currently unused; reserved for future functionality verification.
        self.transfer_operands: tuple[TransferOperand, ...] = tuple(transfer_operands)
        self.buffer_operands: tuple[BufferOperand, ...] = tuple(buffer_operands)
        self.n_ops: Real = n_ops
        # Diagnostics are separate from the executable command fields.
        self._test_params: dict = {} if _test_params is None else dict(_test_params)
        self.validate()

    @property
    def buffer_refs(self):
        operands = self.buffer_operands if self.kind == CommandKind.EX else self.transfer_operands
        return tuple(operand.buffer for operand in operands)

    def validate(self):
        if not isinstance(self.kind, CommandKind):
            raise ValueError("Command kind must be a CommandKind.")
        if (isinstance(self.n_ops, (bool, np.bool_)) or not isinstance(self.n_ops, Real)
                or not math.isfinite(self.n_ops) or self.n_ops < 0):
            raise ValueError("n_ops must be a finite non-negative operation count.")
        if self.kind == CommandKind.EX:
            if self.transfer_operands:
                raise ValueError("EX commands use local buffer operands only.")
        elif self.buffer_operands or self.n_ops:
            raise ValueError("LD/ST commands use transfers only, without compute work.")
        for operand in self.transfer_operands:
            if not isinstance(operand, TransferOperand):
                raise TypeError("Command transfers must be TransferOperands.")
            operand.validate()
        for operand in self.buffer_operands:
            if not isinstance(operand, BufferOperand):
                raise TypeError("Command buffers must be BufferOperands.")
            operand.validate()
        return self


class _CompiledCommandChunk:
    """Independent commands sharing a streaming-bank orientation and one join."""

    def __init__(self, chunk_type, commands):
        self.chunk_type = _plan_integer(chunk_type, "chunk type")
        self.commands = tuple(commands)
        if self.chunk_type not in (0, 1) or not self.commands:
            raise ValueError("A non-empty chunk needs type 0 or 1.")
        if any(not isinstance(command, _CompiledCommand) for command in self.commands):
            raise TypeError("Chunks contain compiled commands only.")


class _CompiledCommandGroup:
    """Independent work, stored only as ordered chunks and compact slot lifetimes."""

    def __init__(self, chunks, *, input_regions=None,
                 scheduling_key=None):
        self.chunks = tuple(chunks)
        if not self.chunks or any(not isinstance(chunk, _CompiledCommandChunk) for chunk in self.chunks):
            raise TypeError("A command group needs explicit compiled chunks.")
        self.input_regions = {} if input_regions is None else dict(input_regions)
        self.scheduling_key = scheduling_key
        self.slot_lifetimes = self._slot_lifetimes()
        # Aggregate diagnostics once; mapping and execution use the commands.
        self._test_params: dict = {"n_ops": 0, "macs": 0, "read_bytes": 0, "write_bytes": 0}
        for command in self.iter_commands():
            self._test_params["n_ops"] += command.n_ops
            self._test_params["macs"] += command._test_params.get("macs", 0)
            if command.kind == CommandKind.LD:
                self._test_params["read_bytes"] += sum(operand.buffer.size for operand in command.transfer_operands)
            if command.kind == CommandKind.ST:
                self._test_params["write_bytes"] += sum(operand.buffer.size for operand in command.transfer_operands)

    def iter_commands(self):
        for chunk in self.chunks:
            yield from chunk.commands

    def _slot_lifetimes(self):
        lifetimes = {}
        for index, chunk in enumerate(self.chunks):
            for command in chunk.commands:
                for ref in command.buffer_refs:
                    key = ref.region, ref.scope, ref.slot
                    first, _ = lifetimes.get(key, (index, index))
                    lifetimes[key] = (first, index)
        return lifetimes


class CompiledKernelPlan:
    """Independent command groups plus architectural bounds, without mappings."""

    def __init__(self, kernel_type, command_groups, *, mesh_bounds,
                 ld_buffer_size, st_buffer_size, compute_tile_shape,
                 input_count, output_count, buffer_alignment=1,
                 max_commands_per_chunk=8, buffer_layout=None, work_grid=None,
                 max_cores_per_head=None, _test_params: dict | None = None):
        self.kernel_type = kernel_type
        self.input_count: int = _plan_integer(input_count, "input count")
        self.output_count: int = _plan_integer(output_count, "output count")
        self.command_groups: tuple[_CompiledCommandGroup, ...] = tuple(command_groups)
        self.mesh_bounds = _plan_shape(mesh_bounds)
        self.ld_buffer_size = _plan_integer(ld_buffer_size, "LD buffer requirement")
        self.st_buffer_size = _plan_integer(st_buffer_size, "ST buffer requirement")
        self.compute_tile_shape = tuple(compute_tile_shape)
        self.buffer_alignment = _plan_integer(buffer_alignment, "buffer alignment", 1)
        self.max_commands_per_chunk = _plan_integer(max_commands_per_chunk, "max_commands_per_chunk", 1)
        self.buffer_layout = ({BufferRegion.LD: _BufferLayout(self.ld_buffer_size, self.ld_buffer_size // 2),
                               BufferRegion.ST: _BufferLayout(self.st_buffer_size, self.st_buffer_size // 2)}
                              if buffer_layout is None else dict(buffer_layout))
        self.work_grid: tuple[int, int] | None = None if work_grid is None else _plan_shape(work_grid)
        self.max_cores_per_head: int | None = max_cores_per_head
        self._test_params: dict = {} if _test_params is None else dict(_test_params)
        self.validate()

    def supports_shape(self, shape):
        """Check architectural bounds; no per-shape assignment table is needed."""
        shape = _plan_shape(shape)
        return all(dim <= bound for dim, bound in zip(shape, self.mesh_bounds))

    def iter_shapes(self):
        """Enumerate feasible rectangles lazily, without compiling ownership."""
        return product(range(1, self.mesh_bounds[0] + 1), range(1, self.mesh_bounds[1] + 1))

    def validate_buffers(self, ld_buffer_size, st_buffer_size, *, compute_tile_shape,
                         buffer_alignment=1):
        """Check capacity and architectural compatibility without addresses."""
        ld_size = _plan_integer(ld_buffer_size, "available LD buffer size")
        st_size = _plan_integer(st_buffer_size, "available ST buffer size")
        alignment = _plan_integer(buffer_alignment, "available buffer alignment", 1)
        if ld_size < self.ld_buffer_size or st_size < self.st_buffer_size:
            raise ValueError("Available LD/ST buffers do not meet the compiled requirements.")
        if tuple(compute_tile_shape) != self.compute_tile_shape:
            raise ValueError("Compute tile shape does not match the compiled plan.")
        if alignment % self.buffer_alignment:
            raise ValueError("Available buffer alignment does not meet the compiled requirement.")

    def validate(self):
        """Validate explicit chunk boundaries and architectural buffer bounds."""
        if not isinstance(self.kernel_type, MeshKernelType):
            raise TypeError("A compiled plan needs a MeshKernelType.")
        _plan_shape(self.mesh_bounds)
        _plan_integer(self.input_count, "input count")
        _plan_integer(self.output_count, "output count")
        if self.work_grid is not None:
            _plan_shape(self.work_grid)
        if self.max_cores_per_head is not None:
            _plan_integer(self.max_cores_per_head, "max_cores_per_head", 1)
        if set(self.buffer_layout) != {BufferRegion.LD, BufferRegion.ST} or any(
                not isinstance(region, BufferRegion) for region in self.buffer_layout):
            raise ValueError("Buffer layouts need typed LD/ST region keys.")
        if len(self.compute_tile_shape) != 2:
            raise ValueError("Compute tile shape must have two dimensions.")
        for dim in self.compute_tile_shape:
            _plan_integer(dim, "compute tile dimension", 1)
        _plan_integer(self.max_commands_per_chunk, "max_commands_per_chunk", 1)
        _plan_integer(self.buffer_alignment, "buffer alignment", 1)
        if not self.command_groups:
            raise ValueError("A compiled plan needs command groups.")
        for region, extent in ((BufferRegion.LD, self.ld_buffer_size), (BufferRegion.ST, self.st_buffer_size)):
            layout = self.buffer_layout[region]
            if layout.extent != extent or 2 * layout.stream_stride + layout.state_size * layout.state_blocks > extent:
                raise ValueError("Buffer layout exceeds the compiled capacity.")
        seen = set()
        for group in self.command_groups:
            if not isinstance(group, _CompiledCommandGroup) or not group.chunks:
                raise TypeError("A command group needs compiled chunks.")
            for chunk in group.chunks:
                if not isinstance(chunk, _CompiledCommandChunk) or chunk.chunk_type not in (0, 1):
                    raise ValueError("Invalid compiled chunk type.")
                if not 0 < len(chunk.commands) <= self.max_commands_per_chunk:
                    raise ValueError("Chunk command count exceeds max_commands_per_chunk.")
                for command in chunk.commands:
                    if not isinstance(command, _CompiledCommand) or id(command) in seen:
                        raise ValueError("Every compiled command must belong to exactly one chunk.")
                    seen.add(id(command))
                    command.validate()
                    for operand in command.transfer_operands:
                        if operand.tile.tensor_index >= self.input_count + self.output_count:
                            raise ValueError("Transfer tensor index exceeds the kernel namespace.")
                    for ref in command.buffer_refs:
                        layout = self.buffer_layout[ref.region]
                        capacity = layout.stream_stride if ref.scope == BufferScope.STREAM else layout.state_size
                        if ref.offset + ref.size > capacity or ref.scope == BufferScope.STATE and not layout.state_blocks:
                            raise ValueError("Relative buffer region exceeds the compiled capacity.")
                        if self.buffer_alignment % ref.alignment:
                            raise ValueError("Buffer base alignment is weaker than an operand requires.")
                        if layout.offset(ref) % ref.alignment:
                            raise ValueError("The compiled slot stride does not satisfy operand alignment.")
                        if ref.scope == BufferScope.STREAM:
                            slot = chunk.chunk_type ^ int(command.kind == CommandKind.EX)
                            if ref.slot != slot:
                                raise ValueError("Streaming buffer slot does not match its chunk type.")
            if group.slot_lifetimes != group._slot_lifetimes():
                raise ValueError("Compiled slot lifetimes do not match chunk contents.")
        return self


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


def _validated_power_of_two_shape(shape, name: str) -> tuple[int, int]:
    """Validate a compiler-certified V4 mesh shape."""
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2
            or any(isinstance(dim, (bool, np.bool_))
                   or not isinstance(dim, (int, np.integer))
                   or dim < 1 or dim & (dim - 1) for dim in shape)):
        raise ValueError(f"{name} must have two positive power-of-two dimensions.")
    return int(shape[0]), int(shape[1])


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


def _powers_within(limit: int) -> tuple[int, ...]:
    powers = []
    value = 1
    while value <= limit:
        powers.append(value)
        value *= 2
    return tuple(powers)


def _tensor_grid(tensor) -> tuple[int, int]:
    """Collapse leading tile dimensions while preserving the last axis."""
    grid = tensor.tile_grid_shape
    return math.prod(grid[:-1]), grid[-1]


def _memcopy_payload(kernel: MeshKernelDescriptor):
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
                   for height in _powers_within(domain[0])
                   for width in _powers_within(domain[1]))
    if manual_shape is not None:
        if manual_shape not in shapes:
            raise ValueError("Manual CCG mesh must have power-of-two dimensions inside the compilation target.")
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


def runtime_mesh_shapes(kernel_stats, area, bounds, *, regular=True, ranking_bounds=None):
    """Generate transient equal-area shapes inside architecture/domain bounds.

    Regular shapes have power-of-two dimensions. Integer factor pairs support
    capacity fallback. Ranking uses the reference shape for the original area
    and the compiler's dataflow key for smaller runtime areas. Ranking bounds
    may describe the runtime domain without restricting architectural targets.
    """
    plan = kernel_stats.compiled_plan
    preferred = kernel_stats.preferred_ccg_mesh_shape
    if plan is None or preferred is None:
        raise ValueError("Kernel requires a device-targeted preferred shape and compiled plan.")
    limits = tuple(min(a, b) for a, b in zip(plan.mesh_bounds, bounds))
    heights = _powers_within(limits[0]) if regular else range(1, min(area, limits[0]) + 1)
    shapes = tuple((h, area // h) for h in heights
                   if area % h == 0 and 1 <= area // h <= limits[1]
                   and (not regular or (area // h) & (area // h - 1) == 0))
    if area == math.prod(preferred):
        return tuple(sorted(shapes, key=lambda shape: (
            shape != preferred, abs(shape[0] - preferred[0]) + abs(shape[1] - preferred[1]), shape)))
    grid = plan.work_grid
    if grid is None:
        raise ValueError("Runtime resizing requires a compiled work grid.")
    return tuple(sorted(shapes, key=lambda shape: _shape_key(
        kernel_stats.kernel_desc, shape, grid,
        bounds if ranking_bounds is None else ranking_bounds)))


# Logical commands and dependencies are compiled without physical ownership.

def linear_output_coordinates(output_shape, shared_axis):
    """The Linear executor's contiguous sharing order, also used for sharding."""
    return sorted(np.ndindex(*output_shape),
                  key=lambda coord: (coord[:-2], coord[shared_axis],
                                     coord[-1 if shared_axis == -2 else -2]))

def create_input_output_grids(kernel_desc: MeshKernelDescriptor) -> tuple[np.ndarray, dict[np.ndarray]]:
    """
    Create the output grid and input grids for a given kernel descriptor.

    Args:
        kernel_desc (MeshKernelDescriptor): The kernel descriptor containing input and output tensor descriptors.

    Returns:
        tuple: A tuple containing the output grid and a dictionary of input grids.
    """
    output_grid = np.moveaxis(np.indices(kernel_desc.output_tensors[0].tile_grid_shape), 0, -1)
    input_grids = {
        i: np.moveaxis(np.indices(tensor.tile_grid_shape), 0, -1)
        for i, tensor in enumerate(kernel_desc.input_tensors)
    }
    return output_grid, input_grids

def create_linear_mapping_requisites(kernel_desc: MeshKernelDescriptor):
    """
    Create the output grid, input grids, and operations for a linear kernel descriptor.

    Args:
        kernel_desc (MeshKernelDescriptor): The kernel descriptor containing input and output tensor descriptors.

    Returns:
        tuple: A tuple containing the output grid, a dictionary of input grids, and a dictionary of operations.
    """

    if kernel_desc.kernel_type != MeshKernelType.LINEAR:
        raise ValueError("Kernel descriptor must be of type LINEAR.")

    ifm, wgt = kernel_desc.input_tensors[:2]
    ofm = kernel_desc.output_tensors[0]
    bias = kernel_desc.input_tensors[2] if kernel_desc.base_input_count == 3 else None
    transpose_ifm = kernel_desc.get_required_kwargs("transpose_ifm")
    transpose_wgt = kernel_desc.get_required_kwargs("transpose_wgt")
    output_grid, input_grids = create_input_output_grids(kernel_desc)

    def batch_coord(tensor: MeshTensorDescriptor, output_batch: tuple[int, ...], matrix_rank: int) -> tuple[int, ...]:
        batch_shape = tensor.tile_grid_shape[:-matrix_rank]
        if len(batch_shape) > len(output_batch):
            raise ValueError("Input batch rank exceeds output batch rank.")
        aligned_output = output_batch[-len(batch_shape):] if batch_shape else ()
        aligned_shape = ofm.tile_grid_shape[:-matrix_rank][-len(batch_shape):] if batch_shape else ()
        if any(size not in (1, output_size) for size, output_size in zip(batch_shape, aligned_shape)):
            raise ValueError("Input batch tile grid is incompatible with output batch tile grid.")
        return tuple(0 if size == 1 else index for size, index in zip(batch_shape, aligned_output))

    ops = {}
    for output_coord in np.ndindex(*ofm.tile_grid_shape):
        output_batch, row, column = output_coord[:-2], output_coord[-2], output_coord[-1]
        row_start, column_start = row * ofm.tile_shape[-2], column * ofm.tile_shape[-1]
        row_stop = min(row_start + ofm.tile_shape[-2], ofm.shape[-2])
        column_stop = min(column_start + ofm.tile_shape[-1], ofm.shape[-1])
        ifm_batch = batch_coord(ifm, output_batch, 2)
        wgt_batch = batch_coord(wgt, output_batch, 2)
        ifm_output_axis = -1 if transpose_ifm else -2
        wgt_output_axis = -1 if transpose_wgt else -2
        ifm_rows = range(row_start // ifm.tile_shape[ifm_output_axis], (row_stop - 1) // ifm.tile_shape[ifm_output_axis] + 1)
        wgt_columns = range(column_start // wgt.tile_shape[wgt_output_axis], (column_stop - 1) // wgt.tile_shape[wgt_output_axis] + 1)
        ifm_reductions = range(ifm.tile_grid_shape[-2 if transpose_ifm else -1])
        wgt_reductions = range(wgt.tile_grid_shape[-2 if transpose_wgt else -1])
        ifm_tiles = [ifm_batch + ((reduction, ifm_row) if transpose_ifm else (ifm_row, reduction)) for ifm_row in ifm_rows for reduction in ifm_reductions]
        wgt_tiles = [wgt_batch + ((reduction, wgt_column) if transpose_wgt else (wgt_column, reduction)) for wgt_column in wgt_columns for reduction in wgt_reductions]
        inputs = {0: ifm_tiles, 1: wgt_tiles}
        if bias is not None:
            bias_batch = batch_coord(bias, output_coord[:-1], 1)
            bias_columns = range(column_start // bias.tile_shape[-1], (column_stop - 1) // bias.tile_shape[-1] + 1)
            inputs[2] = [bias_batch + (bias_column,) for bias_column in bias_columns]
        ops[output_coord] = inputs
    return output_grid, input_grids, ops

def create_elementwise_mapping_requisites(kernel_desc: MeshKernelDescriptor):
    """
    Create the output grid, input grids, and operations for an elementwise kernel descriptor.

    Args:
        kernel_desc (MeshKernelDescriptor): The kernel descriptor containing input and output tensor descriptors.

    Returns:
        tuple: A tuple containing the output grid, a dictionary of input grids, and a dictionary of operations.
    """

    if kernel_desc.kernel_type not in (MeshKernelType.ELEMENTWISE, MeshKernelType.MEMCOPY):
        raise ValueError("Kernel descriptor must be of type ELEMENTWISE or MEMCOPY.")

    if len(kernel_desc.output_tensors) != 1:
        raise ValueError("Elementwise and mapped MemCopy kernels require one output tensor.")
    output_grid, input_grids = create_input_output_grids(kernel_desc)
    output_shape = kernel_desc.output_tensors[0].tile_grid_shape
    ops = {}
    for output_coord in np.ndindex(*output_shape):
        inputs = {}
        for tensor_id, tensor in enumerate(kernel_desc.input_tensors):
            input_shape = tensor.tile_grid_shape
            if len(input_shape) > len(output_shape) or any(dim not in (1, output_shape[len(output_shape) - len(input_shape) + index]) for index, dim in enumerate(input_shape)):
                raise ValueError("Elementwise input tile grid cannot broadcast to the output tile grid.")
            inputs[tensor_id] = [tuple(0 if dim == 1 else output_coord[len(output_shape) - len(input_shape) + index] for index, dim in enumerate(input_shape))]
        ops[output_coord] = inputs
    return output_grid, input_grids, ops

def create_conv2d_mapping_requisites(kernel_desc: MeshKernelDescriptor):
    """
    Create the output grid, input grids, and operations for a conv2d kernel descriptor.

    Args:
        kernel_desc (MeshKernelDescriptor): The kernel descriptor containing input and output tensor descriptors.

    Returns:
        tuple: A tuple containing the output grid, a dictionary of input grids, and a dictionary of operations.
    """

    if kernel_desc.kernel_type != MeshKernelType.CONV2D:
        raise ValueError("Kernel descriptor must be of type CONV2D.")

    ofm = kernel_desc.output_tensors[0]
    ifm = kernel_desc.input_tensors[0]
    is_pooling = kernel_desc.get_required_kwargs("operation") != "conv2d"
    wgt = None if is_pooling else kernel_desc.input_tensors[1]
    bias = kernel_desc.input_tensors[2] if not is_pooling and kernel_desc.base_input_count == 3 else None
    output_grid, input_grids = create_input_output_grids(kernel_desc)

    filter_positions = list(np.ndindex(*kernel_desc.get_required_kwargs("kernel_size")))
    stride_height, stride_width = kernel_desc.get_required_kwargs("stride")
    padding_top, _, padding_left, _ = kernel_desc.get_required_kwargs("padding")
    dilation_height, dilation_width = kernel_desc.get_required_kwargs("dilation")
    groups = kernel_desc.get_required_kwargs("groups") if wgt is not None else 1
    input_channels_per_group = ifm.shape[3] // groups
    output_channels_per_group = ofm.shape[3] // groups
    ops = {}
    for batch, row, column, output_channel in np.ndindex(*ofm.tile_grid_shape):
        row_start, column_start = row * ofm.tile_shape[1], column * ofm.tile_shape[2]
        row_stop = min(row_start + ofm.tile_shape[1], ofm.shape[1])
        column_stop = min(column_start + ofm.tile_shape[2], ofm.shape[2])
        channel_start = output_channel * ofm.tile_shape[3]
        channel_stop = min(channel_start + ofm.tile_shape[3], ofm.shape[3])
        spatial_tiles = set()
        for output_row in range(row_start, row_stop):
            for output_column in range(column_start, column_stop):
                for kernel_row, kernel_column in filter_positions:
                    input_row = output_row * stride_height + kernel_row * dilation_height - padding_top
                    input_column = output_column * stride_width + kernel_column * dilation_width - padding_left
                    if 0 <= input_row < ifm.shape[1] and 0 <= input_column < ifm.shape[2]:
                        spatial_tiles.add((kernel_row, kernel_column, input_row // ifm.tile_shape[1], input_column // ifm.tile_shape[2]))
        ifm_tiles, wgt_tiles = set(), set()
        for group in range(channel_start // output_channels_per_group, (channel_stop - 1) // output_channels_per_group + 1):
            group_channel_start = max(channel_start, group * output_channels_per_group)
            group_channel_stop = min(channel_stop, (group + 1) * output_channels_per_group)
            input_channel_start = group * input_channels_per_group if wgt is not None else group_channel_start
            input_channel_stop = (group + 1) * input_channels_per_group if wgt is not None else group_channel_stop
            ifm_channels = range(input_channel_start // ifm.tile_shape[3], (input_channel_stop - 1) // ifm.tile_shape[3] + 1)
            wgt_output_channels = range(group_channel_start // wgt.tile_shape[2], (group_channel_stop - 1) // wgt.tile_shape[2] + 1) if wgt is not None else ()
            wgt_input_channels = range((input_channels_per_group - 1) // wgt.tile_shape[3] + 1) if wgt is not None else ()
            for kernel_row, kernel_column, input_row_tile, input_column_tile in spatial_tiles:
                for input_channel in ifm_channels:
                    ifm_tiles.add((batch, input_row_tile, input_column_tile, input_channel))
                for output_channel_tile in wgt_output_channels:
                    for input_channel_tile in wgt_input_channels:
                        wgt_tiles.add((kernel_row, kernel_column, output_channel_tile, input_channel_tile))
        inputs = {0: sorted(ifm_tiles)}
        if wgt is not None:
            inputs[1] = sorted(wgt_tiles)
        if bias is not None:
            bias_channels = range(channel_start // bias.tile_shape[-1], (channel_stop - 1) // bias.tile_shape[-1] + 1)
            inputs[2] = [(0,) * (len(bias.tile_grid_shape) - 1) + (bias_channel,) for bias_channel in bias_channels]
        ops[(batch, row, column, output_channel)] = inputs

    return output_grid, input_grids, ops

def create_reduction_mapping_requisites(kernel_desc: MeshKernelDescriptor):
    """
    Create the output grid, input grids, and operations for a reduction kernel descriptor.

    Args:
        kernel_desc (MeshKernelDescriptor): The kernel descriptor containing input and output tensor descriptors.

    Returns:
        tuple: A tuple containing the output grid, a dictionary of input grids, and a dictionary of operations.
    """

    if kernel_desc.kernel_type != MeshKernelType.REDUCTION or len(kernel_desc.input_tensors) != 1 or len(kernel_desc.output_tensors) != 1:
        raise ValueError("Kernel descriptor must contain one REDUCTION input and one output.")
    ifm, ofm = kernel_desc.input_tensors[0], kernel_desc.output_tensors[0]
    keepdim = ofm.shape == ifm.shape[:-1] + (1,)
    if not keepdim and ofm.shape != ifm.shape[:-1]:
        raise ValueError("Reduction output must reduce the last input dimension.")
    if ofm.tile_grid_shape[:len(ifm.tile_grid_shape) - 1] != ifm.tile_grid_shape[:-1]:
        raise ValueError("Reduction output tiles must align with the preserved input dimensions.")
    output_grid, input_grids = create_input_output_grids(kernel_desc)
    ops = {}
    for output_coord in np.ndindex(*ofm.tile_grid_shape):
        prefix = output_coord[:-1] if keepdim else output_coord
        input_tiles = [prefix + (reduction,) for reduction in range(ifm.tile_grid_shape[-1])]
        ops[output_coord] = {0: input_tiles}
    return output_grid, input_grids, ops


def tile_elements(tensor, coord):
    """Count valid scalar elements, excluding padding in a boundary tile."""
    return math.prod(min(tile, size - index * tile)
                     for size, tile, index in zip(tensor.shape, tensor.tile_shape, coord))


def fragment_work(descriptor, coord, inputs, source_inputs, last_chunk):
    """Exact scalar operations and MAC subset for one output fragment."""
    ofm = descriptor.output_tensors[0]
    total, macs = 0, 0
    output_elements = tile_elements(ofm, coord)
    if descriptor.kernel_type == MeshKernelType.ELEMENTWISE:
        total += output_elements * float(descriptor.get_required_kwargs("ops_per_element"))
    elif descriptor.kernel_type == MeshKernelType.REDUCTION:
        ifm = descriptor.input_tensors[0]
        input_elements = sum(tile_elements(ifm, location) for location in inputs[0])
        total += input_elements * float(descriptor.get_required_kwargs("ops_per_input_element"))
        if last_chunk:
            total += output_elements * float(descriptor.get_required_kwargs("extra_ops_per_output_element"))
    elif descriptor.kernel_type == MeshKernelType.LINEAR:
        ifm = descriptor.input_tensors[0]
        reduction_axis = -2 if descriptor.get_required_kwargs("transpose_ifm") else -1
        reduction_indices = {location[reduction_axis] for location in inputs[0]}
        reduction_size = sum(max(0, min(ifm.shape[reduction_axis], (index + 1) * ifm.tile_shape[reduction_axis]) - index * ifm.tile_shape[reduction_axis]) for index in reduction_indices)
        macs += output_elements * reduction_size
        total += 2 * output_elements * reduction_size
        if last_chunk and descriptor.base_input_count == 3:
            total += output_elements
        if last_chunk:
            total += output_elements * float(descriptor.get_required_kwargs("extra_ops_per_output_element"))
    elif descriptor.kernel_type == MeshKernelType.CONV2D:
        operation = descriptor.get_required_kwargs("operation")
        ifm = descriptor.input_tensors[0]
        kernel_height, kernel_width = descriptor.get_required_kwargs("kernel_size")
        stride_height, stride_width = descriptor.get_required_kwargs("stride")
        padding_top, _, padding_left, _ = descriptor.get_required_kwargs("padding")
        dilation_height, dilation_width = descriptor.get_required_kwargs("dilation")
        row_start, column_start = coord[1] * ofm.tile_shape[1], coord[2] * ofm.tile_shape[2]
        row_end, column_end = min(ofm.shape[1], row_start + ofm.tile_shape[1]), min(ofm.shape[2], column_start + ofm.tile_shape[2])
        output_batches = max(0, min(ofm.shape[0], (coord[0] + 1) * ofm.tile_shape[0]) - coord[0] * ofm.tile_shape[0])
        if operation == "conv2d":
            wgt = descriptor.input_tensors[1]
            groups = descriptor.get_required_kwargs("groups")
            input_channels_per_group = ifm.shape[3] // groups
            output_channels_per_group = ofm.shape[3] // groups
            input_tiles = {(location[1], location[2], location[3]) for location in inputs[0]}
            weight_tiles = [location for location in inputs[1]]
            # Count output positions by the input spatial tile they read. The
            # count is independent of weight/output-channel tiles.
            spatial_counts = {}
            for kh, kw in {(tile[0], tile[1]) for tile in weight_tiles}:
                positions = {}
                for row in range(row_start, row_end):
                    input_row = row * stride_height + kh * dilation_height - padding_top
                    if input_row < 0 or input_row >= ifm.shape[1]:
                        continue
                    input_row_tile = input_row // ifm.tile_shape[1]
                    for column in range(column_start, column_end):
                        input_column = column * stride_width + kw * dilation_width - padding_left
                        if 0 <= input_column < ifm.shape[2]:
                            spatial_tile = (input_row_tile, input_column // ifm.tile_shape[2])
                            positions[spatial_tile] = positions.get(spatial_tile, 0) + 1
                spatial_counts[kh, kw] = positions
            for weight_row, weight_column, weight_output, weight_input in weight_tiles:
                positions = spatial_counts[weight_row, weight_column]
                if not positions:
                    continue
                for group in range(groups):
                    output_start = max(coord[3] * ofm.tile_shape[3], group * output_channels_per_group, weight_output * wgt.tile_shape[2])
                    output_end = min(ofm.shape[3], (coord[3] + 1) * ofm.tile_shape[3], (group + 1) * output_channels_per_group, (weight_output + 1) * wgt.tile_shape[2])
                    if output_start >= output_end:
                        continue
                    input_start = group * input_channels_per_group + weight_input * wgt.tile_shape[3]
                    input_end = min((group + 1) * input_channels_per_group, input_start + wgt.tile_shape[3])
                    for channel_tile in range(input_start // ifm.tile_shape[3], (input_end - 1) // ifm.tile_shape[3] + 1):
                        position_count = sum(count for (input_row_tile, input_column_tile), count in positions.items() if (input_row_tile, input_column_tile, channel_tile) in input_tiles)
                        if position_count:
                            channel_count = max(0, min(input_end, (channel_tile + 1) * ifm.tile_shape[3]) - max(input_start, channel_tile * ifm.tile_shape[3]))
                            macs += output_batches * (output_end - output_start) * channel_count * position_count
                            total += 2 * output_batches * (output_end - output_start) * channel_count * position_count
            if last_chunk and descriptor.base_input_count == 3:
                total += output_elements
        else:
            source_tiles = {location for location in source_inputs[0]}
            fragment_tiles = {location for location in inputs[0]}
            for batch in range(coord[0] * ofm.tile_shape[0], min(ofm.shape[0], (coord[0] + 1) * ofm.tile_shape[0])):
                for row in range(row_start, row_end):
                    for column in range(column_start, column_end):
                        for channel in range(coord[3] * ofm.tile_shape[3], min(ofm.shape[3], (coord[3] + 1) * ofm.tile_shape[3])):
                            touched = []
                            for kh in range(kernel_height):
                                input_row = row * stride_height + kh * dilation_height - padding_top
                                for kw in range(kernel_width):
                                    input_column = column * stride_width + kw * dilation_width - padding_left
                                    if 0 <= input_row < ifm.shape[1] and 0 <= input_column < ifm.shape[2]:
                                        touched.append((batch // ifm.tile_shape[0], input_row // ifm.tile_shape[1], input_column // ifm.tile_shape[2], channel // ifm.tile_shape[3]))
                            contributions = sum(tile in fragment_tiles for tile in touched)
                            if operation == "avg_pool2d":
                                total += contributions + int(last_chunk and bool(touched))
                            elif touched:
                                first_tile = next(tile for tile in touched if tile in source_tiles)
                                total += contributions - int(first_tile in fragment_tiles)
        if last_chunk:
            total += output_elements * float(descriptor.get_required_kwargs("extra_ops_per_output_element"))
    return float(total), float(macs)


def contribution_tiles(descriptor, coord, inputs):
    """Independent reduction contributions before buffer-sized grouping."""
    if descriptor.kernel_type == MeshKernelType.LINEAR:
        ifm_axis = -2 if descriptor.get_required_kwargs("transpose_ifm") else -1
        wgt_axis = -2 if descriptor.get_required_kwargs("transpose_wgt") else -1
        units = []
        ifm_parts, wgt_parts = {}, {}
        for tile in inputs[0]:
            ifm_parts.setdefault(tile[ifm_axis], []).append(tile)
        for tile in inputs[1]:
            wgt_parts.setdefault(tile[wgt_axis], []).append(tile)
        for reduction in sorted(ifm_parts):
            ifm_tiles = tuple(ifm_parts[reduction])
            wgt_tiles = tuple(wgt_parts.get(reduction, ()))
            if not wgt_tiles:
                raise ValueError("Linear reduction tiles have no matching weights.")
            units.append(((0, ifm_tiles), (1, wgt_tiles)))
        if descriptor.base_input_count == 3:
            units[-1] += ((2, inputs[2]),)
        return units
    if descriptor.kernel_type == MeshKernelType.CONV2D and descriptor.get_required_kwargs("operation") == "conv2d":
        ifm, wgt = descriptor.input_tensors[:2]
        ofm = descriptor.output_tensors[0]
        stride_height, stride_width = descriptor.get_required_kwargs("stride")
        padding_top, _, padding_left, _ = descriptor.get_required_kwargs("padding")
        dilation_height, dilation_width = descriptor.get_required_kwargs("dilation")
        input_channels_per_group = ifm.shape[3] // descriptor.get_required_kwargs("groups")
        output_channels_per_group = ofm.shape[3] // descriptor.get_required_kwargs("groups")
        row_range = range(coord[1] * ofm.tile_shape[1], min(ofm.shape[1], (coord[1] + 1) * ofm.tile_shape[1]))
        column_range = range(coord[2] * ofm.tile_shape[2], min(ofm.shape[2], (coord[2] + 1) * ofm.tile_shape[2]))
        output_channels = range(coord[3] * ofm.tile_shape[3], min(ofm.shape[3], (coord[3] + 1) * ofm.tile_shape[3]))
        units = []
        for weight in inputs[1]:
            kh, kw, weight_output, weight_input = weight
            groups = {channel // output_channels_per_group for channel in output_channels if channel // wgt.tile_shape[2] == weight_output}
            if not groups:
                continue
            spatial = {(coord[0], input_row // ifm.tile_shape[1], input_column // ifm.tile_shape[2]) for row in row_range for column in column_range for input_row, input_column in ((row * stride_height + kh * dilation_height - padding_top, column * stride_width + kw * dilation_width - padding_left),) if 0 <= input_row < ifm.shape[1] and 0 <= input_column < ifm.shape[2]}
            channels = {channel // ifm.tile_shape[3] for group in groups for channel in range(group * input_channels_per_group + weight_input * wgt.tile_shape[3], min((group + 1) * input_channels_per_group, group * input_channels_per_group + (weight_input + 1) * wgt.tile_shape[3]))}
            ifm_tiles = tuple(location for location in inputs[0] if location[:3] in spatial and location[3] in channels)
            if ifm_tiles:
                units.append(((0, ifm_tiles), (1, (weight,))))
        if not units:
            raise ValueError("Conv2d output has no valid input-weight contributions.")
        if descriptor.base_input_count == 3:
            units[-1] += ((2, inputs[2]),)
        return units
    return [((index, (tile,)),) for index, tiles in inputs.items() for tile in tiles]


def _broadcast_tiles(tensor, output, coord):
    """Tiles intersecting one output tile under scalar/axis broadcasting."""
    axes = []
    shift = len(output.shape) - len(tensor.shape)
    for axis, size in enumerate(tensor.shape):
        out_axis = shift + axis
        start = 0 if size == 1 else coord[out_axis] * output.tile_shape[out_axis]
        stop = 1 if size == 1 else min(size, start + output.tile_shape[out_axis])
        axes.append(range(start // tensor.tile_shape[axis], (stop - 1) // tensor.tile_shape[axis] + 1))
    return list(product(*axes))


def _tile_key(descriptor, ref):
    tensor = kernel_tensor(descriptor, ref.tensor_index)
    coord = unflatten_tile_index(tensor.tile_grid_shape, ref.tile_index)
    return tensor.storage_id, tensor.map_tile_coord_to_storage(coord) if tensor.is_view else coord


def _pack_inputs(descriptor, inputs, capacity, slot):
    """Pack unique logical storage tiles, retaining aliases as operand refs."""
    unique, operands, offset = {}, [], 0
    for index, coords in inputs.items():
        tensor = descriptor.input_tensors[index]
        for coord in coords:
            ref = _tile_ref(descriptor, index, tuple(coord))
            key = _tile_key(descriptor, ref)
            if key not in unique:
                size = tensor.get_tile_size()
                if offset + size > capacity:
                    return None
                unique[key] = (ref, BufferRef(BufferRegion.LD, offset, size, slot=slot))
                offset += size
            operands.append((ref, unique[key][1]))
    return tuple(unique.values()), tuple(operands)


def _merge_inputs(parts):
    merged = {}
    for part in parts:
        for index, coords in part:
            merged.setdefault(index, {})
            for coord in coords:
                merged[index][tuple(coord)] = None
    return {index: tuple(coords) for index, coords in merged.items()}


def _split_output(descriptor, coord, inputs, ld_capacity):
    """Split reductions without moving a partial accumulator across work units."""
    if _pack_inputs(descriptor, inputs, ld_capacity, 0) is not None:
        return [inputs]
    base = {index: coords for index, coords in inputs.items() if index < descriptor.base_input_count}
    pieces = contribution_tiles(descriptor, coord, base)
    # Bias and fused external operands may have their own final update packet.
    if descriptor.kernel_type in (MeshKernelType.LINEAR, MeshKernelType.CONV2D):
        pieces = [tuple((index, coords) for index, coords in part if index < 2) for part in pieces]
        extras = tuple((index, coords) for index, coords in inputs.items() if index >= 2)
    else:
        extras = tuple((index, coords) for index, coords in inputs.items()
                       if index >= descriptor.base_input_count)
    if extras:
        pieces.append(extras)
    chunks, pending, keys, used = [], {}, set(), 0
    for piece in pieces:
        if not piece:
            continue
        footprint = {}
        for index, coords in piece:
            for tile in coords:
                ref = _tile_ref(descriptor, index, tuple(tile))
                footprint[_tile_key(descriptor, ref)] = descriptor.input_tensors[index].get_tile_size()
        extra = sum(size for key, size in footprint.items() if key not in keys)
        if pending and used + extra > ld_capacity:
            chunks.append({index: tuple(coords) for index, coords in pending.items()})
            pending, keys, used = {}, set(), 0
            extra = sum(footprint.values())
        if used + extra > ld_capacity:
            raise ValueError("A minimum input contribution cannot fit the compiled LD slot.")
        used += extra
        keys.update(footprint)
        for index, coords in piece:
            pending.setdefault(index, {})
            pending[index].update(dict.fromkeys(map(tuple, coords)))
    if pending:
        chunks.append({index: tuple(coords) for index, coords in pending.items()})
    if not chunks:
        raise ValueError("Output has no executable input chunks.")
    return chunks


def _general_units(descriptor, target):
    helpers = {
        MeshKernelType.LINEAR: create_linear_mapping_requisites,
        MeshKernelType.CONV2D: create_conv2d_mapping_requisites,
        MeshKernelType.ELEMENTWISE: create_elementwise_mapping_requisites,
        MeshKernelType.REDUCTION: create_reduction_mapping_requisites,
    }
    _, _, operations = helpers[descriptor.kernel_type](descriptor)
    output = descriptor.output_tensors[0]
    if output.get_tile_size() > target.st_slot_size:
        raise ValueError("An output tile cannot fit the compiled ST slot.")
    for coord, inputs in operations.items():
        if descriptor.kernel_type != MeshKernelType.ELEMENTWISE:
            for index in range(descriptor.base_input_count, len(descriptor.input_tensors)):
                inputs[index] = _broadcast_tiles(descriptor.input_tensors[index], output, coord)
    coords = (linear_output_coordinates(output.tile_grid_shape, -1)
              if descriptor.kernel_type == MeshKernelType.LINEAR else list(operations))
    # Bound aggregation so a large legal mesh still has independent work.
    limit = max(1, math.ceil(len(coords) / target.ccg_tile_mesh.size))
    units, pending = [], []
    for coord in coords:
        inputs = operations[coord]
        chunks = _split_output(descriptor, coord, inputs, target.ld_slot_size)
        if len(chunks) > 1:
            if pending:
                units.append(pending)
                pending = []
            units.append([(coord, inputs, chunks)])
            continue
        candidate = pending + [(coord, inputs, chunks)]
        merged = _merge_inputs([tuple(item[1].items()) for item in candidate])
        if pending and (len(candidate) > limit
                        or len(candidate) * output.get_tile_size() > target.st_slot_size
                        or _pack_inputs(descriptor, merged, target.ld_slot_size, 0) is None):
            units.append(pending)
            pending = []
        pending.append((coord, inputs, chunks))
    if pending:
        units.append(pending)
    return units


def _general_commands(descriptor, target, units):
    groups = []
    output = descriptor.output_tensors[0]
    for group in units:
        commands = []
        outputs = tuple((_tile_ref(descriptor, 0, coord, output=True), BufferRef(
            BufferRegion.ST, index * output.get_tile_size(), output.get_tile_size(), slot=0))
                        for index, (coord, _, _) in enumerate(group))
        # Multi-output groups are complete; a split reduction owns one output.
        chunks = ([ _merge_inputs([tuple(item[1].items()) for item in group]) ]
                  if len(group) > 1 else group[0][2])
        split = len(chunks) > 1
        accumulator = tuple((ref, BufferRef(BufferRegion.ST, buffer.offset, buffer.size, scope=BufferScope.STATE))
                            for ref, buffer in outputs) if split else ()
        previous_ex, loads, slot_contents = None, [], {0: {}, 1: {}}
        for depth, inputs in enumerate(chunks):
            slot = depth % 2
            transfers, operands = _pack_inputs(descriptor, inputs, target.ld_slot_size, slot)
            pending = []
            for ref, buffer in transfers:
                identity = (buffer.offset, buffer.size)
                key = _tile_key(descriptor, ref)
                if slot_contents[slot].get(identity) != key:
                    # Writing an overlapping interval invalidates its old name.
                    slot_contents[slot] = {interval: old for interval, old in slot_contents[slot].items()
                                           if interval[0] + interval[1] <= buffer.offset
                                           or buffer.offset + buffer.size <= interval[0]}
                    slot_contents[slot][identity] = key
                    pending.append((ref, buffer))
            ld_id = len(commands)
            # Refill waits for the final reader of the same ping-pong slot.
            reuse = (loads[-2] + 1,) if depth >= 2 else ()
            commands.append(dict(
                kind=CommandKind.LD,
                transfer_operands=tuple(TransferOperand(ref, buffer) for ref, buffer in pending),
                predecessors=reuse))
            loads.append(ld_id)
            ops = macs = 0
            last = depth == len(chunks) - 1
            for coord, source, _ in group:
                args = {index: inputs.get(index, ()) for index in source}
                amount, muls = fragment_work(descriptor, coord, args, source, last)
                ops += amount
                macs += muls
            predecessors = (ld_id,) + (() if previous_ex is None else (previous_ex,))
            previous_ex = len(commands)
            if last:
                # The final EX consumes persistent accumulation and writes the
                # bank read by ST. Earlier updates never overwrite that bank.
                outputs = tuple((ref, BufferRef(BufferRegion.ST, buffer.offset, buffer.size, slot=slot))
                                for ref, buffer in outputs)
            local = [BufferOperand(buffer, BufferAccess.READ) for _, buffer in operands]
            if split:
                if last:
                    access = BufferAccess.READ
                else:
                    access = BufferAccess.WRITE if depth == 0 else BufferAccess.READ_WRITE
                local.extend(BufferOperand(buffer, access) for _, buffer in accumulator)
            if last:
                local.extend(BufferOperand(buffer, BufferAccess.WRITE) for _, buffer in outputs)
            commands.append(dict(kind=CommandKind.EX,
                                 buffer_operands=local, predecessors=predecessors, n_ops=ops, _test_params={"macs": macs}))
        commands.append(dict(kind=CommandKind.ST,
                           transfer_operands=tuple(TransferOperand(ref, buffer) for ref, buffer in outputs),
                           predecessors=(previous_ex,)))
        groups.append(commands)
    return groups


def _compile_command_group(nodes, descriptor, target, *, scheduling_key=None,
                           max_commands_per_chunk=8, buffer_layout=None):
    """Lower a temporary DAG to independent waves, then discard all edges."""
    from heapq import heappush, heappop
    maximum = _plan_integer(max_commands_per_chunk, "max_commands_per_chunk", 1)
    commands, parents, followers = [], [], [[] for _ in nodes]
    for index, node in enumerate(nodes):
        predecessors = tuple(node.get("predecessors", ()))
        if len(set(predecessors)) != len(predecessors):
            raise ValueError("Command predecessors must be unique.")
        for parent in predecessors:
            _plan_integer(parent, "predecessor index")
            if parent >= len(nodes):
                raise ValueError("A command dependency crosses its group boundary.")
            followers[parent].append(index)
        parents.append(predecessors)
        commands.append(_CompiledCommand(**{key: value for key, value in node.items() if key != "predecessors"}))
    remaining = [len(predecessors) for predecessors in parents]
    # Two heaps per phase retain a deterministic, engine-balanced ready set.
    ready = {(phase, lane): [] for phase in (0, 1) for lane in (0, 1)}

    def enqueue(index):
        command = commands[index]
        phases = {ref.slot ^ int(command.kind == CommandKind.EX) for ref in command.buffer_refs if ref.scope == BufferScope.STREAM}
        if len(phases) > 1:
            raise ValueError("A command accesses incompatible streaming slots.")
        for phase in phases or (0, 1):
            heappush(ready[phase, int(command.kind == CommandKind.EX)], index)

    for index, degree in enumerate(remaining):
        if not degree:
            enqueue(index)
    assigned, chunks = {}, []
    while len(assigned) < len(commands):
        for heap in ready.values():
            while heap and heap[0] in assigned:
                heappop(heap)
        scores = [sum(len(ready[phase, lane]) for lane in (0, 1)) for phase in (0, 1)]
        phase = max((0, 1), key=lambda value: (scores[value], -value))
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
                assigned[index] = len(chunks)
        if not selected:
            raise ValueError("Command group contains a dependency cycle.")
        chunks.append(_CompiledCommandChunk(phase, (commands[index] for index in selected)))
        # Newly ready children are eligible only for a subsequent chunk.
        for index in selected:
            for child in followers[index]:
                remaining[child] -= 1
                if not remaining[child]:
                    enqueue(child)
    for child, predecessors in enumerate(parents):
        if any(assigned[parent] >= assigned[child] for parent in predecessors):
            raise ValueError("A command's predecessor must be in an earlier chunk.")
    group = _CompiledCommandGroup(chunks, scheduling_key=scheduling_key)
    group.input_regions = _command_regions(descriptor, group.iter_commands())
    if buffer_layout is not None:
        _validate_command_buffers(group, buffer_layout)
    return group


def _command_regions(descriptor, commands):
    """Summarize LD root-coordinate boxes for runtime group ordering."""
    coords = {}
    for command in commands:
        if command.kind != CommandKind.LD:
            continue
        for operand in command.transfer_operands:
            ref = operand.tile
            tensor = kernel_tensor(descriptor, ref.tensor_index)
            coord = unflatten_tile_index(tensor.tile_grid_shape, ref.tile_index)
            coords.setdefault(ref.tensor_index, set()).add(tensor.map_tile_coord_to_storage(coord))
    result = {}
    for index, points in coords.items():
        start = tuple(min(values) for values in zip(*points))
        extent = tuple(max(values) - low + 1 for values, low in zip(zip(*points), start))
        result[index] = (start, extent, len(points) != math.prod(extent))
    return result


def _merge_copy_groups(descriptor, units):
    """Keep overlapping partial-copy packets inside one independent group.

    Range/gather traffic may revisit a destination tile. Those packets cannot
    be dispatched as independent writers. Only conflicting groups are merged;
    original packets retain their order and compiled buffer footprint.
    """
    leaders = list(range(len(units)))

    def leader(index):
        while leaders[index] != index:
            leaders[index] = leaders[leaders[index]]
            index = leaders[index]
        return index

    accesses = {}
    for group_id, nodes in enumerate(units):
        for node in nodes:
            kind = node["kind"]
            if kind not in (CommandKind.LD, CommandKind.ST):
                continue
            for operand in node.get("transfer_operands", ()):
                ref, buffer = operand.tile, operand.buffer
                start = operand.tensor_byte_offset
                end = start + buffer.size
                prior = accesses.setdefault(_tile_key(descriptor, ref), [])
                for other, low, high, is_write in prior:
                    if (kind == CommandKind.ST or is_write) and start < high and low < end:
                        leaders[leader(group_id)] = leader(other)
                prior.append((group_id, start, end, kind == CommandKind.ST))
    merged = {}
    for group_id, nodes in enumerate(units):
        commands = merged.setdefault(leader(group_id), [])
        base = len(commands)
        for index, node in enumerate(nodes):
            node = dict(node)
            predecessors = tuple(base + parent for parent in node.get("predecessors", ()))
            if index == 0 and base:
                predecessors += (base - 1,)
            node["predecessors"] = predecessors
            commands.append(node)
    return list(merged.values())


def _command_buffer_layout(units, target):
    """Size fixed streaming banks and a bounded private-state pool once."""
    sizes = {(region, scope): 0 for region in BufferRegion for scope in BufferScope}
    for unit in units:
        for node in unit:
            refs = [operand.buffer for operand in tuple(node.get("transfer_operands", ()))
                    + tuple(node.get("buffer_operands", ()))]
            for ref in refs:
                key = ref.region, ref.scope
                sizes[key] = max(sizes[key], ref.offset + ref.size)
    alignment = target.buffer_alignment
    align = lambda size: (size + alignment - 1) // alignment * alignment
    return {region: _BufferLayout(getattr(target, region.name.lower() + "_buffer_size"),
                                  align(sizes[region, BufferScope.STREAM]), align(sizes[region, BufferScope.STATE]),
                                  alignment=alignment) for region in (BufferRegion.LD, BufferRegion.ST)}


def compile_kernel_plan(descriptor, target, *, max_commands_per_chunk=8):
    """Compile chunks and slot lifetimes; never assign groups to physical cores."""
    maximum = _plan_integer(max_commands_per_chunk, "max_commands_per_chunk", 1)
    if descriptor.kernel_type == MeshKernelType.SDPA:
        units, query_blocks, metadata = _sdpa_units(descriptor, target)
    elif descriptor.kernel_type == MeshKernelType.MEMCOPY:
        units = _merge_copy_groups(descriptor, _copy_units(descriptor, target))
        query_blocks, metadata = None, {}
    else:
        general_units = _general_units(descriptor, target)
        if any(len(parts) > 1 for group in general_units for _, _, parts in group):
            # Reserve at least one accumulator without taking memory from the
            # prefetch cache. Extra blocks permit overlapping reduction groups.
            state_bytes = descriptor.output_tensors[0].get_tile_size()
            blocks = 2 if target.st_buffer_size >= 4 * state_bytes else 1
            stream_bytes = (target.st_buffer_size - blocks * state_bytes) // 2
            if stream_bytes < state_bytes:
                raise ValueError("An accumulator and streaming outputs cannot fit the compiled ST buffer.")
            constrained = SimpleNamespace(ld_slot_size=target.ld_slot_size,
                                          st_slot_size=stream_bytes,
                                          ccg_tile_mesh=target.ccg_tile_mesh)
            general_units = _general_units(descriptor, constrained)
            units = _general_commands(descriptor, constrained, general_units)
        else:
            units = _general_commands(descriptor, target, general_units)
        query_blocks, metadata = None, {}
    layout = _command_buffer_layout(units, target)
    groups = tuple(_compile_command_group(
        unit, descriptor, target, max_commands_per_chunk=maximum, buffer_layout=layout,
        scheduling_key=None if query_blocks is None else query_blocks[index])
        for index, unit in enumerate(units))
    _validate_group_aliases(descriptor, groups)
    plan = CompiledKernelPlan(descriptor.kernel_type, groups,
                              mesh_bounds=target.ccg_tile_mesh.shape,
                              input_count=len(descriptor.input_tensors),
                              output_count=len(descriptor.output_tensors),
                              ld_buffer_size=target.ld_buffer_size,
                              st_buffer_size=target.st_buffer_size,
                              compute_tile_shape=target.compute_tile_shape,
                              buffer_alignment=target.buffer_alignment,
                              max_commands_per_chunk=maximum, buffer_layout=layout,
                              work_grid=_work_grid(descriptor, target),
                              max_cores_per_head=(descriptor.get_kwargs("max_cores_per_head", default=1)
                                                  if descriptor.kernel_type == MeshKernelType.SDPA else None),
                              _test_params=metadata)
    validate_compiled_plan(plan)
    return plan


def _validate_group_aliases(descriptor, groups):
    """Reject inter-group RAW/WAR/WAW conflicts, including root-storage views."""
    shared_roots = ({tensor.storage_id for tensor in descriptor.input_tensors}
                    & {tensor.storage_id for tensor in descriptor.output_tensors})
    reads, writes = {}, {}
    for group_id, group in enumerate(groups):
        for command in group.iter_commands():
            if command.kind not in (CommandKind.LD, CommandKind.ST):
                continue
            is_read = command.kind == CommandKind.LD
            if is_read and not shared_roots:
                continue
            for operand in command.transfer_operands:
                ref, buffer = operand.tile, operand.buffer
                key = _tile_key(descriptor, ref)
                if is_read and key[0] not in shared_roots:
                    continue
                start = operand.tensor_byte_offset
                (reads if is_read else writes).setdefault(key, []).append(
                    (group_id, start, start + buffer.size))
    for key, writers in writes.items():
        for position, (group, start, end) in enumerate(writers):
            conflicts = reads.get(key, []) + writers[position + 1:]
            for other, other_start, other_end in conflicts:
                if group != other and start < other_end and other_start < end:
                    raise ValueError("Cross-group tensor aliases require a separate output allocation.")


def _sdpa_units(descriptor, target):
    """FlashAttention query-block units with persistent Q/m/l/O and KV ping-pong."""
    q, k, v = descriptor.input_tensors[:3]
    output = descriptor.output_tensors[0]
    mask = descriptor.input_tensors[3] if len(descriptor.input_tensors) == 4 else None
    q_chunk, kv_chunk = select_sdpa_chunks(descriptor, target.ld_slot_size, target.st_slot_size)
    causal, group_size = descriptor.get_required_kwargs("is_causal", "head_group_size")
    padded_dim = q.tile_grid_shape[3] * q.tile_shape[3]
    units, query_blocks = [], []
    for batch, q_start, head in product(range(q.shape[0]), range(0, q.shape[2], q_chunk), range(q.shape[1])):
        unit = []

        def append(kind, **kwargs):
            index = len(unit)
            unit.append(dict(kind=kind, **kwargs))
            return index

        q_end = min(q.shape[2], q_start + q_chunk)
        q_rows = q_end - q_start
        rows = range(q_start // q.tile_shape[2], (q_end - 1) // q.tile_shape[2] + 1)
        q_refs = [_tile_ref(descriptor, 0, (batch, head, row, dim)) for row in rows for dim in range(q.tile_grid_shape[3])]
        q_bytes = len(q_refs) * q.get_tile_size()
        q_inputs = tuple((ref, BufferRef(BufferRegion.LD, index * q.get_tile_size(), q.get_tile_size(), scope=BufferScope.STATE))
                         for index, ref in enumerate(q_refs))
        kv_blocks = []
        for start in range(0, k.shape[2], kv_chunk):
            end = min(k.shape[2], start + kv_chunk)
            if causal and start >= k.shape[2] - q.shape[2] + q_end:
                break
            kv_rows = range(start // k.tile_shape[2], (end - 1) // k.tile_shape[2] + 1)
            refs = [_tile_ref(descriptor, index, (batch, head // group_size, row, dim))
                    for index, tensor in ((1, k), (2, v)) for row in kv_rows
                    for dim in range(tensor.tile_grid_shape[3])]
            if mask is not None:
                masks = []
                for q_tile, kv_tile in product(rows, kv_rows):
                    coord = (batch, head, q_tile, kv_tile)[-len(mask.tile_grid_shape):]
                    masks.append(_tile_ref(descriptor, 3, tuple(0 if dim == 1 else index
                                                  for dim, index in zip(mask.tile_grid_shape, coord))))
                refs.extend(dict.fromkeys(masks))
            kv_blocks.append((start, end, refs))
        score_bytes = max(1, q_rows * min(kv_chunk, k.shape[2]) * 4)
        score_buffer = BufferRef(BufferRegion.LD, q_bytes, score_bytes, scope=BufferScope.STATE)
        state_bytes = q_rows * (4 * padded_dim + 8)
        state = BufferRef(BufferRegion.ST, 0, state_bytes, scope=BufferScope.STATE)
        output_refs = [_tile_ref(descriptor, 0, (batch, head, row, dim), output=True)
                       for row in rows for dim in range(output.tile_grid_shape[3])]
        outputs = tuple((ref, BufferRef(BufferRegion.ST, index * output.get_tile_size(),
                                       output.get_tile_size(), slot=0)) for index, ref in enumerate(output_refs))
        load_q = append(CommandKind.LD,
                        transfer_operands=tuple(TransferOperand(ref, buffer) for ref, buffer in q_inputs))
        previous = append(CommandKind.EX,
                          buffer_operands=(BufferOperand(state, BufferAccess.WRITE),),
                          predecessors=(load_q,), n_ops=2 * q_rows)
        accumulates = []
        for block_index, (start, end, refs) in enumerate(kv_blocks):
            offset, operands = 0, []
            for ref in refs:
                size = kernel_tensor(descriptor, ref.tensor_index).get_tile_size()
                operands.append((ref, BufferRef(BufferRegion.LD, offset, size, slot=block_index % 2)))
                offset += size
            waits = (load_q,) + ((accumulates[-2],) if block_index >= 2 else ())
            load_kv = append(CommandKind.LD,
                             transfer_operands=tuple(TransferOperand(ref, buffer) for ref, buffer in operands),
                             predecessors=waits)
            pairs = (sum(max(0, min(end, k.shape[2] - q.shape[2] + row + 1) - start)
                         for row in range(q_start, q_end)) if causal else q_rows * (end - start))
            macs = pairs * q.shape[3]
            score = append(
                CommandKind.EX,
                buffer_operands=tuple(BufferOperand(buffer, BufferAccess.READ)
                                      for _, buffer in q_inputs + tuple(operands))
                                + (BufferOperand(score_buffer, BufferAccess.WRITE),),
                predecessors=(load_kv, previous), n_ops=2 * macs, _test_params={"macs": macs, "valid_pairs": pairs})
            update = append(
                CommandKind.EX,
                buffer_operands=(BufferOperand(score_buffer, BufferAccess.READ_WRITE),
                                 BufferOperand(state, BufferAccess.READ_WRITE)),
                predecessors=(score,), n_ops=pairs * descriptor.get_required_kwargs("softmax_ops_per_score"))
            previous = append(
                CommandKind.EX,
                buffer_operands=tuple(BufferOperand(buffer, BufferAccess.READ) for _, buffer in operands)
                                + (BufferOperand(score_buffer, BufferAccess.READ),
                                   BufferOperand(state, BufferAccess.READ_WRITE)),
                predecessors=(update,), n_ops=2 * macs, _test_params={"macs": macs})
            accumulates.append(previous)
        final = append(CommandKind.EX, buffer_operands=(BufferOperand(state, BufferAccess.READ),)
                                       + tuple(BufferOperand(buffer, BufferAccess.WRITE) for _, buffer in outputs),
                       predecessors=(previous,), n_ops=q_rows * q.shape[3])
        append(CommandKind.ST,
               transfer_operands=tuple(TransferOperand(ref, buffer) for ref, buffer in outputs),
               predecessors=(final,))
        units.append(unit)
        query_blocks.append((batch, head))
    return units, query_blocks, {"q_chunk_size": q_chunk, "kv_chunk_size": kv_chunk}


def _copy_units(descriptor, target):
    """Compile partial-byte copies, gather selections, and metadata transfers."""
    metadata_count = descriptor.get_required_kwargs("metadata_input_count")
    has_source = len(descriptor.input_tensors) > metadata_count
    source = descriptor.input_tensors[0] if has_source else None
    destination = descriptor.output_tensors[0] if descriptor.output_tensors else None
    source_coords = list(np.ndindex(*source.tile_grid_shape)) if source is not None else []
    destination_coords = list(np.ndindex(*destination.tile_grid_shape)) if destination is not None else []
    gather = descriptor.get_required_kwargs("gather")
    count = len(destination_coords) if gather else max(len(source_coords), len(destination_coords))
    if not count:
        raise ValueError("MemCopy requires a source or destination tile.")
    packets = []

    def append_packet(read, write, input_offset=0, output_offset=0):
        packets.append((read, write, input_offset, output_offset))

    for index, size in enumerate(descriptor.get_required_kwargs("metadata_traffic_bytes")):
        tensor_index = int(has_source) + index
        tensor = descriptor.input_tensors[tensor_index]
        remaining = size
        for coord in np.ndindex(*tensor.tile_grid_shape):
            amount = min(tensor.get_tile_size(), remaining)
            remaining -= amount
            for offset in range(0, amount, target.ld_slot_size):
                part = min(target.ld_slot_size, amount - offset)
                append_packet(((_tile_ref(descriptor, tensor_index, coord), BufferRef(BufferRegion.LD, 0, part, slot=0)),), (), offset)

    def sizes(tensor, total):
        if tensor is None:
            return [0] * count
        result = [min(tensor.get_tile_size(), max(0, total - i * tensor.get_tile_size())) for i in range(count)]
        result[-1] += max(0, total - sum(result))
        return result

    reads = sizes(source, descriptor.get_required_kwargs("src_traffic_bytes"))
    writes = sizes(destination, descriptor.get_required_kwargs("dst_traffic_bytes"))
    quantum = min(target.ld_slot_size, target.st_slot_size,
                  source.get_tile_size() if source is not None else target.ld_slot_size,
                  destination.get_tile_size() if destination is not None else target.st_slot_size)
    for index in range(count):
        src = (source_coords[(index * 1315423911) % len(source_coords)] if gather else
               source_coords[min(len(source_coords) - 1, index * len(source_coords) // count)]) if source_coords else None
        dst = destination_coords[min(len(destination_coords) - 1, index * len(destination_coords) // count)] if destination_coords else None
        for offset in range(0, max(reads[index], writes[index]), quantum):
            rd, wr = min(quantum, max(0, reads[index] - offset)), min(quantum, max(0, writes[index] - offset))
            read = ((_tile_ref(descriptor, 0, src), BufferRef(BufferRegion.LD, 0, rd, slot=0)),) if rd else ()
            write = ((_tile_ref(descriptor, 0, dst, output=True), BufferRef(BufferRegion.ST, 0, wr, slot=0)),) if wr else ()
            append_packet(read, write,
                          offset % source.get_tile_size() if source is not None else 0,
                          offset % destination.get_tile_size() if destination is not None else 0)
    if not packets:
        packets.append(((), (), 0, 0))
    limit = max(1, math.ceil(len(packets) / target.ccg_tile_mesh.size))
    units, pending, ld_used, st_used = [], [], 0, 0

    def flush():
        nonlocal pending, ld_used, st_used
        if not pending:
            return
        reads, writes = [], []
        ld_offset = st_offset = 0
        for rd, wr, src_offset, dst_offset in pending:
            for ref, buffer in rd:
                reads.append(TransferOperand(ref, BufferRef(BufferRegion.LD, ld_offset, buffer.size), src_offset))
                ld_offset += buffer.size
            for ref, buffer in wr:
                writes.append(TransferOperand(ref, BufferRef(BufferRegion.ST, st_offset, buffer.size), dst_offset))
                st_offset += buffer.size
        first = 0
        units.append([
            dict(kind=CommandKind.LD, transfer_operands=reads),
            dict(kind=CommandKind.EX,
                 buffer_operands=tuple(BufferOperand(op.buffer, BufferAccess.READ) for op in reads)
                                 + tuple(BufferOperand(op.buffer, BufferAccess.WRITE) for op in writes),
                 predecessors=(first,)),
            dict(kind=CommandKind.ST, transfer_operands=writes, predecessors=(first + 1,)),
        ])
        pending, ld_used, st_used = [], 0, 0

    for packet in packets:
        rd = sum(buffer.size for _, buffer in packet[0])
        wr = sum(buffer.size for _, buffer in packet[1])
        if pending and (len(pending) >= limit or ld_used + rd > target.ld_slot_size
                        or st_used + wr > target.st_slot_size):
            flush()
        pending.append(packet)
        ld_used += rd
        st_used += wr
    flush()
    return units


def _validate_command_buffers(group, buffer_layout):
    """Check wave-local hazards and that every operand has an earlier producer.

    Coalesce each command's intervals before comparison. A batched LD with
    thousands of tiles must not compare its own operands pairwise.
    """
    def coalesce(intervals):
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    def intersects(left, right):
        return any(start < high and low < end for start, end in left for low, high in right)

    initialized = {region: [] for region in buffer_layout}
    for chunk in group.chunks:
        prior_reads = {region: [] for region in buffer_layout}
        prior_writes = {region: [] for region in buffer_layout}
        for command in chunk.commands:
            if command.kind == CommandKind.EX:
                reads = [op.buffer for op in command.buffer_operands if op.access != BufferAccess.WRITE]
                writes = [op.buffer for op in command.buffer_operands if op.access != BufferAccess.READ]
            else:
                reads = list(command.buffer_refs) if command.kind == CommandKind.ST else []
                writes = list(command.buffer_refs) if command.kind == CommandKind.LD else []
            for region, layout in buffer_layout.items():
                read_intervals = coalesce((layout.offset(ref), layout.offset(ref) + ref.size)
                                          for ref in reads if ref.region == region)
                write_intervals = coalesce((layout.offset(ref), layout.offset(ref) + ref.size)
                                           for ref in writes if ref.region == region)
                if (intersects(read_intervals, prior_writes[region])
                        or intersects(write_intervals, prior_reads[region] + prior_writes[region])):
                    raise ValueError("Dependent buffer accesses must be in different chunks.")
                if any(not any(low <= start and end <= high for low, high in initialized[region])
                       for start, end in read_intervals):
                    raise ValueError("Buffer reads require a producer in an earlier chunk.")
                prior_reads[region] = coalesce(prior_reads[region] + read_intervals)
                prior_writes[region] = coalesce(prior_writes[region] + write_intervals)
        for region in buffer_layout:
            initialized[region] = coalesce(initialized[region] + prior_writes[region])


def validate_plan_tensors(descriptor, plan):
    """Check a plan's namespace and tile subregions against logical tensors."""
    if (plan.input_count != len(descriptor.input_tensors)
            or plan.output_count != len(descriptor.output_tensors)):
        raise ValueError("Compiled tensor namespace does not match the kernel.")
    for group in plan.command_groups:
        for command in group.iter_commands():
            for operand in command.transfer_operands:
                tensor = kernel_tensor(descriptor, operand.tile.tensor_index)
                # Only external transfers need tile coordinates or addresses.
                unflatten_tile_index(tensor.tile_grid_shape, operand.tile.tile_index)
                if operand.tensor_byte_offset + operand.buffer.size > tensor.get_tile_size():
                    raise ValueError("Compiled operand exceeds its tensor tile.")
    return plan


def validate_compiled_plan(plan):
    """Check explicit waves and slot lifetimes without persisted dependency edges."""
    plan.validate()
    for group in plan.command_groups:
        _validate_command_buffers(group, plan.buffer_layout)
    return plan
