import numpy as np
import enum
import copy
import math
from numbers import Integral
from abc import ABC

from neuromta.system.software.utils.descriptor import *
from neuromta.system.software.utils.compiler_lib import (
    select_kernel_mapping, _validated_ccg_mesh, _plan_shape,
    compile_kernel_plan, CompiledKernelPlan,
    _plan_integer,
)


__all__ = [
    "MeshDeviceCompiledWorkload",
    "MeshDeviceCompiler",
    "MeshDeviceCompiledAction",
    "MeshDeviceActionType",
    "MeshDeviceCompiledTensorStats",
    "MeshDeviceCompiledKernelStats",
    "MeshDeviceCompileTarget",
]



class MeshDeviceCompileTarget:
    """Architecture and optional known domain used by offline kernel sizing."""

    def __init__(self, device_desc: MeshDeviceDescriptor,
                 domain_ccg_tile_mesh: np.ndarray | None = None):
        if not isinstance(device_desc, MeshDeviceDescriptor):
            raise TypeError("device_desc must be a MeshDeviceDescriptor.")
        device_mesh = _validated_ccg_mesh(device_desc.ccg_tile_mesh, "device CCG mesh")
        domain_mesh = (device_mesh.copy() if domain_ccg_tile_mesh is None else
                       _validated_ccg_mesh(domain_ccg_tile_mesh, "compilation domain"))
        if not set(domain_mesh.flat).issubset(set(device_mesh.flat)):
            raise ValueError("The compilation domain contains CCGs outside the device.")
        device_mesh.setflags(write=False)
        domain_mesh.setflags(write=False)
        self.device_desc = device_desc
        self._device_ccg_tile_mesh = device_mesh
        self._ccg_tile_mesh = domain_mesh
        # Snapshot architectural capacities, not runtime allocations or pointers.
        config = device_desc.device.ccg_context.config
        self.ld_buffer_size = int(config.ld_buffer_size)
        self.st_buffer_size = int(config.st_buffer_size)
        self.compute_tile_shape = tuple(device_desc.compute_tile_shape)
        # The current allocator promises byte alignment; no stronger constraint
        # is implied by the compute tile dimensions.
        self.buffer_alignment = 1

    @property
    def ld_slot_size(self) -> int:
        return self.ld_buffer_size // 2

    @property
    def st_slot_size(self) -> int:
        return self.st_buffer_size // 2

    def validate_compiled_plan(self, plan: CompiledKernelPlan) -> None:
        """Check a logical plan against this target, without allocating memory."""
        if not isinstance(plan, CompiledKernelPlan):
            raise TypeError("Expected a CompiledKernelPlan.")
        plan.validate()
        plan.validate_buffers(self.ld_buffer_size, self.st_buffer_size,
                              compute_tile_shape=self.compute_tile_shape,
                              buffer_alignment=self.buffer_alignment)
        if any(size > limit for size, limit in zip(plan.mesh_bounds, self.ccg_tile_mesh.shape)):
            raise ValueError("Compiled mesh bounds exceed the compilation target.")

    @property
    def ccg_tile_mesh(self) -> np.ndarray:
        return self._ccg_tile_mesh

    def contains_physical_mesh(self, mesh: np.ndarray) -> bool:
        """Check whether an explicit placement is a rectangle in the target."""
        mesh = _validated_ccg_mesh(mesh, "physical CCG mesh")
        domain = self._ccg_tile_mesh
        height, width = mesh.shape
        return any(
            np.array_equal(domain[y:y + height, x:x + width], mesh)
            for y in range(domain.shape[0] - height + 1)
            for x in range(domain.shape[1] - width + 1)
        )


class MeshDeviceActionType(enum.Enum):
    PLACE_TENSOR    = "PLACE_TENSOR"
    RUN_KERNEL      = "RUN_KERNEL"


class MeshDeviceCompiledAction:
    def __init__(
        self,
        action_type: MeshDeviceActionType,
        **action_kwargs
    ):
        self.action_type = action_type
        self._action_kwargs = action_kwargs

    @classmethod
    def place_tensor(cls, tensor_id: str):
        return cls(
            action_type=MeshDeviceActionType.PLACE_TENSOR,
            tensor_id=tensor_id
        )

    @classmethod
    def run_kernel(cls, kernel_id: str, place_tensor_ids: list[str]=None, release_tensor_ids: list[str]=None):
        if place_tensor_ids is None:
            place_tensor_ids = []
        if release_tensor_ids is None:
            release_tensor_ids = []

        return cls(
            action_type=MeshDeviceActionType.RUN_KERNEL,
            kernel_id=kernel_id,
            place_tensor_ids=place_tensor_ids,
            release_tensor_ids=release_tensor_ids,
        )

    @property
    def tensor_id(self) -> str:
        if self.action_type == MeshDeviceActionType.PLACE_TENSOR:
            return self._action_kwargs.get("tensor_id", None)
        else:
            raise ValueError(f"Action type '{self.action_type}' does not have a tensor_id.")

    @property
    def kernel_id(self) -> str:
        if self.action_type == MeshDeviceActionType.RUN_KERNEL:
            return self._action_kwargs.get("kernel_id", None)
        else:
            raise ValueError(f"Action type '{self.action_type}' does not have a kernel_id.")

    @property
    def place_tensor_ids(self) -> list[str]:
        if self.action_type == MeshDeviceActionType.RUN_KERNEL:
            return self._action_kwargs.get("place_tensor_ids", [])
        else:
            raise ValueError(f"Action type '{self.action_type}' does not have place_tensor_ids.")

    @property
    def release_tensor_ids(self) -> list[str]:
        if self.action_type == MeshDeviceActionType.RUN_KERNEL:
            return self._action_kwargs.get("release_tensor_ids", [])
        else:
            raise ValueError(f"Action type '{self.action_type}' does not have release_tensor_ids.")

    def __repr__(self):
        kwargs_str = ", ".join(f"{k}={v}" for k, v in self._action_kwargs.items())
        return f"{self.action_type.value}({kwargs_str})"

class MeshDeviceCompiledTensorStats:
    """A logical tensor and its current root-storage placement, or None."""

    def __init__(self, tensor_desc: MeshTensorDescriptor):
        self.tensor_desc = tensor_desc
        self._tile_placement: TensorPlacementDescriptor | None = None

    def place(self, placement: TensorPlacementDescriptor):
        """Bind physical storage rules; views borrow the same root descriptor."""
        if not isinstance(placement, TensorPlacementDescriptor):
            raise TypeError("Tensor placement must be a TensorPlacementDescriptor.")
        placement.validate()
        grid = self.tensor_desc.storage_desc.reserved_tile_grid_shape
        if (math.prod(grid[:-1]), grid[-1]) != (placement.tile_rows, placement.tile_cols):
            raise ValueError("Placement and root storage geometry disagree.")
        if self.tensor_desc.get_tile_size() != placement.tile_bytes:
            raise ValueError("Placement and tensor tile sizes disagree.")
        self._tile_placement = placement
        return self

    def unplace(self):
        self._tile_placement = None
        return self

    @property
    def tile_placement(self) -> TensorPlacementDescriptor | None:
        return self._tile_placement

    @property
    def placement_descriptor(self) -> TensorPlacementDescriptor | None:
        return self._tile_placement

    def resolve_tile(self, coord):
        """Convert logical coordinates to root coordinates, then calculate an address."""
        if self._tile_placement is None:
            raise RuntimeError("Cannot resolve an unplaced tensor.")
        coord = tuple(coord)
        if any(not isinstance(value, Integral) for value in coord):
            raise IndexError("Tile coordinates must be integers.")
        coord = self.tensor_desc.map_tile_coord_to_storage(coord)
        grid = self.tensor_desc.storage_desc.reserved_tile_grid_shape
        row = 0
        for value, size in zip(coord[:-1], grid[:-1]):
            row = row * size + value
        return self._tile_placement.resolve_tile((row, coord[-1]))

    def __getitem__(self, coord):
        """Support stats[tile_coords] without storing a tile-address dictionary."""
        return self.resolve_tile(coord)

    @property
    def mem_type(self) -> MeshMemoryType | None:
        return None if self._tile_placement is None else self._tile_placement.mem_type

    @property
    def is_placed(self) -> bool:
        return self._tile_placement is not None

    def __repr__(self):
        return f"Tensor(shape={self.tensor_desc.shape}, dtype={self.tensor_desc.dtype})"


class MeshDeviceCompiledKernelStats:
    """Compiler-owned sizing/command groups and the kernel's current physical placement."""

    def __init__(self, kernel_desc: MeshKernelDescriptor, compile_target: MeshDeviceCompileTarget | None = None):
        self.kernel_desc = kernel_desc
        self._compile_target = compile_target

        # Compiler metadata is independent of the physical placement below.
        # configure_mapping() publishes the sizing decision and its logical plan.
        self._preferred_ccg_mesh_shape: tuple[int, int] | None = None
        
        # None is a graph-only kernel, which cannot be submitted for execution.
        self._compiled_plan: CompiledKernelPlan | None = None
        
        # The physical placement is optional and may be changed at runtime by the scheduler.
        self._ccg_tile_mesh: np.ndarray | None = None

    def configure_mapping(self, preferred_ccg_mesh_shape: tuple[int, int], *,
                          compiled_plan: CompiledKernelPlan | None = None,
                          max_commands_per_chunk: int = 8):
        """Atomically publish one preferred shape and independent command groups."""
        max_commands_per_chunk = _plan_integer(max_commands_per_chunk, "max_commands_per_chunk", 1)
        preferred = _plan_shape(preferred_ccg_mesh_shape)
        if (self._compile_target is not None and any(size > limit for size, limit in
                zip(preferred, self._compile_target.ccg_tile_mesh.shape))):
            raise ValueError("The preferred shape exceeds the compilation target.")
        if self.is_placed and tuple(self._ccg_tile_mesh.shape) != preferred:
            raise ValueError("The manual placement does not match the preferred shape.")
        if compiled_plan is None and self._compile_target is not None:
            compiled_plan = compile_kernel_plan(self.kernel_desc, self._compile_target,
                                                max_commands_per_chunk=max_commands_per_chunk)
        if compiled_plan is not None:
            if self._compile_target is None:
                raise ValueError("A compiled plan requires an explicit compilation target.")
            self._compile_target.validate_compiled_plan(compiled_plan)
            if compiled_plan.kernel_type != self.kernel_desc.kernel_type:
                raise ValueError("Compiled plan does not match the kernel type.")
            if not compiled_plan.supports_shape(preferred):
                raise ValueError("The preferred shape exceeds the compiled mesh bounds.")
            compiled_plan.validate_tensors(self.kernel_desc)
        self._preferred_ccg_mesh_shape = preferred
        self._compiled_plan = compiled_plan
        return self

    @property
    def compiled_plan(self) -> CompiledKernelPlan | None:
        return self._compiled_plan

    @property
    def has_compiled_plan(self) -> bool:
        return self._compiled_plan is not None

    def validate_execution_shape(self, shape):
        """Validate a runtime mesh without looking up a compiled assignment."""
        shape = _plan_shape(shape)
        if self._compiled_plan is None:
            raise ValueError("Kernel has no compiled command groups; finalize the graph with a device target.")
        if not self._compiled_plan.supports_shape(shape):
            raise ValueError(f"Execution shape {shape} exceeds compiled mesh bounds.")

    def place(self, ccg_tile_mesh: np.ndarray, *, allow_runtime_remap: bool = False):
        """Store a physical mesh; only the scheduler may remap to another device."""
        mesh = _validated_ccg_mesh(ccg_tile_mesh, "physical CCG mesh")
        if (self._compile_target is not None and not allow_runtime_remap
                and not self._compile_target.contains_physical_mesh(mesh)):
            raise ValueError("The physical CCG mesh is outside the compilation target.")
        self._ccg_tile_mesh = mesh
        return self

    def unplace(self):
        self._ccg_tile_mesh = None

    @property
    def ccg_tile_mesh(self) -> np.ndarray | None:
        return self._ccg_tile_mesh

    @property
    def is_placed(self) -> bool:
        return self._ccg_tile_mesh is not None

    @property
    def fixed_core_count(self) -> int | None:
        return None if self._preferred_ccg_mesh_shape is None else math.prod(self._preferred_ccg_mesh_shape)

    @property
    def preferred_ccg_mesh_shape(self) -> tuple[int, int] | None:
        return self._preferred_ccg_mesh_shape

    def __repr__(self):
        _mapping = ("" if self.fixed_core_count is None else
                    f", fixed_core_count={self.fixed_core_count}, "
                    f"preferred_shape={self._preferred_ccg_mesh_shape}")
        _placement = ", is_placed=False"
        if self.is_placed:
            _placement = (f", n_ccg_tiles={self.ccg_tile_mesh.size}, "
                          f"ccg_tile_mesh_shape={self.ccg_tile_mesh.shape}")
        return f"Kernel(type={self.kernel_desc.kernel_type.name}{_mapping}{_placement})"


class MeshDeviceCompiledWorkload:
    def __init__(self, compile_target: MeshDeviceCompileTarget | None = None):
        self._compile_target = compile_target
        self._tensor_stats_map: dict[str, MeshDeviceCompiledTensorStats] = {}
        self._kernel_stats_map: dict[str, MeshDeviceCompiledKernelStats] = {}

        self._warmup_actions: list[MeshDeviceCompiledAction] = []
        self._main_actions: list[MeshDeviceCompiledAction] = []

        self._tensor_obj_to_id_map: dict[int, str] = {}

    def add_tensor_stats(self, tensor_id: str, tensor_desc: MeshTensorDescriptor):
        if tensor_id in self._tensor_stats_map:
            raise ValueError(f"Tensor ID '{tensor_id}' already exists in the workload.")

        self._tensor_stats_map[tensor_id] = MeshDeviceCompiledTensorStats(tensor_desc=tensor_desc)
        self._tensor_obj_to_id_map[id(tensor_desc)] = tensor_id

    def add_kernel_stats(self, kernel_id: str, kernel_desc: MeshKernelDescriptor):
        if kernel_id in self._kernel_stats_map:
            raise ValueError(f"Kernel ID '{kernel_id}' already exists in the workload.")

        self._kernel_stats_map[kernel_id] = MeshDeviceCompiledKernelStats(kernel_desc=kernel_desc, compile_target=self._compile_target)

    def get_tensor_stats(self, tensor_id: str | MeshTensorDescriptor) -> MeshDeviceCompiledTensorStats:
        if isinstance(tensor_id, MeshTensorDescriptor):
            tensor_id = self.get_tensor_id(tensor_id)
        if tensor_id not in self._tensor_stats_map:
            raise ValueError(f"Tensor ID '{tensor_id}' does not exist in the workload.")

        return self._tensor_stats_map[tensor_id]

    def get_kernel_stats(self, kernel_id: str) -> MeshDeviceCompiledKernelStats:
        if kernel_id not in self._kernel_stats_map:
            raise ValueError(f"Kernel ID '{kernel_id}' does not exist in the workload.")

        return self._kernel_stats_map[kernel_id]

    def get_tensor_id(self, tensor_ptr: int | MeshTensorDescriptor) -> str:
        if isinstance(tensor_ptr, MeshTensorDescriptor):
            tensor_ptr = id(tensor_ptr)
        tensor_id = self._tensor_obj_to_id_map.get(tensor_ptr, None)
        if tensor_id is None:
            raise ValueError("The provided MeshTensorDescriptor does not exist in the workload.")
        return tensor_id

    def is_tensor_desc_included(self, tensor_desc: MeshTensorDescriptor) -> bool:
        return id(tensor_desc) in self._tensor_obj_to_id_map

    @property
    def compile_target(self) -> MeshDeviceCompileTarget | None:
        return self._compile_target

    @property
    def tensor_stats_map(self) -> dict[str, MeshDeviceCompiledTensorStats]:
        return self._tensor_stats_map

    @property
    def kernel_stats_map(self) -> dict[str, MeshDeviceCompiledKernelStats]:
        return self._kernel_stats_map

    @property
    def warmup_actions(self) -> list[MeshDeviceCompiledAction]:
        return self._warmup_actions

    @property
    def main_actions(self) -> list[MeshDeviceCompiledAction]:
        return self._main_actions


class MeshDeviceCompiler(ABC):
    """Fuse a logical graph, compile kernel stages, and emit runtime actions."""

    def __init__(self, enable_fusion: bool = True, manual_ccg_tile_mesh: np.ndarray = None,
                 *, max_commands_per_chunk: int = 8):
        if not isinstance(enable_fusion, bool):
            raise TypeError("enable_fusion must be a boolean.")
        if manual_ccg_tile_mesh is not None:
            manual_ccg_tile_mesh = _validated_ccg_mesh(
                manual_ccg_tile_mesh, "manual_ccg_tile_mesh")

        self.max_commands_per_chunk = _plan_integer(max_commands_per_chunk, "max_commands_per_chunk", 1)
        self.enable_fusion = enable_fusion
        self.manual_ccg_tile_mesh = None if manual_ccg_tile_mesh is None else manual_ccg_tile_mesh.copy()

        self._kernels: list[MeshKernelDescriptor] = []

    def _select_kernel_mapping(self, kernel_desc, compile_target, manual_shape,
                               *, sizing_policy: str | None = None):
        """Supply hardware rates for every compiler, with an optional policy override."""
        device = compile_target.device_desc.device
        memory = device.mem_context
        options = {} if sizing_policy is None else {"sizing_policy": sizing_policy}
        return select_kernel_mapping(
            kernel_desc, compile_target, manual_shape,
            ccg_tile_mesh=(compile_target.ccg_tile_mesh
                           if self.manual_ccg_tile_mesh is None else self.manual_ccg_tile_mesh),
            ccg_ops_per_seconds=device.ccg_context.config.ops_per_seconds,
            # This value already sums all DMA channels. Convert bytes/cycle
            # to bytes/second once, using the configured memory clock.
            dma_bw=memory.peak_bandwidth_per_cycle * memory.config.processor_clock_freq,
            **options)

    ###########################################################################
    # Public Compiler Interface
    ###########################################################################

    def add_kernel(self, kernel_desc: MeshKernelDescriptor):
        if not isinstance(kernel_desc, MeshKernelDescriptor):
            raise TypeError("kernel_desc must be an instance of MeshKernelDescriptor.")
        self._kernels.append(kernel_desc)

    def finalize(self, workload: MeshDeviceCompiledWorkload, device_desc: MeshDeviceDescriptor,
                 *, domain_ccg_tile_mesh=None):
        """Explicitly complete a graph-only result before submitting it to runtime."""
        if workload.compile_target is not None:
            raise ValueError("Only graph-only workloads need compiler finalization.")
        target = MeshDeviceCompileTarget(device_desc, domain_ccg_tile_mesh)
        if (self.manual_ccg_tile_mesh is not None
                and not target.contains_physical_mesh(self.manual_ccg_tile_mesh)):
            raise ValueError("The manual placement is outside the compilation target.")
        prepared = []
        for stats in workload.kernel_stats_map.values():
            pending = copy.copy(stats)
            pending._compile_target = target
            if stats.is_placed and not target.contains_physical_mesh(stats.ccg_tile_mesh):
                raise ValueError("The manual placement is outside the compilation target.")
            shape = tuple(stats.ccg_tile_mesh.shape) if stats.is_placed else None
            preferred = self._select_kernel_mapping(stats.kernel_desc, target, shape)
            pending.configure_mapping(preferred,
                                      max_commands_per_chunk=self.max_commands_per_chunk)
            prepared.append((stats, pending))
        # Nothing changes until every kernel has a valid plan.
        for stats, pending in prepared:
            stats._compile_target = target
            stats._preferred_ccg_mesh_shape = pending.preferred_ccg_mesh_shape
            stats._compiled_plan = pending.compiled_plan
        workload._compile_target = target
        return workload

    def compile(self, device_desc: MeshDeviceDescriptor | None = None, *,
                domain_ccg_tile_mesh: np.ndarray | None = None
                ) -> MeshDeviceCompiledWorkload:
        """Compile with optional architectural and known-domain information.

        Direct calls without a device target explicitly defer sizing: they
        leave fixed_core_count unset instead of inventing a physical mesh.
        """
        if device_desc is None:
            if domain_ccg_tile_mesh is not None:
                raise ValueError("A compilation domain requires device_desc.")
            compile_target = None
        else:
            compile_target = MeshDeviceCompileTarget(
                device_desc, domain_ccg_tile_mesh)
        if (self.manual_ccg_tile_mesh is not None and compile_target is not None
                and not compile_target.contains_physical_mesh(
                    self.manual_ccg_tile_mesh)):
            raise ValueError("The manual CCG mesh is outside the compilation target.")
        consumers = {id(tensor): 0 for kernel in self._kernels for tensor in kernel.input_tensors + kernel.output_tensors}
        for kernel in self._kernels:
            for tensor in kernel.input_tensors:
                consumers[id(tensor)] += 1
        kernels = []
        for original in self._kernels:
            kernel_desc = copy.copy(original)
            kernel_desc.input_tensors = list(original.input_tensors)
            kernel_desc.output_tensors = list(original.output_tensors)
            kernel_desc.kernel_kwargs = dict(original.kernel_kwargs)
            if self.enable_fusion and kernel_desc.kernel_type == MeshKernelType.ELEMENTWISE and kernel_desc.get_kwargs("operation") != "bilinear_resize" and kernel_desc.enable_fusion and kernels:
                previous = kernels[-1]
                internal = previous.output_tensors[0] if len(previous.output_tensors) == 1 else None
                output = kernel_desc.output_tensors[0] if len(kernel_desc.output_tensors) == 1 else None
                supported = previous.kernel_type in (MeshKernelType.LINEAR, MeshKernelType.REDUCTION) or previous.kernel_type == MeshKernelType.CONV2D and previous.get_kwargs("operation") == "conv2d" or previous.kernel_type == MeshKernelType.ELEMENTWISE and previous.get_kwargs("operation") != "bilinear_resize" and previous.enable_fusion
                tensors = previous.input_tensors + kernel_desc.input_tensors + ([internal, output] if internal is not None and output is not None else [])
                can_fuse = supported and internal is not None and output is not None and any(tensor is internal for tensor in kernel_desc.input_tensors) and consumers[id(internal)] == 1 and not any(tensor.is_view or tensor.storage_desc.is_persistent for tensor in tensors) and not internal.fusion_barrier and not output.fusion_barrier and internal.tensor_type == MeshTensorType.INTERMEDIATE and output.tensor_type == MeshTensorType.INTERMEDIATE and internal.reserved_shape == internal.shape and output.reserved_shape == output.shape and output not in previous.input_tensors + kernel_desc.input_tensors and (internal.shape, internal.tile_shape, internal.dtype) == (output.shape, output.tile_shape, output.dtype)
                if can_fuse:
                    fused_ops = kernel_desc.get_required_kwargs("ops_per_element")
                    if previous.kernel_type == MeshKernelType.ELEMENTWISE:
                        previous.set_kwargs(ops_per_element=previous.get_required_kwargs("ops_per_element") + fused_ops)
                    else:
                        previous.set_kwargs(extra_ops_per_output_element=previous.get_kwargs("extra_ops_per_output_element", default=0.0) + fused_ops)
                    previous.input_tensors.extend(tensor for tensor in kernel_desc.input_tensors if tensor is not internal and all(tensor is not existing for existing in previous.input_tensors))
                    previous.output_tensors[0] = output
                    previous.fused_operations += (original,)
                    continue
            kernels.append(kernel_desc)

        workload = MeshDeviceCompiledWorkload(compile_target=compile_target)
        kernel_cnt = 0
        tensor_cnt = 0
        tensor_obj_ref_cnt = {}

        # STEP 1: Compile all kernels and tensors, and register them in the workload
        for kernel_desc in kernels:
            # 1-1: register kernel descriptor
            new_kernel_id = f"kernel.{kernel_cnt}"
            kernel_cnt += 1
            workload.add_kernel_stats(new_kernel_id, kernel_desc)
            if self.manual_ccg_tile_mesh is not None:
                workload.get_kernel_stats(new_kernel_id).place(self.manual_ccg_tile_mesh.copy())

            # 1-2: register tensor descriptors (skip duplicate descriptors)
            for tensor_desc in kernel_desc.input_tensors + kernel_desc.output_tensors:
                if tensor_desc.is_view and not workload.is_tensor_desc_included(tensor_desc.storage_desc):
                    new_tensor_id = f"tensor.{tensor_cnt}"
                    tensor_cnt += 1
                    workload.add_tensor_stats(new_tensor_id, tensor_desc.storage_desc)
                if not workload.is_tensor_desc_included(tensor_desc):
                    new_tensor_id = f"tensor.{tensor_cnt}"
                    tensor_cnt += 1
                    workload.add_tensor_stats(new_tensor_id, tensor_desc)
        for kernel_desc in kernels:
            for tensor_desc in kernel_desc.input_tensors:
                tensor_obj_ref_cnt[tensor_desc.storage_id] = tensor_obj_ref_cnt.get(tensor_desc.storage_id, 0) + 1

        # Size the final descriptors after fusion, before emitting any actions.
        # Explicit physical pre-placement remains authoritative for mesh size.
        if compile_target is not None:
            manual_shape = (None if self.manual_ccg_tile_mesh is None else
                            tuple(self.manual_ccg_tile_mesh.shape))
            for kernel_stat in workload.kernel_stats_map.values():
                preferred = self._select_kernel_mapping(
                    kernel_stat.kernel_desc, compile_target, manual_shape)
                kernel_stat.configure_mapping(preferred,
                                              max_commands_per_chunk=self.max_commands_per_chunk)

        # STEP 2: Generate the action sequence for the workload
        _placed_tensors = set()

        # 2-1: WARMUP >> Place all weight tensors (usually, they are placed in the device memory before the workload execution)
        for tensor_id, tensor_stat in workload.tensor_stats_map.items():
            tensor_desc = tensor_stat.tensor_desc
            if tensor_desc.tensor_type == MeshTensorType.WEIGHT:
                workload.warmup_actions.append(MeshDeviceCompiledAction.place_tensor(tensor_id=tensor_id))
                _placed_tensors.add(tensor_id)

        # 2-2: MAIN >> Run all kernels in the order they were added
        for kernel_id, kernel_stat in workload.kernel_stats_map.items():
            kernel_desc = kernel_stat.kernel_desc
            kernel_place_tensor_ids = []
            kernel_release_tensor_ids = []

            # Place intermediate tensors if they haven't been placed yet
            for tensor_desc in kernel_desc.input_tensors + kernel_desc.output_tensors:
                storage_desc = tensor_desc.storage_desc
                tensor_id = workload.get_tensor_id(storage_desc)

                if tensor_id not in _placed_tensors:
                    # workload.main_actions.append(MeshDeviceCompiledAction.place_tensor(tensor_id=tensor_id))
                    kernel_place_tensor_ids.append(tensor_id)
                    _placed_tensors.add(tensor_id)

            for tensor_desc in kernel_desc.input_tensors:
                tensor_obj_ref_cnt[tensor_desc.storage_id] -= 1
            releasable = {tensor_desc.storage_desc for tensor_desc in kernel_desc.input_tensors + kernel_desc.output_tensors if tensor_obj_ref_cnt.get(tensor_desc.storage_id, 0) == 0}
            for tensor_desc in releasable:
                tensor_id = workload.get_tensor_id(tensor_desc)
                if tensor_desc.tensor_type != MeshTensorType.WEIGHT and not tensor_desc.is_persistent and tensor_id in _placed_tensors:
                    kernel_release_tensor_ids.append(tensor_id)
                    _placed_tensors.remove(tensor_id)

            # Run the kernel
            workload.main_actions.append(MeshDeviceCompiledAction.run_kernel(
                kernel_id=kernel_id,
                place_tensor_ids=kernel_place_tensor_ids,
                release_tensor_ids=kernel_release_tensor_ids
            ))

        return workload
