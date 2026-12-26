[Go back to top page](./readme.md)

## 5. Code Explanation

This section explains the scheduling software implemented in `srcs/neuromta/system/software/utils` and `srcs/neuromta/system/software/implementation`. It covers the shared descriptors, compiler, runtime, scheduler, and the Sequential, Preemptive, Virtual, and Spatial implementations. Hardware internals, application APIs in other directories, experiment scripts, and profiling implementations are outside this section's source-analysis scope.

The main ownership rules are:

- The **compiler** determines reference CCG sizing and generates shared Group programs with compact invocation ranges. Their recipes specify LD/EX/ST work, ordered Chunk boundaries, and relative buffer locations; they have no core owner.
- The **runtime implementation** decides tensor storage, orders and maps whole command groups to a selected mesh, resolves tile addresses, and assembles execution and optional DRAM prefetch.
- The **scheduler** selects ready kernels and their physical CCG meshes, subject to memory and ownership constraints. Spatial selects one mesh from existing pressure, freezes Group ownership, and estimates its contribution from Program geometry. After committing the entire selected batch's tensor/CCG placements, the common finalizer builds executable MeshKernels before returning scheduled actions.
- The **public runtime** manages workload eligibility, dispatch, arrivals, completion, and resource release.

A compiled program, a tensor storage layout, a physical kernel placement, and a group-to-core assignment are separate objects. `CompiledKernelPlan.programs` stores shared address-free Group programs and `launches` stores their repeated call ranges. Changing the physical mesh redistributes whole calls at runtime; it does not recompile a program or split its internal state between cores. Concrete command groups exist only during materialization.

### 5.1 Source-Code Structure

```text
srcs/neuromta/system/software/
├── utils/
│   ├── __init__.py       # Re-exports descriptor/kernel/compiler/scheduler/runtime APIs
│   ├── descriptor.py     # Logical tensors/kernels, memory layouts, device description
│   ├── kernel.py         # Validated kernel descriptor factories
│   ├── compiler.py       # Compiler interface, compile target, compiled workload/stats
│   ├── compiler_lib.py   # Sizing, shared Group programs, call ranges and operand generation
│   ├── runtime.py        # Public runtime and observable workload/kernel state
│   ├── runtime_utils.py  # Tensor allocation, group mapping, binding, prefetch, materializer/executors
│   └── scheduler.py      # Scheduling context, ordering hooks, physical reservation
└── implementation/
    ├── __init__.py       # Empty package initializer
    ├── _common.py        # FCFS, FRFCFS, and round-robin ordering policies
    ├── sequential.py    # One active workload at a time
    ├── preemptive.py    # Kernel-boundary sharing with one active kernel
    ├── virtual.py       # One active workload per static resource domain
    ├── spatial.py       # Spatial compiler, scheduler, runtime, configuration
    └── spatial_utils.py # Geometry pressure, physical placement, admission, commit
```

The public Spatial interface is imported directly from `implementation.spatial`. Internal mapping and execution helpers are imported from `implementation.spatial_utils` and `utils.runtime_utils`; they are not exported by `utils.runtime.__all__`.

```mermaid
flowchart TD
    A[Kernel descriptors] --> B[Compiler: fusion and logical work planning]
    B --> C[Compiled workload: actions, preferred mesh, shared programs and call ranges]
    C --> D[Runtime: submit and workload eligibility]
    D --> E[Materializer: collect actions]
    E --> F[Scheduler: ready ordering and physical placement]
    F --> P{Scheduling path}
    P -->|Sequential / Preemptive / Virtual| Q[Commit tensor and CCG placements]
    Q --> G[Shared builder: map calls, expand Groups, bind, prefetch, merge]
    P -->|Spatial| R[Select mesh and plan tensor storage]
    R --> S[Freeze Group mapping and estimate Program geometry pressure]
    S --> T[Commit selected subset tensor and CCG reservations]
    T --> G
    G --> H[Validate or register prepared MeshKernel]
    H --> I[Materializer: validate prepared object and assemble HostJob]
    I --> J[Runtime: dispatch and execution notifications]
    J --> K[Runtime: observe arrivals and completions]
    K --> D
```

The loop is event driven. A workload arrival can trigger scheduling while other kernels remain active. A completed kernel releases its CCGs before the scheduler handles its completion notification. Scheduling does not invoke compilation.

Every scheduler commits the selected batch's tensor/CCG placements before the shared finalizer builds executors and reserves optional prefetch storage. Spatial first accounts estimated traffic from Program geometry using private placements and a frozen Group partition. The finalizer reuses this partition. Preparation issues no simulated traffic; the exact prepared MeshKernel is retained through HostJob creation.

### 5.2 Classes and Functions

#### 5.2.1 Descriptors and Compiler

**Sources:** [descriptor.py](../../../../srcs/neuromta/system/software/utils/descriptor.py), [kernel.py](../../../../srcs/neuromta/system/software/utils/kernel.py), [compiler.py](../../../../srcs/neuromta/system/software/utils/compiler.py), [compiler_lib.py](../../../../srcs/neuromta/system/software/utils/compiler_lib.py).

##### A. Logical descriptors and kernel factories

| Type | Responsibility |
| --- | --- |
| `MeshTensorDescriptor` | Describes logical and reserved shapes, tile shape, dtype, preferred memory, weight/intermediate classification, persistent state identity, and storage/view relationships. It does not allocate memory. |
| `MeshTensorType` | Distinguishes `WEIGHT` and `INTERMEDIATE`. Persistent state is expressed separately by a tensor's `persistent_state_id`. |
| `MeshTensorTileLayout` | Specifies tile enumeration order through row-major, column-major, and blocked layouts. This is distinct from the bank-level `TensorMemoryLayout`. |
| `MeshKernelDescriptor` | Holds kernel type, input/output tensor lists, operator parameters, fusion settings, base input count, and fused-operation metadata. `set_kwargs()`, `get_kwargs()`, and `get_required_kwargs()` manage its parameters. |
| `MeshKernelType` | Enumerates `LINEAR`, `CONV2D`, `ELEMENTWISE`, `REDUCTION`, `SDPA`, and `MEMCOPY`. Pooling uses the Conv2d family with an operation parameter. |
| `MeshDeviceDescriptor` | Exposes the device CCG/DMA meshes, per-core throughput in **ops/second**, per-core compute tile dimensions, and per-bank memory bandwidth. |

`MeshTensorDescriptor` exposes `tile_grid_shape` and `reserved_tile_grid_shape`, logical/reserved size and element-count methods, and tile enumeration through `get_tile_coords()`. Memory preferences are set with `to_local_cache()` and `to_device_memory()`; `as_weight()`, `as_intermediate()`, and `as_persistent()` set lifetime-related properties.

Views share `storage_desc` and `storage_id` with their root allocation. `bind_view()`, `tile_affine_view()`, and `map_tile_coord_to_storage()` describe and resolve supported logical transformations. `requires_view_materialization` identifies views requiring explicit work. View metadata changes logical addressing; it does not create an independent tile-address table.

`kernel.py` creates validated `MeshKernelDescriptor` objects:

| Factory | Descriptor contents |
| --- | --- |
| `MESH_KERNEL_LINEAR()` | Input/weight/output compatibility, transpose settings, optional bias, and operation factors. |
| `MESH_KERNEL_CONV2D()` | Convolution shapes, groups, kernel size, stride, padding, and dilation. |
| `MESH_KERNEL_POOL2D()` | Pooling parameters represented through the Conv2d kernel family. |
| `MESH_KERNEL_ELEMENTWISE()` | Elementwise operands and configured scalar operations per output element. |
| `MESH_KERNEL_REDUCTION()` | Input/output reduction geometry and operation factors. |
| `MESH_KERNEL_SDPA()` | Q/K/V and optional mask, head grouping, causal behavior, query/KV chunk sizes, and per-head parallelism bounds. |
| `MESH_KERNEL_MEMCOPY()` | Source/destination payloads, partial traffic sizes, optional metadata traffic, and gather settings. |

The private `_validate_tensor()`, `_validate_operation_factor()`, `_normalize_spatial_pair()`, and `_normalize_padding()` functions validate and normalize factory arguments. These factories do not create runtime jobs or choose physical memory banks.

##### B. Compiled workload and kernel metadata

| Class | Important state and methods |
| --- | --- |
| `MeshDeviceCompileTarget` | Snapshots the permitted device/domain mesh, per-CCG LD/ST buffer sizes, compute tile shape, and alignment. `ld_slot_size`/`st_slot_size` are half-buffer capacities. `contains_physical_mesh()` checks a contiguous rectangle; `validate_compiled_plan()` checks architecture and shape compatibility. |
| `MeshDeviceCompiledWorkload` | Stores the compile target, tensor/kernel stats maps, tensor-object-to-ID registry, and warmup/main action lists. `add_tensor_stats()`/`add_kernel_stats()` register entries; lookup methods accept the corresponding IDs, with tensor lookup also accepting descriptors. |
| `MeshDeviceCompiledTensorStats` | Stores `tensor_desc` and an optional `TensorPlacementDescriptor` in `_tile_placement`. `place()` validates geometry; `unplace()` detaches storage. `resolve_tile()` and `stats[coord]` calculate a tile address through view/root geometry and the placement descriptor. |
| `MeshDeviceCompiledKernelStats` | Stores compiler-owned `preferred_ccg_mesh_shape` and `compiled_plan` separately from optional physical `ccg_tile_mesh`. Its `fixed_core_count` is derived from the preferred area; it stores no per-shape work variants. |
| `MeshDeviceCompiledAction` | Encodes `PLACE_TENSOR` or `RUN_KERNEL`. A kernel action carries its kernel ID and tensor placement/release ID lists. |

`MeshDeviceCompiledKernelStats.configure_mapping(preferred_ccg_mesh_shape, *, compiled_plan=None, max_commands_per_chunk=8)` validates one positive-integer preferred shape. With a compile target, it generates a compact plan unless one is supplied. It checks plan type, compact structure, architectural compatibility, kernel family, preferred bounds, and the tensor geometry/alias snapshot before publishing the preferred shape and plan atomically. It does not expand every call or inspect every concrete transfer here; flat tile indices and transfer byte extents are resolved and checked during runtime binding. Without a target it can record a graph-only preferred shape, but cannot attach an executable plan. Experimental manual placement must match the preferred shape.

`fixed_core_count` is a read-only property calculated from `preferred_ccg_mesh_shape`; it returns `None` when no preferred shape is configured. There is no stored shape whitelist or shape-to-variant dictionary. `compiled_plan.mesh_bounds` holds architectural limits, while runtime helpers generate temporary placement shapes. `validate_execution_shape()` checks architectural compatibility and accepts positive integer dimensions for ordinary placement and capacity fallback. `place()` records physical IDs and `unplace()` removes physical placement without changing preferred demand or the compiled plan. Internal reservation can authorize remapping with `allow_runtime_remap=True` after domain checks.

##### C. Compiler interface and compilation flow

| API | Behavior |
| --- | --- |
| `MeshDeviceCompiler(enable_fusion=True, manual_ccg_tile_mesh=None, *, max_commands_per_chunk=8)` | Configures fusion, an optional physical mesh, and a positive per-chunk command-count limit. |
| `add_kernel(kernel_desc)` | Appends a validated kernel descriptor to the ordered workload. |
| `compile(device_desc=None, *, domain_ccg_tile_mesh=None)` | Produces a compiled workload. A device target enables sizing and command-group compilation. Without a target, the result contains the graph/actions but no executable plans. A domain mesh requires a device description. |
| `finalize(workload, device_desc, *, domain_ccg_tile_mesh=None)` | Explicitly attaches target-dependent mappings and plans to a graph-only workload. Prepares every kernel before publishing the changes; accepts only workloads without a compile target. |
| `_select_kernel_mapping(...)` | Internal subclass hook supplying hardware rates and optional sizing policy to `select_kernel_mapping()`. |

Compilation proceeds as follows:

1. Copy kernel descriptors and their mutable input/output/parameter containers.
2. Fuse eligible adjacent elementwise work into supported producers. Fusion requires a single-consumer intermediate, compatible output geometry/dtype, no applicable fusion barrier, and no view/persistent-state dependency in the fused operands. Extra operands and operation counts become part of the producer descriptor.
3. Register final kernels and tensors, including root storage needed by views.
4. For targeted compilation, select each kernel's preferred shape and call `configure_mapping()` to generate shared Group programs, invocation ranges and architectural bounds. This step assigns no Group call to a logical or physical core and creates no concrete Command array for all calls.
5. Emit weight placement actions into `warmup_actions`.
6. Emit ordered `RUN_KERNEL` main actions with root-storage placement and last-use release lists. Weights and persistent state are retained for explicit lifecycle management.

The runtime requires executable plans at `submit()`. It does not finalize graph-only workloads or rebuild plans during dispatch.

##### D. Offline sizing helpers

`select_kernel_mapping()` returns a single `(height, width)` preferred shape. Its default policy is `arithmetic_intensity`.

| Policy | Count selection |
| --- | --- |
| `largest_useful` | Largest available integer-rectangle area within the logical work budget. |
| `efficiency_knee` | Uses half the logical tile budget, rounded upward, before selecting the largest legal area. This is a tile-budget heuristic, not a measured throughput knee. |
| `arithmetic_intensity` | Selects the smallest available legal area reaching `AI × dma_bw / ccg_ops_per_seconds`, or the largest useful area when that target cannot be reached. A zero-compute kernel selects the smallest area. |

An explicit manual shape determines the count and preferred shape. The available `ccg_tile_mesh` must lie inside the compilation target. `ccg_ops_per_seconds` is the **per-CCG scalar operation rate**; `dma_bw` is aggregate DMA bandwidth in **bytes/second**. `_select_kernel_mapping()` supplies both from the target device, converting aggregate bytes/cycle to bytes/second once.

Sizing enumerates every positive integer height and width inside the compilation domain. A `6x4` domain can use all 24 CCGs when the useful-work budget permits. Candidate shapes are temporary search data and only one preferred shape is stored. `CompiledKernelPlan.supports_shape()` separately checks architectural bounds; passing that check alone does not authorize a shape under a scheduler's sizing policy.

`kernel_work_and_io()` computes MACs, scalar operations, and logical operand bytes. A MAC contributes two scalar operations. Fused work and boundary-valid operations are included; the byte count assumes each logical operand is counted once, rather than predicting physical reuse, routing, or synchronization. `kernel_arithmetic_intensity()` divides scalar operations by those bytes.

`_work_grid()` selects axes for sizing: output tiles for Linear/Conv2d/Elementwise, input tiles for Reduction, copy payload tiles for MemCopy, and fitted head/query-block parallelism for SDPA. `_shape_key()` first penalizes overpartitioned axes, includes Linear/Conv2d operand replication, then compares logical and domain aspect ratios. Reduction execution still owns complete outputs, so reserving a large mesh does not guarantee useful work on every CCG.

Other sizing helpers include `_validated_ccg_mesh()`, `_plan_shape()`, `_positive_rate()`, `_tensor_grid()`, `_memcopy_payload()`, `_sdpa_grid()`, and `select_sdpa_chunks()`. `_plan_shape()` validates two positive integer dimensions, rejecting booleans. `runtime_mesh_shapes(stats, area, bounds, *, ranking_bounds=None)` creates transient equal-area rectangles using all valid integer factor pairs. The original area ranks the preferred shape first, then Manhattan distance and shape tuple. Smaller areas use `_shape_key()`; optional `ranking_bounds` supplies runtime domain dimensions for its aspect term. Common Sequential/Preemptive/Virtual placement uses this helper. Spatial uses its separate area-ranked rectangle enumeration. `compiled_mapping_id()` identifies the executor family without a per-shape table.

##### E. Compact plan, programs, and Group calls

`compiler_lib.py` separates the stored compiled plan from its temporary executable expansion:

```text
MeshDeviceCompiledKernelStats
├── preferred_ccg_mesh_shape                 # Compiler demand; no physical IDs
└── CompiledKernelPlan
    ├── programs                            # Shared kernel-specific recipes
    │   ├── input/output _TensorLayout snapshots
    │   └── Operand rules and internal packet/Chunk repetitions
    ├── launches: tuple[GroupRange, ...]      # Repeated calls to those recipes
    ├── _group_ends, group_count             # Prefix counts for virtual Group IDs
    └── Target limits and BufferLayout

One selected Group ID
    ↓ runtime materialize_group(group_id)
CompiledCommandGroup                         # Temporary concrete expansion
└── chunks: tuple[CompiledCommandChunk, ...]
    └── commands: tuple[CompiledCommand, ...]
        └── Concrete TileRef / BufferRef operands
```

A **program** is a shared recipe. A **Group** is one independent invocation of that recipe and is the runtime's indivisible scheduling unit. A program can serve many Groups, and one kernel can contain several programs for different input-split, boundary, or alias patterns. No per-shape work-assignment table or permanent concrete Group cache belongs to the plan.

`_TensorLayout` snapshots `shape`, `tile_shape`, `grid`, `tile_bytes`, a kernel-local `storage_index`, and optional `parent`/`view_kind`/`view_params`. Shared storage indices preserve input/output aliases without retaining tensor descriptors, global tensor IDs, or physical addresses. `input_coord()` projects broadcasts, `flat_index()` encodes logical coordinates, and `storage_coord()` follows the snapshot's view chain to root-storage coordinates. Physical placement remains a runtime decision.

`GroupRange(start_tile, tile_count, repeat_count, program_id=0)` encodes repeated calls. For repetition `r`:

```text
start = start_tile + r * tile_count
count = tile_count
body = programs[program_id]
```

`_append_launch()` combines adjacent calls when their program and count match. `_group_ends` stores cumulative repetition counts; `_launch()` locates a Group ID with binary search. `group_call()` returns `(start, count)`, and `group_program()` returns its body. These operations do not expand preceding Groups.

The meaning of a call's `start` and `count` depends on the program:

| Family | Invocation coordinates |
| --- | --- |
| Elementwise, Conv2d, Reduction | A consecutive span of logical output-tile ordinals in row-major traversal. |
| Linear | A span in the column-first sharing traversal: leading batch axes, output-column tile, then output-row tile. |
| SDPA | One query-block invocation (`count=1`) in `(batch, query_block, head)` traversal. One call can read/write several Q/output tiles and iterate many KV blocks. |
| MemCopy | A span of capacity-limited copy-batch ordinals. `unit_runs`/`unit_ends` map each batch to packet indices; exceptional alias-connected programs can use `selection` spans instead of the ordinary call span. |

For example, `GroupRange(0, 4, 3, 0)` calls program 0 with `(0, 4)`, `(4, 4)`, and `(8, 4)`. These are traversal ordinals and counts, not physical addresses or CCG IDs. A concrete command can process multiple tiles within one such call.

| `CompiledKernelPlan` member / method | Role |
| --- | --- |
| `kernel_type`, `programs`, `launches`, `group_count` | Kernel family, shared bodies, compact call ranges, and number of independent Group invocations. |
| `input_count`, `output_count` | Input-then-output tensor namespace sizes. The supported programs have at most one output; read-only MemCopy has none. |
| `mesh_bounds`, `work_grid` | Architectural rectangle bounds and logical sizing axes for runtime reshape ranking. They do not specify Group ownership. |
| `ld_buffer_size`, `st_buffer_size`, `compute_tile_shape`, `buffer_alignment` | Compilation-target buffer capacities, compute geometry, and required base alignment. The buffer sizes are target requirements, not merely the largest transfer in one call. |
| `buffer_layout` | `BufferRegion` → `BufferLayout`, describing actual streaming strides and the private-state arena inside each reserved region. |
| `max_commands_per_chunk` | Positive command-count limit, default 8. |
| `max_cores_per_head` | SDPA execution constraint; `None` for other families. |
| `_test_params` | Diagnostic selections such as grouping mode or fitted SDPA Q/KV chunk sizes; not executable scheduling constraints. |
| `mapping_metadata(group_id, reference)` | Return transient `MappingMetadata` containing the reference input's locality box and an optional head key. |
| `group_metadata(group_id)` | Compute conservative root-storage input boxes and an optional scheduling key from geometry. No Commands, packets, tile sets or repeated Chunk recipes are expanded. Execution lifetimes/diagnostics are empty and Chunk count is unspecified. |
| `materialize_group(group_id)` | Expand one call into a caller-owned `CompiledCommandGroup`. Each call creates a fresh result; there is no persistent expansion cache. |
| `iter_groups()` | Explicitly expand Groups in launch order. This is useful for inspection; normal runtime preparation expands assigned IDs instead. |
| `output_tile_indices(group_id)` | Enumerate logical output ownership without creating executable Commands. Used for producer sharding. |
| `supports_shape(shape)`, `iter_shapes()` | Check positive two-dimensional bounds or lazily enumerate integer rectangles. Scheduler policy and physical-mesh validation impose the remaining placement constraints. |

`GroupMetadata.input_regions` contains at most one `(root_coordinate_start, extent, conservative)` box per input. The box includes all potentially read tiles and may include holes; no tile-coordinate list is stored. `conservative=True` does not trigger exact enumeration. `MappingMetadata` selects a reference input's same box and the optional `(batch, head)` key. Group ordering uses the box origin and extent, including conservative boxes.

Each Program's `metadata()` calculates these boxes using tensor dimensions and the Group call. Elementwise projects broadcast axes; Linear projects M/N and compressed K bounds; Conv2d/Pooling bounds clipped receptive fields and grouped channels; Reduction appends the reduced axis; SDPA bounds Q, rounded causal/noncausal KV prefixes and mask broadcast; copies integrate compressed run endpoints, use whole-source boxes for gather, or project padding/reindex geometry. View boxes transform through reshape, permute, slice and expand using axis arithmetic. Reshape uses a flattened interval hull to include dimension carry. Metadata storage depends on input count and tensor rank, not tile/Command count. Queries can inspect compressed run records but never expand their repeat counts.

Exact streaming/state lifetimes and operation/byte diagnostics are constructed with concrete Groups during materialization. Runtime scheduling and prefetch never request their execution recipes to obtain access metadata. Planning is conservative: it can select unused source tiles, but all source regions are clipped to valid storage and canonical tensor placements remain unchanged.

`TensorTrafficEstimate` contains `tensor_index`, `direction` (`BufferAccess.READ` or `WRITE`), `transfer_bytes`, `unique_bytes`, a `(low, extent)` logical tile box in `region`, and `approximate`. The namespace remains inputs followed by output. These temporary records contain no physical core IDs or addresses, and no per-Group estimate cache is stored in the compiled plan. Transfer bytes count external loads/stores, including estimated reloads. Unique footprint is bounded by total transfer bytes; local buffers and STATE are excluded.

| Program | Geometry calculation |
| --- | --- |
| Elementwise | Output-span bounds, broadcast projection, exact projected tile count for regular spans, compressed input-split/load-mask reload factors, identical-input alias elimination. |
| Linear | Column-first output-span bounds, transpose and batch projection, independently rounded input/weight K ranges, compressed split coverage, bias/fused inputs. |
| Conv2d/Pooling | Clipped stride/dilation/padding receptive-field box, grouped channel ranges, filter/output-channel weight box and bounded split reload factor. This stencil approximation can differ from exact packet reuse. |
| Reduction | Non-reduced output span and compressed reduction interval; no external accumulator traffic. |
| SDPA | One query block and arithmetic valid KV prefix/chunk rounding, GQA projection and mask broadcast/reload. No KV-block loop. |
| MemCopy | Intersections of selected copy-batch spans with compressed packet runs; prefix-sum read/write byte counts, including partial/repeated/metadata transfers. Locality uses a full-tensor box and can be approximate even when byte counts are exact. |

Shared helpers `_traffic_span()`, `_traffic_project()`, `_traffic_record()` and `_traffic_aliases()` manipulate bounded geometry and input aliases. Estimation cost depends on Group calls, tensor rank and compressed recipe/run counts, rather than expanded Command count. Complicated views, split recipes and irregular regions are marked approximate. This is a scheduling heuristic, not an execution or bandwidth-utilization prediction.

##### F. Program generation and buffer layout

`compile_kernel_plan(kernel_desc, target, *, max_commands_per_chunk=8)` dispatches to the six family-specific generators. All use geometry and fixed integer loop rules, without an expression interpreter or a full `operations` dictionary.

1. Snapshot tensor geometry and alias/view relationships.
2. Choose independent work boundaries and input-packet sizes from the target CCG count and LD/ST capacities. General output batching starts with the smaller of `ceil(output_tile_count / target_CCG_count)` and the ST-slot tile capacity; LD unions and private-state requirements can reduce it further. This uses the compilation target, not the preferred mesh or runtime free-core count.
3. Create shared programs and coalesced call ranges directly. Regular cases use arithmetic footprint calculations; irregular tiling, views and aliases can require temporary tile scans, recipe classification, or ownership checks. Compression does not guarantee one program or one launch range for every kernel.
4. Build `BufferLayout` from the maximum required streaming and state spans, and enforce independent Group ownership. No physical CCG assignment or tensor bank allocation occurs here.

| Generator / program | Main stored rules and behavior |
| --- | --- |
| `compile_elementwise_plan()` / `ElementwiseProgram` | Broadcast projection and consecutive output batching. Identity/scalar inputs admit direct batch-size formulas. Oversized input unions use shared `input_steps` and `load_masks` recipes; `_split_chunks()` lowers that small recipe into `ChunkTemplate`s. |
| `compile_linear_plan()` / `LinearProgram` | Column-first output traversal, transpose and batch-broadcast rules, bias/fused operands, and optional repeated `LinearStepRange` K packets. Regular projections count footprints without enumerating every input tile; other geometries scan tile identities. |
| `compile_conv2d_plan()` / `Conv2dProgram` | Convolution/group/pooling geometry, valid receptive fields, fused inputs, and optional `ConvStepRange` contribution packets. `partition_key()` reuses equivalent split decisions during compilation. Receptive-field generation factors row/column sets; pooling work uses tile-level sample/first-reference counts. |
| `compile_reduction_plan()` / `ReductionProgram` | Last-axis reductions with optional `ReductionStepRange` packets. Each complete output and its accumulator remain inside one Group. Root layouts use arithmetic launch ranges; views can require tile scans. |
| `compile_sdpa_plan()` / `SDPAProgram` | One shared query-block body and an arithmetic invocation range. Buffer-fitting Q/KV chunks, causal KV prefixes, GQA head projection and mask rules determine the FlashAttention sequence. `SDPAChunks` generates its operation roles without storing every KV iteration. |
| `compile_memcopy_plan()` / `MemCopyProgram` | `CopyPacketRun` encodes repeated byte packets, partial transfers and metadata reads. `_copy_batches()` selects LD/ST-capacity-limited batches. `_copy_group_calls()` combines overlapping read/write alias components into one Group using batch spans, without first constructing Commands. |

The internal repetition records have kernel-specific units:

| Record | Fields and repeated quantity |
| --- | --- |
| `LinearStepRange` | `k_start`, `k_count`, `repeat_count`, `include_extras`: repeated K-tile packets, with a separate rule for attaching bias/fused inputs. |
| `ConvStepRange` | `contribution_start`, `contribution_count`, `repeat_count`, `include_extras`: repeated spans of atomic convolution/pooling contributions. |
| `ReductionStepRange` | `tile_start`, `tile_count`, `repeat_count`: repeated input-tile intervals along the reduction axis. |
| `CopyPacketRun` | `item_start`, `item_count`, `read_bytes`, `write_bytes`, `quantum`, `metadata_index`: equal-sized item transfers divided into bounded byte packets. `metadata_index=-1` selects payload addressing; a nonnegative value identifies a metadata input. |

MemCopy supports source-only and destination-only traffic as well as paired copies. Packet rules retain tensor-internal byte offsets and use a quantum bounded by the relevant tile sizes and LD/ST slot capacities. Its gather source index is a deterministic index formula in `MemCopyProgram.packet()`; the simulator does not read actual index-tensor values to implement data-dependent gather. Copy EX commands declare local reads/writes but have zero arithmetic work.

`BufferLayout(extent, stream_stride, alignment=1, state_size=0, state_blocks=0)` describes two streaming banks followed by a bounded private-state arena:

```text
[ STREAM slot 0 ][ STREAM slot 1 ][ STATE block 0 ][ STATE block 1 ] ...
       stride          stride          state_size       state_size
```

`CompiledKernelPlan.__init__()` aligns required streaming/state spans and derives how many state blocks fit in the remaining target capacity before constructing each `BufferLayout` value. `2 * stream_stride + state_size * state_blocks <= extent` must hold. `offset(ref, orientation, state_block)` resolves a relative buffer reference inside that region; it does not select a core's physical region base. LD and ST have separate layouts. Available private-state blocks limit runtime Group overlap, not Group-to-core mapping.

`PipelineChunks` compactly describes the ordinary split-input pipeline:

```text
LD(0)
[ LD(d), EX(d-1) ] for d = 1 .. N-1
EX(N-1)
ST
```

`max_commands_per_chunk=1` separates each middle pair into two Chunks. Otherwise LD of the next packet and EX of the preceding packet can share a Chunk while using opposite streaming slots. Empty LD commands still retain their place in the recipe. Elementwise's split-input recipe uses `CommandTemplate(kind, operand_loop, step_index)` and `ChunkTemplate(chunk_type, commands)`; `OperandLoop` selects input transfers, local-buffer accesses, or output transfers.

For general split accumulations, the first EX writes private ST state, intermediate EX commands update it, and the final EX reads it and writes a streaming output. SDPA retains Q and score scratch in LD STATE and online-softmax/output accumulation in ST STATE; K/V/mask data use alternating LD STREAM banks. STATE references do not ping-pong when the streaming orientation flips.

##### G. Concrete expansion and operand semantics

The concrete `CompiledCommandGroup` → `CompiledCommandChunk` → `CompiledCommand` hierarchy is created during execution preparation. Programs resolve fixed recipes using their call arguments; they do not rerun compiler sizing or physical placement.

- `ElementwiseProgram.materialize()` resolves its stored operand/Chunk templates.
- Linear, Conv2d and Reduction use `_resolve_pipeline_group(..., concrete=True)`.
- SDPA uses `_resolve_sdpa_group(..., concrete=True)` and its FlashAttention roles.
- MemCopy uses `_resolve_copy_group(..., concrete=True)`. An alias-connected Group can contain several batch sequences; these retain their original sequential order inside that Group.

The resolver paths also produce Group metadata. `_pack_coordinates()` identifies root-storage tiles and packs first-occurrence loads while preserving logical EX references to aliases. `_resolve_pipeline_group()` tracks the two slots' resident contents: a tile already at the same buffer offset/size in a slot need not be loaded again. LD and EX may share immutable `BufferRef` objects for the same local region. SDPA also reuses identical relative buffer references within its concrete Group. These are Group-local optimizations, separate from shared LOCAL_CACHE prefetch.

| Concrete type / field | Meaning |
| --- | --- |
| `TileRef(tensor_index, tile_index)` | Two address-free integers: input slots precede output slots, and `tile_index` is row-major within the selected logical tensor's tile grid. |
| `BufferRef(region, offset, size, slot=0, scope=STREAM, alignment=1)` | Relative local buffer region. `region` is LD or ST; `scope` is STREAM or STATE. STREAM uses logical slot 0/1; STATE uses logical slot 0 and a runtime-selected private block. Offset and size are bytes. |
| `TransferOperand(tile, buffer, tensor_byte_offset=0)` | Connects an external tile subregion to a local buffer. LD reads external→local; ST writes local→external. Transfer bytes are `buffer.size`. |
| `BufferOperand(buffer, access)` | EX-local READ, WRITE or READ_WRITE of a relative buffer; no external tile lookup is attached. |
| `CompiledCommand.kind`, `n_ops` | LD/EX/ST lane/direction and executable scalar operation count. Fractional EX work is preserved until emission applies `ceil()`. |
| `CompiledCommand.transfer_operands`, `buffer_operands` | Concrete operand tuples: LD/ST use transfers, EX uses local-buffer operands. An LD/ST can transfer several tiles and an EX can aggregate multiple tiled contributions. |
| `CompiledCommand.opcode` | Always initialized to `None`, reserved for future functionality verification, and not read or validated by the execution path. |
| `CompiledCommand._test_params` | Optional diagnostics such as MAC and SDPA valid-pair counts. These do not select execution behavior. |
| `CompiledCommand.buffer_refs` | Derived tuple selecting transfer buffers for LD/ST and explicit local buffers for EX. |
| `CompiledCommandChunk.chunk_type`, `commands` | Streaming orientation 0/1 and the tuple of commands allowed within one wave. Commands have no dependency field. |
| `CompiledCommandGroup.chunks`, `iter_commands()` | Ordered concrete Chunk tuple and its flat traversal; no duplicated flat command array. |
| `CompiledCommandGroup.input_regions`, `scheduling_key` | Actual LD root-coordinate boxes and optional `(batch, head)` execution constraint. |
| `CompiledCommandGroup.slot_lifetimes` | `(region, scope, logical_slot)` → inclusive first/last Chunk positions. Runtime merging uses these summaries without comparing every operand address. |
| `CompiledCommandGroup._test_params` | Diagnostic `n_ops`, `macs`, `read_bytes`, `write_bytes` totals before placement and shared prefetch. |

For `I` inputs, input `i` has tensor index `i` and the supported output has index `I`. Read-only copy plans have no output slot. Input/output aliases retain distinct logical namespace entries even when they share root storage. Views use logical tile indices and are resolved through the corresponding placement/view chain.

`TileRef`, `BufferRef`, operand records and concrete Chunks are frozen dataclasses; the command and Group containers are ordinary classes. Type annotations describe their fields but are not an exhaustive constructor-time validation of arbitrary hand-built commands. Operand tuples are variable length, and no binary encoder, operand-count width or fixed descriptor byte size is implemented. The stored representation is the shared recipe and call metadata, not all concrete operand tuples.

Dependency ordering is encoded by the recipe's Chunk boundaries. Chunks run sequentially with a complete join; LD/ST share one sequential memory lane while EX commands share one sequential compute lane inside each Chunk. The two lanes can overlap. The absence of dependencies inside a Chunk therefore permits concurrency across lanes; it does not create several physical compute engines. Runtime merging may overlap independent Groups' boundary Chunks when streaming lifetimes and private-state capacity permit it.

##### H. Validation boundaries and object lifetime

Validation has separate responsibilities:

| Entry point | Checks |
| --- | --- |
| Kernel factories and `compile_*_plan()` | Kernel geometry, legal recipes, minimum buffer fit, and independent output/storage ownership. `_validate_aliases()` / `_validate_sdpa_aliases()` reject unsupported cross-Group hazards; MemCopy places conflicting batch components inside one Group. |
| `CompiledKernelPlan.validate()` | Nonempty programs/calls, positive mesh bounds/alignment/Chunk limit, program kernel/input-count agreement, basic launch fields/program IDs, and buffer-layout capacity. It does not expand all Groups or walk a concrete command DAG. |
| `validate_tensors(descriptor)` | Re-snapshot input/output geometry and view/alias relationships and require every shared program to match. This is a geometry/namespace check, not a numerical functionality check or a replay of every transfer. |
| `validate_buffers(...)` / target `validate_compiled_plan()` | Reserved capacities, compute tile shape, alignment compatibility, plan type and target mesh bounds. |
| Runtime binding and prepared-kernel validation | Distinct physical IDs, allowed shapes/domains, placed tensors, tensor namespace and resolved transfer subregion extents; binding signatures and prefetch reservations must remain valid through HostJob construction. |

A compiled plan remains attached to kernel stats across executions and shapes. Mapping metadata and concrete Groups are transient query/build results. The shared builder keeps each assigned Group's expansion in one build-local dictionary so binding, prefetch-stage handling and Chunk merging reuse it. The resulting MeshKernel retains bound commands and executable waves; the compiled plan acquires no physical addresses or persistent expansion cache.

Diagnostics are separate from executable fields. Sizing, mapping constraints, buffer compatibility, prefetch and execution do not use `_test_params` to decide behavior. Clearing diagnostic dictionaries does not remove `work_grid`, `max_cores_per_head`, slot lifetimes or address bindings. Group operation/byte totals are computed during materialization; geometry-only metadata queries do not compute execution statistics or slot lifetimes.

#### 5.2.2 Runtime and Materialization

**Sources:** [runtime.py](../../../../srcs/neuromta/system/software/utils/runtime.py), [runtime_utils.py](../../../../srcs/neuromta/system/software/utils/runtime_utils.py).

##### A. Public runtime and workload state

`runtime.py` defines and exports exactly three classes: `MeshDeviceRuntime`, `MeshDeviceRuntimeWorkloadState`, and `MeshKernelState`. Shared placement/materialization/execution code resides in `runtime_utils.py`.

| Public runtime API | Behavior |
| --- | --- |
| `MeshDeviceRuntime(device_desc, kernel_materializer=None, scheduler=None, enable_debug_log=False)` | Attaches a device/runtime context and materializer. A custom materializer and a separate scheduler cannot both be supplied. |
| `get_compilation_domain(domain_id)` | Returns a known domain for explicit compilation; the base implementation returns `None`. |
| `submit(compiled_workload, arrival_cycle=0, workload_id=None, dependent_workload_ids=(), scheduling_hint=None, warmup=False, domain_id=None)` | Requires compiled plans, registers workload constraints, and returns a unique ID. `warmup=True` performs warmup immediately. |
| `warmup(*workload_ids)` | Places warmup tensors in the selected domain and transitions workloads to action-ready state. |
| `reserve_state(states)` / `deallocate_state(states=None)` | Allocate persistent root storage or release state not used by incomplete workloads. |
| `deallocate_weights(compiled_workload=None)` | Release the targeted workload's weight bindings, preserving allocations still shared by other users. |
| `run(collect_jobs=True, progress_callback=None, progress_interval=1000)` | Execute the arrival/deadline/completion loop; return dispatched jobs or their count. Progress reports count successfully completed kernels. |
| `workloads`, `get_workload(workload_id)` | Obtain submitted workload states. |
| `persistent_state_placements`, `decision_log` | Obtain snapshots of persistent ownership and recorded dispatch decisions. |

`MeshDeviceRuntimeWorkloadState` stores the compiled workload, arrival/dependency/domain/hint information, action cursor, execution log, and completion cycle. Its states are `SUSPENDED`, `ACTION_WAIT`, `ACTION_RUNNING`, `COMPLETED`, `ABORTING`, and `ABORTED`. `finalize_warmup()` enables issuing actions; `issue_current_actions()` advances through the next kernel action; `commit_current_actions()` enables the successor or completes the workload. `clear()` resets state/cursor. Properties expose identity, timing, actions, logs, and state predicates. `is_completed` means successful completion; `is_terminal` also includes fully cleaned-up aborted requests.

`submit(..., slo_cycles=None, dependency_mode="success")` optionally fixes a request's `deadline_cycle = arrival_cycle + slo_cycles`. `None` disables deadline enforcement. A periodic request uses `dependency_mode="terminal"` to serialize with its predecessor after either successful completion or abort cleanup. `dependency_release_cycle` propagates through already expired intermediate requests only after their own predecessors are released. `violation_cycle` records deadline failure, while `termination_cycle` records physical cleanup. Aborted requests have no successful completion or response time.

`MeshKernelState` enumerates `WAITING`, `READY`, `PLACED`, `RUNNING`, `COMPLETED`, and `ABORTED`. Actual invocation records distinguish successful completion from abort drain. `_MeshRuntimeKernelInvocation` in `runtime_utils.py` records execution ID, compiled kernel, placement snapshot, dispatch/start/completion cycles, and state; `_MeshKernelPlacementSnapshot` records the dispatched CCG mesh and input-memory owner IDs.

The runtime loop:

1. Retire physically drained aborted jobs, expire requests whose deadlines are due, and warm up arrived workloads whose dependencies are released. Arrival/deadline heaps provide host wakeup times.
2. Select action-ready workloads through `_select_dispatchable_workloads()` and submit their next actions in the domain returned by `_get_scheduling_domain()`.
3. Ask the materializer to schedule actions and build jobs.
4. Create invocation records, attach completion callbacks, dispatch jobs, and call `on_kernel_dispatched()` with their execution IDs.
5. Advance execution until a completion, abort-drain completion, next arrival or next deadline, then revisit scheduling. Completions at a deadline are processed before expiration at that timestamp.
6. On completion, update invocation timing, release CCGs and last-use tensors, advance the workload cursor, and call scheduler `on_complete()`. Notify workload completion separately.
7. Finish after all requests are terminal. Raise a deadlock error if unfinished requests have no running work or future event that can make progress.

Deadline termination removes only the affected HostJob's queued main kernels. Active roots retain their issued Command and recursively retain issued leaves of their current ThreadGroup/nested Kernel; future steps are truncated without adding runtime guards to the compiled stream. Issued RPCs, including server work and nested RPCs, run through their real responses. Job-private prefetch barrier epochs are released after every affected root is truncated. Queued HostJob finalize kernels are also removed, so termination is detected separately from the normal sync counter and commit hook. CCG, tensor and prefetch reservations remain live until the retained roots and RPCs drain.

`runtime_dependencies()` validates the request DAG once, `release_request_dependencies()` propagates ordering release, and `finish_aborted_workload()` releases live request-owned root storage while retaining shared weights and persistent storage still used by other requests. Scheduler `on_kernel_terminated()` removes physical demand after drain; `on_workload_terminated()` removes ready metadata and policy queue membership without reporting successful service. Sequential and Virtual release their active workload/domain slots on abort.

`_reset_policy_state()`, `_select_dispatchable_workloads()`, `_get_scheduling_domain()`, `_on_workload_dispatched()`, and `_on_workload_completed()` are subclass hooks. `_get_action_post_hook()` handles completion logging/hooks. They are runtime implementation hooks, not independent application functions.

A workload exposes its next kernel after the current kernel completes; the compiled action sequence is not a general intra-workload DAG-ready queue. Concurrent scheduling primarily combines eligible kernels from different workloads.

##### B. Tensor storage and address resolution

`descriptor.py` defines the storage data; `runtime_utils.py` chooses allocations:

| Object / helper | Responsibility |
| --- | --- |
| `MeshMemoryBankDescriptor` | Memory type, bank owner ID, byte address, and extent. Represents a bank allocation or a resolved transfer region. |
| `MeshMemoryDescriptor` | Selected banks, alignment, and ordered free-address ranges available for an allocation attempt. |
| `TensorMemoryLayout` | `INTERLEAVED`, `HEIGHT_SHARDED`, `WIDTH_SHARDED`, or `BLOCK_SHARDED`. |
| `TensorPlacementDescriptor` | Bank metadata and a rule for calculating every tile's address: owners, bank origins, common base offset, tile/page bytes, flattened tile grid, shard dimensions/order, allocation identity, and extent per bank. |
| `plan_tensor_storage()` | Selects a common aligned base using first-fit intersection across the chosen banks. With `allow_bank_subset=True`, failed interleaved allocation retries usable banks. Reserves no live memory by itself. Sharded extents include padding. |
| `producer_shard_policy()` | Checks whether runtime group output ownership can be represented exactly by a rectangular shard layout. Returns a matching policy or an empty policy for the default interleaved layout. |
| `plan_kernel_tensors()` | Reuses live/provisional root allocations and persistent owners, proposes storage for unplaced operands, and returns tensor bindings, bank reservations, and persistent-owner updates. |

`plan_kernel_tensors()` copies free ranges for a trial and allocates unplaced root storage, whether it belongs to an input or an output. For a LOCAL_CACHE allocation it first tries the execution mesh, retaining any applicable producer shard policy. If that fails, it retries the whole storage with `INTERLEAVED` layout across the current scheduling domain's CCGs in row-major order, with usable-bank fallback enabled. A successful full-domain allocation is retained. Otherwise `_interleaved_storage_subset()` checks aligned free-range starts as candidate common offsets. At each offset it excludes banks with insufficient contiguous space, recalculating the required per-bank extent until all remaining banks fit or none remain. It prefers the largest feasible bank count, then the earliest offset, and retains domain order among participating banks. It does not enumerate bank combinations, search neighboring cores, or retain partial reservations. A bank may store data while its CCG executes another kernel; only free memory ranges determine availability. Virtual partitions stay within their domain.

With `memory_policy="auto"`, only locally preferred storage uses execution-mesh, full-domain and usable-bank allocation, followed by DEVICE_MEMORY if all fail. `"local"` permits these local paths without DRAM fallback; `"dram"` skips them. The optional subset retry runs inside the domain allocator call, so there are at most three allocator calls per root storage including DRAM. Normal interleaving uses the first tile-count banks if there are fewer tiles than CCGs; subset fallback can skip unavailable banks. Per-bank extent and common-base constraints remain mandatory, so enough aggregate free bytes alone do not guarantee success. Sharded layouts and callers that omit `allow_bank_subset` retain strict allocation. View tensors share root storage; live and provisional placements remain fixed. The compiler does not choose the banks or base addresses.

Storage banks do not reserve compute ownership. Commit reserves every bank slab in the selected placement but only the execution mesh's CCGs. Tensor storage survives kernel completion until its final use; release and rollback cover storage banks outside that mesh as well. The kernel accesses those banks through the existing remote LOCAL_CACHE LD/ST path, and Program geometry traffic and subsequent input locality use the actual bank owners. Prefetch still uses only free cache on the execution mesh after tensor reservations, not the whole domain.

For addressing, leading tensor tile-grid axes are flattened into a row, retaining the last axis as the column. With `b` banks, interleaving resolves flattened tile index `i` as:

```text
bank_index = i % b
page_index = i // b
address = bank_origins[bank_index] + base_offset + page_index * page_stride_bytes
```

Sharding derives the bank from the tile's shard row/column and computes the page within that shard. `column_major` changes shard-to-bank enumeration. `resolve_tile()` returns a `MeshMemoryBankDescriptor`; `iter_allocations()` returns bank reservation extents. `copy()`, `snapshot_key()`, and value equality support detached trials and stale-plan checks. Bank lists are variable length, and tile lookup requires no tile-to-address dictionary.

##### C. Materializer and reservation transactions

`MeshDeviceRuntimeKernelMaterialzer` in `runtime_utils.py` bridges the public runtime and scheduler. The identifier is spelled as shown in source.

| Method / member | Responsibility |
| --- | --- |
| `Token` | Carries action/state and optional job/invocation. `done()`, `run_sim()`, and `retry()` construct `DONE`, `RUN_SIM`, or `RETRY` tokens; predicates identify the result. |
| `__init__()`, `mesh_kernel_class_map` | Select the scheduler and executor classes for all six kernel families. |
| `replace_mesh_kernel_class()` | Internal executor-substitution hook, requiring a `MeshKernel` subclass. |
| `register_context()` | Attach one runtime context and connect `_build_scheduled_kernel()` to the scheduler. |
| `_build_scheduled_kernel()` | Call the shared builder with the current executor map, registered context, address cache, and optional provisional placements/vacancy. |
| `submit_action()` | Queue an action with its workload state and scheduling domain. |
| `schedule_actions()` | Process tensor actions, invoke scheduler admission/reservation, and materialize every accepted kernel before returning runnable tokens. |
| `clear_submission()`, `is_submission_empty()` | Manage the pending action queue. |
| `_weight_residency_key()`, `_weight_descriptor_signature()`, `_place_weight_tensor()` | Identify compatible shared weight storage and maintain its users/bindings. |
| `place_tensor()`, `place_tensor_stats()` | Allocate or reuse weight, persistent, root, and view storage. |
| `release_tensor()`, `release_tensor_stats()` | Release eligible storage and detach bindings. |
| `_dispatch_mapping_variant()` | Validate domain membership and the scheduler-authorized executable shape/family. |
| `run_kernel()` | Check CCG reservations and tensor locations, validate the mapping, and materialize a matching job. |
| `release_kernel()` | Return prefetch cache reservations after job completion, return physical CCG reservations, and unplace the kernel. |
| `release_workload_bindings()` | Retire cached tensor addresses when a request completes, including retained weights and views. |
| `materialize_kernel(..., execution_key=...)` | Retrieve the prepared executor, verify execution identity, bindings and prefetch reservation, call `_materialize_mesh_kernel_job()`, and consume the registry entry only after success. It performs no mapping, prefetch planning, merging, or allocation. |

Tensor-placement actions are processed first. Before scheduling the pending kernel batch, the materializer snapshots CCG/memory vacancy, affected placements, persistent owners, ready-order metadata, selected prefetch plans, frozen Group partitions, a shallow prepared-kernel registry copy, and subclass transaction state. If any job fails materialization, it restores that kernel batch before any job is dispatched. Deferred actions remain queued for another event.

This outer transaction encloses the scheduler's placement transaction. Successful placement is not the same event as dispatch: Spatial pressure becomes active only after the public runtime dispatches the corresponding job.

##### D. Group mapping and shared address binding

The scheduler-connected builder invokes `build_mesh_kernel()`, which prepares live or provisional tensor bindings without editing the original stats. `bind_compiled_plan()` reuses a supplied frozen `group_assignments` partition after validation, or calls `_map_command_groups()` when none was supplied. It expands each assigned Group once through `materialize_group()`, and resolves external operands. A build-local dictionary retains those Groups for prefetch-stage merging and is discarded after construction; the compiled artifact is not mutated. After prefetch planning and source overlays, `_merge_bound_groups()` selects group orientations/private-state blocks and binds local execution addresses.

`_map_command_groups()` requires placed inputs and chooses the largest DEVICE_MEMORY input, falling back to the largest input overall. Ties favor the lower input index. It queries `mapping_metadata()` for the reference input without constructing commands. It orders groups by the reference input's `(start, extent, group_id)` region key; irregular regions follow in stable group order, then groups without a reference access. It assigns this order round-robin over a snake traversal of the physical mesh: alternate rows run in opposite directions. The resulting per-core list preserves assignment order. No command-level scheduling or dependency rewriting occurs here.

Compact regions encourage locality but do not guarantee that all groups sharing an input are assigned to adjacent CCGs: round-robin wraps over the mesh and irregular regions do not describe an exact access pattern. SDPA assigns a separate cursor and eligible contiguous span of the snake traversal to each `(batch, head)` key. Its span is bounded by the mesh size, `max_cores_per_head`, and that head's group count; spans can wrap or overlap across heads.

Input placement is established before new output producer sharding is considered. `producer_shard_policy()` queries Group assignments and `output_tile_indices()` and uses a rectangular shard layout only when it exactly matches output ownership; otherwise it uses interleaving. This policy applies to the initial execution-mesh allocation only: a domain-wide retry always uses interleaving and may store tiles on non-executing CCGs. This placement trial can query mapping metadata before the final Group mapping is frozen. Spatial retains that final mapping through execution; other schedulers obtain it in `bind_compiled_plan()`. None of these metadata queries expands Commands for scoring or output-ownership checks. Concrete expansion occurs in binding after operand placements are established.

`bind_compiled_plan()` returns `(group_assignments, bound_groups, address_map)`:

- `group_assignments`: physical core ID → ordered group IDs.
- `bound_groups`: physical core ID → groups of `_BoundCommand` objects.
- `address_map`: unified `tensor_index` → a shared dictionary of flat logical tile indices to full-tile memory descriptors. Every group and core uses these same per-tensor tables.

`_tensor_address_key()` combines the placement snapshot, root storage identity, and the shape/tile/reserved-shape/view metadata along the view chain. `_tensor_address_tables()` indexes `scheduler._tensor_address_cache` by the logical tensor descriptor and retains its latest `(key, table)` pair. The scheduler-connected builder reuses this cache for selected executors. Equal copied provisional placements reuse the table; a changed placement/view creates a fresh table without mutating an executor's existing references. Distinct logical views can have separate tables even when they resolve to the same physical storage.

Each externally transferred logical tile is resolved lazily once per matching cache entry, then reused across commands, groups, cores, and subsequent bindings. A cache miss decodes the flat index before calling tensor placement resolution; EX commands never resolve external tiles. LD/ST full-tile transfers share the cached descriptor itself; partial transfers derive a region using the TransferOperand's byte offset and buffer size. EX retains its local `BufferRef` addresses without constructing external transfer descriptors. Local buffer addresses remain specific to the selected core and are rebound on each physical mapping. `TensorPlacementDescriptor` is the canonical storage rule; the dictionary is a runtime lookup cache, not a compiler-generated tile mapping.

Tensor release, workload completion, scheduler reset, and failed materializer transactions discard the relevant caches. Clearing/replacing cache entries does not mutate tables already held by an executor.

Each `_BoundCommand.plan` references the concrete `CompiledCommand` produced for that invocation; it is not the whole `CompiledKernelPlan` or its shared program. `transfer_regions` contains executable external regions. Its `_test_params["buffer_addresses"]` retains resolved local addresses for inspection and symbolic functionality tests; the timing executor does not read them. Transfer regions correspond one-to-one with LD/ST TransferOperands and are empty for EX. Local buffer addresses follow `command.buffer_refs`, which selects transfer buffers for LD/ST or explicit BufferOperands for EX. External resolution initially leaves local addresses empty. Final binding uses these formulas:

- Streaming: `region_base + (logical_slot XOR orientation) × stream_stride + offset`.
- Private state: `region_base + 2 × stream_stride + physical_state_block × state_size + offset`.

The stride and state arena are fixed by the compiled layout even when the available buffer is larger. No dependency values or commands are rewritten for merging.

##### E. Command-group execution and LD/EX/ST overlap

`MeshKernel` receives the device handle, compiled plan, physical mesh, assignments, bound groups, and address lookup. It retains physical `core_ids` for execution. `_test_params` stores `group_assignments`, `address_map`, and `merge_summary` for inspection; the executable keeps no duplicate mesh array. It stores no runtime context, workload registry, or kernel stats. Its main methods are:

- `iter_transfers()`: enumerate actual inter-owner traffic, including shared prefetch fills, rebound cache reads, direct DRAM reads, and stores, without runtime lookups.
- `core_command()`: emit synchronous DMA/NoC transfers and `ceil(n_ops)` compute work.
- `core_groups()`: execute explicit `_BoundCommandChunk` waves. Each wave has one sequential LD/ST lane and one sequential EX lane, followed by `parallel_merge()`.
- `core_prefetch()`: emit synchronous DRAM fills on each prefetch cache owner.
- `core_prefetch_pipeline()`: overlap the next stage's fill with current group execution and join completion across participating cores before slot reuse.
- `program()`: emit direct group execution or the shared prefetch pipeline on the assigned physical cores.
- `get_programs()`: return one `"commands"` program. LD/EX/ST concurrency is inside its parallel threads.

`_merge_bound_groups()` works separately for each physical core and prefetch stage. Without prefetch, all groups assigned to that core form one merge interval. It first tries overlaps of two chunks, then one; for each overlap it tries orientations 0 and 1. A flipped two-chunk candidate therefore precedes an unflipped one-chunk candidate.

A candidate must match both boundary chunk types, obey the command-count limit for every overlapped pair, and preserve strictly increasing chunk positions within every original group. Streaming slot lifetimes must not overlap across different groups. Private-state blocks are allocated by first fit from the compiled bounded pool using inclusive lifetimes. If no candidate fits, groups are concatenated sequentially. Only the last two waves are edited; completed prefixes are never copied on every append.

For independent groups A/B/C, sufficient buffer capacity permits this stream:

| Wave | Commands |
| --- | --- |
| 0 | LD_A |
| 1 | EX_A, LD_B |
| 2 | ST_A, EX_B, LD_C |
| 3 | ST_B, EX_C |
| 4 | ST_C |

LD and ST serialize in their shared memory lane; EX runs in its separate lane. A complete wave join precedes the next wave. A group can therefore overlap another group's memory/compute work while one core's EX commands still share one physical compute engine. Chunk type selects only streaming bank orientation: type 0 uses bank 0 for LD/ST and bank 1 for EX; type 1 reverses that choice. Retained state does not change banks when orientation is flipped.

`bound_groups` retains original group boundaries and resolved commands for tracing and transfer accounting. `bound_chunks` is the executable direct stream; `prefetch_chunks[stage][core]` is the executable stream for each prefetch stage. These tuples share bound-command objects. `_test_params["merge_summary"]` reports accepted two/one-wave overlaps, sequential appends, and rejected candidates by type/count/streaming-lifetime/state-capacity reason. The assignment trace and source address tables are retained only in `_test_params`. Merging creates bound waves from temporary concrete Groups and does not rewrite the compact plan or its program recipes.

The six family subclasses identify their kernel types and share this path. `core_command()` batches DEVICE_MEMORY reads/writes by transfer size and remote LOCAL_CACHE traffic by owner. A same-core cache transfer emits no NoC traffic, and an EX with zero `n_ops` emits no compute command. The executor models transfers, operations, and synchronization; it does not compute numerical tensor values or interpret each arithmetic opcode as a numerical implementation.

##### F. Shared DEVICE_MEMORY prefetch through LOCAL_CACHE

Prefetch planning reads GroupMetadata input boxes, Group assignments, tensor placements and free cache ranges. It runs before concrete Group expansion. LD TransferOperands are inspected only during materialization to bind actual consumers; partial byte offsets survive stage-local source rebinding.

Materialization enables this optional layer for all four runtime implementations. It shares a DRAM-loaded cache copy among groups on the selected CCG mesh. It uses DMA and ordinary NoC unicast, without generating hardware broadcast/multicast commands. Reduced DRAM traffic can therefore come with additional cache-to-consumer NoC traffic and cross-core synchronization.

**Reuse detection.** `_plan_kernel_prefetch()` considers inputs placed in DEVICE_MEMORY whose root storage is not also an output and which are not persistent. It accumulates per-allocation coverage as N-D boxes from distinct Groups. Identical, contained and exactly adjacent boxes are coalesced without enumerating their tiles. A Group contributes coverage only after all its input boxes have been checked, so aliases and repeated accesses inside one Group do not create reuse. Different Groups sharing a tile qualify even if their actual LD byte subregions are disjoint. Conservative box overlap may select tiles not read by both Groups.

The GroupMetadata `(origin, extent, conservative)` format is retained. Intersections are computed before flattening coordinates, so a narrow channel slice spanning several spatial/filter dimensions does not become the entire interval between its first and last row. `_prefetch_storage_region()` normalizes differently shaped aliases into one allocation grid, preferring the largest, highest-rank input storage grid. Row-major stride arithmetic bounds each destination axis; stride multiples of its coordinate period contribute no variation. Ordinary inputs in the same grid keep their boxes unchanged. General reshape normalization remains conservative and does not recover holes already included by compiler metadata.

Only overlapping regions selected for prefetch are expanded to physical whole-tile sources; enumeration stops when the distributed slot capacity is exceeded. Each selected N-D coordinate is flattened to a tile index and converted to the placement's `(row, column)` immediately before address resolution. No Command or packet is inspected by the planner. The physical key is `(allocation_id, owner_id, full_tile_address, full_tile_size)`, deduplicating views and resident-weight aliases while separating allocation generations. Repeatedly covered boxes are remembered within a stage to avoid resolving the same selected tile set for every Group. Nonselected actual LDs retain their original DRAM binding.

**Tensor cache budget.** Every public runtime accepts `prefetch_cache_reserve_ratio` in `[0, 1]`, defaulting to `0`. At context registration, the ratio is applied to each core's free LOCAL_CACHE after the compiled LD/ST buffer allocation. `_tensor_cache_vacancy()` exposes a private allocation snapshot that hides the unconsumed part of this budget from tensor placement. If `F` is the current free capacity, `R` the policy budget and `P` the cache already reserved for active prefetch, tensor allocation sees `max(0, F - max(0, R - P))`. Warmup, weights, persistent storage, mesh-local allocation and domain-wide interleaving use the same rule. Existing placements stay fixed; tensor allocation falls back to DEVICE_MEMORY when its permitted local capacity cannot fit the tensor. Virtual allocations remain within their domain.

The DAC profiling runner passes `--prefetch-cache-reserve-ratio`, defaulting to `0.25`, to every scheduler variant. Setting the option to `0` disables the protected capacity for the experiment.

The budget is a placement policy, not a physical allocation or a prefetch capacity limit. Tensor planning clips private free ranges without consuming the protected bytes. Spatial inventory keeps actual tensor reservations, so every later admission computes the same floor against the updated snapshot. Final prefetch planning can use all actual free cache, including the protected capacity. No prefetch or reuse prediction is added to placement-candidate search.

**Distributed capacity.** `_prefetch_slots()` uses only free LOCAL_CACHE on the assigned mesh after tensor and execution-buffer reservations. Alignment is the least common multiple of eligible input placement tile sizes. It aligns the free ranges, halves each core's usable capacity, and distributes both slots over those ranges without assuming contiguous banks.

**Stage packing.** Physical destination assignment runs once after each stage's selected tile set is complete. `_pack_prefetch_tiles()` orders tiles by descending tile size, then by root allocation and canonical logical tile index, independently of geometry-intersection discovery order or DMA-channel interleaving. It rotates through cache owners in sorted ID order, skipping owners without room, and checks full-tile alignment and actual free segments in both slots before committing either destination. Each tile has the same owner in both slots. If fragmentation or mixed-size alignment prevents a selected tile from fitting, it retains its original DRAM binding; other tiles in the stage can still be prefetched. Packing does not examine consumer Commands or evaluate source-to-core distances.

For 2 KB tiles and unfragmented free capacities of 512 KB and 256 KB, each slot contains 256 KB from the first core and 128 KB from the second: 384 KB, or 192 tiles. The slot pair reserves 768 KB. A consumer can read a tile on another core even if it contributes no free cache itself. A live plan reserves the complete planned slot ranges, not only the bytes currently occupied by reused tiles.

**Group rounds and stage boundaries.** Round `r` comprises each core's group at ordinal `r`; absent groups are skipped. The planner accumulates Group-region coverage and unique selected bytes across rounds, without assigning physical destinations. When the next round's selected bytes would exceed a slot's capacity, it packs and closes the preceding stage, resets coverage/selection, and retries the round alone. A single round exceeding capacity makes the kernel use direct execution. A stage boundary resets reuse detection: one Group on either side does not qualify within either stage. If no stage has a packed reused tile, the planner returns `None` and reserves no prefetch cache. Single-use tiles never qualify merely to enable read-ahead.

The planning and binding records are:

| Record / member | Contents |
| --- | --- |
| `_KernelPrefetchPlan._test_params["slots"]` | Diagnostic grouping of distributed LOCAL_CACHE bank extents into the two slots. Executable reservation/release uses `allocated_banks`. |
| `stages` | Ordered `_PrefetchStage` objects covering consecutive group rounds. |
| `allocation_ids` | Input-indexed allocation identities; materialization combines one with a bound full-tile source to find a stage-local replacement. No planner-owned logical tile-address table is retained. |
| `allocated_banks` | All extents in both slots, used for reservation and release. |
| `signature` | Compiled-plan identity and buffer-layout snapshot, physical mesh IDs, input/output placement and view keys, and per-core LD/ST buffer pointers and sizes. |
| `_PrefetchStage.start`, `end` | Half-open group-ordinal interval for every core's ordered group list. |
| `_test_params["slot"]` | Diagnostic stage index modulo two. Actual fill and consumer bindings already reference the selected slot addresses. |
| `addresses` | Physical tile key → full-tile cache destination for this stage. |
| `transfers` | Cache owner → source DEVICE_MEMORY and destination LOCAL_CACHE descriptor pairs, one per selected tile. |

**Stage-local binding.** `_bind_prefetch_groups()` overlays external LD sources within each stage's original group-ordinal interval. `_merge_bound_groups()` then binds the final streaming orientation and private-state block addresses, producing `prefetch_groups[stage][core]` for group/traffic inspection and `prefetch_chunks[stage][core]` for execution. The placement descriptor and shared source address tables are never rewritten. Prefetch fill always reads the original DRAM address; different stages can map the same tile to different cache slot addresses. No group merge crosses a stage or physical core boundary.

```text
Prefetch fill:     original DEVICE_MEMORY tile -> cache owner's prefetch slot
Consumer LD:      that slot -> consumer's compiled LD buffer
EX:               computation using compiled local buffers
ST:               compiled ST buffer -> original output placement
Nonreused input:  original DEVICE_MEMORY tile -> consumer's compiled LD buffer
```

These are modeled transfer/address relationships: `core_prefetch()` emits synchronous DMA reads on the cache owner; it does not implement numerical payload copying. The compiled LD/ST ping-pong buffers and the distributed prefetch slot pair have separate lifetimes and allocations.

**Execution pipeline.** Let `P[s]` be all fills for stage `s`, and `C[s]` its group execution across cores:

```text
P[0]; cross-core barrier
parallel { C[0], P[1] }; local joins; cross-core barrier
parallel { C[1], P[2] }; local joins; cross-core barrier
...
C[last]; local join; cross-core barrier
```

`MeshKernel.program()` creates a fixed participant set for the whole kernel: every core with assigned groups, plus every owner of a prefetch destination in any stage. Other assigned but unused cores do not run the pipeline. A participant with no group or fill in a particular stage still reaches its barrier. Stages with no reused tiles emit no fill but retain the pipeline joins when another stage makes prefetch active.

`core_prefetch_pipeline()` uses shared arrival/epoch variables and `var_atomic_barrier()` to join participants. The initial barrier waits for every first fill. Later barriers wait for both current consumers and next-slot fills, so a slot cannot be overwritten before its slowest consumer finishes. Each original group's chunk order is preserved while compatible boundary chunks can overlap within the same stage. Stage joins coordinate shared storage; they do not transfer intermediate computation state between independent groups.

**Planning, commit, and release.** All schedulers complete the selected batch's tensor/CCG reservations before `_prepare_scheduled_kernels()` builds in returned order and reserves each optional prefetch before the next build. Spatial additionally supplies a frozen Group mapping and a geometry-estimated contribution from admission. Prefetch uses cache remaining after the entire batch's tensor allocations. `kernel.iter_transfers()` remains available for explicit diagnostics; normal Spatial pressure accounting does not call it.

`_kernel_prefetch_plans` membership distinguishes an explicitly selected direct path (`None`) from an unprepared kernel. Every MeshKernel has `binding_signature`, including direct execution. `_kernel_binding_signature()` records plan identity, buffer-layout snapshot, physical mesh IDs/shape, tensor placement/view keys, and per-core LD/ST addresses and sizes. Validation scales with tensor and core counts, without resolving all tile addresses again. Mismatch raises; there is no rebuilding fallback.

`_prepare_scheduled_kernels()` increments per-owner `_prefetch_reserved_bytes` only after successful physical reservation. `release_kernel()` removes unused prepared entries, returns registered prefetch banks and decrements these counters once after completion, then releases CCG ownership. Prefix commit and the outer materializer transaction restore the mapping/prepared/prefetch registries, allocation state and active-byte counters on failure. Address caches are cleared after rollback. A successful HostJob wrap consumes only its prepared entry; its prefetch reservation remains until completion.

#### 5.2.3 Shared Scheduler

**Source:** [scheduler.py](../../../../srcs/neuromta/system/software/utils/scheduler.py).

##### A. Scheduling metadata

| Type | Contents and purpose |
| --- | --- |
| `MeshWorkloadSchedulingHint` | Priority, weight, and optional maximum wait. Built-in ordering directly uses priority and wait; a weight value does not by itself implement weighted fairness. |
| `MeshSchedulingDomain` | Domain ID, permitted CCG mesh, and DMA IDs. Defines the physical boundary for compilation/placement. |
| `MeshReadyKernelInfo` | Execution/workload/kernel/domain identities, ready and arrival cycles, waiting age, submission order, hints, and policy accounting fields. |
| `MeshSchedulingContext` | Current cycle, ready-kernel tuple, active execution IDs, and domains; supplied to policy hooks. |
| `MeshPlanCandidate` | Selection/notification carrier with IDs, placements, and metric fields. Scheduling paths populate latency-related fields with zero; their presence does not imply latency-based Spatial scoring. |
| `MeshKernelAIStats` | Internal physical placement carrier: CCG mesh, tensor placement descriptors, bank reservations, persistent-owner changes, and optional compiled-kernel reference. |

##### B. Admission and placement workflow

`MeshDeviceScheduler(starvation_cycles=200_000, candidate_window=16, decision_hook=None)` retains ready ages, stable submission indices, decision metadata, and the configured search window.

Three internal registries connect preparation to execution:

| Registry | Ownership and lifetime |
| --- | --- |
| `_tensor_address_cache` | Derived per-tensor source-address tables shared across executor preparation. Entries are invalidated on placement/view changes and removed on tensor release, workload completion, reset, or failed materialization. They reserve no memory. |
| `_prepared_kernels` | Short-lived `kernel_stats → ((workload_id, cursor, kernel_id), MeshKernel)` handoff. A different execution cannot overwrite an existing entry. Successful HostJob creation consumes it; rollback restores the call-start registry. Reset and release remove unused entries. |
| `_kernel_group_assignments` | Temporary execution-keyed frozen Spatial Group partitions, published after subset commit and consumed by the common finalizer. Reset, workload release and failed materialization remove/restore them. |
| `_kernel_prefetch_plans` | Committed per-kernel prefetch decisions: a physical `_KernelPrefetchPlan` or `None` for direct execution. Reservations are retained through job completion; `release_kernel()` removes the entry and frees its cache banks. |

The compiled workload owns none of these registries. Preparation can populate derived address tables; physical reservations and prepared entries are committed only for accepted kernels.

`schedule_actions(runtime_context, actions, persistent_state_placements=None, running_kernel_ids=())`:

1. Accepts only kernel actions, resolves their domains, and keeps an action map keyed by `workload_id/cursor/kernel_id`.
2. Records the first ready cycle/submission index without resetting them on retries, then constructs `MeshSchedulingContext`.
3. Calls `order_ready()` and promotes `plan_search_anchors()` into the finite window.
4. Enforces `_get_dispatch_limit()`. Joint mode delegates to `_schedule_joint_actions()`.
5. In ordinary mode, creates singleton selection carriers, calls `select_plan()`, and attempts `_place_kernel()` in the resulting order. Failure either defers that kernel or stops further attempts according to `_continue_after_placement_failure()`.
6. Removes admitted ready records and notifies `_on_action_scheduled()` and `on_dispatch()`. Before returning from either the ordinary or joint path, `_prepare_scheduled_kernels()` builds missing executors and reserves optional prefetch storage, using a frozen Spatial Group partition when supplied, or validates an already prepared object. Returns the existing scheduled/suspended tuple format.

`_compiled_shape_choices()` generates runtime shapes from the preferred area and architectural bounds. Shared ordinary schedulers retain their domain-size fallback; Spatial performs its separate ownership-aware capacity fallback after freezing its quota. `_get_shape_plans()` and `_get_singleton_plans()` build physical proposals; `_find_ccg_mesh()` searches free rectangles near relevant input storage. `_supports_mesh_shape()` checks work compatibility, and `_get_close_to()` derives placement affinity. `get_ai_stats()`/`get_ai_with_shape()` provide operand/AI-based placement information used by the shared path.

`_plan_tensor_placements()` delegates to `runtime_utils.plan_kernel_tensors()`. `_commit_kernel_plan()` validates the physical rectangle/authorized shape, checks free CCGs, reserves memory and CCGs, attaches tensor descriptors and persistent owners, and records kernel placement. It preserves compiler-owned plans/counts. Reservation failure restores affected allocation state.

`_estimate_kernel_cycles()`, `_estimate_memory_traffic()`, and `_get_total_ops()` are shared estimation helpers. They are separate from the geometry-demand accounting used by Spatial's joint path.

##### C. Policy and lifecycle hooks

| Hook | Role |
| --- | --- |
| `order_ready(context)` | Base ordering uses priority then FCFS, with starvation promotion. |
| `plan_search_anchors(context)` | Promote IDs into the candidate window; the base returns `None`. |
| `select_plan(context, candidates)` | Select a candidate ID; the base selects the first available carrier. |
| `_get_dispatch_limit(context)` | Limit new admissions; the base has no cap. |
| `_use_joint_planning()`, `_schedule_joint_actions(...)` | Select and implement a joint-placement algorithm. |
| `_use_compiled_mapping()`, `_allow_compiled_core_fallback()` | Configure mapping/shape constraints. |
| `_continue_after_placement_failure()` | Control bypass of a failed placement in the ordinary path. |
| `_on_action_scheduled(workload_id)` | Notify admission before execution. |
| `on_dispatch(context, candidate)` | Notify committed plan selection; no HostJob dispatch is performed here. |
| `on_kernel_dispatched(workload_id, kernel_id, execution_id)` | Notify successful job dispatch. |
| `on_complete(...)`, `on_workload_complete(...)` | Handle actual kernel/workload retirement. |
| `snapshot_transaction_state()`, `restore_transaction_state(snapshot)` | Save/restore subclass accounting during failed materialization. |
| `reset()`, `name`, `decision_metadata` | Lifecycle and diagnostics. |

`_fcfs_key()` ranks by descending priority, ready cycle, arrival, submission index, kernel index, and execution ID. `_starvation_anchor()` chooses an over-waited kernel using its explicit `max_wait_cycles` or the scheduler threshold. `_anchor_candidates()`, `_candidate_key()`, `_select_for_anchor()`, and `_record_decision()` support policy selection and diagnostics.

#### 5.2.4 Ordering Policies

**Source:** [implementation/_common.py](../../../../srcs/neuromta/system/software/implementation/_common.py).

| Class | Behavior |
| --- | --- |
| `MeshFCFSScheduler` | Promotes the FCFS/starvation head and stops ordinary admission at a placement failure. `plan_search_anchors()` and `select_plan()` enforce the head policy. |
| `MeshFRFCFSScheduler` | Promotes a starvation anchor when present; otherwise considers kernels in FCFS order. `select_plan()` picks the first matching carrier, and physical placement can bypass a blocked kernel in the ordinary admission loop. |
| `MeshRoundRobinScheduler` | Maintains `_workload_queue`; orders by priority and workload rotation, then FCFS within each workload. Starvation can override the rotation. |

Round-robin methods have distinct lifecycle roles: `__init__()`/`reset()` initialize the queue; `_register_workloads()` adds newly observed workloads in arrival/submission order; `order_ready()` and `plan_search_anchors()` build the order; `select_plan()` selects a carrier; `_on_action_scheduled()` and `on_dispatch()` rotate served workloads; `on_workload_complete()` removes retired workloads. `snapshot_transaction_state()`/`restore_transaction_state()` include the queue.

Ordering policy does not define the physical placement algorithm. In particular, Spatial delegates ordering and notifications to its optional policy, but uses its own current-pressure placement and subset preparation; it does not call the wrapped policy's `select_plan()` to evaluate spatial candidates.

#### 5.2.5 Sequential, Preemptive, and Virtual

**Sources:** [sequential.py](../../../../srcs/neuromta/system/software/implementation/sequential.py), [preemptive.py](../../../../srcs/neuromta/system/software/implementation/preemptive.py), [virtual.py](../../../../srcs/neuromta/system/software/implementation/virtual.py).

| Implementation | Admission boundary | Main code behavior |
| --- | --- | --- |
| Sequential | Whole workload | `SequentialRuntime._select_dispatchable_workloads()` chooses an arrived workload and retains `_active_workload_id` until `_on_workload_completed()` clears it. `SequentialCompiler` and `SequentialScheduler` inherit shared behavior. |
| Preemptive | Kernel boundary | `PreemptiveScheduler._get_dispatch_limit()` returns `max(0, 1 - active_kernel_count)`. Ready kernels from different workloads compete after completion; an executing kernel is not interrupted. |
| Virtual | One workload per static domain | `VirtualRuntime` keeps separate domain queues and active workload IDs. Different domains can run concurrently, but each domain retains its active workload until completion. `VirtualCompiler`/`VirtualScheduler` inherit shared behavior. |

`PreemptiveScheduler` uses FRFCFS by default or delegates ordering, selection, admission notification, and completion hooks to a supplied policy. Its `reset()` resets that policy. `PreemptiveRuntime` wraps a supplied ordering scheduler unless it is already a `PreemptiveScheduler`; a supplied materializer remains authoritative.

`VirtualRuntime(..., instances=None, require_full_coverage=True, exclusive_dma=True)` accepts `MeshSchedulingDomain` instances, defaulting to the whole-device domain. Construction checks IDs, device membership, nonoverlapping CCG ownership, optional full CCG coverage, and optional exclusive DMA ownership. Shared DMA is possible when `exclusive_dma=False`.

`VirtualRuntime.submit()` uses an explicit domain or assigns the workload to the domain with the fewest registered workloads. `_select_dispatchable_workloads()` selects one ready workload per idle domain; `_get_scheduling_domain()` returns that partition; `_on_workload_completed()` retires the active workload and removes it from the queue. `get_compilation_domain(domain_id)` supplies an explicitly named domain for target-aware compilation; it returns `None` for automatic domain assignment because that assignment occurs at submission.

#### 5.2.6 Spatial

**Sources:** [spatial.py](../../../../srcs/neuromta/system/software/implementation/spatial.py), [spatial_utils.py](../../../../srcs/neuromta/system/software/implementation/spatial_utils.py).

Spatial combines priority-ordered admission with aging-protected bypass, compiler-demand sharing, physical ownership, NoC pressure and optional input-bank locality. The algorithm and its formulas are defined in [Section 4](./4_algorithmic_workflow.md). It estimates traffic only for the selected mesh and never predicts kernel latency. Executable materialization follows subset commit.

##### A. Configuration and integration

`SpatialWeights(noc=1.0, locality=1.0)` is a frozen configuration with independent finite, nonnegative numeric coefficients, excluding booleans. Input-bank locality is enabled by default. Zero locality preserves the weighted NoC score exactly and skips input-location work. Positive locality combines domain-max-normalized NoC and input-bank distance fields. `noc=0` disables only NoC ranking; both zero give geometric ties. There is no Core or DMA coefficient or sum-to-one constraint. Ownership, quota and memory constraints apply in every configuration.

`SpatialPolicy(max_ready_kernels=16, weights=SpatialWeights())` validates a positive ready-scan limit and the weights object. There is no anchor-materialization budget. Link normalization uses a fixed one-second reference.

`SpatialCompiler(enable_fusion=True, manual_ccg_tile_mesh=None, *, sizing_policy=None, max_commands_per_chunk=8)` uses the shared compiler and optional sizing override. It outputs one preferred shape and the common compact plan of shared programs and independent Group calls. `None` selects the shared `arithmetic_intensity` default.

```python
SpatialScheduler(
    policy=None,
    starvation_cycles=200_000,
    candidate_window=None,
    decision_hook=None,
    *, spatial_policy=None,
    resize_for_ready_kernels=True,
    resize_threshold=0.5,
)
```

`policy` accepts an ordering scheduler or a `SpatialPolicy`. `candidate_window`, when provided, sets the Spatial ready-scan limit. The optional ordering policy receives admission/completion notifications but does not choose physical placements. Arrivals can trigger scheduling while other kernels remain active.

`SpatialRuntime` uses the common runtime/materializer loop and binds the effective Spatial scheduler to its context. An explicitly supplied materializer remains authoritative. No separate Spatial branch creates HostJobs or dispatches programs.

##### B. Scheduler state and demand sharing

| State | Purpose |
| --- | --- |
| `_runtime_context`, `ledger` | One bound device context, topology and active physical-demand records. |
| `_active_by_kernel` | `(workload_id, kernel_id)` to active execution ID. |
| `_pending_contributions` | Selected and committed traffic awaiting actual HostJob dispatch. |
| `_kernel_resize_demands` | Original physical domain and preferred-area demand for pending/active executions. |
| Shared `_kernel_group_assignments` | Execution-keyed frozen partitions passed from commit to the finalizer. |
| Shared `_prepared_kernels` | Exact prepared executor and execution key, consumed after successful HostJob construction. |

`resize_threshold` must be a finite numeric value in `(0,1]`, excluding booleans. When resizing is enabled, `minimum_core_count(stats)` returns `max(1, ceil(resize_threshold * fixed_core_count))`. When `resize_for_ready_kernels=False`, it returns `fixed_core_count` regardless of the threshold: both proportional and capacity shrinking are disabled. Only equal-area reshaping remains allowed, and blocked kernels wait or permit admission bypass. Selection, preparation and commit all enforce this same minimum.

`_weighted_ready_targets()` returns exact numerator/denominator quota pairs using original ready/running demand and whole-domain capacity. It clamps each proportional share to the retained-area floor and original demand. Floors may overcommit capacity; they are never renormalized below the threshold. `_ready_kernel_mappings()` groups the examined ready window and active kernels by domain and freezes each ready kernel's area-ranked rectangle set once. Running downsized kernels retain their original compiler weights. No free-space count or power-of-two quantization changes quotas.

`_compiled_shape_choices()` validates preferred metadata and manual placement, returning the reference shape alone. Actual fit belongs to live placement. `iter_spatial_mesh_shapes(preferred_shape, minimum_core_count, mesh_bounds)` enumerates every integer rectangle within architectural bounds and the retained-area/original-demand limits, including transposed shapes. Shapes are sorted by descending area, exact preferred shape, Manhattan distance from preferred dimensions, and shape tuple. One axis may grow during reshaping, while total area never exceeds compiler demand.

`_ready_kernel_mappings()` rounds each positive quota to nearest, with exact halves rounded up, using the integer expression `(2 * numerator + denominator) // (2 * denominator)`. Thus a quota near 1.939 becomes two and 2.5 becomes three. The search-start area is the largest representable area at most the rounded quota, or the smallest permitted area if none meets it. Every shape at the chosen area and all permitted smaller areas are retained; with resizing disabled the minimum and quota both equal compiler area, so no smaller shape is present. For `4×4` and a quota/floor of eight, both `2×4` and `4×2` are included when allowed by bounds. Manual meshes use their exact shape. A small `resizing` dictionary in decision metadata records preferred shape, original count, unrounded `sharing_quota`, floor, search-start count, actual count and selection/blocking status. Runtime decision logs retain these fields, including ownership-blocked attempts; DAC exports them in scheduler/kernel profiles. The runtime policy identifier is `bounded_area_shapes_strict_disable`. Its admission identifier is `aging_guarded_bypass`. The rounded quota constrains sizing; no original-area-first exception is applied.

##### C. Ownership, NoC pressure, and DMA diagnostics

`SpatialResourceSpec` is an ordinary class holding:

| Attribute | Meaning |
| --- | --- |
| `ccg_mesh`, `ccg_noc_coords`, cached `ccg_positions` | Physical CCG grid, NoC coordinates and reusable ID-to-grid coordinates. |
| `dma_tile_ids`, `dma_service_ids`, `dma_tile_to_service` | DMA engine identities and their memory-service association; one entry per engine. |
| `noc_shape`, `noc_valid_links` | Directed physical link geometry and valid-link mask. |
| `noc_bytes_capacity` | Bytes per link in the fixed one-second reference interval. |
| `dma_writes_can_outlive_job` | Whether accepted writes can remain after HostJob completion. |

`from_runtime()` reads topology and link rates, requiring consistent clocks, unidirectional link mode, and a distinct service per DMA engine. There are no core-operation or normalized DMA capacities in this scheduler state. Resource arrays are detached read-only copies; topology lookups are ordinary dictionaries.

`SpatialContribution(execution_id, owned_core_ids, noc_bytes, dma_bytes, post_completion_transfer=None)` stores exclusive ownership, geometry-estimated routed NoC bytes and engine-level DMA diagnostics. It has no core-operation array. `SpatialTransferContribution(origin_execution_id, dma_bytes, retirement_cycle=None)` is an unnormalized estimated trailing-write diagnostic with no NoC contribution. Constructors and ledger validators reject malformed ownership, nonfinite/negative traffic, invalid links and inconsistent DMA dimensions.

`SpatialWorkingState` contains only `spec`, `weights`, `B`, `N`, and `U`. `empty_from_runtime()` builds ownership from actual `ccg_kernel_vacancy`, including unknown reservations and invalid tiles. `copy()` detaches its mutable arrays. `add_provisional()` prevents overlap, marks accepted cores, adds normalized routed traffic, and rebuilds `U` before the next ready kernel.

```text
N = sum(active kernel routed bytes) / directed-link one-second capacity
U = weights.noc * project_noc_to_ccg(N)
```

`project_noc_to_ccg()` takes the maximum valid incoming/outgoing directed-link pressure incident on each CCG. `build_spatial_pressure()` applies the optional NoC ablation coefficient. Assigned pressure is neither measured utilization nor remaining execution time; every active contribution remains fixed until its HostJob completes.

`SpatialPressureLedger.register_kernel()` activates one reserved, nonoverlapping execution after dispatch. `rebuild()` reads real ownership and aggregates only active kernels' NoC bytes. `retire_kernel()` removes one kernel and can retain its estimated trailing-write record; `retire_transfers()` expires that diagnostic later. Trailing engine records never add completed routes back to `N`.

`on_kernel_dispatched()` promotes an existing pending contribution without recounting transfers. `on_complete()` runs after CCG release, removes the execution's original demand, and conservatively finds the maximum relevant engine retirement time. Its diagnostic retains the kernel's whole write vector, not exact outstanding bytes. `on_workload_complete()` forwards policy notification. A DMA diagnostic retirement does not itself trigger another scheduling invocation.

##### D. Selected tensor and executor preparation

`SpatialTensorInventory` snapshots persistent owners, local/device vacancy and provisional placements. `reserve()` removes selected tensor banks from private vacancy before the next kernel, leaving live allocations unchanged until commit. It has no executor registry.

`plan_candidate_tensors()` validates reused storage against the domain and invokes the shared tensor planner with private vacancy/overlays. It returns `SpatialTensorPlan` with detached placements, allocated banks, persistent owners, a complete operand placement overlay, engine service IDs. It has no prefetch plan. Temporary tensor capacity failure returns `None`.

`SpatialKernelPlan` stores `mesh`, frozen `target_core_count`, `tensor_plan`, `group_assignments`, its estimated contribution, and read/write byte vectors. The target is the first searched shape's area, distinct from the proportional quota. Selection and commit require `minimum_core_count <= mesh.size <= target_core_count <= preferred_area`.

`prepare_spatial_kernel()` validates the physical mesh, frozen target and architecture, plans tensors once, then calls `estimate_spatial_traffic()`. It returns `SpatialKernelPlan` with the mesh, target, tensor plan, frozen `group_assignments`, estimated contribution and DMA read/write diagnostics. There is no MeshKernel or prefetch plan in this admission record.

`estimate_spatial_traffic()` creates placement overlays using `_tensor_bindings()` and calls `_map_command_groups()` once to freeze assignment. For every Group it requests geometry summaries and distributes each record over the actual tensor placement's owners. `_traffic_storage_region()` transforms affine view boxes to root storage; `_traffic_bank_weights()` computes contiguous interleaving residues or shard/box intersections, using uniform fractions for irregular cases. It never resolves individual tile addresses. Repeated endpoint pairs are accumulated in a dictionary before routing, so `_PhysicalTraffic.emit()` walks each aggregated XY path once, including the simulator's DMA write RPC direction. A same-owner transfer has no network traffic.

The initial estimate assumes direct reads and does not plan shared prefetch. The actual executable can therefore have different DMA fills and cache-to-consumer traffic. No materialized scan overwrites the ledger. `_collect_stage_bytes()` explicitly scans `kernel.iter_transfers()` for tests/diagnostics and is absent from normal scheduling. Concrete Group `_test_params` operation totals are also separate from pressure.

`_input_bank_weights(workload, kernel_desc, inventory)` reads provisional, committed, root and persistent input storage without allocation or tile lookup. It distributes each logical input byte count uniformly over its banks and aggregates physical NoC endpoints. DRAM endpoints come from bank addresses; unplaced DRAM inputs use allowed DMA tiles, and unplaced local inputs are skipped. Views use their root bank set as an approximation. It returns a coordinate-to-weight dictionary and small source-count diagnostics.

`build_input_distance_map(spec, domain, bank_weights)` computes a mean Manhattan hop-distance field using physical NoC coordinates. Missing cells remain zero. Cost is proportional to valid CCG count times distinct endpoint count, not tensor tiles or Commands.

`select_spatial_mesh(working_state, kernel_stats, domain, shapes=None, *, minimum_core_count=None, input_distance=None)` accepts rectangles in nonincreasing area order. A direct call enumerates rectangles within architectural bounds using a 0.5 retained-area fraction. It builds padded prefix sums for cost, ownership and missing cells once, then checks physical continuity and exact manual placement without constructing trials. With an input distance field and positive locality it independently normalizes pressure and distance over the full valid domain, including occupied CCGs, retaining both coefficients. Otherwise it uses the original weighted pressure. Its returned score and comparison key `(cost_sum, shape_rank, row, column)` describe the active cost, not measured utilization. Exact manual placement ignores locality.

The largest area with any free anchor wins, independent of smaller areas' scores. All shapes at that area compete on the active cost before returning. Temporary occupancy failure returns `None`; a rectangle set that cannot fit even an empty physical domain raises a structural error. With both weights zero, shape-rank and row-major ties determine placement. Minimum counts are validated again in `prepare_spatial_kernel()` and `commit_spatial_plan()`.

`generate_spatial_schedule(..., protected_execution_id=None)` freezes quota-constrained rectangle sets once and processes the ready window with private pressure/vacancy. With positive locality it collects input endpoints and constructs one temporary distance field before selection. Each successful mesh receives one tensor plan, Group mapping and geometry contribution. Ordinary ownership or tensor-memory failure skips that kernel without reserving state. If the failed kernel is protected, its physical domain blocks subsequent overlapping domains for the invocation. Disjoint domains continue. Tensor failure does not trigger another anchor or smaller-mesh preparation. Invalid metadata raises. Quota is never recomputed after admission or skip, and a later kernel cannot exceed its frozen search-start area merely because free space remains.

`_schedule_joint_actions()` selects one existing starvation anchor using the current context and passes its execution ID to generation. The original ready cycle is retained for skipped work. Decision metadata adds `waiting_cycles` and `protected`, and distinguishes `blocked_ownership`, `blocked_tensor_memory`, `deferred_protection`, `not_examined`, `selected` and `commit_conflict`. Window-excluded actions are recorded as unexamined and remain pending. The suspended list is the complete ordered list minus selected IDs; it is not a suffix derived from the number of selected kernels.

`commit_spatial_plan()` snapshots allocation/placement, persistent owners and execution registries for the ordered subset. It validates actual area against the retained-area floor, frozen search-start and original demand, checks architecture/domain/engine ownership and publishes the frozen Group partitions after atomic reservation. It registers no placeholder prefetch or MeshKernel. Conflict restores the entire selected subset; malformed metadata is restored and raised. The enclosing materializer transaction restores ready ages, policy state, pending contributions and original-demand bookkeeping if later executor or HostJob creation fails.

`_prepare_scheduled_kernels()` passes the stored partition to `build_mesh_kernel(..., group_assignments=...)`. `bind_compiled_plan()` reuses it after `validate_group_assignments()` checks exact core keys, integer Group IDs, complete unique coverage and SDPA per-head core limits. Without a supplied partition, other schedulers use the ordinary mapper. Successful preparation consumes the pending map and registers the actual executor/prefetch decision. No actual traffic scan is needed.

##### F. State ownership across one event

| Phase | Owner | Effect |
| --- | --- | --- |
| Compile | Compiler / compiler helpers | One preferred shape, shared Group programs, repeated call ranges, geometry and buffer layouts. |
| Ready and quota | Runtime / scheduler | Stable ready ages, one aged anchor, whole-domain original-demand shares, retained-area floors and frozen quota-constrained rectangles. |
| Physical state | Ledger | Actual `B`, estimated directed-link `N`, projected `U`; DMA-byte lifetimes remain diagnostic. |
| Select | Spatial selector | Largest feasible area, then NoC/optional locality cost minimization across equal-area shapes and anchors. |
| Admission | Spatial geometry estimator | Freeze Group mapping, estimate bank/endpoint traffic and update private tensor inventory and pressure. |
| Commit | Spatial commit / shared allocator | Reserve exact meshes and tensor banks, publish frozen Group partitions; rollback on failure. |
| Build | Common scheduler finalizer / shared builder | Reuse partition, bind commands, plan/reserve optional prefetch, merge execution chunks and retain executor. |
| HostJob | Common materializer | Validate execution key, binding signature and reservation; wrap identical executor and consume entry. |
| Dispatch | Runtime / scheduler hook | Activate the already-recorded contribution. |
| Complete | Runtime / scheduler | Release eligible storage/ownership, remove only the finished NoC demand, retain eligible estimated write diagnostic. |

Preferred area, retained-area floor, proportional quota, search-start area, actual fallback area, physical ownership, estimated traffic, input distance, actual executable traffic, and measured response time are distinct. The profiler measures actual CCG/NoC/DMA activity independently of the scheduler's physical NoC map and temporary locality field. A larger reserved mesh can still contain cores with no assigned groups; the placement cost is a heuristic rather than a throughput or latency guarantee.
