# Overview

The [Spatial V4 Overview](1_spatial_v4_overview.md) document specifies the requirements for implementing `spatial_v4`.
Implementing `spatial_v4` according to that document requires substantial modifications to the existing compiler implementation in the simulator.
Therefore, this document describes **how to modify the existing compiler and scheduler** and specifies **the implementation plan for `spatial_v4`**.


# Compiler and Scheduler Rearchitecturing

## Modifications

* The compiler determines the number of CCG tiles to be allocated to each kernel and the optimal CCG mesh shape. Previously, the compiler was not involved in determining the number of CCG tiles or the CCG mesh shape at all. Going forward, the compiler will determine the optimal number of CCG tiles and the optimal CCG mesh shape and specify them as separate attributes in `MeshDeviceCompiledKernelStats`. 
* The mechanism in which the scheduler (or runtime) calls `MeshDeviceCompiledKernelStats.place()` to allocate CCG tiles to a kernel that has not yet been placed remains unchanged, but the scheduler respects the optimal CCG mesh shape specified by the compiler. The `sequential`, `preemptive`, and `virtual` schedulers allocate as many CCG tiles as specified by the optimal CCG mesh shape to each kernel whenever possible. However, if the device size (or the virtual instance size in the case of `virtual`) is smaller than the optimal CCG mesh or has a different shape, they may intentionally reduce the CCG mesh size. In the case of `spatial`, CCG tiles are allocated according to the rules specified in the document.

## Modification Plan

### Step 1 — Establish compile-time inputs and metadata

Pass the target device's CCG mesh and architectural limits from MeshDeviceRuntimeContext (api/common.py) into MeshDeviceCompiler.compile() (utils/compiler.py); pass a known virtual domain when available. Add separate fields to MeshDeviceCompiledKernelStats for the compiler-selected core count, preferred mesh shape, and certified equal-area shapes with executable mapping variants. Keep ccg_tile_mesh and place()/unplace() for the concrete physical placement (including an explicit manual placement), never for the preferred shape, so releasing a kernel does not erase its compiled choices. Validate shape dimensions, area, device bounds, and the manual pre-placement contract.

### Step 2 — Choose each kernel's mapping after fusion

After kernel fusion and before emitting workload actions, select one core count and preferred power-of-two shape for each final kernel descriptor. Use useful parallelism, arithmetic intensity, mapping efficiency, SRAM needs, communication constraints, and the target architecture to choose a practical parallel-efficiency knee rather than the largest area by default. Emit only equal-area reshapes backed by an executable per-core work partition/dataflow variant or a verified semantics-preserving remap. Define an explicit sizing policy for direct compiler calls without a device target; do not silently invent a physical mesh.

### Step 3 — Make placement honor the compiled choice

Update the shared placement functions in utils/scheduler.py—_get_shape_plans(), _get_singleton_plans(), _place_kernel(), and commit validation—to read the new metadata without overwriting it. Sequential, preemptive, and virtual schedulers first try the preferred shape/count. If the device or assigned virtual domain is structurally too small or differently shaped, permit a smaller **executable** fallback; transient occupancy alone is not a reason to change size. Keep this fallback separate from Spatial V4: V4 considers only certified equal-area reshapes and queues the kernel if none fits. Preserve the existing dynamic-shape policy of V1–V3 until those implementations are migrated. A manually pre-placed mesh remains authoritative, subject to domain and mapping validation.

### Step 4 — Integrate materialization and verify the contract

Keep physical reservation and MeshDeviceCompiledKernelStats.place() in the scheduler commit path; make MeshDeviceRuntimeKernelMaterialzer validate that placement and materialize its matching executable variant. On completion, release only the physical placement. Reject a placement that violates its selected variant, tensor constraints, or scheduler-specific core-count rule before dispatch; preserve rollback and retry behavior. Check compilation after fusion, manual placement, equal-area reshape, smaller-device/virtual fallback for non-spatial schedulers, strict V4 queuing, and compatibility with sequential, preemptive, virtual, and legacy spatial execution. These are shared prerequisites for the later Spatial V4 scheduler implementation.


# Spatial V4 Implementation Plan

The four steps above establish the shared compiler and placement contract. The steps below implement the **spatial** scheduling policy in `srcs/neuromta/system/software/implementation/spatial_v4/`. Keep the public names `SpatialCompiler`, `SpatialScheduler`, and `SpatialRuntime`; use `spatial.py` for the runtime adapter and `spatial_utils.py` for the bounded search and physical-resource helpers. The current V4 module is empty, while the public `implementation/spatial.py` selector already points to it by default. Use the V3 traffic collector as a reference, but do not carry over its sampling windows, dynamic core sizing, or reconstruction of `MeshDeviceCompiledWorkload` for candidate evaluation.

### Step 1 — Establish the V4 API, policy, and strict compiled-size boundary

Implement `SpatialCompiler(MeshDeviceCompiler)`, `SpatialScheduler(MeshDeviceScheduler)`, and `SpatialRuntime(MeshDeviceRuntime)` in `spatial_v4/spatial.py`, and export them from the V4 package. Keep constructor arguments compatible with existing spatial experiment scripts where their meaning is shared. Define a minimal `SpatialPolicy` containing `max_ready_kernels`, Core/NoC/DMA weights, and `anchors_per_shape`; validate positive budgets and nonnegative weights summing to one. Use a fixed one-second capacity reference internally for dimensionless pressure. It is a unit convention, not a tunable policy value. Examine every compiler-certified equal-area shape; defer geometric lookahead and refinement until their benefit justifies the added CPU cost. Map `max_ready_kernels` to the shared scheduler's candidate window and delegate RR/FCFS/FRFCFS, workload-priority, and starvation-aware **ordering** to the existing policy hooks. The V4 admission rule remains a strict ordered prefix, including when a policy previously allowed bypassing a blocked head.

Override `_use_joint_planning()` to return true and `_allow_compiled_core_fallback()` to return false. Reject a V4 kernel with no device-targeted `fixed_core_count` or no executable equal-area shape for its runtime domain instead of falling back to the shared dynamic search; distinguish this structural incompatibility from temporary occupancy, which leaves the kernel queued. Keep a manual physical mesh only if it has the compiled core count, is certified for that shape, and lies in the scheduling domain. Before performance comparisons, make the compiler's current largest-useful-count sizing rule an explicit baseline and add an offline parallel-efficiency-knee option; this changes compilation, never the runtime core count.

### Step 2 — Build the completion-driven physical pressure ledger

In `spatial_utils.py`, use a compact immutable resource specification (physical CCG coordinates, valid directed NoC links, DMA service IDs, and per-resource capacities), one per-kernel contribution record (owned cores, useful operations per core, bytes per directed NoC link, bytes per DMA channel), and one mutable working state for a scheduling invocation. Derive capacities from `MeshAcceleratorRuntimeContext`; normalize `C`, `N`, and `D` against each resource’s capacity in the **same fixed one-second** interval. The common interval has no effect on candidate ordering; only the physical capacity ratios and resource weights do. Implement `project_noc_to_ccg()` using only valid incident links and `build_spatial_pressure()` as `U = weight.core * C + weight.noc * Project(N)`. Keep `D` in its native channel array; it must never be projected into `U`. Construct the hard ownership mask `B` from actual CCG reservations, separately from numerical pressure.

`SpatialScheduler.on_complete()` removes only the completed execution's contribution, then recomputes aggregate pressure. Preserve a separately identified transfer contribution if the hardware permits a DMA write to outlive its host job; retire it when the hardware reports actual completion. Initial dispatch uses the same empty-ledger path. Ensure the scheduler sees all actual completions at a timestamp before generating the next schedule, so released ownership and pressure are reflected together. Tensor residency remains in the existing runtime inventory and is not erased merely because its producing kernel finished.

### Step 3 — Map one fixed-size physical candidate without changing live state

Implement `map_candidate(workload, kernel_stats, mesh, tensor_inventory, working_state)` and a read-only tensor-placement planner. Input shapes come only from `kernel_stats.legal_reshapes`; enforce `mesh.size == fixed_core_count`, the selected executable variant, domain bounds, free CCG ownership, SRAM/buffer limits, and reuse of committed tensor locations. The planner returns provisional bank allocations and DMA-channel choices without calling `place()` or changing runtime vacancy. Factor the runtime's existing per-kernel stage/mapping logic into shared functions that accept the original workload, kernel descriptor, provisional tensor locations, and physical mesh. Use those functions for both candidate traffic extraction and final materialization instead of constructing a shadow `MeshDeviceCompiledWorkload`.

Return useful operations **per physical CCG from logical work assignments, not LD/EX/ST stage counts**, bytes on each physical directional NoC link, and DMA read/write bytes on each physical service channel. Trace inter-core and DMA-to/from-core transfers over the simulator's actual routes; count each transfer once on every traversed link, including multicast or collective paths, while recording its channel service separately. Cover Linear, Conv2d, SDPA, Elementwise, Reduction, and MEMCOPY, including idle cores and partial-copy bytes. Compare a mapped candidate's physical traffic and executable mapping with the materialized job on small representative kernels before using these numbers to rank placements.

### Step 4 — Screen certified shapes and anchors with `B` and `U`

Implement `screen_anchors(working_state, kernel_stats, domain, policy)` with stride-one, no-padding rectangular max pooling (for example, NumPy sliding windows). Consider the compiler-preferred shape first, followed by certified alternatives in a deterministic order. For each equal-area power-of-two shape, `MaxPool2D(B, shape) == 0` is a hard legality filter. Rank the remaining anchors by ascending `MaxPool2D(U, shape)`; break ties deterministically by secondary pressure/locality and row-major coordinates. Pass at most `anchors_per_shape` anchors per shape to `map_candidate`, and inspect every certified shape. If the bounded anchor probes yield no legal mapping for the current ordered kernel, continue through its remaining free anchors before declaring it blocked; an anchor budget must not create a false deadlock. A manual placement contributes exactly its own anchor if legal. This screening reads the current `U` **before** adding the candidate's own NoC or DMA traffic. Verify masks at device boundaries and in fragmented domains, and confirm that changing channel-only `D` cannot change the screened anchors.

### Step 5 — Generate one bounded ordered-prefix schedule

Implement `generate_spatial_schedule(ready_ids, action_map, runtime_context, persistent_tensors, ledger, policy)` as the main scheduling loop, called by `SpatialScheduler._schedule_joint_actions()`. Start from the current ledger after processing any completions at this event and the actual memory/ownership snapshot; take only the first `max_ready_kernels` *already-ready* IDs from the existing order. For each kernel, screen legal shapes/anchors, map feasible candidates, and evaluate the prospective physical cost

```text
J = weight.core * mean_valid(C_total²)
  + weight.noc  * mean_valid(N_total²)
  + weight.dma  * mean_valid(D_total²)
```

Use the same capacity references for every trial. For the first implementation, choose lower `J`, less additional movement, and deterministic coordinates. A later, measured extension may add bounded geometric lookahead to preserve space for subsequent fixed-size ready kernels. After selecting a provisional placement, update its `B/C/N/D` in the working copy and rebuild `U` from **Core plus NoC only**. Its routed DMA traffic enters `N` at this point, so the *next* ready kernel sees it. Stop at the first unplaceable kernel and leave it and all lower-ranked kernels queued. Defer optional refinement; if later added, it may alter only new provisional shapes/anchors and must remap their tensors and routes without moving running work or changing a compiled core count. If the device is idle, dispatch a legal fixed-size head placement rather than deferring solely because of a soft cost. Do not use predicted completion times, future-ready successors, or V3 sampling windows.

### Step 6 — Commit, materialize, and retire the plan as one contract

Represent the selected prefix as placements carrying their physical mesh, executable variant, provisional tensors/banks, and `C/N/D` contribution. In `commit_spatial_plan()`, recheck current vacancy, legal shape/area, domains, tensor lifetime, and memory allocations, then reserve with the shared `MeshDeviceScheduler._commit_kernel_plan()` (passing the domain and certified allowed shapes) and `MeshDeviceCompiledKernelStats.place()` path. Commit the whole accepted prefix or restore all reservations and tensor placements if any member fails; keep rejected actions pending for the next real scheduling event. Extend the materializer/scheduler transaction hooks so a failure while building any HostJob also discards V4 provisional policy state. Promote contributions to the active ledger exactly once after each HostJob dispatch succeeds, not during anchor screening; a completion removes exactly that execution's contribution. The existing runtime completion path remains responsible for releasing its physical CCG placement and scheduled tensor lifetimes.

Keep `SpatialRuntime` thin: reuse the shared runtime submission, completion, logging, and materialization paths, adding only the hooks needed for V4 ledger commit/retirement. The public `implementation/spatial.py` version selector should then execute V4 by default while explicit V1/V2/V3 selection remains available for comparisons.

### Step 7 — Validate correctness, search cost, and measured efficiency

Add focused tests for fixed core count across different concurrency levels; certified reshape and manual placement; blocked-head queuing; disjoint co-located meshes; MaxPool masks and deterministic ties; `U` excluding direct DMA-channel pressure while including routed DMA NoC bytes; per-kernel ledger removal on simultaneous completions; persistent tensors and delayed transfer retirement; and full-prefix rollback after an invalid candidate or materialization failure. Check every supported kernel family against its actual materialized mapping. Run sequential, preemptive, virtual, and explicit V1/V2/V3 compatibility tests after the shared runtime hooks change.

Finally, use the existing kernel-level and multi-workload experiments to compare V4 with V1/V2/V3 and virtual scheduling. Record actual mean/P95/worst response time, throughput, waiting time, fragmentation, admitted-prefix length, NoC/DMA stalls, and scheduler CPU time. Include synchronized and phase-shifted identical-CNN arrivals; vary the certified reshape set, pressure weights, and anchor budget; evaluate lookahead or refinement only as later ablations. Treat these simulator measurements as evaluation outputs, never as inputs to V4's runtime placement score. Report compiler-size sensitivity separately, since an oversized fixed mapping can still cause head-of-line waiting even when the placement search is correct.

Validation measurements and reproduction commands are recorded in [Spatial V4 Step 7: Validation and Measured Efficiency](3_spatial_v4_step7_validation.md).
