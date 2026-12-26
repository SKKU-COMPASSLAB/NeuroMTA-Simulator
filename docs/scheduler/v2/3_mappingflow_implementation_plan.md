# MappingFlow Implementation Plan

## Goal and integration point

Implementation note: MappingFlow was a provisional name in this plan. The active `SpatialScheduler` uses helpers in `srcs/neuromta/system/software/implementation/spatial_utils.py`.

Implement the algorithm in [MappingFlow overview](2_mappingflow_overview.md) in stages and replace the planning logic of `SpatialScheduler` in `srcs/neuromta/system/software/implementation/spatial.py`. Keep the public `SpatialCompiler`, `SpatialScheduler`, and `SpatialRuntime` entry points. `MeshDeviceScheduler.schedule_actions()` already collects ready kernels, applies policy ordering, and invokes `_schedule_joint_actions()`; MappingFlow should use that hook and return the existing scheduled/suspended action shapes.

The sketch in `.tmp/m1_mappingflow.py` proposes three context classes and `spatial_schedule()`. Turn these into explicit data contracts before replacing the current singleton/pair/triple search. MappingFlow returns a provisional plan. The caller commits only the selected plan.

## Proposed classes and functions

These are internal interfaces; put the pure search and evaluation code in a dedicated MappingFlow module imported by `spatial.py`.

| Component | Responsibility and proposed methods |
| --- | --- |
| `SpatialDeviceSpec` | Hold NoC shape, one CCG tile's compute shape and throughput, physical link/DMA bandwidths, and current cycle. `from_runtime(runtime_context)` converts simulator units and topology. `kernel_latency(kernel_context)` returns positive remaining `L_ccg` in cycles. The sketch's `ccg_shape` is the PE array of one tile, not an allocated mesh shape. |
| `SpatialKernelContext` | Hold execution ID, kernel/latency metadata, issue cycle, predicted commit cycle, remaining traffic `U_noc`/`U_dma`, occupied physical CCG IDs `U_ccg`, and remaining `n_ops`. Provide `copy()` and `update(timestamp, progress_model)`. |
| `SpatialDeviceContext` | Own the running and provisional kernel contexts. Provide `copy()`, `update(timestamp)`, and `with_trial(kernel_context)`; validate array shapes and nonoverlapping CCG assignments. |
| `SpatialEvaluation` | Immutable result containing NoC/DMA demand arrays, per-kernel corrected latency and progress, next-event time, and throughput. `evaluate_context(device_spec, context)` implements overview §3 once. |
| `MappingKernelSpec` | Bind each ready action to its compiled descriptor, tensor metadata, domain, arithmetic intensity, CCG limit, and fixed tensor placements. Build with `build_kernel_spec()` and `compute_ccg_limit()`. |
| `MappingPlacement` | Provisional mesh `G_i`, tensor placement `Z_i`, allocated banks, traffic, `L_ccg`, and kernel context. Carry enough data for an atomic commit. |
| `MappingCandidate` | Independent snapshot of one window's successfully placed prefix, with placements, contexts, score, and utilization. Never retain references to mutable trial state. |
| `MappingResourceEvaluator` | `evaluate_resource_usage(kernel, mesh, tensors, runtime_context)` maps the four traffic fields from overview §7 to physical NoC links and DMA channels, producing `U_noc`, `U_dma`, and `L_ccg`. |
| `MappingFlowPlanner` | `spatial_schedule()`, `generate_candidate()`, `find_pivot()`, `initial_placement()`, `expand_mesh()`, `evaluate_placement()`, `should_expand_window()`, and `select_candidate()`. Search and select; never dispatch. |
| `SpatialScheduler` adapter | Build the base context, invoke MappingFlow inside `_schedule_joint_actions()`, restore exploratory placement state, atomically commit the winner, and return scheduled/suspended actions through the current runtime API. |

In the sketch, `util_noc` and `util_dma` are remaining traffic, so name them `U_noc` and `U_dma`; `rho_noc` and `rho_dma` are the derived utilization arrays. Represent `U_ccg` as physical IDs or a mask with an explicit ID map. Fix NoC array axes/direction order and index DMA arrays by physical DMA ID. Keep cycle, traffic, and operation units consistent; document whether throughput is expressed in operations/cycle or TOPS. Define empty-context, zero-work, and MEMCOPY behavior before implementing the evaluator.

## Implementation stages

### 1. Define data and runtime contracts

1. Map sketch fields to simulator topology, per-CCG compute throughput/cache, per-link and per-DMA capacity, current cycle, and running kernel IDs. Document fields that must be estimated.
2. Establish the source of **remaining** operations and traffic for dispatched kernels. `MeshSchedulingContext.running_kernel_ids` supplies identities; runtime placement and progress must be read or tracked separately. `update(timestamp)` advances from the last observed cycle once, removes completed contexts, and retains live CCG allocations.
3. Specify ownership and copying for NumPy arrays, tensor placements, memory vacancy, and persistent tensor state. Trial scoring and a new sampling window must not mutate the base context or simulator.
4. Define deterministic tie breaks and the sampling bound (`candidate_window` and eligible target count). Keep policy ordering, workload dependencies, and domain restrictions.

**Checkpoint:** Clone/update a context with running kernels; verify independent arrays, stable CCG ownership, and correct removal at completion.

### 2. Implement the shared evaluation function

1. Implement `kernel_latency()` for remaining computation and assigned CCGs. Ensure a nonempty MEMCOPY has a positive execution-time estimate.
2. Implement `evaluate_context()`: remaining traffic divided by remaining `L_ccg` and bandwidth gives `rho_noc`/`rho_dma`; only used resources contribute to each `gamma_i`; then calculate corrected latencies, earliest completion, progress factors, and `P(M)`.
3. Use this one function for pivot, initial placement, mesh extension, sampling continuation, and final selection. Return utilization and per-kernel diagnostics alongside the score.
4. Separate actual progress refresh at a scheduling invocation from temporary next-event prediction. Evaluation must be read-only.

**Checkpoint:** Check hand-calculated independent and shared-link/shared-DMA cases, partial running-kernel progress, and the overview's MEMCOPY work-counting convention.

### 3. Prepare kernel metadata and placement/resource estimates

1. Implement `build_kernel_spec()` using compiled descriptors and existing arithmetic-intensity helpers where applicable. Supply an explicit roofline-based `compute_ccg_limit()` bounded by supported mapping, output parallelism, domain size, and available CCGs. The overview leaves the formula unspecified; record its units and chosen rule.
2. Plan `Z_i` while respecting fixed tensor locations, views, persistent storage, local-cache capacity, and DRAM/DMA availability. Recompute tensor placement when the mesh changes.
3. Produce per-link and per-channel traffic, including the overview's intra-mesh and outer-mesh fields. Existing `_estimate_noc_cycles()` and `_estimate_memory_traffic()` provide scalar estimates, not the required `U_noc`/`U_dma` arrays; reuse only matching transfer/routing logic.
4. Convert each feasible `(K_i, G_i, Z_i)` into a `MappingPlacement` and `SpatialKernelContext`. Reject unsupported shapes, occupied/out-of-domain tiles, memory-allocation failure, and invalid latency before scoring.

**Checkpoint:** Inspect generated placements and traffic for small single-kernel cases and compare new resource estimates with current scalar estimates.

### 4. Implement pivot and greedy placement search

1. Traverse vacant tiles in row-major order. `find_pivot()` checks whether a supported allocation up to `n_ccg_max` can be anchored there, forms feasible `1 x 1` trials, and selects by the shared full-context score.
2. `initial_placement()` estimates the smallest mesh that can hold unplaced tensors locally and scores feasible cache-resident alternatives. If none fits within the limit, use a `1 x 1` mesh with those tensors in DRAM. Preserve previously fixed locations.
3. `expand_mesh()` tries each feasible one-row or one-column extension. Recalculate `Z_i`, traffic, latency, and full-context score; follow the best extension, but remember the best placement along the entire path, including the initial one.
4. Add only the chosen placement to the working context. Never resize running or earlier provisional kernels. Stop a window at the first placement failure and preserve its successful prefix.

**Checkpoint:** Test asymmetric shapes, blocked neighbors, equal scores, DRAM fallback, and failure of a later sampled kernel; verify trial isolation.

### 5. Implement window sampling, selection, and commit

1. `spatial_schedule()` takes policy-ordered eligible targets and explores prefixes `r = 1..N` within `candidate_window`. `generate_candidate()` starts each window from a fresh copy of the same updated base context and advances a `cursor` through the sampled prefix.
2. Save only nonempty snapshots. Evaluate the combined running-plus-candidate context after each window. Apply the provisional continuation condition `max(rho_noc) <= sigma_noc` **and** `max(rho_dma) <= sigma_dma`; make thresholds configurable because overview §11 says this heuristic may change.
3. Rank saved candidates by the shared throughput function over running and newly placed kernels. Return an empty schedule if none is feasible. Unselected targets do not contribute work to the score.
4. In the scheduler adapter, restore exploratory simulator state, atomically commit the winner's complete prefix, and suspend all unselected actions. Roll back the group if any commit fails. Preserve policy/starvation handling, `on_dispatch` and completion callbacks, decision metadata, and runtime return types.

**Checkpoint:** Verify independent windows, a prefix shorter than `r`, empty results, contention favoring a smaller candidate, and rollback after commit failure.

### 6. Replace the old planner and measure efficiency

1. Switch `SpatialScheduler._schedule_joint_actions()` to MappingFlow and remove the old singleton/pair/triple ranking after integration checks. Keep reusable placement helpers only where their behavior matches the new model.
2. Run existing spatial and multi-workload scenarios. Verify no CCG overlap, legal tensor placement, dependency order, complete execution, and deterministic decisions. Include MEMCOPY and mixed kernel types.
3. Record windows, pivot/extension trials, evaluator calls, scheduler CPU time, CCG occupancy, predicted throughput, realized throughput, NoC/DMA utilization, kernel latency, and workload completion time.
4. Compare MappingFlow with the current spatial scheduler on identical traces and hardware settings. Report scheduling overhead as well as achieved simulator performance. Separate prediction error from search quality; repeat across mesh sizes and contention levels, retaining the old scheduler as an experimental baseline until results are reproducible.

**Checkpoint:** A complete spatial run uses MappingFlow, satisfies placement invariants, and produces measured scheduling-cost and realized-throughput comparisons.

## Decisions to resolve before their implementation stages

- **Live progress:** Identify runtime counters for completed traffic/work. If unavailable, specify the linear-progress approximation and reconciliation at each scheduling event.
- **Physical resources:** Confirm directional/shared NoC links, subnet capacity, and per-DMA bandwidth. The evaluation arrays must match physical resource indices.
- **Cache and tensor lifetime:** Define which unplaced tensors must fit locally for an initial mesh and how persistent/view storage is reserved across windows.
- **Search parameters:** Record the concrete roofline cap and initial `sigma_noc`/`sigma_dma` values; expose them for experiments.
- **Commit representation:** Check whether `MeshKernelAIStats` can carry a MappingFlow placement. If necessary, add a narrow conversion at commit rather than coupling the search model to mutable runtime objects.
