# Spatial Scheduler V3 Implementation Plan

## Goal and code boundary

Implement the policy in [the V3 overview](1_mappingflow_v3_overview.md) under srcs/neuromta/system/software/implementation/spatial_v3/. Implement SpatialCompiler, SpatialScheduler, and SpatialRuntime in spatial_v3/spatial.py and export them from spatial_v3/__init__.py. Put the resource model, pure scoring, placement search, and atomic commit helpers in spatial_v3/spatial_utils.py. The repository's top-level implementation/spatial.py is the public version-selecting entry point: it re-exports the selected version's three classes plus the common FCFS, FRFCFS, and round-robin policies. Keep V1 and V2 in their versioned packages for comparison; complete the public V3 route in STEP 8.

The current top-level dispatcher already selects V3 by default, while spatial_v3/spatial.py is empty. Consequently, ordinary imports through implementation/spatial.py cannot provide the public classes until V3 is implemented. Use direct versioned imports during the earlier implementation stages, and make the default public import an explicit final integration checkpoint.

V3 ranks complete admission plans with the dimensionless score J_A(S). It does not estimate a kernel finish time, a next event, progress since dispatch, or achieved throughput. Architectural compute and transfer rates are used to form offered-demand weights, not to predict duration. Remove the V2 decision path built around kernel_latency(), gamma, predicted t_commit, _linear_progress(), next_event_cycles, and the rho-based window cutoff. Existing compiler and runtime contracts can remain where they do not depend on those predictions.

The first implementation supports Linear, Conv2d, SDPA, Elementwise, Reduction, and MEMCOPY. Search is deterministic for a fixed runtime snapshot and configuration. All trials are private; only the selected complete plan may change live placement state.

## Main classes and functions

Names below are proposed internal names. Keep V3 imports within its package so V2 scoring cannot accidentally enter the new search.

| Component | Data and responsibility | Principal functions or methods |
| --- | --- | --- |
| SpatialResourceSpec | Physical CCG IDs, NoC shape and valid directed-link mask, DMA service-resource IDs, capacities B_q, resource weights omega_q, per-kernel native compute rates P_i, and clock conversion. | from_runtime(), validate_resource_layout() |
| SpatialKernelSpec | Ready execution ID, compiled descriptor and domain, useful work count, legal mesh constraints, fixed tensor locations, minimum tile count, static useful cap, and fixed request n_ccg_req. | build_kernel_spec(), static_compute_limit(), static_mapping_efficiency() |
| ActiveResourceScope | One active execution's fixed mesh and tensor ownership plus trustworthy remaining work and transfer descriptors, or its retained dispatch-time demand footprint. No predicted completion field. | from_dispatch(), refresh_from_observed_state() |
| SpatialBaseContext | Active scopes, valid physical resource reservations, tensor inventory, CCG and memory vacancy, and committed persistent placements at one actual event. | snapshot_base_context(), copy_for_window(), retire_observed_resources() |
| KernelReference | Fixed priority/aging weight w_i, n_ccg_req, and standalone V_dma_ref/V_noc_ref for one ready kernel. | prepare_references() |
| SpatialTrafficUsage | Placement-specific n_ops, directed NoC byte arrays, DMA read/write bytes by actual service resource, eta_i, x_i, reference rate nu_i, normalized demand a_i, and movement totals. | map_kernel_resources(), calculate_offered_demand() |
| SpatialPlacement | A legal provisional mesh, tensor map, allocated banks, persistent-state updates, and SpatialTrafficUsage. Own copies of mutable arrays/maps. | as_mesh_plan() |
| AdmissionEvaluation | Feasibility, J_A(S), V(S), Q(A), Q(A union S), pressure delta, D(S), per-resource aggregate demand, and optional pairwise overlap diagnostics. | evaluate_admission() |
| SpatialCandidate | An independent snapshot of one **complete** sampled prefix, its budgets, placements, and AdmissionEvaluation. | snapshot_candidate() |
| SpatialPlacementPlanner | Private vacancy/tensor state for one window; bounded seed probing and row/column growth for each sampled kernel. | legal_seeds(), prepare_placement(), search_mesh_and_tensors(), apply_provisional() |
| SpatialSearchResult | All feasible complete candidates, the no-admission candidate, selected plan, and bounded-search counters. | search_windows(), select_candidate() |
| SpatialScheduler adapter | Policy ordering, actual-event base refresh, invoking search, committing the winner, and decision diagnostics. | order_ready(), _schedule_joint_actions(), on_complete(), on_dispatch() |
| SpatialRuntime and SpatialCompiler | The existing MeshDeviceRuntime and MeshDeviceCompiler integration, exported from the V3 package. | Constructor and standard runtime/compiler hooks |

Use a single physical-resource index for both traffic and capacities. A NoC field has shape [height, width, 4] in the established top/bottom/right/left order; boundary entries have weight zero and cannot receive traffic. Opposite directions have separate indices as specified by V3. Distinguish DMA reads and writes only when the modeled hardware actually provides independent service; otherwise charge both to the shared channel or controller. If several channels share a controller, represent that controller explicitly as another resource.

## Implementation stages

### STEP 1 — Establish runtime and state contracts

1. Implement SpatialResourceSpec.from_runtime() using the physical device configuration. Convert the simulator's per-cycle compute and byte capacities to the overview's per-second units with the processor clock, or use per-cycle units consistently inside the evaluator; normalized demand must be identical either way. Check NoC direction, subnet aggregation, DMA IDs, shared channels, and positive finite capacities.
2. Define snapshot_base_context() around MeshSchedulingContext.running_kernel_ids, the live vacancy maps, committed tensor locations, and persistent storage. Validate active CCG ownership against the runtime. Keep active meshes and already committed tensors fixed in every trial.
3. Retire active scopes only on actual runtime completion or explicit transfer-retirement events. If the runtime exposes a reliable remaining block/transfer descriptor, update work and traffic from the same remaining scope. Otherwise retain the dispatch-time demand footprint unchanged until retirement. Never infer remaining work from elapsed cycles.
4. Separate compute reservation, outstanding transfer reservation, and tensor lifetime. Audit the current runtime release_kernel()/release_tensor() callbacks: determine whether host-job completion includes all transfers, and add a separate retirement hook only if transfers can outlive it.
5. Specify snapshot ownership for NumPy arrays, tensor maps, SRAM and device-memory vacancy, and persistent-state updates. A new window always starts from the same immutable base.

**Checkpoint:** Active A+B, completion of A, and admission of C leave B's mesh and live tensors intact; waiting through an unrelated event does not reduce B's offered demand.

### STEP 2 — Build static kernel metadata and placement-dependent mapping

1. Implement build_kernel_spec() from compiled descriptors and existing mesh-shape legality checks. Count useful arithmetic operations for compute kernels; count copied elements for MEMCOPY and keep its metadata AI convention at 1. Report unsupported mappings explicitly.
2. Derive n_ccg_cap from legal mapping parallelism, domain geometry, and static problem limits. Do not use a roofline or bandwidth threshold to cap physical tile allocation. Establish n_ccg_req once per invocation from the canonical static useful-parallelism target; keep this denominator fixed across all windows. Record each kernel's minimum legal tile count.
3. Implement static_mapping_efficiency(kernel, mesh) from valid operations versus padded/idle compute lanes, without a communication-stall estimate. For compute kernels, calculate nu_i = P_i eta_i |G_i|. For MEMCOPY, use a documented payload-copy/injection-concurrency capability in elements per second; never apply CCG TOPS to copied elements.
4. Adapt V2's mesh legality, local/DRAM placement, persistent/view handling, and XY route accounting into V3-owned placement helpers. Recompute uncommitted tensor locations and traffic for every trial mesh. Preserve committed locations. Charge each actual transfer once, including shared tensor reuse, while counting a tile again when the runtime reloads it in a later execution stage; do not inherit V2's whole-kernel per-core deduplication without checking stage behavior.
5. Map trial transfers to directed NoC links and to the appropriate DMA read/write channel or controller; retain total DMA bytes and NoC byte-hops for movement scoring. Keep any extra modeled controller/port demands in the same resource vector. Compare estimated per-resource bytes and directions with simulator traces on fixed placements before using them in J_A(S).

**Checkpoint:** For each supported kernel category, a small fixed placement yields the expected work units, eta, traffic, byte-hops, legal mesh, and stable committed tensor locations. Changing mesh shape or tensor location changes only the corresponding placement-dependent quantities.

### STEP 3 — Implement the common, latency-free evaluator

1. Implement calculate_offered_demand(): for compute kernels, a_i(q) = [P_i eta_i |G_i| U_i(q) / n_ops_i] / B_q. Validate zero-work cases and finite values. Give MEMCOPY a transfer-service reference rate; represent a compute-finished kernel with pending transfers as a transfer-only active scope rather than dividing by zero operations.
2. Implement evaluate_admission(base, plan, references, policy) as a pure function. Sum resource demands into A_M(q), calculate Q(M) = sum_q omega_q A_M(q)^2, and subtract the cached Q(A). Use valid-link masks and explicit resource-class weights. Calculate x_i, V(S) = sum_i w_i log(1+x_i), and the DMA/NoC movement cost D(S) against fixed references. Return all components with J_A(S) = V(S) - lambda [Q(M)-Q(A)] - mu D(S).
3. Apply V and D only to newly admitted kernels; include active kernels in both Q(A) and Q(M). Cache base demand and Q(A) once per invocation. Incremental pressure updates may use a_i(q)^2 + 2 A(q)a_i(q), but must remove and replace contributions whenever a provisional placement is remapped.
4. Define the no-admission plan as feasible with exactly zero score. Treat demand above one as a soft pressure cost, not as a feasibility failure or observed utilization. Keep placement feasibility independent of lambda, mu, and score sign.

**Checkpoint:** Hand-check one resource, disjoint links, a shared hotspot, and a controller shared by two DMA channels. Verify that changing only a provisional kernel does not change Q(A), that pairwise overlap matches the expansion of Q, and that the evaluator never emits cycle predictions.

### STEP 4 — Freeze references and assign window budgets

1. Implement prepare_references() once after ready-ordering and before window search. Use deterministic standalone placement for each ready kernel while preserving already committed tensor locations and architectural storage constraints; ignore active **compute** ownership for this reference only. Choose a documented canonical legal mesh/placement and deterministic tie-break. Save n_ccg_req, V_dma_ref, V_noc_ref, and w_i unchanged for all candidate windows.
2. Calculate priority/aging weight from scheduling hints and actual admission opportunities. Keep weight fixed during one invocation. Preserve the existing policy order and starvation-anchor promotion; log the chosen weights so their effect can be inspected.
3. Implement assign_tile_budgets(): reserve all sampled kernels' minimum legal tiles, then distribute currently free tiles in deterministic weighted round-robin up to each static cap. A budget is a maximum for provisional growth, not the denominator of x_i. Return infeasible only when fixed minimum requirements prove the prefix and all longer prefixes cannot fit.
4. Use explicit positive epsilon_dma/epsilon_noc for zero-volume standalone references. Keep theta_dma, theta_noc, lambda, mu, class weights, window cap, and seed-probe budget in a V3 policy configuration with logged defaults.

**Checkpoint:** References, requests, and weights are identical across windows. A two-kernel window gives both kernels a possible legal minimum before distributing surplus tiles; reduced budgets yield x_i below one when useful allocation is reduced.

### STEP 5 — Implement bounded placement search

1. Implement legal_seeds() in row-major physical order. Test the first legal seed and a configured number of alternative free regions; allow a kernel-specific minimum mesh larger than 1 x 1. Validate domain, occupied CCGs, pre-placed meshes, execution buffers, tensor storage, and DMA availability before scoring.
2. For each seed, evaluate a bounded set of tensor-placement alternatives. Grow the current rectangle by one legal row or column at a time, never beyond its budget. Rebuild trial tensor placement, traffic, eta, offered demand, x_i, and the full admission score after every extension.
3. Follow the highest-scoring legal extension even when it is worse than the preceding state. Retain the best placement seen over the entire growth path and all tested seeds, with deterministic ties. A nonpositive local increment is not a placement failure.
4. Apply only the selected placement to the window's private vacancy/tensor state. Earlier provisional placements remain fixed while placing the next sampled kernel. No seed or growth trial may mutate live runtime state.

**Checkpoint:** Fragmented space, asymmetric rectangles, a cache-capacity threshold behind a temporarily worse extension, fixed tensor locations, and a failed later kernel all leave the base and other windows unchanged.

### STEP 6 — Search complete windows and select admission

1. Implement search_windows() over ordered prefixes r = 1..min(r_max, ready_count). Clone the same base for each window, assign fresh budgets, and place sampled kernels in order. Discard an entire window if any sampled kernel cannot be placed; do not save the successful prefix as that window's candidate.
2. Include the no-admission candidate. Continue after a greedy placement failure or high offered demand. Stop only at the configured cap, the end of the ready list, or a monotone structural impossibility such as minimum tile requirements exceeding free capacity.
3. Rank complete feasible candidates by the same J_A(S) used during placement search. Prefer no admission on an exact zero tie. Break other ties deterministically by lower movement and then target order.
4. If active work exists, a selected empty plan means defer dispatch until the next actual event. If there is no active work and ready work exists, dispatch a legal standalone placement of the highest-priority ready kernel even when its soft score is nonpositive. Report an intrinsically unsupported kernel instead of silently waiting forever.

**Checkpoint:** Empty versus positive admission, zero tie, two-kernel complete-prefix failure, A+B to B+C replacement, and idle forward progress follow the V3 overview exactly.

### STEP 7 — Integrate and commit through spatial_v3/spatial.py

1. Implement SpatialScheduler as a MeshDeviceScheduler joint-planning adapter. Reuse schedule_actions() for ready collection, dependency enforcement, policy ordering, and anchor promotion. Replace V2's _base_context() extrapolation with the actual-event snapshot from STEP 1.
2. Implement atomic commit of the chosen complete prefix through the existing MeshKernelAIStats/_commit_kernel_plan() representation. Snapshot and restore CCG vacancy, memory vacancy, tensor placements, kernel placements, and persistent state on failure. Return scheduled (action, state) and suspended (action, state, domain) in the existing runtime shapes.
3. Keep runtime callbacks and workload policy bookkeeping. Update active scope records only after successful commit; remove them on actual completion. Avoid t_commit, predicted_kernel_cycles, makespan_cycles, sequential_cycles, and throughput_work_per_cycle in V3 ranking and public V3 diagnostics.
4. Give policy callbacks and decision hooks V3 admission metadata: selected IDs, J_A(S), V, pressure delta, movement, budgets, meshes, resource-demand peaks, search counts, and scheduler CPU time. The legacy MeshPlanCandidate timing fields must not be populated with fabricated predictions; use a narrow V3 decision record or adjust the shared callback contract if required.
5. Export V3 public classes from spatial_v3/__init__.py and validate this package with direct versioned imports. Do not import the top-level implementation/spatial.py from V3 modules; that file already imports V3 and would create a circular dependency. Leave public dispatch and legacy script compatibility checks to STEP 8.

**Checkpoint:** A full runtime execution through SpatialRuntime dispatches V3 plans, rolls back a failed commit, preserves running allocations, and records actual completion events without consulting a latency estimate.

### STEP 8 — Validate V3 and integrate the public spatial.py entry point

1. Validate the versioned V3 package directly before relying on the public dispatcher. Run deterministic invariants for NoC/DMA resource indexing, nonoverlapping CCG meshes, legal SRAM/DRAM placement, view/persistent tensor reuse, one-time transfer charging, complete-prefix storage, and no mutation by unselected candidates. Run full SpatialRuntime executions for all six supported kernel categories, unequal completion times, active-work replacement, fragmented free space, and a collective with low pressure but high measured stall time.
2. Compare V3 with V2 and V1 using explicit versioned module imports under identical device configurations, workload arrivals, and seeds. Measure **actual** completion time, achieved throughput, fairness/waiting, NoC/DMA stalls, tensor movement, occupied CCGs, and scheduler CPU/wall time. Log utility, pressure, movement, and selected placement; tune lambda, mu, resource weights, floors, window cap, seed count, and budgets on separate calibration and validation workloads. Do not interpret J_A(S) as predicted throughput.
3. Confirm the public contract of srcs/neuromta/system/software/implementation/spatial.py. Keep it as a thin dispatcher, with USE_SPATIAL_RT_VERSION selecting the V1, V2, or V3 SpatialCompiler, SpatialScheduler, and SpatialRuntime classes and __all__ retaining those names plus MeshFCFSScheduler, MeshFRFCFSScheduler, and MeshRoundRobinScheduler. The selector already defaults to 3; retain that default after the V3 package passes direct tests. Remove any unused V2 implementation imports from the dispatcher rather than moving V3 scheduling logic into it.
4. Smoke-test the exact public import used by existing clients: import SpatialCompiler, SpatialScheduler, and SpatialRuntime from neuromta.system.software.implementation.spatial and verify that each is the same class as its spatial_v3.spatial counterpart under the default selector. Instantiate SpatialScheduler with candidate_window and decision_hook, pass it to SpatialRuntime, and use SpatialCompiler in a compiler context. Check the V1/V2 selector branches with runpy.run_module() and an injected USE_SPATIAL_RT_VERSION global, or an equivalent isolated import; retain direct versioned imports for normal baseline experiments. The current globals().get selector is an import-time module setting, not a runtime argument to SpatialRuntime.
5. Run every script that imports the public spatial entry point, including the e2/e3/e4/e5 scheduling experiments and scripts/spatial_compare.py, against V3. Adapt experiment logging that expects V2-only fields such as predicted_kernel_cycles, makespan_cycles, sequential_cycles, or peak_dma_utilization to V3's admission score components and actual completion records. The comparison script also imports classes from the spatial_v1 package; make that baseline import explicit or supply the corresponding package exports before treating the comparison as a passing integration check.
6. Verify that public entry-point execution preserves dependency ordering, policy callbacks, no-admission behavior, idle forward progress, atomic rollback, and active-kernel replacement. Confirm decision logs name the selected V3 scheduler and report actual simulator outcomes without fabricated latency or throughput predictions. If the public import or a script fails, fix the versioned implementation or the adapter and rerun the same entry-point checks.

**Completion criterion:** The default import from implementation/spatial.py resolves to working V3 classes, all existing spatial client paths exercise V3 successfully, V1/V2 remain explicitly selectable as baselines, and measured simulator performance and scheduler overhead are reproducible without a latency-prediction decision path.
