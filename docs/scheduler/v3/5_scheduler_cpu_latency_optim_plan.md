# V3 Scheduler CPU Latency Optimization Plan

## Goal and baseline

Reduce the CPU time spent making V3 spatial scheduling decisions while retaining legal placements and useful simulation throughput. Change the mesh search first; consider Numba only after measuring that change. This plan does not change the admission score or introduce kernel latency prediction.

The current `search_mesh_and_tensors()` starts from small legal seeds and repeatedly extends a mesh by one row or column. Each extension can run tensor placement, stage mapping, traffic collection, and scoring. `prepare_references()` also maps standalone meshes. The existing e4.2 validation run provides a comparison point: 144 ordered kernel pairs, 280 scheduling decisions, about **623 s of scheduler CPU time**, and **3,223,686 simulated cycles** for V3 versus **3,320,203** for sequential. Keep the same workload set and simulator configuration for before/after measurements.

### Step 1 — Measure the cost of each search stage

Add lightweight, opt-in counters and CPU timers around `SpatialScheduler._schedule_joint_actions()`, `prepare_references()`, `search_windows()`, and `search_mesh_and_tensors()`. Within placement search, separate time and counts for rectangle/availability checks, `plan_tensor_placements()`, `map_kernel_resources()`, `evaluate_admission()`, and placement-cache hits. Record total CPU and wall time per scheduling decision, including reference preparation, search, and commit; keep instrumentation overhead small and report cold and warm runs separately.

Run the current policy on the e4.2 pair set and a representative e3/e5 multikernel workload. Save per-decision median, p95, maximum, and total CPU time, candidate and mapping counts, simulated cycles, and selected meshes. Use these measurements to confirm how much time repeated mesh growth and traffic mapping actually consume.

### Step 2 — Replace incremental growth with maximum-first placement

Refactor `search_mesh_and_tensors()` and its helpers into a cheap feasibility phase followed by a mapped-placement phase. For each kernel, set an initial tile target from its CCG cap, assigned window budget, and currently free tiles. Respect `min_ccg`, the effective-core floor, fixed meshes, domain boundaries, shape support, active allocations, tensor aliases, and memory reservations. A fixed mesh is checked exactly once and is never resized.

For an unconstrained mesh, rank rectangle shapes near the target by similarity to the cached standalone reference shape, then use a deterministic origin order. The current standalone reference is the first legal largest-area mesh, so treat it as a **preferred geometry**, not as a measured runtime optimum. At each target, inspect the closest representable area at or below that target and try its supported shapes and origins. Check domain geometry and free CCGs first, then run `plan_tensor_placements()` only for geometrically legal trials. Call `map_kernel_resources()` and `evaluate_admission()` only after a complete legal tensor placement exists. Reuse the existing event-local cache for identical mesh and tensor choices. Compare only a small, configurable number of fully mapped legal alternatives before choosing the best score at that size.

If every shape and origin at the current size fails, halve the target and retry until the minimum legal size or effective-core floor is reached. Return no placement if all levels fail. Do not shrink a legal mesh solely because a smaller mesh might score better. Preserve `search_windows()` prefix selection, no-admission and standalone candidates, balanced Conv/Linear anchors, and atomic commit. Keep the old growth search behind a temporary policy option for an A/B comparison and rollback during validation.

### Step 3 — Validate CPU savings and scheduling quality

Test the new search with fragmented free space, incompatible shapes, fixed placements, tensor-memory failures, halving to a legal size, exhaustion below a core floor, deterministic ties, and unchanged live state after failed trials. Verify that the search terminates and that all committed placements satisfy the existing checks.

Compare both search policies on the same e4.2 pairs, then run e3 and e5 smoke workloads. Report scheduler total/median/p95/worst CPU time, geometry probes, tensor plans, traffic mappings, cache hits, selected CCG counts, and simulated cycles. As provisional acceptance gates, seek a substantial reduction in total and tail decision time (target **at least 2×**), retain correctness, and avoid losing the current V3 advantage over sequential on the e4.2 aggregate. Inspect pairs known to be sensitive to mesh size, including `conv2d_large + linear_small`, `conv2d_medium + conv2d_medium`, and small Reduction/Elementwise pairs.

Maximum-first allocation may over-allocate kernels whose synchronization cost rises with mesh size. If compact Reduction/Elementwise cases regress, test one bounded compact-mesh anchor for those kernel classes or select the old path for them; do not restore unrestricted row/column growth. Choose the default policy only after the CPU and simulated-cycle comparison is recorded. Retain the alternative behind the policy option if the trade-off is workload-dependent.

### Step 4 — Apply selective Numba JIT only if profiling justifies it

Reprofile the accepted Step 3 policy. If CPU time is still dominated by repeated numeric loops, prototype `numba.njit` helpers for isolated operations such as rectangle vacancy scans, demand-array aggregation, or admission-score arithmetic. Pass fixed-type scalars and NumPy arrays across the JIT boundary; benchmark conversion cost, first-call compilation, warmed-up execution, and end-to-end scheduling time before adopting each helper. The repository already uses a selective `@numba.njit` path in `runtime_utils.py`; follow that pattern where short inputs make compilation overhead significant.

Keep the public `MeshDeviceScheduler.schedule_actions()` API and the sequential, preemptive, and virtual schedulers unchanged. That method orchestrates Python runtime objects and callbacks, so compiling it wholesale is unlikely to give Numba's fast nopython execution. If profiling instead identifies tensor planning or stage-plan construction as the dominant cost, optimize their caching or data flow rather than forcing JIT onto object-heavy code. Adopt JIT only when a warm-run end-to-end benchmark shows a meaningful additional gain without changing selected placements or simulated cycles. See the [Numba performance tips](https://numba.readthedocs.io/en/stable/user/performance-tips.html) and [five-minute guide](https://numba.readthedocs.io/en/stable/user/5minguide.html) for nopython behavior and compilation overhead.


## Step 1 measurement (completed)

The opt-in profiler in `SpatialScheduler(profile_search=True)` measures inclusive and direct CPU time per stage. The separate [profiling runner](../../../scripts/e4_2_kernel_scheduling_efficiency/profile_spatial_search.py) uses the e4.2 V3 policy and writes per-decision results under `scripts/e4_2_kernel_scheduling_efficiency/.cache/scheduler_cpu_profile/`, leaving the original experiment files intact.

| e4.2 baseline, 144 ordered pairs, 8 workers | Measured value |
| --- | ---: |
| Decisions | 280 |
| Scheduler CPU sum | 627.49 s |
| CPU time per decision: median / p95 / maximum | 0.661 / 12.022 / 18.631 s |
| Simulated cycle sum | 3,223,686 |
| Resource mappings / mapping-cache hits | 3,003 / 695 |
| Accepted one-row/column growth steps | 2,094 |
| Extension rectangle probes | 9,944 |

Every pair's simulated cycle count matched the earlier unprofiled e4.2 validation results. `prepare_references()` took 172.61 s inclusive and `search_windows()` took 451.84 s inclusive. Across both paths, `map_kernel_resources()` ran 3,003 times and took 586.94 s inclusive (93.5% of scheduler CPU). Within those mappings, stage-plan generation plus traffic traversal took 453.01 s, detached shadow-kernel construction took 127.55 s, and tensor placement took 34.42 s. These are separately timed branches; do not add inclusive parent totals to child totals. By comparison, direct CPU time in `legal_seeds()` and `_mesh_extensions()` was only 0.043 s and 0.076 s. The expensive part of incremental growth is remapping each candidate, rather than checking rectangle geometry.

A bounded e3.2 run completed 7 kernels at cycle 70,302 in 7 decisions, with 0.334 s of scheduler CPU. A repeated `conv2d_large + linear_small` pair used 18.36 s on its first run and 11.87 s on its second, with identical 85,729 simulated cycles. The warm run still spent 7.02 s generating stage plans, 2.42 s traversing traffic, and 1.96 s building shadow kernels. The cold/warm difference is concentrated in shadow-kernel setup; its cause has not been isolated.

**Decision for Step 2:** Reduce the number of full resource mappings and standalone-reference trials. Retain a small bound on legal alternatives; geometry checks alone are too cheap to deliver a large speedup. Reassess JIT only after the mapping count falls. The 65 existing V3 unit tests passed with profiling disabled by default.


## Step 2 implementation and A/B result

The production V3 policy now defaults to `mesh_search_mode="max_first"`; `"growth"` retains the previous search for comparison. The new search starts at the smaller of the static cap, assigned budget, and free CCG count. It orders supported rectangles at the largest representable area by proximity to the standalone reference's aspect ratio, checks shape and CCG vacancy before tensor placement, maps traffic only after tensor placement succeeds, and halves its target if no placement works. Fixed meshes stay fixed. The policy caps scored legal alternatives at two by default.

A bounded compact anchor is retained for cache-resident Reduction and Elementwise kernels, including a mixed pair with one other kernel. Every such pair applies the existing effective-core floor so a large Conv2d/Linear cannot be shrunk by this extra candidate. Admission scoring and the no-admission, standalone, balanced-split, and commit paths are unchanged.

| Same 144 ordered e4.2 pairs, 8 workers | Growth baseline | Max-first only | Max-first with guarded compact anchors |
| --- | ---: | ---: | ---: |
| Scheduler CPU sum, s | 627.49 | 278.61 | 297.40 |
| Decision CPU median / p95, s | 0.661 / 12.022 | 0.247 / 4.193 | 0.334 / 4.148 |
| Resource mappings | 3,003 | 866 | 1,038 |
| Simulated cycle sum | 3,223,686 | 3,251,213 | 3,226,996 |

The guarded variant uses **2.11× less scheduler CPU** and **65% fewer resource mappings** than growth. Its simulated cycles are **0.10% higher** than growth but remain below the sequential result of 3,320,203 cycles. Of 144 pairs, 134 had identical cycles, 3 improved, and 7 regressed. Co-located first decisions used an average of 20.3 CCGs, up from 14.7; 22 such decisions used all 32 CCGs, up from 12. More cores therefore helped occupancy, but did not guarantee better completion time. Compact solo admissions still leave CCGs idle when the score prefers them.

The largest remaining regressions are `elementwise_large + linear_small` (5,910 → 7,418 cycles) and `elementwise_small + reduction_medium` (76 → 960). For `elementwise_medium + elementwise_medium`, the compact 2+2 CCG candidate exists, but its score of 1.5075 loses to the 16+16 candidate's 1.6219, raising execution from 76 to 344 cycles. These are candidate-ranking limitations; the measured CPU gain does not resolve them. The seven-kernel e3 smoke completed at the same cycle 70,302, while scheduler CPU fell from 0.334 s to 0.143 s. The V3 unit suite passed 68 tests, including new maximum-first geometry, halving, and fixed-mesh cases.

Full per-decision artifacts are in `scripts/e4_2_kernel_scheduling_efficiency/.cache/scheduler_cpu_profile/`: `results.json` (growth), `max_first_raw.json` (no compact anchors), and `max_first_guarded.json` (final guarded policy). This completes the CPU search optimization and provides the quality baseline for Step 3.


## Step 2 refinement: per-kernel mesh selection before placement

The V1 scheduler searches a kernel's standalone shape plans before fitting multiple kernels into the domain. V3 now follows that ordering without using V1's cycle or bandwidth prediction. `preferred_standalone_cores()` chooses a target from useful parallelism and input tensor tile count, and `preferred_standalone_shape()` chooses a deterministic supported rectangle before tensor placement or traffic mapping. Small Elementwise kernels begin with two CCGs; small Reduction kernels begin with one. Large streaming Elementwise and Reduction kernels retain up to the full useful CCG cap. Fixed meshes remain exact. If the target shape cannot map, reference preparation tries other legal shapes, while the window search reshapes and then halves its target as before.

The event-local mapping cache now also serves standalone reference trials. A cached result is reused only when the mesh, tensor mode, CCG vacancy, memory vacancy, and tensor snapshots match. This avoids repeating full stage-plan generation for an unchanged trial. The separate compact anchor is skipped when its budget is no smaller than the kernel's preferred standalone placement.

| Same 144 ordered e4.2 pairs, 8 workers | Previous guarded max-first | Refined preselection and cache |
| --- | ---: | ---: |
| Decisions | 280 | 279 |
| Scheduler CPU sum, s | 297.40 | 188.20 |
| Decision CPU median / p95 / maximum, s | 0.334 / 4.148 / 12.027 | 0.106 / 2.431 / 10.436 |
| Resource mappings | 1,038 | 589 |
| Mapping-cache hits | 140 | 344 |
| Simulated cycle sum | 3,226,996 | 3,224,738 |

The refined policy uses **1.58× less scheduler CPU** than the preceding max-first policy and **3.33× less** than the original growth search (627.49 s). It improves the total simulated cycles by 2,258 over the preceding max-first policy, although it remains 1,052 cycles (0.033%) above growth. In particular, `elementwise_medium + elementwise_medium` returns from 344 to 76 cycles, and `elementwise_small + reduction_medium` from 960 to 76 cycles. `elementwise_small + elementwise_small` increases from 8 to 23 cycles; the small-mesh preference is a heuristic and is not guaranteed to minimize measured execution time for every pair.

**Remaining CPU hotspot.** Across 589 full resource mappings, `create_stage_plans()` accounts for 83.78 s of direct CPU time (44.5% of all scheduler CPU), detached shadow-kernel construction for 68.58 s (36.4%), stage traffic traversal for 20.51 s (10.9%), and tensor placement for 9.94 s (5.3%). These are direct times, so they can be compared without double counting parent calls. Geometry probing and admission scoring are much smaller. Further CPU work should target stage-plan creation or shadow-kernel construction and should be measured against the complete experiment before adding Numba.

The final profile is `scripts/e4_2_kernel_scheduling_efficiency/.cache/scheduler_cpu_profile/preferred_shape_full.json`. The V3 unit suite passed 69 tests.
