# Spatial V3: Current Implementation Overview

This document maps the algorithm in [the V3 overview](1_mappingflow_v3_overview.md) to the **current code**. It describes the implementation as it runs today; it is not a refactoring plan. The public `implementation/spatial.py` selects the V3 package by default. The runtime entry point is `SpatialScheduler._schedule_joint_actions_impl()` in `spatial_v3/spatial.py`; most search and mapping functions are in `spatial_v3/spatial_utils.py`.

## Call flow

```mermaid
flowchart TD
    A["MeshDeviceScheduler.schedule_actions(): ready actions and policy order"] --> B["SpatialScheduler._schedule_joint_actions_impl(): event setup"]
    B --> C["snapshot_base_context() + build_kernel_spec() + prepare_references()"]
    C --> D["search_windows(): Sampling Loop"]
    D --> E["assign_tile_budgets() + private window copy"]
    E --> F["search_mesh_max_first() or search_mesh_and_tensors(): Schedule Generation Loop"]
    F --> G["prepare_placement(): tensors, traffic, compute efficiency"]
    G --> H["evaluate_admission(): common score"]
    H --> I["apply_provisional() and complete-candidate snapshot"]
    I --> D
    D --> J["select_candidate()"]
    J --> K["commit_spatial_prefix(): live placement and dispatch"]
```

The call to `search_windows()` owns the outer sampling loop. Its per-kernel call to one of the two `search_mesh_*()` functions is the inner schedule generation loop. Both loops currently reside in one large utility module rather than in two obvious top-level functions or modules. `build_kernel_spec()` fixes `n_ccg_req` at the static useful CCG cap; a smaller preferred standalone mesh changes the search starting point, not that utility denominator.

## Metadata used by these loops

| Role in the V3 overview | Current representation | Created or updated by |
| --- | --- | --- |
| Physical resources and capacities $\mathcal R, B_q$ | `SpatialResourceSpec` with directed NoC arrays and DMA services | `SpatialResourceSpec.from_runtime()` during `snapshot_base_context()` |
| Actual active work $A$ and live tensor locations | `ActiveResourceScope`, `SpatialBaseContext`, and tensor/bank snapshots | Scheduler dispatch/completion callbacks and `snapshot_base_context()` |
| One ready kernel $K_i$, limits and fixed locations | `SpatialKernelSpec` wrapping the existing compiled workload, kernel stats, domain, $n_{ops}$, CCG cap/request/minimum, and fixed placements | `build_kernel_spec()` |
| Fixed standalone normalization and weight $w_i$ | `SpatialPreparedReferences` holding `SpatialAdmissionReference` and one `SpatialPlacement` per kernel | `prepare_references()` before the sampling loop |
| One provisional window and its tensor state | `SpatialWindowContext` plus a local `plan` dictionary | `base.copy_for_window()`, then `apply_provisional()` |
| A trial $(G_i,Z_i)$ and $U_i(q)$ | `TensorPlacementPlan`, `SpatialPlacement`, and `SpatialTrafficUsage` | `prepare_placement()` and `map_kernel_resources()` |
| Offered demand $a_i(q)$ and score $J_A(S)$ | `SpatialResourceDemand`, `SpatialAdmissionBase`, `SpatialAdmissionEvaluation` | `calculate_offered_demand()`, `prepare_admission_base()`, `evaluate_admission()` |
| Complete admission plan | `SpatialCandidate`; `SpatialSearchResult` holds candidates and the selected plan | `snapshot_candidate()`, `select_candidate()`, `search_windows()` |

`SpatialBaseContext` is read-only apart from an event-local mapping cache. Each sampled window copies vacancies and tensor inventory into a private `SpatialWindowContext`. A `SpatialPlacementChoice` additionally carries the state expected when its provisional placement is applied; this is an integrity check between search and `apply_provisional()`, not a separate scheduling decision.

## Sampling Loop: overview STEP 0–3 and 6–8

| Overview step | Current implementation |
| --- | --- |
| **0. Refresh base** | `SpatialScheduler.on_complete()` updates active scopes on actual completion and retains eligible outstanding DMA write demand. `_schedule_joint_actions_impl()` retires observed transfer tails, collects placed tensors, then calls `snapshot_base_context()`. The snapshot validates active CCG ownership, vacancies, tensor locations, and physical resource indexing. |
| **1. Order targets and fix references** | The inherited `schedule_actions()` collects ready actions; `SpatialScheduler.order_ready()` applies policy order and starvation promotion. `_schedule_joint_actions_impl()` builds `SpatialKernelSpec` objects. `prepare_references()` freezes priority/aging weights and a legal standalone mapping for each kernel. Current max-first mode chooses a preferred standalone CCG count and shape before placement; the standalone mapping supplies movement baselines. |
| **2. Select window** | `search_windows()` iterates ordered prefixes of sizes $1..r_{max}$, creates a fresh private window from the same base, and starts an empty provisional plan. |
| **3. Assign budgets** | `assign_tile_budgets()` reserves each sampled kernel's `min_ccg`, then distributes free CCGs by weighted round robin up to its static cap. `_placement_core_floors()` adds the documented scalable-kernel conditions. |
| **6. Store complete candidate** | For each sampled kernel, `search_windows()` calls the inner placement search and applies its selected placement only to the private window. A failure discards that entire prefix. A fully placed prefix is rescored and frozen with `snapshot_candidate()`. |
| **7. Advance window** | The prefix loop continues after placement failures. It stops at ready-list/window limits or when the sum of fixed minima exceeds free CCGs. |
| **8. Select admission** | The candidate set contains no admission, complete prefixes, legal standalone anchors, and bounded balanced/compact alternatives. `select_candidate()` compares the common score with deterministic ties. If compute is idle, `search_windows()` can select a legal standalone fallback for forward progress. |

After STEP 8, `commit_spatial_prefix()` atomically commits only the winner through the shared runtime API, restoring live state if any commit fails. `_schedule_joint_actions_impl()` then records new active scopes, updates admission opportunities, and returns scheduled/suspended actions. `SpatialRuntime` and `SpatialCompiler` are adapters around the existing runtime/compiler contracts.

## Schedule Generation Loop: overview STEP 4–5

For every kernel in a sampled prefix, the generator receives its budget, the unchanged base, the private working window, earlier provisional placements, fixed references, and the policy. `prepare_placement()` first checks mesh legality and vacancy, calls `plan_tensor_placements()` for uncommitted storage, and calls `map_kernel_resources()` for placement-dependent traffic and static mapping efficiency. `_placement_alternatives()` tries allowed tensor modes and caches equal event-local mapping trials. `evaluate_admission()` scores each legal trial against the same base and references: allocation utility plus bounded locality reward, less pairwise resource overlap and extra movement. No predicted completion time enters this score.

The **default** `mesh_search_mode="max_first"` differs from the overview's STEP 4–5 seed-and-growth pseudocode. `search_mesh_max_first()` starts from the kernel's standalone preferred size limited by budget and free tiles, checks available rectangles before mapping, tries at most `max_mapped_alternatives` legal mapped placements at that size, and halves the size only if none works. `search_windows()` also tries bounded balanced Conv2d/Linear and compact collective anchors. The original bounded seed probing and one-row/column growth algorithm still exists as `mesh_search_mode="growth"`: `legal_seeds()` implements STEP 4, and `search_mesh_and_tensors()` with `_mesh_extensions()` implements STEP 5. The current default therefore follows the same outer sampling structure but **does not execute the overview's mesh-growth inner loop**.

## Why a compiled workload is recreated during trial mapping

`map_kernel_resources()` calls `_shadow_kernel()`, which creates a new `MeshDeviceCompiledWorkload`, registers the **existing descriptors** in it, and places the candidate mesh and tensor snapshots into new compiled stats. It then constructs the appropriate runtime `Mesh*Kernel` and asks that kernel for stage plans. This is an adapter to the current runtime API: `MeshKernel.__init__()` requires a `MeshDeviceCompiledWorkload` and placed `MeshDeviceCompiledKernelStats`, while `create_stage_plans()` reads placed tensor stats and may populate mapping/stage state. Trial placement cannot put those candidate locations into the live compiled stats, because rejected candidates must not change the running workload. The shadow workload contains no copied execution actions; it is temporary mapping scaffolding. It is **not a requirement of the V3 algorithm itself** and is a substantial source of scheduling CPU cost.
