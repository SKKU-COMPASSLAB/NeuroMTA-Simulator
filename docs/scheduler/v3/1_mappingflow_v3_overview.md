# MappingFlow: Spatial Co-location Scheduling

## 1. Purpose and Design Principles

MappingFlow is a runtime kernel scheduler for a Multi-Tile Accelerator (MTA). It selects kernels to execute concurrently, assigns their Compute and Communicate Gateway (CCG) meshes, and places tensors while accounting for NoC and DMA sharing.

This document specifies an implementation proposal based on static mapping information and actual execution events. The objective is to expose useful parallelism while limiting concentrated communication demand and unnecessary data movement.

The scheduler contains two loops:

- **Sampling Loop:** explore different numbers of newly admitted kernels and select an admission plan.
- **Schedule Generation Loop:** construct CCG mesh and tensor placements for the kernels in one sampling window.

The policy does not predict kernel latency, completion timestamps, the next scheduling interval, or work completed during that interval. No hardware latency profiling is required. Architectural compute and transfer capabilities are used only to weight offered traffic demand.

Already-dispatched kernels keep their allocations. Search modifies provisional placements before dispatch. A kernel completion triggers another scheduling invocation, so one kernel can finish and be replaced while other kernels continue.

The evaluation score is a dimensionless admission utility. It is not a throughput estimate or a guarantee of minimum execution time.

## 2. Terminology

### Device and Resource Model

- $\mathcal T$: set of physical CCG tiles in the device.
- $\mathcal E$: set of valid directed NoC links in the 2D mesh. Opposite directions are separate resources.
- $\mathcal D$: set of DMA channels, separated by direction when reads and writes have independent service capacity.
- $\mathcal R$: set of modeled sharing resources; initially $\mathcal E\cup\mathcal D$. Additional shared controllers or ports can be included.
- $q$: one resource in $\mathcal R$.
- $B_q$: architectural byte-service capacity of resource $q$, in bytes per second.
- $P_i$: per-CCG native compute capability for kernel $i$'s operation type, in operations per second.
- $\omega_q$: nonnegative resource weight used to balance NoC, DMA, and any additional resource classes.

A NoC array can use shape `[mesh_height, mesh_width, 4]`. Boundary entries without physical links are masked out. Two routes crossing the same router contend only when they share a modeled service resource.

### Kernel and Placement Model

- $K_i$, $\kappa_i$: kernel descriptor and its kernel-specific mapping information, including type, tensor specifications, dataflow, and traffic calculation.
- $G_i$: candidate CCG mesh, including its physical tile IDs and dimensions.
- $|G_i|$: number of physical tiles in that mesh.
- $Z_i$: tensor placement associated with the candidate, including local SRAM locations and DMA assignments.
- $\eta_i(G_i)$: static compute mapping efficiency, accounting for padding and valid compute lanes. It excludes predicted communication stalls.
- $n_{ccg,i}^{cap}$: static upper limit on useful physical CCG allocation.
- $n_{ccg,i}^{req}$: fixed target for useful compute parallelism, expressed in effective CCG equivalents.
- $b_i(r)$: physical tile budget assigned to kernel $i$ for sampling window $r$.
- $n_{ops}^{i}$: useful work count for the execution scope being modeled.
- $U_i(q)$: bytes serviced by resource $q$ for that same scope and placement.
- $\nu_i$: architectural reference work rate for the placement, in useful operations per second, or elements per second for MEMCOPY.
- $AI_i$: placement-dependent useful compute operations per DMA byte; MEMCOPY uses its separate metadata convention.
- $\widetilde b_i(q)$: offered traffic rate on resource $q$, in bytes per second.
- $a_i(q)$: offered rate normalized by $B_q$.
- $x_i$: dimensionless static allocation adequacy, between zero and one.
- $w_i$: kernel priority and aging weight, fixed throughout one scheduling invocation.

The supported kernel categories are Linear, Conv2d, SDPA, Elementwise, Reduction, and MEMCOPY. Kernel-specific traffic and mapping behavior remain encapsulated in $\kappa_i$.

### Scheduling and Evaluation Model

- $A$: resource context of already-dispatched work, including transfers that have not retired.
- $S$: a provisional admission plan containing newly placed kernels.
- $M=A\cup S$: combined context evaluated by the scheduler.
- $r$, $r_{max}$: number of newly sampled kernels and its configured search limit.
- $A_M(q)$: aggregate normalized offered demand on resource $q$.
- $C_{share}(A,S)$: bounded pairwise interference added by new admissions.
- $I_{ij}$: bounded weighted overlap on physical resources shared by kernels $i$ and $j$.
- $V(S)$: utility of the newly admitted kernels.
- $V_{dma}^{i}$, $V_{noc}^{i}$: total DMA bytes and NoC byte-hops for kernel $i$.
- $F_i$: deduplicated logical tensor footprint of kernel $i$ in bytes.
- $D_i^{+}$, $D^{+}(S)$: nonnegative extra movement for one kernel and the admission plan.
- $R(S)$: bounded locality reward for eligible cache-resident synchronization-heavy kernels.
- $\theta_{dma}$, $\theta_{noc}$: weights of DMA volume and NoC byte-hops in the movement cost.
- $H_0$: NoC hop normalization floor; $\sigma$: extra penalty when a zero-DMA reference spills to DRAM.
- $\lambda$, $\mu$, $\xi$: nonnegative policy weights for sharing, extra movement, and bounded locality reward.
- $J_A(S)$: score of admitting plan $S$ relative to keeping base context $A$ unchanged.
- The superscript $ref$ denotes a fixed per-kernel reference value established before window search.

## 3. Runtime State and Mapping Interface

Separate execution ownership from traffic and tensor lifetime.

| State | Required contents | Update source |
| --- | --- | --- |
| Kernel descriptor | $\kappa_i$, work count, legal mapping constraints, static allocation limits | Model and mapping logic |
| Active execution | Assigned mesh, committed tensors, actual execution state, outstanding transfer scope | Runtime or simulator |
| Tensor inventory | Physical location, size, ownership, remaining consumers, reserved buffers | Tensor lifetime management |
| Trial placement | Provisional mesh, provisional tensors, mapped resource demands | Schedule generation |
| Search policy | Target ordering, weights, window cap, pivot probe budget | Scheduler configuration |

The placement-dependent mapping interface is:

$$
\mathcal F(K_i,G_i,Z_i)
\longrightarrow
\left(n_{ops}^{i},\{U_i(q)\}_{q\in\mathcal R},
\eta_i(G_i),x_i\right)
$$

It calculates traffic for the proposed mesh, dataflow, and tensor locations. Traffic is not stored as one shape-independent scalar.

For active work, use remaining block counts or outstanding transfer descriptors when the runtime exposes them. Work and traffic must refer to the same scope. If trustworthy progress is unavailable, retain the active kernel's existing demand footprint until its resources retire. Do not reduce traffic merely because wall-clock time has elapsed.

A completed computation may still have outstanding transfers or live output tensors. Retire each reservation according to its actual lifetime.

## 4. Quantifying Offered Traffic Demand

### 4.1 Compute Kernels

For a compute kernel, use an architectural reference work rate:

$$
\nu_i=P_i\,\eta_i(G_i)\,|G_i|
$$

Then derive the offered rate and normalized resource demand:

$$
\widetilde b_i(q)
=
\nu_i\frac{U_i(q)}{n_{ops}^{i}},
\qquad
a_i(q)=\frac{\widetilde b_i(q)}{B_q}
$$

The ratio $U_i(q)/n_{ops}^{i}$ describes resource traffic per useful operation. The reference work rate weights that traffic by the compute parallelism supplied by the placement.

Proportionally reducing both remaining work and remaining traffic leaves this ratio unchanged. A kernel close to completion is therefore not assumed to exert less instantaneous demand simply because little work remains.

For a compute kernel with nonzero DMA traffic, its placement-dependent arithmetic intensity is:

$$
AI_i
=
\frac{n_{ops}^{i}}
{\sum_{d\in\mathcal D}U_i(d)},
\qquad
\sum_{d\in\mathcal D}\widetilde b_i(d)
=
\frac{\nu_i}{AI_i}
$$

Arithmetic intensity determines aggregate demand; the mapper determines its distribution across individual links and channels.

**Interpretation:** $a_i(q)$ is an offered-demand intensity, not measured utilization or an arbitration share. It can exceed one. Algebraically, the rate calculation equals dividing traffic by an ideal compute duration; it adds no information about synchronization or stalls. Consequently, it is used only as a relative pressure weight and is never converted into a completion estimate or progress factor.

Use consistent units: either operations and operations per second, or TOPs and TOPS.

### 4.2 MEMCOPY and Transfer-only Work

For MEMCOPY, $n_{ops}^{i}$ equals the number of copied elements. Its metadata arithmetic-intensity convention is **1**. Physical byte traffic still depends on element width, reads, writes, and routes; the convention does not imply one physical byte per operation.

Derive $\nu_i$ from the architectural payload-copy capability and injection concurrency assigned to the plan, in elements per second. Do not multiply CCG compute TOPS by tile count to estimate a copy rate. Read and write service demands are represented separately in $U_i(q)$.

When a compute kernel has finished arithmetic but still owns pending transfers, represent the residual traffic through its transfer service scope. Do not divide nonzero residual traffic by a zero operation count.

## 5. Common Schedule Evaluation

All placement trials and final window candidates use the same evaluator:

```text
Evaluate(base_context, admission_plan, fixed_references)
    -> feasibility, score, utility, shared interference, movement, reuse, diagnostics
```

The supplied base context and normalization references remain fixed throughout an invocation.

### 5.1 Bounded Shared Interference

Offered demand $a_i(q)$ can greatly exceed one because it assumes ideal
compute service. Compress it before evaluating sharing:

$$
h(a)=\frac{a}{1+a}, \qquad
I_{ij}=\sum_{q\in\mathcal R}\omega_q h(a_i(q))h(a_j(q)).
$$

The admission cost contains only pairs that include a newly admitted kernel:

$$
\boxed{
C_{share}(A,S)=
2\sum_{i\in S,\;j\in A}I_{ij}
+2\sum_{\substack{i,j\in S\\i<j}}I_{ij}
}
$$

A lone kernel pays no shared-interference cost. Several contested links
contribute separately, while arbitrarily high ideal offered demand on one
link cannot make its pair contribution diverge. Normalize NoC link weights
within the NoC class and DMA service weights within the DMA class; set the
relative class weights in the policy. This is a risk heuristic, not a
predicted stall time, bandwidth utilization, or completion time.

Existing active scopes, including retained transfer tails, are included in
$A$. Their mutual cost is fixed for one scheduling event and is not charged
again to a candidate.

### 5.2 Allocation Utility

For compute kernels, define:

$$
x_i
=
\min\left(
1,\frac{\eta_i(G_i)|G_i|}{n_{ccg,i}^{req}}
\right)
$$

The denominator is fixed across windows. Dividing by the window-specific tile budget would incorrectly make every reduced allocation appear fully provisioned.

For MEMCOPY, the mapper defines $x_i$ using the fraction of its static injection-concurrency request supplied by the plan. Additional compute tiles do not increase utility when they provide no useful copy capability.

Use a concave admission utility:

$$
\boxed{
V(S)=\sum_{i\in S}w_i\log(1+x_i)
}
$$

This rewards giving useful resources to additional kernels while providing diminishing returns to one kernel. It expresses an allocation policy, not the fraction of work that will finish or a measured processing rate. It also avoids directly adding heterogeneous arithmetic and copied-element counts.

### 5.3 Data Movement Cost

Use both off-chip traffic and on-chip travel:

$$
V_{dma}^{i}=\sum_{d\in\mathcal D}U_i(d),
\qquad
V_{noc}^{i}=\sum_{e\in\mathcal E}U_i(e)
$$

The second quantity is measured in byte-hops: a byte traversing three links contributes three.

For each ready kernel, establish a deterministic standalone reference mapping before window search, using the same committed tensor locations. Its compute allocation may ignore active compute ownership, but must preserve those tensor locations and architectural storage constraints. The reference reserves no runtime resources and predicts neither how nor when the kernel will execute later. Keep it identical across windows.

Let $F_i\ge1$ be the sum of logical bytes in unique underlying tensor
storages touched by the kernel. Aliased views count once. Set
$\Delta_{i,r}^{+}=\max(0,V_{i,r}-V_{i,r}^{ref})$.

$$
\boxed{
D_i^{+}
=
\theta_{dma}\log\left(1+
\frac{\Delta_{i,dma}^{+}}{\max(V_{i,dma}^{ref},F_i)}\right)
+
\theta_{noc}\log\left(1+
\frac{\Delta_{i,noc}^{+}}{\max(V_{i,noc}^{ref},F_i H_0)}\right)
+
\sigma\mathbf 1[V_{i,dma}^{ref}=0<V_{i,dma}]
}
$$

$$
D^{+}(S)=\sum_{i\in S}D_i^{+}.
$$

Only additional movement is charged. Reduced traffic never gives an
unbounded score reward. The spill term keeps a newly introduced DRAM path
visible even when its byte increase is small relative to a large footprint.

Count actual transfers once. In particular, shared tensor reuse must not create duplicate DMA charges merely because multiple kernels reference the same data.

### 5.4 Bounded Locality Reward

A compact Reduction or Elementwise mapping can be useful when a moderate
logical tensor footprint fits local storage. For a policy-defined footprint
interval $[F_{min},F_{max}]$, eligible kernels receive a separate, capped
reward for reduced traffic:

$$
R_i=\min\left(1,\;
\theta_{dma}\log\left(1+
\frac{\max(0,V_{dma}^{i,ref}-V_{dma}^{i})}
{\max(V_{dma}^{i,ref},F_i)}\right)
+
\theta_{noc}\log\left(1+
\frac{\max(0,V_{noc}^{i,ref}-V_{noc}^{i})}
{\max(V_{noc}^{i,ref},F_i H_0)}\right)\right),
\qquad R(S)=\sum_{i\in S}R_i.
$$

Other kernels have $R_i=0$. This optional bounded preference preserves
locality benefits without letting a Conv2d or Linear lose most of its cores
for a traffic reduction. It is a mapping heuristic, not a latency estimate.

### 5.5 Admission Score

$$
\boxed{
J_A(S)
=
V(S)
+\xi R(S)
-\lambda C_{share}(A,S)
-\mu D^{+}(S)
}
$$

The terms represent useful resource allocation, bounded locality benefit, shared communication pressure, and additional movement. Pressure measures demand concentration, while movement measures total traffic volume.

The no-admission candidate is:

$$
S=\varnothing,\qquad J_A(\varnothing)=0
$$

Existing kernels contribute to pressure but not to newly admitted utility, because their allocations are identical across candidates. Report the separate terms as well as the final score so policy choices can be inspected.

## 6. Integrated Workflow

The base context is refreshed once per invocation. Every window starts from that same snapshot.

```mermaid
flowchart TB
    E["Actual completion or ready-work event"] --> B["STEP 0: Refresh base context"]
    B --> T["STEP 1: Order targets and fix references"]
    T --> R["Initialize r = 1 and no-admission candidate"]
    R --> W{"Window within search limits?"}

    subgraph Sampling["Sampling Loop"]
        W
        S["STEPS 2–3: Sample prefix and assign budgets"]
        C["STEP 6: Store complete feasible candidate"]
        N["STEP 7: Advance window"]
        F["STEP 8: Select admission plan"]
    end

    subgraph Generation["Schedule Generation Loop"]
        P["STEP 4: Probe legal mesh seeds"]
        G["STEP 5: Search mesh growth and tensors"]
        OK{"Kernel placed?"}
        K{"More sampled kernels?"}
        X["Mark this window unsuccessful"]
    end

    W -->|Yes| S
    S --> P
    P --> G
    G --> OK
    OK -->|Yes| K
    K -->|Yes| P
    K -->|No| C
    OK -->|No| X
    C --> N
    X --> N
    N --> W
    W -->|No| F
    F --> D{"Admit new kernels?"}
    D -->|Yes| A["Commit placements and dispatch"]
    D -->|No| H["Continue active work"]
    A --> E
    H --> E
```

## 7. Sampling Loop

### STEP 0: Refresh the Base Context

Process actual execution events:

1. Retire completed execution and transfer reservations.
2. Preserve all allocations still owned by active work.
3. Preserve live tensors until their lifetime permits release.
4. Update remaining mapping scope only from trustworthy runtime progress.
5. Capture an immutable base snapshot for candidate generation.

Issue timestamps can remain in runtime records for accounting. Expected commit timestamps and elapsed-time progress extrapolation are not scheduling inputs.

### STEP 1: Order Ready Kernels and Fix References

Collect kernels whose dispatch dependencies are satisfied. A dependent kernel is eligible only after the required data is actually available; no future readiness is predicted.

Apply workload priority, round-robin, or another deterministic policy. Compute $w_i$, static allocation requests, and traffic-normalization references once. Aging may use the number of admission opportunities for which a kernel has waited.

The bounded greedy search examines prefixes of this ordered list. It also keeps a standalone candidate for each sampled ready kernel. For two similar scalable kernels, a balanced half-mesh anchor is tried when greedy growth did not find one. Both pair orders are checked for that fixed anchor. Target ordering still matters for larger windows.

### STEP 2: Select a Sampling Window

For $r=1,\ldots,r_{max}$, take the first $r$ ready kernels and create an independent working copy of $A$.

The window counts **new kernels only**. Active kernels remain in the base context and participate in every pressure calculation.

### STEP 3: Assign Static Tile Budgets

Determine each kernel's minimum legal allocation and static cap from its legal mappings and problem parallelism.

Assign integer budgets $b_i(r)$ from the currently free tiles. A simple implementation reserves all sampled kernels' minimum allocations, then distributes remaining tiles in a deterministic weighted round-robin up to their static caps:

$$
b_i(r)\le n_{ccg,i}^{cap},
\qquad
\sum_{i\in S}b_i(r)\le
\text{number of currently free CCG tiles}
$$

Budgets limit provisional mesh growth. They are not latency-optimal allocations, and their sum fitting the device does not guarantee geometrically feasible meshes.

Requests and reference values remain fixed across windows; only the budgets change. This permits a larger window to divide space differently instead of allowing the first kernel to consume all free tiles.

### Scalable-Kernel Placement Conditions

Conv2d and Linear have a static work class based on useful operations per
requested CCG. Other families use output elements per requested CCG for
comparison, so raw operation counts from different kinds are not equated.
When one scalable kernel's work class exceeds another's by the policy ratio,
its candidate effective cores $\eta(G)|G|$ must retain at least
$\beta_{anchor}$ of its standalone effective cores. Similar Conv2d/Linear
pairs each retain at least $\beta_{pair}$. Reduction and Elementwise
are not given a blanket core floor because synchronization can dominate
their performance. A narrow exception protects
a large-footprint Reduction or Elementwise anchor beside a cache-resident
peer of those families. These conditions filter placements; they do not
estimate latency.

### STEP 6: Store a Candidate

Store a candidate only after **every kernel in the sampled prefix** has a legal placement. If generation fails, discard that window's provisional plan.

Save an independent snapshot of meshes, tensors, transfer assignments, and score components. No trial changes the runtime state.

### STEP 7: Advance the Window

Continue until the ready list ends, the configured window cap is reached, or a structural lower bound proves that larger prefixes cannot fit.

For example, if the sum of fixed minimum tile requirements exceeds free tile capacity, every larger prefix is also infeasible under the same policy. Other necessary resource bounds can be handled similarly.

A failed greedy placement, a low score, or a high offered-demand value alone is not a valid proof that larger windows are unhelpful. Their budgets and resulting placements can differ. In particular, normalized demand is not a measured bandwidth-utilization threshold.

### STEP 8: Select an Admission Plan

Evaluate complete candidates using the same $J_A(S)$ as placement trials. Include no admission, each legal standalone anchor, the greedy complete prefixes, and the bounded balanced anchor where applicable.

Choose the highest score. Prefer no admission on an exact tie with zero; use a deterministic tie-break between nonempty candidates, such as lower movement followed by target order.

If active work exists and no admission improves the score, let it continue and reconsider on the next relevant actual event.

If the device has no active work, dispatch a legal standalone placement for the highest-priority ready kernel when one exists, even if its heuristic score is nonpositive. This forward-progress rule prevents soft cost weights from idling a usable device indefinitely. An intrinsically unsupported kernel must be reported to the caller.

## 8. Schedule Generation Loop

For a fixed window, process sampled kernels with `cursor`. Earlier placements in that candidate are fixed while placing the next kernel.

### STEP 4: Probe Legal Mesh Seeds

Scan free CCG tiles in row-wise order. Probe the first legal seed and, within a configured probe budget, additional seeds in other free regions or near lower-pressure resources.

A seed is normally `1 x 1`, but must satisfy the kernel's minimum mapping requirements. Check the seed itself and required buffers; do not require it to support the kernel's entire static cap.

For each seed, obtain a provisional tensor placement and a resource context through $\mathcal F$. Invalid seeds are discarded. Evaluate legal seeds with the common score.

This is a bounded multi-start search. It does not enumerate all mesh shapes or all combinations of kernels.

### STEP 5: Grow the Mesh and Update Tensor Placement

For each retained seed:

1. Examine legal extensions that add one row or one column.
2. Enforce the current kernel's tile budget, tile availability, dataflow constraints, and SRAM capacity.
3. Recompute the provisional placement of tensors that are still uncommitted.
4. Recalculate placement-dependent traffic, offered demands, allocation adequacy, and score.
5. Follow the highest-scoring legal extension and retain the best placement visited on the path that satisfies any scalable-kernel effective-core floor. Continue through smaller intermediate meshes even when they cannot yet pass the floor.

Mesh growth can expose more SRAM, reduce repeated external reads, alter intra-mesh communication, or change DMA routes. These effects must be included together rather than updating tile count alone.

Continue a growth path until its budget is reached or no legal extension remains. A lower-scoring intermediate state does not by itself stop exploration; a later cache-capacity threshold may improve the result. Choose the best visited placement across the examined seeds, not necessarily the largest or final mesh.

```mermaid
flowchart TB
    S["Legal seed and provisional tensors"] --> V["Evaluate and remember best"]
    V --> F{"Legal row or column extensions?"}
    F -->|Yes| T["Remap tensors and evaluate extensions"]
    T --> G["Follow best extension"]
    G --> V
    F -->|No| P{"More seed probes?"}
    P -->|Yes| S
    P -->|No| C["Apply best visited placement to working context"]
```

Committed tensor locations remain fixed. Cache space is SRAM left after execution buffers, reservations, and live tensor storage. A tensor already placed by an earlier kernel in the candidate also remains fixed under this basic search policy.

After selecting the current kernel's placement, append it to the working plan and advance `cursor`. If no seed yields a legal placement, report failure for this window.

The algorithm is greedy because each growth step follows one preferred extension, and each kernel is fixed before the next. Multiple seeds reduce dependence on the first pivot but do not guarantee a globally optimal layout. Optional beam search can retain several extensions when this restriction becomes limiting.

## 9. Completion-driven Admission

Suppose kernels A and B are running. When A actually finishes, the scheduler can admit C while B continues.

```mermaid
flowchart TB
    AB["A and B active"] --> AC["Actual completion of A"]
    AC --> R["Retire A resources and preserve live tensors"]
    R --> B["Build base context with B"]
    B --> W["Evaluate no admission"]
    B --> C["Generate placement for C beside B"]
    W --> J["Compare admission scores"]
    C --> J
    J -->|Positive admission benefit| BC["Dispatch C; B continues"]
    J -->|Otherwise| WB["Continue B and defer C"]
```

For one new kernel, the decision becomes:

$$
J_{\{B\}}(\{C\})
=
w_C\log(1+x_C)
-\lambda C_{share}(\{B\},\{C\})
-\mu D_C^{+}
$$

Admit C if the best legal placement has positive benefit. With several active kernels, use their complete base context in the same formula.

A's output tensors may remain in SRAM and be consumed directly by C. Releasing A's compute allocation does not automatically release those tensors or outstanding DMA reservations.

The no-admission option means **defer dispatch now**. It does not assume that all waiting kernels will execute sequentially after B. Exact makespan comparison with such a future execution is unavailable without a timing model; this score implements an explicit benefit-versus-pressure policy instead.

## 10. Reference Pseudocode

```python
def schedule(runtime, policy):
    base = snapshot_actual_state(runtime)
    targets = order_ready_kernels(runtime, policy)
    if not targets:
        return empty_plan()

    # Reused unchanged by every window and placement trial.
    references = prepare_static_references(targets, base, policy)
    candidates = [empty_plan()]  # score is zero

    for r in range(1, min(policy.window_cap, len(targets)) + 1):
        sampled = targets[:r]

        if minimum_requirements_prove_infeasible(sampled, base):
            break

        budgets = assign_static_budgets(sampled, base, references)
        working = clone(base)
        plan = empty_plan()
        complete = True

        for kernel in sampled:
            placement = search_mesh_and_tensors(
                kernel=kernel,
                budget=budgets[kernel],
                base=base,
                working=working,
                plan=plan,
                references=references,
                policy=policy,
            )
            if placement is None:
                complete = False
                break

            apply_provisional(working, plan, placement)

        if complete:
            result = evaluate(base, plan, references, policy)
            if result.feasible:
                candidates.append(snapshot(plan, result))

    chosen = select_by_score(candidates)

    if chosen.is_empty() and not base.has_active_work():
        chosen = legal_standalone_fallback(
            targets, base, references, policy
        )

    return chosen  # Runtime commits and dispatches only this plan.


def search_mesh_and_tensors(
    kernel, budget, base, working, plan, references, policy
):
    best = None

    for seed in bounded_legal_seeds(kernel, working, budget, policy):
        state = map_seed_and_tensors(kernel, seed, working)
        if state is None:
            continue

        while True:
            trial_plan = plan.with_placement(state)
            result = evaluate(base, trial_plan, references, policy)
            best = retain_better_legal_placement(best, state, result)

            extensions = legal_row_column_extensions(
                state, working, budget
            )
            trials = remap_tensors_and_score(
                extensions, base, working, plan, references, policy
            )
            if not trials:
                break

            # May cross a temporary score decrease; retain the best seen.
            state = highest_scoring_legal_extension(trials)

    return best
```

The placement routine returns the best legal state even if its local admission increment is negative. The final Sampling Loop evaluates complete schedules; rejecting a provisional placement solely by its score could exclude a useful combined candidate.

## 11. Implementation Boundaries

Enforce these as hard feasibility constraints:

- CCG meshes occupy legal tiles without overlapping active or provisional compute allocations.
- Tensor storage, LD/ST buffers, and reserved space fit each tile's SRAM.
- Dependencies, tensor ownership, and DMA descriptor limits are respected.
- Traffic follows legal routes and supported multicast or collective mechanisms.

Resource pressure and movement are soft costs. A demand above capacity is not automatically an invalid placement, because arbitration may serialize service. Conversely, a low pressure score does not prove that synchronization overhead is small.

For disjoint meshes, internal traffic fields can be spatially separate while an outer route passes through another kernel's mesh. Route all fields to physical resources before scoring; mesh overlap alone does not capture these interactions.

Static critical-communication masks can optionally prohibit transit through particularly sensitive collective paths. Enable such restrictions only when the hardware/dataflow requires them; they can otherwise eliminate useful co-location.

## 12. Search Cost and Incremental Evaluation

Each growth trial changes only a bounded set of routes, tensor assignments, and tile reservations. Cache mapping results by kernel, mesh shape, and tensor-placement pattern where physical routing permits reuse.

With fixed active demands, compute only new-to-active and new-to-new bounded overlaps from Section 5.1. A larger mesh may change traffic on previously used links, so recompute the affected pair contributions.

Generation follows a bounded set of growth paths rather than a Cartesian product of placements. Runtime cost is controlled by the window cap, number of seed probes, maximum tile budget, and number of tensor-placement alternatives examined per extension.

This search trades global optimality for implementation simplicity. More seeds, alternative target orders, or a small beam width can be added without changing the evaluation interface.

## 13. Policy Choices and Validation

The following choices remain configurable rather than architecture-independent constants:

| Choice | Initial policy | Main implication |
| --- | --- | --- |
| Window exploration | Bounded prefix search plus standalone and balanced anchors | Covers safe alternatives while limiting search |
| Tile budgets | Minimum reservation, then weighted distribution | Prevents early kernels from consuming all space |
| Placement search | Bounded seeds and greedy row/column growth | Predictable search cost |
| Admission utility | Weighted $\log(1+x_i)$ | Prefers useful concurrent allocations |
| Resource cost | Bounded pairwise offered-demand overlap | Penalizes sharing on physical resources |
| Compact locality | Capped reward within a footprint interval | Preserves small collective and elementwise reuse |
| Movement reference | Fixed per-kernel standalone mapping | Comparable across windows |
| Runtime progress | Actual descriptors, otherwise retained footprint | Avoids speculative context reduction |
| Forward progress | Standalone fallback when idle | Prevents score-induced inactivity |

Choose $\lambda$, $\mu$, $\xi$, resource-class weights, movement and spill weights, core floors, and search budgets explicitly and record score components during simulation. The default budget allocator can leave capacity unused when selected meshes use fewer tiles than their budgets; redistribution or a second refinement pass is a possible extension.

Validate with actual simulator outcomes: workload completion time, achieved throughput, fairness, NoC/DMA stalls, tensor movement, and scheduler overhead. These measurements assess the policy; they are not required latency-profile inputs to runtime scheduling.

Important cases include unequal completion times, A+B to B+C admission, SRAM reuse thresholds, a high-demand shared link versus a low-demand shared link, fragmented free space, and a latency-sensitive collective pattern whose pressure score appears benign.

Offered demand omits execution phase alignment, queue buildup, credit dependencies, and synchronization timing. Therefore the score is a practical search heuristic, and high actual performance must be established through simulation rather than inferred from the score alone.

## 14. Background References

The equations and policy above define the proposed MappingFlow scheduler. The following references provide background concepts rather than validation of this scheduling score:

- [Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) — background on relating compute capability, arithmetic intensity, and memory demand.
- [gem5 Garnet 2.0 documentation](https://www.gem5.org/documentation/general_docs/ruby/garnet-2/) — concrete examples of arbitration, buffering, and credit-based service that distinguish offered demand from actual execution.

