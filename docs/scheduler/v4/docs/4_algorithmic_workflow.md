[Go back to top page](./readme.md)

## 4. Algorithmic Workflow

The Spatial Scheduler admits a priority-ordered subset of ready kernels onto disjoint rectangular Compute Tile (CCG) meshes. It is event driven, non-preemptive, and kernel granular. It uses physical ownership, geometry-estimated NoC traffic and optional input-bank locality, without predicting kernel completion times. This formulation assumes automatic compiler sizing; experimental manual mesh placement is outside the basic algorithm.

### 4.1 Terminology and Constraints

| Symbol | Definition |
| --- | --- |
| $P_k=(h_k^{\mathrm{pref}},w_k^{\mathrm{pref}})$ | The single preferred mesh shape produced by the compiler for kernel $k$. |
| $d_k=\operatorname{area}(P_k)$ | Original compiler demand, retained even when execution uses fewer CCGs. |
| $\mathcal K=(k_0,\ldots,k_{m-1})$ | Ordered ready scan window, bounded by `max_ready_kernels`. |
| $A$ | Currently dispatched, incomplete kernels. |
| $T$ | Total valid CCG count of the scheduling domain, including occupied tiles. |
| $\tau,m_k$ | Retained-area fraction and its rounded-up minimum CCG count. |
| $q_k$ | Proportional quota clamped to the retained-area floor and original demand. |
| $\hat q_k$ | Integer quota rounded to nearest, with exact halves rounded up. |
| $a_k$ | Frozen area of the first shape searched in this invocation. |
| $G_j$ | Accepted placement: kernel, shape, domain anchor, and physical CCG IDs. |
| $\mathcal S=(G_0,\ldots,G_{n-1})$ | Accepted ordered subset. The admission index starts at zero. |
| $B^{(j)}$ | Binary ownership/reservation mask after $j$ provisional admissions. |
| $N^{(j)}$ | Capacity-normalized assigned traffic on physical directed NoC links. |
| $U^{(j)}$ | NoC pressure projected onto the CCG grid. |
| $\operatorname{Cost}_k(G)$ | NoC-only or combined normalized NoC/input-distance window cost. |

Readiness follows actual workload dependencies. Each admitted kernel exclusively owns its CCG mesh until its HostJob completes; links and DMA engines can be shared. A valid placement must:

- contain distinct physical CCGs forming a real rectangle within its domain and compiled architectural bounds;
- contain no invalid, occupied, or reserved tile;
- retain at least $m_k=\max(1,\lceil \tau d_k\rceil)$ CCGs and use at most the frozen search-start area $a_k\le d_k$;
- preserve compiled command, buffer, and device compatibility;
- admit a feasible tensor placement and memory reservation.

A compiler-generated whitelist of runtime shapes is not part of the descriptor. Shapes are generated transiently by the scheduler. Ownership constraints and tensor capacity remain mandatory for both ordinary placement and capacity fallback.

### 4.2 End-to-End Procedure

Scheduling runs when workloads arrive and after actual kernel completions, including the readiness of successor kernels.

1. **Refresh execution state.** Release completed CCGs and eligible storage, retire attributed NoC contributions, and update readiness. Keep other running meshes fixed.
2. **Rebuild physical state.** Read reservations into $B^{(0)}$ and aggregate active estimated traffic into $N^{(0)}$ and $U^{(0)}$.
3. **Order ready work.** Apply the ordering policy and promote the oldest kernel past its wait limit. Inspect at most `max_ready_kernels` entries and freeze this one protected kernel for the invocation.
4. **Freeze demand targets.** Compute quotas from original ready/running demands and whole-domain capacity. Freeze quota-constrained rectangle sets once before placing any ready kernel. Skipping a kernel does not remove its demand from this invocation's denominator.
5. **Select one mesh.** Start near the quota, then search permitted smaller areas down to the retained-area floor. Within the largest feasible area minimize NoC pressure and input-bank distance. Skip infeasible kernels and continue in ready order; a protected failure instead stops new admissions in intersecting domains while existing allocations drain.
6. **Estimate and account once.** Plan tensor storage, freeze Group mapping and estimate Program geometry traffic for the selected mesh. Only on success update private ownership, pressure and tensor vacancy. No MeshKernel, concrete Command, prefetch stage or tile-address table is generated during selection.
7. **Commit, materialize and dispatch.** Commit the selected subset transactionally. The shared finalizer materializes the frozen mappings and reserves optional prefetch, then the runtime creates HostJobs. Activate estimated contributions after actual dispatch. Retain all unselected work, including entries outside the scan window.

```mermaid
flowchart TD
    A[Arrival or completion] --> B[Refresh ownership and NoC pressure]
    B --> C[Order ready window and freeze anchor and quota shapes]
    C --> D{Next ready kernel?}
    D -->|Yes| E{Domain blocked by protection?}
    E -->|Yes| D
    E -->|No| F{Quota-bounded rectangle fits?}
    F -->|Yes| G[Select minimum equal-area NoC and locality cost]
    G --> H{Tensor allocation succeeds?}
    H -->|Yes| I[Freeze mapping and estimate geometry]
    I --> J[Update private ownership pressure and memory]
    J --> D
    F -->|No| K{Kernel is protected?}
    H -->|No| K
    K -->|No| D
    K -->|Yes| L[Block intersecting domains for this invocation]
    L --> D
    D -->|No| M[Commit selected subset]
    M --> N[Materialize and reserve optional prefetch]
    N --> O[Create HostJobs and dispatch]
    O --> A
```

The first ready cycle and submission index survive skips. Sorting uses priority, ready cycle, arrival cycle, submission index, kernel index and execution ID. The wait limit is the kernel's `max_wait_cycles`, otherwise `starvation_cycles`. Among eligible kernels the longest-waiting one is promoted and protected. If neither limit is set, protection is disabled. Protection is fixed for the invocation, including after a successful protected admission.

Unprotected ownership or tensor-allocation failure permits lower-ranked work to use free space. A protected failure stops new admissions in the same or overlapping physical domains; disjoint domains continue. No permanent reservation or skip queue is created. Under finite existing execution/transfer times and feasible mesh/memory requirements, stopping new admissions lets resources accumulate for the protected kernel. This is not an SLO bound and cannot repair permanent memory shortage. The default 200,000-cycle wait limit is about 0.381 ms at 524,288,000 Hz.

Admission does not change sizing. The original compiler area has no special placement attempt above the frozen quota-based search-start area. Quotas are rounded to nearest, with exact halves rounded up. A two-CCG kernel with a quota of 1.4 starts at one CCG when that area is representable and respects its floor, whereas a quota of approximately 1.939 starts at two. Remaining free capacity is not redistributed after skips within the same invocation.

### 4.3 Compiler Sizing and Runtime Mesh Selection

#### One compiler preferred shape

Compilation selects one preferred shape and emits independent Command Groups with logical buffer layouts and architectural bounds. It stores no equal-area shape dictionary and no per-shape work-assignment variants. Runtime assigns whole groups after selecting the physical mesh.

The default sizing policy is `arithmetic_intensity`. Logical scalar operations count a MAC twice; logical IO counts each input/output operand once at its logical size, including fused operands. It excludes padding, runtime replication, cache residency and synchronization:

$$
\operatorname{AI}(k)=\frac{\operatorname{ScalarOps}(k)}{\operatorname{LogicalIOBytes}(k)},\qquad
\operatorname{TargetCount}(k)=\frac{\operatorname{AI}(k)\operatorname{DMA\_BW}}{\operatorname{CCG\_OPS}}.
$$

`DMA_BW` is aggregate bytes/second across the compilation hardware's DMA engines under the interleaving assumption; `CCG_OPS` is scalar ops/second per CCG. The compiler examines temporary positive-integer shapes within its target and useful-work budget. A `6×4` target can select all 24 CCGs. It chooses the smallest feasible area meeting `TargetCount`, or the largest feasible area if the target cannot be reached. Zero-work and MemCopy kernels select one CCG. `largest_useful` chooses the largest feasible area; `efficiency_knee` halves the logical work-item budget with ceiling and minimum one before choosing an area.

The logical work grid $(g_r,g_c)$ uses output tiles for Linear, Conv2d and Elementwise, input tiles for Reduction, payload copy tasks for MemCopy, and buffer-fitting head/query parallelism for SDPA. The SDPA grid also respects `max_cores_per_head`. The input-grid sizing rule for Reduction can reserve more CCGs than its output groups can actually use.

At the selected area, the preferred shape minimizes the following lexicographic tuple:

$$
\begin{aligned}
\operatorname{ShapeKey}(h,w)&=(E,R,W,Q,-h,-w),\\
E&=\max(0,h-g_r)+\max(0,w-g_c),\\
W&=|\log_2(h/w)-\log_2(g_r/g_c)|,\\
Q&=|\log_2(h/w)-\log_2(t_r/t_c)|.
\end{aligned}
$$

Here $(t_r,t_c)$ is the compiler target's mesh extent. The duplication estimate $R$ for Linear is

$$
R=(\min(w,g_c)-1)\operatorname{Bytes}(\mathrm{Input})
 +(\min(h,g_r)-1)\operatorname{Bytes}(\mathrm{Weight}).
$$

Conv2d uses the corresponding feature-map and weight sizes; pooling has zero weight bytes. Other families use zero for this duplication term. These are shape heuristics, not predictions of runtime traffic or latency.

#### Compiler-weighted sharing with a retained-area floor

The compiler preferred shape has arbitrary positive integer dimensions. Ready kernels are grouped by physical scheduling domain. For the examined ready window $R$, active kernels $A$, original preferred areas $d_i$, and total domain CCG count $T$, define

$$
\begin{aligned}
m_k&=\begin{cases}\max(1,\lceil\tau d_k\rceil),&\text{if resizing is enabled},\\d_k,&\text{otherwise},\end{cases}\qquad 0<\tau\le1,\\
s&=\min\left(1,\frac{T}{\sum_{u\in R\cup A}d_u}\right),\\
q_k&=\min(d_k,\max(m_k,s d_k)),\\
\hat q_k&=\left\lfloor q_k+\tfrac12\right\rfloor.
\end{aligned}
$$

`resize_threshold` is $\tau$, default 0.5, and applies to area rather than each axis when resizing is enabled. Original compiler demand remains the weight for downsized active kernels. Free CCG count does not replace $T$. With `resize_for_ready_kernels=False`, use $m_k=q_k=d_k$: every placement preserves compiler area, including under free-space pressure. Equal-area reshaping remains allowed. If no permitted full-area rectangle is free, the kernel waits or is bypassed according to admission policy; it never shrinks. Manual placements remain exact. Running allocations never change.

Quotas can sum to more than $T$ because of retained-area floors or rounding. Demands `(16,32,1,32,64)` with $T=64$ and $\tau=0.5$ have floors `(8,16,1,16,32)`, totaling 73. Actual placement still requires unowned CCGs. Infeasible kernels wait rather than breaking the floor; unprotected failures permit later ready kernels to proceed. These numbers are an example, not an assumed compiler output for a particular model.

#### Area-ordered shape selection

Generate every integer rectangle within compiled architectural mesh bounds with area between $m_k$ and $d_k$. An axis may exceed its preferred dimension when reshaping; the preferred area remains the upper limit. Sort by descending area, then prefer the exact preferred shape, smaller Manhattan distance to preferred dimensions, and finally the shape tuple. Transposed shapes are included whenever architectural bounds permit them.

Let $\mathcal{A}_k$ be the areas of these rectangles. Freeze the search-start area as

$$
a_k=\begin{cases}
\max\{a\in\mathcal{A}_k:a\le\hat q_k\},&\text{if this set is nonempty},\\
\min\mathcal{A}_k,&\text{otherwise}.
\end{cases}
$$

Search every rectangle whose area lies in $[m_k,a_k]$. For preferred `4×4`, quota eight and floor eight, both `2×4` and `4×2` are searched when allowed by architectural bounds. A preferred `8×8` with floor 32 can fall back to `8×4` or `4×8`. A floor never becomes smaller merely because a convenient shape is unavailable. Quotas and rectangle sets are frozen for the invocation.

#### Placement and bounded capacity fallback

`SpatialWeights(noc=1.0, locality=1.0)` controls independent placement terms and enables input-bank locality by default. With zero locality the score is the sum of the existing weighted NoC field $U^{(j)}$. With positive locality, collect each input tensor's logical byte count $b_t$ and its storage endpoints $S_t$, then aggregate weights $v_s=\sum_{t:s\in S_t} b_t/|S_t|$ and $w_s=v_s/\sum_u v_u$. LOCAL_CACHE endpoints are owning CCGs; DRAM endpoints are the DMA tiles resolved from bank addresses. Repeated endpoints are aggregated, while separate input occurrences retain their contributions.

Use provisional input placement before committed placement, with existing root/view/persistent storage as a fallback. An unplaced DEVICE_MEMORY input uses the domain DMA tiles uniformly. An unplaced LOCAL_CACHE input is excluded because its future storage depends on placement. Root banks approximate view locality without tile-address resolution. With no known or fallback endpoints, retain the NoC-only score.

For physical NoC coordinates $p_c,p_s$, the input-distance field is

$$
D_k(c)=\sum_s w_s\|p_c-p_s\|_1.
$$

Let $P$ be the unweighted NoC projection, so $U^{(j)}=w_{\mathrm{noc}}P$. Define maxima over all valid domain cells, including occupied cells. Normalize $P$ and $D_k$ by their respective maxima, with zero fields remaining zero, and form

$$
F_k(c)=w_{\mathrm{noc}}\widehat P(c)+w_{\mathrm{locality}}\widehat D_k(c),\qquad
\operatorname{Cost}_k(G)=\sum_{c\in G}F_k(c).
$$

Normalization is fixed across all candidates of this kernel. Both weights remain effective; normalizing the weighted NoC field alone must not cancel its coefficient. `locality=0` skips input collection and normalization and preserves the original weighted score exactly. `noc=0` disables only the NoC term; both weights zero give deterministic geometric ties. Distance is a locality heuristic, not prospective link traffic or latency. It never enters the physical pressure ledger.

For each area in descending order, find every shape and physical domain anchor satisfying

$$
\max_{(r,c)\in\operatorname{Window}(G)}B^{(j)}_{r,c}=0.
$$

The rectangle must contain valid contiguous physical CCGs and satisfy compiled architectural bounds. Within the largest feasible area choose

$$
\mathop{\arg\min}_G\left(\operatorname{Cost}_k(G),\operatorname{ShapeRank}(G),y,x\right).
$$

Exhaust all shapes at the current area before selecting its minimum-cost anchor. Only when none fits, try a smaller area. Costs are never compared across areas. Equal cost prefers shape rank and then row-major anchor order. With locality disabled, an idle device with the original demand as its target uses the preferred shape if it fits. With locality enabled, input locations can select a different same-area shape or anchor even on an idle device. Prospective route analysis is absent from the score.

All automatic placements satisfy $m_k\le |G|\le a_k\le d_k$. There is no fallback below the retained-area floor. If current ownership prevents all permitted shapes, skip the kernel unless protection requires its domain to drain until a later event. If no permitted rectangle can ever fit the physical domain even when empty, raise a structural error instead of repeatedly waiting. Ordinary blocked kernels may be bypassed without losing their ready age.

Padded prefix sums for ownership, invalid cells and the composite cost are built once per selector call. Each window sum is constant-time, and costs use a wider accumulator for stable nonzero ties. With $T$ valid CCGs, $B$ distinct input endpoints and $M$ bank records, optional source collection and distance construction cost $O(M+TB)$ and use $O(T+B)$ extra space. For architectural bounds $H\times W$, rectangle enumeration examines at most $HW$ shapes and sorts the $S$ permitted shapes in $O(S\log S)$. Anchor search stops before smaller areas once a feasible area is found. No command expansion, tile lookup or materialization occurs during anchor search.

For each unallocated root storage requesting LOCAL_CACHE, runtime tensor planning first tries the selected execution mesh. On failure it retries the entire storage interleaved across all CCG banks in the scheduling domain. If that fails, it tries interleaving across usable banks within that same domain before using DEVICE_MEMORY, when permitted by memory policy. This applies to unallocated inputs as well as outputs; existing placements remain fixed. The usable-bank retry checks aligned free-range starts and repeatedly excludes banks whose contiguous space cannot hold their recalculated share. It prefers more participating banks, then the earliest common base; it neither enumerates bank subsets nor searches by core distance. Storage on additional CCGs reserves memory but not compute ownership; Virtual domains remain isolated. Per-bank contiguous extents and common-base constraints still apply. The resulting remote reads and writes contribute to geometry-estimated NoC pressure, and subsequent input locality uses those actual banks.

Selected-placement tensor-memory failure skips the kernel, or drains its domain when protected; it does not trigger another anchor/materialization search. Optional prefetch shortage uses direct DRAM execution. The area floor limits shrinking but does not guarantee cache residency, prefetch, or latency. Invalid metadata or bindings raise errors. The allocator transaction restores the batch if executable preparation or job construction fails.

### 4.4 Ownership and NoC Pressure Updates

#### Physical ownership

Use actual runtime reservations, including undispatched reservations and externally owned CCGs:

$$
B^{(0)}_{r,c}=\mathbf 1[\operatorname{InvalidTile}(r,c)\lor\operatorname{ReservedTile}(r,c)].
$$

After accepting $G_j$, update the private mask before selecting the next kernel:

$$
B^{(j+1)}=B^{(j)}\lor\operatorname{Mask}(G_j).
$$

The live allocator is updated at subset commit. Private ownership prevents provisional overlaps before that commit. Reservation does not itself activate a kernel's ledger contribution.

#### Assigned directed-link demand

For a valid directed physical link $\ell$:

$$
N^{(0)}_\ell=\frac{\sum_{k\in A}\widehat{\operatorname{NoCBytes}}_k(\ell)}{\operatorname{LinkRate}_\ell T_{\mathrm{ref}}},\qquad T_{\mathrm{ref}}=1\,\mathrm{s}.
$$

Link rate uses flit bytes, flits per channel per cycle, subnet count and processor clock. Incoming and outgoing directions are separate entries. Project traffic onto each CCG using its maximum incident directed-link pressure:

$$
U^{(j)}_{r,c}=\max_{\ell\in\operatorname{IncidentLinks}(r,c)}N^{(j)}_\ell,\qquad
\operatorname{Cost}(G;N^{(j)})=\sum_{(r,c)\in\operatorname{Window}(G)}U^{(j)}_{r,c}.
$$

There is no compute-pressure matrix or independently normalized DMA-pressure map in the algorithm. CCG demand determines mesh sizing; ownership governs admission; NoC pressure and optional input-bank distance rank equal-area placements. The NoC coefficient defaults to one, while zero disables that term and preserves all ownership, area and memory constraints. Positive uniform NoC scaling preserves the mathematical placement order when locality is disabled. With locality enabled, its ratio to the locality coefficient controls the tradeoff. The temporary distance field never changes physical link-pressure accounting.

#### Geometry-based directed-link demand

**Traffic between DMA engines and CCGs contributes to the physical NoC routes used for both DRAM reads and writes.** DMA engine service saturation is not independently optimized. One engine corresponds to one diagnostic entry, regardless of its DRAM channel count.

For Group $g$ and tensor $t$, the shared Program returns estimated transfer bytes $\widehat B_{t,g}$, unique footprint bytes $\widehat U_{t,g}$ and a bounded logical tile box. Total transfer bytes can include reloads; unique footprint does not count repeated EX consumption of the same buffered input as another external read. Local STATE and LD/ST buffer accesses are excluded. These summaries use tensor dimensions, broadcast/transpose rules, clipped receptive fields and compressed recipe lengths. They do not enumerate Commands, K/KV iterations, packets, individual tile addresses or actual prefetch stages.

The final tensor placement determines bank fractions $p_{t,g,b}$, with $\sum_b p_{t,g,b}=1$. Regular contiguous interleaving uses bank residues; other interleaved regions use uniform fractions. Shards use box intersections. Simple views transform their boxes to root storage; irregular views and gather locality use bounded/uniform approximations. Let $c(g)$ be the frozen execution core and $b$ the bank owner. Aggregate estimated bytes for each endpoint pair before walking its XY path:

$$
\widehat B_{s,d}=\sum_{g,t,b}\widehat B_{t,g}\,p_{t,g,b}\,
\mathbf 1[(s,d)=\operatorname{Endpoints}(t,b,c(g))],
\qquad
\widehat{\operatorname{NoCBytes}}_k(\ell)
=\sum_{s,d}\widehat B_{s,d}\,\mathbf 1[\ell\in XY(s,d)].
$$

Reads use bank-to-core endpoints; stores use core-to-bank endpoints. Same-owner cache accesses contribute zero network bytes. DMA stores use the simulator's write RPC route direction, which can differ from logical storage direction. There is no separate DMA projection duplicating these routed bytes.

The estimate assumes **direct reads**. Actual execution still uses shared DRAM prefetch when reuse and cache capacity permit. Prefetch reduces some DRAM fills and adds cache-to-consumer traffic, so estimated pressure is neither exact executable traffic nor a per-link upper bound. Conv2d stencil boxes, split reloads and irregular locality are deliberate approximations. Neither actual prefetch planning nor a post-materialization traffic scan corrects the estimated ledger.

#### Admission, materialization, dispatch, and completion

After choosing $G_j$, add its geometry contribution once:

$$
\Delta N_{G_j,\ell}=\frac{\widehat{\operatorname{NoCBytes}}_{G_j}(\ell)}{\operatorname{LinkRate}_\ell T_{\mathrm{ref}}},\qquad
N^{(j+1)}=N^{(j)}+\Delta N_{G_j}.
$$

Rebuild $U^{(j+1)}$, reserve only tensor storage in private vacancy, and continue with the next kernel. Commit validates frozen targets, physical ownership, tensor placements and the complete Group partition. The common finalizer uses exactly that partition without remapping. It creates executable Groups, address bindings, optional distributed prefetch and merged execution chunks once per selected kernel. Prefetch uses cache remaining **after the whole subset's tensor allocations**, and each selected prefetch reservation reduces availability for later builds. Optional prefetch shortage permits direct execution; it does not invalidate an admitted tensor placement or trigger another mesh search.

HostJob construction consumes the prepared objects. Materialization or construction failure restores the whole batch's allocations, mappings, pending pressure/demand state, prepared executors and prefetch reservations before any dispatch. Successful dispatch promotes estimated pending contributions to the active ledger.

Each active contribution stays fixed until its HostJob completes. The maps describe assigned demand, not progressively remaining work, measured utilization or predicted execution time. Completion removes only that kernel's contribution and releases its CCGs; other kernels sharing links remain accounted. A new arrival preserves running allocations and triggers another decision using actual current state.

Outstanding DMA writes may remain after HostJob completion under the simulator's accepted-write policy. Unnormalized estimated diagnostics retain the originating kernel's whole write-byte vector until the maximum relevant engine retirement time. They are not exact remaining bytes, do not retain or recreate NoC pressure, and do not independently trigger scheduling. They expire during subsequent completion/scheduling processing.
