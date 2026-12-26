# MappingFlow: Spatial Scheduler for Multi-Tile Accelerator (MTA) Architecture

## 1. Overview

MappingFlow is a runtime kernel-level scheduler for a Multi-Tile Accelerator (MTA). It constructs co-location schedules while accounting for already-dispatched kernels, CCG mesh allocation, tensor placement, and NoC/DMA contention.

The scheduler has two loops:

- **Sampling Loop:** increase the sampling window `r`, collect scheduling candidates, and select the candidate with the highest expected throughput.
- **Schedule Generation Loop:** traverse the sampled kernels with `cursor` and greedily construct their placements using a working resource usage context.

Already-dispatched kernels retain their CCG allocations. Mesh growth applies to the provisional placement of the kernel currently being scheduled. The output is a selected scheduling plan; the caller performs actual dispatch.

The workflow uses the same schedule evaluation function for pivot selection, mesh expansion, and final candidate selection. Its objective is the useful work processed per unit time until the next expected kernel completion, when the scheduler is invoked again.

### Integrated Workflow

In the diagram, `r` is the sampling window, and `N` is the number of eligible target kernels.

![Github_Logo](images/fig1_mappingflow_algorithmic_workflow.png)

## 2. Terminology and State

### Device and Kernel Symbols

| Symbol | Role |
| --- | --- |
| $H_{noc}, W_{noc}$ | Height and width of the physical mesh NoC. |
| $H_{ccg}, W_{ccg}$ | Height and width of the output tile processed by one CCG tile; these are not the dimensions of an allocated CCG mesh. |
| $P$ | Throughput of one CCG tile, in TOPS. |
| $B_{noc}$ | Bandwidth of one NoC link. |
| $B_{dma}$ | Bandwidth of one DMA channel. |
| $t_{current}$ | Current timestamp shared by the scheduling candidates. |
| $\mathcal H$ | Device specification containing the parameters above. |
| $W_l$ | Workload whose kernels execute in order. |
| $K_i$ | Descriptor of kernel $i$. |
| $\kappa_i$ | Kernel type, tensor specification, dataflow template, and associated mapping information. |
| $n_{ccg}^{max}$ | Maximum number of CCG tiles considered for the kernel. |
| $AI(K_i)$ | Arithmetic intensity used in determining the CCG tile limit. |
| $G_i$ | Candidate CCG mesh, including its shape and physical tile locations. |
| $Z_i$ | Candidate placement of tensors not fixed by previous scheduling decisions. |
| $\mathcal L$ | Resource usage evaluation function for a kernel placement. |

The device specification and kernel descriptor are expressed as:

$$
\mathcal H
=
\{H_{noc},W_{noc},H_{ccg},W_{ccg},P,B_{noc},B_{dma},t_{current}\}
$$

$$
K_i=\{\kappa_i,n_{ccg}^{max}\}
$$

### Resource Usage and Evaluation Symbols

| Symbol | Role |
| --- | --- |
| $t_{issue}^{i}$ | Issue timestamp of kernel $i$. |
| $t_{commit}^{i}$ | Expected commit timestamp of kernel $i$. |
| $U_{noc}^{i}(x,y,d)$ | Remaining traffic from router $(x,y)$ in direction $d\in\{\mathrm{top},\mathrm{bottom},\mathrm{right},\mathrm{left}\}$. |
| $U_{dma}^{i}(d)$ | Remaining traffic on DMA channel $d$. The channel index is separate from the NoC direction index. |
| $U_{ccg}^{i}$ | Set of physical CCG tile IDs assigned to kernel $i$. |
| $n_{ops}^{i}$ | Remaining useful operation count, expressed in TOPs for throughput evaluation. |
| $M_i=M(K_i)$ | Resource usage context of kernel $i$. |
| $K$ | Set of kernels represented in the device context being evaluated. |
| $M(K)$ | Device resource usage context containing the corresponding kernel contexts. |
| $L_{ccg}(K_i,\mathcal H)$, $L_{ccg}^{i}$ | Estimated remaining computation latency for the selected CCG placement. |
| $\rho_{noc},\rho_{dma}$ | Arrays of normalized NoC/DMA bandwidth demand, used as utilization estimates by the scheduler. |
| $\gamma_i$ | Latency correction factor for the resources used by kernel $i$. |
| $L(M(K),i)$ | Contention-corrected remaining latency of kernel $i$. |
| $\Delta t(M)$ | Time until the earliest predicted kernel completion in the supplied device context. |
| $s_i$ | Fraction of the current remaining work processed by the next predicted event. |
| $T_{IntraV},T_{IntraH}$ | Vertical and horizontal intra-mesh traffic fields. |
| $T_{OuterV},T_{OuterH}$ | Vertical and horizontal outer-mesh traffic fields. |
| $S_r$ | Scheduling candidate generated for sampling window $r$. |
| $M_r'(K)$ | Combined context of already-dispatched kernels and candidate $S_r$. |
| $\sigma_{noc},\sigma_{dma}$ | Utilization thresholds controlling sampling-window growth. |
| $P(M(K))$ | Expected throughput of the supplied device context. With an argument, $P$ denotes the schedule evaluation function; without an argument, it denotes per-CCG hardware throughput. |

The kernel and device contexts are:

$$
M(K_i)
=
\{t_{issue}^{i},t_{commit}^{i},
U_{noc}^{i},U_{dma}^{i},U_{ccg}^{i},n_{ops}^{i}\}
$$

$$
M(K)=\{M_i\mid K_i\in K\}
$$

A prime on resource usage denotes the remaining value after a progress update. The superscript $max$ denotes an allocation limit, not an allocation that every candidate must ultimately select.

### Implementation State

| State | Role |
| --- | --- |
| `targets` | Policy-ordered eligible kernel list. |
| `N` | Number of kernels in `targets`. |
| `r` | Number of kernels sampled from the beginning of `targets`. |
| `cursor` | Index of the next sampled kernel to place. |
| `base_context` | Updated context of already-dispatched kernels. |
| `working_context` | Independent copy extended by the current candidate's provisional placements. |
| `candidate`, `candidates` | Current scheduling plan and collection of saved plans. |
| `schedule` | Selected plan, or an empty plan if no candidate was generated. |

## 3. Shared Resource and Schedule Evaluation

Implement the following calculation as one reusable evaluation function. It accepts a device context and derives utilization estimates, corrected latencies, the next event, progress factors, and expected throughput. All summations include every kernel context supplied to the function, including already-dispatched kernels.

### Bandwidth Demand and Latency Correction

Estimate bandwidth demand from remaining traffic and remaining computation latency:

$$
\rho_{noc}
=
\frac{1}{B_{noc}}
\sum_i
\frac{U_{noc}^{i}}{L_{ccg}(K_i,\mathcal H)}
$$

$$
\rho_{dma}
=
\frac{1}{B_{dma}}
\sum_i
\frac{U_{dma}^{i}}{L_{ccg}(K_i,\mathcal H)}
$$

These operations are element-wise over NoC links and DMA channels. A value above one indicates demand exceeding the corresponding resource bandwidth.

For each kernel, consider only resources on which it has traffic:

$$
\gamma_i
=
\max\left(
\{1\}
\cup
\{\rho_{noc}(x,y,d)\mid U_{noc}^{i}(x,y,d)>0\}
\cup
\{\rho_{dma}(d)\mid U_{dma}^{i}(d)>0\}
\right)
$$

$$
L(M(K),i)
=
\gamma_i L_{ccg}(K_i,\mathcal H)
$$

The lower bound of one prevents bandwidth availability from reducing latency below the estimated computation latency.

### Next Event and Progress

$$
\Delta t(M)
=
\min_{K_i\in K} L(M(K),i)
$$

$$
s_i
=
\frac{\Delta t(M)}{L(M(K),i)}
$$

Here, $M$ is the device context supplied to the evaluator. The earliest-finishing kernel has $s_i=1$; other kernels contribute partial progress.

### Common Throughput Score

$$
\boxed{
P(M(K))
=
\frac{\sum_i n_{ops}^{i}s_i}{\Delta t(M)}
}
$$

Under the linear progress model, the same score can be calculated as:

$$
P(M(K))
=
\sum_i
\frac{n_{ops}^{i}}{L(M(K),i)}
$$

The numerator uses remaining operation counts before applying the predicted progress update. If latency is measured in seconds, the score is in TOPS; cycle-based implementations must use consistent time and bandwidth units.

Use this same score when comparing pivot trials, mesh expansion trials, initial placements, and final schedules. Trial evaluation is performed on temporary contexts and does not modify the base context.

### MEMCOPY Convention

For a **MEMCOPY** kernel, `n_ops` equals the number of elements being copied, and its arithmetic intensity is assumed to be **1**. This is the scheduler's work-counting convention, so memory-copy progress contributes to schedule evaluation.

Use the same TOP scaling for this element count as for other operation counts. The kernel latency model must provide a positive execution-time estimate for a nonempty MEMCOPY operation so the common evaluation formulas remain defined.

## 4. STEP 0: Update the Base Resource Usage Context

Refresh the execution state of already-dispatched kernels and establish:

```text
base_context = Context(device)
```

Under the linear progress model, the remaining quantities after processing fraction $s_i$ are:

$$
U_{noc}^{i\prime}
=
(1-s_i)U_{noc}^{i}
$$

$$
U_{dma}^{i\prime}
=
(1-s_i)U_{dma}^{i}
$$

$$
n_{ops}^{i\prime}
=
(1-s_i)n_{ops}^{i}
$$

For next-event prediction, obtain $s_i$ from the shared evaluator. At an actual scheduling invocation, the runtime refreshes the base context from execution progress at $t_{current}$. Predicted next-event updates remain temporary during candidate evaluation.

Traffic, operation counts, and computation latency must refer to the same remaining work. Remove completed kernels from the execution context and retain the CCG allocations of kernels that are still running.

## 5. STEP 1: Order the Target Kernels

Collect eligible kernels whose dependencies are resolved, then apply the selected policy, such as FCFS, FRFCFS, RR, workload priority, or starvation handling.

```text
targets = [k1, k2, ..., kN]
r = 1
candidates = {}
```

Kernel order within a workload is preserved. The scheduler explores progressively larger prefixes of this ordered list.

## 6. STEP 2: Initialize a Candidate from the Base Context

Start each window independently:

```text
working_context = copy(base_context)
sampled = targets[0:r]
```

Previously generated windows do not contribute provisional CCG allocations or tensor placement changes to this copy. All windows start from the same updated execution state.

## 7. STEP 3: Determine CCG Limits and Prepare Kernel Metadata

For each sampled kernel, determine $n_{ccg}^{max}$ using the device roofline model and kernel arithmetic intensity:

$$
n_{ccg}^{max}(K_i)\propto AI(K_i)
$$

This expresses the allocation principle: compute-intensive kernels can benefit from more CCG tiles. The concrete limit calculation is supplied by the implementation. Candidate mesh sizes range from one tile to this limit, subject to the supported mapping.

The scheduler should seek effective use of the available CCG tiles while evaluating the resulting schedule throughput.

Kernel type, tensor specification, traffic calculation, and mapping behavior are encapsulated in $\kappa_i$. For a trial placement:

$$
\mathcal L(K_i,G_i,Z_i)
=
(T_{IntraV},T_{IntraH},T_{OuterV},T_{OuterH})
\longrightarrow
(U_{noc}^{i},U_{dma}^{i},L_{ccg}^{i})
$$

The four traffic fields depend on the candidate mesh and tensor placement; they are not fixed scalar traffic constants. Their mapping to physical links and DMA channels is handled by the resource usage evaluator. The tile IDs in $G_i$ determine $U_{ccg}^{i}$.

Initialize generation:

```text
cursor = 0
candidate = Schedule(working_context)
```

The candidate initially contains no newly placed kernels.

## 8. STEP 4: Search for a Pivot CCG Tile

For `sampled[cursor]`:

1. Traverse the CCG tiles in row-wise order and identify vacant tiles.
2. Treat a vacant tile as a provisional `1 x 1` mesh and check whether it can anchor an allocation of $n_{ccg}^{max}$ tiles.
3. If several pivot placements are available, evaluate their trial placements with the common throughput function and select the highest-scoring examined option.

The trial configuration used for pivot evaluation must include the corresponding $G_i$ and $Z_i$ so its traffic and latency can be calculated.

If no feasible pivot exists, stop generation for this window and proceed to STEP 6. Preserve the successfully allocated prefix; do not skip the failed kernel or resize the meshes of previously allocated kernels.

## 9. STEP 5: Search the Mesh and Tensor Placement

### STEP 5-1: Set Initial $G_i$ and $Z_i$

Estimate the minimum CCG allocation needed to store previously unplaced tensors in the mesh's available local cache area.

- If a cache-resident initial placement is feasible within $n_{ccg}^{max}$, select an initial mesh and tensor placement using the common evaluation function.
- Otherwise, use the `1 x 1` initial mesh and place the unplaced tensors in off-chip DRAM through the available DMA channels.

Tensor locations fixed by previous scheduling decisions remain unchanged. $Z_i$ is provisional while the current placement is being searched.

### STEP 5-2: Greedily Expand the Current Mesh

Grow the current mesh by adding one feasible row or column at a time.

For every examined expansion:

1. Construct the trial $G_i$.
2. Update $Z_i$ for the expanded mesh, including local-cache placement opportunities.
3. Obtain traffic and computation latency from $\mathcal L(K_i,G_i,Z_i)$.
4. Form a temporary device context containing the existing allocations and the trial kernel.
5. Compute $P(M(K))$ using the shared evaluator.

Select the highest-scoring examined extension as the next search state. Continue along this greedy expansion path until no feasible expansion remains within $n_{ccg}^{max}$.

Keep the highest-scoring placement encountered, including the initial placement. The final selected mesh need not be the last or largest mesh visited. This searches one greedy path rather than every possible shape combination.

### STEP 5-3: Update the Working Context

Create the selected kernel context:

$$
(K_i,G_i,Z_i)\longrightarrow M_i
$$

Add it to `working_context` and update `candidate` with the selected placement and resource usage. Then increment `cursor`.

- If `cursor < r`, return to STEP 4.
- Otherwise, proceed to STEP 6.

Only the current kernel's provisional mesh grows during this search. Already-dispatched kernels and earlier allocations in the current candidate keep their CCG meshes.

```mermaid
flowchart TB
    I["STEP 5-1: Initialize mesh and tensor placement"] --> V["Evaluate initial placement"]
    V --> B["Remember best placement"]
    B --> F{"Feasible row or column expansion?"}
    F -->|Yes| G["Evaluate extensions and follow the best"]
    G --> B
    F -->|No| C["STEP 5-3: Apply best placement to working context"]
```

## 10. STEP 6: Store the Generated Candidate

Generation ends when all sampled kernels have been placed or an allocation attempt fails.

$S_r$ contains the contexts of the successfully placed kernels from `sampled`:

$$
S_r
=
\{M(K_i)\mid K_i\text{ was successfully placed from sampled}\}
$$

Its kernel count can be smaller than $r$. Append it to `candidates` only when at least one new kernel was allocated.

Save an independent snapshot of its mesh placements, tensor placements, and resource usage. If a later sampled kernel failed, retain the existing prefix without redistributing its allocations. The next window starts again from `base_context`.

## 11. STEP 7: Decide Whether to Increase the Window

Combine the running context with the newly generated candidate:

$$
M_r'(K)=M(K)\cup S_r
$$

Evaluate $\rho_{noc}$ and $\rho_{dma}$ for this combined context using the common evaluation procedure. Increase the window when both utilization estimates are at or below their thresholds:

$$
\boxed{
\max(\rho_{noc})\le\sigma_{noc}
\quad\land\quad
\max(\rho_{dma})\le\sigma_{dma}
}
$$

The maxima are taken over physical NoC links and DMA channels, respectively.

If the condition holds, increment `r` and generate another candidate while `r <= N`. Otherwise, proceed to STEP 8.

**This utilization-based continuation condition is provisional and may change during code implementation.** It is a search-termination heuristic; it is not the schedule's optimization objective.

## 12. STEP 8: Select the Highest-Throughput Candidate

For each saved $S_r$, evaluate the combined context:

$$
M_r'(K)=M(K)\cup S_r
$$

Use the same function employed during placement search:

$$
\boxed{
P(M_r'(K))
=
\frac{
\sum_i n_{ops}^{i}s_i
}{
\Delta t(M_r'(K))
}
}
$$

Both the sum and the next-event calculation cover all kernels in the combined context. Progress factors are recomputed for each candidate, and the operation counts refer to its current remaining work.

Select:

$$
\boxed{
\texttt{schedule}
=
\operatorname*{arg\,max}_{S_r\in\texttt{candidates}}
P(M_r'(K))
}
$$

Candidates with larger windows can add useful processing capacity but may also slow existing kernels through contention. The score captures both effects through total processed work and the candidate-specific latencies.

Kernels not selected for immediate execution do not contribute to this interval's score. No sequential execution of the remaining target list is assumed: the scheduler runs again when the next kernel completes.

If `candidates` is empty, return an empty schedule. Otherwise, return the selected new-kernel placements together with the resource information required by the caller. Apply only the selected plan; evaluation of other candidates does not dispatch kernels or move tensors.
