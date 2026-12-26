# E5_1 After Arithmetic-Intensity Sizing: Execution Log Analysis

This analysis compares `scripts/e5_1_small_collocation/.cache (v4 updated)` with `.cache (v4)`. Both contain four simultaneous YOLOX-Nano requests, 624 kernels, eight CCGs, and metadata reporting 0.5 TOPS per CCG. All requests meet their deadlines. Values below use **million device cycles**, rather than assuming that the configured frequency string is exactly one billion Hz. No scheduler or compiler code was modified for this analysis.

## 1. Relative speedup improved while absolute latency increased

The visualization divides each policy's latency into the Sequential latency **from the same run directory**. Therefore, changing the compiler for all four policies also changes the denominator.

| Policy | Old mean response | Updated mean response | Absolute increase | Old mean speedup vs Sequential | Updated mean speedup vs Sequential |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequential | 1.771186 | 2.536201 | 43.2% | 1.000 | 1.000 |
| Preemptive | 3.586747 | 4.907654 | 36.8% | 0.494 | 0.517 |
| Spatial V4 | 3.586747 | 4.350161 | 21.3% | 0.494 | 0.583 |
| Virtual | 2.846649 | 3.069727 | 7.8% | 0.622 | 0.826 |

Thus Virtual's larger gain on the speedup chart mainly means that its absolute latency degraded less than Sequential's. Neither Virtual nor Spatial has a lower absolute mean response than its own previous V4 result.

Mean response and batch makespan also give different rankings:

| Policy | Updated mean response | Updated makespan / worst response | Mean initial wait | Mean sum of kernel lifetimes | Mean gap between kernels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequential | 2.536201 | 4.057913 | 1.521722 | 1.014478 | 0 |
| Preemptive | 4.907654 | 4.908002 | 0.205567 | 1.227001 | 3.475087 |
| Spatial V4 | 4.350161 | 4.352509 | 0 | 1.730600 | 2.619561 |
| Virtual | 3.069727 | 3.069727 | 0 | 3.069727 | 0 |

Virtual's updated mean response is 21.0% above Sequential's, but its batch makespan is **24.4% shorter**, corresponding to a **1.322x worst-response speedup**. Spatial's updated mean response is 71.5% above Sequential's and its makespan is 7.3% longer.

The mean gap is calculated as the mean first-start-to-completion interval minus the mean sum of measured kernel lifetimes. It captures time outside that request's executing kernels; it is not a host scheduler CPU measurement. The kernel sum includes concurrent execution across requests and must not be equated with batch time.

![Response comparison and updated latency components](results/e5_1_ai_analysis/response_components.png)

## 2. Smaller kernels created overlap, but full-mesh kernels still serialize Spatial

The updated compiler allocations in the scheduler logs are:

| Policy | Kernels at 1 / 2 / 4 / 8 CCGs | Mean CCGs per invocation | Decisions | Multi-kernel decisions | Mean active kernels |
| --- | --- | ---: | ---: | ---: | ---: |
| Sequential | 172 / 24 / 116 / 312 | 5.096 | 624 | 0 | 1.000 |
| Preemptive | 172 / 24 / 116 / 312 | 5.096 | 624 | 0 | 1.000 |
| Spatial V4 | 172 / 24 / 116 / 312 | 5.096 | 538 | 47 | 1.590 |
| Virtual | 172 / 452 / 0 / 0 | 1.724 | 156 | 156 | 4.000 |

Mean active kernels is `sum(kernel lifetimes) / makespan`, an overlap measure rather than compute utilization. Simultaneous decisions are also not the only way overlap can occur: a later decision may dispatch while an earlier kernel is still running.

Spatial improved its overlap from 1.0 to 1.59 relative to the old full-mesh V4, but **312 of its 624 invocations still exclusively reserve all eight CCGs**. The dispatch intervals belonging to those full-mesh kernels total **2,846,712 cycles**, approximately **65.4% of the entire 4,352,509-cycle batch**. During these intervals no second kernel can execute on the CCG mesh, irrespective of how complementary its arithmetic intensity might be.

The arithmetic-intensity rule sizes each kernel against the full aggregate DMA reference. It does not reserve headroom for a companion kernel or optimize a joint allocation. In this experiment Virtual adds a separate hard limit of **two CCGs per request**, turning the high-AI kernels that Spatial maps to eight CCGs into two-CCG executions. The difference between Spatial and Virtual therefore includes a substantial allocation-policy difference, not just different locations for otherwise equal kernels. Virtual also restricts each request to one DMA tile, whereas the sizing reference supplied to the compiler remains aggregate device bandwidth under the specified policy.

### A concrete early barrier

At cycle 0 Spatial dispatches all four initial MemCopy kernels. Its first eight-CCG convolution dispatches at cycle 549,050, after the copies have released the whole mesh. The four first convolutions then execute in this order:

| Request | Convolution dispatch | Following global dispatch / its completion | Duration |
| --- | ---: | ---: | ---: |
| Front | 549,050 | 702,658 | 153,608 |
| Left | 702,658 | 854,126 | 151,468 |
| Right | 854,126 | 1,078,055 | 223,929 |
| Rear | 1,078,055 | 1,301,853 | 223,798 |

All four next depthwise convolutions, each using two CCGs, dispatch together at **1,301,853**. Front's dependency has already resolved at 702,658, but its next kernel starts **599,195 cycles later**, after the other three full-mesh convolutions. This is the kernel-boundary interleaving problem remaining inside V4.

Virtual dispatches those four first convolutions together at 549,071 on four disjoint two-CCG domains; all four next kernels dispatch at **922,144**. Each individual convolution is slower on two CCGs, but the four-convolution phase takes 373,073 cycles rather than Spatial's 752,803. Spatial cannot recover that difference merely by placing its smaller kernels more carefully.

The V4 generator accepts a feasible ordered prefix and stops at a blocked kernel. Its pressure cost chooses a placement for the current compiled area; it does not choose a smaller compute area, skip a blocked prefix member, or reject a geometrically feasible plan because serialization would finish requests earlier. Full-mesh kernels consequently produce barrier-like execution phases. Spatial switches requests 617 times between 623 successive flattened kernel entries, and its four requests finish within only 4,840 cycles of one another.

![Observed kernel dispatch progress](results/e5_1_ai_analysis/dispatch_progress.png)

## 3. Virtual progresses continuously; it is not demonstrating compute/memory complementarity here

Every updated Virtual decision contains exactly four kernels, one from each domain. All 156 decisions select the **same kernel index** across the four requests, and all requests finish at cycle 3,069,727. Its average sum of kernel lifetimes equals its entire response time, leaving no measured inter-kernel gap. Virtual behaves this way both before and after resizing: its average overlap stays at four.

Its compiler changes are also limited. Previously all 624 invocations reserved two CCGs. Now 160 MemCopy invocations and 12 small convolutions use one CCG, while the other 452 convolutions retain two. Individual kernels still take longer overall: the batch rises from 2,846,649 to 3,069,727 cycles. Virtual's greater normalized improvement does not imply that AI sizing newly enabled four-way overlap or paired complementary compute/memory phases; that overlap already existed, and the new trace remains synchronized by kernel index.

Spatial does obtain some heterogeneous joint decisions: among its 47 multi-kernel decisions, 20 mix MemCopy and convolution-family work. However, most elapsed time still belongs to the full-mesh exclusive intervals. Spatial's mean kernel-lifetime sum per request is only 1.730600 million cycles, compared with Virtual's 3.069727, but it adds **2.619561 million cycles between kernels**. Those gaps account for about **60.2% of Spatial's mean response** and outweigh its faster individual kernels.

## 4. Resizing also changes tensor placement and memory traffic

The compiler change is not isolated to compute throughput. The shared tensor planner first attempts local allocation using **the executing kernel's CCG IDs**, and falls back to device memory when that allocation fails. A smaller execution mesh therefore shrinks the local cache available for newly placed tensors.

To verify this mechanism, the unchanged first four requests were compiled under the two policies and the runtime was stopped immediately after its first dispatch, before accelerator execution. The probe inspected actual committed tensor placements; it did not estimate or replay execution latency. Results are saved in `initial_tensor_placements.json`.

The first MemCopy produces tensor `1x208x208x12`. Its logical size is 1,038,336 bytes, but its **1,456 allocated tiles occupy 2,981,888 bytes**. Each CCG has a 1 MiB cache, with 256 KiB reserved for LD/ST buffers, leaving 786,432 bytes before tensor allocations.

| Runtime / policy | Copy CCGs | Placement of its 2,981,888-byte output |
| --- | ---: | --- |
| Shared Spatial / largest useful | 8 | Local cache across eight CCGs |
| Shared Spatial / AI | 1 | DRAM, interleaved across all four DMA tiles |
| Virtual / largest useful | 2 | DRAM within the assigned DMA domain |
| Virtual / AI | 1 | DRAM within the assigned DMA domain |

This explains an important downstream regression in Sequential, even though its first convolution still has eight CCGs: its average duration changes from **66,384 to 153,069 cycles**, a 2.31x increase. That one signature contributes **346,740 cycles**, or 28.3% of Sequential's total 1,224,024-cycle batch regression. Across all signatures that retain exactly eight CCGs, the net increase is **693,456 cycles (56.7% of the total regression)**. Lower compute area alone therefore cannot explain the changed performance; tensor placement and the resulting communication state matter.

Virtual's first large output was already too large for the two-CCG domain's available local cache, so the corresponding placement class remains DRAM. Its first convolution changes only from 373,257 to 373,073 cycles. Most of its subsequent convolutions also retain the same two-CCG area. These structural differences explain why its total latency changes much less than Sequential's or Spatial's.

Smaller MemCopy areas can introduce remote communication as well. For the recurring `1x104x104x16 -> 1x104x104x16` signature, Sequential's average copy duration increases from **3 to 12,147 cycles** after the area changes from eight CCGs to one. The MemCopy executor uses an owned local core when possible and emits remote cache transfers for locations outside that mesh. Reducing the mesh changes which transfers are local, even if the logical copy has zero arithmetic operations.

The AI calculation counts useful scalar operations and logical operand bytes. Actual allocated tiles can be larger due to padding, and actual programs include cache/DMA/NoC transfers and synchronization. A low-AI operation is therefore not guaranteed to retain its old latency when its issuing cores or tensor locations change.

## 5. Co-located bandwidth demand can grow without useful throughput gain

The four initial Spatial copies start together, but the batch cannot dispatch the first full-mesh convolution until cycle **549,050**. Sequential's four corresponding copy lifetimes sum to **545,025 cycles**. Thus concurrent copies consume approximately the same elapsed bandwidth service as serial copies; the overlap mainly lengthens each copy rather than advancing the downstream full-mesh phase. Sequential can start its first convolution after only 136,266 cycles.

In the updated profiles, Spatial has 2,864,486 more summed kernel-lifetime cycles than Sequential. **2,044,894 cycles (71.4%) come from MemCopy signatures**, including 1,501,829 from the initial image transform alone. Some of this sum represents concurrent service of multiple requests rather than a direct contribution of the same size to makespan, but it identifies where individual kernels are stretched most strongly.

The generator's Core/NoC/DMA cost ranks feasible placements. It does not impose a bandwidth-sensitive admission threshold or compare a co-location against temporally continuing one request. Multiple ready memory kernels can therefore be admitted together even when they use the same shared bandwidth resources. This trace contains identical synchronized CNNs, so temporal phase alignment often exposes the same kind of demand across requests rather than the desired complementarity.

## 6. Why Sequential still wins on mean response

Updated Sequential finishes the requests at cycles **1,014,488; 2,028,963; 3,043,438; 4,057,913**. It completes a request early before progressing to the next, and each request has zero inter-kernel gap. Virtual completes all four at 3,069,727; Spatial completes all four around 4.35 million cycles.

For four equal requests with isolated execution time `T`, ideal Sequential has mean response about `2.5T` and makespan `4T`. Four concurrent requests must finish before `2.5T`, not merely before `4T`, to beat its mean response. Here `T` is about 1.014478 million cycles, giving a mean-response target of 2.536201 million. Virtual's 3.069727 lies between that target and the 4.057913-million-cycle batch time: it wins on worst response and throughput while losing on mean response. Spatial additionally loses on makespan because serialization, inter-kernel gaps, and communication effects outweigh its overlap.

The compiler policy changes per-kernel area under an isolated full-bandwidth model. It does not jointly optimize request completion, tensor cache footprint, admission order, or DMA contention. The observed limits point to those coupled decisions; changing the area formula alone does not address them.

## Evidence and limits

- [Policy metrics and response decomposition](results/e5_1_ai_analysis/policy_metrics.csv)
- [Per-signature latency differences](results/e5_1_ai_analysis/kernel_signature_deltas.csv)
- [Initial tensor-placement probe](results/e5_1_ai_analysis/initial_tensor_placements.json)
- [Scheduler ordering and placement generator](../../../srcs/neuromta/system/software/implementation/spatial_v4/spatial_utils.py)
- [Shared tensor allocation planner](../../../srcs/neuromta/system/software/utils/scheduler.py)
- [Kernel execution and scheduler-log bank fields](../../../srcs/neuromta/system/software/utils/runtime.py)
- [Speedup normalization in the plotting script](../../../scripts/e5_1_small_collocation/visualize.py)

The stored scheduler fields for pressure, movement, NoC/DMA demand, and scheduler CPU timing are blank. They do not support an exact breakdown of latency into individual NoC queue, DMA queue, or synchronization delays. `memory_bank_ids` records `bank.owner_id`; a device-memory bank has owner ID zero even when its address maps to another DMA tile. It must not be interpreted as evidence that all traffic uses DMA zero. The placement probe resolves DMA services from actual addresses.

Host simulation wall times rise from 77.2 to 114.1 seconds for Spatial and from 45.1 to 51.5 seconds for Virtual. Those times include simulation and planning, and may depend on parallel host execution. They do not explain the simulated device-cycle differences above, and the stored logs do not isolate scheduler CPU cost. No full simulation was rerun for this analysis.
