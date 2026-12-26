[Go back to top page](./readme.md)

## 3. Spatial Scheduler Overview

### 3.1 Motivation and Key Idea

Existing multi-workload NPU scheduling approaches offer different trade-offs between responsiveness and hardware efficiency. **Preemptive scheduling** can prioritize latency-sensitive workloads and help meet workload-specific service-level objectives (SLOs). However, when only one kernel can execute at a time, temporal sharing does not inherently improve the utilization of otherwise idle compute and communication resources. Preemption may also require saving and restoring execution state, including transfers between distributed on-chip scratchpad memories and off-chip DRAM. This context-switching overhead makes frequent preemption particularly costly on a Multi-Tile Accelerator (MTA).

**Virtualization** permits concurrent execution by partitioning an MTA into multiple virtual NPU instances, but fixed partitions cannot respond to the changing parallelism and resource demands of individual kernels. A partition sized for a compute-intensive kernel may be inefficient for a subsequent memory-intensive or low-parallelism kernel. Moreover, separately allocated compute tiles can still contend for shared NoC links and DMA channels.

The key idea of the **Spatial Scheduler** is to perform **non-preemptive, kernel-level spatial co-location**: kernels from different workloads may execute simultaneously on disjoint groups of Compute Tiles, while the scheduler selects their physical placement with awareness of shared-resource demand. By exploiting differences in compute intensity, communication patterns, tensor residency, and DMA traffic, it seeks to increase useful parallel execution and reduce resource hotspots. Unlike static workload-level partitions, resources can be reassigned as kernels complete and new kernels become ready. The benefits depend on the available kernel mix and hardware constraints; complementary resource demands are not guaranteed for every workload pair.

### 3.2 System Model and Scheduling Objectives

#### MTA Architecture

The target MTA comprises the following components:

| Component | Description |
| --- | --- |
| **Compute Tiles** | Processing tiles that execute DNN kernels. Each tile contains a local scratchpad memory (SPM) and can exchange data with other tiles through the NoC. |
| **DMA Tiles** | Tiles responsible for transferring data between the MTA and off-chip DRAM. Their DMA channels constitute shared data-movement resources. |
| **On-chip Interconnect (NoC)** | A two-dimensional mesh connecting Compute Tiles and DMA Tiles. The network provides connectivity between tile pairs through direct neighboring links and, when necessary, multi-hop routing; it is not a fully connected set of dedicated point-to-point links. |

A **workload** consists of a sequence of dependent DNN kernels. A kernel becomes eligible for scheduling when its required input data and preceding dependencies are satisfied. The supported kernel categories are:

| Kernel type | Description and representative usage |
| --- | --- |
| `LINEAR` | Matrix multiplication used in fully connected/classification layers and LLM feed-forward networks (FFNs). |
| `CONV2D` | Two-dimensional convolution used primarily in CNN feature-extraction layers. |
| `SDPA` | Scaled Dot-Product Attention used in Transformer and LLM attention layers. |
| `ELEMENTWISE` | Per-element tensor operations, including activation functions and other pointwise transformations. |
| `REDUCTION` | Operations that aggregate tensor elements along one or more dimensions, as required by operations such as Softmax. |
| `MEMCOPY` | Data-transfer operations that copy tensors between memory locations, including on-chip and off-chip storage; they do not primarily perform arithmetic. |

The scheduling unit is an individual **kernel**, rather than an entire workload. Each admitted kernel is assigned an exclusively owned group of Compute Tiles forming a legal rectangular mesh. Different kernels may run concurrently on different meshes, but their NoC routes and DMA channels can overlap and contend. Their tensor placements must also satisfy SPM capacity, memory availability, and data-dependency constraints.

The scheduler seeks to achieve three objectives: **(1)** admit useful concurrent kernel execution instead of leaving available Compute Tiles idle; **(2)** choose legal mesh shapes and positions that spread demand across physical NoC links, including DMA-to-CCG traffic, avoiding concentrated contention; and **(3)** preserve execution correctness, physical resource ownership, tensor residency, and the chosen ready-kernel ordering policy. These are scheduling goals rather than guarantees of optimal throughput, latency, or SLO satisfaction.

**Kernel parallelism and placement are distinct decisions.** Compilation produces one preferred mesh shape and an independent command-group program. The preferred area is the original demand and upper bound. With `resize_for_ready_kernels=True` (the default), whole-domain capacity is shared in proportion to original compiler demand from the ready prefix and all active kernels in that domain. Only ready targets change; running allocations remain fixed. Minimum-one shares are rounded down to architectural power-of-two areas and are frozen for the invocation. Free tile counts do not replace the domain budget, and rounding leftovers are not redistributed.

Runtime generates equal-area shapes from that target. If none fits current free space, it selects the largest smaller valid integer rectangle, then minimizes NoC pressure within that area. For example, a target of eight can fallback to a free `3x2` mesh. Disabling proportional sharing retains the compiler area as the target while preserving this free-space fallback. Tensor-memory failure still defers the ordered suffix. Experimental manual placement is outside the basic algorithm.

### 3.3 High-Level Scheduling Algorithm

The Spatial Scheduler makes placement and admission decisions in response to **workload arrivals** and **kernel completion events**. It uses the current set of executing kernels and occupied resources rather than predicting future kernel completion times.

#### Inputs and Outputs

| | Information |
| --- | --- |
| **Inputs** | Ready kernels and their scheduling order; kernel descriptions, dependencies, and compiled mapping constraints; currently occupied Compute Tiles; live tensor locations and available SPM/DRAM space; physical NoC/DMA topology, capacities, and active resource demand; scheduler policy and search parameters. |
| **Outputs** | An immediately executable admission plan identifying selected kernels, their Compute Tile meshes (tile count, shape, and physical coordinates), tensor placements, DMA channel assignments, and NoC communication routes. Ready kernels that cannot be admitted remain queued. |

#### Scheduling Procedure

1. **Update the active resource state.** Release resources belonging to completed kernels while retaining still-live tensors and outstanding transfers. Track actual owned/reserved Compute Tiles and demand on physical directed NoC links.
2. **Identify ready kernels.** Gather kernels whose dependencies have been resolved and order them using the selected scheduling policy. Consider a bounded prefix of this ready list.
3. **Determine legal allocations.** Retrieve each kernel's preferred shape and architectural bounds, then generate runtime shapes. If ready-kernel resizing is enabled, apply the configured share-based allocation limit before placement.
4. **Select one physical placement.** Across free physical rectangles of the selected tile count, minimize the sum of the current **projected NoC pressure** map. Ties prefer the resized preferred shape, then the first row-major anchor. New input locations and prospective traffic do not enter this key.
5. **Prepare and account once.** Plan tensor storage and build one executable MeshKernel for the selected mesh. Its completed group mapping, address bindings, optional DRAM prefetch, and chunk merging determine physical traffic. Apply that contribution and its memory reservations to private working state before selecting the next ready kernel.
6. **Commit and dispatch.** Commit the accepted prefix's CCG, tensor, and prefetch reservations together. The runtime wraps those same prepared objects in HostJobs. If no ordinary or fallback mesh fits, or tensor capacity is insufficient, stop at that ready kernel and defer the suffix; do not try materialized alternatives or bypass it.

The placement map is the maximum incident incoming/outgoing link pressure projected onto each CCG. DMA read/write payload contributes through its actual physical NoC route; no separate compute-pressure or DMA-pressure map enters the algorithm. Raw DMA service statistics remain diagnostic. The implementation defaults to a NoC coefficient of one and supports zero to disable pressure ranking for ablation. Assigned demand is neither a latency estimate nor measured utilization.

Resizing is computed once for the examined ready prefix and active kernels, using original compiler demand and whole-domain capacity. Those choices remain fixed throughout the call. On an idle device, zero pressure selects the preferred resized shape and first free row-major anchor. Pressure-based placement can fragment free tiles; enough total free capacity does not guarantee a contiguous rectangle for a later kernel.

The resulting schedule is **event-driven and non-preemptive**: already dispatched kernels retain their allocations until completion, while newly ready kernels can be co-located whenever legal resources become available. Section 4 describes the detailed mathematical workflow; Section 5 maps those steps to the implementation.
