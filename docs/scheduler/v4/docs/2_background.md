[Go back to top page](./readme.md)

## 2. Background

NeuroMTA provides three baseline scheduling approaches for multi-workload execution: **sequential execution**, **preemptive scheduling**, and **multi-core NPU virtualization**. They differ in how they share hardware resources and whether workloads can execute concurrently.

### 2.1 Sequential Execution (`sequential`)

The sequential scheduler executes workloads **one at a time**. Once a workload is dispatched, it retains ownership of the NPU hardware until its execution completes; other workloads must wait for the hardware to become available. There is no inter-workload execution overlap or resource reallocation during the active workload's execution.

This approach represents a conventional NPU execution model in which a statically compiled workload is executed with an established hardware mapping. Although straightforward, it cannot exploit parallel execution opportunities across independent workloads and may leave hardware resources underutilized when the active workload does not fully exercise the available compute or communication capacity.

### 2.2 Preemptive Scheduling (`preemptive`)

The preemptive scheduler enables multiple workloads to **share the NPU over time** through kernel-level preemption. Kernels from different workloads can be interleaved, but the hardware executes **only one kernel at a time**; kernels belonging to different workloads do not run simultaneously.

Preemption can incur context-switching overhead. In particular, when the on-chip memory cannot retain the complete context needed to resume a kernel, some state may need to be offloaded to off-chip DRAM and later restored. To reduce avoidable data transfers, the preemptive scheduler manages the placement of **intermediate tensors** across on-chip and off-chip memory. Here, an intermediate tensor refers to a kernel output that is consumed by a subsequent kernel and is not needed after that consumption. Keeping such tensors on-chip when capacity permits can reduce DRAM traffic associated with workload switching and continuation, although it does not eliminate all preemption overhead.

### 2.3 Multi-Core NPU Virtualization (`virtual`)

The virtualization-based scheduler **spatially partitions** the physical NPU into multiple virtual NPU instances. Each workload can be assigned to a separate virtual instance, allowing workloads to execute **in parallel** on disjoint partitions of the hardware.

Unlike dynamic spatial scheduling, the size of each virtual NPU instance remains **fixed during workload execution**. Consequently, the partition cannot be resized to match changing resource demands across kernels within a workload. This static allocation can limit resource utilization when successive kernels exhibit different degrees of compute parallelism or different compute and communication requirements.