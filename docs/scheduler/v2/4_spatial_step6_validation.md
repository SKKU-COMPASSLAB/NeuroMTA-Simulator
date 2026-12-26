# Spatial Scheduler: Step 6 integration and validation

## Active implementation

`SpatialCompiler` and `SpatialRuntime` keep their public APIs. `SpatialScheduler` now uses the placement search and evaluation helpers in `spatial_utils.py` through `MeshDeviceScheduler._schedule_joint_actions()`. The previous scheduler remains in `spatial_v1.py` for comparison.

The scheduler stores the selected kernel contexts at dispatch. On the next scheduling event it refreshes remaining work with a linear estimate based on predicted completion time. Only runtime completion callbacks remove a running kernel. The simulator does not expose per-kernel completed operation and traffic counters, so predicted remaining work can differ from actual progress.

`SpatialScheduler.profile_log` records each scheduling invocation's sampled windows, pivot and extension trials, evaluator calls, CPU and wall time, CCG occupancy, predicted throughput, corrected kernel latencies, and peak NoC/DMA demand. `completion_profile` records completed-kernel work per actual dispatch-to-completion cycle; `workload_completion_cycles` records completed workloads. A demand value above 1 means predicted traffic exceeds modeled capacity, not measured link occupancy.

## Functional checks

The following completed without scheduling deadlock:

- Two ready kernels on a 2-CCG device, including an arrival while another kernel was running.
- A mixed LINEAR/MEMCOPY/ELEMENTWISE pipeline with a dependent workload. All five kernels completed; dependencies and CCG nonoverlap held.
- A fused SDPA kernel on a 2-CCG device.
- A staggered two-workload run using the Round Robin policy; dispatch and completion callbacks left its queue empty.
- Existing `e3_1_equivalent_collocation` with four camera workloads and 20 kernels.
- Existing `e3_2_asymmetric_collocation` with compute and memory workloads and seven kernels.

The Step 5 atomic group rollback, independent windows, shorter prefix, empty result, and contention selection checks were also rerun before integration. The V1 baseline required a guarded import for its removed SDPA mapping helper; the old scheduling search was otherwise retained. The two existing experiment scripts were updated to import the policy class from its current module.

## Repeated comparison

All measurements used the same workload inputs, device configuration, and candidate window for each current/V1 scheduler pair. Each row reports the median of three runs. Simulator time is measured around `runtime.run()`; scheduler CPU time is measured with process time inside the joint scheduling hook. The small cases can be reproduced with:

```bash
PYTHONPATH=srcs python scripts/spatial_compare.py --mesh-widths 2 4 --repeats 3
```

The existing experiment cases with the current scheduler use the repository experiments with one request per benchmark:

```bash
PYTHONPATH=srcs:scripts/e3_1_equivalent_collocation python -c 'import run_spatial; run_spatial.run(duration_cycles=1, warmup_cycles=0)'
PYTHONPATH=srcs:scripts/e3_2_asymmetric_collocation python -c 'import run_spatial; run_spatial.run(duration_cycles=1, warmup_cycles=0)'
```

For V1, call each experiment's `common.run_experiment()` with `SpatialV1Compiler`, `SpatialV1Runtime`, and the same `create_scheduler()` policy.

| Workload / device | Kernels | Current completion | V1 completion | Completion change | Current simulator time | V1 simulator time | Current scheduler CPU time | V1 scheduler time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed pipeline, 2 CCGs | 6 | 204 cycles | 204 cycles | 0% | 0.0300 s | 0.0085 s | 0.0238 s | 0.0032 s |
| Mixed pipeline, 4 CCGs | 6 | 301 cycles | 301 cycles | 0% | 0.0457 s | 0.0117 s | 0.0385 s | 0.0049 s |
| Camera collocation, 8 CCGs | 20 | 28,625 cycles | 32,166 cycles | 11.0% fewer | 3.236 s | 0.866 s | 2.908 s* | 0.424 s* |
| Asymmetric compute/memory, 8 CCGs | 7 | 84,434 cycles | 87,326 cycles | 3.3% fewer | 0.678 s | 0.478 s | 0.417 s* | 0.095 s* |

`*` Scheduler hook times are from one additional run, while completion and simulator times are three-run medians. The existing experiments used `duration_cycles=1`, `warmup_cycles=0`, and the script's default CCG TOPS and policy. Their profiles are saved under each experiment's `.cache/run_spatial` and `.cache/run_spatial_v1` directories.

For the camera run, the current scheduler attempted 37 windows, 225 pivots, and 134 extensions, with 1,595 evaluator calls. The asymmetric run attempted 10 windows, 80 pivots, and 36 extensions, with 493 evaluator calls. The small 2- and 4-CCG runs attempted eight and six windows respectively.

## Interpretation and limits

The current scheduler improved simulated completion time in the two existing 8-CCG experiments, but these runs do **not** establish that it is efficient overall. The CPU cost of candidate search was about 6.9 times V1 for the camera run and 4.4 times V1 for the asymmetric run. Small workloads gained no completion-time benefit and paid roughly eight times the V1 scheduling cost. Search work is dominated by repeated prefix exploration and placement/evaluation trials.

Prediction error also needs separate study. In one mixed run the LINEAR kernel was initially predicted at about 71 cycles and completed much later; a small fused SDPA kernel was predicted near 64 cycles and completed at cycle 245. The linear live-progress model is an approximation until the simulator exposes actual per-kernel work and traffic counters. These short scenarios verify integration and reveal overhead; broader traces, hardware sizes, and contention levels are needed before claiming a general throughput advantage.
