# Spatial V3 STEP 8 validation

## Reproduction

Use the repository's `neuromta` Python environment with `PYTHONPATH=srcs`.

```bash
python -m unittest discover -s tests -p 'test_spatial_v3_*.py' -q
python scripts/spatial_compare.py --mesh-widths 2 4 --repeats 3
python scripts/spatial_v3_policy_sweep.py --repeats 3
python scripts/spatial_v3_e2_smoke.py  # real, reduced one-layer Qwen graphs
python scripts/spatial_v3_e5_smoke.py  # one real camera request; several minutes
python scripts/e4_2_kernel_scheduling_efficiency/run.py --workloads linear_small reduction_small
python scripts/e3_1_equivalent_collocation/run.py --runtime spatial --duration-cycles 1000000 --warmup-cycles 0 --max-parallel 1
python scripts/e3_2_asymmetric_collocation/run.py --runtime spatial --duration-cycles 500000 --warmup-cycles 0 --max-parallel 1
```

Raw V1/V2/V3 comparison measurements are in [step8_small_compare.csv](results/step8_small_compare.csv). The policy calibration and held-out validation measurements are in [step8_policy_sweep.csv](results/step8_policy_sweep.csv). Each comparison case uses the same compiled workloads, arrivals, mesh configuration, and deterministic simulator setup across versions. Scheduler CPU time is Python process time spent in joint planning. Simulator completion is an actual runtime timestamp.

## Correctness checks

The V3 test suite passed 57 tests. It covers physical NoC/DMA indexing, legal CCG and tensor placement, committed view/persistent locations, one-time transfer charging, complete-prefix selection, isolation of rejected trials, atomic multi-kernel rollback, active allocation retention, write-accept DMA transfer tails, policy callbacks, and actual completion events. Full `SpatialRuntime` jobs passed for Linear, Conv2d, SDPA, Elementwise, Reduction, and MEMCOPY. A three-job execution completed A at cycle 6, admitted C while B remained active at cycle 20, completed C at cycle 26, and completed B at cycle 858. No elapsed-cycle progress estimate was used by V3.

The public `implementation/spatial.py` default resolves to the V3 classes. Explicit V1 and V2 selector branches resolve to their versioned classes. The public V3 path and decision hook were exercised by the tests and by e3/e4 experiments. Both e2 flows completed with genuine one-layer, reduced-dimension Qwen graphs: prefill ran 25 kernels to cycle 4,584, and decode ran 26 kernels to cycle 4,754. Both e5 script paths were exercised with bounded synthetic compiled requests. In addition, one unmodified YOLOX-Nano camera request from e5.1 completed all 156 kernels at simulator cycle 1,439,060. That production-model run used the calibration sweep's `window_cap=2`, `seed_probe_budget=0` search setting and took 271.46 seconds of simulator wall time. The full four-camera e5.1 and phased e5.2 production workloads were not run in this checkpoint. A default-size 36-layer Qwen prefill was started on the medium device and stopped after more than seven minutes while the V3 placement search was repeatedly constructing stage plans; it was not counted as a completed validation. The small device could not warm up the default-size model's weights, which is a capacity limit before scheduling.

## Measured small-case comparison

| CCGs | Version | Median completion cycle | Median scheduler CPU seconds | Completed jobs / cycle |
| ---: | :--- | ---: | ---: | ---: |
| 2 | V1 | 204 | 0.0032 | 0.02941 |
| 2 | V2 | 204 | 0.0236 | 0.02941 |
| 2 | V3 | 210 | 0.0303 | 0.02857 |
| 4 | V1 | 301 | 0.0049 | 0.01993 |
| 4 | V2 | 301 | 0.0387 | 0.01993 |
| 4 | V3 | 201 | 0.0648 | 0.02985 |

These results show a 2-CCG V3 regression and a 4-CCG V3 improvement on this particular six-kernel mix. They are not a claim of general throughput superiority. The CSV also records actual mean response and waiting cycles, response fairness, occupied CCGs, aggregate NoC link queue delay, DRAM request/channel queue delay, scheduled NoC flit bytes, DMA read/write bytes, V3 utility, pressure delta, movement, search counts, and wall-clock scheduler time. The small comparison had zero modeled NoC/DRAM queue delay for all versions; its observed latency difference is not a congestion result. V3's admission score is a selection metric, not predicted throughput.

A production e5.1 run exposed a transfer-tail deadlock: after host completion, a write-accept DMA tail remained active, but no compute job could produce the next scheduling event. V3 now admits a legal standalone ready kernel when only transfer tails remain; the 156-kernel rerun completed. The e4 mixed-case run completed 16 executions across Sequential, Virtual, Preemptive, and Spatial. V3's actual co-location cycles were 1124 for two `linear_small` kernels, 933/936 for a linear and reduction pair (order dependent), and 23 for two reductions. The e3 equivalent and asymmetric spatial smoke runs completed 20 and 7 kernels respectively and wrote V3 admission scores in their scheduler profiles.

## Policy calibration and limits

Calibration used concurrent Linear and Elementwise jobs. Validation held out concurrent SDPA and Reduction jobs. The sweep included the default configuration, reduced pressure/movement penalties, reduced NoC/DMA class weights, lower pressure thresholds, and a cheaper search with `window_cap=2` and `seed_probe_budget=0`. The winner was selected using calibration completion cycle, then scheduler CPU time as a tie-break; the validation mix did not influence selection.

| Mix | Policy | Median completion cycle | Median scheduler CPU seconds |
| :--- | :--- | ---: | ---: |
| Calibration | Default | 78 | 0.9470 |
| Calibration | Cheaper search | 78 | 0.1436 |
| Validation | Default | 110 | 0.1771 |
| Validation | Cheaper search | 110 | 0.0300 |

This small sweep supports using fewer search probes when scheduler overhead matters. It does not justify changing the global defaults for larger CNN/LLM workloads without their own held-out measurements. Tile budgets are deterministic outputs of `assign_tile_budgets()`, not independent policy parameters in the current implementation.

A local-only SDPA collective had offered-demand peaks below saturation (NoC 0.455, DMA 0), yet ran for 12 cycles against a 2.20-cycle compute-service lower bound. The lightweight simulator reported zero NoC link queue delay and zero DRAM queue delay for this execution. The observed gap therefore survives even without modeled service congestion and supports excluding a simple bandwidth-corrected latency prediction from the V3 decision rule. The lightweight simulator counters added for this validation measure aggregate service queue delays and scheduled transfer bytes. They are not attributable to an individual kernel, and waiting for synchronization or fixed request latency is excluded. The collective gap therefore cannot be assigned to one resource from these counters alone.
