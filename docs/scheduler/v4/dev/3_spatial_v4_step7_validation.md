# Spatial V4 Step 7: Validation and Measured Efficiency

## Scope and method

The public spatial entry point selects V4. Correctness was checked with `PYTHONPATH=srcs /data/su8939_v2/anaconda3/envs/neuromta/bin/python -m unittest discover -s tests -p 'test_*.py'`: **134 tests passed**. The checks cover fixed core counts under changing concurrency, certified equal-area reshape and manual placement, ordered blocked heads, disjoint placement, deterministic anchor ties and occupancy masks, all six supported kernel families (including the MaxPool operation under Conv2d) against actual materialization, routed DMA NoC pressure without direct DMA pressure in `U`, per-execution ledger retirement, persistent tensors, delayed transfers, and full-prefix rollback on reservation or HostJob failure. An arrival-time regression confirms that V4 may place a newly arrived workload while another kernel is still running. The existing kernel-pair experiment completed with sequential, preemptive, virtual, and V4 runtimes; the small comparison completed with explicit V1, V2, and V3. These are functional checks, not formal proofs of every mapping.

The measurements below use simulator-completed cycles. Response time is completion minus arrival; waiting time is first kernel start minus arrival. P95 uses NumPy's linear interpolation. Throughput is **completed kernel jobs per simulated cycle**, so comparisons must use the same workload. Fragmentation is the fraction of currently free CCGs outside the longest row-major free run *after* each recorded dispatch, averaged over decisions; this is a simple proxy and can miss two-dimensional fragmentation. NoC physical-link and DMA request/channel delay counters sum queue delays over transfers. They are contention indicators, **not** elapsed stall time or a latency prediction. Scheduler CPU time is measured inside the V1 and V4 scheduling hooks and taken from existing V2/V3 profiles. Virtual scheduler CPU time is not instrumented. Simulator results are never fed back into V4's placement score.

## Small multi-workload comparison

`scripts/spatial_compare.py --repeats 2` ran the same four workloads and six kernel jobs on 1×2 and 1×4 CCG meshes. The table shows deterministic cycle results and median scheduler CPU seconds over two runs; all detailed metrics, including throughput, waiting, fragmentation, admitted-prefix length, NoC/DMA queue delays, and per-run values are in [step7_small_compare.csv](results/step7_small_compare.csv).

| CCGs | Scheduler | Mean / P95 / worst response (cycles) | Completion (cycles) | Mean wait (cycles) | Scheduler CPU (s) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 2 | V1 | 122 / 203.1 / 204 | 204 | 50.25 | 0.0047 |
| 2 | V2 | 122 / 203.1 / 204 | 204 | 50.25 | 0.0245 |
| 2 | V3 | 140.25 / 275.1 / 276 | 276 | 69 | 0.0202 |
| 2 | V4 | 235.25 / 239 / 239 | 239 | 170.25 | 0.0091 |
| 2 | Virtual | 198.75 / 264 / 264 | 264 | 129 | — |
| 4 | V1 | 152.75 / 300.1 / 301 | 301 | 73.75 | 0.0071 |
| 4 | V2 | 152.75 / 300.1 / 301 | 301 | 73.75 | 0.0395 |
| 4 | V3 | 155.75 / 306.1 / 307 | 307 | 75.25 | 0.0189 |
| 4 | V4 | 118.75 / 232.1 / 233 | 233 | 56.75 | 0.0133 |
| 4 | Virtual | 222.75 / 296 / 296 | 296 | 145 | — |

V4 improves this four-CCG case, but its fixed mappings cause substantially more waiting and a worse mean response than V1/V2 on two CCGs. The policies also use different compiler mappings; these results cannot isolate the runtime heuristic alone.

## Existing kernel-pair experiment

The existing `e4_2` script completed all 16 ordered pairs of `linear_large`, `conv2d_small`, `elementwise_small`, and `reduction_small` on the 32-CCG device (`--spatial-workers 2`). V4's default largest-useful compiler assigned **32 CCGs to every kernel** in this subset. Each spatial decision therefore admitted one kernel, and V4's mean pair completion was **11,448 cycles**, exactly the sequential/preemptive result; virtual's two 16-CCG partitions averaged 16,782.5 cycles. This is a concrete limit of the compile-time size choice: V4's placement search cannot co-locate two 32-CCG kernels on a 32-CCG device. The pair CSVs and actual V4 decisions are in [results](results/step7_kernel_pair_decisions.csv). The experiment now writes V4 decision records instead of an empty V3-specific decision file.

## Identical-CNN arrivals

Two identical YOLOX-Nano requests, 156 kernels each, ran on the 8-CCG small device at 0.5 CCG TOPS. Synchronized arrivals both start at cycle 0; phased arrivals start at cycles 0 and 250,000. Virtual uses two fixed 4-CCG domains. These are single runs per case, so P95 of only two responses is descriptive. Detailed throughput, fragmentation, admitted-prefix length, NoC/DMA queue delays, and scheduler CPU/wall time are in [step7_cnn.csv](results/step7_cnn.csv).

| Arrival | Scheduler | Mean / P95 / worst response (cycles) | Completion (cycles) | Mean wait (cycles) | Scheduler CPU (s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Synchronized | V1 | 1,470,479.5 / 1,536,312.25 / 1,543,627 | 1,543,627 | 0 | 3.62 |
| Synchronized | V4 | 1,449,176.5 / 1,449,177.85 / 1,449,178 | 1,449,178 | 58,980 | 8.01 |
| Synchronized | Virtual | 1,382,467.5 / 1,382,667.75 / 1,382,690 | 1,382,690 | 0 | — |
| Phased | V1 | 1,377,872.5 / 1,390,582.75 / 1,391,995 | 1,613,750 | 19,667.5 | 4.00 |
| Phased | V4 | 1,322,953 / 1,430,506.6 / 1,442,457 | 1,453,449 | 177 | 8.30 |
| Phased | Virtual | 1,382,467.5 / 1,382,667.75 / 1,382,690 | 1,632,245 | 0 | — |

V4 reduced mean response versus V1 in both arrival patterns and completed the phased pair earlier than virtual. Virtual had the best synchronized completion and lower worst response than V4 in both patterns. V4 averaged exactly one admitted kernel per decision in both baseline CNN cases; concurrent kernels already running from earlier decisions are still possible. V4's measured scheduling CPU cost was about twice V1's here. NoC physical-link queue delay was 37–38 million accumulated cycles for V4, versus 39–41 million for V1 and 62 million for virtual; V4 also accumulated less DMA request queue delay. Those counter differences do not imply the same order in response time.

## V4 sensitivity

On the four-CCG small workload, five repeats per setting gave the following deterministic completion cycles and median scheduler CPU time ([raw data](results/step7_small_ablations.csv)):

| Change from baseline | Completion (cycles) | Median scheduler CPU (ms) |
| :--- | ---: | ---: |
| Default: all certified shapes, 4 anchors, equal weights, largest-useful size | 233 | 13.37 |
| 1 anchor per shape | 233 | 7.55 |
| 8 anchors per shape | 233 | 13.34 |
| Core/NoC/DMA weights 0.8/0.1/0.1 | 233 | 13.37 |
| Core/NoC/DMA weights 0.1/0.6/0.3 | 233 | 13.27 |
| Preferred certified shape only | 233 | 13.25 |
| Compile with `efficiency_knee` | 201 | 16.45 |

For this small input, anchor and weight changes did not alter the selected schedule; reducing the anchor budget cut CPU work. Restricting to the preferred shape also had no effect here, so this input does not establish that reshape alternatives are unnecessary. `efficiency_knee` improved completion by 13.7%, showing that compiler sizing can dominate a correct placement search. On the CNN pair, `efficiency_knee` changed V4 completion from 1,449,178 to 1,446,899 cycles synchronized and from 1,453,449 to 1,451,781 cycles phased (about 0.1–0.2%). It did not remove the synchronized second-request start delay. Lookahead and refinement remain unimplemented and were not ablated.

## Reproduction and limits

Run the full test command above, `PYTHONPATH=srcs python scripts/spatial_compare.py --repeats 2`, `PYTHONPATH=srcs python scripts/e4_2_kernel_scheduling_efficiency/run.py --workloads linear_large conv2d_small elementwise_small reduction_small --spatial-workers 2`, and `PYTHONPATH=srcs python scripts/spatial_v4_step7_cnn.py` (repeat with `--versions v4 --v4-sizing efficiency_knee`). Use the repository's `neuromta` Python environment. The CNN cases have only two requests and one run per configuration; the small synthetic cases are too limited to tune policy weights generally. The observed full-mesh pair behavior and V4's higher scheduler CPU cost warrant wider workloads and sizing-policy study before claiming a general efficiency gain.
