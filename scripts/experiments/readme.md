# Experiments

This directory includes all the scripts related to evaluate the efficiency of the `spatial` scheduler over `sequential`, `preemptive` and `virtual`.

## E1: Synthetic Workload

### Setup

Use following configuration.

|Name|Description
|---|---
|Device Config|SMALL
|Scheduling Policy|FRFCFS + (Sequential / Preemptive / Virtual / Spatial)

Assume that we have two different workloads.

* `compute intensive`: Simple CNN inference with single image (1x224x224x3 image, 8 conv2d/maxpool2d layers, ReLU activation, 1 classification layer, 1000 classes)
* `memory intensive`: Sinple MLP inference with single image (1x224x224x3 image, 8 linear layers, 1000 classes)

We are going to co-locate two workloads with various scheduler variants.

* `compute intensive` & `compute intensive`
* `memory intensive` & `memory intensive`
* `compute intensive` & `memory intensive`

Profile the following metrics.

* Response time of each workload
* CCG utilization
* NoC utilization
* DMA utilization

### Implemented workload details

Both workloads use batch size one, BF16, independent parameter descriptors, and an NHWC input of shape `1x224x224x3` stored in device memory. CNN feature layers are four `Conv2d(3x3, stride=1, padding=1) -> ReLU -> MaxPool2d(2x2, stride=2)` blocks with 32, 64, 128, and 256 output channels. This gives eight Conv/Pool feature layers, followed by one `50176 -> 1000` classifier. The MLP flattens the input to 150528 features and applies seven hidden Linear/ReLU layers of width 1024 and an eighth Linear layer with 1000 outputs. Flattening padded NHWC tiles is represented by a materialized layout copy; both graphs end with an output store to device memory. ReLU may be fused into the preceding kernel.

The configured SMALL device in `common/device_setup.py` has a `4x3` CCG mesh. Virtual splits its **y axis** into two disjoint `2x3` instances; both instances can use all DMA tiles (`exclusive_dma=False`). Compilation is targeted to the assigned instance. The existing compiler's power-of-two mapping limits still apply inside each physical domain; no manual placement is forced. All four runtime variants use FRFCFS with equal request priority and arrival cycle zero.

`compute intensive` and `memory intensive` describe the intended reuse patterns.The run metadata also records logical scalar operations, operand bytes, and compiled core counts so the labels can be checked against measured utilization. These logical byte totals are not measured DMA/NoC traffic or stall diagnoses.

### Parallel execution and output

The shared `create_virtual_domains(device, domain_size_ratio=(1, 1))` helper
accepts positive integer ratios with a power-of-two sum dividing the CCG tile
count. It repeatedly halves rectangles into that many equal partitions, then
merges partitions to match the input ratios. Physical rows and columns are
preserved; layouts that cannot merge into disjoint rectangles raise an error.
Every CCG tile belongs to exactly one domain, and all domains share every DMA
tile. E1 requests `(1, 1)`; E2 requests `(1, 1, 1, 1)`.

All 12 pair/scheduler combinations run in separate `spawn` processes. At most four run concurrently by default; a completed process immediately frees its slot for the next case. Each case constructs a fresh device, compiler, and runtime. `--max-parallel N` controls the concurrency limit. Worker failures propagate to the parent and stop the remaining active workers; inspect that case's `run.log`.

Response times are saved in processor cycles and milliseconds using the actual configured clock. Resource measurements cover cycle zero through the last workload completion of each finite batch; service beyond that endpoint is excluded. Maximum/minimum bandwidth use fixed windows of 100000 cycles by default (`--window-cycles`). Host compile, simulation, and resource export are not interpreted as accelerator cycles. Per-case metadata records compile and simulation wall time, the active compiler sizing policy, and Spatial resizing.

```bash
# Include resource time series and generate the four comparison figures.
python scripts/experiments/e1_synthetic_workload.py --save-timeseries --visualize

# Generate figures from existing results without running simulations again.
python scripts/experiments/e1_synthetic_workload.py --skip-main --visualize

# Run a selected subset.
python scripts/experiments/e1_synthetic_workload.py \
    --cases compute_memory --schedulers sequential spatial --max-parallel 2

# Small execution smoke test; these overrides are not the default E1 workload.
python scripts/experiments/e1_synthetic_workload.py -o /tmp/e1_smoke \
    --image-size 16 --cnn-channels 4 8 16 16 --mlp-hidden-dim 32 --num-classes 8 \
    --max-parallel 2 --save-timeseries --visualize
```

With `--visualize`, `run()` calls `visualize(output_dir)` after all selected simulations and aggregate exports complete. The output directory receives:

* `fig_e1_resopnse_time.png`: one panel per workload pair, with separate bars for each workload and scheduler. Values use the saved response times in milliseconds.
* `fig_e1_ccg_utilization.png`: mean compute utilization across all CCG cores.
* `fig_e1_noc_utilization.png`: box plots of individual links' time-averaged bandwidth divided by their own peak bandwidth.
* `fig_e1_dma_utilization.png`: total average channel bandwidth divided by total peak channel bandwidth (combined reads and writes).

All resource charts include idle resources and show percentages measured from cycle zero to the last workload completion of each run. The manifest determines which cases and schedulers to plot, including selected subsets; stale run directories are ignored. Time series exports are optional for visualization.

Across E1/E2/E3, NoC box plots show the distribution across physical links,
including unused links with zero utilization. Each sample is a link's average
bandwidth over the measurement interval divided by that link's peak bandwidth.
Boxes span Q1–Q3, lines mark medians, diamonds mark means, and whiskers span
the full minimum–maximum range so isolated busy links remain visible. These
are spatial distributions of time averages, not distributions over time.


## E2: Concurrent Vision

### Setup

Use following configuration.

|Configuration|Description
|---|---
|Device Config|SMALL
|Scheduling Policy|FRFCFS + (Sequential / Preemptive / Virtual / Spatial)
|Model|`YOLOXNano(image_size=416, num_classes=10, depth=0.33, width=0.25)` (`neuromta.system.software.nn.yolox_nano`)
|Number of Requests|4 camera requests (front, left, right, rear)
|SLO (deadline)|50ms

Profile the following metrics.

* Response time of each workload
* CCG utilization
* NoC utilization
* DMA utilization
* Deadline miss (SLO violation)

### Execution and measurement

Four batch-one requests (`camera.front`, `camera.left`, `camera.right`, `camera.rear`) arrive at cycle zero with equal priority. Each scheduler runs the four requests together in its own fresh process. At most `--max-parallel` simulations run concurrently. Virtual uses the common square bisection helper to create four disjoint `1x3` CCG domains on the SMALL `4x3` CCG mesh; all four domains share all DMA tiles. The other schedulers see the entire CCG mesh.

Workload construction, CLI flags, process coordination/logging, compilation, resource profiling, and CSV aggregation use `common/`. E1 uses the same finite simulation workflow. Each camera has independent input and parameter descriptors in BF16, with `32x32` compute tiles. All three raw detection heads are stored in device memory. Host preprocessing, detection decoding, and NMS are excluded; this experiment measures the accelerator graph, not the complete camera stack.

The 50 ms SLO is a response budget from arrival, including waiting. Slack is `slo_ms - response_ms`; negative slack means a deadline miss, and zero slack meets the deadline. Milliseconds use the configured processor clock. Resource measurements include idle resources from cycle zero through the final request completion. CCG utilization is the average across cores; NoC plots show per-link utilization distributions; DMA utilization is total average bandwidth divided by total peak capacity.

```bash
# Run the specified 416x416 model with all four schedulers and create figures.
python scripts/experiments/e2_concurrent_vision.py --visualize

# Replot completed results, optionally from a custom output directory.
python scripts/experiments/e2_concurrent_vision.py -o path/to/results --skip-main --visualize

# Select schedulers and include resource time series.
python scripts/experiments/e2_concurrent_vision.py \
    --schedulers sequential spatial --max-parallel 2 --save-timeseries

# Small execution check; these dimensions differ from the default experiment.
python scripts/experiments/e2_concurrent_vision.py -o /tmp/e2_smoke \
    --image-size 32 --num-classes 2 --depth 0.1 --width 0.125 --visualize
```

## E3: Full CNN FSD

Use following configurations.

**Common Configuration**

|Configuration|Description
|---|---
|Device Config|MEDIUM
|Scheduling Policy|FRFCFS + (Sequential / Preemptive / Virtual / Spatial)
|Number of Camera Requests|4
|Number of Lane Detection Requests|5
|Number of Driver Monitoring Requests|8

**Camera**

|Configuration|Description
|---|---
|Model|`YOLOXNano(image_size=416, num_classes=10, depth=0.33, width=0.25)` (`neuromta.system.software.nn.yolox_nano`)
|Number of Requests|4 releases, each one batch of 4 images (front, left, right, rear)
|SLO (deadline)|50ms

**Lane Segmentation**

|Configuration|Description
|---|---
|Model|`FastSCNN(image_size=(512, 1024), num_classes=19)` (`neuromta.system.software.nn.fast_scnn`)
|SLO (deadline)|40ms

**Driver Monitoring**

|Configuration|Description
|---|---
|Model|`MobileNetV3Small(image_size=224, num_classes=4)` (`neuromta.system.software.nn.mobilenetv3`)
|SLO (deadline)|25ms

**Virtual Instance**

|Instance ID|Size Ratio
|---|---
|`camera.det`|2
|`lane.seg`|1
|`driver.monitor`|1

Profile the following metrics.

* Mean/Worst response time of each workload
* CCG utilization
* NoC utilization
* DMA utilization
* Mean/Worst slack

### Request releases and Virtual domains

The default release window is `[0, 200)` ms. All streams have equal priority,
and the first release of each stream arrives at cycle zero:

|Workload kind|Release times (ms)|Requests per release|Total requests|Response SLO|
|---|---|---|---|---|
|`camera.det`|0, 50, 100, 150|1 (batch=4: front, left, right, rear)|4 batches / 16 images|50 ms|
|`lane.seg`|0, 40, 80, 120, 160|1|5|40 ms|
|`driver.monitor`|0, 25, 50, 75, 100, 125, 150, 175|1|8|25 ms|

Each camera release is one YOLOXNano graph with NHWC input shape
`(4, 416, 416, 3)`, using shared model weights across the batch. This differs
from E2's four independent batch-one requests. Its three raw heads have shapes
`(4, 52, 52, 15)`, `(4, 26, 26, 15)`, and `(4, 13, 13, 15)`.
Request IDs use the workload kind and release index (`camera.det.0`, etc.).
The default run therefore submits 17 requests: four camera batches, five lane
requests, and eight driver requests. Camera response time and slack refer to
completion of the entire batch; mean/worst statistics summarize the four batch
requests. The simulator drains every request, including those
finishing after 200 ms. Arrival cycles use the configured processor clock.
Response time includes waiting from arrival; each request has its own relative
SLO, and slack is `slo_ms - response_ms`.

For Virtual, `domain_size_ratio=(1, 2, 1)` creates four equal `4x4` base
partitions on MEDIUM's `8x8` CCG mesh and merges them into physical rectangles.
The named domains `camera.det`, `lane.seg`, `driver.monitor` therefore own
16, 32, and 16 CCGs respectively (`4x4`, `4x8`, `4x4`). Lane segmentation
receives half the mesh to reduce its execution time and request backlog;
camera detection and driver monitoring each receive one quarter. All domain
dimensions are powers of two, matching the compiler's sizing candidates;
an intermediate 24-CCG domain would still limit compute kernels to 16 CCGs.
This allocation trades camera capacity for lane capacity, so the response
times and slack of all three streams must be evaluated together. Every release
of a workload kind uses its assigned domain; domains share all DMA tiles.
Compilation targets that domain. The ratio is recorded in both the experiment
manifest and Virtual's runtime metadata.

### Running E3

```bash
python scripts/experiments/e3_full_cnn_fsd.py --visualize

# Generate figures from saved profiles without running simulations.
python scripts/experiments/e3_full_cnn_fsd.py -o path/to/results --skip-main --visualize

# Select schedulers and save window-level resource measurements.
python scripts/experiments/e3_full_cnn_fsd.py \
    --schedulers sequential spatial --max-parallel 2 --save-timeseries

# Bounded execution check with smaller models and one release per stream.
python scripts/experiments/e3_full_cnn_fsd.py -o /tmp/e3_smoke \
    --camera-image-size 32 --camera-depth 0.1 --camera-width 0.125 \
    --lane-image-size 192 192 --lane-expansion 1 \
    --driver-image-size 32 --driver-width 0.125 \
    --camera-requests 1 --lane-requests 1 --driver-requests 1 --visualize
```

Common execution flags match E1/E2. Model-size and request-count overrides are
provided for bounded execution checks and recorded in metadata. `--arrival-mode
simultaneous` optionally places every request at cycle zero; the default is
`periodic`. These overrides change the specified experiment scenario.

The script reuses `common/` for graph construction, runtime/domain setup,
process isolation, resource profiling, response/SLO summaries, and plotting.
Inputs, parameters, and raw outputs use the same memory boundary as E2.
Decoding, NMS, and host preprocessing are excluded. E3 resource charts measure
each request separately over `[first kernel actual start, workload completion)`.
Initial queueing before execution and idle gaps between releases are excluded;
waits between kernels of the same request remain part of its execution window.
CCG utilization averages all physical cores. NoC plots show the distribution
of individual links' utilization within each request's execution window.
DMA utilization is capacity weighted across all physical channels, including
unused resources. CSV utilization summaries retain their aggregate averages.

These are **whole-device measurements during each request**, including other
requests running concurrently. They are not ownership-attributed request traffic.
Overlapping request windows can include the same activity and must not be added
together. All schedulers use the same physical resource denominator. The full-run
collector is retained for diagnostics, while E1/E2 continue using full-run charts.

### Outputs and mean/worst visualization

Results default to `.cache/e3_full_cnn_fsd/` beside the script. Each selected
scheduler has its own `metadata.json`, `run.log`, workload/kernel/scheduler CSVs,
and `resources/` full-run summaries (plus time series with `--save-timeseries`).
It also writes `request_utilization.csv` and one
`resources/requests/0000/`, `0001/`, ... directory per request. Each directory
contains its own `config.json`, three resource summaries, and optional time
series anchored at that request's execution start. The CSV maps directory IDs
to workload IDs, kinds, start/completion cycles, and utilization percentages. Root
files are:

* `manifest.json`: model/release settings, SLOs, Virtual ratios, and completed runs.
* `response_times.csv`: every request's arrival, start, completion, response,
  slack, and deadline flags (17 rows per scheduler with the default setup).
* `slo_profile.csv`: response budgets, slack, and deadline flags per request.
* `request_utilization.csv`: per-request CCG/NoC/DMA utilization for every selected
  scheduler (17 rows per scheduler by default), with exact measurement intervals.
* `summary.csv`: one row per scheduler and workload kind, containing mean/worst
  response, mean/worst slack, miss count/rate, and the arithmetic mean of that
  kind's per-request utilization values (not a full-run or duration-weighted mean).
* `fig_e3_response_time.png`: mean and worst response grouped by workload kind
  and scheduler. Camera statistics are per batch, with batch size shown in the label.
* `fig_e3_slo_slack.png`: mean and worst slack, with a zero reference line.
* `fig_e3_ccg_utilization.png`, `fig_e3_noc_utilization.png`,
  `fig_e3_dma_utilization.png`: one group per request, grouped by workload kind
  and compared across schedulers (17 request groups by default). NoC uses box
  plots of the links in each request's resource directory; CCG/DMA use bars.

Request intervals use shared `ResourceProfiler.interval(start, end)` views of
the full event capture, so no duplicate observers or simulation reruns are
needed. This also includes NoC/DMA service reserved before a request starts but
actually performed inside its window. Existing summary-only E3 results must be
rerun to collect request windows; `--skip-main --visualize` never substitutes the
old full-run utilization for missing per-request measurements.

In the response figure, hatched worst-case bars are drawn behind solid mean
bars at the same position. In the slack figure, solid mean bars are on the left
and hatched worst-case bars on the right within each scheduler's group, so a
smaller worst slack cannot be hidden behind the mean. Labels use `M` and `W`;
scheduler colors match E1/E2. Response charts indicate that lower is better;
slack charts indicate that higher is better. Worst response is the **maximum**, while worst slack is the
**minimum** (the least deadline margin). Negative slack remains visible below
zero. Visualization uses the saved manifest and profiles, and requires no time
series CSVs.

### Spatial resizing and pressure-aware placement ablation

`e3_full_cnn_fsd_ablation.py` compares four Spatial configurations on the same
E3 workload. These labels apply to the ablation script:

| Variant | Demand-based CCG resizing | Pressure-aware placement (PAP) |
| --- | --- | --- |
| `spatial` | Off | Off (`noc=0`) |
| `spatial_w_resizing` | On | Off (`noc=0`) |
| `spatial_w_pap` | Off | On (`noc=1`) |
| `respas` | On | On (`noc=1`); proposed RESPAS algorithm |

The default runs Sequential, Preemptive, Virtual and all four Spatial variants.
`--schedulers` runs exactly the listed variants, each in its own process and
result directory. The regular E1/E2/E3 scripts continue using their existing
Spatial defaults (both features enabled).

```bash
# Compare all four Spatial variants.
python scripts/experiments/e3_full_cnn_fsd_ablation.py \
    --schedulers spatial spatial_w_resizing spatial_w_pap respas --visualize

# Run only the proposed configuration.
python scripts/experiments/e3_full_cnn_fsd_ablation.py --schedulers respas --visualize

# Regenerate the ablation figures from saved profiles.
python scripts/experiments/e3_full_cnn_fsd_ablation.py --skip-main --visualize
```

Results default to `.cache/e3_full_cnn_fsd_ablation/`. Each variant's directory
retains identical types of request/resource profiles. `metadata.json` and the
root manifest record the actual `resize_for_ready_kernels` and
`spatial_weights.noc` values; visualization checks that they match the variant.
The five `fig_e3_ablation_*.png` figures compare the selected variants, labeled
**Spatial**, **Spatial + resizing**, **Spatial + PAP**, and **RESPAS**.
Response/slack retain mean and worst comparisons, while CCG/NoC/DMA charts use
each request's execution window.

Resizing off disables ready/running demand sharing, while capacity fallback
can still shrink a mesh when the preferred area cannot fit. Zero NoC weight
disables pressure ranking of placements. Compiler sizing, ownership, tensor
placement, ready ordering, profiling and the simulated NoC remain active.
Geometry estimates are still calculated with PAP off; this experiment evaluates
scheduling quality rather than removing pressure-calculation CPU overhead.
