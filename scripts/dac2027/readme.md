# DAC 2027 scheduling experiments

## Profile, then visualize

Run from the repository root in the `neuromta` Python environment:

```bash
python scripts/dac2027/run_profile.py
# Prints the allocated directory, for example scripts/dac2027/.cache/profile_0.
python scripts/dac2027/visualize.py -p scripts/dac2027/.cache/profile_0
```

Profiling never generates figures. Visualization uses saved JSON/response CSVs
only and does not import or execute the simulator. Source config files and
resource profiles are not required to redraw the two response figures.

## Periodic requests and SLO violations

`run_slo_violation.py` runs the same scenario × scheduler matrix with repeated
requests and runtime-enforced deadlines:

```bash
python scripts/dac2027/run_slo_violation.py --duration-ms 1000 -o slo_1000ms
python scripts/dac2027/run_slo_violation.py --duration-ms 100 \
  --disable-scenario vr ar \
  --workload-adas-config scripts/dac2027/configs/custom_adas_config.json \
  --disable-scheduler spatial spatial_resizing spatial_pressure --max-parallel 4
```

Common profile options, including process limits, scheduler exclusions and the
default `--prefetch-cache-reserve-ratio 0.25`, apply to this runner. Model,
hardware, `domain_size_ratio`, **`period_ms` and `slo_ms`** are read from each
scenario JSON. Both time maps must contain every compiled workload kind.
SLO need not be less than the period. All supplied JSON configs use these
periods and end-to-end SLO budgets, independently of their hardware settings:

| Scenario | Compiled workload | Period (ms) | SLO (ms) |
| --- | --- | ---: | ---: |
| ADAS | object.det (OD) | 33.33 | 50 |
| ADAS | road.seg (RS) | 33.33 | 66.67 |
| ADAS | driver.monitor (DM) | 25 | 100 |
| VR | hand.track (HT) | 22.22 | 30 |
| VR | eye.pipeline (ES/GE) | 16.67 | 25 |
| AR | speech.pipeline (KD/SR) | 333.33 | 250 |
| AR | semantic.seg (SS) | 100 | 100 |
| AR | object.det (OD) | 100 | 75 |
| AR | depth.est (DE) | 33.33 | 50 |
| AR | plane.det (PD) | 33.33 | 50 |

For example, ADAS JSON timing fields are:

```json
{
  "period_ms": {"object.det": 33.33, "road.seg": 33.33, "driver.monitor": 25},
  "slo_ms": {"object.det": 50, "road.seg": 66.67, "driver.monitor": 100}
}
```

Use `--workload-adas-config`, `--workload-vr-config` and `--workload-ar-config`
to select different JSON files. `-o slo_1000ms` saves results under
`scripts/dac2027/.cache/slo_1000ms`; omitting `-o` selects the first unused
`profile_[index]` directory. By default, all three scenarios and seven schedulers
run with at most 32 worker processes.

For a duration `H` and period `P`, the runner emits **floor(H/P)** requests at
`0, P, ..., (floor(H/P)-1)*P`. Thus 100 ms with a 30 ms period emits three
requests at 0/30/60 ms, and a 50 ms period emits two at 0/50 ms. This is not
the count of every timestamp below `H`. A period longer than `H` emits none.
ES/GE and KD/SR remain one compiled workload each. Requests of the same kind
form an ordering chain and use the same Virtual partition.
GE follows ES and SR follows KD; neither is released independently. Their SLOs
cover the entire ES/GE or KD/SR pipeline, measured from its request arrival.
With the supplied configs, a 100 ms run emits no KD/SR requests because its
period is 333.33 ms; a 1000 ms run emits three at 0/333.33/666.66 ms.

Each deadline is fixed relative to its scheduled arrival. Waiting for another
request or for hardware does not extend it. At expiry, queued main kernels are
removed; active kernels finish only their currently issued Commands, including
each active ThreadGroup lane. Real RPC responses are drained before CCG/cache
release. Software-only prefetch barriers are released after execution paths
are truncated. A dropped intermediate request does not let its successor pass
an earlier request that is still draining. Failed requests do not prevent later
independent requests from running.

`H` limits request generation. Execution continues through all request deadlines
and required drain, with an idle observation tail through `H` if work ends early.
The manifest uses `request_contract=periodic_serial_deadline_abort`. Per-case
files include `workload_profile.csv`, `kernel_profile.csv`, `scheduler_profile.csv`,
`slo_summary.csv`. Root `slo_requests.csv` and
`slo_summary.csv` combine completed cases. Request records include status,
deadline, violation and termination cycles, and completed/aborted/skipped kernel
counts. An expired request that never started remains in the denominator.
Response statistics include successful requests only; aborted response fields
are empty. The summaries also report violation/success rates and drain latency.
`cohort_successes_per_second` includes successful requests drained after `H`;
`window_completions_per_second` counts only completions inside `[0,H)`.

SLO experiments do not attach CCG/NoC/DMA utilization hooks or collect resource
events. No `resources` directory, utilization summaries, time series or
`request_utilization.csv` are generated. `--save-timeseries` is ignored for
this runner. Metadata records `resource_measurement.enabled=false`; request,
kernel, scheduler and SLO statistics remain available. Single-shot
`run_profile.py` continues to collect utilization. The single-shot `visualize.py`
and `merge_profile.py` reject periodic bundles.

### SLO violation figures and automation

Draw task-level SLO figures from the saved root `slo_summary.csv` and
`slo_requests.csv`:

```bash
python scripts/dac2027/visualize_slo_violation.py -p slo_1000ms
# An existing directory path is also accepted.
python scripts/dac2027/visualize_slo_violation.py -p scripts/dac2027/.cache/slo_1000ms
```

The script saves five figures as PNG and PDF alongside the profile:

- `fig1_slack_and_deadline_miss_ratio`: grouped bars on a shared scenario-grouped
  axis, comparing **Sequential / Preemptive / Static / RESPAS**. The upper half
  shows the minimum per-request `(slo_ms - response_ms) / slo_ms`, assigning zero
  to SLO violations and dependency failures. The lower half shows
  `SLO_VIOLATED requests / all issued requests` as downward bars in each scheduler's
  color with thin diagonal hatching and red violation labels. Lower-half ticks
  show positive rate magnitudes. Horizontal multiline titles distinguish the two
  metrics. The x-axis line is at zero; task labels and centered scenario names
  appear below the bars. Vertical scenario separators stay inside the plot.
  Canvas size: **7 × 2.6 inches**.
- `fig2_ablation_throughput`: mean completed-request throughput in GOPS as grouped
  bars, comparing **Static / Spatial / Spatial+Resize / Spatial+Placement / RESPAS**.
  Each bar averages `task_GOPs * 1000 / response_ms` across completed requests.
  Operation counts are hardcoded from the current-code Roofline table in
  `.dev/dev_sh.md` (MAC = 2 operations); custom model sizes require updates to
  `TASK_GOPS` in the visualizer. Canvas size: **7 × 2 inches**.
- `fig3_ablation_response_time`: grouped speedup bars computed as Static's mean
  completed-request response time divided by each scheduler's mean response time.
  Static is 1×; higher values indicate faster responses. Missing baseline or
  completed responses show N/A. Scheduler order and colors match the throughput
  figure. All scenarios share one axis, with vertical boundary lines and scenario
  names beneath task labels. Legend spacing is reduced to fit within the canvas.
  Canvas size: **7 × 2 inches**.
- `fig4_speedup_comparison`: average completed-request response times in ms,
  comparing **Sequential / Preemptive / Static / RESPAS** as grouped bars.
  Each scenario has a separate axis; cohorts without completed responses show N/A.
  Canvas size: **7 × 2 inches**.
- `fig5_slack_analysis`: worst-case positive slack ratios using the same metric,
  scheduler order and shared scenario-grouped axis as fig1. Only the nonnegative
  slack axis is displayed, ranging from 0 to 1, without deadline-miss bars.
  Canvas size: **7 × 2 inches**.

All figures use 10 pt fonts. Static is the display name for `virtual`;
Spatial+Placement denotes `spatial_pressure`. Fig2 and fig4 use independent axes
per scenario; fig3 shares one axis across scenarios. Composite ES/GE and KD/SR
tasks are retained.

Only completed profiling cases are included. Missing or excluded cases are not
shown as zero. Empty request cohorts show N/A. A cohort with requests but no
successful completions has zero worst slack and its measured deadline miss rate;
its mean response time and throughput are N/A. Response time includes waiting.
Aborted requests have no completion response time and are excluded from the two
ablation means; RPC drain time is not substituted for completion latency.
The scenario-wide `__all__` summary is excluded from task plots.

Automate profiling followed by visualization with the supplied custom configs:

```bash
bash scripts/dac2027/autorun_slo_violation.sh
PROFILE_NAME=slo_500ms DURATION_MS=500 MAX_PARALLEL=4 \
  bash scripts/dac2027/autorun_slo_violation.sh
```

The defaults are `PROFILE_NAME=slo_1000ms`, `DURATION_MS=1000` and
`MAX_PARALLEL=32`. `PYTHON`, `ADAS_CONFIG`, `VR_CONFIG` and `AR_CONFIG` can also
be set as environment variables. Profiling failure stops automation before
visualization; choose a new profile name for each run.

### Explore AR hardware configurations

To launch all AR JSON configs under `configs/explore` in the background:

```bash
DURATION_MS=1000 MAX_PARALLEL=4 bash scripts/dac2027/autorun_slo_explore.sh
```

Each config runs Sequential, Preemptive, Virtual and RESPAS; ADAS and VR are
disabled. All configs launch concurrently, with `MAX_PARALLEL` limiting scheduler
processes **per config**. The launcher exits after recording the background PIDs.
Results go to `.cache/explore/<config stem>/`, logs to
`.cache/explore/<config stem>.log`, and PID/path records to
`.cache/explore/pid_table.csv`. `PYTHON` can select the Python executable.
Existing result directories or logs cause the launcher to stop before launching.

After profiling, combine the sweep into a single CSV:

```bash
python scripts/dac2027/run_explore.py -p scripts/dac2027/.cache/explore
```

The required `-p` / `--profile-dir` argument selects the parent of the per-config
profiles. The output is `<profile-dir>/exploration_result.csv`, with one row per
config/scheduler pair. `config_name` includes the `.json` extension;
`ccg_ops_per_seconds` is an integer in ops/s parsed with NeuroMTA's unit parser,
and `dma_ch_per_instance` is the channel count. Hardware values come from the
manifest's saved config, so later edits to the source JSON do not affect results.
Each task has `<workload_kind>_successes`, `_requests`, `_violations`,
`_dependency_failures`, `_slo_violation_rate`, `_mean_response_ms`,
`_p95_response_ms`, `_worst_response_ms`, `_positive_slack_geomean` and
`_positive_slack_mean` columns. Response-time statistics use
completed requests only, excluding aborted requests and RPC drain time; cohorts
without completions have blank response-time cells. `total_*` columns aggregate
the tasks; total latency statistics use the pooled `__all__` summary, including
its request-level p95 rather than an average of task percentiles.
Violation rates are `violations / requests`,
not `1 - success_rate`; dependency failures are separate. Zero-request rates are
blank. Unfinished or failed cases are skipped with a warning, while malformed
completed summaries raise an error.

Positive-slack statistics are computed from each profile's `slo_requests.csv`.
Each completed request contributes `max(0, 1 - response_ms / slo_ms)`, using its
own encoded SLO; SLO violations and dependency failures contribute zero.
`total_positive_slack_geomean` and `total_positive_slack_mean` are respectively
the geometric and arithmetic means over **all issued requests**, with equal
weight per request, rather than averages of task-level statistics. A single
zero makes the geometric mean zero; the arithmetic mean still includes every
failed request as zero in its numerator and in the request-count denominator.
No-request cohorts remain blank. Both means are also saved per task.
Request counts are checked against the summaries.

The script also writes `<profile-dir>/manifest.json` as the exploration inventory.
It records the CSV filename, columns, row count, latency units and population,
plus each config's saved settings, duration, workload kinds, source manifest and
summary paths, and scheduler case paths/statuses. Paths within the exploration
directory are relative. Each case's `summarized` flag identifies whether it has
a CSV row; the inventory is marked `partial` when any case is unfinished or failed.
The inventory also records request-log paths and the slack definition/population.
The per-config manifests remain unchanged.

Visualize the exploration summary with:

```bash
python scripts/dac2027/visualize_explore.py -p scripts/dac2027/.cache/explore
```

The script reads the exploration inventory and CSV and saves two versions in
the same directory, each as PNG and PDF, per DRAM channel count **per DMA engine**:

- `fig_gmean_exploration_dma_<channels>`: geometric mean positive slack ratio.
- `fig_mean_exploration_dma_<channels>`: arithmetic mean positive slack ratio.

Each image contains one combined graph.
The x-axis orders CCG performance from low to high (`G`/`T` denote GOPS/TOPS).
Grouped translucent bars show `sum(violations) / sum(requests)` across all tasks
on the left axis (0–1); task rates are not averaged. A cohort with no requests
has no violation-ratio bar. Matching scheduler-colored dashed lines show
`total_positive_slack_geomean` or `total_positive_slack_mean` on the right axis
(0–1), weighting each request equally across all tasks. Both versions use the
same violation-ratio bars. A cohort with no requests has no slack point.
Dependency failures contribute zero slack but are not counted as SLO violations.
The visualizer reads only the exploration manifest and summary CSV; rerun
`run_explore.py` first if the CSV lacks the request-level slack columns.
Static is the display name for Virtual.

### Merge SLO violation profiles

Select a source profile independently for each scenario, using directory paths
or names under `scripts/dac2027/.cache`:

```bash
python scripts/dac2027/merge_slo_violation.py \
  --adas slo_adas --vr /path/to/slo_vr --ar slo_ar -o slo_merged
python scripts/dac2027/visualize_slo_violation.py -p slo_merged
```

At least one scenario is required. `--adas-profile`, `--vr-profile` and
`--ar-profile` are aliases. Output naming matches the profile runners: `-o NAME`
creates `.cache/NAME`, or the first unused `profile_[index]` is chosen. Existing
outputs are not overwritten and sources are never modified.

The merger copies each selected scenario tree and rebuilds root
`slo_requests.csv`, root `slo_summary.csv` and case-level `slo_summary.csv` from
the copied `workload_profile.csv` files. It does not concatenate source root
summaries or require utilization files. Existing resource files in older
profiles are copied with the scenario tree without recomputing utilization.

The manifest preserves config snapshots, scheduler settings, request traces,
source paths and per-scenario `duration_ms` in `scenario_settings`. Different
durations across scenarios are supported: throughput statistics use each
scenario's own duration, and root `duration_ms` is `null` when durations differ.
Failed or incomplete cases remain recorded; only completed cases enter the
aggregates, and the merged status is `partial` if any selected case is incomplete.
Each selected scenario must have at least one completed case. Empty request
cohorts remain valid. Merged profiles can be merged again. Validation or copy
failure removes only the newly allocated output directory.

## Merge saved profiles

Select the source profile separately for each scenario. A source can be an
existing directory path or a name below `scripts/dac2027/.cache`:

```bash
python scripts/dac2027/merge_profile.py \
  --adas profile_10 \
  --vr /path/to/vr_results \
  --ar profile_9 \
  -o merged_results
python scripts/dac2027/visualize.py -p merged_results
```

At least one scenario is required; omitted scenarios are excluded. The aliases
`--adas-profile`, `--vr-profile` and `--ar-profile` are also accepted. Output naming
matches `run_profile.py`: `-o NAME` creates `.cache/NAME`, and omitting it reserves
the first unused `profile_[index]`. Existing outputs are never overwritten.

The merger copies each selected scenario tree, including case metadata, kernel
and scheduler CSVs, logs, resource summaries and available time series. It
regenerates `response_times.csv`, `request_utilization.csv` and `summary.csv`
from the copied completed cases. Source root CSVs and figures are not copied.

The new manifest preserves scenario config snapshots, source case records and
source paths in `merge_sources`. Its `scenario_settings` records each source's
scheduler selection, variants, policy identifiers and settings independently.
Different hardware, resize thresholds, locality weights or scheduler subsets
across scenarios remain supported. Saved settings are preserved without
reinterpreting results using current defaults. A merged profile can itself be
used as a source for another merge.

Incomplete case statuses are retained, and the merged status is `partial` if
any selected case is incomplete. Each selected scenario must have at least one
completed case. Only completed cases contribute to summaries and visualization.
Selected profiles and task resource files are validated before copying, and
copy/validation failure removes the newly allocated output directory.

## Single-shot scenarios

Each compiled workload is submitted exactly once at **cycle zero**. Actual
execution may start later due to scheduling. Model dimensions and input batches
are independent of request counts: ADAS OD still processes a batch of four
images in one request.

| Scenario | Compiled workloads / figure labels | Requests | Default Virtual ratio |
| --- | --- | ---: | --- |
| ADAS | object.det (OD), road.seg (RS), driver.monitor (DM) | 3 | 1:2:1 |
| VR | hand.track (HT), eye.pipeline (ES/GE) | 2 | 1:1 |
| AR | speech.pipeline (KD/SR), semantic.seg (SS), object.det (OD), depth.est (DE), plane.det (PD) | 5 | 1:1:2:2:2 |

ES and GE compile in one context and execute in that order. KD and SR also
compile in one context: keyword detection and its output store complete before
speech recognition executes. Each composite uses **one Virtual instance** and
has one end-to-end response value. KD logits are not copied into the speech
feature tensor. Emformer starts cold and reuses state between the four segments
inside its 128-token request. There are no periodic requests, stream cycles or
cross-request state dependencies.

ADAS uses YOLOX-Tiny, Fast-SCNN and MobileNetV3Large. VR uses HandShapePose,
RITNet and FBNetC. AR uses KeyRes8Narrow, Emformer EM-24L, HRViT-b1 with the
SegFormer-style head, YOLOX-Tiny, MiDaS v2.1 Small and PlaneNet's neural core.
Input/output shapes and model boundaries are saved in each scenario's metadata.
Host preprocessing, YOLOX NMS, speech text decoding, PlaneNet CRF and final
geometry processing remain outside the NPU graph.

ADAS OD batches four 416×416 images with YOLOX-Tiny depth 0.33 and width 0.375.
Its single output has shape `(4,3549,15)` for ten classes, including box decoding
and score sigmoid before NMS. DM uses MobileNetV3-Large width 1.0 with a 224×224
input and four output classes. These dimensions remain configurable in ADAS JSON.

Fast-SCNN uses bilinear interpolation with `align_corners=True` for spatial
resizing. RS's final interpolation writes directly into its DRAM output tensor;
the graph includes sampling and the final write, without a subsequent DRAM-to-DRAM
copy of the expanded logits.

## Seven scheduler configurations

| ID | Label | Runtime | Resize | NoC pressure weight |
| --- | --- | --- | --- | ---: |
| sequential | Sequential | sequential | — | — |
| preemptive | Preemptive | preemptive | — | — |
| virtual | Virtual | virtual | — | — |
| spatial | Spatial | spatial | off | 0 |
| spatial_resizing | Spatial + Resize | spatial | on | 0 |
| spatial_pressure | Spatial + Pressure | spatial | off | 1 |
| respas | RESPAS | spatial | on | 1 |

Sequential keeps a workload active through completion. Preemptive switches at
kernel boundaries. Virtual uses config-defined spatial partitions with shared
DMA. Spatial keeps its existing kernel scheduling algorithm. The common
registry is `common/registry.py`.

### Shared prefetch cache policy

Prefetch stage membership is computed from GroupMetadata without expanding
Commands. After each stage is fixed, selected tiles are ordered by size, root
allocation and logical tile index, then placed round-robin across cache owners.
Single-use tiles remain direct DRAM reads.

Use `--prefetch-cache-reserve-ratio` to protect a fraction of each CCG's cache
remaining after LD/ST allocation from tensor placement. The same value applies
to all seven scheduler variants, including Virtual within each partition.
For example:

```bash
python scripts/dac2027/run_profile.py -o prefetch_reserve_025 \
  --prefetch-cache-reserve-ratio 0.25
```

The default is `0.25`; accepted values are `[0, 1]`. Set `0` to disable protected capacity.
The floor applies to warmup and kernel-time tensor allocations, including
domain-wide interleaving, and accounts for already reserved prefetch buffers.
It does not move existing tensors or cap prefetch size: materialization may use
all remaining free cache. A larger ratio may move more tensors to DRAM, so
compare `0`, `0.125` and `0.25` before choosing an experimental setting.
The ratio is saved in manifest settings and case metadata, alongside
`prefetch_packing_policy=stable_source_order_round_robin` in case metadata.

By default the runner profiles **3 scenarios × 7 schedulers = 21 simulations**.
These produce **70 workload responses**, with scenario-qualified identifiers.
RESPAS runs once per scenario and supplies the same results to both figures.

All compilers select a preferred mesh from positive integer row/column sizes;
there is no power-of-two restriction. With resizing enabled, Spatial uses
`resize_threshold=0.1` by default, retaining at least
`ceil(0.1 * preferred_area)` CCGs. With resizing disabled, compiler area is
preserved even when free space is insufficient; only equal-area reshaping is
allowed. A blocked kernel waits or permits admission bypass. Mesh search checks all integer
rectangles within compiled bounds in descending area order, stops at the floor,
and skips ordinary ready kernels that cannot fit so later ready work can run.
Running meshes remain fixed. Quotas are rounded to nearest, with exact halves
rounded up, before selecting a representable area. The sum can exceed capacity
after applying floors or rounding; actual placement still requires free CCGs.
The starting area can exceed its raw quota due to rounding or the minimum
permitted rectangle. For a 4×4 mesh with a quota/floor of eight, both
2×4 and 4×2 are candidates. Set `--spatial-resize-threshold` (alias
`--resize-threshold`) to change this floor for `spatial_resizing` and `respas`.
The value must be finite and in `(0, 1]`; `1.0` prohibits automatic shrinking.
`spatial` and `spatial_pressure` ignore the threshold and never shrink.

Manifest and case metadata identify the compiler mesh policy
(`integer_dimensions`), Spatial resizing (`bounded_area_shapes_strict_disable`), admission
(`aging_guarded_bypass`) and threshold.
Scheduler/kernel CSVs include small resize diagnostics. Existing bundles without
these fields retain their recorded meaning; visualization does not infer a new
threshold for them or combine cases from different policies.

### Ready admission

Spatial retains each skipped kernel's first ready timestamp and submission order.
A kernel beyond its wait limit can become the protected anchor. If it cannot fit,
new admissions in intersecting domains stop while existing kernels finish;
disjoint domains may continue. The default `starvation_cycles=200000` is about
0.381 ms at 524,288,000 Hz. This resource-drain rule does not guarantee an SLO.

Bypass does not change sizing: candidates start at the compiler-weighted quota,
with the same threshold and whole-domain capacity rules. There is no full-area
attempt above the quota-based start, and skipped demand stays in the denominator
for that invocation. No remaining capacity is redistributed during admission.
Admission metadata distinguishes these runs from saved prefix-policy profiles.
Older bundles remain readable, including recorded full-area-first experiments;
manifest/case policy mismatches are rejected.

### Input-bank locality

`--spatial-locality-weight` defaults to **1**, enabling input-bank locality
only for **Spatial + Pressure** and **RESPAS**. **Spatial** and
**Spatial + Resize** always use locality weight **0**, regardless of this option.
Set it to **0** for NoC-only placement in the two pressure-enabled variants.
A positive value combines normalized NoC pressure with
logical-input-byte-weighted distance to input storage banks.
Both terms use physical NoC coordinates and one composite 2D prefix sum. Mesh
area always takes priority over either cost. Spatial and Spatial + Resize use
zero for both placement weights. The seven scheduler names and
figure comparisons stay the same; locality settings are recorded in each bundle.

```bash
python scripts/dac2027/run_profile.py -o locality_off --spatial-locality-weight 0
python scripts/dac2027/run_profile.py -o locality_on --spatial-locality-weight 1
```

Compare matching schedulers across these bundles with identical workload and
hardware configs. Metadata records `noc_bank_distance_pressure_variants`, source
weighting and normalization. Saved `noc_bank_distance` bundles retain their
recorded locality weights for all four Spatial variants.
Older bundles without locality settings remain readable as the
recorded NoC-only policy. Visualization rejects inconsistent per-case settings.

## Profiling options

```bash
python scripts/dac2027/run_profile.py -o profiled_results
python scripts/dac2027/run_profile.py --disable-scenario adas, ar
python scripts/dac2027/run_profile.py --disable-scheduler sequential virtual
python scripts/dac2027/run_profile.py --max-parallel 8
python scripts/dac2027/run_profile.py --no-parallel
python scripts/dac2027/run_profile.py --no-process-limit
python scripts/dac2027/run_profile.py -o threshold_075 --spatial-resize-threshold 0.75
python scripts/dac2027/run_profile.py \
  --workload-adas-config /tmp/adas.json \
  --workload-vr-config /tmp/vr.json \
  --workload-ar-config /tmp/ar.json
```

- `-o/--output-dir` is a **directory name**, resolved under
  `scripts/dac2027/.cache` regardless of the working directory. Absolute paths,
  separators and `..` are rejected. Existing directories are preserved and cause
  an error. Omit it to reserve the first unused `profile_[index]` atomically.
- Disable options accept comma/space separators, repeated flags and case
  insensitive names. Disabling every scenario or scheduler is an error.
- Concurrent process limit defaults to **32**, so all 21 default cases may run
  concurrently. `--max-parallel N`, `--no-parallel` (one at a time), and
  `--no-process-limit` (all selected cases) are mutually exclusive. Each case
  uses a fresh spawned process and independent device/runtime/state.
- Config paths default to `configs/default_<scenario>_config.json`. Excluded
  scenario configs are not loaded. `--workload-config PATH` is accepted only
  when exactly one scenario is enabled, without a duplicate dedicated path.
- `--save-timeseries`, `--window-cycles`, `--starvation-cycles` and
  `--candidate-window` retain their profiling/policy meanings.

Config JSON contains model settings, `device_config`, `icnt_flit_size`,
`icnt_channel_speedup`, `icnt_injection_speedup`, `icnt_egress_speedup`,
`ccg_ops_per_seconds`, `dma_ch_per_instance`, and `domain_size_ratio`. Hardware
rates accept the same numeric/unit strings as the device helpers. Configs may
have different hardware across scenarios; every scheduler within a scenario
uses the same frozen settings snapshot. Model/hardware defaults are preserved
in the shipped JSON files. Period/count/offset/stream fields are rejected.

The three NoC speedups are positive integers, defaulting to `1` when omitted.
They set the lightweight simulator's link, injection-port and receiving-port
throughput in flits/cycle independently. They do not change the flit size or
router/link latency. For a balanced fourfold bandwidth increase, set all three
to `4` in the scenario config:

```json
{
  "icnt_channel_speedup": 4,
  "icnt_injection_speedup": 4,
  "icnt_egress_speedup": 4
}
```

Manifest config snapshots, case hardware metadata and resource profiler configs
record these settings. All schedulers in one scenario use the same speedups.
These fields configure the lightweight simulator; they do not adjust BookSim2.

Virtual ratios must have a power-of-two sum and produce valid rectangular
partitions. ADAS and VR ratios follow workload order. AR uses partition IDs
A–E and its `virtual_partitions` mapping; by default A=KD/SR, B=SS, C=OD,
D=DE, E=PD. MEDIUM's 64 CCGs give AR domains 8/8/16/16/16. The SMALL preset
has 12 CCGs and cannot host the default AR eight-leaf split.

`slo_ms` is an optional per-workload budget (`null` disables SLO profiling).
It is not an arrival period and is not needed to draw response figures.

## Saved results

```text
.cache/profile_0/
  manifest.json
  response_times.csv
  summary.csv
  request_utilization.csv
  adas/sequential/{run.log,metadata.json,workload_profile.csv,...}
  adas/preemptive/...
  ...
  vr/...
  ar/...
```

Each case saves kernel/workload/scheduler profiles and full-run/per-request
CCG/NoC/DMA resources. Root CSVs include `scenario` and `scheduler`; resource
paths are relative to the bundle root. Utilization windows measure whole-device
activity between each request's actual start and completion, including concurrent
requests. They are not per-request resource attribution.

The parent-owned manifest records the schema, zero-arrival contract, config
snapshots, task/domain identities, selected cases and their states/PIDs/timings.
Failure propagates to the command, leaves completed profiles intact and records
incomplete cases. Partial completed results can be visualized. No existing
profile bundle is overwritten or silently combined with another trace format.

## Figures

```bash
python scripts/dac2027/visualize.py -p scripts/dac2027/.cache/profile_0
```

- `-p` uses the supplied directory if it exists; otherwise it looks for its
  basename under `scripts/dac2027/.cache`. For example, `-p profile_0` selects
  the cached profile. If neither directory exists, it raises `FileNotFoundError`.

- `fig_1_response_time.{png,pdf}` compares Sequential/Preemptive/Virtual/RESPAS.
- `fig_2_ablation_study.{png,pdf}` compares Spatial/Spatial + Resize/
  Spatial + Pressure/RESPAS as speedup relative to Spatial.
- `ccg_utilization.{png,pdf}` shows per-CCG utilization distributions for each
  task and available scheduler, including idle cores.
- `noc_utilization.{png,pdf}` shows per-link bandwidth utilization distributions,
  normalized by each link's own peak bandwidth, including unused links.
- `dma_utilization.{png,pdf}` shows one panel per task, with scheduler-grouped
  bars for every DMA engine/channel (`D0/C0` means engine 0, channel 0).
  Each bar is combined read/write average bandwidth divided by that channel's
  peak bandwidth.

The comparison figures have panels for available scenarios and grouped bars for the
3/2/5 workloads in each panel. Response is measured from arrival, including
scheduling waits. Only individual tasks are shown; there is no `Total` category.
A single request supplies each bar; there is no mean/worst overlay or CDF.
Figure 1 reports response times in milliseconds. Figure 2 reports
`Spatial response time / scheduler response time` for each task; Spatial is
always **1×**, and values above 1 indicate improvement.
A dashed line marks 1×. Scenarios without a completed Spatial baseline are
omitted from Figure 2; if none have a baseline, that figure is skipped.
Comparison figures have **no titles**, retain scenario labels/legend and use independent Y
scales with visible tick labels in every panel. Only ADAS has a Y-axis title.
Comparison figures use a fixed **7 × 2 inch** canvas and **10 pt** fonts.
PNGs use 300 dpi (2100 × 600 pixels); PDFs are vector output with the same
physical size. Both formats have zero added outer padding and are saved in the
profile bundle.

Resource figures also omit titles and outer padding. Their inputs are the
per-task execution windows listed in each case's `request_utilization.csv`,
not full-run averages. Concurrent tasks' device activity is included. Box plots
show quartiles, the median, a mean marker and minimum/maximum whiskers over
physical resources. Resource summaries and their configuration must match the
task's start/completion interval.

Excluded/missing cases are absent, not zero-valued bars. A comparison with no
completed cases is skipped. Corrupt completed profiles, duplicate/missing
workloads, inconsistent configs/hardware, wrong Spatial flags and incorrect
response intervals cause an error before drawing. Validation is scoped to
hardware consistency within each scenario.

## Verification and optional diagnostics

```bash
PYTHONPATH=tests/compiler_lib_tests:srcs python -m unittest \
  tests.unit_tests.test_dac2027_experiments tests.unit_tests.test_dac2027_ar_workload -v
```

The matrix smoke test uses cheap graphs in real spawned simulations to verify
21 cases, 70 responses and both figures. Separate tests compile the real eye
pipeline and run real KD with a small Emformer in one workload. These tests do
not replace the full-size model performance experiment.

`analyze_vr_tasks.py PROFILE_DIR` (or `vr_task_results.py -p PROFILE_DIR`) is an
optional kernel-timeline CSV diagnostic. It compiles RITNet once to identify
its boundary and does not run new simulations or alter the two paper figures.
