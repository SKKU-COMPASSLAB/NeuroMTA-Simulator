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

ADAS uses YOLOX-Nano, Fast-SCNN and MobileNetV3Small. VR uses HandShapePose,
RITNet and FBNetC. AR uses KeyRes8Narrow, Emformer EM-24L, HRViT-b1 with the
SegFormer-style head, YOLOX-Tiny, MiDaS v2.1 Small and PlaneNet's neural core.
Input/output shapes and model boundaries are saved in each scenario's metadata.
Host preprocessing, YOLOX NMS, speech text decoding, PlaneNet CRF and final
geometry processing remain outside the NPU graph.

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
3/2/5 workloads plus a `Total` category in each panel. Response is measured from
arrival, including scheduling waits. `Total` is scenario makespan, equal to the
maximum response because every request arrives at zero; it is not their sum.
A single request supplies each bar; there is no mean/worst overlay or CDF.
Figure 1 reports response times in milliseconds. Figure 2 reports
`Spatial response time / scheduler response time` for each task; Spatial is
always **1×**, and values above 1 indicate improvement. Its `Total` speedup is
`Spatial makespan / scheduler makespan`, not an average of task speedups.
A dashed line marks 1×. Scenarios without a completed Spatial baseline are
omitted from Figure 2; if none have a baseline, that figure is skipped.
Comparison figures have **no titles**, retain scenario labels/legend and use independent Y
scales with visible tick labels in every panel. Only ADAS has a Y-axis title.
Comparison figures use a fixed **7 × 2.4 inch** canvas and **10 pt** fonts.
PNGs use 300 dpi (2100 × 720 pixels); PDFs are vector output with the same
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
