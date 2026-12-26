# Hardware-Aware Arithmetic-Intensity Sizing

Spatial V4 supports `SpatialCompiler(sizing_policy="arithmetic_intensity")` alongside `largest_useful` and `efficiency_knee`. The new policy chooses a fixed compile-time CCG count from kernel arithmetic intensity and hardware peak capacities. It does not estimate execution completion times.

## Rule and API

`select_kernel_mapping()` accepts these additional keyword arguments:

- `ccg_tile_mesh`: available physical CCG rectangle within the compilation target. SpatialCompiler supplies the known domain mesh, or the manually placed mesh when present.
- `ccg_ops_per_seconds`: **per-CCG** peak scalar operations per second.
- `dma_bw`: **aggregate** peak DMA bandwidth in **bytes/second** across all DMA tiles, assuming tensor interleaving. It is not per-channel bandwidth and is not bytes/cycle.

The compiler reads operations/second from `device.ccg_context.config.ops_per_seconds`. It converts the already aggregated `device.mem_context.peak_bandwidth_per_cycle` to bytes/second using the memory processor clock, without multiplying by the number of DMA tiles again. Restricting the CCG mesh does not reduce this supplied DMA capacity: the requested sizing model assumes access to all DMA tiles.

Hardware arguments are supplied by the shared `MeshDeviceCompiler` path for Sequential, Preemptive, Virtual, and Spatial. `SpatialCompiler()` inherits the default policy configured in `select_kernel_mapping()`; an explicit `SpatialCompiler(sizing_policy=...)` overrides it. This also permits choosing AI as the shared default without leaving baseline compilers with missing compute-rate/bandwidth arguments.

The compute API uses raw scalar ops/sec throughout: `ComputeTileConfig.ops_per_seconds`,
`MeshAcceleratorConfig.ccg_ops_per_seconds`, and `select_kernel_mapping(ccg_ops_per_seconds=...)`.
`parse_ops_str("1TOPS")` returns `1e12`, while `parse_ops_str("1GOPS")` returns `1e9`.
No additional `1e12` factor is applied by descriptors, pressure models, or roofline sizing.
Profiler JSON records this rate as `ccg.ops_per_seconds_per_ccg`. Legacy demo
`--ccg-tops` flags retain TOPS units and convert to raw ops/sec once at device creation.

```text
AI = useful_scalar_operations / logical_input_and_output_bytes
required_ccgs = AI * dma_bw / ccg_ops_per_seconds
```

Among supported power-of-two rectangle areas bounded by the available mesh and logical work parallelism, select the **smallest area at least as large as `required_ccgs`**. If no supported area reaches that value, select the largest useful area. For example, a requirement of 3 CCGs selects 4, while a requirement above 8 selects 8 on an eight-CCG device. A zero-work kernel such as MemCopy selects one CCG. An explicit manual placement continues to fix its area and shape.

`kernel_work_and_io()` supplies shared accounting for the compiler and inspection script. It supports Linear, Conv2d including grouped/depthwise convolution and pooling, Elementwise, Reduction, MemCopy, and SDPA including causal and grouped-query attention. One MAC is two scalar operations. Work includes configured fused operations and omits convolution padding. Each input/output operand contributes its logical tensor size once. This is an offline tensor-byte model: actual cache residency, routed NoC traffic, replication, synchronization, and bandwidth sharing between concurrent kernels can change execution behavior.

## E5_2 compile results

The primary test uses **0.5 TOPS/CCG**, matching the current default in `scripts/e5_2_cnn_driven_fsd/run.py`. The common `run_experiment()` and direct `run_spatial.run()` functions currently default to **0.05 TOPS/CCG**, so that configuration was also tested separately. The older cache metadata does not record TOPS and cannot identify its historical setting by itself. The previous two-policy inspection used 0.05 TOPS; its results were independent of throughput because those policies do not read hardware rates.

The initialized device reports 256 aggregate DMA bytes/cycle and a processor clock of 1,073,741,824 Hz, yielding **274,877,906,944 bytes/second**. This uses the existing frequency parser's configured value. At 0.5 TOPS/CCG, the full eight-CCG compute/DMA balance is approximately **14.55 scalar operations/byte**; at 0.05 TOPS/CCG it is approximately **1.455 operations/byte**.

The unchanged models, bfloat16 tiling, and fusion path were compiled under all three policies. Each table entry below counts kernels per single model execution at **1 / 2 / 4 / 8 CCGs**. The four camera streams were verified to have identical compiler mappings.

| Model | Kernels | Largest useful | Efficiency knee | Arithmetic intensity, 0.5 TOPS/CCG |
| --- | ---: | --- | --- | --- |
| YOLOX-Nano / Camera | 156 | 0 / 0 / 0 / 156 | 0 / 0 / 6 / 150 | **43 / 6 / 29 / 78** |
| Fast-SCNN / Lane | 60 | 1 / 2 / 2 / 55 | 2 / 3 / 2 / 53 | **16 / 6 / 11 / 27** |
| MobileNetV3-Small / Driver | 93 | 7 / 6 / 6 / 74 | 10 / 9 / 6 / 68 | **59 / 2 / 5 / 27** |

At 0.5 TOPS/CCG, the intended resource-dependent distinction is visible:

- All 40 camera MemCopy kernels and all 11 lane MemCopy kernels receive **one CCG**.
- All 28 driver Elementwise kernels and all 10 driver average-pooling kernels receive **one CCG**.
- Camera depthwise convolutions receive **2 CCGs for 6 kernels** and **4 CCGs for 24 kernels**.
- Lane depthwise convolutions receive **2 CCGs for 4 kernels** and **4 CCGs for 10 kernels**.
- Most standard camera convolutions retain **8 CCGs**: 76 of 83 kernels.

Examples show how the same sizing rule produces these differences:

| Workload / kernel | Operation | AI (ops/byte) | Required CCGs | Preferred mesh |
| --- | --- | ---: | ---: | --- |
| Camera / kernel.0 | MemCopy | 0 | 0 | 1x1 |
| Camera / kernel.1 | Standard Conv2d | 63.228 | 34.760 | 4x2 |
| Camera / kernel.2 | Depthwise Conv2d | 2.488 | 1.368 | 2x1 |
| Driver / kernel.66 | Elementwise | 0.247 | 0.136 | 1x1 |
| Lane / kernel.32 | Average pool | 0.500 | 0.275 | 1x1 |

At **0.05 TOPS/CCG**, arithmetic-intensity allocations are instead:

| Model | Kernels at 1 / 2 / 4 / 8 CCGs |
| --- | --- |
| Camera | 40 / 0 / 0 / 116 |
| Lane | 12 / 2 / 4 / 42 |
| Driver | 7 / 15 / 12 / 59 |

For example, the camera depthwise kernel above requires about 13.68 CCGs at 0.05 TOPS/CCG and therefore receives all eight. Low arithmetic intensity alone does not imply a small mesh when compute throughput is low relative to DMA bandwidth.

Weighting by the existing measured request counts (180 camera, 60 lane, 90 driver), eight-CCG allocations fall from **95.0%** under `largest_useful` to **45.2%** with the new policy at 0.5 TOPS/CCG, or **71.7%** at 0.05 TOPS/CCG. These are static allocation results, not new response-time measurements. A kernel that still reserves eight CCGs cannot overlap a one-CCG memory kernel on this device; achieving that pairing would require an additional allocation/admission trade-off.

## Artifacts and validation

- [Per-kernel results at 0.5 TOPS/CCG](results/e5_2_ai_sizing/kernels.csv)
- [Operation summaries at 0.5 TOPS/CCG](results/e5_2_ai_sizing/summary.csv)
- [Per-kernel results at 0.05 TOPS/CCG](results/e5_2_ai_sizing_005/kernels.csv)
- [Inspection script](../../../scripts/e5_2_cnn_driven_fsd/inspect_spatial_sizing.py)
- [Hardware-aware sizing and runtime tests](../../../tests/test_spatial_arithmetic_intensity_sizing.py)

The thirteen AI tests cover hardware units, aggregate bandwidth, AI and rate sensitivity, area rounding, useful-work/domain bounds, manual placement, invalid inputs, fused operands, all supported work-counting families, and actual joint dispatch of a four-CCG compute kernel with a one-CCG memory kernel. Shared-path regressions also force AI as the default, compile and execute work under all four runtimes, and check explicit policy overrides. All thirteen passed. The initial implementation also passed the 63 existing Spatial V4 tests with its original largest-useful baseline.

The shared-default regression reproduces the reported `ValueError: ccg_tops (TOPS per CCG) must be a positive finite number.` That error occurred when AI was chosen as the common default but only Spatial's compiler supplied hardware arguments. After centralizing those arguments, all four E5_2 compiler/runtime combinations successfully compiled the first six requests (777 kernels each), including Virtual's explicit compilation domains.

The complete 147-test suite also passed with legacy sizing expectations explicitly configured to `largest_useful`; AI-specific regression contexts selected AI independently. The current configured AI default was separately checked by the thirteen AI tests and the four E5_2 compilation checks above. The full four-second E5_2 simulation was not rerun for this compilation failure.

```bash
PYTHONPATH=srcs:scripts /data/su8939_v2/anaconda3/envs/neuromta/bin/python \
  -m e5_2_cnn_driven_fsd.inspect_spatial_sizing --ccg-tops 0.5 \
  --output-dir docs/scheduler/v4/results/e5_2_ai_sizing

PYTHONPATH=srcs:scripts /data/su8939_v2/anaconda3/envs/neuromta/bin/python \
  -m e5_2_cnn_driven_fsd.inspect_spatial_sizing --ccg-tops 0.05 \
  --output-dir docs/scheduler/v4/results/e5_2_ai_sizing_005
```
