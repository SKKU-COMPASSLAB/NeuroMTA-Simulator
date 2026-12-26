# E5_2: Compiler Mesh Sizes under `efficiency_knee`

The current `efficiency_knee` policy does **not** classify kernels by compute or memory intensity. It halves a logical tile-count budget before choosing a power-of-two CCG count. Compiling the actual E5_2 models confirms that most data-movement, elementwise, and depthwise kernels still reserve all eight CCGs.

## Method and reproducibility

Both `largest_useful` and `efficiency_knee` were tested with Spatial V4, fusion enabled, the E5_2 `small` device with eight CCGs at 0.05 TOPS each, bfloat16, and the original `(32, 32)` default tiling. The existing `submit_workloads()` builds the unchanged YOLOX-Nano camera detector, Fast-SCNN lane segmenter, and MobileNetV3-Small driver monitor. The test compiles the first four-camera burst and one lane and driver request under each policy; all four camera streams were checked to have identical static mappings. Each model therefore needs only one representative kernel table.

This is a **compiler allocation inspection**, without accelerator execution. The reported mesh is the compiler's preferred shape; the CSV also lists its legal equal-area reshapes. Physical anchors and the eventual runtime shape are not selected here. All 309 representative post-fusion descriptors were compared across policies. The `largest_useful` results also match the type, tensor shapes, invocation counts, and core counts of all 40,050 measured kernel invocations in the current E5_2 Spatial cache.

```bash
PYTHONPATH=srcs:scripts /data/su8939_v2/anaconda3/envs/neuromta/bin/python \
  -m e5_2_cnn_driven_fsd.inspect_spatial_sizing --ccg-tops 0.05 \
  --output-dir docs/scheduler/v4/results/e5_2_sizing
```

- [Per-kernel comparison: all 309 kernels](results/e5_2_sizing/kernels.csv)
- [Counts by model, operation, policy, and CCG count](results/e5_2_sizing/summary.csv)
- [Reproduction script](../../../scripts/e5_2_cnn_driven_fsd/inspect_spatial_sizing.py)

## What the policy computes

Let `U` be the product of the two dimensions returned by `_work_grid()`. Conv2d and Elementwise use the output tensor's tile grid. MemCopy uses the copy payload's tile grid, with special handling for gather. Pooling belongs to the Conv2d implementation and is also sized from output tiles.

```text
largest_useful: limit = U
efficiency_knee: limit = max(1, ceil(U / 2))
CCG count = largest supported power-of-two area <= limit
```

On the E5_2 device, the knee policy selects:

| Work units `U` | Selected CCGs |
| --- | ---: |
| 1–2 | 1 |
| 3–6 | 2 |
| 7–14 | 4 |
| 15 or more | 8 |

Operation count, arithmetic intensity, measured speedup, NoC traffic, and DMA traffic are absent from this **area selection**. Kernel-specific dataflow and replication costs subsequently rank equal-area shapes, which cannot change the selected CCG count. Thus the name denotes a preliminary tile-count proxy, rather than a measured parallel-efficiency knee.

## Allocation results

Counts below are per single model execution, after fusion.

| Model / workload class | Kernels | Largest: 1 / 2 / 4 / 8 CCGs | Knee: 1 / 2 / 4 / 8 CCGs | Kernels reduced |
| --- | ---: | --- | --- | ---: |
| YOLOX-Nano / `camera.det` | 156 | 0 / 0 / 0 / 156 | 0 / 0 / 6 / 150 | 6 |
| Fast-SCNN / `lane.seg` | 60 | 1 / 2 / 2 / 55 | 2 / 3 / 2 / 53 | 5 |
| MobileNetV3-Small / `driver.monitor` | 93 | 7 / 6 / 6 / 74 | 10 / 9 / 6 / 68 | 15 |

Weighting these static results by the existing measured request counts (180 camera, 60 lane, and 90 driver) would reduce eight-CCG invocations from **38,040/40,050 (95.0%)** to **36,300/40,050 (90.6%)**. These are compiled allocation counts, not a new simulated performance result.

The memory-oriented kernel families remain particularly large:

| Model | Operation | Knee allocation |
| --- | --- | --- |
| Camera | MemCopy | 37 kernels at 8 CCGs; 3 at 4 |
| Camera | Depthwise Conv2d | All 30 at 8 CCGs |
| Lane | MemCopy | All 11 at 8 CCGs |
| Lane | Depthwise Conv2d | All 14 at 8 CCGs |
| Driver | Elementwise | All 28 at 8 CCGs |
| Driver | Depthwise Conv2d | All 11 at 8 CCGs |

For example, camera `kernel.0` is a MemCopy with 5,408 sizing units and stays `4x2`. Camera `kernel.1` is a standard convolution with 1,456 units and also stays `4x2`. Camera `kernel.2` is a depthwise convolution with 416 units and likewise stays `4x2`. Driver `kernel.66` is an elementwise operation with 63 units and stays `4x2`. Their different resource demands have no influence on the CCG area calculation.

For context, the CSV includes useful MAC counts and a scalar-operation/tensor-byte ratio. For those three computational examples, camera `kernel.1`, camera `kernel.2`, and driver `kernel.66`, the ratios are approximately **63.23, 2.49, and 0.247 operations/byte**, yet all receive eight CCGs. The diagnostic counts one MAC as two operations, excludes padded arithmetic, includes configured fused work, and counts each input/output descriptor once at its logical size. It is **not measured NoC/DRAM traffic or proof of the actual execution bottleneck**; cache reuse, replication, views, and synchronization can change the observed behavior.

## Every reduced kernel

`kernel.N` refers to the compiled kernel ID within the corresponding model. Shapes are preferred compiler meshes; the full CSV records all permitted equal-area alternatives.

| Workload | Kernel | Operation | Work units | Largest mesh | Knee mesh |
| --- | --- | --- | ---: | --- | --- |
| Camera | 150 | Conv2d | 13 | 4x2 | 4x1 |
| Camera | 151 | Conv2d | 13 | 4x2 | 4x1 |
| Camera | 152 | Conv2d | 13 | 4x2 | 4x1 |
| Camera | 153 | MemCopy | 13 | 4x2 | 4x1 |
| Camera | 154 | MemCopy | 13 | 4x2 | 4x1 |
| Camera | 155 | MemCopy | 13 | 4x2 | 4x1 |
| Lane | 32 | Average pool | 4 | 2x2 | 1x2 |
| Lane | 35 | Average pool | 8 | 4x2 | 2x2 |
| Lane | 36 | Conv2d | 2 | 2x1 | 1x1 |
| Lane | 38 | Average pool | 12 | 4x2 | 2x2 |
| Lane | 42 | Conv2d | 6 | 4x1 | 2x1 |
| Driver | 27 | Average pool | 8 | 4x2 | 2x2 |
| Driver | 28 | Conv2d | 2 | 1x2 | 1x1 |
| Driver | 29 | Conv2d | 8 | 4x2 | 2x2 |
| Driver | 36 | Average pool | 8 | 4x2 | 2x2 |
| Driver | 37 | Conv2d | 2 | 1x2 | 1x1 |
| Driver | 38 | Conv2d | 8 | 4x2 | 2x2 |
| Driver | 45 | Average pool | 4 | 2x2 | 1x2 |
| Driver | 47 | Conv2d | 4 | 2x2 | 1x2 |
| Driver | 54 | Average pool | 5 | 2x2 | 1x2 |
| Driver | 55 | Conv2d | 2 | 1x2 | 1x1 |
| Driver | 56 | Conv2d | 5 | 2x2 | 1x2 |
| Driver | 63 | Average pool | 9 | 4x2 | 2x2 |
| Driver | 65 | Conv2d | 9 | 4x2 | 2x2 |
| Driver | 73 | Conv2d | 5 | 2x2 | 1x2 |
| Driver | 82 | Conv2d | 5 | 2x2 | 1x2 |

The six reduced camera kernels are the final six kernels in its 156-kernel sequence. Its first 150 kernels still occupy the full device, so the policy creates no core-sharing opportunity during that prefix. The lane reductions affect small pooled outputs, and most driver reductions occur in the squeeze-and-excitation path. The policy therefore follows output granularity rather than compute/memory complementarity. Selecting it alone does not provide the intended smaller allocations for memory-intensive work; a resource-sensitive sizing rule or offline measurements would be needed to establish such a relationship.
