# Compiler-weighted ready-kernel CCG resizing

Enable proportional sharing on the V4 scheduler:

```python
scheduler = SpatialScheduler(
    policy=MeshFRFCFSScheduler(),
    resize_for_ready_kernels=True,
)
runtime = SpatialRuntime(device, scheduler=scheduler)
```

The option defaults to `True`; disabling it preserves fixed-area V4 scheduling.
With the option enabled, the compiler-selected CCG count becomes an upper bound
for each dispatch. This explicitly extends the original fixed-count V4 contract.

At each scheduling event, combine the ordered ready prefix bounded by
`max_ready_kernels` with **all currently running kernels in the same scheduling
domain**. The ready-window limit does not truncate the running set. Let `T` be the
**total valid CCG count** of that domain and `C_i` the compiler-selected
`fixed_core_count` of each participating kernel, including manually placed ready kernels.
Neither running nor manual allocations are subtracted from `T`. Compiler
counts now determine **relative allocation weights and upper bounds**.

### Continuous targets

If the combined compiler demand fits, each target remains `C_i`. Otherwise,
the initial target is proportional to compiler demand:

\[
q_i = C_i\min\left(1,\frac{T}{\sum_{j\in\mathrm{Ready}\cup\mathrm{Running}} C_j}\right).
\]

Only ready kernels receive a new mesh. A running kernel contributes its
**original compiler count**, even if its actual mesh was previously downsized.
Using its actual allocation instead would understate its demand and allow new
kernels to grow as ready peers start executing. Running meshes remain fixed.
For example, with 12 domain CCGs, three running kernels and one ready kernel,
each with compiler count eight, the ready target is `12 * 8 / 32 = 3`, which
becomes two executable cores. It does not become eight just because it is the
only ready kernel.

Each kernel needs at least one core. When a target falls below one, fix it at
one, subtract these minima from the total budget, and recompute proportional
targets for the remaining kernels. Repeat until every remaining target is at
least one. This avoids letting the one-core minimum overrun the domain budget.
If running plus ready kernels outnumber cores, every target is one and placement admits
only a feasible ordered prefix. Targets use exact integer numerator/denominator
pairs so floating-point error cannot turn an exact legal area into a smaller one.
These targets are numerical shares: running kernels retain their actual meshes,
so the free ownership mask still decides whether a ready target can start.

### Conversion to executable meshes

For each flexible kernel, choose the **largest supported mesh area not exceeding
its target or compiler count**, using `_compiled_shape_choices()` to enforce
domain bounds, compile-target bounds, and executable mapping variants. Every
mesh dimension is currently a power of two. A 24-core target therefore becomes
16 cores; it does not authorize a `4x6` mesh. This change does not expand the
compiler or executor mapping contract to arbitrary integer dimensions.

The following examples have no running kernels unless explicitly noted:

| Total domain CCGs | Compiler counts | Continuous targets | Executable counts |
|---|---|---|---|
| 8 | 4, 8 | 8/3, 16/3 | 2, 4 |
| 8 | 1, 2 | 1, 2 | 1, 2 |
| 8 | 1, 1, 1, 1, 1, 1, 8 | 1, 1, 1, 1, 1, 1, 2 after minimum adjustment | 1, 1, 1, 1, 1, 1, 2 |
| 48 | 32, 32 | 24, 24 | 16, 16 |
| 64 | 64, 64, 64, 64 | 16, 16, 16, 16 | 16, 16, 16, 16 |

Thus larger compiler counts receive larger proportional targets. Quantization,
minimum allocations, or domain shape limits can make distinct targets map to
the same executable area. Rounding leftovers are not redistributed: enlarging
another kernel could distort the compiler's relative demand weights. When
compiler counts and feasible areas are powers of two and no minimum/shape cap
binds, rounding down retains the ratios through a common power-of-two scale.

Occupancy is checked only during placement. For a 64-CCG domain and four ready
kernels each compiled for 64 CCGs, each target is 16 CCGs even when only 16
or 15 cores are free. With a legal free 16-core rectangle, one can dispatch;
with fewer than 16 free cores, none can dispatch. Placement failure does not
trigger further shrinking to use the leftover free cores.

Targets are fixed for the duration of one search and recalculated at the next
real scheduling event, including workload arrivals and kernel completions. Running kernels retain
their meshes, and explicit manual placements retain their exact coordinates.
The scheduler saves each selected execution's original compiler count and
physical domain in `_kernel_resize_demands`. Only executions registered in the
active kernel ledger participate in the running set; unstarted provisional jobs
and DMA transfers surviving kernel completion are excluded. Completion removes
the saved demand. Reset and transaction rollback also clear/restore this state.
Direct low-level ledger registrations without saved compiler metadata use their
reserved core count as the available demand hint in the full device domain.
Manual kernels contribute their compiler counts to the proportional calculation
but retain their exact physical meshes, even if larger than the computed target;
physical prefix admission still prevents overlapping or over-capacity dispatch.
Kernels compiled for fewer CCGs do not grow. Rectangular placement, tensor memory, and executor
buffer constraints can still prevent a candidate from dispatching.

The scheduler uses temporary kernel metadata views to rank shapes at the new
area with the existing compiler dataflow preferences. It retains the original
compiled workload and mapping metadata. Candidate traffic, pressure, and tensor
placement are recomputed for the actual smaller mesh; commit and shared
materialization accept its existing shape-parametric executor family. This
permits a later dispatch to use a larger share without recompilation and keeps
transaction rollback independent of the resizing decision.

Focused validation is in `tests/test_spatial_v4_ready_resizing.py`, including
actual execution of all supported kernel families, unequal compiler-weighted
allocations in either ready order, downward mesh conversion, one-core minima,
running compiler weights, arrival-time resizing without changing active meshes,
domain isolation, completion cleanup, manual placements, compiler limits,
and failed-commit rollback. This feature enables concurrency experiments; it
does not guarantee lower response time because smaller meshes can increase
kernel service time or change tensor locality.

## Running-aware validation

A full E2 run with four simultaneous 416×416 YOLOXNano requests (636 kernels,
12 physical CCGs, arithmetic-intensity compiler sizing) compared the saved
ready-only Spatial result with the running-aware implementation. The rerun used
a separate output directory; the original experiment results were preserved.

| Metric | Ready-only Spatial | Running-aware Spatial | Saved Virtual baseline |
| --- | ---: | ---: | ---: |
| Mean response time (ms) | 2.815 | 2.477 | 2.754 |
| Worst response time (ms) | 2.842 | 2.540 | 2.754 |
| CCG compute utilization (%) | 25.72 | 28.77 | 26.53 |

Mean response time decreased by 12.0% and worst response time by 10.6% relative
to ready-only Spatial. Mean accumulated kernel execution time per request
increased from 1.980 to 2.406 ms as more kernels used smaller meshes, but mean
accumulated gaps between consecutive kernels fell from 0.835 to 0.071 ms.
This confirms the intended tradeoff in this scenario: smaller ready meshes
reduce waiting while other kernels remain active. These are simulated response
times, not scheduler CPU times; other workload mixes still require validation.
