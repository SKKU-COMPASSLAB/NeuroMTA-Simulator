"""Runtime and FRFCFS policy construction shared by experiment workers."""

from operator import index

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator
from neuromta.system.software.implementation._common import MeshFRFCFSScheduler
from neuromta.system.software.implementation.preemptive import PreemptiveCompiler, PreemptiveRuntime
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
from neuromta.system.software.implementation.spatial import (
    SpatialCompiler, SpatialRuntime, SpatialScheduler, SpatialPolicy, SpatialWeights,
)
from neuromta.system.software.implementation.virtual import VirtualCompiler, VirtualRuntime
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain
from neuromta.system.software.utils.runtime import MeshDeviceRuntime


SCHEDULERS = ("sequential", "preemptive", "virtual", "spatial")


def create_virtual_domains(device: MeshAccelerator, domain_size_ratio=(1, 1)):
    """Split into sum(ratios) equal leaves, then merge leaves into domains.

    Ratios must be positive integers with a power-of-two sum dividing the CCG
    count. Merging preserves physical rows/columns; an impossible rectangular
    packing raises ValueError instead of inventing adjacency between CCGs.
    Every domain shares every DMA tile, and IDs follow the input ratio order.
    """
    try:
        raw = tuple(domain_size_ratio)
        if not raw or any(isinstance(value, bool) for value in raw):
            raise TypeError
        ratios = tuple(index(value) for value in raw)
    except TypeError as error:
        raise ValueError("domain_size_ratio must be a nonempty array of positive integers.") from error
    total = sum(ratios)
    if any(value <= 0 for value in ratios) or total & (total - 1):
        raise ValueError("domain_size_ratio must contain positive integers with a power-of-two sum.")
    mesh = device.get_ccg_tile_mesh()
    if mesh.ndim != 2 or not mesh.size:
        raise ValueError("The CCG tile mesh must be a nonempty two-dimensional array.")
    if mesh.size % total:
        raise ValueError("The number of CCG tiles must be divisible by sum(domain_size_ratio).")

    # Preserve the previous square-oriented bisection and leaf traversal order.
    partitions = [(0, mesh.shape[0], 0, mesh.shape[1])]
    while len(partitions) < total:
        halves = []
        for y0, y1, x0, x1 in partitions:
            rows, columns = y1 - y0, x1 - x0
            candidates = []
            if rows % 2 == 0:
                candidates.append((max(rows // 2, columns) / min(rows // 2, columns), 0))
            if columns % 2 == 0:
                candidates.append((max(rows, columns // 2) / min(rows, columns // 2), 1))
            _, axis = min(candidates)
            if axis == 0:
                middle = (y0 + y1) // 2
                halves.extend(((y0, middle, x0, x1), (middle, y1, x0, x1)))
            else:
                middle = (x0 + x1) // 2
                halves.extend(((y0, y1, x0, middle), (y0, y1, middle, x1)))
        partitions = halves

    def bounds(parts):
        return (min(p[0] for p in parts), max(p[1] for p in parts),
                min(p[2] for p in parts), max(p[3] for p in parts))

    # Most experiment ratios are consecutive subtrees, so merging is immediate.
    merged, cursor = [], 0
    leaf_rows = partitions[0][1] - partitions[0][0]
    leaf_columns = partitions[0][3] - partitions[0][2]
    for ratio in ratios:
        rectangle = bounds(partitions[cursor:cursor + ratio])
        cursor += ratio
        y0, y1, x0, x1 = rectangle
        if (y1 - y0) * (x1 - x0) != ratio * leaf_rows * leaf_columns:
            break
        merged.append(rectangle)
    if len(merged) != len(ratios):
        merged = _pack_domain_rectangles(mesh.shape, partitions, ratios, leaf_rows, leaf_columns)

    dma_ids = tuple(device.global_context.config.dma_tile_ids)
    return tuple(MeshSchedulingDomain(f"virtual.{i}", mesh[y0:y1, x0:x1], dma_ids)
                 for i, (y0, y1, x0, x1) in enumerate(merged))


def _pack_domain_rectangles(shape, partitions, ratios, leaf_rows, leaf_columns):
    """Reorder equal leaves when consecutive groups do not form rectangles."""
    from functools import lru_cache

    rows, columns = shape[0] // leaf_rows, shape[1] // leaf_columns
    leaf_index = {(y0 // leaf_rows, x0 // leaf_columns): i
                  for i, (y0, _, x0, _) in enumerate(partitions)}
    choices = {}
    for ratio in set(ratios):
        options = []
        for height in range(1, rows + 1):
            if ratio % height:
                continue
            width = ratio // height
            for y in range(rows - height + 1):
                for x in range(columns - width + 1):
                    indices = [leaf_index[r, c] for r in range(y, y + height)
                               for c in range(x, x + width)]
                    mask = sum(1 << i for i in indices)
                    physical = height * leaf_rows, width * leaf_columns
                    aspect = max(physical) / min(physical)
                    rectangle = (y * leaf_rows, (y + height) * leaf_rows,
                                 x * leaf_columns, (x + width) * leaf_columns)
                    options.append((min(indices), aspect, mask, rectangle))
        choices[ratio] = sorted(options)
    # Place large domains first, but restore the caller's domain order on return.
    order = sorted(range(len(ratios)), key=lambda i: (-ratios[i], i))

    @lru_cache(None)
    def pack(depth, available):
        if depth == len(order):
            return ()
        for _, _, mask, rectangle in choices[ratios[order[depth]]]:
            if mask & available == mask:
                tail = pack(depth + 1, available ^ mask)
                if tail is not None:
                    return (rectangle,) + tail
        return None

    solution = pack(0, (1 << len(partitions)) - 1)
    if solution is None:
        raise ValueError(f"domain_size_ratio={ratios} cannot form rectangular domains "
                         f"from the {rows}x{columns} equal partition grid.")
    merged = [None] * len(ratios)
    for i, rectangle in zip(order, solution):
        merged[i] = rectangle
    return merged


def create_runtime(
    device: MeshAccelerator, 
    scheduler_name: str, 
    *, 
    enable_debug_log=False, 
    domain_size_ratio=(1, 1), 
    domain_ids=None,
    resize_for_ready_kernels=True, 
    resize_threshold=0.5,
    noc_weight=1.0,
    locality_weight=1.0,
    starvation_cycles=200_000,
    candidate_window=16,
    prefetch_cache_reserve_ratio=0.0,
) -> tuple[type, MeshDeviceRuntime, tuple[MeshSchedulingDomain, ...]]:
    """Return (compiler class, runtime, domains) with the same FRFCFS policy."""
    policy = MeshFRFCFSScheduler(starvation_cycles=starvation_cycles, candidate_window=candidate_window)
    options = dict(scheduler=policy, enable_debug_log=enable_debug_log,
                   prefetch_cache_reserve_ratio=prefetch_cache_reserve_ratio)
    if scheduler_name == "sequential":
        return SequentialCompiler, SequentialRuntime(device, **options), ()
    if scheduler_name == "preemptive":
        return PreemptiveCompiler, PreemptiveRuntime(device, **options), ()
    if scheduler_name == "spatial":
        options["scheduler"] = SpatialScheduler(
            policy=policy, starvation_cycles=policy.starvation_cycles,
            candidate_window=policy.candidate_window,
            resize_for_ready_kernels=resize_for_ready_kernels,
            resize_threshold=resize_threshold,
            spatial_policy=SpatialPolicy(weights=SpatialWeights(noc=noc_weight, locality=locality_weight)))
        return SpatialCompiler, SpatialRuntime(device, **options), ()
    if scheduler_name == "virtual":
        domains = create_virtual_domains(device, domain_size_ratio=domain_size_ratio)
        if domain_ids is not None:
            if len(domain_ids) != len(domains) or len(set(domain_ids)) != len(domain_ids):
                raise ValueError("domain_ids must contain one unique name per virtual domain.")
            domains = tuple(MeshSchedulingDomain(name, domain.ccg_tile_mesh, domain.dma_ids)
                            for name, domain in zip(domain_ids, domains))
        return (VirtualCompiler, VirtualRuntime(
            device, instances=domains, require_full_coverage=True,
            exclusive_dma=False, **options), domains)
    raise ValueError(f"Unknown scheduler: {scheduler_name}.")
