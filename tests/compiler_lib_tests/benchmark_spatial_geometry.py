"""Explicit diagnostic benchmark; never imported by production scheduling.

Run with PYTHONPATH=.:srcs:tests/compiler_lib_tests and --suite measure or
--suite ablation. Output is separate from experiment caches. Opcode/profile
instrumentation is performed separately from uninstrumented timing.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import copy
from dataclasses import asdict
import dis
import json
from pathlib import Path
import pickle
import sys
import time
import tracemalloc
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import spatial_utils as su
from neuromta.system.software.implementation import spatial as spatial_module
from neuromta.system.software.implementation.spatial import SpatialCompiler, SpatialRuntime
from neuromta.system.software.utils import compiler_lib as lib, runtime_utils as ru
from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshMemoryType, TensorMemoryLayout
from materialized_plan_validation import cases, tensor


def timed(function, repeats=20):
    values = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        function()
        values.append((time.perf_counter_ns() - start) / 1000)
    return dict(mean_us=float(np.mean(values)), median_us=float(np.median(values)),
                p95_us=float(np.percentile(values, 95)), max_us=max(values))


def instruction_counts(function):
    counts = Counter()
    def trace(frame, event, arg):
        if event == 'call' and frame.f_code.co_name == '__init__' and isinstance(frame.f_locals.get('self'), lib.TensorTrafficEstimate):
            counts['traffic_records'] += 1
        if frame.f_code.co_filename != lib.__file__:
            return None
        if event == 'call':
            frame.f_trace_opcodes = True
            counts['python_calls'] += 1
        elif event == 'opcode':
            counts[dis.opname[frame.f_code.co_code[frame.f_lasti]]] += 1
        return trace
    sys.settrace(trace)
    try:
        function()
    finally:
        sys.settrace(None)
    return dict(counts)


def endpoint_case(factory):
    device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
    runtime = SpatialRuntime(device)
    scheduler, context = runtime.kernel_materializer.scheduler, runtime._device_rt_context
    scheduler.bind_runtime_context(context)
    compiler = SpatialCompiler(enable_fusion=False, manual_ccg_tile_mesh=device.get_ccg_tile_mesh()[:2, :1])
    compiler.add_kernel(factory())
    workload = compiler.compile(MeshDeviceDescriptor(device))
    stats = workload.get_kernel_stats('kernel.0')
    mesh = device.get_ccg_tile_mesh()[:2, :1]
    inventory = su.SpatialTensorInventory.from_runtime(context, scheduler._full_device_domain(context), scheduler)
    selected = su.prepare_spatial_kernel(workload, stats, mesh, inventory, scheduler.ledger.state)
    plan, spec = stats.compiled_plan, scheduler.ledger.spec
    sample = min(64, plan.group_count)
    geometry = lambda: tuple(plan.estimate_group_traffic(group) for group in range(sample))
    record = dict(groups=plan.group_count, sampled_groups=sample,
                  geometry=timed(geometry), operation_counts=instruction_counts(geometry),
                  plan_bytes=len(pickle.dumps(plan)))
    tracemalloc.start()
    geometry()
    record['geometry_peak_bytes'] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # Full estimator timing includes ordering, bank distribution and routing.
    record['endpoint_pipeline'] = timed(lambda: su.estimate_spatial_traffic(
        workload, stats, mesh, selected.tensor_plan, context, spec), 10)
    def uniform_weights(descriptor, placement, *args, **kwargs):
        return (1 / len(placement.owner_ids),) * len(placement.owner_ids)
    with patch.object(su, '_traffic_bank_weights', uniform_weights):
        record['uniform_endpoint_pipeline'] = timed(lambda: su.estimate_spatial_traffic(
            workload, stats, mesh, selected.tensor_plan, context, spec), 10)
        _, uniform = su.estimate_spatial_traffic(workload, stats, mesh, selected.tensor_plan, context, spec)
    record['uniform_vs_geometry_l1'] = float(np.abs(uniform.noc-selected.contribution.noc_bytes).sum() /
                                           max(1, selected.contribution.noc_bytes.sum()))
    # Separate profile run measures cumulative subroutine costs, not timing speedup.
    costs, calls = Counter(), Counter()
    watched = {'_map_command_groups', '_traffic_bank_weights', 'estimate_group_traffic', 'emit'}
    active = {}
    def profile(frame, event, arg):
        name = frame.f_code.co_name
        if name in watched:
            if event == 'call':
                active[id(frame)] = time.perf_counter_ns()
                calls[name] += 1
            elif event == 'return':
                costs[name] += (time.perf_counter_ns() - active.pop(id(frame))) / 1000
    sys.setprofile(profile)
    try:
        su.estimate_spatial_traffic(workload, stats, mesh, selected.tensor_plan, context, spec)
    finally:
        sys.setprofile(None)
    record['instrumented_subcalls'] = {key: dict(calls=calls[key], cumulative_us=costs[key]) for key in watched}
    before = pickle.dumps(plan)
    vacancy = {core: list(ranges) for core, ranges in inventory.local_vacancy.items()}
    for bank in selected.tensor_plan.allocated_banks:
        if bank.mem_type == MeshMemoryType.LOCAL_CACHE:
            context._update_memory_allocation_info(vacancy[bank.owner_id], bank.addr, bank.size)
    actual = []
    for prefetch in (False, True):
        begin = time.perf_counter()
        kernel = ru.build_mesh_kernel(context, workload, stats,
            runtime.kernel_materializer.mesh_kernel_class_map, core_mesh=mesh,
            tensor_placements=selected.tensor_plan.placement_map, prefetch=prefetch,
            local_vacancy_snapshot=vacancy,
            group_assignments=selected.group_assignments)
        build_seconds = time.perf_counter() - begin
        reference = su._PhysicalTraffic(context, spec)
        su._collect_stage_bytes(kernel, reference)
        scan = timed(lambda: su._collect_stage_bytes(kernel, su._PhysicalTraffic(context, spec)), 10)
        estimate = selected.contribution.noc_bytes
        denom = reference.noc.sum()
        peak = min(10, np.count_nonzero(reference.noc))
        hot = lambda array: set(np.argsort(array.ravel())[-peak:]) if peak else set()
        current = scheduler.ledger.state.copy()
        current.add_provisional(selected.contribution)
        exact = scheduler.ledger.state.copy()
        exact.add_provisional(su.SpatialContribution('ref', tuple(mesh.flat), reference.noc, reference.reads + reference.writes))
        next_geometry = su.select_spatial_mesh(current, stats, inventory.domain)
        next_exact = su.select_spatial_mesh(exact, stats, inventory.domain)
        actual.append(dict(prefetch=prefetch, build_seconds=build_seconds, scan=scan,
            stages=0 if kernel.prefetch_plan is None else len(kernel.prefetch_plan.stages),
            read_bytes=float(reference.reads.sum()), write_bytes=float(reference.writes.sum()),
            estimated_read_bytes=float(selected.dma_read_bytes.sum()), estimated_write_bytes=float(selected.dma_write_bytes.sum()),
            link_l1=float(np.abs(estimate-reference.noc).sum()/denom) if denom else None,
            top10_overlap=len(hot(estimate) & hot(reference.noc))/peak if peak else None,
            next_placement_matches=(next_geometry[:2] if next_geometry else None) ==
                                   (next_exact[:2] if next_exact else None)))
    record['physical_references'] = actual
    assert pickle.dumps(plan) == before
    return record


def measure(directory):
    from scripts.experiments.analyze_compiler_patterns import synthetic_cases, model_graph
    from scripts.experiments.common.device_setup import create_device, DeviceConfigType
    device = create_device(DeviceConfigType.MEDIUM).initialize()
    target = MeshDeviceCompileTarget(MeshDeviceDescriptor(device))
    rows = []
    for suite, descriptors in [('synthetic', synthetic_cases())] + [
            (name, {key: stats.kernel_desc for key, stats in model_graph(name, device).kernel_stats_map.items()})
            for name in ('camera.det', 'lane.seg', 'driver.monitor')]:
        for name, descriptor in descriptors.items():
            begin = time.perf_counter()
            plan = lib.compile_kernel_plan(descriptor, target)
            compile_us = (time.perf_counter() - begin) * 1e6
            sample = tuple(sorted(set(np.linspace(0, plan.group_count-1, min(64, plan.group_count), dtype=int))))
            geometry = lambda: tuple(plan.estimate_group_traffic(int(group)) for group in sample)
            values = geometry()
            assert all(np.isfinite(record.transfer_bytes) and record.transfer_bytes >= record.unique_bytes >= 0
                       for records in values for record in records)
            rows.append(dict(suite=suite, name=name, groups=plan.group_count, sampled_groups=len(sample),
                             programs=len(plan.programs), launches=len(plan.launches),
                             compile_us=compile_us, plan_bytes=len(pickle.dumps(plan)), **timed(geometry, 5)))
        print(f'Geometry sweep: {suite}, {len(descriptors)} kernels', flush=True)
    (directory / 'sweep.json').write_text(json.dumps(rows, indent=2))
    endpoints = {}
    for name, factory in cases().items():
        endpoints[name] = endpoint_case(factory)
        print('Endpoint/reference:', name, flush=True)
    (directory / 'endpoints.json').write_text(json.dumps(endpoints, indent=2))
    scaling = []
    from neuromta.system.software.utils.kernel import MESH_KERNEL_SDPA, MESH_KERNEL_LINEAR
    long_cases = {
        'linear.long_k': lambda: MESH_KERNEL_LINEAR(tensor((32,8192),(32,32)),
            tensor((32,8192),(32,32)), tensor((32,32),(32,32))),
        'sdpa.long_kv': lambda: MESH_KERNEL_SDPA(tensor((1,1,1,32),(1,1,32,32)),
            tensor((1,1,32768,32),(1,1,32,32)), tensor((1,1,32768,32),(1,1,32,32)),
            tensor((1,1,1,32),(1,1,32,32)), is_causal=True),
    }
    (directory / 'large_endpoints.json').write_text(json.dumps(
        {name: endpoint_case(factory) for name, factory in long_cases.items()}, indent=2))
    for family in ('linear', 'sdpa'):
        for length in (128, 1024, 8192, 32768):
            tile = (1, 1, 32, 32)
            descriptor = (MESH_KERNEL_SDPA(tensor((1, 1, 1, 32), tile), tensor((1, 1, length, 32), tile),
                tensor((1, 1, length, 32), tile), tensor((1, 1, 1, 32), tile), is_causal=True)
                if family == 'sdpa' else MESH_KERNEL_LINEAR(tensor((32, length), (32, 32)),
                    tensor((32, length), (32, 32)), tensor((32, 32), (32, 32))))
            plan = lib.compile_kernel_plan(descriptor, target)
            function = lambda: plan.estimate_group_traffic(0)
            scaling.append(dict(family=family, length=length, groups=plan.group_count,
                                program_runs=len(getattr(plan.programs[0], 'steps', ()) or ()),
                                counts=instruction_counts(function), **timed(function, 200)))
    (directory / 'scaling.json').write_text(json.dumps(scaling, indent=2))
    scaling_matrix(directory, target)


def scaling_matrix(directory, target):
    """Separate rank/Group-count geometry cost from bank/view distribution cost."""
    from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
    rows = []
    for rank in (1, 2, 4, 6):
        shape = (8192,) if rank == 1 else (1,) * (rank-2) + (8, 1024)
        tile = (32,) if rank == 1 else (1,) * (rank-1) + (32,)
        plan = lib.compile_kernel_plan(MESH_KERNEL_ELEMENTWISE(tensor(shape, tile), tensor(shape, tile)), target)
        rows.append(dict(axis='rank', value=rank, groups=plan.group_count,
                         **timed(lambda: plan.estimate_group_traffic(0), 200)))
    for size in (8, 128, 2048):
        limited = copy(target)
        limited.ld_buffer_size, limited.st_buffer_size = 4096, 2048
        plan = lib.compile_kernel_plan(MESH_KERNEL_ELEMENTWISE(tensor((size,1024),(1,32)), tensor((size,1024),(1,32))), limited)
        rows.append(dict(axis='groups', value=size, groups=plan.group_count,
                         ld_bytes=4096, st_bytes=2048,
                         **timed(lambda: tuple(plan.estimate_group_traffic(g) for g in range(plan.group_count)), 5)))
    descriptor = tensor((64,64), (1,1))
    layout = lib._snapshot_tensor(descriptor, {})
    for banks in (1, 2, 4, 16, 64):
        placement = SimpleNamespace(owner_ids=tuple(range(banks)), layout=TensorMemoryLayout.BLOCK_SHARDED,
            tile_rows=64, tile_cols=64, shard_rows=64, shard_cols=64//banks, column_major=False)
        rows.append(dict(axis='banks', value=banks,
                         **timed(lambda: su._traffic_bank_weights(descriptor, placement, layout, ((4,4),(32,32))), 200)))
    for depth in (0, 1, 4, 8):
        view = descriptor
        for _ in range(depth):
            view = tensor((64,64),(1,1)).bind_view(view, 'permute', ((1,0),))
        current = lib._snapshot_tensor(view, {})
        rows.append(dict(axis='view_depth', value=depth,
                         **timed(lambda: su._traffic_storage_region(current, ((4,4),(32,32))), 200)))
    (directory / 'scaling_matrix.json').write_text(json.dumps(rows, indent=2))


def ablation(directory, mode, experiment):
    """Reconstruct immediate preparation only inside this diagnostic process."""
    from scripts.experiments import e1_synthetic_workload as e1, e2_concurrent_vision as e2, e3_full_cnn_fsd as e3
    from scripts.experiments.common.workload_setup import SyntheticWorkloadConfig, VisionWorkloadConfig, FSDWorkloadConfig
    prepare, commit = su.prepare_spatial_kernel, su.commit_spatial_plan
    times = Counter()
    def immediate(*args, **kwargs):
        mapped = prepare(*args, **kwargs)
        if mapped is None:
            return None
        workload, stats, mesh, inventory, working = args[:5]
        vacant = {core: list(ranges) for core, ranges in inventory.local_vacancy.items()}
        for bank in mapped.tensor_plan.allocated_banks:
            if bank.mem_type == MeshMemoryType.LOCAL_CACHE:
                inventory.runtime_context._update_memory_allocation_info(vacant[bank.owner_id], bank.addr, bank.size)
        mapped.kernel = inventory.scheduler._build_kernel(workload, stats, core_mesh=mesh,
            tensor_placements=mapped.tensor_plan.placement_map, prefetch=True,
            local_vacancy_snapshot=vacant, group_assignments=mapped.group_assignments)
        prefetch = mapped.kernel.prefetch_plan
        if prefetch is not None:
            mapped.tensor_plan.allocated_banks += tuple(prefetch.allocated_banks)
        if mode == 'exact_immediate':
            traffic = su._PhysicalTraffic(inventory.runtime_context, working.spec)
            su._collect_stage_bytes(mapped.kernel, traffic)
            old = mapped.contribution
            trailing = su.SpatialTransferContribution(old.execution_id, traffic.writes) if old.post_completion_transfer is not None else None
            mapped.contribution = su.SpatialContribution(old.execution_id, old.owned_core_ids, traffic.noc,
                traffic.reads + traffic.writes, post_completion_transfer=trailing)
        return mapped
    def commit_immediate(plan, action_map, context, persistent, scheduler):
        result = commit(plan, action_map, context, persistent, scheduler)
        if result:
            for execution_id, mapped in plan:
                action, state, _, _ = action_map[execution_id]
                stats = state.compiled_workload.get_kernel_stats(action.kernel_id)
                key, _ = scheduler._kernel_group_assignments.pop(stats)
                scheduler._prepared_kernels[stats] = key, mapped.kernel
                scheduler._kernel_prefetch_plans[stats] = mapped.kernel.prefetch_plan
        return result
    def exact_mapping(workload, stats, mesh, tensor_plan, context, spec):
        inputs = ru._tensor_bindings(workload, stats.kernel_desc.input_tensors, tensor_plan.placement_map)
        return ru._map_command_groups(stats, mesh, inputs), su._PhysicalTraffic(context, spec)
    # Nested timing categories must not be summed as disjoint wall-time components.
    def watch(owner, name):
        original = getattr(owner, name)
        def measured(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                times[name] += time.perf_counter() - start
                times[name + '_calls'] += 1
        return patch.object(owner, name, measured)
    directory.mkdir(parents=True, exist_ok=True)
    task = dict(name=f'{experiment}.{mode}', scheduler='spatial', window_cycles=100000,
                save_timeseries=False, progress_interval=100)
    with ExitStack() as stack:
        if mode != 'geometry_deferred':
            stack.enter_context(patch.object(su, 'prepare_spatial_kernel', immediate))
            stack.enter_context(patch.object(spatial_module, 'commit_spatial_plan', commit_immediate))
        if mode == 'exact_immediate':
            stack.enter_context(patch.object(su, 'estimate_spatial_traffic', exact_mapping))
        for owner, name in ((su, 'estimate_spatial_traffic'), (su, '_collect_stage_bytes'),
                            (ru, 'build_mesh_kernel'), (ru, '_map_command_groups'),
                            (spatial_module, 'generate_spatial_schedule')):
            stack.enter_context(watch(owner, name))
        if experiment == 'e1':
            config = SyntheticWorkloadConfig(32, 1000, (8,16,32,64), 64)
            task.update(case='compute_memory', workload_config=asdict(config))
            result = e1._simulate_case(task, directory)
        elif experiment == 'e2':
            task.update(workload_config=asdict(VisionWorkloadConfig(64, 10, .1, .125)), slo_ms=50)
            result = e2._simulate_case(task, directory)
        else:
            config = FSDWorkloadConfig(camera_batch_size=4, camera_image_size=64, camera_depth=.1,
                camera_width=.125, lane_image_size=(192,192), lane_expansion=1,
                driver_image_size=32, driver_width=.125, arrival_mode='simultaneous')
            task.update(workload_config=asdict(config), arrival_mode='simultaneous')
            result = e3._simulate_case(task, directory)
    result['diagnostic_timings'] = dict(times)
    (directory / 'ablation.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('measure', 'ablation'), default='measure')
    parser.add_argument('--output-dir', type=Path, default=Path('.tmp/spatial_geometry/benchmark'))
    parser.add_argument('--mode', choices=('exact_immediate', 'geometry_immediate', 'geometry_deferred'), default='geometry_deferred')
    parser.add_argument('--experiment', choices=('e1', 'e2', 'e3'), default='e2')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.suite == 'measure':
        measure(args.output_dir)
    else:
        ablation(args.output_dir, args.mode, args.experiment)
