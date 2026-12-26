"""Compare real binding, prefetch, wave merging, HostJobs, and simulator traces."""

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import cProfile
import gc
import hashlib
import json
from numbers import Integral, Real
import pickle
import time
import tracemalloc
from unittest.mock import patch

import torch

from neuromta.framework.core import RPCMessage
from neuromta.framework.profiler import CommandTracer
from neuromta.framework.synchronizer import VariableHandle
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator
from neuromta.system.software.implementation import sequential
from neuromta.system.software.utils import compiler as compiler_module, compiler_lib, runtime_utils
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshMemoryType, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_LINEAR, MESH_KERNEL_CONV2D, MESH_KERNEL_ELEMENTWISE,
    MESH_KERNEL_REDUCTION, MESH_KERNEL_MEMCOPY, MESH_KERNEL_SDPA,
)
from tests.compiler_lib_tests import legacy_runtime_reference
from scripts.experiments.common.device_setup import DEVICE_CONFIGS, DeviceConfigType


def tensor(shape, tile):
    return MeshTensorDescriptor(shape, tile, torch.bfloat16).to_device_memory()


def cases():
    """Small execution cases cover families, reuse, partial traffic, and STATE."""
    def inplace():
        source = tensor((4, 4), (1, 1))
        return MESH_KERNEL_ELEMENTWISE(source, source)

    def copy_view():
        source = tensor((4, 4), (1, 1))
        destination = tensor(source.shape, source.tile_shape).bind_view(source, "permute", ((1, 0),))
        return MESH_KERNEL_MEMCOPY(source, destination)

    return {
        "linear": lambda: MESH_KERNEL_LINEAR(tensor((3, 17), (1, 4)), tensor((8, 17), (2, 4)), tensor((3, 8), (1, 2))),
        "conv2d": lambda: MESH_KERNEL_CONV2D(tensor((1, 5, 5, 4), (1, 1, 2, 2)),
            tensor((3, 3, 6, 2), (1, 1, 2, 2)), tensor((1, 3, 3, 6), (1, 1, 2, 2)), groups=2),
        "elementwise": lambda: MESH_KERNEL_ELEMENTWISE(tensor((3, 17), (1, 4)), tensor((3, 17), (1, 4))),
        "reduction": lambda: MESH_KERNEL_REDUCTION(tensor((3, 17), (1, 4)), tensor((3,), (1,))),
        "sdpa": lambda: MESH_KERNEL_SDPA(tensor((1, 4, 5, 7), (1, 1, 2, 4)),
            tensor((1, 2, 9, 7), (1, 1, 2, 4)), tensor((1, 2, 9, 7), (1, 1, 2, 4)),
            tensor((1, 4, 5, 7), (1, 1, 2, 4)), mask=tensor((1, 1, 5, 9), (1, 1, 2, 2)),
            is_causal=True, q_chunk_size=2, kv_chunk_size=2),
        "memcopy": lambda: MESH_KERNEL_MEMCOPY(tensor((3, 17), (1, 4)), tensor((3, 17), (1, 4)),
            src_traffic_bytes=47, dst_traffic_bytes=29),
        "memcopy.gather": lambda: MESH_KERNEL_MEMCOPY(tensor((3, 17), (1, 4)), tensor((2, 9), (1, 4)),
            metadata_inputs=[tensor((1, 7), (1, 4))], gather=True),
        "memcopy.read": lambda: MESH_KERNEL_MEMCOPY(tensor((3, 17), (1, 4)), src_traffic_bytes=97),
        "memcopy.write": lambda: MESH_KERNEL_MEMCOPY(None, tensor((2, 9), (1, 4)), dst_traffic_bytes=33),
        "linear.prefetch": lambda: MESH_KERNEL_LINEAR(tensor((8, 32), (1, 4)), tensor((16, 32), (2, 4)), tensor((8, 16), (1, 2))),
        "linear.local_output": lambda: MESH_KERNEL_LINEAR(tensor((3, 17), (1, 4)), tensor((8, 17), (2, 4)),
            MeshTensorDescriptor((3, 8), (1, 2), torch.bfloat16)),
        "elementwise.inplace": inplace,
        "memcopy.view": copy_view,
    }


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def bank_key(bank):
    return bank.mem_type.value, int(bank.owner_id), int(bank.addr), int(bank.size)


def command_key(command):
    return (int(command.plan.kind), float(command.plan.n_ops),
            tuple(bank_key(bank) for bank in command.transfer_regions),
            tuple(command._test_params["buffer_addresses"]))


def kernel_key(kernel):
    """Exclude Python identities; retain every physical address and wave join."""
    prefetch = kernel.prefetch_plan
    stages = [] if prefetch is None else [
        (stage.start, stage.end, stage._test_params["slot"],
         tuple((int(core), tuple((bank_key(src), bank_key(dst)) for src, dst in transfers))
               for core, transfers in stage.transfers.items())) for stage in prefetch.stages]
    waves = (kernel.bound_chunks,) if prefetch is None else kernel.prefetch_chunks
    return dict(assignments=kernel._test_params["group_assignments"], stages=stages,
        waves=[tuple((int(core), tuple((chunk.chunk_type, tuple(command_key(command) for command in chunk.commands))
                                     for chunk in chunks)) for core, chunks in stage.items()) for stage in waves],
        transfers=tuple(kernel.iter_transfers()), merge=kernel._test_params["merge_summary"])


def trace_key(tracer):
    """Normalize handle names/RPC IDs while retaining operations and timestamps."""
    handles = {}

    def value(item):
        if isinstance(item, VariableHandle):
            return ("variable", handles.setdefault(id(item), len(handles)))
        if isinstance(item, RPCMessage):
            return ("rpc", item.src_core_id, item.dst_core_id, item.cmd_id, value(item.args), value(item.kwargs))
        if isinstance(item, (tuple, list)):
            return tuple(value(part) for part in item)
        if isinstance(item, dict):
            return tuple((str(key), value(part)) for key, part in item.items())
        if isinstance(item, Integral):
            return int(item)
        if isinstance(item, Real):
            return float(item)
        if item is None or isinstance(item, str):
            return item
        if callable(item):
            return ("callable", getattr(item, "__name__", type(item).__name__))
        return ("object", type(item).__name__)

    return tuple((str(core), tuple((slot, tuple((command.cmd_id, value(command.args), value(command.kwargs),
                  command.issue_time, command.commit_time) for command in commands))
                  for slot, commands in streams.items())) for core, streams in tracer.command_trace.items())


def run_case(factory, backend, *, shape=(2, 1), anchor=(0, 0), prefetch=True,
             hardware="small", buffers=None, cache_bytes=None, simulate=True, profile_memory=False,
             ops_per_second=4_000_000_000_000, verbose=False, build_profile_path=None):
    """Use the real compiler/materializer; backend selection is scoped to compile."""
    gc.collect()
    config = deepcopy(DEVICE_CONFIGS[DeviceConfigType(hardware)])
    config["ccg_config"].ops_per_seconds = ops_per_second
    if buffers is not None:
        config["ccg_config"].ld_buffer_size, config["ccg_config"].st_buffer_size = buffers
    device = MeshAccelerator(**config).initialize()
    compiler = sequential.SequentialCompiler(enable_fusion=False)
    compiler.add_kernel(factory())
    scope = (nullcontext() if backend == "compact" else
             patch.object(compiler_module, "compile_kernel_plan", legacy_runtime_reference.compile_kernel_plan))
    if profile_memory:
        tracemalloc.start()
    begin = time.perf_counter()
    if verbose:
        print(f"  {backend}: compiler", flush=True)
    with scope:
        workload = compiler.compile(MeshDeviceDescriptor(device))
    compile_seconds = time.perf_counter() - begin
    compile_peak = tracemalloc.get_traced_memory()[1] if profile_memory else None
    if profile_memory:
        tracemalloc.stop()
    stats = workload.get_kernel_stats("kernel.0")
    artifact = pickle.dumps(stats.compiled_plan)
    runtime = sequential.SequentialRuntime(device)
    context = runtime._device_rt_context
    y, x = anchor
    mesh = device.get_ccg_tile_mesh()[y:y + shape[0], x:x + shape[1]]
    assert tuple(mesh.shape) == tuple(shape)
    if profile_memory:
        tracemalloc.start()
    begin = time.perf_counter()
    if verbose:
        print(f"  {backend}: placement", flush=True)
    scope = (patch.object(compiler_lib.CompiledKernelPlan, "materialize_group", side_effect=AssertionError("eager mapping"))
             if backend == "compact" else nullcontext())
    with scope:
        placements = runtime.kernel_materializer.scheduler._plan_tensor_placements(context, workload, stats.kernel_desc, mesh, {})
    assert placements is not None
    for bank in placements[1]:
        vacancy = context.local_cache_vacancy if bank.mem_type == MeshMemoryType.LOCAL_CACHE else context.device_memory_vacancy
        context._update_memory_allocation_info(vacancy[bank.owner_id], bank.addr, bank.size)
    for tensor_stats, placement in placements[0]:
        tensor_stats.place(placement)
    placement_seconds = time.perf_counter() - begin
    vacancy = {core: list(ranges) for core, ranges in context.local_cache_vacancy.items()}
    if cache_bytes is not None:
        for core in mesh.flat:
            base = vacancy[int(core)][0][0]
            vacancy[int(core)] = [(base, base + cache_bytes)]
    materialized = []
    original = compiler_lib.CompiledKernelPlan.materialize_group

    def record(plan, group_id):
        materialized.append(group_id)
        return original(plan, group_id)

    begin = time.perf_counter()
    if verbose:
        print(f"  {backend}: binding/prefetch/merge", flush=True)
    profile = cProfile.Profile() if build_profile_path is not None else None
    if profile is not None:
        profile.enable()
    with patch.object(compiler_lib.CompiledKernelPlan, "materialize_group", record):
        kernel = runtime_utils.build_mesh_kernel(context, workload, stats, runtime.kernel_materializer.mesh_kernel_class_map,
            core_mesh=mesh, prefetch=prefetch, local_vacancy_snapshot=vacancy)
    if profile is not None:
        profile.disable()
        profile.dump_stats(str(build_profile_path))
    build_seconds = time.perf_counter() - begin
    if backend == "compact":
        assert Counter(materialized) == Counter(range(stats.compiled_plan.group_count)), "Each Group must expand exactly once."
    begin = time.perf_counter()
    job = runtime_utils._materialize_mesh_kernel_job(device, mesh, kernel)
    job_seconds = time.perf_counter() - begin
    program_kernels = sum(len(program._kernel_map) for programs in job.programs.values() for program in programs)
    build_peak = tracemalloc.get_traced_memory()[1] if profile_memory else None
    if profile_memory:
        tracemalloc.stop()
    # Validation signatures are deliberately outside the production memory peak.
    physical = kernel_key(kernel)
    execution = None
    if simulate:
        if verbose:
            print(f"  {backend}: simulation", flush=True)
        tracer = CommandTracer(device)
        job.device, job.core_mesh = device, mesh
        begin = time.perf_counter()
        job.dispatch()
        device.host_run_until(stop_condition=lambda: job.is_completed)
        simulation_seconds = time.perf_counter() - begin
        commands = [command for streams in tracer.command_trace.values() for stream in streams.values() for command in stream]
        trace = trace_key(tracer)
        execution = dict(cycles=device.timestamp, trace_sha256=digest(trace),
            command_counts=dict(Counter(command.cmd_id for command in commands)),
            n_ops=sum(command.kwargs["n_ops"] for command in commands if command.cmd_id == "compute"),
            dma_read_bytes=device.mem_context.simulator._scheduled_read_bytes,
            dma_write_bytes=device.mem_context.simulator._scheduled_write_bytes)
    else:
        simulation_seconds = 0
    assert pickle.dumps(stats.compiled_plan) == artifact
    return dict(physical_sha256=digest(physical), execution=execution, program_kernels=program_kernels,
        prefetch_stages=len(physical["stages"]), prefetched_tiles=sum(len(stage.addresses) for stage in kernel.prefetch_plan.stages) if kernel.prefetch_plan else 0,
        groups=sum(map(len, physical["assignments"].values())), groups_expanded=len(materialized),
        compile_seconds=compile_seconds, placement_seconds=placement_seconds,
        build_seconds=build_seconds, host_job_seconds=job_seconds, simulation_seconds=simulation_seconds,
        artifact_bytes=len(artifact), python_compile_peak_bytes=compile_peak, python_materialization_peak_bytes=build_peak,
        hardware=dict(ccg_mesh=list(device.get_ccg_tile_mesh().shape), ops_per_second=ops_per_second,
                      ld_buffer_size=device.ccg_context.config.ld_buffer_size, st_buffer_size=device.ccg_context.config.st_buffer_size))


def compare_case(factory, **options):
    legacy = run_case(factory, "legacy", **options)
    compact = run_case(factory, "compact", **options)
    for field in ("physical_sha256", "execution", "program_kernels", "prefetch_stages", "prefetched_tiles", "groups"):
        assert legacy[field] == compact[field], f"Materialization mismatch in {field}: {legacy[field]} != {compact[field]}"
    return dict(options=options, legacy=legacy, compact=compact)
