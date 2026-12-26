"""Measure repetition in explicitly expanded address-free Group programs.

Reports exact translated programs, affine launch runs, and bounded-period
intra-group loops. Size estimates describe a declared structural record model,
not Python heap use or an implemented hardware instruction encoding.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / 'srcs'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from neuromta.system.software.utils.compiler_lib import (
    CommandKind, compile_kernel_plan, flatten_tile_coord, kernel_tensor,
)


def buffer_key(ref):
    return (int(ref.region), int(ref.scope), ref.slot, ref.offset, ref.size, ref.alignment)


def command_key(command, bases, parameterize_ops=False, *, tile_sizes=None):
    transfers = tuple((op.tile.tensor_index,
                       op.tile.tile_index - bases[op.tile.tensor_index] if tile_sizes is None else
                       op.tile.tile_index * tile_sizes[op.tile.tensor_index] + op.tensor_byte_offset - bases[op.tile.tensor_index],
                       op.tensor_byte_offset if tile_sizes is None else 0,
                       buffer_key(op.buffer)) for op in command.transfer_operands)
    buffers = tuple((buffer_key(op.buffer), int(op.access)) for op in command.buffer_operands)
    return int(command.kind), None if parameterize_ops and command.kind == CommandKind.EX else command.n_ops, transfers, buffers


def body_bytes(chunks):
    # Chunk=8 B; Command=24 B; TransferOperand=48 B; BufferOperand=24 B.
    return sum(8 + sum(24 + 48 * len(c.transfer_operands) + 24 * len(c.buffer_operands)
                       for c in chunk.commands) for chunk in chunks)


def normalize_group(group, descriptor, parameterize_ops=False, *, byte_anchors=False):
    """Translate per-tensor flat anchors only; preserve all ordered executable fields."""
    bases = {}
    tile_sizes = {i: tensor.get_tile_size() for i, tensor in enumerate(descriptor.input_tensors + descriptor.output_tensors)} if byte_anchors else None
    for command in group.iter_commands():
        for op in command.transfer_operands:
            tid, index = op.tile.tensor_index, op.tile.tile_index
            if byte_anchors:
                index = index * tile_sizes[tid] + op.tensor_byte_offset
            bases[tid] = min(bases.get(tid, index), index)
    for tid, (start, _, _) in group.input_regions.items():
        index = flatten_tile_coord(kernel_tensor(descriptor, tid).tile_grid_shape, start)
        bases.setdefault(tid, index * tile_sizes[tid] if byte_anchors else index)
    tids = tuple(sorted(bases))
    chunks = tuple((chunk.chunk_type, tuple(command_key(c, bases, parameterize_ops, tile_sizes=tile_sizes)
                                           for c in chunk.commands)) for chunk in group.chunks)
    regions = tuple((tid, flatten_tile_coord(kernel_tensor(descriptor, tid).tile_grid_shape, start) - (bases[tid] // tile_sizes[tid] if byte_anchors else bases[tid]),
                     tuple(extent), bool(irregular))
                    for tid, (start, extent, irregular) in sorted(group.input_regions.items()))
    lifetimes = tuple(sorted((tuple(map(int, key)), tuple(interval))
                             for key, interval in group.slot_lifetimes.items()))
    scheduling = () if group.scheduling_key is None else tuple(group.scheduling_key)
    ops = tuple(c.n_ops for c in group.iter_commands() if c.kind == CommandKind.EX) if parameterize_ops else ()
    key = tids, chunks, regions, lifetimes, len(scheduling)
    args = tuple(bases[t] for t in tids) + scheduling + ops
    metadata = 16 + sum(16 + 8 * len(extent) for _, _, extent, _ in regions) + 16 * len(lifetimes)
    # Explicit tensor IDs identify the ordered base-argument slots.
    program_bytes = metadata + 4 * len(tids) + body_bytes(group.chunks)
    raw_bytes = metadata + 8 * len(scheduling) + body_bytes(group.chunks)
    # Check reconstruction for every transfer and footprint, not just sampled groups.
    for source, (_, commands) in zip(group.chunks, chunks):
        for original, encoded in zip(source.commands, commands):
            for operand, delta in zip(original.transfer_operands, encoded[2]):
                restored = delta[1] + bases[delta[0]]
                if byte_anchors:
                    assert divmod(restored, tile_sizes[delta[0]]) == (operand.tile.tile_index, operand.tensor_byte_offset)
                else:
                    assert restored == operand.tile.tile_index
    for tid, delta, _, _ in regions:
        assert delta + (bases[tid] // tile_sizes[tid] if byte_anchors else bases[tid]) == flatten_tile_coord(kernel_tensor(descriptor, tid).tile_grid_shape,
                                                       group.input_regions[tid][0])
    return key, args, raw_bytes, program_bytes


def encode_affine_runs(calls):
    """Preserve launch order; encode runs only when every argument has a fixed step."""
    result, index = [], 0
    while index < len(calls):
        program, initial = calls[index]
        end, step = index + 1, ()
        if end < len(calls) and calls[end][0] == program and len(calls[end][1]) == len(initial):
            step = tuple(b - a for a, b in zip(initial, calls[end][1]))
            end += 1
            while end < len(calls) and calls[end][0] == program:
                expected = tuple(a + (end - index) * d for a, d in zip(initial, step))
                if calls[end][1] != expected:
                    break
                end += 1
        literal_cost = (end - index) * (8 + 8 * len(initial))
        repeat_cost = 16 + 16 * len(initial)
        if end - index >= 3 and repeat_cost < literal_cost:
            result.append((program, initial, step, end - index))
        else:
            result.extend((p, args, (), 1) for p, args in calls[index:end])
        index = end
    return result


def run_bytes(runs):
    return sum(8 + 8 * len(args) if count == 1 else 16 + 16 * len(args)
               for _, args, _, count in runs)


def validate_runs(calls, runs):
    cursor = 0
    for program, initial, step, count in runs:
        for i in range(count):
            args = initial if count == 1 else tuple(a + i * d for a, d in zip(initial, step))
            assert calls[cursor] == (program, args)
            cursor += 1
    assert cursor == len(calls)


def encode_launch_nests(calls):
    """Join adjacent affine rows into exact two-dimensional launch loops."""
    rows, index = [], 0
    while index < len(calls):
        program, base = calls[index]
        end, step = index + 1, ()
        if end < len(calls) and calls[end][0] == program:
            step = tuple(b - a for a, b in zip(base, calls[end][1]))
            end += 1
            while end < len(calls) and calls[end] == (program, tuple(a + (end - index) * d for a, d in zip(base, step))):
                end += 1
        rows.append((program, base, step, end - index))
        index = end
    result, index, cursor = [], 0, 0
    while index < len(rows):
        program, base, inner_step, inner_count = rows[index]
        end, outer_step = index + 1, ()
        if end < len(rows) and rows[end][0] == program and rows[end][2:] == (inner_step, inner_count):
            outer_step = tuple(b - a for a, b in zip(base, rows[end][1]))
            end += 1
            while end < len(rows) and rows[end] == (program, tuple(a + (end - index) * d for a, d in zip(base, outer_step)), inner_step, inner_count):
                end += 1
        count = inner_count * (end - index)
        fallback = encode_affine_runs(calls[cursor:cursor + count])
        nested_cost = 24 + 24 * len(base)
        if end - index >= 2 and inner_count >= 2 and nested_cost < run_bytes(fallback):
            result.append((program, base, (inner_step, outer_step), (inner_count, end - index), nested_cost))
        else:
            result.extend((p, args, (step,), (n,), 8 + 8 * len(args) if n == 1 else 16 + 16 * len(args))
                          for p, args, step, n in fallback)
        cursor += count
        index = end
    cursor = 0
    for program, base, steps, counts, _ in result:
        for outer in range(counts[1] if len(counts) == 2 else 1):
            for inner in range(counts[0]):
                value = base if counts == (1,) else tuple(a + inner * steps[0][j] + (outer * steps[1][j] if len(counts) == 2 else 0) for j, a in enumerate(base))
                assert calls[cursor] == (program, value)
                cursor += 1
    assert cursor == len(calls)
    return result


def normalize_chunks(group):
    """Chunk-local translation retains chunk type, slots, all operands, and n_ops."""
    records = []
    for chunk in group.chunks:
        bases = {}
        for c in chunk.commands:
            for op in c.transfer_operands:
                tid, index = op.tile.tensor_index, op.tile.tile_index
                bases[tid] = min(bases.get(tid, index), index)
        tids = tuple(sorted(bases))
        key = (tids, chunk.chunk_type, tuple(command_key(c, bases) for c in chunk.commands))
        records.append((key, tuple(bases[t] for t in tids), body_bytes((chunk,))))
    return records


def repeated_chunk_body(records, max_period=16):
    """Greedily encode exact periods with per-position affine tile-base progression."""
    cost, repeated, loops, periods, index = 0, 0, 0, Counter(), 0
    while index < len(records):
        best = None
        for period in range(1, min(max_period, (len(records) - index) // 2) + 1):
            first, second = records[index:index + period], records[index + period:index + 2 * period]
            if any(a[0] != b[0] for a, b in zip(first, second)):
                continue
            steps = [tuple(y - x for x, y in zip(a[1], b[1])) for a, b in zip(first, second)]
            count = 2
            while index + (count + 1) * period <= len(records):
                following = records[index + count * period:index + (count + 1) * period]
                if any(c[0] != a[0] or c[1] != tuple(x + count * d for x, d in zip(a[1], step))
                       for a, c, step in zip(first, following, steps)):
                    break
                count += 1
            raw = sum(r[2] for r in records[index:index + count * period])
            encoded = 16 + sum(r[2] + 16 * len(r[1]) for r in first)
            saving = raw - encoded
            if saving > 0 and (best is None or saving > best[0]):
                best = saving, encoded, count, period
        if best is None:
            cost += records[index][2]
            index += 1
        else:
            _, encoded, count, period = best
            # Verify every inferred iteration, including the two seed blocks.
            first = records[index:index + period]
            steps = [tuple(b - a for a, b in zip(first[j][1], records[index + period + j][1])) for j in range(period)]
            for iteration in range(count):
                for j, (base, step) in enumerate(zip(first, steps)):
                    observed = records[index + iteration * period + j]
                    assert observed[0] == base[0]
                    assert observed[1] == tuple(x + iteration * d for x, d in zip(base[1], step))
            cost += encoded
            repeated += count * period
            loops += 1
            periods[period] += 1
            index += count * period
    return cost, repeated, loops, dict(periods)


def analyze_plan(plan, descriptor):
    programs, parameter_programs, calls, parameter_calls = {}, {}, [], []
    counts, chunk_patterns, periods = Counter(), Counter(), Counter()
    code_patterns, topology_patterns = set(), set()
    repeated_groups = 0
    for group in plan.iter_groups():
        key, args, raw, size = normalize_group(group, descriptor)
        if key not in programs:
            chunks = normalize_chunks(group)
            loop_size, _, _, _ = repeated_chunk_body(chunks)
            programs[key] = dict(id=len(programs), count=0, raw_program_bytes=size,
                                 loop_program_bytes=size - body_bytes(group.chunks) + loop_size)
        entry = programs[key]
        code_patterns.add(key[:2])
        topology_patterns.add(tuple((ch.chunk_type, tuple((int(c.kind),
            tuple((op.tile.tensor_index, int(op.buffer.region), int(op.buffer.scope), op.buffer.slot) for op in c.transfer_operands),
            tuple((int(op.buffer.region), int(op.buffer.scope), op.buffer.slot, int(op.access)) for op in c.buffer_operands))
            for c in ch.commands)) for ch in group.chunks))
        entry['count'] += 1
        calls.append((entry['id'], args))
        pkey, pargs, _, psize = normalize_group(group, descriptor, True)
        if pkey not in parameter_programs:
            parameter_programs[pkey] = dict(id=len(parameter_programs), count=0, size=psize)
        parameter_programs[pkey]['count'] += 1
        parameter_calls.append((parameter_programs[pkey]['id'], pargs))
        chunks = normalize_chunks(group)
        _, repeated, loops, found_periods = repeated_chunk_body(chunks)
        chunk_patterns.update(r[0] for r in chunks)
        periods.update(found_periods)
        repeated_groups += bool(loops)
        counts['groups'] += 1
        counts['chunks'] += len(group.chunks)
        counts['commands'] += sum(len(c.commands) for c in group.chunks)
        counts['raw_bytes'] += raw
        counts['intra_loop_chunks'] += repeated
        counts['intra_loops'] += loops
        counts['transfer_operands'] += sum(len(c.transfer_operands) for c in group.iter_commands())
        counts['buffer_operands'] += sum(len(c.buffer_operands) for c in group.iter_commands())
    runs = encode_affine_runs(calls)
    parameter_runs = encode_affine_runs(parameter_calls)
    nests = encode_launch_nests(calls)
    validate_runs(calls, runs)
    validate_runs(parameter_calls, parameter_runs)
    literal_calls = sum(8 + 8 * len(args) for _, args in calls)
    template_bytes = sum(p['raw_program_bytes'] for p in programs.values())
    result = dict(counts)
    result.update(programs=len(programs), code_programs=len(code_patterns), topology_programs=len(topology_patterns),
        ops_parameter_programs=len(parameter_programs), chunk_programs=len(chunk_patterns),
        dominant_program_groups=max(p['count'] for p in programs.values()),
        reused_program_groups=sum(p['count'] for p in programs.values() if p['count'] > 1),
        program_count_distribution=sorted((p['count'] for p in programs.values()), reverse=True),
        affine_runs=sum(count > 1 for _, _, _, count in runs), launch_records=len(runs),
        affine_groups=sum(count for _, _, _, count in runs if count > 1),
        nested_launch_records=len(nests), two_dimensional_launches=sum(len(shape) == 2 for _, _, _, shape, _ in nests),
        nested_affine_groups=sum(shape[0] * (shape[1] if len(shape) == 2 else 1) for _, _, _, shape, _ in nests if shape != (1,)),
        nested_call_bytes=sum(cost for _, _, _, _, cost in nests),
        literal_call_bytes=literal_calls, affine_call_bytes=run_bytes(runs),
        group_dictionary_bytes=template_bytes + literal_calls,
        group_affine_bytes=template_bytes + run_bytes(runs),
        group_loop_affine_bytes=sum(p['loop_program_bytes'] for p in programs.values()) + run_bytes(runs),
        group_loop_nested_bytes=sum(p['loop_program_bytes'] for p in programs.values()) + sum(cost for _, _, _, _, cost in nests),
        ops_parameter_affine_bytes=sum(p['size'] for p in parameter_programs.values()) + run_bytes(parameter_runs),
        intra_loop_groups=repeated_groups, intra_loop_periods=dict(periods))
    result['compression_ratio'] = result['raw_bytes'] / result['group_loop_nested_bytes']
    result['dominant_program_fraction'] = result['dominant_program_groups'] / result['groups']
    return result


def structural_key(descriptor):
    roots = {}
    def geometry(tensor):
        root = roots.setdefault(id(tensor.storage_desc), len(roots))
        chain = []
        while tensor is not None:
            chain.append((tensor.shape, tensor.tile_shape, tensor.reserved_shape, str(tensor.dtype),
                          tensor._view_kind, tensor._view_params, tensor.storage_offset, tensor.element_offset,
                          tensor.strides, tensor.tensor_type.value, tensor.preferred_mem.value,
                          tensor.is_persistent, tensor.fusion_barrier))
            tensor = tensor._view_parent
        return root, chain
    return hashlib.sha256(json.dumps((descriptor.kernel_type.value, descriptor.kernel_kwargs,
        descriptor.base_input_count, [geometry(t) for t in descriptor.input_tensors],
        [geometry(t) for t in descriptor.output_tensors]), sort_keys=True).encode()).hexdigest()


def synthetic_cases():
    import torch
    from neuromta.system.software.utils.descriptor import MeshTensorDescriptor
    from neuromta.system.software.utils.kernel import MESH_KERNEL_LINEAR, MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_CONV2D, MESH_KERNEL_REDUCTION, MESH_KERNEL_MEMCOPY, MESH_KERNEL_SDPA
    def t(shape, tile):
        return MeshTensorDescriptor(shape, tile, torch.bfloat16).to_device_memory()
    cases = {}
    for label, m, n, k in (('regular',64,128,256),('tail',65,129,257),('long_k',32,64,8192),
                           ('qwen_prefill',1024,2048,2048),('qwen_prefill_visual_tail',1025,2048,2048),
                           ('qwen_decode',1,2048,2048),('lm_head_slice',1,4096,2048)):
        cases['linear.'+label] = MESH_KERNEL_LINEAR(t((1,m,k),(1,32,32)),t((n,k),(32,32)),t((1,m,n),(1,32,32)))
    cases['elementwise.regular'] = MESH_KERNEL_ELEMENTWISE(t((32,256),(4,32)),t((32,256),(4,32)))
    shared = t((32,256),(4,32))
    cases['elementwise.aliased_inputs'] = MESH_KERNEL_ELEMENTWISE([shared,shared],t((32,256),(4,32)))
    cases['elementwise.broadcast_tail'] = MESH_KERNEL_ELEMENTWISE([t((17,257),(4,32)),t((257,),(32,))],t((17,257),(4,32)))
    cases['conv.padding'] = MESH_KERNEL_CONV2D(t((1,16,16,32),(1,1,4,32)),t((3,3,32,32),(1,1,32,32)),t((1,16,16,32),(1,1,4,32)),padding=1)
    cases['conv.depthwise'] = MESH_KERNEL_CONV2D(t((1,16,16,32),(1,1,4,32)),t((3,3,32,1),(1,1,32,32)),t((1,16,16,32),(1,1,4,32)),padding=1,groups=32)
    cases['reduction.long_axis'] = MESH_KERNEL_REDUCTION(t((1,32,65536),(1,32,32)),t((1,32),(1,32)))
    cases['reduction.tail'] = MESH_KERNEL_REDUCTION(t((33,4097),(4,32)),t((33,),(4,)))
    cases['memcopy.regular'] = MESH_KERNEL_MEMCOPY(t((8192,),(32,)),t((8192,),(32,)))
    cases['memcopy.partial_retiled'] = MESH_KERNEL_MEMCOPY(t((129,),(16,)),t((129,),(32,)),src_traffic_bytes=253,dst_traffic_bytes=249,range_aware=True)
    cases['memcopy.repeated'] = MESH_KERNEL_MEMCOPY(t((32,),(32,)),t((32,),(32,)),src_traffic_bytes=8192,dst_traffic_bytes=8192)
    for label, q_len, kv_len, causal, heads, kv_heads in (('regular',256,256,False,4,4),('causal_tail',257,257,True,4,2),
                                                       ('qwen_prefill',1024,1024,True,16,2),('qwen_prefill_visual_tail',1025,1025,True,16,2),
                                                       ('qwen_decode_1025',1,1025,True,16,2),('qwen_decode_1536',1,1536,True,16,2)):
        q=t((1,heads,q_len,128),(1,1,32,32));k=t((1,kv_heads,kv_len,128),(1,1,32,32))
        cases['sdpa.'+label] = MESH_KERNEL_SDPA(q,k,t(k.shape,k.tile_shape),t(q.shape,q.tile_shape),is_causal=causal)
    return cases


def model_graph(kind, device):
    import torch
    from neuromta.system.software.api import MeshDeviceRuntimeContext
    from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
    from scripts.experiments.common.workload_setup import FSDWorkloadConfig, build_fsd_workload
    compiler = SequentialCompiler()
    with MeshDeviceRuntimeContext(device, (32,32), torch.bfloat16, SequentialRuntime(device)) as context:
        context.open_compiler(compiler)
        build_fsd_workload(kind, FSDWorkloadConfig(camera_batch_size=4))
        graph = compiler.compile()
        context.abort_compiler()
    return graph


def byte_anchor_probes(device, target):
    """Measure a limited address-mode extension on explicitly named counterexamples."""
    cases = synthetic_cases()
    selected = {name: cases[name] for name in ('linear.tail', 'memcopy.partial_retiled')}
    graph = model_graph('driver.monitor', device)
    selected['driver.monitor/kernel.92'] = graph.get_kernel_stats('kernel.92').kernel_desc
    rows = []
    for name, descriptor in selected.items():
        plan = compile_kernel_plan(descriptor, target)
        row = dict(name=name, groups=plan.group_count)
        for label, byte_mode, ops in (('tile', False, False), ('byte', True, False), ('byte_ops', True, True)):
            programs, code = {}, set()
            calls = []
            for group in plan.iter_groups():
                key, args, _, size = normalize_group(group, descriptor, ops, byte_anchors=byte_mode)
                if key not in programs:
                    programs[key] = (len(programs), size)
                code.add(key[:2])
                calls.append((programs[key][0], args))
            nests = encode_launch_nests(calls)
            row[label] = dict(group_patterns=len(programs), code_patterns=len(code),
                              bytes=sum(size for _, size in programs.values()) + sum(nest[4] for nest in nests))
        rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('synthetic','models','all'), default='all')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'.tmp/compiler_patterns_step1')
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--byte-anchor-probes', action='store_true')
    args = parser.parse_args(argv)
    import torch
    from scripts.experiments.common.device_setup import create_device, DeviceConfigType
    from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget
    from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = create_device(DeviceConfigType.MEDIUM).initialize()
    target = MeshDeviceCompileTarget(MeshDeviceDescriptor(device))
    fingerprint = hashlib.sha256((ROOT/'srcs/neuromta/system/software/utils/compiler_lib.py').read_bytes()).hexdigest()
    cache_path=args.output_dir/'measured.jsonl'
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            record=json.loads(line)
            if record['compiler_sha256']==fingerprint and record.get('analysis_version')==2:
                cache[record['key']]=record['result']
    rows=[]
    def measure(suite, name, desc):
        key=structural_key(desc)
        if key not in cache:
            start=time.perf_counter()
            print(f'Compile {suite}/{name}: {desc.kernel_type.value} {[t.shape for t in desc.output_tensors]}',flush=True)
            plan=compile_kernel_plan(desc,target)
            compile_s=time.perf_counter()-start
            begin=time.perf_counter()
            result=analyze_plan(plan,desc)
            result.update(compile_seconds=compile_s,analysis_seconds=time.perf_counter()-begin)
            cache[key]=result
            with cache_path.open('a') as stream:
                stream.write(json.dumps(dict(key=key,compiler_sha256=fingerprint,analysis_version=2,result=result))+'\n')
            del plan
            gc.collect()
        row=dict(suite=suite,name=name,kind=desc.kernel_type.value,measurement_key=key,
                 input_shapes=[t.shape for t in desc.input_tensors],output_shapes=[t.shape for t in desc.output_tensors],**cache[key])
        rows.append(row)
        print(f"  G={row['groups']}, P={row['programs']}, ops-P={row['ops_parameter_programs']}, ratio={row['compression_ratio']:.2f}",flush=True)
    if args.suite in ('synthetic','all'):
        for name,desc in synthetic_cases().items():
            if args.cases is None or name in args.cases:
                measure('synthetic',name,desc)
    if args.suite in ('models','all'):
        for kind in ('camera.det','lane.seg','driver.monitor'):
            if args.cases is not None and kind not in args.cases:
                continue
            graph=model_graph(kind,device)
            for name,stats in graph.kernel_stats_map.items():
                measure(kind,name,stats.kernel_desc)
            del graph
            gc.collect()
    with (args.output_dir/'kernels.json').open('w') as stream:json.dump(rows,stream,indent=2)
    if rows:
        with (args.output_dir/'kernels.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
            for row in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})
    (args.output_dir/'measurement.json').write_text(json.dumps(dict(compiler_sha256=fingerprint,
        suite=args.suite,ccg_mesh=target.ccg_tile_mesh.shape,ld_buffer_bytes=target.ld_buffer_size,
        st_buffer_bytes=target.st_buffer_size,tile_shape=target.compute_tile_shape,analysis_version=2,
        max_intra_group_period=16,simulation_executed=False),indent=2))
    if args.byte_anchor_probes:
        (args.output_dir/'byte_anchor_sensitivity.json').write_text(json.dumps(byte_anchor_probes(device, target), indent=2))
    return rows


if __name__=='__main__':
    main()
