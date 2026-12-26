"""Measure bank collection and prefix placement without expanding Commands.

Run with PYTHONPATH=.:srcs and --output /tmp/spatial_locality_benchmark.json.
The synthetic snapshots measure CPU cost, not application response-time gains.
"""

import argparse
import cProfile
import json
from pathlib import Path
import pstats
import time
from types import SimpleNamespace

import numpy as np
import torch

from scripts.dac2027.common.device_setup import create_device
from neuromta.system.software.implementation.spatial import SpatialRuntime, SpatialWeights
from neuromta.system.software.implementation import spatial_utils as su
from neuromta.system.software.utils.compiler import MeshDeviceCompiledWorkload
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor


def timed(function, repeats):
    for _ in range(5):
        function()
    values = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        function()
        values.append((time.perf_counter_ns()-start)/1000)
    return {"mean_us":float(np.mean(values)), "p95_us":float(np.percentile(values,95)), "max_us":max(values)}


def measure(repeats):
    torch.set_num_threads(1)
    device = create_device('medium',ccg_ops_per_seconds=64e9).initialize()
    runtime = SpatialRuntime(device)
    context, scheduler = runtime._device_rt_context, runtime.kernel_materializer.scheduler
    scheduler.bind_runtime_context(context)
    state = scheduler.ledger.state.copy()
    domain = scheduler._full_device_domain(context)
    inventory = su.SpatialTensorInventory.from_runtime(context,domain,scheduler)
    stats = SimpleNamespace(fixed_core_count=16,preferred_ccg_mesh_shape=(4,4),is_placed=False,
        compiled_plan=SimpleNamespace(mesh_bounds=domain.ccg_tile_mesh.shape),validate_execution_shape=lambda shape:None)
    shapes = tuple(su.iter_spatial_mesh_shapes((4,4),8,domain.ccg_tile_mesh.shape))
    state.U[:] = np.random.default_rng(4).random(state.U.shape)
    state.B[:2,2:5] = True
    output = {"ccg_count":int(domain.ccg_tile_mesh.size),"shape_count":len(shapes),"repeats":repeats,"cases":{}}
    for label, local_count, dram_count in (("one_bank",1,0),("eight_dma",0,8),("all_endpoints",64,8)):
        workload, inputs = MeshDeviceCompiledWorkload(), []
        for local, count in ((True,local_count),(False,dram_count)):
            if not count:
                continue
            tensor = MeshTensorDescriptor((256,256),(32,32),torch.bfloat16)
            owners = list(domain.ccg_tile_mesh.flat)[:count] if local else list(domain.dma_ids)[:count]
            placement = context.plan_tensor_storage(tensor,owners,local=local)
            if placement is None:
                raise RuntimeError("Benchmark tensor does not fit its empty bank snapshot.")
            workload.add_tensor_stats(str(len(inputs)),tensor)
            workload.get_tensor_stats(tensor).place(placement)
            inputs.append(tensor)
        descriptor = SimpleNamespace(input_tensors=inputs)
        collect = lambda: su._input_bank_weights(workload,descriptor,inventory)
        weights, details = collect()
        distance = su.build_input_distance_map(state.spec,domain,weights)
        build = lambda: su.build_input_distance_map(state.spec,domain,weights)
        select = lambda: su.select_spatial_mesh(state,stats,domain,shapes,input_distance=distance)
        record = {"endpoints":details['endpoint_count'],"collect":timed(collect,repeats),"distance":timed(build,repeats)}
        state.weights = SpatialWeights(locality=0)
        record['selector_off'] = timed(select,repeats)
        state.weights = SpatialWeights(locality=1)
        record['selector_on'] = timed(select,repeats)
        record['total_on'] = timed(lambda:(collect(),build(),select()),repeats)
        # Profile separately so instrumentation cannot skew the wall-time samples above.
        profile = cProfile.Profile()
        profile.enable()
        for _ in range(repeats):
            select()
        profile.disable()
        entries = pstats.Stats(profile).stats
        record['profiled_prefix'] = {"calls_per_select":sum(v[1] for k,v in entries.items() if k[2]=='prefix')/repeats,
            "mean_cumulative_us":sum(v[3] for k,v in entries.items() if k[2]=='prefix')*1e6/repeats}
        output['cases'][label] = record
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=200)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error('--repeats must be positive')
    result = measure(args.repeats)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
