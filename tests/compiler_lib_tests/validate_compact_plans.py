"""Run the STEP 2 acceptance comparison against the STEP 1 descriptor suites.

This checks complete execution plans, not simulation cycles. Each distinct
descriptor is compared once; matching model entries reuse that comparison.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import pickle
import time

import torch

from neuromta.system.software.utils import compiler_lib
from tests.compiler_lib_tests import legacy_compiler_reference as compiler_utils
from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor
from scripts.experiments.analyze_compiler_patterns import model_graph, structural_key, synthetic_cases
from scripts.experiments.common.device_setup import create_device, DeviceConfigType
from test_elementwise_plan import ElementwisePlanTest, group_key


def validate(suite, output_dir):
    """Compare all Groups and metadata; record each completed descriptor entry."""
    torch.set_num_threads(1)
    device = create_device(DeviceConfigType.MEDIUM).initialize()
    target = MeshDeviceCompileTarget(MeshDeviceDescriptor(device))
    validator = ElementwisePlanTest()
    rows, checked = [], {}
    output_dir.mkdir(parents=True, exist_ok=True)
    # A failed rerun must not leave a prior successful summary beside new rows.
    (output_dir / "validation.json").unlink(missing_ok=True)
    with (output_dir / "checked.jsonl").open("w") as stream:

        def check(kind, name, descriptor):
            key = structural_key(descriptor)
            reused = key in checked
            if not reused:
                print(f"Compare {kind}/{name}: {descriptor.kernel_type.value}", flush=True)
                begin = time.perf_counter()
                plan = validator.assert_equivalent(descriptor, target)
                artifact = pickle.dumps(plan)
                restored = pickle.loads(artifact)
                for group_id in {0, plan.group_count // 2, plan.group_count - 1}:
                    validator.assertEqual(restored.group_call(group_id), plan.group_call(group_id))
                    validator.assertEqual(restored.group_metadata(group_id), plan.group_metadata(group_id))
                    validator.assertEqual(group_key(restored.materialize_group(group_id)), group_key(plan.materialize_group(group_id)))
                checked[key] = dict(groups=plan.group_count, programs=len(plan.programs), launches=len(plan.launches),
                    compact_pickle_bytes=len(artifact), comparison_seconds=time.perf_counter() - begin)
                del plan, restored, artifact
                gc.collect()
            row = dict(suite=kind, name=name, kind=descriptor.kernel_type.value,
                       descriptor_key=key, comparison_reused=reused, **checked[key])
            rows.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()

        if suite in ("synthetic", "all"):
            for name, descriptor in synthetic_cases().items():
                check("synthetic", name, descriptor)
        if suite in ("models", "all"):
            for kind in ("camera.det", "lane.seg", "driver.monitor"):
                graph = model_graph(kind, device)
                for name, stats in graph.kernel_stats_map.items():
                    check(kind, name, stats.kernel_desc)
                del graph
                gc.collect()
    result = dict(complete=True, suite=suite, entries=len(rows), distinct_descriptors=len(checked),
                  groups=sum(row["groups"] for row in rows), max_output_tiles=None, simulation_executed=False,
                  compiler_sha256=hashlib.sha256(Path(compiler_utils.__file__).read_bytes()).hexdigest(),
                  compact_compiler_sha256=hashlib.sha256(Path(compiler_lib.__file__).read_bytes()).hexdigest(),
                  hardware=dict(mesh=list(target.ccg_tile_mesh.shape), ld_buffer_size=target.ld_buffer_size,
                                st_buffer_size=target.st_buffer_size, compute_tile_shape=list(target.compute_tile_shape)),
                  kernels=rows)
    (output_dir / "validation.json").write_text(json.dumps(result, indent=2))
    print(f"Matched {len(rows)} entries, {len(checked)} distinct descriptors, {result['groups']} Groups.", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("synthetic", "models", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/compiler_step2_final"))
    args = parser.parse_args()
    validate(args.suite, args.output_dir)


if __name__ == "__main__":
    main()
