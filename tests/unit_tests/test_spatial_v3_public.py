"""Public selector and end-to-end V3 coverage for implementation STEP 8."""

from pathlib import Path
import unittest

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import spatial as public
from neuromta.system.software.implementation.spatial_v1 import spatial as v1
from neuromta.system.software.implementation.spatial_v2 import spatial as v2
from neuromta.system.software.implementation.spatial_v3 import spatial as v3
from neuromta.system.software.implementation.spatial_v4 import spatial as v4
from neuromta.system.software.implementation.spatial_v3.spatial_utils import (
    SpatialAdmissionPolicy, SpatialResourceSpec,
)
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor, MeshDeviceDescriptor
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_CONV2D, MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR,
    MESH_KERNEL_MEMCOPY, MESH_KERNEL_REDUCTION, MESH_KERNEL_SDPA,
)


def tensor(shape, tile, weight=False):
    result = MeshTensorDescriptor(shape, tile, torch.bfloat16)
    return result.as_weight() if weight else result


def cases():
    return {
        "linear": MESH_KERNEL_LINEAR(
            tensor((4, 8), (4, 4)), tensor((8, 8), (4, 4), True),
            tensor((4, 8), (4, 4))),
        "conv2d": MESH_KERNEL_CONV2D(
            tensor((1, 4, 4, 4), (1, 1, 2, 4)),
            tensor((1, 1, 4, 4), (1, 1, 4, 4), True),
            tensor((1, 4, 4, 4), (1, 1, 2, 4))),
        "sdpa": MESH_KERNEL_SDPA(
            tensor((1, 1, 8, 8), (1, 1, 4, 8)),
            tensor((1, 1, 8, 8), (1, 1, 4, 8), True),
            tensor((1, 1, 8, 8), (1, 1, 4, 8), True),
            tensor((1, 1, 8, 8), (1, 1, 4, 8)),
            q_chunk_size=4, kv_chunk_size=4, max_cores_per_head=2),
        "elementwise": MESH_KERNEL_ELEMENTWISE(
            tensor((4, 8), (4, 4), True), tensor((4, 8), (4, 4)),
            ops_per_element=1),
        "reduction": MESH_KERNEL_REDUCTION(
            tensor((4, 8), (4, 4), True), tensor((4, 1), (4, 1), True)),
        "memcopy": MESH_KERNEL_MEMCOPY(
            tensor((4, 8), (4, 4), True), tensor((4, 8), (4, 4), True)),
    }


def compile_kernel(device, descriptor):
    compiler = v3.SpatialCompiler()
    compiler.add_kernel(descriptor)
    return compiler.compile(MeshDeviceDescriptor(device))


class SpatialV3PublicTest(unittest.TestCase):
    def test_default_and_explicit_baseline_selectors(self):
        # The public default may be changed to run a baseline experiment.
        default = {1: v1, 2: v2, 3: v3, 4: v4}[public.USE_SPATIAL_RT_VERSION]
        self.assertIs(public.SpatialCompiler, default.SpatialCompiler)
        self.assertIs(public.SpatialScheduler, default.SpatialScheduler)
        self.assertIs(public.SpatialRuntime, default.SpatialRuntime)
        expected_exports = {
            "SpatialCompiler", "SpatialScheduler", "SpatialRuntime",
            "MeshFCFSScheduler", "MeshFRFCFSScheduler",
            "MeshRoundRobinScheduler",
        }
        if public.USE_SPATIAL_RT_VERSION == 4:
            expected_exports.update(("SpatialPolicy", "SpatialWeights"))
        self.assertEqual(set(public.__all__), expected_exports)
        for version, module in ((1, v1), (2, v2), (3, v3), (4, v4)):
            with self.subTest(version=version):
                selected = {
                    "USE_SPATIAL_RT_VERSION": version,
                    "__name__": "neuromta.system.software.implementation.spatial",
                    "__package__": "neuromta.system.software.implementation",
                }
                entry = Path(public.__file__)
                exec(compile(entry.read_text(), str(entry), "exec"), selected)
                self.assertIs(selected["SpatialCompiler"], module.SpatialCompiler)
                self.assertIs(selected["SpatialScheduler"], module.SpatialScheduler)
                self.assertIs(selected["SpatialRuntime"], module.SpatialRuntime)

    def test_all_six_categories_run_through_public_entry(self):
        for name, descriptor in cases().items():
            with self.subTest(kernel=name):
                device = MeshAccelerator(
                    **MeshAcceleratorConfig.medium()).initialize()
                scheduler = v3.SpatialScheduler(
                    candidate_window=2, decision_hook=lambda *_: None)
                runtime = v3.SpatialRuntime(device, scheduler=scheduler)
                runtime.submit(compile_kernel(device, descriptor), workload_id=name)
                self.assertEqual(runtime.run(collect_jobs=False), 1)
                self.assertTrue(runtime.workloads[0].is_completed)
                self.assertEqual(runtime.decision_log[0]["scheduler"],
                                 "SpatialScheduler")
                self.assertIn("score", runtime.decision_log[0])
                self.assertNotIn("benefit", runtime.decision_log[0])

    def test_collective_stall_can_exceed_compute_only_service(self):
        # Pin the fast compute rate needed by this communication-stall case.
        device = MeshAccelerator(**MeshAcceleratorConfig.medium(ccg_ops_per_seconds=4e12)).initialize()
        scheduler = v3.SpatialScheduler(
            admission_policy=SpatialAdmissionPolicy(
                lambda_pressure=0, mu_movement=0, seed_probe_budget=0))
        runtime = v3.SpatialRuntime(device, scheduler=scheduler)
        q, k, v, out = (tensor((1, 1, 8, 8), (1, 1, 4, 8))
                        for _ in range(4))
        runtime.submit(compile_kernel(device, MESH_KERNEL_SDPA(
            q, k, v, out, q_chunk_size=4, kv_chunk_size=4,
            max_cores_per_head=2)), workload_id="collective")
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        decision = scheduler.profile_log[0]
        usage = next(iter(
            scheduler._last_search_result.selected.placements.values())).usage
        clock_hz = SpatialResourceSpec.from_runtime(
            runtime._device_rt_context).clock_hz
        compute_service_cycles = usage.n_ops / usage.reference_work_per_second * clock_hz
        actual_cycles = scheduler.completion_profile[0]["actual_execution_cycles"]
        self.assertLess(decision["peak_noc_demand"], 1)
        self.assertLess(decision["peak_dma_demand"], 1)
        self.assertGreater(actual_cycles, 2 * compute_service_cycles)

    def test_actual_completion_replaces_one_running_kernel(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.medium(ccg_ops_per_seconds=4e12)).initialize()
        scheduler = v3.SpatialScheduler(
            admission_policy=SpatialAdmissionPolicy(
                lambda_pressure=0, mu_movement=0,
                window_cap=3, seed_probe_budget=0))
        runtime = v3.SpatialRuntime(device, scheduler=scheduler)

        def short_workload():
            return compile_kernel(device, MESH_KERNEL_ELEMENTWISE(
                tensor((1, 64), (1, 32)),
                tensor((1, 64), (1, 32)), ops_per_element=1))

        long_workload = compile_kernel(device, MESH_KERNEL_LINEAR(
            tensor((128, 128), (32, 32)),
            tensor((128, 128), (32, 32), True),
            tensor((128, 128), (32, 32))))
        runtime.submit(short_workload(), workload_id="a")
        runtime.submit(long_workload, workload_id="b")
        runtime.submit(short_workload(), arrival_cycle=20, workload_id="c")
        self.assertEqual(runtime.run(collect_jobs=False), 3)
        completions = {row["execution_id"].split("/")[0]: row["completion_cycle"]
                       for row in scheduler.completion_profile}
        self.assertLess(completions["a"], completions["c"])
        self.assertLess(completions["c"], completions["b"])
        replacement = [row for row in scheduler.profile_log if row["cycle"] == 20]
        self.assertEqual(len(replacement), 1)
        self.assertEqual(replacement[0]["running_kernel_ids"],
                         ("b/1/kernel.0",))
        self.assertEqual(replacement[0]["selected_kernel_ids"],
                         ("c/1/kernel.0",))
        self.assertFalse(scheduler._active_scopes)


if __name__ == "__main__":
    unittest.main()
