"""End-to-end fixed mapping and arrival-time scheduling for Spatial V4."""

import unittest

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.spatial import (
    SpatialCompiler, SpatialRuntime, SpatialScheduler,
)
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE


class SpatialV4Step7ValidationTest(unittest.TestCase):
    def _workload(self, device):
        source = MeshTensorDescriptor((96, 96), (32, 32), torch.bfloat16)
        output = MeshTensorDescriptor((96, 96), (32, 32), torch.bfloat16)
        compiler = SpatialCompiler(sizing_policy="largest_useful")
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, output))
        return compiler.compile(MeshDeviceDescriptor(device))

    def test_fixed_core_count_survives_full_mesh_concurrency(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        scheduler = SpatialScheduler(resize_for_ready_kernels=False)
        runtime = SpatialRuntime(device, scheduler=scheduler)
        for index in range(6):
            workload = self._workload(device)
            self.assertEqual(workload.get_kernel_stats("kernel.0").fixed_core_count, 9)
            runtime.submit(workload, workload_id=f"w{index}")

        self.assertEqual(runtime.run(collect_jobs=False), 6)
        invocations = [workload.kernel_log[0] for workload in runtime.workloads]
        self.assertTrue(all(invocation.compiled_kernel.fixed_core_count == 9
                            for invocation in invocations))
        # Capacity fallback may fill the remaining space without crossing the retained-area floor.
        self.assertTrue(all(5 <= invocation.placement.core_mesh.size <= 9
                            for invocation in invocations))
        initial = [invocation for invocation in invocations if invocation.dispatch_cycle == 0]
        self.assertGreater(len(initial), 1)
        self.assertLessEqual(sum(invocation.placement.core_mesh.size for invocation in initial),
                             device.get_ccg_tile_mesh().size)
        first_completion = min(invocation.completion_cycle for invocation in initial)
        self.assertTrue(all(invocation.dispatch_cycle >= first_completion
                            for invocation in invocations if invocation not in initial))
        self.assertEqual(sum(len(decision["kernels"]) for decision in runtime.decision_log), 6)
        self.assertFalse(scheduler.ledger.active_kernels)
        self.assertTrue(all(runtime._device_rt_context.ccg_kernel_vacancy.values()))

    def test_new_arrival_reschedules_while_another_kernel_runs(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        runtime = SpatialRuntime(device)
        runtime.submit(self._workload(device), arrival_cycle=0, workload_id="first")
        runtime.submit(self._workload(device), arrival_cycle=10, workload_id="second")

        self.assertEqual(runtime.run(collect_jobs=False), 2)
        first, second = (state.kernel_log[0] for state in runtime.workloads)
        self.assertGreater(first.completion_cycle, 10)
        self.assertEqual(second.dispatch_cycle, 10)
        self.assertEqual([record["cycle"] for record in runtime.decision_log],
                         [0, 10])
        self.assertEqual((first.placement.core_mesh.size,
                          second.placement.core_mesh.size), (9, 9))


if __name__ == "__main__":
    unittest.main()
