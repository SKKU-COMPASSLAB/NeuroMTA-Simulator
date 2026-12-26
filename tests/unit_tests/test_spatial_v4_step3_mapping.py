"""Read-only V4 candidate mapping versus the actual materialization path."""

from compiler_test_utils import bind_kernel_builder

import unittest

import numpy as np
import torch

from neuromta.system.hardware.base_accelerator import HostJob
from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext,
)
from neuromta.system.software.implementation.spatial import (
    SpatialCompiler, SpatialScheduler,
)
from neuromta.system.software.implementation.spatial_utils import (
    SpatialTensorInventory, _PhysicalTraffic,
    _collect_stage_bytes,
    prepare_spatial_kernel,
)
from neuromta.system.software.utils.descriptor import (
    MeshDeviceDescriptor, MeshKernelType, MeshTensorDescriptor,
)
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_CONV2D, MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR,
    MESH_KERNEL_MEMCOPY, MESH_KERNEL_POOL2D, MESH_KERNEL_REDUCTION,
    MESH_KERNEL_SDPA,
)
from neuromta.system.software.utils.runtime import MeshDeviceRuntime, MeshDeviceRuntimeWorkloadState
from neuromta.system.software.utils.runtime_utils import MeshDeviceRuntimeKernelMaterialzer, build_mesh_kernel
from neuromta.system.software.utils.scheduler import (
    MeshDeviceScheduler, MeshKernelAIStats, MeshSchedulingDomain,
)


def tensor(shape, tile, *, dram=False):
    result = MeshTensorDescriptor(shape, tile, torch.bfloat16)
    return result.to_device_memory() if dram else result


def descriptors():
    return {
        "linear": MESH_KERNEL_LINEAR(
            tensor((4, 8), (4, 4)), tensor((8, 8), (4, 4), dram=True),
            tensor((4, 8), (4, 4))),
        "conv2d": MESH_KERNEL_CONV2D(
            tensor((1, 4, 4, 4), (1, 1, 2, 4)),
            tensor((1, 1, 4, 4), (1, 1, 4, 4), dram=True),
            tensor((1, 4, 4, 4), (1, 1, 2, 4))),
        "maxpool": MESH_KERNEL_POOL2D(
            tensor((1, 4, 4, 4), (1, 1, 2, 4)),
            tensor((1, 4, 4, 4), (1, 1, 2, 4)),
            kernel_size=3, stride=1, padding=1, mode="max"),
        "sdpa": MESH_KERNEL_SDPA(
            tensor((1, 1, 8, 8), (1, 1, 4, 8)),
            tensor((1, 1, 8, 8), (1, 1, 4, 8), dram=True),
            tensor((1, 1, 8, 8), (1, 1, 4, 8), dram=True),
            tensor((1, 1, 8, 8), (1, 1, 4, 8)),
            q_chunk_size=4, kv_chunk_size=4, max_cores_per_head=2),
        "elementwise": MESH_KERNEL_ELEMENTWISE(
            tensor((4, 8), (4, 4), dram=True), tensor((4, 8), (4, 4))),
        "reduction": MESH_KERNEL_REDUCTION(
            tensor((4, 8), (4, 4), dram=True), tensor((4, 1), (4, 1))),
        "memcopy": MESH_KERNEL_MEMCOPY(
            tensor((4, 8), (4, 4), dram=True),
            tensor((4, 8), (4, 4), dram=True),
            src_traffic_bytes=17, dst_traffic_bytes=9),
    }


class SpatialV4Step3MappingTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        self.context = MeshAcceleratorRuntimeContext(self.device)
        self.scheduler = SpatialScheduler()
        self.scheduler.bind_runtime_context(self.context)
        self.materializer = bind_kernel_builder(self.scheduler, self.context)
        self.domain = MeshSchedulingDomain(
            "device", self.device.get_ccg_tile_mesh(),
            tuple(self.context.dma_tile_ids))
        self.descriptor = MeshDeviceDescriptor(self.device)

    def candidate(self, descriptor, *, manual_mesh=None, shape=None):
        compiler = SpatialCompiler(manual_ccg_tile_mesh=manual_mesh)
        compiler.add_kernel(descriptor)
        workload = compiler.compile(self.descriptor)
        stats = workload.get_kernel_stats("kernel.0")
        if manual_mesh is not None:
            mesh = manual_mesh
        else:
            height, width = shape or stats.preferred_ccg_mesh_shape
            mesh = self.domain.ccg_tile_mesh[:height, :width]
        inventory = SpatialTensorInventory.from_runtime(
            self.context, self.domain, self.scheduler)
        result = prepare_spatial_kernel(
            workload, stats, mesh, inventory, self.scheduler.ledger.state)
        return workload, stats, inventory, result

    def test_compiler_work_summary_is_preserved_without_core_pressure(self):
        descriptor = MESH_KERNEL_LINEAR(
            tensor((32, 32), (32, 32)), tensor((128, 32), (32, 32)), tensor((32, 128), (32, 32)))
        _, stats, _, result = self.candidate(descriptor, manual_mesh=self.domain.ccg_tile_mesh[:1, :1])
        self.assertEqual(sum(g._test_params["n_ops"] for g in stats.compiled_plan.iter_groups()), 2 * 4 * 32**3)
        self.assertFalse(hasattr(result.contribution, "core_ops"))
        self.assertFalse(hasattr(self.scheduler.ledger.state, "C"))

    def test_all_kernel_families_preserve_mapping_through_deferred_materialization(self):
        for name, descriptor in descriptors().items():
            with self.subTest(kernel=name):
                # Materialization commits physical ownership, so each family
                # needs its own empty runtime context.
                self.setUp()
                workload, stats, inventory, result = self.candidate(descriptor)
                self.assertIsNotNone(result)
                self.assertEqual(result.mesh.size, stats.fixed_core_count)
                # Candidate evaluation leaves both compiled metadata and live
                # CCG/bank vacancies untouched.
                self.assertFalse(stats.is_placed)
                self.assertTrue(all(self.context.ccg_kernel_vacancy.values()))
                self.assertTrue(all(not tensor_stats.is_placed
                                    for tensor_stats in workload.tensor_stats_map.values()))
                for owner, ranges in inventory.local_vacancy.items():
                    self.assertEqual(ranges, self.context.local_cache_vacancy[owner])
                for owner, ranges in inventory.device_vacancy.items():
                    self.assertEqual(ranges, self.context.device_memory_vacancy[owner])

                plan = MeshKernelAIStats(
                    0, result.mesh, result.tensor_plan.tensor_placements,
                    result.tensor_plan.allocated_banks,
                    result.tensor_plan.persistent_placements)
                self.assertTrue(MeshDeviceScheduler._commit_kernel_plan(
                    self.context, stats, plan, {}, domain=self.domain,
                    allowed_shapes=(tuple(result.mesh.shape),)))
                # Admission retains only the mapping; finalization creates the executor.
                self.assertFalse(hasattr(result, "kernel"))
                materializer = MeshDeviceRuntimeKernelMaterialzer(scheduler=self.scheduler)
                materializer.register_context(self.context)
                state = MeshDeviceRuntimeWorkloadState(name, workload)
                action = next(action for action in workload.main_actions if action.kernel_id == "kernel.0")
                self.scheduler._kernel_group_assignments[stats] = ((name, state.cursor, "kernel.0"), result.group_assignments)
                self.scheduler._prepare_scheduled_kernels(self.context, [(action, state)])
                actual = self.scheduler._prepared_kernels[stats][1]
                self.assertEqual(actual._test_params["group_assignments"], result.group_assignments)
                self.assertIsInstance(materializer.run_kernel(state, "kernel.0", domain=self.domain), HostJob)
                # Exact transfers are a diagnostic oracle, not the scheduler's input.
                traffic = _PhysicalTraffic(self.context, self.scheduler.ledger.spec)
                _collect_stage_bytes(actual, traffic)
                self.assertTrue(np.all(np.isfinite(result.contribution.noc_bytes)))
                self.assertTrue(np.all(result.contribution.noc_bytes >= 0))
                self.assertAlmostEqual(result.dma_write_bytes.sum(), traffic.writes.sum())

    def test_partial_memcopy_bytes_and_separate_service_types(self):
        workload, _, _, result = self.candidate(descriptors()["memcopy"])
        self.assertIsNotNone(result)
        self.assertEqual(result.dma_read_bytes.sum(), 17)
        self.assertEqual(result.dma_write_bytes.sum(), 9)
        self.assertEqual(result.contribution.dma_bytes.sum(), 26)
        # Compare the candidate's payload bytes with real simulator requests.
        runtime = MeshDeviceRuntime(self.device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        memory = self.device.mem_context.simulator
        self.assertEqual(memory._scheduled_read_bytes, 17)
        self.assertEqual(memory._scheduled_write_bytes, 9)

    def test_memcopy_dma_route_enters_spatial_pressure_only_via_noc(self):
        """Use mapped DMA traffic to check channel and routed-link accounting."""
        from neuromta.system.software.implementation.spatial_utils import SpatialContribution

        _, _, _, result = self.candidate(descriptors()["memcopy"])
        self.assertIsNotNone(result)
        contribution = result.contribution
        self.assertGreater(contribution.dma_bytes.sum(), 0)
        self.assertGreater(contribution.noc_bytes.sum(), 0)
        routed = self.scheduler.ledger.state.copy()
        routed.add_provisional(contribution)
        channel_only = self.scheduler.ledger.state.copy()
        channel_only.add_provisional(SpatialContribution(
            contribution.execution_id, contribution.owned_core_ids,
            np.zeros_like(contribution.noc_bytes), contribution.dma_bytes))
        self.assertFalse(hasattr(routed, "D"))
        self.assertGreater(routed.U.sum(), channel_only.U.sum())
        self.assertEqual(channel_only.U.sum(), 0)

    def test_parallel_fanout_counts_each_simulator_route_once(self):
        traffic = _PhysicalTraffic(self.context, self.scheduler.ledger.spec)
        source = self.scheduler.ledger.spec.ccg_ids[0]
        destinations = self.scheduler.ledger.spec.ccg_ids[-2:]
        expected = np.zeros_like(traffic.noc)
        direction = {"N": 0, "S": 1, "E": 2, "W": 3}
        icnt = self.device.icnt_context
        for destination in destinations:
            traffic.emit(source, destination, 11)
            for hop in icnt.simulator.get_xy_route(
                    icnt.core_id_to_coord(source),
                    icnt.core_id_to_coord(destination)):
                y, x = hop["src_coord"]
                expected[y, x, direction[hop["direction"]]] += 11
        np.testing.assert_array_equal(traffic.noc, expected)
        self.assertEqual(traffic.reads.sum(), 0)
        self.assertEqual(traffic.writes.sum(), 0)

    def test_committed_tensor_is_reused_without_moving_live_memory(self):
        descriptor = MESH_KERNEL_ELEMENTWISE(
            tensor((16, 16), (8, 8), dram=True),
            tensor((16, 16), (8, 8)))
        compiler = SpatialCompiler()
        compiler.add_kernel(descriptor)
        workload = compiler.compile(self.descriptor)
        stats = workload.get_kernel_stats("kernel.0")
        source_stats = workload.get_tensor_stats(descriptor.input_tensors[0])
        materializer = MeshDeviceRuntimeKernelMaterialzer(
            scheduler=self.scheduler)
        materializer.register_context(self.context)
        self.assertTrue(materializer.place_tensor_stats(source_stats))
        original = source_stats.tile_placement.copy()
        inventory = SpatialTensorInventory.from_runtime(
            self.context, self.domain, self.scheduler)
        height, width = stats.preferred_ccg_mesh_shape
        mesh = self.domain.ccg_tile_mesh[:height, :width]
        result = prepare_spatial_kernel(
            workload, stats, mesh, inventory, self.scheduler.ledger.state)
        self.assertIsNotNone(result)
        self.assertNotIn(source_stats, dict(result.tensor_plan.tensor_placements))
        self.assertEqual(source_stats.tile_placement, original)
        live_vacancy = {owner: list(ranges) for owner, ranges in
                        self.context.local_cache_vacancy.items()}
        inventory.reserve(result.tensor_plan)
        self.assertEqual(self.context.local_cache_vacancy, live_vacancy)
        self.assertEqual(source_stats.tile_placement, original)

    def test_equal_area_reshape_and_occupied_core(self):
        descriptor = MESH_KERNEL_ELEMENTWISE(
            tensor((64, 64), (16, 16)), tensor((64, 64), (16, 16)))
        compiler = SpatialCompiler()
        compiler.add_kernel(descriptor)
        workload = compiler.compile(self.descriptor)
        stats = workload.get_kernel_stats("kernel.0")
        from neuromta.system.software.utils.compiler_lib import runtime_mesh_shapes
        shapes = runtime_mesh_shapes(stats, stats.fixed_core_count, self.domain.ccg_tile_mesh.shape)
        self.assertGreater(len(shapes), 1)
        inventory = SpatialTensorInventory.from_runtime(
            self.context, self.domain, self.scheduler)
        for shape in shapes:
            height, width = shape
            mesh = self.domain.ccg_tile_mesh[:height, :width]
            result = prepare_spatial_kernel(
                workload, stats, mesh, inventory, self.scheduler.ledger.state)
            self.assertIsNotNone(result)
            self.assertEqual(result.contribution.owned_core_ids,
                             tuple(int(core_id) for core_id in mesh.flat))
        mesh = self.domain.ccg_tile_mesh[:stats.preferred_ccg_mesh_shape[0],
                                         :stats.preferred_ccg_mesh_shape[1]]
        self.context.ccg_kernel_vacancy[int(mesh.flat[0])] = False
        self.scheduler.ledger.rebuild(self.context)
        self.assertIsNone(prepare_spatial_kernel(
            workload, stats, mesh, inventory, self.scheduler.ledger.state))


if __name__ == "__main__":
    unittest.main()
