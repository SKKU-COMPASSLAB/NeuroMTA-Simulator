"""Fixed-placement metadata and simulator-transfer checks for V3 STEP 2."""

from compiler_test_utils import target_workload

import unittest

import numpy as np
import torch

from neuromta.framework.profiler import CommandTracer
from neuromta.system.hardware.base_accelerator import HostJob
from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext,
)
from neuromta.system.software.implementation.spatial_v3.spatial_utils import (
    _shadow_kernel, build_kernel_spec, prepare_placement, snapshot_base_context,
)
from neuromta.system.software.utils.compiler import MeshDeviceCompiledWorkload, MeshDeviceCompiledTensorStats
from neuromta.system.software.utils.descriptor import MeshMemoryBankDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_CONV2D, MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR,
    MESH_KERNEL_MEMCOPY, MESH_KERNEL_REDUCTION, MESH_KERNEL_SDPA,
)
from neuromta.system.software.utils.scheduler import MeshSchedulingContext, MeshSchedulingDomain


def _tensor(shape, tile, *, dram=False):
    tensor = MeshTensorDescriptor(shape, tile, torch.bfloat16)
    return tensor.as_weight() if dram else tensor


def _cases():
    return {
        "linear": MESH_KERNEL_LINEAR(
            _tensor((4, 8), (4, 4)), _tensor((8, 8), (4, 4), dram=True),
            _tensor((4, 8), (4, 4))),
        "conv2d": MESH_KERNEL_CONV2D(
            _tensor((1, 4, 4, 4), (1, 1, 2, 4)),
            _tensor((1, 1, 4, 4), (1, 1, 4, 4), dram=True),
            _tensor((1, 4, 4, 4), (1, 1, 2, 4))),
        "sdpa": MESH_KERNEL_SDPA(
            _tensor((1, 1, 8, 8), (1, 1, 4, 8)),
            _tensor((1, 1, 8, 8), (1, 1, 4, 8), dram=True),
            _tensor((1, 1, 8, 8), (1, 1, 4, 8), dram=True),
            _tensor((1, 1, 8, 8), (1, 1, 4, 8)),
            q_chunk_size=4, kv_chunk_size=4, max_cores_per_head=2),
        "elementwise": MESH_KERNEL_ELEMENTWISE(
            _tensor((4, 8), (4, 4), dram=True),
            _tensor((4, 8), (4, 4)), ops_per_element=1),
        "reduction": MESH_KERNEL_REDUCTION(
            _tensor((4, 8), (4, 4), dram=True),
            _tensor((4, 1), (4, 1), dram=True)),
        "memcopy": MESH_KERNEL_MEMCOPY(
            _tensor((4, 8), (4, 4), dram=True),
            _tensor((4, 8), (4, 4), dram=True)),
    }


class SpatialV3MappingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()

    def _prepare(self, descriptor, *, device=None, mesh_width=1, tensor_policy="auto",
                 placed_stats=(), persistent=None):
        device = self.device if device is None else device
        runtime = MeshAcceleratorRuntimeContext(device)
        domain = MeshSchedulingDomain("device", device.get_ccg_tile_mesh(), tuple(runtime.dma_tile_ids))
        workload = MeshDeviceCompiledWorkload()
        for index, tensor in enumerate(dict.fromkeys(descriptor.input_tensors + descriptor.output_tensors)):
            workload.add_tensor_stats(f"tensor_{index}", tensor)
        workload.add_kernel_stats("kernel", descriptor)
        base = snapshot_base_context(
            runtime, MeshSchedulingContext(device.timestamp, (), ()), {},
            committed_tensor_stats=placed_stats, persistent_state_placements=persistent or {},
        )
        spec = build_kernel_spec("execution", target_workload(workload, runtime), "kernel", runtime, domain,
                                 base_context=base, persistent_state_placements=persistent)
        mesh = domain.ccg_tile_mesh[:1, :mesh_width]
        placement = prepare_placement(spec, mesh, runtime, base.copy_for_window(),
                                      tensor_policy=tensor_policy)
        return runtime, workload, spec, placement

    def test_all_six_categories_have_fixed_legal_mapping(self):
        for name, descriptor in _cases().items():
            with self.subTest(kind=name):
                _, workload, spec, placement = self._prepare(
                    descriptor, mesh_width=1 if name in ("reduction", "memcopy") else 2)
                self.assertIsNotNone(placement)
                self.assertGreater(spec.n_ops, 0)
                self.assertEqual(spec.n_ccg_req, spec.n_ccg_cap)
                self.assertGreaterEqual(spec.n_ccg_cap, placement.mesh.size)
                self.assertEqual(placement.usage.n_ops, spec.n_ops)
                self.assertGreater(placement.usage.reference_work_per_second, 0)
                self.assertGreater(placement.usage.total_dma_bytes, 0)
                self.assertGreater(placement.usage.noc_byte_hops, 0)
                self.assertTrue(0 < placement.usage.eta <= 1)
                self.assertFalse(any(stats.is_placed for stats in workload.tensor_stats_map.values()))
                self.assertFalse(workload.get_kernel_stats("kernel").is_placed)
                if name == "memcopy":
                    self.assertEqual(placement.usage.arithmetic_intensity, 1)
                    self.assertEqual(spec.n_ccg_cap, 1)

    def test_static_request_and_placement_dependent_traffic(self):
        descriptor = _cases()["elementwise"]
        _, _, spec, local = self._prepare(descriptor, mesh_width=1, tensor_policy="local")
        _, _, _, dram = self._prepare(descriptor, mesh_width=1, tensor_policy="dram")
        self.assertEqual(spec.n_ccg_req, 2)  # low AI never forces one tile
        self.assertEqual(local.usage.total_dma_bytes, 0)
        self.assertGreater(dram.usage.total_dma_bytes, 0)
        self.assertEqual(local.usage.n_ops, dram.usage.n_ops)
        self.assertEqual(local.usage.arithmetic_intensity, float("inf"))
        _, _, same_spec, two_cores = self._prepare(descriptor, mesh_width=2,
                                                   tensor_policy="dram")
        self.assertEqual(same_spec.n_ccg_req, spec.n_ccg_req)
        self.assertNotEqual(float(two_cores.usage.noc_byte_hops),
                            float(dram.usage.noc_byte_hops))

    def test_committed_view_location_is_fixed(self):
        device = self.device
        runtime = MeshAcceleratorRuntimeContext(device)
        owner = _tensor((4, 8), (4, 4), dram=True)
        view = _tensor((4, 8), (4, 4)).bind_view(owner, "reshape")
        output = _tensor((4, 8), (4, 4))
        descriptor = MESH_KERNEL_ELEMENTWISE(view, output)
        workload = MeshDeviceCompiledWorkload()
        for index, tensor in enumerate((owner, view, output)):
            workload.add_tensor_stats(f"t{index}", tensor)
        workload.add_kernel_stats("kernel", descriptor)
        owner_stats = workload.get_tensor_stats(owner)
        storage = runtime.plan_tensor_storage(owner, list(runtime.dma_tile_ids), local=False)
        runtime.reserve_tensor_storage(storage)
        owner_stats.place(storage)
        reserved = [(bank.owner_id, bank.addr, bank.size) for bank in storage.iter_allocations()]
        domain = MeshSchedulingDomain("device", device.get_ccg_tile_mesh(), tuple(runtime.dma_tile_ids))
        base = snapshot_base_context(runtime, MeshSchedulingContext(device.timestamp, (), ()), {},
                                     committed_tensor_stats=(owner_stats,),
                                     persistent_state_placements={})
        spec = build_kernel_spec("execution", target_workload(workload, runtime), "kernel", runtime, domain,
                                 base_context=base)
        # Live mutation after the event must not rewrite the frozen view map.
        owner_stats.tile_placement.base_offset += 128
        placement = prepare_placement(spec, domain.ccg_tile_mesh[:1, :2],
                                      runtime, base.copy_for_window(), tensor_policy="local")
        view_map = dict(placement.tensor_plan.tensor_placements)[workload.get_tensor_stats(view)]
        self.assertEqual(MeshDeviceCompiledTensorStats(view).place(view_map)[(0, 0)].addr, reserved[0][1])
        self.assertEqual(placement.usage.total_dma_bytes, 64)

    def test_later_stage_reloads_are_charged_again(self):
        # One CCG cannot retain all reduction tiles in its two small LD slots.
        # The shared input is therefore fetched again for a later output tile.
        device = MeshAccelerator(**MeshAcceleratorConfig.medium(
            ccg_ld_buffer_size=2048, ccg_st_buffer_size=2048)).initialize()
        source = _tensor((8, 128), (8, 8), dram=True)
        weight = _tensor((16, 128), (8, 8), dram=True)
        output = _tensor((8, 16), (8, 8))
        descriptor = MESH_KERNEL_LINEAR(source, weight, output)
        runtime, _, spec, placement = self._prepare(descriptor, device=device)
        unique_input_bytes = (
            source.get_n_tiles() * source.get_tile_size()
            + weight.get_n_tiles() * weight.get_tile_size())
        self.assertGreater(placement.usage.total_dma_bytes, unique_input_bytes)
        kernel = _shadow_kernel(spec, placement.mesh, placement.tensor_plan, runtime)
        tracer = CommandTracer(device)
        job = HostJob()
        for slot, program in kernel.get_programs().items():
            job.add_program(slot, program)
        job.device = device
        job.core_mesh = placement.mesh
        job.dispatch()
        device.host_run_until(stop_condition=lambda: job.is_completed)
        actual_dma_bytes = sum(
            len(command.kwargs["addrs"]) * command.kwargs["size"]
            for slots in tracer.command_trace.values()
            for commands in slots.values()
            for command in commands
            if command.cmd_id == "_dma_lightweight_batch_request_handle")
        self.assertEqual(actual_dma_bytes, placement.usage.total_dma_bytes)

    def test_persistent_view_reuses_committed_storage(self):
        device = self.device
        runtime = MeshAcceleratorRuntimeContext(device)
        owner = _tensor((4, 8), (4, 4), dram=True).as_persistent("state")
        view = _tensor((4, 8), (4, 4)).bind_view(owner, "reshape")
        output = _tensor((4, 8), (4, 4))
        descriptor = MESH_KERNEL_ELEMENTWISE(view, output)
        workload = MeshDeviceCompiledWorkload()
        for index, tensor in enumerate((owner, view, output)):
            workload.add_tensor_stats(f"p{index}", tensor)
        workload.add_kernel_stats("kernel", descriptor)
        owner_stats = workload.get_tensor_stats(owner)
        storage = runtime.plan_tensor_storage(owner, list(runtime.dma_tile_ids), local=False)
        runtime.reserve_tensor_storage(storage)
        owner_stats.place(storage)
        reserved = [(bank.owner_id, bank.addr, bank.size) for bank in storage.iter_allocations()]
        domain = MeshSchedulingDomain("device", device.get_ccg_tile_mesh(),
                                      tuple(runtime.dma_tile_ids))
        base = snapshot_base_context(runtime, MeshSchedulingContext(device.timestamp, (), ()), {},
                                     committed_tensor_stats=(owner_stats,),
                                     persistent_state_placements={"state": owner_stats})
        spec = build_kernel_spec("execution", target_workload(workload, runtime), "kernel", runtime, domain,
                                 base_context=base,
                                 persistent_state_placements={"state": owner_stats})
        placement = prepare_placement(spec, domain.ccg_tile_mesh[:1, :2],
                                      runtime, base.copy_for_window())
        view_stats = workload.get_tensor_stats(view)
        view_map = dict(placement.tensor_plan.tensor_placements)[view_stats]
        self.assertEqual(MeshDeviceCompiledTensorStats(view).place(view_map)[(0, 0)].addr, reserved[0][1])
        self.assertEqual(placement.tensor_plan.persistent_placements, ())
        self.assertEqual(placement.usage.total_dma_bytes, owner.get_n_tiles() * owner.get_tile_size())

    def test_preplaced_mesh_is_fixed_and_memcopy_partial_forms_work(self):
        descriptor = _cases()["elementwise"]
        runtime = MeshAcceleratorRuntimeContext(self.device)
        domain = MeshSchedulingDomain("device", self.device.get_ccg_tile_mesh(),
                                      tuple(runtime.dma_tile_ids))
        workload = MeshDeviceCompiledWorkload()
        for index, tensor in enumerate(descriptor.input_tensors + descriptor.output_tensors):
            workload.add_tensor_stats(f"t{index}", tensor)
        workload.add_kernel_stats("kernel", descriptor)
        fixed_mesh = domain.ccg_tile_mesh[:1, :2]
        workload.get_kernel_stats("kernel").place(fixed_mesh)
        base = snapshot_base_context(runtime, MeshSchedulingContext(self.device.timestamp, (), ()), {},
                                     committed_tensor_stats=(), persistent_state_placements={})
        spec = build_kernel_spec("execution", target_workload(workload, runtime), "kernel", runtime, domain,
                                 base_context=base)
        self.assertEqual(spec.min_ccg, 2)
        self.assertIsNone(prepare_placement(spec, fixed_mesh[:1, :1], runtime,
                                            base.copy_for_window()))
        self.assertIsNotNone(prepare_placement(spec, fixed_mesh, runtime,
                                               base.copy_for_window()))

        for source_only in (True, False):
            tensor = _tensor((4, 8), (4, 4), dram=True)
            partial = MESH_KERNEL_MEMCOPY(
                src=tensor if source_only else None,
                dst=None if source_only else tensor)
            _, _, copy_spec, placement = self._prepare(partial)
            self.assertEqual(copy_spec.n_ops, tensor.get_numel())
            self.assertGreater(placement.usage.total_dma_bytes, 0)

    def test_simulator_transfer_trace_matches_directed_bytes(self):
        # Execute each detached fixed placement. This compares the actual
        # command stream with the bytes and directions charged by the mapper.
        for name, descriptor in _cases().items():
            with self.subTest(kind=name):
                device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
                runtime, _, kernel_spec, placement = self._prepare(
                    descriptor, device=device,
                    mesh_width=1 if name in ("reduction", "memcopy") else 2)
                kernel = _shadow_kernel(kernel_spec, placement.mesh,
                                        placement.tensor_plan, runtime)
                tracer = CommandTracer(device)
                job = HostJob()
                for slot, program in kernel.get_programs().items():
                    job.add_program(slot, program)
                job.device = device
                job.core_mesh = placement.mesh
                job.dispatch()
                device.host_run_until(stop_condition=lambda: job.is_completed)

                noc = np.zeros_like(placement.usage.noc_bytes)
                reads = np.zeros_like(placement.usage.dma_read_bytes)
                writes = np.zeros_like(placement.usage.dma_write_bytes)
                physical = runtime.device.mem_context
                dma_services = {
                    tile_id: index for index, service_id in
                    enumerate(sorted({physical.get_instance_id_with_dma_id(dma_id)
                                      for dma_id in runtime.dma_tile_ids}))
                    for tile_id in (physical.get_dma_id_with_instance_id(service_id),)
                }

                def route(source, destination, size):
                    y, x = device.icnt_context.core_id_to_coord(source)
                    dy, dx = device.icnt_context.core_id_to_coord(destination)
                    while x != dx:
                        step = 1 if dx > x else -1
                        noc[y, x, 2 if step > 0 else 3] += size
                        x += step
                    while y != dy:
                        step = 1 if dy > y else -1
                        noc[y, x, 1 if step > 0 else 0] += size
                        y += step

                for core_id, slots in tracer.command_trace.items():
                    for commands in slots.values():
                        for command in commands:
                            if command.cmd_id == "_icnt_data_transfer_handle":
                                route(command.kwargs["src_core_id"],
                                      command.kwargs["dst_core_id"],
                                      command.kwargs["data_size"])
                            elif command.cmd_id == "_icnt_data_transfer_batch_handle":
                                for source, destination, size, _ in command.args[0]:
                                    route(source, destination, size)
                            elif command.cmd_id == "_dma_lightweight_batch_request_handle":
                                index = dma_services[core_id]
                                (writes if command.kwargs["is_write"] else reads)[index] += (
                                    len(command.kwargs["addrs"]) * command.kwargs["size"])
                np.testing.assert_array_equal(noc, placement.usage.noc_bytes)
                np.testing.assert_array_equal(reads, placement.usage.dma_read_bytes)
                np.testing.assert_array_equal(writes, placement.usage.dma_write_bytes)


if __name__ == "__main__":
    unittest.main()
