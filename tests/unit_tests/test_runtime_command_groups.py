from tests.compiler_lib_tests.legacy_runtime_reference import expanded_reference
"""Runtime group placement and context-free parallel command execution."""

import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from neuromta.framework.profiler import CommandTracer
from neuromta.system.hardware.base_accelerator import HostJob
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import sequential
from tests.compiler_lib_tests.legacy_runtime_reference import (
    CommandKind, BufferRegion, BufferScope, BufferAccess,
    TransferOperand, BufferOperand, flatten_tile_coord, unflatten_tile_index, kernel_tensor,
)

from tests.compiler_lib_tests.legacy_runtime_reference import (
    CompiledKernelPlan, _CompiledCommand, _CompiledCommandGroup, _CompiledCommandChunk, _command_regions,
)
from neuromta.system.software.utils.descriptor import MeshKernelType, MeshMemoryType
from neuromta.system.software.utils.compiler import MeshDeviceCompiledTensorStats
from neuromta.system.software.utils.kernel import MESH_KERNEL_SDPA, MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_MEMCOPY
from neuromta.system.software.utils.runtime_utils import (
    _map_command_groups, build_mesh_kernel, _tensor_address_tables,
)
from test_compiled_kernel_execution import compile_one, kernels, tensor


class RuntimeGroupMappingTest(unittest.TestCase):
    def fake_kernel(self, groups, inputs):
        plan = CompiledKernelPlan(MeshKernelType.ELEMENTWISE, groups, mesh_bounds=(2, 4),
                                  ld_buffer_size=64, st_buffer_size=64,
                                  compute_tile_shape=(32, 32), input_count=len(inputs), output_count=0)
        stats = SimpleNamespace(compiled_plan=plan, kernel_desc=SimpleNamespace(input_tensors=inputs))
        stats.validate_execution_shape = lambda shape: self.assertTrue(plan.supports_shape(shape))
        return stats

    def groups(self, order):
        return tuple(_CompiledCommandGroup((_CompiledCommandChunk(0, (_CompiledCommand(CommandKind.EX, n_ops=1),)),),
                     input_regions={0: ((0, index), (1, 1), False),
                                    1: ((0, len(order) - index), (1, 1), False)}) for index in order)

    def placements(self, *types):
        return [SimpleNamespace(is_placed=True, mem_type=kind) for kind in types]

    def test_device_memory_reference_precedes_larger_local_tensor(self):
        groups = self.groups([2, 0, 3, 1])
        stats = self.fake_kernel(groups, [tensor((8, 8), (1, 1)), tensor((1, 4), (1, 1))])
        mesh = np.array([[10, 20, 30, 40], [80, 70, 60, 50]])
        bindings = self.placements(MeshMemoryType.LOCAL_CACHE, MeshMemoryType.DEVICE_MEMORY)
        assignment = _map_command_groups(stats, mesh, bindings)
        # Input 1 is DRAM despite being smaller; its region order is reversed.
        self.assertEqual([assignment[core] for core in (10, 20, 30, 40)], [(2,), (0,), (3,), (1,)])
        bindings[1].mem_type = MeshMemoryType.LOCAL_CACHE
        assignment = _map_command_groups(stats, mesh, bindings)
        self.assertEqual([assignment[core] for core in (10, 20, 30, 40)], [(1,), (3,), (0,), (2,)])

    def test_round_robin_snake_wrap_and_idle_cores(self):
        stats = self.fake_kernel(self.groups(range(10)), [tensor((1, 16), (1, 1)), tensor((1, 1), (1, 1))])
        mesh = np.array([[10, 20, 30, 40], [80, 70, 60, 50]])
        assignment = _map_command_groups(stats, mesh, self.placements(MeshMemoryType.LOCAL_CACHE, MeshMemoryType.LOCAL_CACHE))
        snake = (10, 20, 30, 40, 50, 60, 70, 80)
        self.assertEqual([assignment[core] for core in snake], [(0, 8), (1, 9), (2,), (3,), (4,), (5,), (6,), (7,)])
        self.assertCountEqual([group for ids in assignment.values() for group in ids], range(10))
        stats.compiled_plan.command_groups = tuple(stats.compiled_plan.iter_groups())[:1]
        assignment = _map_command_groups(stats, mesh, self.placements(MeshMemoryType.LOCAL_CACHE, MeshMemoryType.LOCAL_CACHE))
        self.assertEqual(sum(bool(ids) for ids in assignment.values()), 1)

    def test_missing_irregular_and_no_input_regions_are_deterministic(self):
        groups = list(self.groups(range(4)))
        groups[0].input_regions = {}
        groups[1].input_regions[0] = ((0, 0), (4, 4), True)
        stats = self.fake_kernel(groups, [tensor((4, 4), (1, 1)), tensor((1, 1), (1, 1))])
        assignment = _map_command_groups(stats, np.array([[9, 7, 3, 1]]),
                                         self.placements(MeshMemoryType.LOCAL_CACHE, MeshMemoryType.LOCAL_CACHE))
        # Conservative metadata uses its bounding box in the locality ordering.
        self.assertEqual(tuple(assignment.values()), ((1,), (2,), (3,), (0,)))
        stats.kernel_desc.input_tensors = []
        assignment = _map_command_groups(stats, np.array([[9, 7, 3, 1]]), [])
        self.assertEqual(tuple(assignment.values()), ((0,), (1,), (2,), (3,)))

    def test_sdpa_head_limit_and_command_artifact_immutability(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        original = kernels()["sdpa"]
        descriptor = MESH_KERNEL_SDPA(*original.input_tensors[:3], original.output_tensors[0],
                                      q_chunk_size=2, kv_chunk_size=2, max_cores_per_head=1)
        workload, stats = compile_one(device, descriptor)
        runtime = sequential.SequentialRuntime(device)
        mesh = device.get_ccg_tile_mesh()
        planned = runtime.kernel_materializer.scheduler._plan_tensor_placements(
            runtime._device_rt_context, workload, stats.kernel_desc, mesh, {})
        before = pickle.dumps(stats.compiled_plan)
        kernel = build_mesh_kernel(runtime._device_rt_context, workload, stats,
            runtime.kernel_materializer.mesh_kernel_class_map, core_mesh=mesh, tensor_placements=dict(planned[0]))
        heads = {}
        for core, groups in kernel._test_params["group_assignments"].items():
            for group_id in groups:
                key = stats.compiled_plan.materialize_group(group_id).scheduling_key
                heads.setdefault(key, set()).add(core)
        self.assertTrue(all(len(cores) <= 1 for cores in heads.values()))
        self.assertEqual(before, pickle.dumps(stats.compiled_plan))
        self.assertFalse({"device_rt_context", "workload", "kernel_stats"} & vars(kernel).keys())
        self.assertTrue(kernel._test_params["address_map"])
        for core, groups in kernel._test_params["group_assignments"].items():
            for group_id in groups:
                for index, command in enumerate(stats.compiled_plan.materialize_group(group_id).iter_commands()):
                    for operand in command.transfer_operands:
                        ref = operand.tile
                        self.assertIn(ref.tile_index, kernel._test_params["address_map"][ref.tensor_index])

    def test_sdpa_short_query_streams_do_not_concentrate_every_head_on_the_same_cores(self):
        groups = list(self.groups(range(12)))
        for index, group in enumerate(groups):
            group.scheduling_key = (0, index // 3)
        stats = self.fake_kernel(groups, [tensor((1, 32), (1, 1)), tensor((1, 1), (1, 1))])
        stats.compiled_plan.max_cores_per_head = 16
        assignment = _map_command_groups(stats, np.arange(8).reshape(2, 4),
                                         self.placements(MeshMemoryType.LOCAL_CACHE, MeshMemoryType.LOCAL_CACHE))
        self.assertEqual(sum(bool(groups) for groups in assignment.values()), 8)
        self.assertLessEqual(max(map(len, assignment.values())), 2)

    def test_access_metadata_is_root_based_and_bounded_by_tensor_rank(self):
        from tests.compiler_lib_tests.legacy_runtime_reference import TileRef, BufferRef
        root = tensor((8, 8), (1, 1))
        view = tensor((8, 8), (1, 1)).bind_view(root, "permute", ((1, 0),))
        command = _CompiledCommand(CommandKind.LD, transfer_operands=tuple((TransferOperand(ref, buffer) for ref, buffer in tuple(((TileRef(0, flatten_tile_coord((8, 8), (row, column))), BufferRef(BufferRegion.LD, 0, 2)) for row in range(8) for column in range(4))))))
        regions = _command_regions(SimpleNamespace(input_tensors=[view], output_tensors=[]), [command])
        self.assertEqual(regions, {0: ((0, 0), (4, 8), False)})
        self.assertLess(len(pickle.dumps(regions)), 100)

    def test_ex_commands_share_one_engine_while_group_boundaries_overlap(self):
        # Use actual compilation and execution, with a small LD slot forcing
        # multiple chunks. Boundary merging overlaps memory and EX while
        # independent EX commands retain a single physical compute lane.
        device = MeshAccelerator(**MeshAcceleratorConfig.small(
            ccg_ld_buffer_size=64, ccg_st_buffer_size=128)).initialize()
        mesh = device.get_ccg_tile_mesh()[:1, :1]
        workload, stats = compile_one(device, kernels()["linear"], manual=mesh)
        runtime = sequential.SequentialRuntime(device)
        context = runtime._device_rt_context
        planned = runtime.kernel_materializer.scheduler._plan_tensor_placements(context, workload, stats.kernel_desc, mesh, {})
        kernel = build_mesh_kernel(context, workload, stats, runtime.kernel_materializer.mesh_kernel_class_map,
                                  core_mesh=mesh, tensor_placements=dict(planned[0]))
        tracer = CommandTracer(device)
        job = HostJob()
        for kind, program in kernel.get_programs().items():
            job.add_program(kind, program)
        job.device, job.core_mesh = device, mesh
        job.dispatch()
        device.host_run_until(stop_condition=lambda: job.is_completed)
        core = int(mesh[0, 0])
        commands = [command for stream in tracer.command_trace[core].values() for command in stream]
        computes = [command for command in commands if command.cmd_id == "compute"]
        self.assertEqual(sum(command.kwargs["n_ops"] for command in computes),
                         sum(group._test_params["n_ops"] for group in stats.compiled_plan.iter_groups()))
        computes.sort(key=lambda command: command.issue_time)
        self.assertTrue(all(left.commit_time <= right.issue_time for left, right in zip(computes, computes[1:])))
        stores = [command for command in commands if command.cmd_id == "async_rpc_wait_rsp_msg"
                  and command.args[0].cmd_id == "dma_write_memory_batch"]
        # All original groups are preserved, while at least one boundary is
        # overlapped. EX commands still share one physical compute lane.
        self.assertEqual(len(stores), len(kernel._test_params["group_assignments"][core]))
        self.assertGreater(kernel._test_params["merge_summary"][core]["overlap_2"] + kernel._test_params["merge_summary"][core]["overlap_1"], 0)
        loads = [command for command in commands if command.cmd_id == "async_rpc_wait_rsp_msg"
                 and command.args[0].cmd_id == "dma_read_memory_batch"]
        self.assertTrue(any(compute.issue_time < load.commit_time and load.issue_time < compute.commit_time
                            for compute in computes for load in loads))
        self.assertEqual(tuple(kernel.get_programs()), ("commands",))


class TensorAddressReuseTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        self.runtime = sequential.SequentialRuntime(self.device)
        self.context = self.runtime._device_rt_context
        self.cache = self.runtime.kernel_materializer.scheduler._tensor_address_cache

    def prepare(self, descriptor=None):
        workload, stats = compile_one(self.device, kernels()["linear"] if descriptor is None else descriptor)
        h, w = stats.preferred_ccg_mesh_shape
        mesh = self.device.get_ccg_tile_mesh()[:h, :w]
        planned = self.runtime.kernel_materializer.scheduler._plan_tensor_placements(
            self.context, workload, stats.kernel_desc, mesh, {})
        return workload, stats, mesh, dict(planned[0])

    def bind(self, prepared, *, overrides=None, mesh=None):
        workload, stats, default_mesh, placements = prepared
        return build_mesh_kernel(self.context, workload, stats,
            self.runtime.kernel_materializer.mesh_kernel_class_map,
            core_mesh=default_mesh if mesh is None else mesh,
            tensor_placements=placements if overrides is None else overrides,
            tensor_address_cache=self.cache)

    @staticmethod
    def unique_tiles(stats):
        return {(kernel_tensor(stats.kernel_desc, op.tile.tensor_index), op.tile.tile_index)
                for group in stats.compiled_plan.iter_groups() for command in group.iter_commands()
                for op in command.transfer_operands}

    def test_one_resolution_per_unique_tile_across_all_groups_and_commands(self):
        prepared = self.prepare()
        workload, stats, _, _ = prepared
        original_plan = pickle.dumps(stats.compiled_plan)
        resolve = MeshDeviceCompiledTensorStats.resolve_tile
        with patch.object(MeshDeviceCompiledTensorStats, "resolve_tile", autospec=True, side_effect=resolve) as spy:
            kernel = self.bind(prepared)
        self.assertEqual(spy.call_count, len(self.unique_tiles(stats)))
        shared = {}
        duplicate = False
        for groups in kernel.bound_groups.values():
            for group in groups:
                for command in group:
                    if command.plan.kind != CommandKind.LD:
                        continue
                    for operand, bank in zip(command.plan.transfer_operands, command.transfer_regions):
                        ref = operand.tile
                        key = (ref.tensor_index, ref.tile_index)
                        if key in shared:
                            self.assertIs(bank, shared[key])
                            duplicate = True
                        shared[key] = bank
        self.assertTrue(duplicate)
        self.assertEqual(pickle.dumps(stats.compiled_plan), original_plan)

    def test_trial_copies_and_final_materialization_reuse_the_same_tables(self):
        prepared = self.prepare()
        workload, stats, mesh, placements = prepared
        first = self.bind(prepared)
        with patch.object(MeshDeviceCompiledTensorStats, "resolve_tile", side_effect=AssertionError("re-resolved")):
            copied = self.bind(prepared, overrides={key: value.copy() for key, value in placements.items()})
            for tensor_stats, placement in placements.items():
                tensor_stats.place(placement)
            stats.place(mesh)
            action = SimpleNamespace(kernel_id="kernel.0")
            state = SimpleNamespace(workload_id="reuse", cursor=0, compiled_workload=workload)
            self.runtime.kernel_materializer.scheduler._prepare_scheduled_kernels(self.context, [(action, state)])
            self.runtime.kernel_materializer.materialize_kernel(
                self.context, workload, stats, execution_key=("reuse", 0, "kernel.0"))
        self.assertIs(first._test_params["address_map"][0], copied._test_params["address_map"][0])

    def test_changed_placement_invalidates_only_that_tensor_and_keeps_old_kernel_valid(self):
        prepared = self.prepare()
        workload, stats, _, placements = prepared
        first = self.bind(prepared)
        source = workload.get_tensor_stats(stats.kernel_desc.input_tensors[0])
        changed = placements[source].copy()
        delta = 4096
        changed.base_offset += delta
        overrides = dict(placements)
        overrides[source] = changed
        old_table = first._test_params["address_map"][0]
        old_values = {coord: bank.addr for coord, bank in old_table.items()}
        resolve = MeshDeviceCompiledTensorStats.resolve_tile
        with patch.object(MeshDeviceCompiledTensorStats, "resolve_tile", autospec=True, side_effect=resolve) as spy:
            second = self.bind(prepared, overrides=overrides)
        self.assertEqual(spy.call_count, len(old_table))
        self.assertIsNot(old_table, second._test_params["address_map"][0])
        self.assertIs(first._test_params["address_map"][1], second._test_params["address_map"][1])
        self.assertEqual(old_values, {coord: bank.addr for coord, bank in old_table.items()})
        for coord, bank in second._test_params["address_map"][0].items():
            self.assertEqual(bank.addr, old_values[coord] + delta)
        self.assertEqual(len(self.cache), len(set(stats.kernel_desc.input_tensors + stats.kernel_desc.output_tensors)))

    def test_changing_core_reuses_tensor_addresses_but_rebinds_local_buffers(self):
        prepared = self.prepare()
        mesh = self.device.get_ccg_tile_mesh()
        first = self.bind(prepared, mesh=mesh[:1, :1])
        other_mesh = mesh[:1, 1:2]
        other = int(other_mesh[0, 0])
        base, size = self.context.ld_buffer_ptrs[other]
        self.context.ld_buffer_ptrs[other] = (base + 256, size)
        with patch.object(MeshDeviceCompiledTensorStats, "resolve_tile", side_effect=AssertionError("re-resolved")):
            second = self.bind(prepared, mesh=other_mesh)
        self.assertIs(first._test_params["address_map"][0], second._test_params["address_map"][0])
        left = next(command for group in next(iter(first.bound_groups.values())) for command in group
                    if command.plan.kind == CommandKind.LD and command._test_params["buffer_addresses"])
        right = next(command for group in next(iter(second.bound_groups.values())) for command in group
                     if command.plan.kind == CommandKind.LD and command._test_params["buffer_addresses"])
        self.assertEqual(right._test_params["buffer_addresses"][0] - left._test_params["buffer_addresses"][0], 256)

    def test_view_addresses_and_geometry_changes_have_separate_cache_versions(self):
        root = tensor((4, 4), (1, 1))
        view = tensor((4, 4), (1, 1)).bind_view(root, "permute", ((1, 0),))
        prepared = self.prepare(MESH_KERNEL_ELEMENTWISE([root, view], tensor((4, 4), (1, 1))))
        kernel = self.bind(prepared)
        self.assertEqual(kernel._test_params["address_map"][0][6].addr, kernel._test_params["address_map"][1][9].addr)
        self.assertIsNot(kernel._test_params["address_map"][0], kernel._test_params["address_map"][1])
        previous = kernel._test_params["address_map"][1]
        view.bind_view(root, "permute", ((0, 1),))
        stats = MeshDeviceCompiledTensorStats(view).place(prepared[3][prepared[0].get_tensor_stats(view)])
        updated = _tensor_address_tables([stats], self.cache)[0]
        self.assertEqual(updated, {})
        self.assertIsNot(updated, previous)
        self.assertTrue(previous)

    def test_partial_transfers_apply_offsets_and_validate_them_even_on_cache_hits(self):
        prepared = self.prepare(MESH_KERNEL_MEMCOPY(
            tensor((3, 17), (1, 4)), tensor((2, 9), (1, 4)),
            range_aware=True, src_traffic_bytes=37, dst_traffic_bytes=25))
        kernel = self.bind(prepared)
        for groups in kernel.bound_groups.values():
            for group in groups:
                for command in group:
                    for operand, bank in zip(command.plan.transfer_operands, command.transfer_regions):
                        ref = operand.tile
                        source = kernel._test_params["address_map"][ref.tensor_index][ref.tile_index]
                        self.assertEqual(bank.addr, source.addr + operand.tensor_byte_offset)
                        self.assertEqual(bank.size, operand.buffer.size)
        prepared[1]._compiled_plan = expanded_reference(prepared[1].compiled_plan)
        command = next(command for group in tuple(prepared[1].compiled_plan.iter_groups())
                       for command in group.iter_commands() if command.kind == CommandKind.LD and command.transfer_operands)
        for operand in command.transfer_operands:
            operand.tensor_byte_offset = 10**6
        with self.assertRaisesRegex(ValueError, "exceeds its tensor tile"):
            self.bind(prepared)

    def test_release_and_workload_completion_retire_the_cache(self):
        descriptor = kernels()["linear"]
        descriptor.input_tensors[1].as_weight()
        prepared = self.prepare(descriptor)
        self.bind(prepared)
        self.assertTrue(self.cache)
        self.runtime.kernel_materializer.release_workload_bindings(prepared[0])
        self.assertFalse(self.cache)
        self.runtime.submit(prepared[0])
        self.assertEqual(self.runtime.run(collect_jobs=False), 1)
        self.assertFalse(self.cache)
        # Address-cache retirement does not deallocate a resident weight.
        self.assertTrue(prepared[0].get_tensor_stats(descriptor.input_tensors[1]).is_placed)

    def test_tensor_release_and_scheduler_reset_do_not_mutate_existing_tables(self):
        prepared = self.prepare()
        kernel = self.bind(prepared)
        stats = prepared[0].get_tensor_stats(prepared[1].kernel_desc.input_tensors[0])
        stats.place(prepared[3][stats])
        table = kernel._test_params["address_map"][0]
        expected = dict(table)
        # Planning reserves no memory; reserve this tensor before testing its
        # normal release path against the real allocator.
        self.context.reserve_tensor_storage(prepared[3][stats])
        self.runtime.kernel_materializer.release_tensor_stats(stats)
        self.assertNotIn(stats.tensor_desc, self.cache)
        self.assertEqual(table, expected)
        self.runtime.kernel_materializer.scheduler.reset()
        self.assertFalse(self.cache)
        self.assertEqual(table, expected)


if __name__ == "__main__":
    unittest.main()
