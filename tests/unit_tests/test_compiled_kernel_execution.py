"""Compiled buffer lifetimes, FlashAttention, folding, and strict runtime binding."""

from contextlib import ExitStack
import math
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromta.framework.profiler import CommandTracer
from neuromta.system.hardware.base_accelerator import HostJob
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from tests.compiler_lib_tests.legacy_runtime_reference import (
    CommandKind, BufferRegion, BufferScope, BufferAccess,
    TransferOperand, BufferOperand, flatten_tile_coord, unflatten_tile_index, kernel_tensor,
)

from tests.compiler_lib_tests import legacy_runtime_reference as compiler_utils
from neuromta.system.software.utils.compiler import MeshDeviceCompiledKernelStats
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshKernelType, MeshMemoryType, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_CONV2D, MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR,
    MESH_KERNEL_MEMCOPY, MESH_KERNEL_REDUCTION, MESH_KERNEL_SDPA,
)
from neuromta.system.software.utils.runtime_utils import MeshKernel, build_mesh_kernel
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


def tensor(shape, tile, *, dram=True):
    result = MeshTensorDescriptor(shape, tile, torch.bfloat16)
    return result.to_device_memory() if dram else result


def kernels():
    return {
        "linear": MESH_KERNEL_LINEAR(tensor((3, 17), (1, 4)), tensor((8, 17), (2, 4)),
                                      tensor((3, 8), (1, 2))),
        "conv2d": MESH_KERNEL_CONV2D(tensor((1, 5, 5, 4), (1, 1, 2, 2)),
                                     tensor((3, 3, 6, 2), (1, 1, 2, 2)),
                                     tensor((1, 3, 3, 6), (1, 1, 2, 2)), groups=2),
        "elementwise": MESH_KERNEL_ELEMENTWISE(tensor((3, 17), (1, 4)), tensor((3, 17), (1, 4))),
        "reduction": MESH_KERNEL_REDUCTION(tensor((3, 17), (1, 4)), tensor((3,), (1,))),
        "sdpa": MESH_KERNEL_SDPA(tensor((1, 4, 5, 7), (1, 1, 2, 4)),
                                 tensor((1, 2, 9, 7), (1, 1, 2, 4)),
                                 tensor((1, 2, 9, 7), (1, 1, 2, 4)),
                                 tensor((1, 4, 5, 7), (1, 1, 2, 4)),
                                 mask=tensor((1, 1, 5, 9), (1, 1, 2, 2)),
                                 is_causal=True, q_chunk_size=2, kv_chunk_size=2),
        "memcopy": MESH_KERNEL_MEMCOPY(tensor((3, 17), (1, 4)), tensor((3, 17), (1, 4)),
                                       src_traffic_bytes=47, dst_traffic_bytes=29),
    }


def compile_one(device, descriptor, *, manual=None):
    compiler = sequential.SequentialCompiler(manual_ccg_tile_mesh=manual)
    compiler.add_kernel(descriptor)
    workload = compiler.compile(MeshDeviceDescriptor(device))
    return workload, workload.get_kernel_stats("kernel.0")


class CompiledKernelExecutionTest(unittest.TestCase):
    def test_all_schedulers_execute_all_families_without_calling_compiler_helpers(self):
        combinations = ((sequential.SequentialRuntime, {}), (preemptive.PreemptiveRuntime, {}),
                        (virtual.VirtualRuntime, {}), (spatial.SpatialRuntime, {}))
        forbidden = ("compile_kernel_plan", "_general_units", "_sdpa_units", "_copy_units",
                     "select_sdpa_chunks", "contribution_tiles", "fragment_work", "_compile_command_group",
                     "_general_commands", "create_linear_mapping_requisites", "create_conv2d_mapping_requisites",
                     "create_elementwise_mapping_requisites", "create_reduction_mapping_requisites",
                     "select_kernel_mapping", "validate_compiled_plan")
        for runtime_type, options in combinations:
            for name, descriptor in kernels().items():
                with self.subTest(runtime=runtime_type.__module__, kernel=name):
                    device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                    workload, stats = compile_one(device, descriptor)
                    peer, peer_stats = compile_one(device, descriptor)
                    before = pickle.dumps(stats.compiled_plan)
                    runtime = runtime_type(device, **options)
                    runtime.submit(workload)
                    runtime.submit(peer)
                    with ExitStack() as guards:
                        for function in forbidden:
                            guards.enter_context(patch.object(compiler_utils, function, side_effect=AssertionError(function)))
                        guards.enter_context(patch.object(MeshDeviceCompiledKernelStats, "configure_mapping",
                                                         side_effect=AssertionError("runtime reconfiguration")))
                        self.assertEqual(runtime.run(collect_jobs=False), 2)
                    self.assertEqual(pickle.dumps(stats.compiled_plan), before)

    def test_all_compute_families_preserve_valid_work_and_output_coverage(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        for name, descriptor in kernels().items():
            with self.subTest(kernel=name):
                _, stats = compile_one(device, descriptor)
                nodes = [command for group in stats.compiled_plan.iter_groups() for command in group.iter_commands()]
                expected_ops = compiler_utils.kernel_work_and_io(descriptor)[1]
                self.assertEqual(sum(node.n_ops for node in nodes), expected_ops)
                if name != "memcopy":
                    outputs = [unflatten_tile_index(descriptor.output_tensors[0].tile_grid_shape, operand.tile.tile_index)
                               for node in nodes if node.kind == CommandKind.ST for operand in node.transfer_operands]
                    self.assertCountEqual(outputs, np.ndindex(*descriptor.output_tensors[0].tile_grid_shape))

    def test_fused_external_operand_is_loaded_without_becoming_a_bias(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        source = tensor((3, 17), (1, 4))
        weight = tensor((8, 17), (2, 4))
        intermediate = tensor((3, 8), (1, 2))
        residual = tensor((1, 8), (1, 2))
        output = tensor((3, 8), (1, 2))
        compiler = sequential.SequentialCompiler()
        compiler.add_kernel(MESH_KERNEL_LINEAR(source, weight, intermediate))
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE([intermediate, residual], output, ops_per_element=3))
        workload = compiler.compile(MeshDeviceDescriptor(device))
        self.assertEqual(len(workload.kernel_stats_map), 1)
        stats = workload.get_kernel_stats("kernel.0")
        self.assertEqual(stats.kernel_desc.base_input_count, 2)
        nodes = [command for group in stats.compiled_plan.iter_groups() for command in group.iter_commands()]
        self.assertEqual(sum(node.n_ops for node in nodes), 2 * 3 * 8 * 17 + 3 * 3 * 8)
        self.assertTrue(any(op.tile.tensor_index == 2 for node in nodes if node.kind == CommandKind.LD for op in node.transfer_operands))
        runtime = sequential.SequentialRuntime(device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)

    def test_inplace_pointwise_is_safe_but_cross_unit_view_aliases_are_rejected(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        root = tensor((4, 4), (2, 2))
        workload, _ = compile_one(device, MESH_KERNEL_ELEMENTWISE(root, root))
        runtime = sequential.SequentialRuntime(device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        view = tensor((4, 4), (2, 2)).bind_view(root, "permute", ((1, 0),))
        with self.assertRaisesRegex(ValueError, "Cross-group tensor aliases"):
            compile_one(device, MESH_KERNEL_ELEMENTWISE(view, root))

    def test_folding_unfolding_and_new_anchor_reuse_exactly_the_same_plan(self):
        descriptor = kernels()["linear"]
        device = MeshAccelerator(**MeshAcceleratorConfig.small(
            ccg_ld_buffer_size=64, ccg_st_buffer_size=128)).initialize()
        workload, stats = compile_one(device, descriptor, manual=device.get_ccg_tile_mesh()[:2, :1])
        original = pickle.dumps(stats.compiled_plan)
        for shape, anchor in (((1, 1), (0, 0)), ((2, 1), (0, 1)), ((2, 2), (0, 0)), ((4, 2), (0, 0))):
            with self.subTest(shape=shape, anchor=anchor):
                # Reset hardware state while retaining the same compiler artifact.
                runtime = sequential.SequentialRuntime(device)
                context = runtime._device_rt_context
                y, x = anchor
                mesh = device.get_ccg_tile_mesh()[y:y + shape[0], x:x + shape[1]]
                planned = runtime.kernel_materializer.scheduler._plan_tensor_placements(
                    context, workload, stats.kernel_desc, mesh, {})
                self.assertIsNotNone(planned)
                kernel = build_mesh_kernel(context, workload, stats, {stats.kernel_desc.kernel_type: MeshKernel},
                                           core_mesh=mesh, tensor_placements=dict(planned[0]))
                tracer = CommandTracer(device)
                job = HostJob()
                for kind, program in kernel.get_programs().items():
                    job.add_program(kind, program)
                job.device = device
                job.core_mesh = mesh
                job.dispatch()
                device.host_run_until(stop_condition=lambda: job.is_completed)
                operations = sum(command.kwargs["n_ops"] for slots in tracer.command_trace.values()
                                 for commands in slots.values() for command in commands if command.cmd_id == "compute")
                self.assertEqual(operations, compiler_utils.kernel_work_and_io(descriptor)[1])
                self.assertEqual(pickle.dumps(stats.compiled_plan), original)

    def test_compiled_fold_boundaries_and_ping_pong_hazards_are_enforced(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small(
            ccg_ld_buffer_size=64, ccg_st_buffer_size=128)).initialize()
        _, stats = compile_one(device, kernels()["linear"])
        plan = compiler_utils.expanded_reference(stats.compiled_plan)
        self.assertGreater(plan.group_count, 1)
        group = plan.materialize_group(0)
        self.assertTrue(any({entry.kind for entry in chunk.commands} == {CommandKind.LD, CommandKind.EX}
                            for chunk in group.chunks))
        self.assertTrue(any(ref.scope == BufferScope.STATE for command in group.iter_commands()
                            for ref in command.buffer_refs))
        # Put a consumer in its producer's chunk: type and alias checks reject it.
        from tests.compiler_lib_tests.legacy_runtime_reference import _CompiledCommandChunk
        first, second, *rest = group.chunks
        group.chunks = (_CompiledCommandChunk(first.chunk_type, first.commands + second.commands), *rest)
        group.slot_lifetimes = group._slot_lifetimes()
        with self.assertRaisesRegex(ValueError, "chunk type|different chunks"):
            compiler_utils.validate_compiled_plan(plan)

    def test_flash_attention_persistent_state_and_last_kv_consumer(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        _, stats = compile_one(device, kernels()["sdpa"])
        plan = stats.compiled_plan
        nodes = [command for group in plan.iter_groups() for command in group.iter_commands()]
        for group in plan.iter_groups():
            unit = tuple(group.iter_commands())
            query_loads = [node for node in unit if node.kind == CommandKind.LD
                           and node.buffer_refs and all(ref.scope == BufferScope.STATE for ref in node.buffer_refs)]
            self.assertEqual(len(query_loads), 1)
            loads = [(i, node) for i, chunk in enumerate(group.chunks)
                     for node in chunk.commands if node.kind == CommandKind.LD
                     and any(ref.scope == BufferScope.STREAM for ref in node.buffer_refs)]
            consumed = [i for i, chunk in enumerate(group.chunks) for node in chunk.commands
                        if node.kind == CommandKind.EX
                        and any(op.buffer.scope == BufferScope.STREAM and op.access == BufferAccess.READ
                                for op in node.buffer_operands)
                        and any(op.buffer.scope == BufferScope.STATE and op.buffer.region == BufferRegion.ST
                                and op.access == BufferAccess.READ_WRITE for op in node.buffer_operands)]
            self.assertEqual(len(consumed), len(loads))
            for block, (index, load) in enumerate(loads[2:], 2):
                self.assertLess(consumed[block - 2], index)
                self.assertTrue(all(ref.scope == BufferScope.STREAM for ref in load.buffer_refs))
            self.assertEqual(unit[-1].kind, CommandKind.ST)
        query, key = stats.kernel_desc.input_tensors[:2]
        pairs = query.shape[0] * query.shape[1] * sum(key.shape[2] - query.shape[2] + row + 1
                                                       for row in range(query.shape[2]))
        self.assertEqual(sum(node._test_params.get("valid_pairs", 0) for node in nodes), pairs)

    def test_capacity_failure_rolls_back_committed_resources(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        workload, stats = compile_one(device, kernels()["elementwise"])
        runtime = sequential.SequentialRuntime(device)
        runtime.submit(workload)
        context = runtime._device_rt_context
        before = dict(context.ccg_kernel_vacancy)
        buffers = dict(context.ld_buffer_ptrs)
        context.ld_buffer_ptrs = {core: (base, 1) for core, (base, _) in buffers.items()}
        with self.assertRaisesRegex(ValueError, "compiled requirements"):
            runtime.run(collect_jobs=False)
        self.assertFalse(runtime.kernel_materializer.scheduler._tensor_address_cache)
        self.assertEqual(context.ccg_kernel_vacancy, before)
        self.assertFalse(stats.is_placed)
        context.ld_buffer_ptrs = buffers
        self.assertEqual(runtime.run(collect_jobs=False), 1)

    def test_copy_modes_and_metadata_match_simulated_partial_bytes(self):
        for mode in ("gather", "range", "prefetch", "store", "empty"):
            with self.subTest(mode=mode):
                source = tensor((3, 17), (1, 4))
                destination = tensor((2, 9), (1, 4))
                metadata = tensor((1, 7), (1, 4))
                if mode == "gather":
                    descriptor = MESH_KERNEL_MEMCOPY(source, destination, metadata_inputs=[metadata], gather=True)
                elif mode == "range":
                    descriptor = MESH_KERNEL_MEMCOPY(source, destination, range_aware=True,
                                                     src_traffic_bytes=37, dst_traffic_bytes=25)
                elif mode == "prefetch":
                    descriptor = MESH_KERNEL_MEMCOPY(source, src_traffic_bytes=97)
                elif mode == "store":
                    descriptor = MESH_KERNEL_MEMCOPY(None, destination, dst_traffic_bytes=33)
                else:
                    descriptor = MESH_KERNEL_MEMCOPY(source, source, src_traffic_bytes=0, dst_traffic_bytes=0)
                device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                workload, stats = compile_one(device, descriptor)
                runtime = sequential.SequentialRuntime(device)
                runtime.submit(workload)
                from neuromta.system.software.utils import runtime_utils
                with patch.object(runtime_utils, "_materialize_mesh_kernel_job",
                                  wraps=runtime_utils._materialize_mesh_kernel_job) as materialized:
                    self.assertEqual(runtime.run(collect_jobs=False), 1)
                executed = materialized.call_args.args[2]
                reads = descriptor.get_required_kwargs("src_traffic_bytes") + sum(descriptor.get_required_kwargs("metadata_traffic_bytes"))
                writes = descriptor.get_required_kwargs("dst_traffic_bytes")
                logical_reads = sum(group._test_params["read_bytes"] for group in stats.compiled_plan.iter_groups())
                self.assertEqual(logical_reads, reads)
                physical_reads = sum(size for source_id, _, size in executed.iter_transfers()
                                     if source_id in runtime._device_rt_context.dma_tile_ids)
                self.assertEqual(device.mem_context.simulator._scheduled_read_bytes, physical_reads)
                self.assertEqual(device.mem_context.simulator._scheduled_write_bytes, writes)
                self.assertEqual(sum(node.n_ops for node in [command for group in stats.compiled_plan.iter_groups() for command in group.iter_commands()]), 0)


if __name__ == "__main__":
    unittest.main()
