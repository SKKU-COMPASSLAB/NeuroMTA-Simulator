"""Static padding address coverage and affine/activation graph contracts."""

import math
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import (
    MeshDeviceRuntimeContext, mesh_tensor, mesh_pad, mesh_batch_norm_inference,
    mesh_relu6, mesh_hard_sigmoid, mesh_hard_swish,
)
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from neuromta.system.software.utils import compiler_lib as lib
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor, MeshDeviceDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_MEMCOPY


def target(ld=64, st=64, alignment=1):
    return SimpleNamespace(ld_buffer_size=ld, st_buffer_size=st, ld_slot_size=ld // 2,
                           st_slot_size=st // 2, buffer_alignment=alignment,
                           ccg_tile_mesh=np.arange(4).reshape(2, 2), compute_tile_shape=(32, 32))


class StaticPrimitivesTest(unittest.TestCase):
    def assert_padding(self, shape, tile, padding, *, output_tile=None, architecture=None, source=None, input_values=None):
        source = MeshTensorDescriptor(shape, tile, torch.float32) if source is None else source
        output_shape = tuple(size + before + after for size, (before, after) in zip(shape, padding))
        output = MeshTensorDescriptor(output_shape, tile if output_tile is None else output_tile, torch.float32)
        descriptor = MESH_KERNEL_MEMCOPY(source, output, operation="pad", padding=padding, value=-3)
        plan = lib.compile_kernel_plan(descriptor, architecture or target())
        before = pickle.dumps(plan)
        input_values = np.arange(math.prod(shape)).reshape(shape) if input_values is None else input_values
        expected = np.pad(input_values, padding, constant_values=-3)
        seen, read_elements = set(), 0
        for group_id in range(plan.group_count):
            group = plan.materialize_group(group_id)
            self.assertEqual(list(plan.output_tile_indices(group_id)), [group_id])
            source_values, result_values = None, None
            group_reads = group_writes = 0
            for command in group.iter_commands():
                if command.kind == lib.CommandKind.LD:
                    operand, = command.transfer_operands
                    self.assertLessEqual(operand.tensor_byte_offset + operand.buffer.size, source.get_tile_size())
                    tile_coord = source.map_tile_coord_to_storage(lib._coord(operand.tile.tile_index, source.tile_grid_shape))
                    root = source.storage_desc
                    source_values = []
                    for byte in range(operand.tensor_byte_offset, operand.tensor_byte_offset + operand.buffer.size, 4):
                        local = lib._coord(byte // 4, root.tile_shape)
                        coord = tuple(index * size + offset for index, size, offset in zip(tile_coord, root.tile_shape, local))
                        self.assertTrue(all(index < size for index, size in zip(coord, root.shape)))
                        source_values.append(np.ravel_multi_index(coord, root.shape))
                    group_reads += operand.buffer.size
                elif command.kind == lib.CommandKind.EX:
                    write = next(op.buffer for op in command.buffer_operands if op.access == lib.BufferAccess.WRITE)
                    result_values = source_values if any(op.access == lib.BufferAccess.READ for op in command.buffer_operands) else [-3] * (write.size // 4)
                else:
                    operand, = command.transfer_operands
                    self.assertLessEqual(operand.tensor_byte_offset + operand.buffer.size, output.get_tile_size())
                    tile_coord = lib._coord(operand.tile.tile_index, output.tile_grid_shape)
                    for offset, byte in enumerate(range(operand.tensor_byte_offset, operand.tensor_byte_offset + operand.buffer.size, 4)):
                        local = lib._coord(byte // 4, output.tile_shape)
                        coord = tuple(index * size + pos for index, size, pos in zip(tile_coord, output.tile_shape, local))
                        self.assertNotIn(coord, seen)
                        self.assertEqual(result_values[offset], expected[coord])
                        seen.add(coord)
                    group_writes += operand.buffer.size
                    source_values = None
                for ref in command.buffer_refs:
                    layout = plan.buffer_layout[ref.region]
                    self.assertLessEqual(ref.offset + ref.size, layout.stream_stride)
                    self.assertEqual(ref.slot, 0)
            self.assertEqual(group_reads, group._test_params["read_bytes"])
            self.assertEqual(group_writes, group._test_params["write_bytes"])
            records = plan.estimate_group_traffic(group_id)
            self.assertEqual(sum(r.transfer_bytes for r in records if r.direction == lib.BufferAccess.READ), group_reads)
            self.assertEqual(sum(r.transfer_bytes for r in records if r.direction == lib.BufferAccess.WRITE), group_writes)
            read_elements += group_reads // 4
        self.assertEqual(seen, set(np.ndindex(output_shape)))
        self.assertEqual(read_elements, math.prod(shape))
        self.assertEqual(pickle.dumps(plan), before)
        return plan

    def test_padding_coordinates_tails_and_spm_subdivision(self):
        cases = (
            ((5,), (3,), ((2, 4),)),
            ((3, 5), (2, 4), ((1, 2), (3, 1))),
            ((1, 3, 5, 3), (2, 2), ((1, 0), (2, 1), (1, 3), (1, 2))),
            ((2, 3), (2, 2), ((0, 0), (0, 0))),
        )
        for shape, tile, padding in cases:
            for capacity in (8, 16, 128):
                with self.subTest(shape=shape, capacity=capacity):
                    self.assert_padding(shape, tile, padding, architecture=target(capacity, capacity))
        self.assert_padding((3, 7), (2, 3), ((2, 1), (1, 4)), output_tile=(3, 5))

    def test_padding_preserves_view_tile_and_byte_addresses(self):
        root = MeshTensorDescriptor((3, 5), (2, 3), torch.float32)
        source = MeshTensorDescriptor((5, 3), (3, 2), torch.float32).bind_view(root, "permute", ((1, 0),))
        self.assert_padding(source.shape, source.tile_shape, ((1, 2), (2, 1)), source=source,
                            input_values=np.arange(15).reshape(3, 5).T)
        root = MeshTensorDescriptor((6, 5), (2, 3), torch.float32)
        source = MeshTensorDescriptor((4, 5), (2, 3), torch.float32).bind_view(root, "slice", ((1, 0), (2, 0)))
        self.assert_padding(source.shape, source.tile_shape, ((1, 1), (1, 1)), source=source,
                            input_values=np.arange(30).reshape(6, 5)[2:])

    def test_compact_geometry_queries_do_not_expand_commands_or_spans(self):
        source = MeshTensorDescriptor((100, 100), (4, 4), torch.float32)
        output = MeshTensorDescriptor((102, 102), (4, 4), torch.float32)
        plan = lib.compile_memcopy_plan(MESH_KERNEL_MEMCOPY(source, output, operation="pad", padding=((1, 1), (1, 1))), target())
        self.assertEqual((len(plan.programs), len(plan.launches)), (1, 1))
        with patch.object(lib.StaticCopyProgram, "iter_spans", side_effect=AssertionError("geometry enumerated spans")):
            for group_id in (0, plan.group_count // 2, plan.group_count - 1):
                plan.mapping_metadata(group_id, 0)
                plan.estimate_group_traffic(group_id)
                list(plan.output_tile_indices(group_id))

    def test_padding_rejects_invalid_geometry_aliases_and_too_small_spm(self):
        source = MeshTensorDescriptor((3, 5), (2, 2), torch.float32)
        for padding in (((-1, 1), (0, 0)), ((True, 0), (0, 0)), ((1.5, 0), (0, 0)), ((1, 0),)):
            with self.subTest(padding=padding), self.assertRaises(ValueError):
                MESH_KERNEL_MEMCOPY(source, source, operation="pad", padding=padding)
        with self.assertRaises(ValueError):
            MESH_KERNEL_MEMCOPY(source, source, operation="pad", padding=((0, 0), (0, 0)), value=float("nan"))
        with self.assertRaisesRegex(ValueError, "separate root"):
            lib.compile_memcopy_plan(MESH_KERNEL_MEMCOPY(source, source, operation="pad", padding=((0, 0), (0, 0))), target())
        output = MeshTensorDescriptor(source.shape, source.tile_shape, source.dtype)
        descriptor = MESH_KERNEL_MEMCOPY(source, output, operation="pad", padding=((0, 0), (0, 0)))
        with self.assertRaisesRegex(ValueError, "SPM"):
            lib.compile_memcopy_plan(descriptor, target(4, 4))
        # Alignment can make the nominal slot insufficient even for one element.
        with self.assertRaisesRegex(ValueError, "SPM"):
            lib.compile_memcopy_plan(descriptor, target(8, 8, alignment=8))
        unaligned = MeshTensorDescriptor((2, 5), (2, 2), torch.float32).bind_view(source, "slice", ((0, 0), (1, 0)))
        descriptor = MESH_KERNEL_MEMCOPY(unaligned, output, operation="pad", padding=((1, 0), (0, 0)))
        with self.assertRaisesRegex(ValueError, "tile-aligned"):
            lib.compile_memcopy_plan(descriptor, target())

    def test_public_primitives_preserve_shape_dtype_and_costs(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = sequential.SequentialRuntime(device)
        with MeshDeviceRuntimeContext(device, (2, 4), torch.bfloat16, runtime) as context:
            with context.new_compiler_context(sequential.SequentialCompiler(enable_fusion=False)):
                x = mesh_tensor(1, 3, 5, 7)
                scale, shift = mesh_tensor(7), mesh_tensor(7)
                outputs = (mesh_batch_norm_inference(x, scale, shift), mesh_relu6(x), mesh_hard_sigmoid(x), mesh_hard_swish(x))
                self.assertTrue(all(y.shape == x.shape and y.dtype == x.dtype for y in outputs))
                padded = mesh_pad(x, ((0, 0), (1, 2), (2, 1), (0, 0)), value=2)
                self.assertEqual(padded.shape, (1, 6, 8, 7))
                self.assertIsNot(padded.storage_desc, x.storage_desc)
                with self.assertRaises(ValueError):
                    mesh_batch_norm_inference(x, mesh_tensor(6), shift)
                with self.assertRaises(ValueError):
                    mesh_batch_norm_inference(x, mesh_tensor(7, dtype=torch.float32), shift)
                with self.assertRaises(ValueError):
                    mesh_batch_norm_inference(x, mesh_tensor(7, tile_shape=(8,)), shift)
        stats = list(runtime.workloads[0].compiled_workload.kernel_stats_map.values())
        pointwise = stats[:-1]
        self.assertEqual(sum(lib.kernel_work_and_io(s.kernel_desc)[1] for s in pointwise), 105 * (2 + 2 + 4 + 5))

    def test_padding_executes_in_all_runtimes_with_fusion_and_prefetch(self):
        for module, compiler_type, runtime_type in (
            (sequential, sequential.SequentialCompiler, sequential.SequentialRuntime),
            (preemptive, preemptive.PreemptiveCompiler, preemptive.PreemptiveRuntime),
            (virtual, virtual.VirtualCompiler, virtual.VirtualRuntime),
            (spatial, spatial.SpatialCompiler, spatial.SpatialRuntime),
        ):
            with self.subTest(runtime=module.__name__):
                device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                runtime = runtime_type(device)
                with MeshDeviceRuntimeContext(device, (2, 4), torch.bfloat16, runtime) as context:
                    with context.new_compiler_context(compiler_type()):
                        x = mesh_tensor(1, 3, 5, 3).to_device_memory()
                        y = mesh_pad(x, ((0, 0), (1, 2), (2, 1), (1, 0)))
                        mesh_hard_swish(y).to_device_memory()
                count = len(runtime.workloads[0].compiled_workload.kernel_stats_map)
                self.assertEqual(runtime.run(collect_jobs=False), count)

    def test_small_spm_runtime_prefetches_whole_tiles_and_writes_all_logical_bytes(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small(ccg_ld_buffer_size=8, ccg_st_buffer_size=8)).initialize()
        source = MeshTensorDescriptor((3, 5), (2, 4), torch.float32).to_device_memory()
        output = MeshTensorDescriptor((5, 8), (2, 4), torch.float32).to_device_memory()
        compiler = sequential.SequentialCompiler(enable_fusion=False)
        compiler.add_kernel(MESH_KERNEL_MEMCOPY(source, output, operation="pad", padding=((1, 1), (2, 1))))
        runtime = sequential.SequentialRuntime(device)
        runtime.submit(compiler.compile(MeshDeviceDescriptor(device)))
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        memory = device.mem_context.simulator
        # Shared whole-tile fills include bytes beyond each partial LD span.
        self.assertEqual(memory._scheduled_read_bytes, 100)
        self.assertEqual(memory._scheduled_write_bytes, output.get_size())


if __name__ == "__main__":
    unittest.main()
