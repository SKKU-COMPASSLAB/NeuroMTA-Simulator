"""Static sampling coordinates, bounded packets, geometry, and runtime binding."""

import math
import pickle
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import (
    MeshDeviceRuntimeContext, mesh_tensor, mesh_interpolate, mesh_space_to_depth, mesh_relu,
)
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from neuromta.system.software.utils import compiler_lib as lib
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor, MeshKernelDescriptor, MeshKernelType
from neuromta.system.software.utils.kernel import MESH_KERNEL_MEMCOPY, MESH_KERNEL_ELEMENTWISE
from tests.compiler_lib_tests.test_elementwise_plan import target


def descriptor(shape, output_shape, operation, *, coordinate_mode="half_pixel", tile=(2, 2)):
    x = MeshTensorDescriptor(shape, tile, torch.float64)
    y = MeshTensorDescriptor(output_shape, tile, torch.float64)
    if operation == "bilinear_resize":
        return MESH_KERNEL_ELEMENTWISE(x, y, operation=operation, coordinate_mode=coordinate_mode)
    return MESH_KERNEL_MEMCOPY(x, y, operation=operation, **({"coordinate_mode": "asymmetric"} if operation == "nearest_resize" else {}))


class SamplingTest(unittest.TestCase):
    def evaluate(self, kernel, architecture=None):
        plan = lib.compile_kernel_plan(kernel, architecture or target(ld=128, st=64))
        values = [np.arange(t.get_numel(), dtype=np.float64).reshape(t.shape) + index * 1000 for index, t in enumerate(kernel.input_tensors)]
        output = np.empty(kernel.output_tensors[0].shape)
        seen = set()
        for group_id in range(plan.group_count):
            program = plan.group_program(group_id)
            required = set()
            for coord in program.output_elements(group_id):
                self.assertNotIn(coord, seen)
                seen.add(coord)
                samples = tuple(program.samples(coord))
                output[coord] = sum(values[index][source] * weight for index, source, weight in samples)
                for index, source, _ in samples:
                    tensor = program.inputs[index]
                    tile = tuple(a // t for a, t in zip(source, tensor.tile_shape))
                    required.add((index, tensor.flat_index(tile)))
            group = plan.materialize_group(group_id)
            loads = [(op.tile.tensor_index, op.tile.tile_index) for cmd in group.iter_commands() if cmd.kind == lib.CommandKind.LD for op in cmd.transfer_operands]
            self.assertEqual(set(loads), required)
            self.assertEqual(len(loads), len(required))
            stores = [op for cmd in group.iter_commands() if cmd.kind == lib.CommandKind.ST for op in cmd.transfer_operands]
            self.assertEqual([(op.tile.tensor_index, op.tile.tile_index) for op in stores], [(len(values), group_id)])
            estimate = plan.estimate_group_traffic(group_id)
            self.assertGreaterEqual(sum(record.transfer_bytes for record in estimate if record.direction == lib.BufferAccess.READ), group._test_params["read_bytes"])
        self.assertEqual(seen, set(np.ndindex(output.shape)))
        return output, values, plan

    def test_nearest_against_pytorch_with_irregular_scales_and_tails(self):
        for shape, size in (((2, 3, 5, 3), (7, 8)), ((1, 7, 8, 5), (3, 2)), ((1, 1, 3, 1), (5, 1)), ((1, 5, 1, 3), (1, 4))):
            with self.subTest(shape=shape, size=size):
                output, values, _ = self.evaluate(descriptor(shape, (shape[0], *size, shape[3]), "nearest_resize"))
                expected = F.interpolate(torch.from_numpy(values[0]).permute(0, 3, 1, 2), size=size, mode="nearest").permute(0, 2, 3, 1).numpy()
                np.testing.assert_array_equal(output, expected)

    def test_bilinear_coordinate_modes_against_pytorch_and_asymmetric_reference(self):
        for shape, size in (((2, 3, 5, 3), (7, 8)), ((1, 7, 8, 5), (3, 2)), ((1, 1, 3, 1), (5, 1)), ((1, 5, 1, 3), (1, 4))):
            for mode in ("half_pixel", "align_corners", "asymmetric"):
                with self.subTest(shape=shape, size=size, mode=mode):
                    output, values, plan = self.evaluate(descriptor(shape, (shape[0], *size, shape[3]), "bilinear_resize", coordinate_mode=mode))
                    if mode != "asymmetric":
                        expected = F.interpolate(torch.from_numpy(values[0]).permute(0, 3, 1, 2), size=size, mode="bilinear", align_corners=mode == "align_corners").permute(0, 2, 3, 1).numpy()
                    else:
                        expected = np.empty_like(output)
                        for b, y, x, c in np.ndindex(output.shape):
                            yy, xx = min(shape[1] - 1, y * shape[1] / size[0]), min(shape[2] - 1, x * shape[2] / size[1])
                            y0, x0 = math.floor(yy), math.floor(xx)
                            y1, x1 = min(y0 + 1, shape[1] - 1), min(x0 + 1, shape[2] - 1)
                            row0 = values[0][b, y0, x0, c] * (1 - xx + x0) + values[0][b, y0, x1, c] * (xx - x0)
                            row1 = values[0][b, y1, x0, c] * (1 - xx + x0) + values[0][b, y1, x1, c] * (xx - x0)
                            expected[b, y, x, c] = row0 * (1 - yy + y0) + row1 * (yy - y0)
                    np.testing.assert_allclose(output, expected, atol=1e-10)
                    self.assertIsInstance(plan.programs[0], lib.BilinearResizeProgram)

    def test_focus_parity_order_and_source_reuse(self):
        for shape in ((1, 2, 2, 1), (2, 6, 8, 3)):
            output, values, plan = self.evaluate(descriptor(shape, (shape[0], shape[1] // 2, shape[2] // 2, 4 * shape[3]), "space_to_depth"))
            expected = np.concatenate([values[0][:, dy::2, dx::2, :] for dy, dx in ((0, 0), (1, 0), (0, 1), (1, 1))], axis=3)
            np.testing.assert_array_equal(output, expected)
            self.assertEqual(len(plan.programs), 1)
            self.assertEqual(len(plan.launches), 1)

    def test_packet_reuse_ping_pong_state_and_work_accounting(self):
        kernel = descriptor((1, 4, 4, 3), (1, 7, 7, 3), "bilinear_resize")
        for maximum in (1, 2, 8):
            plan = lib.compile_kernel_plan(kernel, target(ld=64, st=32), max_commands_per_chunk=maximum)
            before = pickle.dumps(plan)
            operations = 0
            overlapped = False
            for group_id in range(plan.group_count):
                group = plan.materialize_group(group_id)
                tiles = []
                for index, chunk in enumerate(group.chunks):
                    self.assertLessEqual(len(chunk.commands), maximum)
                    overlapped |= {cmd.kind for cmd in chunk.commands} == {lib.CommandKind.LD, lib.CommandKind.EX}
                    for command in chunk.commands:
                        operations += command.n_ops
                        if command.kind == lib.CommandKind.LD:
                            for op in command.transfer_operands:
                                tiles.append((op.tile.tensor_index, op.tile.tile_index))
                                self.assertEqual(op.buffer.slot, chunk.chunk_type)
                                self.assertLessEqual(op.buffer.offset + op.buffer.size, plan.buffer_layout[lib.BufferRegion.LD].stream_stride)
                        if command.kind == lib.CommandKind.EX:
                            for op in command.buffer_operands:
                                if op.buffer.scope == lib.BufferScope.STREAM:
                                    self.assertEqual(op.buffer.slot, chunk.chunk_type ^ 1)
                        for ref in command.buffer_refs:
                            key = ref.region, ref.scope, ref.slot
                            first, last = group.slot_lifetimes[key]
                            self.assertLessEqual(first, index)
                            self.assertGreaterEqual(last, index)
                self.assertEqual(len(tiles), len(set(tiles)))
                self.assertEqual(list(plan.output_tile_indices(group_id)), [group_id])
                estimate = plan.estimate_group_traffic(group_id)
                self.assertGreaterEqual(sum(r.transfer_bytes for r in estimate if r.direction == lib.BufferAccess.READ), group._test_params["read_bytes"])
            self.assertEqual(operations, lib.kernel_work_and_io(kernel)[1])
            self.assertEqual(overlapped, maximum > 1)
            self.assertEqual(pickle.dumps(plan), before)
        with self.assertRaisesRegex(ValueError, "SPM"):
            lib.compile_kernel_plan(kernel, target(ld=16, st=32))

    def test_geometry_cost_does_not_expand_commands_or_sample_pixels(self):
        durations = []
        for shape in ((1, 8, 8, 3), (1, 416, 416, 3)):
            plan = lib.compile_kernel_plan(descriptor(shape, (1, shape[1] * 2, shape[2] * 2, 3), "bilinear_resize", tile=(32, 32)), target(ld=65536, st=65536))
            with patch.object(lib.ReindexProgram, "samples", side_effect=AssertionError("sample enumeration")), patch.object(lib.ReindexProgram, "packets", side_effect=AssertionError("packet enumeration")), patch.object(lib.ReindexProgram, "materialize", side_effect=AssertionError("materialization")):
                start = time.perf_counter()
                for _ in range(200):
                    for group_id in (0, plan.group_count // 2, plan.group_count - 1):
                        plan.mapping_metadata(group_id, 0)
                        plan.estimate_group_traffic(group_id)
                durations.append(time.perf_counter() - start)
        # Timings are diagnostic; this gate verifies the absent per-pixel calls.
        self.assertEqual(len(durations), 2)

    def test_api_validation_and_fusion_barrier(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = sequential.SequentialRuntime(device)
        with MeshDeviceRuntimeContext(device, (2, 2), torch.bfloat16, runtime) as context:
            with context.new_compiler_context(sequential.SequentialCompiler()):
                x = mesh_tensor(1, 4, 6, 3)
                for kwargs in (dict(mode="nearest", align_corners=False), dict(mode="nearest", coordinate_mode="half_pixel"), dict(mode="bilinear", coordinate_mode="asymmetric", align_corners=True), dict(mode="bilinear", align_corners=1), dict(mode="bicubic")):
                    with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                        mesh_interpolate(x, (5, 7), **kwargs)
                for block in (True, 1, 3, 2.0):
                    with self.assertRaises(ValueError):
                        mesh_space_to_depth(x, block)
                with self.assertRaises(ValueError):
                    mesh_space_to_depth(mesh_tensor(1, 3, 6, 3))
                y = mesh_interpolate(x, (5, 7), mode="bilinear", coordinate_mode="asymmetric", align_corners=False)
                mesh_relu(y)
        kernels = list(runtime.workloads[0].compiled_workload.kernel_stats_map.values())
        self.assertEqual(len(kernels), 2)
        self.assertFalse(kernels[0].kernel_desc.enable_fusion)

    def test_real_binding_executes_sampling_in_four_runtimes(self):
        for compiler_type, runtime_type in ((sequential.SequentialCompiler, sequential.SequentialRuntime), (preemptive.PreemptiveCompiler, preemptive.PreemptiveRuntime), (virtual.VirtualCompiler, virtual.VirtualRuntime), (spatial.SpatialCompiler, spatial.SpatialRuntime)):
            with self.subTest(runtime=runtime_type.__name__):
                device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                runtime = runtime_type(device)
                with MeshDeviceRuntimeContext(device, (2, 2), torch.bfloat16, runtime) as context:
                    with context.new_compiler_context(compiler_type()):
                        x = mesh_tensor(1, 4, 6, 3).to_device_memory()
                        x = mesh_space_to_depth(x)
                        x = mesh_interpolate(x, (5, 7), mode="nearest")
                        mesh_interpolate(x, (3, 5), mode="bilinear").to_device_memory()
                self.assertEqual(runtime.run(collect_jobs=False), 3)

    def test_tail_concat_slice_and_logical_reshape_use_element_coordinates(self):
        inputs = [MeshTensorDescriptor((1, 2, 3, c), (2, 4), torch.float64) for c in (2, 3)]
        output = MeshTensorDescriptor((1, 2, 3, 5), (2, 4), torch.float64)
        kernel = MeshKernelDescriptor(MeshKernelType.MEMCOPY, inputs, [output]).set_kwargs(operation="concatenate", axis=3)
        actual, values, _ = self.evaluate(kernel)
        np.testing.assert_array_equal(actual, np.concatenate(values, axis=3))
        reshaped = MeshTensorDescriptor((1, 6, 5), (2, 4), torch.float64)
        kernel = MeshKernelDescriptor(MeshKernelType.MEMCOPY, [output], [reshaped]).set_kwargs(operation="logical_reshape")
        actual, values, _ = self.evaluate(kernel)
        np.testing.assert_array_equal(actual, values[0].reshape(1, 6, 5))
        sliced = MeshTensorDescriptor((1, 2, 3, 2), (2, 4), torch.float64)
        kernel = MeshKernelDescriptor(MeshKernelType.MEMCOPY, [output], [sliced]).set_kwargs(operation="slice", offsets=(0, 0, 0, 2))
        actual, values, _ = self.evaluate(kernel)
        np.testing.assert_array_equal(actual, values[0][..., 2:4])

    def test_physical_permutation_and_stripe_coordinates(self):
        source = MeshTensorDescriptor((2, 4, 6, 8), (2, 2), torch.float64)
        output = MeshTensorDescriptor((2, 8, 4, 6), (2, 2), torch.float64)
        kernel = MeshKernelDescriptor(MeshKernelType.MEMCOPY, [source], [output]).set_kwargs(operation="permute", dims=(0, 3, 1, 2))
        actual, values, _ = self.evaluate(kernel)
        np.testing.assert_array_equal(actual, values[0].transpose(0, 3, 1, 2))
        for horizontal in (True, False):
            batch, height, width, channels = source.shape
            window, dimension = 2, 4
            stripes = (height if horizontal else width) // window
            tokens = window * (width if horizontal else height)
            packed = MeshTensorDescriptor((batch * stripes, channels // dimension, tokens, dimension), (2, 2), torch.float64)
            geometry = dict(window=window, horizontal=horizontal, head_dim=dimension)
            kernel = MeshKernelDescriptor(MeshKernelType.MEMCOPY, [source], [packed]).set_kwargs(operation="stripe_pack", **geometry)
            actual, values, plan = self.evaluate(kernel)
            if horizontal:
                expected = values[0].reshape(batch, stripes, window, width, channels // dimension, dimension).transpose(0, 1, 4, 2, 3, 5).reshape(packed.shape)
            else:
                expected = values[0].reshape(batch, height, stripes, window, channels // dimension, dimension).transpose(0, 2, 4, 3, 1, 5).reshape(packed.shape)
            np.testing.assert_array_equal(actual, expected)
            kernel = MeshKernelDescriptor(MeshKernelType.MEMCOPY, [packed], [source]).set_kwargs(operation="stripe_unpack", **geometry)
            actual, values, unpack = self.evaluate(kernel)
            if horizontal:
                expected = values[0].reshape(batch, stripes, channels // dimension, window, width, dimension).transpose(0, 1, 3, 4, 2, 5).reshape(source.shape)
            else:
                expected = values[0].reshape(batch, stripes, channels // dimension, window, height, dimension).transpose(0, 4, 1, 3, 2, 5).reshape(source.shape)
            np.testing.assert_array_equal(actual, expected)
            with patch.object(lib.ReindexProgram, "samples", side_effect=AssertionError("enumeration")):
                for compiled in (plan, unpack):
                    compiled.mapping_metadata(0, 0)
                    compiled.estimate_group_traffic(0)


if __name__ == "__main__":
    unittest.main()
