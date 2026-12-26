"""Compare direct compact Elementwise plans with the production oracle."""

import ast
from contextlib import ExitStack
import math
from pathlib import Path
import pickle
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromta.system.software.utils import compiler_lib as compact
from tests.compiler_lib_tests import legacy_compiler_reference as legacy
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE


def tensor(shape, tile, dtype=torch.bfloat16):
    return MeshTensorDescriptor(shape, tile, dtype)


def target(ld=4096, st=2048, mesh=(2, 2), alignment=1):
    return SimpleNamespace(ld_buffer_size=ld, st_buffer_size=st,
        ld_slot_size=ld // 2, st_slot_size=st // 2, ccg_tile_mesh=np.arange(math.prod(mesh)).reshape(mesh),
        compute_tile_shape=(32, 32), buffer_alignment=alignment)


def buffer_key(ref):
    return int(ref.region), int(ref.scope), ref.slot, ref.offset, ref.size, ref.alignment


def group_key(group):
    chunks = []
    for chunk in group.chunks:
        commands = []
        for command in chunk.commands:
            commands.append((int(command.kind), command.n_ops,
                tuple((op.tile.tensor_index, op.tile.tile_index, op.tensor_byte_offset, buffer_key(op.buffer))
                      for op in command.transfer_operands),
                tuple((buffer_key(op.buffer), int(op.access)) for op in command.buffer_operands), command._test_params))
        chunks.append((chunk.chunk_type, tuple(commands)))
    lifetimes = {(int(region), int(scope), slot): interval
                 for (region, scope, slot), interval in group.slot_lifetimes.items()}
    return chunks, group.input_regions, lifetimes, group.scheduling_key, group._test_params


class ElementwisePlanTest(unittest.TestCase):
    def assert_equivalent(self, descriptor, architecture=None, maximum=8):
        architecture = architecture or target()
        expected = legacy.compile_kernel_plan(descriptor, architecture, max_commands_per_chunk=maximum)
        actual = compact.compile_kernel_plan(descriptor, architecture, max_commands_per_chunk=maximum)
        self.assertEqual(actual.group_count, len(expected.command_groups))
        for name in ("kernel_type", "input_count", "output_count", "mesh_bounds", "compute_tile_shape",
                     "ld_buffer_size", "st_buffer_size", "buffer_alignment", "max_commands_per_chunk",
                     "max_cores_per_head", "work_grid"):
            self.assertEqual(getattr(actual, name), getattr(expected, name), name)
        for region, layout in actual.buffer_layout.items():
            self.assertEqual(layout.snapshot_key(), expected.buffer_layout[int(region)].snapshot_key())
        self.assertEqual(list(actual.iter_shapes()), list(expected.iter_shapes()))
        for shape in ((1, 1), actual.mesh_bounds):
            self.assertEqual(actual.supports_shape(shape), expected.supports_shape(shape))
        before = pickle.dumps(actual)
        groups = iter(actual.iter_groups())
        for index, original in enumerate(expected.command_groups):
            group = next(groups, None)
            self.assertIsNotNone(group, f"Missing Group {index}")
            self.assertEqual(group_key(group), group_key(original), f"Group {index}")
            self.assertEqual(group_key(actual.materialize_group(index)), group_key(original))
            metadata = actual.group_metadata(index)
            for reference, (low, extent, _) in original.input_regions.items():
                first, size, _ = metadata.input_regions[reference]
                self.assertTrue(all(a <= b and b + n <= a + m for a, m, b, n in zip(first, size, low, extent)))
            self.assertEqual(metadata.slot_lifetimes, {})
            self.assertEqual(metadata._test_params, {})
            self.assertEqual(metadata.scheduling_key, original.scheduling_key)
            for reference in (None, *range(actual.input_count)):
                mapping = actual.mapping_metadata(index, reference)
                self.assertEqual(mapping.scheduling_key, metadata.scheduling_key)
                self.assertEqual(mapping.input_regions.get(reference), metadata.input_regions.get(reference))
        self.assertIsNone(next(groups, None), "Iteration must not produce undeclared Groups.")
        self.assertEqual(before, pickle.dumps(actual), "Expansion must not retain a hidden Group cache.")
        return actual

    def test_regular_and_boundary_tiles_with_multiple_inputs(self):
        for shape, tile, factor in (((32, 256), (4, 32), 1), ((17, 257), (4, 32), 2.5),
                                    ((3, 5, 9), (1, 2, 4), 0), ((1,), (32,), 1 / 3)):
            with self.subTest(shape=shape):
                self.assert_equivalent(MESH_KERNEL_ELEMENTWISE([tensor(shape, tile), tensor(shape, tile)],
                    tensor(shape, tile), ops_per_element=factor), target(ld=8192, st=4096))

    def test_grid_broadcast_and_distinct_tile_sizes(self):
        descriptors = [
            MESH_KERNEL_ELEMENTWISE([tensor((17, 257), (4, 32)), tensor((257,), (32,))], tensor((17, 257), (4, 32))),
            MESH_KERNEL_ELEMENTWISE([tensor((33, 1), (4, 1)), tensor((1, 65), (1, 8))], tensor((33, 65), (4, 8))),
            MESH_KERNEL_ELEMENTWISE(tensor((33,), (4,)), tensor((33,), (4,), torch.float32)),
        ]
        for descriptor in descriptors:
            with self.subTest(inputs=[t.shape for t in descriptor.input_tensors]):
                self.assert_equivalent(descriptor, target(ld=1024, st=1024, mesh=(1, 1)))

    def test_scalar_input_uses_closed_form_and_full_group_batching(self):
        plan = self.assert_equivalent(MESH_KERNEL_ELEMENTWISE(tensor((1,), (1,)), tensor((64, 64), (4, 4))),
                                     target(ld=64, st=1024))
        self.assertEqual(plan._test_params["grouping_mode"], "affine")
        self.assertEqual(plan.buffer_layout[compact.BufferRegion.LD].stream_stride, 2)

    def test_aliases_remove_transfers_but_keep_local_operand_reads(self):
        shared = tensor((16, 64), (4, 8))
        plan = self.assert_equivalent(MESH_KERNEL_ELEMENTWISE([shared, shared], tensor(shared.shape, shared.tile_shape)),
                                     target(ld=256, st=512))
        group = plan.materialize_group(0)
        ld, ex, _ = tuple(group.iter_commands())
        reads = [op for op in ex.buffer_operands if op.access == compact.BufferAccess.READ]
        self.assertEqual(len(reads), 2 * len(ld.transfer_operands))

    def test_reshape_permute_slice_and_expand_views(self):
        root = tensor((8, 16), (2, 4))
        reshape = tensor((16, 8), (4, 2)).bind_view(root, "reshape")
        permute = tensor((16, 8), (4, 2)).bind_view(root, "permute", ((1, 0),))
        sliced = tensor((4, 8), (2, 4)).bind_view(root, "slice", ((1, 1),))
        unaligned = tensor((3, 7), (2, 4)).bind_view(root, "slice", ((0, 0), (1, 1)))
        scalar = tensor((1, 16), (1, 4))
        expand = tensor((8, 16), (1, 4)).bind_view(scalar, "expand")
        for view in (reshape, permute, sliced, unaligned, expand):
            with self.subTest(view=view._view_kind, shape=view.shape):
                self.assert_equivalent(MESH_KERNEL_ELEMENTWISE(view, tensor(view.shape, view.tile_shape)),
                                       target(ld=256, st=256))
        self.assert_equivalent(MESH_KERNEL_ELEMENTWISE([root, root, permute], tensor(root.shape, root.tile_shape)),
                               target(ld=512, st=256))

    def test_in_place_and_output_views_preserve_alias_ownership(self):
        source = tensor((8, 8), (2, 2))
        self.assert_equivalent(MESH_KERNEL_ELEMENTWISE(source, source), target(ld=64, st=64))
        root = tensor((16, 8), (4, 2))
        output = tensor((8, 16), (2, 4)).bind_view(root, "permute", ((1, 0),))
        self.assert_equivalent(MESH_KERNEL_ELEMENTWISE(tensor(output.shape, output.tile_shape), output))
        conflicting = tensor((8, 8), (2, 2)).bind_view(source, "permute", ((1, 0),))
        descriptor = MESH_KERNEL_ELEMENTWISE(source, conflicting)
        for compile_plan in (legacy.compile_kernel_plan, compact.compile_kernel_plan):
            with self.assertRaisesRegex(ValueError, "Cross-group"):
                compile_plan(descriptor, target(ld=64, st=64))

    def test_small_buffers_and_alignment_fail_consistently(self):
        descriptor = MESH_KERNEL_ELEMENTWISE(tensor((8, 8), (2, 2)), tensor((8, 8), (2, 2)))
        for architecture in (target(ld=8), target(st=8), target(ld=30, st=30, alignment=16)):
            for compile_plan in (legacy.compile_kernel_plan, compact.compile_kernel_plan):
                with self.subTest(architecture=architecture, compiler=compile_plan.__module__):
                    with self.assertRaises(ValueError):
                        compile_plan(descriptor, architecture)
        self.assert_equivalent(descriptor, target(ld=128, st=128, alignment=16), maximum=1)

    def test_small_ld_splits_inputs_and_preserves_state_and_resident_tiles(self):
        a, b, c = (tensor((8, 8), (2, 2)) for _ in range(3))
        for inputs in ([a, b, c], [a, b, a], [a, b, c, a, b], [a, a, b, c]):
            for maximum in (1, 2, 8):
                with self.subTest(aliases=[id(t) for t in inputs], maximum=maximum):
                    plan = self.assert_equivalent(MESH_KERNEL_ELEMENTWISE(inputs, tensor(a.shape, a.tile_shape)),
                        target(ld=16, st=256), maximum=maximum)
                    self.assertEqual(len(plan.programs), 1)
                    self.assertGreater(plan.buffer_layout[compact.BufferRegion.ST].state_size, 0)
        # Fused external inputs form one final contribution in the oracle.
        descriptor = MESH_KERNEL_ELEMENTWISE([a, b, c, a], tensor(a.shape, a.tile_shape))
        descriptor.base_input_count = 2
        self.assert_equivalent(descriptor, target(ld=32, st=256))

    def test_view_aliases_can_switch_between_split_and_unsplit_programs(self):
        a = tensor((8, 8), (2, 2))
        transposed = tensor(a.shape, a.tile_shape).bind_view(a, "permute", ((1, 0),))
        for maximum in (1, 8):
            plan = self.assert_equivalent(MESH_KERNEL_ELEMENTWISE([a, transposed], tensor(a.shape, a.tile_shape)),
                target(ld=16, st=256, mesh=(1, 1)), maximum=maximum)
            self.assertEqual(len(plan.programs), 2)
            self.assertEqual({len(p.input_steps) for p in plan.programs}, {1, 2})

    def test_randomized_split_alias_and_fused_input_recipes(self):
        rng = random.Random(20261105)
        a, b, c = (tensor((9, 9), (2, 2)) for _ in range(3))
        view = tensor(a.shape, a.tile_shape).bind_view(a, "permute", ((1, 0),))
        for case in range(45):
            inputs = [rng.choice((a, b, c, view)) for _ in range(rng.randint(2, 6))]
            descriptor = MESH_KERNEL_ELEMENTWISE(inputs, tensor(a.shape, a.tile_shape), ops_per_element=1 / 3)
            descriptor.base_input_count = rng.randint(1, len(inputs))
            architecture = target(ld=rng.choice((16, 32, 48)), st=rng.choice((32, 48, 128)))
            with self.subTest(case=case):
                try:
                    legacy.compile_kernel_plan(descriptor, architecture)
                except ValueError:
                    with self.assertRaises(ValueError):
                        compact.compile_kernel_plan(descriptor, architecture)
                else:
                    self.assert_equivalent(descriptor, architecture, maximum=rng.choice((1, 2, 8)))

    def test_diagnostic_sidecars_are_not_execution_parameters(self):
        a = tensor((8, 8), (2, 2))
        descriptor = MESH_KERNEL_ELEMENTWISE([a, a], tensor(a.shape, a.tile_shape))
        plan = compact.compile_kernel_plan(descriptor, target())
        expected = group_key(plan.materialize_group(0))
        plan._test_params.clear()
        metadata = plan.group_metadata(0)
        metadata._test_params.clear()
        self.assertEqual(group_key(plan.materialize_group(0)), expected)

    def test_comparison_rejects_incomplete_or_overlong_group_iteration(self):
        descriptor = MESH_KERNEL_ELEMENTWISE(tensor((8,), (2,)), tensor((8,), (2,)))
        plan = compact.compile_kernel_plan(descriptor, target())
        for count in (0, plan.group_count + 1):
            groups = (plan.materialize_group(index % plan.group_count) for index in range(count))
            with self.subTest(count=count), patch.object(compact, "compile_kernel_plan", return_value=plan):
                with patch.object(compact.CompiledKernelPlan, "iter_groups", return_value=groups):
                    with self.assertRaises(AssertionError):
                        self.assert_equivalent(descriptor)

    def test_invalid_broadcast_and_unsupported_kernel_are_explicit(self):
        descriptor = MESH_KERNEL_ELEMENTWISE(tensor((8, 8), (2, 2)), tensor((12, 8), (2, 2)))
        with self.assertRaisesRegex(ValueError, "broadcast"):
            compact.compile_kernel_plan(descriptor, target())
        with self.assertRaises(NotImplementedError):
            compact.compile_kernel_plan(SimpleNamespace(kernel_type=None), target())
        descriptor = MESH_KERNEL_ELEMENTWISE(tensor((32,), (32,)), tensor((32,), (32,)))
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                compact.compile_kernel_plan(descriptor, target(), max_commands_per_chunk=invalid)

    def test_randomized_broadcast_alias_and_capacity_cases(self):
        rng = random.Random(1729)
        for case in range(80):
            rank = rng.randint(1, 3)
            shape = tuple(rng.randint(1, 19) for _ in range(rank))
            tiles = tuple(rng.choice((1, 2, 4, 8)) for _ in range(rank))
            tiles = (1,) * max(0, rank - 2) + tiles[max(0, rank - 2):]
            inputs = []
            for _ in range(rng.randint(1, 3)):
                if inputs and rng.random() < 0.3:
                    inputs.append(inputs[0])
                    continue
                input_shape = tuple(1 if rng.random() < 0.4 else size for size in shape)
                input_tiles = tuple(1 if size == 1 else tile for size, tile in zip(input_shape, tiles))
                inputs.append(tensor(input_shape, input_tiles))
            capacity = max(sum(t.get_tile_size() for t in inputs), math.prod(tiles) * 2) * rng.randint(1, 4)
            with self.subTest(case=case, shape=shape, tile=tiles):
                self.assert_equivalent(MESH_KERNEL_ELEMENTWISE(inputs, tensor(shape, tiles), ops_per_element=0.25),
                    target(ld=capacity * 2, st=capacity * 2, mesh=rng.choice(((1, 1), (2, 2), (2, 4)))))

    def test_compilation_and_metadata_do_not_construct_concrete_commands(self):
        descriptor = MESH_KERNEL_ELEMENTWISE(tensor((1024, 1024), (4, 8)), tensor((1024, 1024), (4, 8)))
        with ExitStack() as stack:
            stack.enter_context(patch.object(compact.CompiledCommand, "__init__", side_effect=AssertionError("eager Command")))
            stack.enter_context(patch.object(compact.CompiledCommandGroup, "__init__", side_effect=AssertionError("eager Group")))
            for name in ("compile_kernel_plan", "_general_units", "_general_commands", "_compile_command_group"):
                stack.enter_context(patch.object(legacy, name, side_effect=AssertionError("legacy dependency")))
            plan = compact.compile_kernel_plan(descriptor, target())
            metadata = plan.group_metadata(plan.group_count - 1)
            self.assertIsNone(metadata.chunk_count)
            self.assertGreater(plan.group_count, 100)
            self.assertLessEqual(len(plan.launches), 2)
            small = tensor((8, 8), (2, 2))
            split = compact.compile_kernel_plan(MESH_KERNEL_ELEMENTWISE(
                [small, tensor(small.shape, small.tile_shape), small], tensor(small.shape, small.tile_shape)),
                target(ld=16, st=128))
            self.assertTrue(split.group_metadata(0).input_regions)
        self.assertFalse(hasattr(plan, "command_groups"))

    def test_serialized_plan_size_does_not_scale_with_group_count(self):
        sizes, counts = [], []
        for rows in (128, 8192):
            descriptor = MESH_KERNEL_ELEMENTWISE(tensor((rows, 256), (4, 8)), tensor((rows, 256), (4, 8)))
            plan = compact.compile_kernel_plan(descriptor, target())
            sizes.append(len(pickle.dumps(plan)))
            counts.append(plan.group_count)
            self.assertEqual(len(plan.launches), 1)
        self.assertGreater(counts[1] / counts[0], 32)
        self.assertLess(abs(sizes[1] - sizes[0]), 64)

    def test_random_access_pickle_and_snapshot_independence(self):
        source, output = tensor((17, 65), (4, 8)), tensor((17, 65), (4, 8))
        descriptor = MESH_KERNEL_ELEMENTWISE(source, output)
        plan = compact.compile_kernel_plan(descriptor, target(st=512))
        expected = [group_key(group) for group in plan.iter_groups()]
        restored = pickle.loads(pickle.dumps(plan))
        source.shape = (1, 1)
        output.shape = (1, 1)
        for index in reversed(range(plan.group_count)):
            self.assertEqual(group_key(restored.materialize_group(index)), expected[index])
        for invalid in (-1, plan.group_count, True, 1.5):
            with self.assertRaises(IndexError):
                restored.materialize_group(invalid)

    def test_module_has_no_legacy_import_or_expression_interpreter(self):
        tree = ast.parse(Path(compact.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.assertNotIn("compiler_utils", ast.unparse(node))
        self.assertNotIn("TemplateExpression", Path(compact.__file__).read_text())


if __name__ == "__main__":
    unittest.main()
