"""Compare compact last-axis reductions with the production oracle."""

from contextlib import ExitStack
import pickle
import random
import unittest
from unittest.mock import patch

import torch

from neuromta.system.software.utils import compiler_lib as compact
from tests.compiler_lib_tests import legacy_compiler_reference as legacy
from neuromta.system.software.utils.kernel import MESH_KERNEL_REDUCTION, MESH_KERNEL_ELEMENTWISE
import test_elementwise_plan as elementwise_tests
from test_elementwise_plan import group_key, target, tensor


def reduction(shape=(3, 5, 17), tile=(1, 2, 4), *, keepdim=False, factor=1.0, extra=0.0):
    return MESH_KERNEL_REDUCTION(tensor(shape, tile),
        tensor(shape[:-1] + ((1,) if keepdim else ()), tile[:-1] + ((1,) if keepdim else ())),
        ops_per_input_element=factor, extra_ops_per_output_element=extra)


class ReductionPlanTest(unittest.TestCase):
    assert_equivalent = elementwise_tests.ElementwisePlanTest.assert_equivalent

    def test_last_axis_keepdim_and_boundary_tiles(self):
        for keep in (False, True):
            for shape, tile in (((7, 19), (2, 4)), ((2, 5, 17), (1, 2, 4)), ((1, 1), (4, 4))):
                self.assert_equivalent(reduction(shape, tile, keepdim=keep, factor=0.25, extra=3), target(ld=4096, st=4096))
        self.assert_equivalent(reduction((19,), (4,), keepdim=True), target(ld=32, st=128))

    def test_full_and_split_inputs_at_each_chunk_limit(self):
        for maximum in (1, 2, 3, 8):
            for ld in (32, 64, 256, 4096):
                self.assert_equivalent(reduction(factor=1 / 3, extra=2.5), target(ld=ld, st=512), maximum)

    def test_private_state_and_final_streaming_slot(self):
        plan = self.assert_equivalent(reduction((4, 21), (1, 4)), target(ld=16, st=64))
        body = plan.programs[0]
        self.assertGreater(body.step_count, 1)
        self.assertGreater(plan.buffer_layout[compact.BufferRegion.ST].state_size, 0)
        group = plan.materialize_group(0)
        store = tuple(group.iter_commands())[-1]
        self.assertEqual(store.transfer_operands[0].buffer.slot, (body.step_count - 1) % 2)

    def test_batched_group_union_operation_count_is_preserved(self):
        descriptor = reduction((5, 9), (2, 4), factor=0.5, extra=0.25)
        plan = self.assert_equivalent(descriptor, target(ld=4096, st=1024, mesh=(1, 1)))
        self.assertEqual(plan.group_count, 1)
        self.assertEqual(plan.group_call(0)[1], 3)
        # This is equivalence to the existing union-based work accounting, not a new estimator.
        self.assertEqual(plan.materialize_group(0)._test_params["n_ops"], 45 * 0.5 * 3 + 5 * 0.25)

    def test_input_reshape_permute_slice_and_expand_views(self):
        root = tensor((4, 8, 16), (1, 2, 4))
        views = (
            tensor((8, 4, 16), (1, 2, 4)).bind_view(root, "reshape"),
            tensor((4, 16, 8), (1, 4, 2)).bind_view(root, "permute", ((0, 2, 1),)),
            tensor((2, 4, 9), (1, 2, 4)).bind_view(root, "slice", ((1, 1, 1),)),
            tensor((3, 4, 16), (1, 2, 4)).bind_view(tensor((1, 4, 1), (1, 2, 4)), "expand"),
        )
        for view in views:
            descriptor = MESH_KERNEL_REDUCTION(view, tensor(view.shape[:-1], view.tile_shape[:-1]))
            for ld in (64, 4096):
                with self.subTest(view=view._view_kind, ld=ld):
                    self.assert_equivalent(descriptor, target(ld=ld, st=512))
        expanded = tensor((4, 8), (1, 2)).bind_view(tensor((1, 8), (1, 2)), "expand")
        repeated = tensor((1, 32), (1, 2)).bind_view(expanded, "reshape")
        for maximum in (1, 2, 8):
            plan = self.assert_equivalent(MESH_KERNEL_REDUCTION(repeated, tensor((1,), (1,))),
                                          target(ld=16, st=64), maximum)
            self.assertTrue(any(command.kind == compact.CommandKind.LD and not command.transfer_operands
                                for command in plan.materialize_group(0).iter_commands()))

    def test_output_views_and_storage_alias_conflicts(self):
        descriptor = reduction((4, 4, 1), (1, 1, 1))
        source = descriptor.input_tensors[0]
        descriptor.output_tensors[0] = tensor((4, 4), (1, 1)).bind_view(source, "reshape")
        self.assert_equivalent(descriptor)
        descriptor.output_tensors[0] = tensor((4, 4), (1, 1)).bind_view(
            tensor((4, 4), (1, 1)).bind_view(source, "reshape"), "permute", ((1, 0),))
        for compile_plan in (legacy.compile_kernel_plan, compact.compile_reduction_plan):
            with self.assertRaisesRegex(ValueError, "Cross-group"):
                compile_plan(descriptor, target(ld=128, st=128))

    def test_mixed_dtype_and_alignment(self):
        descriptor = reduction((7, 19), (2, 4), factor=2.0)
        descriptor.output_tensors[0] = tensor((7,), (2,), torch.float32)
        self.assert_equivalent(descriptor, target(ld=128, st=256, alignment=16))

    def test_invalid_output_shape_grid_and_buffer_capacity(self):
        for descriptor in (MESH_KERNEL_REDUCTION(tensor((4, 8), (1, 4)), tensor((3,), (1,))),
                           MESH_KERNEL_REDUCTION(tensor((4, 8), (1, 4)), tensor((4,), (2,)))):
            for compile_plan in (legacy.compile_kernel_plan, compact.compile_reduction_plan):
                with self.assertRaises(ValueError):
                    compile_plan(descriptor, target())
        for architecture in (target(ld=8), target(st=2), target(ld=32, st=6), target(ld=64, st=64, alignment=64)):
            for compile_plan in (legacy.compile_kernel_plan, compact.compile_reduction_plan):
                with self.assertRaises(ValueError):
                    compile_plan(reduction((4, 17), (2, 4)), architecture)

    def test_randomized_shapes_factors_and_buffer_pressure(self):
        rng = random.Random(23117)
        for case in range(65):
            rank = rng.randint(2, 4)
            shape = tuple(rng.randint(1, 11) for _ in range(rank))
            tile = (1,) * max(0, rank - 2) + (rng.choice((1, 2, 4)), rng.choice((1, 2, 4, 8)))
            descriptor = reduction(shape, tile, keepdim=bool(case % 2), factor=rng.choice((0, 0.5, 1 / 3, 2)), extra=0.25)
            architecture = target(ld=rng.choice((16, 64, 512, 4096)), st=rng.choice((16, 64, 512)), alignment=rng.choice((1, 8)))
            with self.subTest(case=case):
                try:
                    legacy.compile_kernel_plan(descriptor, architecture)
                except ValueError:
                    with self.assertRaises(ValueError):
                        compact.compile_reduction_plan(descriptor, architecture)
                else:
                    self.assert_equivalent(descriptor, architecture, maximum=rng.choice((1, 2, 8)))

    def test_compilation_and_metadata_do_not_create_commands_or_call_legacy(self):
        with ExitStack() as stack:
            for cls in (compact.CompiledCommand, compact.CompiledCommandChunk, compact.CompiledCommandGroup):
                stack.enter_context(patch.object(cls, "__init__", side_effect=AssertionError("eager execution object")))
            for name in ("compile_kernel_plan", "_general_units", "_general_commands", "create_reduction_mapping_requisites"):
                stack.enter_context(patch.object(legacy, name, side_effect=AssertionError("legacy dependency")))
            plan = compact.compile_reduction_plan(reduction(), target(ld=64, st=512))
            self.assertTrue(plan.group_metadata(0).input_regions)
            self.assertFalse(hasattr(plan, "command_groups"))

    def test_reduction_axis_and_output_growth_remain_compact(self):
        sizes = []
        for rows, columns in ((8, 32), (2048, 8192)):
            plan = compact.compile_reduction_plan(reduction((rows, columns), (1, 4)), target(ld=32, st=512))
            self.assertEqual((len(plan.programs), len(plan.launches)), (1, 1))
            self.assertEqual(len(plan.programs[0].steps), 1)
            sizes.append(len(pickle.dumps(plan)))
        self.assertLess(abs(sizes[1] - sizes[0]), 64)

    def test_pickle_snapshot_and_diagnostics_are_independent(self):
        descriptor = reduction()
        plan = self.assert_equivalent(descriptor, target(ld=64, st=512))
        expected = [group_key(group) for group in plan.iter_groups()]
        restored = pickle.loads(pickle.dumps(plan))
        restored._test_params.clear()
        descriptor.kernel_kwargs["ops_per_input_element"] = 123
        descriptor.input_tensors[0].shape = (1, 1, 1)
        for group_id in reversed(range(plan.group_count)):
            restored.group_metadata(group_id)._test_params.clear()
            self.assertEqual(group_key(restored.materialize_group(group_id)), expected[group_id])

    def test_entry_point_and_chunk_limit(self):
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                compact.compile_reduction_plan(reduction(), target(), max_commands_per_chunk=invalid)
        with self.assertRaisesRegex(ValueError, "REDUCTION"):
            compact.compile_reduction_plan(MESH_KERNEL_ELEMENTWISE(tensor((4,), (2,)), tensor((4,), (2,))), target())


if __name__ == "__main__":
    unittest.main()
