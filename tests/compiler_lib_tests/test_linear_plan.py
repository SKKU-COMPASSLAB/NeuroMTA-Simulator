"""Check compact Linear bodies, launch order, K loops, and legacy equivalence."""

from contextlib import ExitStack
from itertools import combinations
import math
import pickle
import random
import unittest
from unittest.mock import patch

import numpy as np

from neuromta.system.software.utils import compiler_lib as compact
from tests.compiler_lib_tests import legacy_compiler_reference as legacy
from neuromta.system.software.utils.kernel import MESH_KERNEL_LINEAR, MESH_KERNEL_ELEMENTWISE
import test_elementwise_plan as elementwise_tests
from test_elementwise_plan import group_key, target, tensor


def linear(m=9, n=13, k=17, *, transpose_ifm=False, transpose_wgt=False,
           ifm_batch=(), wgt_batch=(), bias=False, tile_m=4, tile_n=4,
           ifm_m=None, wgt_n=None, ifm_k=4, wgt_k=4, extra_ops=0):
    ifm_m = tile_m if ifm_m is None else ifm_m
    wgt_n = tile_n if wgt_n is None else wgt_n
    output_batch = np.broadcast_shapes(ifm_batch, wgt_batch)
    ifm = tensor(ifm_batch + ((k, m) if transpose_ifm else (m, k)),
                 (1,) * len(ifm_batch) + ((ifm_k, ifm_m) if transpose_ifm else (ifm_m, ifm_k)))
    wgt = tensor(wgt_batch + ((k, n) if transpose_wgt else (n, k)),
                 (1,) * len(wgt_batch) + ((wgt_k, wgt_n) if transpose_wgt else (wgt_n, wgt_k)))
    output = tensor(output_batch + (m, n), (1,) * len(output_batch) + (tile_m, tile_n))
    bias_tensor = tensor((n,), (tile_n,)) if bias else None
    return MESH_KERNEL_LINEAR(ifm, wgt, output, bias_tensor, extra_ops_per_output_element=extra_ops,
                              transpose_ifm=transpose_ifm, transpose_wgt=transpose_wgt)


class LinearPlanTest(unittest.TestCase):
    assert_equivalent = elementwise_tests.ElementwisePlanTest.assert_equivalent

    def test_projection_counts_all_axes_and_partial_intervals(self):
        for grid in ((3, 4), (2, 3, 4), (2, 1, 3, 2)):
            coords = list(np.ndindex(*grid))
            for rank in range(len(grid) + 1):
                for axes in combinations(range(len(grid)), rank):
                    for start in range(len(coords)):
                        for count in (1, len(coords) - start, min(5, len(coords) - start)):
                            expected = len({tuple(coord[axis] for axis in axes) for coord in coords[start:start + count]})
                            self.assertEqual(compact._projected_tile_count(grid, axes, start, count), expected,
                                             (grid, axes, start, count))

    def test_regular_tails_bias_and_transposes(self):
        for ti in (False, True):
            for tw in (False, True):
                for bias in (False, True):
                    with self.subTest(ti=ti, tw=tw, bias=bias):
                        self.assert_equivalent(linear(transpose_ifm=ti, transpose_wgt=tw, bias=bias, extra_ops=0.25))

    def test_batch_broadcast_and_batched_bias(self):
        for batches in (((2,), ()), ((2, 1), (1, 3)), ((), (3,))):
            with self.subTest(batches=batches):
                self.assert_equivalent(linear(m=5, n=7, k=9, ifm_batch=batches[0], wgt_batch=batches[1], bias=True))
        descriptor = linear(m=5, n=7, k=9, ifm_batch=(2,), bias=True)
        descriptor.input_tensors[2] = tensor((2, 1, 7), (1, 1, 4))
        self.assert_equivalent(descriptor)

    def test_column_first_order_and_groups_crossing_column_boundaries(self):
        descriptor = linear(m=9, n=17, k=8)
        plan = self.assert_equivalent(descriptor, target(ld=16384, st=16384, mesh=(1, 1)))
        program = plan.programs[0]
        expected = sorted(np.ndindex(*program.output.grid), key=lambda c: (c[:-2], c[-1], c[-2]))
        self.assertEqual([program.output_coord(i) for i in range(math.prod(program.output.grid))], expected)
        group = plan.materialize_group(0)
        output_tiles = [op.tile.tile_index for cmd in group.iter_commands() if cmd.kind == compact.CommandKind.ST
                        for op in cmd.transfer_operands]
        self.assertNotEqual(output_tiles, sorted(output_tiles))

    def test_different_output_input_and_k_tile_layouts(self):
        for tiles in ((2, 2, 4, 4), (8, 8, 4, 4), (4, 4, 2, 4), (4, 4, 8, 4)):
            descriptor = linear(m=13, n=17, k=17, ifm_m=tiles[0], wgt_n=tiles[1], ifm_k=tiles[2], wgt_k=tiles[3])
            with self.subTest(tiles=tiles):
                self.assert_equivalent(descriptor, target(ld=16384, st=4096))
        self.assert_equivalent(linear(m=9, n=13, k=33, tile_m=4, tile_n=8, ifm_m=2, wgt_n=4), target(ld=256, st=1024))

    def test_k_split_ping_pong_state_and_final_update(self):
        for maximum in (1, 2, 3, 8):
            for bias in (False, True):
                with self.subTest(maximum=maximum, bias=bias):
                    plan = self.assert_equivalent(linear(m=5, n=7, k=65, tile_m=2, tile_n=2, ifm_k=4, wgt_k=4,
                        bias=bias, extra_ops=1 / 3), target(ld=128, st=256), maximum=maximum)
                    self.assertGreater(plan.programs[0].step_count, 1)
                    self.assertGreater(plan.buffer_layout[compact.BufferRegion.ST].state_size, 0)
        # A full final K packet leaves bias/fused updates in an extra-only step.
        plan = self.assert_equivalent(linear(m=5, n=7, k=64, tile_m=2, tile_n=2, ifm_k=4, wgt_k=4,
            bias=True, extra_ops=0.5), target(ld=128, st=256))
        self.assertEqual(plan.programs[0].steps[-1].k_count, 0)

    def test_single_trimmed_packet_does_not_reserve_private_state(self):
        descriptor = linear(m=4, n=4, k=8, ifm_k=8, wgt_k=4)
        plan = self.assert_equivalent(descriptor, target(ld=192, st=512))
        self.assertEqual(plan.programs[0].step_count, 1)
        self.assertEqual(plan.buffer_layout[compact.BufferRegion.ST].state_size, 0)

    def test_fused_external_broadcasts_and_input_aliases(self):
        for ld in (256, 4096):
            descriptor = linear(m=9, n=13, k=17, bias=True, extra_ops=2.5)
            descriptor.input_tensors += [tensor((13,), (2,)), tensor((1,), (1,)), tensor((9, 13), (2, 8))]
            self.assert_equivalent(descriptor, target(ld=ld, st=1024))
        shared = tensor((8, 8), (2, 2))
        descriptor = MESH_KERNEL_LINEAR(shared, shared, tensor(shared.shape, shared.tile_shape))
        self.assert_equivalent(descriptor, target(ld=128, st=256))
        descriptor = linear(m=8, n=8, k=8)
        descriptor.input_tensors.append(descriptor.input_tensors[0])
        self.assert_equivalent(descriptor, target(ld=256, st=1024))

    def test_views_and_resident_ld_reuse(self):
        descriptor = linear(m=8, n=8, k=16, tile_m=2, tile_n=2, ifm_k=1, wgt_k=1)
        root = tensor((8, 1), (2, 1))
        descriptor.input_tensors[0] = tensor((8, 16), (2, 1)).bind_view(root, "expand")
        plan = self.assert_equivalent(descriptor, target(ld=32, st=128))
        group = plan.materialize_group(0)
        loaded_ifm = sum(op.tile.tensor_index == 0 for cmd in group.iter_commands() for op in cmd.transfer_operands)
        self.assertEqual(loaded_ifm, 2)
        descriptor = linear(m=9, n=13, k=17)
        root = tensor((17, 9), (4, 4))
        descriptor.input_tensors[0] = tensor((9, 17), (4, 4)).bind_view(root, "permute", ((1, 0),))
        self.assert_equivalent(descriptor, target(ld=512, st=1024))
        descriptor = linear(m=8, n=8, k=8)
        output_root = tensor((8, 8), (4, 4))
        descriptor.output_tensors[0] = tensor((8, 8), (4, 4)).bind_view(output_root, "permute", ((1, 0),))
        self.assert_equivalent(descriptor)

    def test_completely_resident_packets_keep_the_same_chunk_boundaries(self):
        def repeated_view():
            root = tensor((1, 2), (1, 1))
            expanded = tensor((6, 2), (1, 1)).bind_view(root, "expand")
            return tensor((1, 12), (1, 1)).bind_view(expanded, "reshape")
        descriptor = MESH_KERNEL_LINEAR(repeated_view(), repeated_view(), tensor((1, 1), (1, 1)))
        for maximum in (1, 2, 8):
            plan = self.assert_equivalent(descriptor, target(ld=8, st=128, mesh=(1, 1)), maximum=maximum)
            loads = [cmd for cmd in plan.materialize_group(0).iter_commands() if cmd.kind == compact.CommandKind.LD]
            self.assertEqual(len(loads), 12)
            self.assertTrue(all(not command.transfer_operands for command in loads[2:]))

    def test_in_place_alias_ownership_is_checked_for_linear(self):
        descriptor = linear(m=8, n=8, k=8)
        descriptor.output_tensors[0] = descriptor.input_tensors[0]
        self.assert_equivalent(descriptor, target(ld=4096, st=4096, mesh=(1, 1)))
        for compile_plan in (legacy.compile_kernel_plan, compact.compile_kernel_plan):
            with self.assertRaisesRegex(ValueError, "Cross-group"):
                compile_plan(descriptor, target(ld=128, st=256))

    def test_small_buffers_and_unmatched_reduction_tiles(self):
        for architecture in (target(ld=16), target(st=16), target(ld=256, st=64)):
            descriptor = linear(m=4, n=8, k=128)
            for compile_plan in (legacy.compile_kernel_plan, compact.compile_kernel_plan):
                with self.subTest(architecture=architecture, compiler=compile_plan.__module__):
                    with self.assertRaises(ValueError):
                        compile_plan(descriptor, architecture)
        descriptor = linear(m=4, n=8, k=17, ifm_k=2, wgt_k=4)
        for compile_plan in (legacy.compile_kernel_plan, compact.compile_kernel_plan):
            with self.assertRaisesRegex(ValueError, "matching weights"):
                compile_plan(descriptor, target(ld=64))

    def test_randomized_geometry_split_and_broadcast_cases(self):
        rng = random.Random(20261106)
        for case in range(65):
            tiles = [rng.choice((1, 2, 4)) for _ in range(6)]
            descriptor = linear(m=rng.randint(1, 13), n=rng.randint(1, 15), k=rng.randint(1, 25),
                tile_m=tiles[0], tile_n=tiles[1], ifm_m=tiles[2], wgt_n=tiles[3], ifm_k=tiles[4], wgt_k=tiles[5],
                bias=rng.choice((False, True)), transpose_ifm=rng.choice((False, True)), transpose_wgt=rng.choice((False, True)),
                ifm_batch=rng.choice(((), (1,), (2,))), wgt_batch=(), extra_ops=0.25)
            architecture = target(ld=rng.choice((64, 128, 512, 4096)), st=1024, mesh=rng.choice(((1, 1), (2, 2))))
            with self.subTest(case=case):
                try:
                    legacy.compile_kernel_plan(descriptor, architecture)
                except ValueError:
                    with self.assertRaises(ValueError):
                        compact.compile_kernel_plan(descriptor, architecture)
                else:
                    self.assert_equivalent(descriptor, architecture, maximum=rng.choice((1, 2, 8)))

    def test_compile_and_metadata_never_build_concrete_commands_or_call_legacy(self):
        with ExitStack() as stack:
            for cls in (compact.CompiledCommand, compact.CompiledCommandChunk, compact.CompiledCommandGroup):
                stack.enter_context(patch.object(cls, "__init__", side_effect=AssertionError("eager execution object")))
            for name in ("compile_kernel_plan", "_general_units", "_general_commands", "create_linear_mapping_requisites"):
                stack.enter_context(patch.object(legacy, name, side_effect=AssertionError("legacy dependency")))
            for descriptor, architecture in ((linear(), target()),
                (linear(m=2, n=4, k=1024, tile_m=2, tile_n=2), target(ld=128)),
                (linear(ifm_m=2, wgt_n=2), target(ld=256))):
                plan = compact.compile_linear_plan(descriptor, architecture)
                self.assertTrue(plan.group_metadata(0).input_regions)
                self.assertFalse(hasattr(plan, "command_groups"))

    def test_k_and_output_growth_do_not_expand_the_serialized_program(self):
        sizes = []
        for k in (128, 32768):
            plan = compact.compile_linear_plan(linear(m=4, n=8, k=k), target(ld=256, st=1024))
            sizes.append(len(pickle.dumps(plan)))
            self.assertEqual(len(plan.programs), 1)
            self.assertLessEqual(len(plan.programs[0].steps), 2)
            self.assertEqual(len(plan.launches), 1)
        self.assertLess(abs(sizes[1] - sizes[0]), 64)
        self.assertGreater(plan.programs[0].step_count, 1000)

    def test_pickle_random_access_and_parameter_snapshot(self):
        descriptor = linear(bias=True, extra_ops=0.5)
        plan = self.assert_equivalent(descriptor, target(ld=512))
        expected = [group_key(g) for g in plan.iter_groups()]
        restored = pickle.loads(pickle.dumps(plan))
        descriptor.kernel_kwargs["extra_ops_per_output_element"] = 1000
        descriptor.input_tensors[0].shape = (1, 1)
        for group_id in reversed(range(plan.group_count)):
            self.assertEqual(group_key(restored.materialize_group(group_id)), expected[group_id])

    def test_entry_point_dispatch_and_chunk_limit(self):
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                compact.compile_linear_plan(linear(), target(), max_commands_per_chunk=invalid)
        with self.assertRaisesRegex(ValueError, "LINEAR"):
            compact.compile_linear_plan(MESH_KERNEL_ELEMENTWISE(tensor((4,), (2,)), tensor((4,), (2,))), target())


if __name__ == "__main__":
    unittest.main()
