"""Compare compact byte-copy programs and alias components with the oracle."""

from contextlib import ExitStack
import pickle
import random
import unittest
from unittest.mock import patch

import torch

from neuromta.system.software.utils import compiler_lib as compact
from tests.compiler_lib_tests import legacy_compiler_reference as legacy
from neuromta.system.software.utils.kernel import MESH_KERNEL_MEMCOPY, MESH_KERNEL_ELEMENTWISE
import test_elementwise_plan as elementwise_tests
from test_elementwise_plan import group_key, target, tensor


class MemCopyPlanTest(unittest.TestCase):
    assert_equivalent = elementwise_tests.ElementwisePlanTest.assert_equivalent

    def test_regular_copy_and_subtile_packet_splitting(self):
        for shape, tile in (((3, 17), (1, 4)), ((7, 19), (2, 8)), ((16, 32), (4, 8))):
            descriptor = MESH_KERNEL_MEMCOPY(tensor(shape, tile), tensor(shape, tile))
            for ld, st in ((4096, 1024), (16, 32), (30, 22)):
                self.assert_equivalent(descriptor, target(ld=ld, st=st))

    def test_read_only_write_only_and_empty_copy(self):
        source, output = tensor((3, 17), (1, 4)), tensor((3, 17), (1, 4))
        for descriptor in (MESH_KERNEL_MEMCOPY(source, src_traffic_bytes=97),
                           MESH_KERNEL_MEMCOPY(None, output, dst_traffic_bytes=33),
                           MESH_KERNEL_MEMCOPY(source, source, src_traffic_bytes=0, dst_traffic_bytes=0)):
            for maximum in (1, 2, 8):
                self.assert_equivalent(descriptor, target(ld=16, st=32), maximum)

    def test_partial_traffic_and_different_source_destination_tiles(self):
        for read, write in ((0, 1), (1, 0), (37, 25), (99, 8), (199, 157)):
            descriptor = MESH_KERNEL_MEMCOPY(tensor((3, 17), (1, 4)), tensor((2, 9), (1, 3)),
                range_aware=True, src_traffic_bytes=read, dst_traffic_bytes=write)
            self.assert_equivalent(descriptor, target(ld=30, st=22))

    def test_gather_uses_the_existing_deterministic_source_rule(self):
        source, output = tensor((3, 17), (1, 4)), tensor((2, 9), (1, 4))
        plan = self.assert_equivalent(MESH_KERNEL_MEMCOPY(source, output, gather=True), target(ld=8, st=8))
        flats = [op.tile.tile_index for group in plan.iter_groups() for cmd in group.iter_commands()
                 if cmd.kind == compact.CommandKind.LD for op in cmd.transfer_operands]
        expected = [((index * 1315423911) % 15) for index in range(6) for part in range(2)]
        self.assertEqual(flats, expected)

    def test_metadata_partial_tiles_and_multiple_inputs(self):
        source, output = tensor((3, 17), (1, 4)), tensor((2, 9), (1, 4))
        metadata = [tensor((1, 7), (1, 4)), tensor((5,), (3,), torch.int32)]
        descriptor = MESH_KERNEL_MEMCOPY(source, output, metadata_inputs=metadata, gather=True)
        for architecture in (target(ld=8, st=16), target(ld=128, st=64), target(ld=4096, st=1024)):
            plan = self.assert_equivalent(descriptor, architecture)
            totals = sum(group._test_params["read_bytes"] for group in plan.iter_groups())
            self.assertEqual(totals, 6 * source.get_tile_size() + sum(item.get_size() for item in metadata))
        self.assert_equivalent(MESH_KERNEL_MEMCOPY(None, output, metadata_inputs=metadata), target(ld=16, st=32))

    def test_final_partial_packet_can_share_the_previous_batch(self):
        descriptor = MESH_KERNEL_MEMCOPY(tensor((5,), (1,)), tensor((5,), (1,)), src_traffic_bytes=9, dst_traffic_bytes=9)
        self.assert_equivalent(descriptor, target(ld=6, st=6, mesh=(1, 1)))
        descriptor = MESH_KERNEL_MEMCOPY(tensor((7,), (4,)), tensor((7,), (4,)), src_traffic_bytes=10, dst_traffic_bytes=10)
        plan = self.assert_equivalent(descriptor, target(ld=20, st=20, mesh=(1, 1)))
        self.assertEqual(plan.group_count, 1)

    def test_repeated_overlapping_writes_merge_sequential_batches(self):
        descriptor = MESH_KERNEL_MEMCOPY(tensor((4,), (4,)), tensor((4,), (4,)), src_traffic_bytes=72, dst_traffic_bytes=72)
        for maximum in (1, 2, 8):
            plan = self.assert_equivalent(descriptor, target(ld=16, st=16), maximum)
            self.assertEqual(plan.group_count, 1)
            self.assertEqual(len(plan.materialize_group(0).chunks), 27)

    def test_in_place_aliases_permuted_and_expanded_views(self):
        source = tensor((4, 4), (1, 1))
        self.assert_equivalent(MESH_KERNEL_MEMCOPY(source, source), target(ld=8, st=8))
        transpose = tensor(source.shape, source.tile_shape).bind_view(source, "permute", ((1, 0),))
        plan = self.assert_equivalent(MESH_KERNEL_MEMCOPY(source, transpose), target(ld=4, st=4))
        self.assertGreater(len(plan.programs), 1)
        self.assertTrue(any(body.selection is not None for body in plan.programs))
        root = tensor((1, 4), (1, 1))
        expanded = tensor((4, 4), (1, 1)).bind_view(root, "expand")
        self.assert_equivalent(MESH_KERNEL_MEMCOPY(source, expanded), target(ld=4, st=4))

    def test_metadata_aliases_output_are_in_the_same_component(self):
        output = tensor((4, 8), (1, 2))
        descriptor = MESH_KERNEL_MEMCOPY(tensor(output.shape, output.tile_shape), output, metadata_inputs=[output])
        self.assert_equivalent(descriptor, target(ld=8, st=8))

    def test_capacity_alignment_and_chunk_limits(self):
        descriptor = MESH_KERNEL_MEMCOPY(tensor((17,), (4,)), tensor((17,), (4,)))
        self.assert_equivalent(descriptor, target(ld=64, st=64, alignment=8))
        for compile_plan in (legacy.compile_kernel_plan, compact.compile_memcopy_plan):
            with self.assertRaises(ValueError):
                compile_plan(descriptor, target(ld=30, st=30, alignment=16))
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                compact.compile_memcopy_plan(descriptor, target(), max_commands_per_chunk=invalid)

    def test_randomized_sizes_modes_and_packet_boundaries(self):
        rng = random.Random(7901)
        for case in range(85):
            source = tensor((rng.randint(1, 19),), (rng.randint(1, 7),))
            output = tensor((rng.randint(1, 19),), (rng.randint(1, 7),))
            mode = rng.choice(("range", "gather", "read", "write"))
            source = None if mode == "write" else source
            output = None if mode == "read" else output
            metadata = [tensor((rng.randint(1, 9),), (3,))] if case % 3 == 0 else []
            descriptor = MESH_KERNEL_MEMCOPY(source, output, range_aware=True, gather=mode == "gather", metadata_inputs=metadata,
                src_traffic_bytes=rng.randint(0, 93) if source is not None else 0,
                dst_traffic_bytes=rng.randint(0, 93) if output is not None else 0)
            architecture = target(ld=rng.choice((8, 16, 30, 128)), st=rng.choice((8, 22, 64)), mesh=rng.choice(((1, 1), (2, 2))))
            with self.subTest(case=case, mode=mode):
                self.assert_equivalent(descriptor, architecture, maximum=rng.choice((1, 2, 8)))

    def test_compilation_and_metadata_never_create_commands_or_call_legacy(self):
        source, output = tensor((4, 4), (1, 1)), tensor((4, 4), (1, 1))
        descriptors = [MESH_KERNEL_MEMCOPY(source, output), MESH_KERNEL_MEMCOPY(source, output, dst_traffic_bytes=101),
                       MESH_KERNEL_MEMCOPY(source, tensor(source.shape, source.tile_shape).bind_view(source, "permute", ((1, 0),)))]
        with ExitStack() as stack:
            for cls in (compact.CompiledCommand, compact.CompiledCommandChunk, compact.CompiledCommandGroup):
                stack.enter_context(patch.object(cls, "__init__", side_effect=AssertionError("eager execution object")))
            for name in ("compile_kernel_plan", "_copy_units", "_merge_copy_groups", "_compile_command_group"):
                stack.enter_context(patch.object(legacy, name, side_effect=AssertionError("legacy dependency")))
            for descriptor in descriptors:
                plan = compact.compile_memcopy_plan(descriptor, target(ld=8, st=8))
                self.assertIsNotNone(plan.group_metadata(plan.group_count - 1))
                self.assertFalse(hasattr(plan, "command_groups"))

    def test_packet_and_tile_growth_remain_compact(self):
        for repeated in (False, True):
            sizes = []
            for count in (32, 8192):
                source = tensor((4 if repeated else count,), (4,))
                output = tensor(source.shape, source.tile_shape)
                descriptor = MESH_KERNEL_MEMCOPY(source, output, src_traffic_bytes=count * 2, dst_traffic_bytes=count * 2)
                plan = compact.compile_memcopy_plan(descriptor, target(ld=16, st=16))
                self.assertEqual(len(plan.programs), 1)
                self.assertLessEqual(len(plan.programs[0].runs), 2)
                self.assertLessEqual(len(plan.launches), 2)
                sizes.append(len(pickle.dumps(plan)))
            self.assertLess(abs(sizes[1] - sizes[0]), 64)

    def test_pickle_snapshot_random_access_and_diagnostics(self):
        source = tensor((4, 4), (1, 1))
        output = tensor(source.shape, source.tile_shape).bind_view(source, "permute", ((1, 0),))
        descriptor = MESH_KERNEL_MEMCOPY(source, output)
        plan = self.assert_equivalent(descriptor, target(ld=4, st=4))
        expected = [group_key(group) for group in plan.iter_groups()]
        restored = pickle.loads(pickle.dumps(plan))
        restored._test_params.clear()
        descriptor.kernel_kwargs["gather"] = True
        source.shape = (1, 1)
        for group_id in reversed(range(plan.group_count)):
            restored.group_metadata(group_id)._test_params.clear()
            self.assertEqual(group_key(restored.materialize_group(group_id)), expected[group_id])

    def test_entry_point_rejects_other_kernel_types(self):
        with self.assertRaisesRegex(ValueError, "MEMCOPY"):
            compact.compile_memcopy_plan(MESH_KERNEL_ELEMENTWISE(tensor((4,), (2,)), tensor((4,), (2,))), target())


if __name__ == "__main__":
    unittest.main()
