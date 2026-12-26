"""Compare compact FlashAttention invocation rules with production plans."""

from contextlib import ExitStack
import pickle
import random
import unittest
from unittest.mock import patch

import torch

from neuromta.system.software.utils import compiler_lib as compact
from tests.compiler_lib_tests import legacy_compiler_reference as legacy
from neuromta.system.software.utils.kernel import MESH_KERNEL_SDPA, MESH_KERNEL_ELEMENTWISE
import test_elementwise_plan as elementwise_tests
from test_elementwise_plan import group_key, target, tensor


def sdpa(q_len=7, kv_len=11, dim=7, *, batch=1, heads=4, kv_heads=2, q_tile=2, kv_tile=2,
         dim_tile=4, q_chunk=4, kv_chunk=4, causal=False, mask=None, max_cores=16):
    query = tensor((batch, heads, q_len, dim), (1, 1, q_tile, dim_tile))
    key = tensor((batch, kv_heads, kv_len, dim), (1, 1, kv_tile, dim_tile))
    value = tensor(key.shape, key.tile_shape)
    output = tensor(query.shape, query.tile_shape)
    return MESH_KERNEL_SDPA(query, key, value, output, mask=mask, is_causal=causal,
        q_chunk_size=q_chunk, kv_chunk_size=kv_chunk, max_cores_per_head=max_cores)


class SDPAPlanTest(unittest.TestCase):
    assert_equivalent = elementwise_tests.ElementwisePlanTest.assert_equivalent

    def test_noncausal_batch_heads_and_boundary_tiles(self):
        for descriptor in (sdpa(), sdpa(batch=2), sdpa(q_len=1, kv_len=1, q_chunk=2, kv_chunk=2),
                           sdpa(q_len=16, kv_len=20, dim=8, q_chunk=8, kv_chunk=6)):
            self.assert_equivalent(descriptor, target(ld=32768, st=32768))

    def test_causal_prefixes_and_decode(self):
        for q_len, kv_len in ((1, 19), (7, 7), (7, 13), (17, 19)):
            with self.subTest(q=q_len, kv=kv_len):
                plan = self.assert_equivalent(sdpa(q_len=q_len, kv_len=kv_len, causal=True), target(ld=32768, st=32768))
                self.assertEqual(len(plan.programs), 1)
                self.assertEqual(len(plan.launches), 1)

    def test_grouped_query_multiquery_and_full_multihead(self):
        for heads, kv_heads in ((8, 1), (6, 2), (4, 4)):
            self.assert_equivalent(sdpa(heads=heads, kv_heads=kv_heads, causal=True), target(ld=32768, st=32768))

    def test_mask_ranks_broadcasts_and_dtypes(self):
        for shape, tile in (((11,), (2,)), ((7, 11), (2, 2)), ((1, 11), (1, 2)),
            ((7, 1), (2, 1)), ((4, 7, 11), (1, 2, 2)), ((2, 1, 7, 11), (1, 1, 2, 2)),
            ((2, 4, 1, 1), (1, 1, 1, 1))):
            for dtype in (torch.bfloat16, torch.float32):
                self.assert_equivalent(sdpa(batch=2, causal=True, mask=tensor(shape, tile, dtype)),
                                       target(ld=32768, st=32768))

    def test_mismatched_query_kv_tiles_and_padded_dimension(self):
        for q_tile, kv_tile in ((2, 4), (4, 2), (1, 3)):
            self.assert_equivalent(sdpa(q_tile=q_tile, kv_tile=kv_tile, q_chunk=2 * q_tile,
                kv_chunk=2 * kv_tile, q_len=9, kv_len=13, dim=11, causal=True), target(ld=32768, st=32768))

    def test_chunk_schedule_and_slot_lifetimes_at_each_wave_width(self):
        for maximum in (1, 2, 3, 8):
            for blocks in (1, 2, 3, 6):
                descriptor = sdpa(q_len=2, kv_len=2 * blocks, q_chunk=2, kv_chunk=2)
                plan = self.assert_equivalent(descriptor, target(ld=32768, st=32768), maximum)
                group = plan.materialize_group(0)
                recipe = compact.SDPAChunks(blocks, maximum)
                self.assertEqual(len(recipe), len(group.chunks))
                self.assertTrue(all(len(chunk.commands) <= maximum for chunk in group.chunks))
                for chunk in group.chunks:
                    for command in chunk.commands:
                        for ref in command.buffer_refs:
                            if ref.scope == compact.BufferScope.STREAM:
                                self.assertEqual(ref.slot, chunk.chunk_type ^ int(command.kind == compact.CommandKind.EX))

    def test_selected_chunk_shrinking_and_aligned_state_layout(self):
        for architecture in (target(ld=2048, st=2048), target(ld=4096, st=2048, alignment=64),
                             target(ld=8192, st=4096, alignment=256)):
            descriptor = sdpa(q_len=19, kv_len=23, q_chunk=16, kv_chunk=16, causal=True)
            plan = self.assert_equivalent(descriptor, architecture)
            if architecture.ld_buffer_size == 2048:
                self.assertLess(plan.programs[0].q_chunk + plan.programs[0].kv_chunk, 32)
            original = legacy.compile_kernel_plan(descriptor, architecture)
            self.assertEqual(plan._test_params, original._test_params)
            for region in compact.BufferRegion:
                self.assertGreater(plan.buffer_layout[region].state_blocks, 0)

    def test_minimum_and_actual_layout_capacity_failures(self):
        # Alignment can invalidate the STREAM/STATE layout after the slot estimate passes.
        for architecture in (target(ld=8), target(st=8), target(ld=144, st=2048, alignment=64),
                             target(ld=256, st=256, alignment=256)):
            descriptor = sdpa(q_len=2, kv_len=2, dim=4, heads=1, kv_heads=1, q_chunk=2, kv_chunk=2)
            for compile_plan in (legacy.compile_kernel_plan, compact.compile_sdpa_plan):
                with self.subTest(ld=architecture.ld_buffer_size, st=architecture.st_buffer_size):
                    with self.assertRaises(ValueError):
                        compile_plan(descriptor, architecture)

    def test_query_order_scheduling_keys_and_head_mapping_limits(self):
        plan = self.assert_equivalent(sdpa(batch=2, heads=6, kv_heads=2, q_len=9, max_cores=2),
                                      target(ld=32768, st=32768))
        self.assertEqual(plan.work_grid, (12, 2))
        self.assertEqual(plan.max_cores_per_head, 2)
        expected = [(batch, head) for batch in range(2) for query in range(3) for head in range(6)]
        self.assertEqual([plan.group_metadata(i).scheduling_key for i in range(plan.group_count)], expected)

    def test_input_aliases_retain_qkv_transfers(self):
        descriptor = sdpa(q_len=8, kv_len=8, heads=2, kv_heads=2)
        descriptor.input_tensors[1] = descriptor.input_tensors[0]
        descriptor.input_tensors[2] = descriptor.input_tensors[0]
        plan = self.assert_equivalent(descriptor, target(ld=32768, st=32768))
        group = plan.materialize_group(0)
        ids = {op.tile.tensor_index for cmd in group.iter_commands() for op in cmd.transfer_operands
               if cmd.kind == compact.CommandKind.LD}
        self.assertEqual(ids, {0, 1, 2})

    def test_views_and_independent_output_ownership(self):
        descriptor = sdpa(batch=2, heads=2, kv_heads=1)
        query = descriptor.input_tensors[0]
        root = tensor((2, 2, 7, 7), query.tile_shape)
        descriptor.input_tensors[0] = tensor(query.shape, query.tile_shape).bind_view(root, "permute", ((1, 0, 2, 3),))
        descriptor.output_tensors[0] = tensor(query.shape, query.tile_shape).bind_view(
            tensor(query.shape, query.tile_shape), "permute", ((1, 0, 2, 3),))
        self.assert_equivalent(descriptor, target(ld=32768, st=32768))
        descriptor = sdpa(heads=4, kv_heads=1)
        query = descriptor.input_tensors[0]
        descriptor.input_tensors[0] = tensor(query.shape, query.tile_shape).bind_view(
            tensor((1, 1, 7, 7), query.tile_shape), "expand")
        self.assert_equivalent(descriptor, target(ld=32768, st=32768))
        descriptor = sdpa(heads=2, kv_heads=2)
        descriptor.output_tensors[0] = descriptor.input_tensors[0]
        self.assert_equivalent(descriptor, target(ld=32768, st=32768))
        descriptor = sdpa(q_len=8, kv_len=8, heads=2, kv_heads=2)
        descriptor.input_tensors[1] = descriptor.input_tensors[0]
        descriptor.output_tensors[0] = descriptor.input_tensors[0]
        for compile_plan in (legacy.compile_kernel_plan, compact.compile_sdpa_plan):
            with self.assertRaisesRegex(ValueError, "Cross-group"):
                compile_plan(descriptor, target(ld=32768, st=32768))

    def test_valid_pair_formula_matches_explicit_causal_rows(self):
        rng = random.Random(20261106)
        for case in range(80):
            q_len = rng.randint(1, 23)
            kv_len = q_len + rng.randint(0, 17)
            plan = compact.compile_sdpa_plan(sdpa(q_len=q_len, kv_len=kv_len, causal=True,
                q_chunk=2 * rng.randint(1, 5), kv_chunk=2 * rng.randint(1, 5)), target(ld=32768, st=32768))
            program = plan.programs[0]
            for ordinal in range(0, plan.group_count, 4):
                _, _, start, end = program.query(ordinal)
                for block in range(program.block_count(ordinal)):
                    low, high = block * program.kv_chunk, min(kv_len, (block + 1) * program.kv_chunk)
                    pairs = sum(max(0, min(high, kv_len - q_len + row + 1) - low) for row in range(start, end))
                    self.assertEqual(program.valid_pairs(ordinal, block), pairs, (case, ordinal, block))

    def test_randomized_geometry_masks_and_buffer_pressure(self):
        rng = random.Random(271828)
        for case in range(55):
            q_tile, kv_tile = rng.choice((1, 2, 4)), rng.choice((1, 2, 4))
            q_len, kv_extra = rng.randint(1, 11), rng.randint(0, 9)
            kv_len = q_len + kv_extra
            mask = tensor((q_len, kv_len), (q_tile, kv_tile), rng.choice((torch.bfloat16, torch.float32))) if case % 3 == 0 else None
            descriptor = sdpa(q_len=q_len, kv_len=kv_len, dim=rng.randint(1, 11), heads=2, kv_heads=rng.choice((1, 2)),
                q_tile=q_tile, kv_tile=kv_tile, q_chunk=q_tile * rng.randint(1, 4), kv_chunk=kv_tile * rng.randint(1, 4),
                causal=bool(case % 2), mask=mask)
            architecture = target(ld=rng.choice((128, 256, 1024, 8192)), st=rng.choice((128, 512, 4096)),
                                  alignment=rng.choice((1, 16, 64)))
            with self.subTest(case=case):
                try:
                    legacy.compile_kernel_plan(descriptor, architecture)
                except ValueError:
                    with self.assertRaises(ValueError):
                        compact.compile_sdpa_plan(descriptor, architecture)
                else:
                    self.assert_equivalent(descriptor, architecture, maximum=rng.choice((1, 2, 3, 8)))

    def test_compilation_and_metadata_do_not_construct_commands_or_call_legacy(self):
        with ExitStack() as stack:
            for cls in (compact.CompiledCommand, compact.CompiledCommandChunk, compact.CompiledCommandGroup):
                stack.enter_context(patch.object(cls, "__init__", side_effect=AssertionError("eager execution object")))
            for name in ("compile_kernel_plan", "_sdpa_units", "select_sdpa_chunks", "_compile_command_group"):
                stack.enter_context(patch.object(legacy, name, side_effect=AssertionError("legacy dependency")))
            plan = compact.compile_sdpa_plan(sdpa(causal=True), target(ld=32768, st=32768))
            self.assertIsNotNone(plan.group_metadata(plan.group_count - 1))
            self.assertFalse(hasattr(plan, "command_groups"))

    def test_kv_and_query_growth_keep_a_single_body_and_call_range(self):
        sizes = []
        for q_len, kv_len, heads in ((8, 8, 2), (1024, 4096, 32)):
            plan = compact.compile_sdpa_plan(sdpa(q_len=q_len, kv_len=kv_len, heads=heads, kv_heads=2,
                q_chunk=4, kv_chunk=4, causal=True), target(ld=32768, st=32768))
            self.assertEqual((len(plan.programs), len(plan.launches)), (1, 1))
            sizes.append(len(pickle.dumps(plan)))
        self.assertLess(abs(sizes[1] - sizes[0]), 64)
        self.assertEqual(plan.group_count, 8192)
        self.assertEqual(plan.programs[0].block_count(plan.group_count - 1), 1024)

    def test_pickle_random_access_snapshot_and_diagnostic_independence(self):
        descriptor = sdpa(batch=2, causal=True)
        plan = self.assert_equivalent(descriptor, target(ld=32768, st=32768))
        before = [group_key(group) for group in plan.iter_groups()]
        restored = pickle.loads(pickle.dumps(plan))
        restored._test_params.clear()
        descriptor.kernel_kwargs["is_causal"] = False
        descriptor.input_tensors[0].shape = (1, 1, 1, 1)
        for group_id in reversed(range(plan.group_count)):
            restored.group_metadata(group_id)._test_params.clear()
            self.assertEqual(group_key(restored.materialize_group(group_id)), before[group_id])
        empty_ex = [command for command in restored.materialize_group(0).iter_commands()
                    if command.kind == compact.CommandKind.EX and not command._test_params]
        self.assertTrue(empty_ex)

    def test_entry_point_and_chunk_limit(self):
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                compact.compile_sdpa_plan(sdpa(), target(), max_commands_per_chunk=invalid)
        with self.assertRaisesRegex(ValueError, "SDPA"):
            compact.compile_sdpa_plan(MESH_KERNEL_ELEMENTWISE(tensor((4,), (2,)), tensor((4,), (2,))), target())


if __name__ == "__main__":
    unittest.main()
