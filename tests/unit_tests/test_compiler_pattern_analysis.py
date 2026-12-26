"""Ensure repetition measurements preserve operands, metadata, and launch order."""
from copy import deepcopy
import pickle
from types import SimpleNamespace
import unittest

import torch

from scripts.experiments.analyze_compiler_patterns import (
    analyze_plan, encode_affine_runs, encode_launch_nests, normalize_group, repeated_chunk_body, validate_runs,
)
from tests.compiler_lib_tests.legacy_runtime_reference import (
    BufferAccess, BufferOperand, BufferRef, BufferRegion, CommandKind, TileRef,
    TransferOperand, _CompiledCommand, _CompiledCommandChunk, _CompiledCommandGroup,
)
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_MEMCOPY


class CompilerPatternAnalysisTest(unittest.TestCase):
    def setUp(self):
        source = MeshTensorDescriptor((1024,), (32,), torch.bfloat16)
        output = MeshTensorDescriptor((1024,), (32,), torch.bfloat16)
        self.descriptor = MESH_KERNEL_MEMCOPY(source, output)

    def group(self, start=0, ops=16, schedule=None):
        ld = BufferRef(BufferRegion.LD, 0, 64)
        st = BufferRef(BufferRegion.ST, 0, 64)
        return _CompiledCommandGroup((
            _CompiledCommandChunk(0, (_CompiledCommand(CommandKind.LD,
                transfer_operands=(TransferOperand(TileRef(0, start), ld),)),)),
            _CompiledCommandChunk(1, (_CompiledCommand(CommandKind.EX, n_ops=ops,
                buffer_operands=(BufferOperand(ld, BufferAccess.READ), BufferOperand(st, BufferAccess.WRITE))),)),
            _CompiledCommandChunk(0, (_CompiledCommand(CommandKind.ST,
                transfer_operands=(TransferOperand(TileRef(1, start + 2), st),)),)),
        ), input_regions={0: ((start,), (1,), False)}, scheduling_key=schedule)

    def test_only_translation_is_removed_and_plan_is_unchanged(self):
        group = self.group()
        before = pickle.dumps(group)
        key, args, _, _ = normalize_group(group, self.descriptor)
        moved_key, moved_args, _, _ = normalize_group(self.group(7), self.descriptor)
        self.assertEqual(key, moved_key)
        self.assertNotEqual(args, moved_args)
        self.assertEqual(pickle.dumps(group), before)

    def test_ops_only_become_parameters_in_the_explicit_relaxation(self):
        a, b = self.group(ops=16), self.group(ops=17)
        self.assertNotEqual(normalize_group(a, self.descriptor)[0], normalize_group(b, self.descriptor)[0])
        ka, aa, _, _ = normalize_group(a, self.descriptor, True)
        kb, ab, _, _ = normalize_group(b, self.descriptor, True)
        self.assertEqual(ka, kb)
        self.assertNotEqual(aa, ab)

    def test_buffer_access_phase_and_footprint_are_not_erased(self):
        original = self.group()
        mutations = []
        phase = deepcopy(original)
        phase.chunks[1].chunk_type = 0
        mutations.append(phase)
        access = deepcopy(original)
        access.chunks[1].commands[0].buffer_operands[0].access = BufferAccess.READ_WRITE
        mutations.append(access)
        extent = deepcopy(original)
        extent.input_regions[0] = ((0,), (2,), False)
        mutations.append(extent)
        key = normalize_group(original, self.descriptor)[0]
        for changed in mutations:
            self.assertNotEqual(key, normalize_group(changed, self.descriptor)[0])

    def test_transfer_order_and_duplicate_occurrences_are_preserved(self):
        group = self.group()
        command = group.chunks[0].commands[0]
        command.transfer_operands = command.transfer_operands + (TransferOperand(TileRef(0, 1), BufferRef(BufferRegion.LD, 64, 64)),)
        other = deepcopy(group)
        other.chunks[0].commands[0].transfer_operands = tuple(reversed(command.transfer_operands))
        repeated = deepcopy(group)
        repeated.chunks[0].commands[0].transfer_operands = (command.transfer_operands[0], command.transfer_operands[0])
        key = normalize_group(group, self.descriptor)[0]
        self.assertNotEqual(key, normalize_group(other, self.descriptor)[0])
        self.assertNotEqual(key, normalize_group(repeated, self.descriptor)[0])

    def test_scheduling_values_remain_launch_arguments(self):
        ka, aa, _, _ = normalize_group(self.group(schedule=(0, 0)), self.descriptor)
        kb, ab, _, _ = normalize_group(self.group(schedule=(0, 3)), self.descriptor)
        self.assertEqual(ka, kb)
        self.assertNotEqual(aa, ab)

    def test_byte_anchors_preserve_intra_tile_offsets(self):
        first, second = self.group(), self.group()
        for c in first.iter_commands():
            for op in c.transfer_operands:
                op.buffer.size = 16
        for c in second.iter_commands():
            for op in c.transfer_operands:
                op.buffer.size = 16
                op.tensor_byte_offset = 16
        self.assertNotEqual(normalize_group(first, self.descriptor)[0], normalize_group(second, self.descriptor)[0])
        ka, aa, _, _ = normalize_group(first, self.descriptor, byte_anchors=True)
        kb, ab, _, _ = normalize_group(second, self.descriptor, byte_anchors=True)
        self.assertEqual(ka, kb)
        self.assertNotEqual(aa, ab)

    def test_affine_runs_preserve_all_arguments_and_program_switches(self):
        calls = [(0, (i, 100 - 2 * i)) for i in range(6)] + [(1, (0,)), (1, (2,)), (0, (99, 1))]
        runs = encode_affine_runs(calls)
        validate_runs(calls, runs)
        self.assertEqual(runs[0], (0, (0, 100), (1, -2), 6))
        self.assertEqual(len(runs), 4)

    def test_non_affine_arguments_do_not_form_a_false_run(self):
        calls = [(0, (0, 0)), (0, (1, 1)), (0, (2, 3))]
        runs = encode_affine_runs(calls)
        validate_runs(calls, runs)
        self.assertEqual([n for _, _, _, n in runs], [1, 1, 1])

    def test_nested_loops_preserve_short_rows_and_tensor_specific_steps(self):
        calls = [(0, (inner * 8, outer * 8, outer + inner * 4))
                 for outer in range(4) for inner in range(2)]
        loops = encode_launch_nests(calls)
        self.assertEqual(len(loops), 1)
        self.assertEqual(loops[0][2:4], (((8, 0, 4), (0, 8, 1)), (2, 4)))

    def test_nested_loops_do_not_merge_different_programs(self):
        calls = [(program, (inner,)) for program in (0, 1) for inner in range(4)]
        loops = encode_launch_nests(calls)
        self.assertEqual([loop[0] for loop in loops], [0, 1])
        self.assertTrue(all(len(loop[3]) == 1 for loop in loops))

    def test_internal_repeat_requires_matching_period_and_strides(self):
        records = []
        for i in range(6):
            records.extend((('load', (4 * i,), 128), ('compute', (), 64)))
        cost, covered, loops, periods = repeated_chunk_body(records)
        self.assertLess(cost, sum(r[2] for r in records))
        self.assertEqual((covered, loops, periods), (12, 1, {2: 1}))
        changed = list(records)
        changed[4] = ('load', (9,), 128)
        changed_cost, _, changed_loops, _ = repeated_chunk_body(changed, max_period=2)
        self.assertGreater(changed_cost, cost)
        self.assertGreater(changed_loops, 1)

    def test_complete_analysis_counts_instances_and_dictionary_separately(self):
        groups = tuple(self.group(i) for i in range(8))
        plan = SimpleNamespace(iter_groups=lambda: iter(groups), group_count=len(groups))
        result = analyze_plan(plan, self.descriptor)
        self.assertEqual((result['groups'], result['programs']), (8, 1))
        self.assertEqual((result['affine_groups'], result['launch_records']), (8, 1))
        self.assertGreater(result['compression_ratio'], 1)


if __name__ == '__main__':
    unittest.main()
