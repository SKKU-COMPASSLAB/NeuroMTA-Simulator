"""Geometry-only traffic estimates, exact small cases and bounded scaling."""
from contextlib import ExitStack
import math
import pickle
import sys
import unittest
from unittest.mock import patch

from neuromta.system.software.utils import compiler_lib as lib
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR, MESH_KERNEL_MEMCOPY, MESH_KERNEL_REDUCTION, MESH_KERNEL_SDPA,
)
from test_elementwise_plan import target, tensor
from materialized_plan_validation import cases


def byte_totals(records):
    totals = {}
    for item in records:
        key = item.tensor_index, int(item.direction)
        totals[key] = totals.get(key, 0) + item.transfer_bytes
    return totals


def actual_totals(group):
    totals = {}
    for command in group.iter_commands():
        for operand in command.transfer_operands:
            direction = lib.BufferAccess.WRITE if command.kind == lib.CommandKind.ST else lib.BufferAccess.READ
            key = operand.tile.tensor_index, int(direction)
            totals[key] = totals.get(key, 0) + operand.buffer.size
    return totals


class TrafficGeometryTest(unittest.TestCase):
    def test_all_families_estimate_without_commands_packets_or_tile_lookup(self):
        for name, factory in cases().items():
            with self.subTest(kernel=name):
                plan = lib.compile_kernel_plan(factory(), target(ld=4096, st=4096))
                before = pickle.dumps(plan)
                with ExitStack() as guards:
                    for cls in (lib.CompiledCommand, lib.TransferOperand, lib.BufferOperand):
                        guards.enter_context(patch.object(cls, '__init__', side_effect=AssertionError('concrete object')))
                    for program in plan.programs:
                        for method in ('materialize', 'metadata', 'source_inputs', 'iter_packets', 'input_tiles',
                                       'iter_steps', 'packet', 'iter_batches', 'query_tiles', 'kv_tiles'):
                            if hasattr(program, method):
                                guards.enter_context(patch.object(program, method, side_effect=AssertionError(method)))
                    for group_id in range(plan.group_count):
                        records = plan.estimate_group_traffic(group_id)
                        for record in records:
                            self.assertTrue(math.isfinite(record.transfer_bytes))
                            self.assertGreater(record.transfer_bytes, 0)
                            self.assertGreaterEqual(record.transfer_bytes, record.unique_bytes)
                            layout = plan.programs[0].output if record.direction == lib.BufferAccess.WRITE else plan.programs[0].inputs[record.tensor_index]
                            self.assertEqual(len(layout.grid), len(record.region[0]))
                            for low, size, bound in zip(*record.region, layout.grid):
                                self.assertGreaterEqual(low, 0)
                                self.assertGreaterEqual(size, 0)
                                self.assertLessEqual(low + size, bound)
                self.assertEqual(before, pickle.dumps(plan))

    def assert_exact(self, descriptor, architecture=None):
        plan = lib.compile_kernel_plan(descriptor, architecture or target(ld=4096, st=4096))
        for group_id in range(plan.group_count):
            self.assertEqual(byte_totals(plan.estimate_group_traffic(group_id)),
                             actual_totals(plan.materialize_group(group_id)), f'Group {group_id}')
        return plan

    def test_regular_broadcast_alias_and_boundary_elementwise(self):
        for shape in ((3, 17), (4, 16)):
            source = tensor(shape, (1, 4))
            self.assert_exact(MESH_KERNEL_ELEMENTWISE([source, source, tensor((1, 1), (1, 1))], tensor(shape, (1, 4))))

    def test_linear_transpose_and_split_k(self):
        for transpose in (False, True):
            a = tensor((32, 16) if transpose else (16, 32), (4, 4))
            b = tensor((32, 16) if transpose else (16, 32), (4, 4))
            descriptor = MESH_KERNEL_LINEAR(a, b, tensor((16, 16), (4, 4)), transpose_ifm=transpose, transpose_wgt=transpose)
            for ld in (256, 8192):
                self.assert_exact(descriptor, target(ld=ld, st=4096))

    def test_reduction_has_no_external_accumulator_traffic(self):
        for ld in (32, 4096):
            self.assert_exact(MESH_KERNEL_REDUCTION(tensor((3, 64), (1, 4)), tensor((3,), (1,))), target(ld=ld, st=4096))

    def test_sdpa_causal_gqa_and_mask_prefix(self):
        plan = self.assert_exact(cases()['sdpa']())
        for group in range(plan.group_count):
            records = plan.estimate_group_traffic(group)
            self.assertEqual(len(records), 5)

    def test_partial_repeated_gather_metadata_and_view_copy_bytes(self):
        for name in ('memcopy', 'memcopy.gather', 'memcopy.read', 'memcopy.write', 'memcopy.view'):
            with self.subTest(kernel=name):
                self.assert_exact(cases()[name](), target(ld=32, st=64))
        descriptor = MESH_KERNEL_MEMCOPY(tensor((3, 17), (1, 4)), tensor((3, 17), (1, 4)), src_traffic_bytes=233, dst_traffic_bytes=155)
        self.assert_exact(descriptor, target(ld=32, st=64))

    def test_view_traffic_is_marked_approximate(self):
        source = tensor((4, 4), (1, 1))
        view = tensor((4, 4), (1, 1)).bind_view(source, 'permute', ((1, 0),))
        plan = lib.compile_kernel_plan(MESH_KERNEL_ELEMENTWISE(view, tensor((4, 4), (1, 1))), target())
        self.assertTrue(plan.estimate_group_traffic(0)[0].approximate)

    def test_geometry_call_count_does_not_scale_with_kv_iterations(self):
        counts = []
        for length in (128, 32768):
            tile = (1, 1, 32, 32)
            descriptor = MESH_KERNEL_SDPA(tensor((1, 1, 1, 32), tile), tensor((1, 1, length, 32), tile),
                tensor((1, 1, length, 32), tile), tensor((1, 1, 1, 32), tile), is_causal=True)
            plan = lib.compile_kernel_plan(descriptor, target(ld=131072, st=131072))
            events = []
            def profile(frame, event, arg):
                if event == 'call' and frame.f_code.co_filename == lib.__file__:
                    events.append(frame.f_code.co_name)
            sys.setprofile(profile)
            try:
                records = plan.estimate_group_traffic(0)
            finally:
                sys.setprofile(None)
            counts.append(len(events))
            self.assertEqual(records[1].transfer_bytes, length // 32 * 2048)
        self.assertEqual(counts[0], counts[1])


if __name__ == '__main__':
    unittest.main()
