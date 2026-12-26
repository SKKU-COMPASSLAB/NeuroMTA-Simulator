"""Conservative Conv locality regions and placement-local Group mapping reuse."""

import pickle
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from neuromta.system.software.utils import compiler_lib as lib, runtime_utils as ru
from neuromta.system.software.utils.descriptor import MeshMemoryType
from test_conv2d_plan import conv, pool
from test_elementwise_plan import target, tensor


def enumerated_region(program, start, count, reference):
    points = set()
    for ordinal in range(start, start + count):
        points.update(program.source_inputs(ordinal).get(reference, ()))
    if not points:
        return None
    low = tuple(min(axis) for axis in zip(*points))
    extent = tuple(max(axis) - first + 1 for axis, first in zip(zip(*points), low))
    return low, extent, len(points) != np.prod(extent)


class ConvMappingMetadataTest(unittest.TestCase):
    def assert_regions(self, descriptor, *, exhaustive=False):
        plan = lib.compile_kernel_plan(descriptor, target(ld=512, st=2048))
        before = pickle.dumps(plan)
        groups = range(plan.group_count) if exhaustive else sorted({0, plan.group_count // 2, plan.group_count - 1})
        for group_id in groups:
            program = plan.group_program(group_id)
            start, count = plan.group_call(group_id)
            for reference in range(len(program.inputs)):
                with self.subTest(group=group_id, reference=reference):
                    expected = plan.materialize_group(group_id).input_regions.get(reference)
                    actual = plan.mapping_metadata(group_id, reference).input_regions.get(reference)
                    if expected is not None:
                        self.assertIsNotNone(actual)
                        self.assertTrue(all(a <= b and b + n <= a + m
                                            for a, m, b, n in zip(*actual[:2], *expected[:2])))
        self.assertEqual(pickle.dumps(plan), before)

    def test_conv_pool_grouped_depthwise_and_mismatched_tiles(self):
        for descriptor in (
            conv(batch=2, bias=True), conv(ci=6, co=10, groups=2, bias=True),
            conv(ci=6, co=12, groups=6),
            conv(stride=(2, 1), dilation=(2, 1), padding=(2, 0, 1, 3)),
            conv(ifm_tile=(1, 2, 2, 1), output_tile=(1, 1, 1, 4)),
            pool('avg'), pool('max', stride=(2, 1), dilation=(1, 2)),
            conv(h=1, w=1, ci=1, co=1, kernel=(1, 1), padding=(2, 2, 2, 2),
                 ifm_tile=(1, 1, 1, 1), output_tile=(1, 1, 1, 1), weight_tile=(1, 1, 1, 1)),
        ):
            self.assert_regions(descriptor, exhaustive=True)

    def test_broadcast_inputs_views_and_aliases(self):
        descriptor = conv(bias=True)
        descriptor.input_tensors += [tensor((8,), (2,)), tensor((1,), (1,)), tensor((1, 5, 7, 8), (1, 1, 4, 2))]
        self.assert_regions(descriptor, exhaustive=True)
        descriptor = conv(h=3, w=5)
        root = tensor((1, 5, 3, 4), (1, 2, 1, 2))
        descriptor.input_tensors[0] = tensor((1, 3, 5, 4), (1, 1, 2, 2)).bind_view(root, 'permute', ((0, 2, 1, 3),))
        self.assert_regions(descriptor)
        descriptor = conv(ci=4, co=4, kernel=(1, 1), padding=(0, 0, 0, 0))
        descriptor.input_tensors.append(descriptor.input_tensors[0])
        self.assert_regions(descriptor)

    def test_randomized_regions_and_nonrectangular_call_ranges(self):
        rng = random.Random(20261112)
        for case in range(60):
            groups = rng.choice((1, 2, 4))
            descriptor = conv(h=rng.randint(4, 7), w=rng.randint(4, 9),
                ci=groups * rng.randint(1, 3), co=groups * rng.randint(1, 4), groups=groups,
                kernel=rng.choice(((1, 1), (2, 3), (3, 3))), stride=rng.choice(((1, 1), (2, 1), (2, 2))),
                dilation=rng.choice(((1, 1), (1, 2), (2, 1))), padding=(2, 1, 1, 2), bias=True,
                ifm_tile=rng.choice(((1, 1, 2, 2), (1, 2, 2, 1), (1, 2, 1, 4), (1, 1, 1, 4))),
                output_tile=rng.choice(((1, 1, 2, 4), (1, 2, 2, 1), (1, 2, 1, 4), (1, 1, 1, 4))))
            with self.subTest(case=case):
                self.assert_regions(descriptor)
                plan = lib.compile_kernel_plan(descriptor, target(ld=2048, st=2048))
                program = plan.programs[0]
                total = int(np.prod(program.output.grid))
                start = rng.randrange(total)
                count = rng.randint(1, min(23, total - start))
                for reference in range(len(program.inputs)):
                    region = program.metadata(start, count).input_regions.get(reference)
                    expected = enumerated_region(program, start, count, reference)
                    if expected is not None:
                        self.assertIsNotNone(region)
                        self.assertTrue(all(a <= b and b + n <= a + m
                                            for a, m, b, n in zip(*region[:2], *expected[:2])))

    def test_regular_mapping_does_not_enumerate_source_tiles(self):
        for descriptor in (conv(h=9, w=11, ci=8, co=8, bias=True),
                           conv(h=9, w=11, ci=8, co=8, stride=(2, 2)), pool('avg')):
            plan = lib.compile_kernel_plan(descriptor, target(ld=2048, st=2048))
            with patch.object(lib.Conv2dProgram, 'source_inputs', side_effect=AssertionError('tile enumeration')):
                for group_id in range(plan.group_count):
                    for reference in range(plan.input_count):
                        plan.mapping_metadata(group_id, reference)


class GroupMappingReuseTest(unittest.TestCase):
    def test_cache_is_mesh_plan_and_reference_specific(self):
        descriptor = conv(h=3, w=4)
        plan = lib.compile_kernel_plan(descriptor, target())
        stats = SimpleNamespace(compiled_plan=plan, kernel_desc=descriptor, validate_execution_shape=lambda shape: None)
        bindings = [SimpleNamespace(is_placed=True, mem_type=MeshMemoryType.LOCAL_CACHE) for _ in descriptor.input_tensors]
        mesh = np.arange(4).reshape(2, 2)
        cache = {}
        before = pickle.dumps(plan)
        with patch.object(plan, 'mapping_metadata', wraps=plan.mapping_metadata) as metadata:
            expected = ru._map_command_groups(stats, mesh, bindings)
            metadata.reset_mock()
            first = ru._map_command_groups(stats, mesh, bindings, group_mapping_cache=cache)
            self.assertEqual(first, expected)
            self.assertEqual(metadata.call_count, plan.group_count)
            metadata.reset_mock()
            self.assertIs(ru._map_command_groups(stats, mesh.copy(), bindings, group_mapping_cache=cache), first)
            self.assertEqual(metadata.call_count, 0)
            for changed_mesh in (mesh[:, ::-1], mesh.reshape(1, 4)):
                ru._map_command_groups(stats, changed_mesh, bindings, group_mapping_cache=cache)
                self.assertEqual(metadata.call_count, plan.group_count)
                metadata.reset_mock()
            # Moving the smaller tensor to DRAM changes the ordering reference.
            sizes = [t.get_size() for t in descriptor.input_tensors]
            index = min(range(len(sizes)), key=sizes.__getitem__)
            bindings[index].mem_type = MeshMemoryType.DEVICE_MEMORY
            changed = ru._map_command_groups(stats, mesh, bindings, group_mapping_cache=cache)
            self.assertEqual(metadata.call_count, plan.group_count)
            self.assertEqual(changed, ru._map_command_groups(stats, mesh, bindings))
        self.assertEqual(pickle.dumps(plan), before)
        stats.compiled_plan = pickle.loads(before)
        with patch.object(stats.compiled_plan, 'mapping_metadata', wraps=stats.compiled_plan.mapping_metadata) as metadata:
            self.assertEqual(ru._map_command_groups(stats, mesh, bindings, group_mapping_cache=cache), changed)
            self.assertEqual(metadata.call_count, plan.group_count)


if __name__ == '__main__':
    unittest.main()
