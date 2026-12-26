"""Compare compact Conv2d/pooling recipes with complete production plans."""

from contextlib import ExitStack
import math
import pickle
import random
import unittest
from unittest.mock import patch

from neuromta.system.software.utils import compiler_lib as compact
from tests.compiler_lib_tests import legacy_compiler_reference as legacy
from neuromta.system.software.utils.kernel import MESH_KERNEL_CONV2D, MESH_KERNEL_POOL2D, MESH_KERNEL_ELEMENTWISE
import test_elementwise_plan as elementwise_tests
from test_elementwise_plan import group_key, target, tensor


def conv(h=5, w=7, ci=4, co=8, *, batch=1, kernel=(3, 3), stride=(1, 1),
         padding=(1, 1, 1, 1), dilation=(1, 1), groups=1, bias=False, extra_ops=0,
         ifm_tile=(1, 1, 2, 2), output_tile=(1, 1, 2, 2), weight_tile=(1, 1, 4, 2)):
    oh = (h + padding[0] + padding[1] - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1
    ow = (w + padding[2] + padding[3] - dilation[1] * (kernel[1] - 1) - 1) // stride[1] + 1
    return MESH_KERNEL_CONV2D(tensor((batch, h, w, ci), ifm_tile), tensor(kernel + (co, ci // groups), weight_tile),
        tensor((batch, oh, ow, co), output_tile), tensor((co,), (4,)) if bias else None,
        stride=stride, padding=padding, dilation=dilation, groups=groups, extra_ops_per_output_element=extra_ops)


def pool(mode="max", *, h=5, w=7, c=4, kernel=(3, 3), padding=(1, 1, 1, 1), stride=(1, 1),
         dilation=(1, 1), ifm_tile=(1, 1, 2, 2), output_tile=(1, 1, 2, 2), include_pad=True):
    oh = (h + padding[0] + padding[1] - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1
    ow = (w + padding[2] + padding[3] - dilation[1] * (kernel[1] - 1) - 1) // stride[1] + 1
    return MESH_KERNEL_POOL2D(tensor((1, h, w, c), ifm_tile), tensor((1, oh, ow, c), output_tile),
        kernel, stride=stride, padding=padding, dilation=dilation, mode=mode, count_include_pad=include_pad)


class Conv2dPlanTest(unittest.TestCase):
    assert_equivalent = elementwise_tests.ElementwisePlanTest.assert_equivalent

    def test_regular_pointwise_padding_and_batch(self):
        for descriptor in (conv(), conv(batch=2, bias=True, extra_ops=0.25),
                           conv(kernel=(1, 1), padding=(0, 0, 0, 0)), conv(ci=7, co=11, bias=True)):
            with self.subTest(shape=descriptor.output_tensors[0].shape):
                self.assert_equivalent(descriptor)

    def test_asymmetric_padding_stride_dilation_and_filter(self):
        for stride, padding, dilation, kernel in (((2, 1), (1, 2, 2, 0), (1, 1), (3, 2)),
            ((1, 2), (2, 0, 1, 3), (2, 1), (2, 3)), ((2, 2), (2, 2, 2, 2), (2, 2), (3, 3))):
            self.assert_equivalent(conv(h=7, w=9, stride=stride, padding=padding, dilation=dilation, kernel=kernel),
                                   target(ld=512, st=1024))

    def test_grouped_depthwise_and_channel_multiplier(self):
        for ci, co, groups in ((8, 8, 2), (6, 10, 2), (8, 8, 8), (6, 12, 6)):
            for ld in (128, 4096):
                with self.subTest(ci=ci, co=co, groups=groups, ld=ld):
                    self.assert_equivalent(conv(ci=ci, co=co, groups=groups, bias=True), target(ld=ld, st=1024))

    def test_mismatched_channel_and_spatial_tiles(self):
        for input_tile, output_tile, weight_tile in (
            ((1, 1, 4, 2), (1, 1, 2, 4), (1, 1, 2, 4)),
            ((1, 2, 2, 1), (1, 1, 1, 4), (1, 1, 4, 2)),
            ((1, 1, 1, 4), (1, 2, 2, 1), (1, 1, 2, 2))):
            self.assert_equivalent(conv(ci=7, co=9, ifm_tile=input_tile, output_tile=output_tile, weight_tile=weight_tile),
                                   target(ld=1024, st=1024))

    def test_ld_split_state_and_last_bias_fusion_update(self):
        for maximum in (1, 2, 3, 8):
            descriptor = conv(h=3, w=4, ci=8, co=8, bias=True, extra_ops=1 / 3)
            descriptor.input_tensors.append(tensor((1,), (1,)))
            plan = self.assert_equivalent(descriptor, target(ld=128, st=512), maximum=maximum)
            self.assertTrue(any(program.state_size for program in plan.programs))

    def test_fused_broadcasts_and_aliases_preserve_local_reads(self):
        descriptor = conv(bias=True, extra_ops=2.5)
        descriptor.input_tensors += [tensor((8,), (2,)), tensor((1,), (1,)), tensor((1, 5, 7, 8), (1, 1, 4, 2))]
        self.assert_equivalent(descriptor, target(ld=256, st=1024))
        descriptor = conv(ci=4, co=4, kernel=(1, 1), padding=(0, 0, 0, 0))
        descriptor.input_tensors.append(descriptor.input_tensors[0])
        self.assert_equivalent(descriptor, target(ld=256, st=1024))

    def test_padding_only_outputs_and_empty_ld(self):
        descriptor = conv(h=1, w=1, ci=1, co=1, kernel=(1, 1), padding=(2, 2, 2, 2),
            ifm_tile=(1, 1, 1, 1), output_tile=(1, 1, 1, 1), weight_tile=(1, 1, 1, 1))
        plan = self.assert_equivalent(descriptor, target(ld=64, st=64))
        self.assertTrue(any(not tuple(group.iter_commands())[0].transfer_operands for group in plan.iter_groups()))

    def test_pooling_modes_full_and_split(self):
        for mode in ("max", "min", "avg"):
            for include_pad in (False, True):
                for ld in (32, 4096):
                    with self.subTest(mode=mode, pad=include_pad, ld=ld):
                        self.assert_equivalent(pool(mode, h=3, w=4, include_pad=include_pad), target(ld=ld, st=512))
        self.assert_equivalent(pool("avg", stride=(2, 1), dilation=(1, 2), padding=(1, 2, 2, 1)), target(ld=128, st=512))

    def test_pooling_histograms_match_elementwise_reference_counts(self):
        rng = random.Random(20261109)
        for case in range(24):
            descriptor = pool(rng.choice(("avg", "max", "min")),
                h=rng.randint(4, 9), w=rng.randint(4, 9), c=rng.randint(1, 9),
                kernel=rng.choice(((2, 3), (3, 3), (3, 2))),
                stride=rng.choice(((1, 1), (2, 1))), dilation=rng.choice(((1, 1), (1, 2))),
                padding=(1, 2, 2, 1), include_pad=rng.choice((False, True)),
                ifm_tile=rng.choice(((1, 1, 2, 2), (1, 2, 1, 2), (1, 2, 2, 1), (1, 1, 1, 4))),
                output_tile=rng.choice(((1, 1, 2, 2), (1, 2, 1, 2), (1, 2, 2, 1), (1, 1, 1, 4))))
            with self.subTest(case=case):
                self.assert_equivalent(descriptor, target(ld=rng.choice((128, 512, 4096)), st=2048),
                                       maximum=rng.choice((1, 2, 8)))

    def test_partition_classification_matches_uncached_decisions(self):
        for descriptor in (conv(h=6, w=9, ci=12, co=10, groups=2, bias=True),
                           conv(h=7, w=8, dilation=(2, 1), padding=(2, 1, 1, 2)), pool("avg")):
            with patch.object(compact.Conv2dProgram, "partition_key", return_value=None):
                uncached = compact.compile_conv2d_plan(descriptor, target(ld=128, st=1024))
            cached = compact.compile_conv2d_plan(descriptor, target(ld=128, st=1024))
            self.assertEqual(cached.launches, uncached.launches)
            self.assertEqual([program.steps for program in cached.programs], [program.steps for program in uncached.programs])
            self.assertEqual([layout.snapshot_key() for layout in cached.buffer_layout.values()],
                             [layout.snapshot_key() for layout in uncached.buffer_layout.values()])

    def test_input_and_output_views_and_alias_ownership(self):
        descriptor = conv(h=3, w=5)
        root = tensor((1, 5, 3, 4), (1, 2, 1, 2))
        descriptor.input_tensors[0] = tensor((1, 3, 5, 4), (1, 1, 2, 2)).bind_view(root, "permute", ((0, 2, 1, 3),))
        self.assert_equivalent(descriptor, target(ld=256, st=1024))
        descriptor = conv(h=3, w=3, ci=4, co=4, kernel=(1, 1), padding=(0, 0, 0, 0))
        descriptor.output_tensors[0] = descriptor.input_tensors[0]
        self.assert_equivalent(descriptor, target(ld=4096, st=4096, mesh=(1, 1)))
        descriptor = conv(h=3, w=3, ci=4, co=4)
        descriptor.output_tensors[0] = descriptor.input_tensors[0]
        for compile_plan in (legacy.compile_kernel_plan, compact.compile_kernel_plan):
            with self.assertRaisesRegex(ValueError, "Cross-group"):
                compile_plan(descriptor, target(ld=4096, st=4096))

    def test_small_buffers_and_alignment(self):
        for architecture in (target(ld=8), target(st=8), target(ld=128, st=16)):
            for compile_plan in (legacy.compile_kernel_plan, compact.compile_kernel_plan):
                with self.assertRaises(ValueError):
                    compile_plan(conv(), architecture)
        self.assert_equivalent(conv(), target(ld=512, st=512, alignment=16))

    def test_randomized_spatial_channel_and_capacity_cases(self):
        rng = random.Random(20261107)
        for case in range(65):
            groups = rng.choice((1, 2, 4))
            channels = groups * rng.randint(1, 3)
            outputs = groups * rng.randint(1, 4)
            kh, kw = rng.choice(((1, 1), (3, 3), (2, 3)))
            dilation = rng.choice(((1, 1), (2, 1)))
            descriptor = conv(h=rng.randint(3, 6), w=rng.randint(3, 6), ci=channels, co=outputs,
                kernel=(kh, kw), padding=(dilation[0], dilation[0], 1, 1), groups=groups,
                stride=rng.choice(((1, 1), (2, 1))), dilation=dilation, bias=rng.choice((False, True)), extra_ops=0.25,
                ifm_tile=(1, 1, rng.choice((1, 2, 4)), rng.choice((1, 2, 4))),
                output_tile=(1, 1, rng.choice((1, 2, 4)), rng.choice((1, 2, 4))),
                weight_tile=(1, 1, rng.choice((1, 2, 4)), rng.choice((1, 2, 4))))
            architecture = target(ld=rng.choice((64, 128, 512, 4096)), st=1024)
            with self.subTest(case=case):
                try:
                    legacy.compile_kernel_plan(descriptor, architecture)
                except ValueError:
                    with self.assertRaises(ValueError):
                        compact.compile_kernel_plan(descriptor, architecture)
                else:
                    self.assert_equivalent(descriptor, architecture, maximum=rng.choice((1, 2, 8)))

    def test_compilation_and_metadata_do_not_create_commands_or_use_legacy(self):
        with ExitStack() as stack:
            for cls in (compact.CompiledCommand, compact.CompiledCommandChunk, compact.CompiledCommandGroup):
                stack.enter_context(patch.object(cls, "__init__", side_effect=AssertionError("eager execution object")))
            for name in ("compile_kernel_plan", "_general_units", "_general_commands", "create_conv2d_mapping_requisites"):
                stack.enter_context(patch.object(legacy, name, side_effect=AssertionError("legacy dependency")))
            for descriptor in (conv(), conv(ci=32, co=32), pool("max")):
                plan = compact.compile_conv2d_plan(descriptor, target(ld=512, st=1024))
                self.assertTrue(plan.group_metadata(0).input_regions)
                self.assertFalse(hasattr(plan, "command_groups"))

    def test_channel_reduction_growth_keeps_packet_and_chunk_recipes_compact(self):
        sizes = []
        for channels in (8, 256):
            descriptor = conv(h=1, w=1, ci=channels, co=4, kernel=(1, 1), padding=(0, 0, 0, 0),
                ifm_tile=(1, 1, 1, 4), output_tile=(1, 1, 1, 4), weight_tile=(1, 1, 4, 4))
            plan = compact.compile_conv2d_plan(descriptor, target(ld=80, st=1024))
            self.assertEqual(len(plan.programs), 1)
            self.assertEqual(len(plan.programs[0].steps), 1)
            self.assertEqual(len(plan.launches), 1)
            sizes.append(len(pickle.dumps(plan)))
        self.assertGreater(plan.programs[0].step_count, 32)
        self.assertLess(abs(sizes[1] - sizes[0]), 64)

    def test_pickle_random_access_and_snapshot_independence(self):
        descriptor = conv(bias=True, extra_ops=0.5)
        plan = self.assert_equivalent(descriptor, target(ld=256, st=512))
        before = [group_key(group) for group in plan.iter_groups()]
        restored = pickle.loads(pickle.dumps(plan))
        descriptor.kernel_kwargs["padding"] = (100, 100, 100, 100)
        descriptor.input_tensors[0].shape = (1, 1, 1, 1)
        for group_id in reversed(range(plan.group_count)):
            self.assertEqual(group_key(restored.materialize_group(group_id)), before[group_id])

    def test_entry_point_and_chunk_limit(self):
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                compact.compile_conv2d_plan(conv(), target(), max_commands_per_chunk=invalid)
        with self.assertRaisesRegex(ValueError, "CONV2D"):
            compact.compile_conv2d_plan(MESH_KERNEL_ELEMENTWISE(tensor((4,), (2,)), tensor((4,), (2,))), target())


if __name__ == "__main__":
    unittest.main()
