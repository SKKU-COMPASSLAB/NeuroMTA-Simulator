"""Conservative Group boxes without expanding Commands, packets, or tile sets."""
from contextlib import ExitStack
import math
import pickle
import unittest
from unittest.mock import patch

from neuromta.system.software.utils import compiler_lib as lib
from neuromta.system.software.utils.descriptor import MeshKernelDescriptor, MeshKernelType
from neuromta.system.software.utils.kernel import MESH_KERNEL_MEMCOPY
from test_elementwise_plan import target, tensor
from materialized_plan_validation import cases


def geometry_cases():
    descriptors = {name: factory() for name, factory in cases().items()}
    x = tensor((2, 4, 6, 8), (1, 1, 2, 2))
    for operation, shape, kwargs in (
        ('pad', (2, 6, 8, 8), dict(padding=((0, 0), (1, 1), (1, 1), (0, 0)))),
        ('nearest_resize', (2, 7, 3, 8), {}),
        ('bilinear_resize', (2, 7, 3, 8), dict(coordinate_mode='half_pixel')),
        ('space_to_depth', (2, 2, 3, 32), {}),
        ('slice', (2, 3, 5, 5), dict(offsets=(0, 1, 1, 2))),
        ('permute', (2, 8, 4, 6), dict(dims=(0, 3, 1, 2))),
        ('logical_reshape', (2, 24, 8), {}),
    ):
        output = tensor(shape, (1,) * (len(shape) - 2) + (2, 2))
        kind = MeshKernelType.ELEMENTWISE if operation == 'bilinear_resize' else MeshKernelType.MEMCOPY
        if operation == 'pad':
            desc = MESH_KERNEL_MEMCOPY(x, output, operation=operation, **kwargs)
        else:
            desc = MeshKernelDescriptor(kind, [x], [output]).set_kwargs(operation=operation, **kwargs)
        descriptors[operation] = desc
    descriptors['concatenate'] = MeshKernelDescriptor(MeshKernelType.MEMCOPY,
        [tensor((1, 3, 5, 2), (1, 1, 2, 2)), tensor((1, 3, 5, 3), (1, 1, 2, 2))],
        [tensor((1, 3, 5, 5), (1, 1, 2, 2))]).set_kwargs(operation='concatenate', axis=3)
    for horizontal in (True, False):
        packed = tensor((4 if horizontal else 6, 2, 12 if horizontal else 8, 4), (1, 1, 2, 2))
        geometry = dict(window=2, horizontal=horizontal, head_dim=4)
        for operation, inputs, outputs in (('stripe_pack', [x], [packed]), ('stripe_unpack', [packed], [x])):
            descriptors[f'{operation}.{horizontal}'] = MeshKernelDescriptor(MeshKernelType.MEMCOPY,
                inputs, outputs).set_kwargs(operation=operation, **geometry)
    return descriptors


class GroupMetadataTest(unittest.TestCase):
    def test_metadata_covers_every_materialized_ld_and_stays_inside_root_storage(self):
        for name, desc in geometry_cases().items():
            plan = lib.compile_kernel_plan(desc, target(ld=4096, st=4096))
            for group_id in range(plan.group_count):
                with self.subTest(kernel=name, group=group_id):
                    metadata = plan.group_metadata(group_id)
                    program = plan.group_program(group_id)
                    for index, (low, extent, _) in metadata.input_regions.items():
                        root = program.inputs[index]
                        while root.parent is not None:
                            root = root.parent
                        self.assertEqual(len(low), len(root.grid))
                        self.assertTrue(all(0 <= a < a + n <= size for a, n, size in zip(low, extent, root.grid)))
                    for command in plan.materialize_group(group_id).iter_commands():
                        if command.kind != lib.CommandKind.LD:
                            continue
                        for op in command.transfer_operands:
                            layout = program.inputs[op.tile.tensor_index]
                            coord = layout.storage_coord(lib._coord(op.tile.tile_index, layout.grid))
                            low, extent, _ = metadata.input_regions[op.tile.tensor_index]
                            self.assertTrue(all(a <= c < a + n for c, a, n in zip(coord, low, extent)), (name, group_id, coord, metadata))

    def test_queries_never_expand_commands_packets_or_individual_tiles(self):
        for name, desc in geometry_cases().items():
            plan = lib.compile_kernel_plan(desc, target(ld=4096, st=4096))
            before = pickle.dumps(plan)
            with self.subTest(kernel=name), ExitStack() as guards:
                for function in ('_pack_coordinates', '_resolve_pipeline_group', '_resolve_sdpa_group', '_resolve_copy_group'):
                    guards.enter_context(patch.object(lib, function, side_effect=AssertionError(function)))
                for cls in (lib.CompiledCommand, lib.CompiledCommandChunk, lib.CompiledCommandGroup):
                    guards.enter_context(patch.object(cls, '__init__', side_effect=AssertionError('execution object')))
                guards.enter_context(patch.object(lib._TensorLayout, 'storage_coord', side_effect=AssertionError('individual tile')))
                for cls in (lib.PipelineChunks, lib.SDPAChunks):
                    guards.enter_context(patch.object(cls, '__iter__', side_effect=AssertionError('chunk recipe')))
                for program in plan.programs:
                    for method in ('materialize', 'source_inputs', 'iter_packets', 'input_tiles', 'iter_steps',
                                   'packet', 'iter_batches', 'iter_spans', 'packets', 'query_tiles', 'kv_tiles',
                                   'output_elements', 'samples', '_execution_metadata', '_resolve'):
                        if hasattr(program, method):
                            guards.enter_context(patch.object(program, method, side_effect=AssertionError(method)))
                for group_id in range(plan.group_count):
                    metadata = plan.group_metadata(group_id)
                    self.assertLessEqual(len(metadata.input_regions), plan.input_count)
                    self.assertEqual(metadata.slot_lifetimes, {})
                    for reference in (None, *range(plan.input_count)):
                        mapping = plan.mapping_metadata(group_id, reference)
                        self.assertEqual(mapping.input_regions.get(reference), metadata.input_regions.get(reference))
            self.assertEqual(pickle.dumps(plan), before)

    def test_view_box_transform_contains_all_root_tiles_including_reshape_carries(self):
        root = tensor((4, 8), (1, 1))
        views = (
            tensor((8, 4), (1, 1)).bind_view(root, 'reshape'),
            tensor((8, 4), (1, 1)).bind_view(root, 'permute', ((1, 0),)),
            tensor((2, 4), (1, 1)).bind_view(root, 'slice', ((1, 2),)),
            tensor((3, 4), (1, 1)).bind_view(tensor((1, 4), (1, 1)), 'expand'),
        )
        for view in views:
            layout = lib._snapshot_tensor(view, {})
            for start in range(math.prod(layout.grid)):
                count = min(7, math.prod(layout.grid) - start)
                box = lib._storage_region(layout, lib._traffic_span(layout.grid, start, count))
                low, extent, _ = box
                for flat in range(start, start + count):
                    coord = layout.storage_coord(lib._coord(flat, layout.grid))
                    self.assertTrue(all(a <= c < a + n for c, a, n in zip(coord, low, extent)))


if __name__ == '__main__':
    unittest.main()
