from tests.compiler_lib_tests.legacy_runtime_reference import expanded_reference
"""Compact logical references, explicit buffer access, and namespace validation."""

from copy import deepcopy
import itertools
import pickle
import unittest

import numpy as np

from neuromta.framework.profiler import CommandTracer
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.sequential import SequentialRuntime
from tests.compiler_lib_tests.legacy_runtime_reference import (
    BufferAccess, BufferOperand, BufferRef, BufferRegion, BufferScope,
    CommandKind, CompiledKernelPlan, TileRef, TransferOperand,
    _BufferLayout, _CompiledCommand, _CompiledCommandChunk, _CompiledCommandGroup,
    flatten_tile_coord, unflatten_tile_index, validate_compiled_plan, validate_plan_tensors,
)
from neuromta.system.software.utils.descriptor import MeshKernelType
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
from test_compiled_kernel_execution import compile_one, kernels, tensor


class KernelDescriptorFormatTest(unittest.TestCase):
    def test_flat_indices_preserve_arbitrary_logical_rank_and_reject_bad_components(self):
        for grid in ((7,), (2, 3), (2, 4, 8), (2, 1, 3, 2), (1, 2, 1, 3, 2)):
            for expected, coord in enumerate(itertools.product(*(range(size) for size in grid))):
                self.assertEqual(flatten_tile_coord(grid, coord), expected)
                self.assertEqual(unflatten_tile_index(grid, expected), coord)
        self.assertEqual(flatten_tile_coord((2, 4, 8), (1, 2, 3)), 51)
        self.assertEqual(flatten_tile_coord((np.int32(2), np.int64(4)),
                                           (np.int64(1), np.int32(3))), 7)
        self.assertEqual(unflatten_tile_index((2**70, 2), 2**71 - 1), (2**70 - 1, 1))
        for grid, coord in (((2, 4), (0, 4)), ((2, 4), (-1, 3)), ((2, 4), (True, 0)),
                            ((2, 4), (0,)), ((2, 0), (0, 0)), ((), ())):
            with self.subTest(grid=grid, coord=coord), self.assertRaises(ValueError):
                flatten_tile_coord(grid, coord)
        for bad in (-1, True, np.bool_(True), 1.5, 8):
            with self.assertRaises(ValueError):
                unflatten_tile_index((2, 4), bad)

    def test_enums_do_not_accept_equal_values_from_other_types(self):
        for kind in (0, BufferRegion.LD, True, "LD"):
            with self.assertRaises(ValueError):
                _CompiledCommand(kind)
        for options in (dict(region=CommandKind.LD), dict(region='LD'), dict(scope=0),
                        dict(scope=BufferRegion.LD), dict(scope=BufferScope.STATE, slot=1)):
            kwargs = dict(region=BufferRegion.LD, offset=0, size=8)
            kwargs.update(options)
            with self.assertRaises(ValueError):
                BufferRef(**kwargs)
        for access in (0, True, CommandKind.LD, 'READ'):
            with self.assertRaises(ValueError):
                BufferOperand(BufferRef(BufferRegion.LD, 0, 8), access)
        for bad in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                TileRef(0, bad).validate()
            with self.assertRaises(ValueError):
                TransferOperand(TileRef(0, 0), BufferRef(BufferRegion.LD, 0, 8), bad)

    def test_commands_have_only_structured_operands_and_typed_work(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        for family, descriptor in kernels().items():
            with self.subTest(family=family):
                _, stats = compile_one(device, descriptor)
                plan = pickle.loads(pickle.dumps(stats.compiled_plan))
                self.assertEqual((plan.input_count, plan.output_count),
                                 (len(descriptor.input_tensors), len(descriptor.output_tensors)))
                validate_plan_tensors(descriptor, plan)
                for group in plan.iter_groups():
                    for command in group.iter_commands():
                        self.assertFalse({'inputs', 'outputs', 'buffers', 'parameters', 'dependency'} & vars(command).keys())
                        if command.kind == CommandKind.EX:
                            self.assertFalse(command.transfer_operands)
                        else:
                            self.assertFalse(command.buffer_operands)
                            self.assertEqual(command.n_ops, 0)
                            self.assertEqual(command._test_params, {})
                            for operand in command.transfer_operands:
                                self.assertEqual(set(vars(operand.tile)), {'tensor_index', 'tile_index'})
        with self.assertRaises(ValueError):
            _CompiledCommand(CommandKind.ST, n_ops=1)

    def test_namespace_and_tile_subregion_rejection_is_atomic(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        descriptor = MESH_KERNEL_ELEMENTWISE(tensor((32, 64), (32, 32)), tensor((32, 64), (32, 32)))
        _, stats = compile_one(device, descriptor)
        original = stats.compiled_plan
        shape = stats.preferred_ccg_mesh_shape
        for change in ('count', 'tensor', 'tile', 'offset'):
            bad = deepcopy(expanded_reference(original))
            operand = next(op for group in bad.iter_groups() for cmd in group.iter_commands()
                           for op in cmd.transfer_operands)
            if change == 'count':
                bad.input_count += 1
            elif change == 'tensor':
                operand.tile = TileRef(2, 0)
            elif change == 'tile':
                operand.tile = TileRef(0, 2)
            else:
                operand.tensor_byte_offset = 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                stats.configure_mapping(shape, compiled_plan=bad)
            self.assertIs(stats.compiled_plan, original)
            self.assertEqual(stats.preferred_ccg_mesh_shape, shape)

    def test_same_tensor_input_output_keeps_two_namespace_entries(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        shared = tensor((32, 32), (32, 32))
        _, stats = compile_one(device, MESH_KERNEL_ELEMENTWISE(shared, shared))
        plan = stats.compiled_plan
        reads = [op.tile for group in plan.iter_groups() for cmd in group.iter_commands()
                 if cmd.kind == CommandKind.LD for op in cmd.transfer_operands]
        writes = [op.tile for group in plan.iter_groups() for cmd in group.iter_commands()
                  if cmd.kind == CommandKind.ST for op in cmd.transfer_operands]
        self.assertEqual([(ref.tensor_index, ref.tile_index) for ref in reads], [(0, 0)])
        self.assertEqual([(ref.tensor_index, ref.tile_index) for ref in writes], [(1, 0)])

    def state_plan(self, commands):
        groups = (_CompiledCommandGroup(tuple(_CompiledCommandChunk(i % 2, (cmd,))
                                             for i, cmd in enumerate(commands))),)
        return CompiledKernelPlan(MeshKernelType.SDPA, groups, mesh_bounds=(1, 1),
            input_count=0, output_count=0, compute_tile_shape=(32, 32), ld_buffer_size=16,
            st_buffer_size=16, buffer_layout={BufferRegion.LD: _BufferLayout(16, 8),
                                            BufferRegion.ST: _BufferLayout(16, 4, 8)})

    def test_read_write_requires_prior_initialization_and_participates_in_hazards(self):
        state = BufferRef(BufferRegion.ST, 0, 8, scope=BufferScope.STATE)
        def command(access):
            return _CompiledCommand(CommandKind.EX,
                                    buffer_operands=(BufferOperand(state, access),))
        with self.assertRaisesRegex(ValueError, 'earlier chunk'):
            validate_compiled_plan(self.state_plan([command(BufferAccess.READ_WRITE)]))
        plan = self.state_plan([command(BufferAccess.WRITE), command(BufferAccess.READ_WRITE),
                                command(BufferAccess.READ)])
        validate_compiled_plan(plan)
        first, second, _ = plan.materialize_group(0).chunks
        plan.materialize_group(0).chunks = (_CompiledCommandChunk(0, first.commands + second.commands),)
        plan.materialize_group(0).slot_lifetimes = plan.materialize_group(0)._slot_lifetimes()
        with self.assertRaisesRegex(ValueError, 'different chunks'):
            validate_compiled_plan(plan)

    def test_split_accumulator_and_sdpa_access_directions(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small(
            ccg_ld_buffer_size=64, ccg_st_buffer_size=128)).initialize()
        _, stats = compile_one(device, kernels()['linear'])
        for group in stats.compiled_plan.iter_groups():
            accesses = [op.access for command in group.iter_commands() for op in command.buffer_operands
                        if op.buffer.scope == BufferScope.STATE]
            self.assertEqual(accesses[0], BufferAccess.WRITE)
            self.assertEqual(accesses[-1], BufferAccess.READ)
            self.assertTrue(all(access == BufferAccess.READ_WRITE for access in accesses[1:-1]))
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        _, stats = compile_one(device, kernels()['sdpa'])
        for group in stats.compiled_plan.iter_groups():
            commands = tuple(group.iter_commands())
            init = next(command for command in commands if command.kind == CommandKind.EX)
            self.assertEqual([op.access for op in init.buffer_operands], [BufferAccess.WRITE])
            updates = [command for command in commands if command.buffer_operands
                       and all(op.access == BufferAccess.READ_WRITE for op in command.buffer_operands)]
            loads = [command for command in commands if command.kind == CommandKind.LD
                     and any(ref.scope == BufferScope.STREAM for ref in command.buffer_refs)]
            self.assertEqual(len(updates), len(loads))
            for command in updates:
                self.assertEqual([op.access for op in command.buffer_operands],
                                 [BufferAccess.READ_WRITE, BufferAccess.READ_WRITE])

    def test_fractional_work_is_preserved_until_actual_compute_emission(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        mesh = device.get_ccg_tile_mesh()[:1, :1]
        descriptor = MESH_KERNEL_ELEMENTWISE(tensor((32, 32), (32, 32)), tensor((32, 32), (32, 32)), ops_per_element=1.25 / 1024)
        workload, stats = compile_one(device, descriptor, manual=mesh)
        command = next(cmd for cmd in stats.compiled_plan.materialize_group(0).iter_commands()
                       if cmd.kind == CommandKind.EX)
        self.assertEqual(command.n_ops, 1.25)
        runtime = SequentialRuntime(device)
        tracer = CommandTracer(device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        computes = [cmd for streams in tracer.command_trace.values() for stream in streams.values()
                    for cmd in stream if cmd.cmd_id == 'compute']
        self.assertEqual([cmd.kwargs['n_ops'] for cmd in computes], [2])
        self.assertEqual(command.n_ops, 1.25)


if __name__ == '__main__':
    unittest.main()
