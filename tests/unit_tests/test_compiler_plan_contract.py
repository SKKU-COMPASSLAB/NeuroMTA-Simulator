"""Independent compiler commands, compact dependencies, and shape bounds."""

import ast
import pickle
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.sequential import SequentialCompiler
from tests.compiler_lib_tests import legacy_runtime_reference as compiler_utils
from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget, MeshDeviceCompiledKernelStats
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshKernelType, MeshTensorDescriptor
from tests.compiler_lib_tests.legacy_runtime_reference import (
    CommandKind, BufferRegion, BufferScope, BufferAccess,
    TransferOperand, BufferOperand, flatten_tile_coord, unflatten_tile_index, kernel_tensor,
)

from tests.compiler_lib_tests.legacy_runtime_reference import (
    BufferRef, CompiledKernelPlan, TileRef, _CompiledCommand, _CompiledCommandGroup, _CompiledCommandChunk,
)
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE


def make_groups():
    groups = []
    for column in range(2):
        load = BufferRef(BufferRegion.LD, 0, 32, slot=column)
        store = BufferRef(BufferRegion.ST, 0, 16, slot=column)
        groups.append(_CompiledCommandGroup((
            _CompiledCommandChunk(column, (_CompiledCommand(CommandKind.LD,
                transfer_operands=(TransferOperand(TileRef(0, column), load),)),)),
            _CompiledCommandChunk(column ^ 1, (_CompiledCommand(CommandKind.EX,
                n_ops=16, buffer_operands=(BufferOperand(load, BufferAccess.READ),
                                          BufferOperand(store, BufferAccess.WRITE))),)),
            _CompiledCommandChunk(column, (_CompiledCommand(CommandKind.ST,
                transfer_operands=(TransferOperand(TileRef(1, column), store),)),)),
        ), input_regions={0: ((0, column), (1, 1), False)}))
    return tuple(groups)


def make_plan(**overrides):
    options = dict(kernel_type=MeshKernelType.ELEMENTWISE, command_groups=make_groups(),
                   mesh_bounds=(2, 2), ld_buffer_size=128, st_buffer_size=64,
                   compute_tile_shape=(32, 32), input_count=1, output_count=1)
    options.update(overrides)
    return CompiledKernelPlan(**options)


class LogicalPlanContractTest(unittest.TestCase):
    def test_symbolic_commands_have_no_per_shape_or_per_core_mapping(self):
        plan = pickle.loads(pickle.dumps(make_plan()))
        self.assertTrue(plan.supports_shape((1, 1)))
        self.assertTrue(plan.supports_shape((2, 2)))
        self.assertFalse(plan.supports_shape((1, 4)))
        self.assertEqual(list(plan.iter_shapes()), [(1, 1), (1, 2), (2, 1), (2, 2)])
        self.assertFalse({"variants", "execution_orders", "unit_execution_orders", "output_tiles"} & vars(plan).keys())
        for group in plan.iter_groups():
            for command in group.iter_commands():
                self.assertFalse({"core_id", "addr", "owner_id", "device", "logical_ccg",
                                  "work_unit_id", "stage_id", "predecessors", "dependency"} & vars(command).keys())
        with self.assertRaises(TypeError):
            _CompiledCommand(CommandKind.EX, buffer_operands=(object(),))
        with self.assertRaises(TypeError):
            _CompiledCommand(CommandKind.EX, parameters={'device': object()})

    def test_artifact_size_does_not_scale_with_supported_shapes(self):
        small = make_plan(mesh_bounds=(1, 1))
        large = make_plan(mesh_bounds=(128, 128))
        self.assertLessEqual(abs(len(pickle.dumps(large)) - len(pickle.dumps(small))), 16)

    def test_buffer_capacity_alignment_and_offset_validation(self):
        for options in (dict(slot=2), dict(slot=True), dict(offset=-1), dict(size=0),
                        dict(offset=3, alignment=4)):
            arguments = dict(region=BufferRegion.LD, offset=0, size=16)
            arguments.update(options)
            with self.assertRaises(ValueError):
                BufferRef(**arguments)
        with self.assertRaises(ValueError):
            BufferRef('CCG_17', 0, 16)
        with self.assertRaisesRegex(ValueError, "compiled capacity"):
            make_plan(ld_buffer_size=32)
        groups = make_groups()
        for group in groups:
            for command in group.iter_commands():
                for ref in command.buffer_refs:
                    ref.alignment = 16
        with self.assertRaisesRegex(ValueError, "slot stride"):
            make_plan(command_groups=groups, buffer_alignment=16, ld_buffer_size=130)
        with self.assertRaises(TypeError):
            _CompiledCommand(CommandKind.LD, parameters={'input_offsets': (0,)})

    def test_commands_have_no_dependency_field_and_chunks_validate_limits(self):
        command = _CompiledCommand(CommandKind.EX, n_ops=1)
        self.assertNotIn("dependency", vars(command))
        with self.assertRaises(TypeError):
            _CompiledCommand(CommandKind.EX, dependency=1)
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                make_plan(max_commands_per_chunk=invalid)
        for phase, commands in ((2, (command,)), (0, ())):
            with self.assertRaises(ValueError):
                _CompiledCommandChunk(phase, commands)
        with self.assertRaisesRegex(ValueError, "without compute"):
            _CompiledCommand(CommandKind.LD, n_ops=1)
        with self.assertRaises(ValueError):
            TileRef(0, -1).validate()

    def test_full_dag_is_compiled_to_ordered_independent_chunks(self):
        from types import SimpleNamespace
        target = SimpleNamespace(ld_buffer_size=128, st_buffer_size=128)
        descriptor = SimpleNamespace(input_tensors=(), output_tensors=())
        parents = [(), (0,), (), (2, 1), (1,), (4, 3), (5,)]
        kinds = (CommandKind.LD, CommandKind.EX, CommandKind.LD, CommandKind.EX,
                 CommandKind.LD, CommandKind.EX, CommandKind.ST)
        nodes = [dict(kind=kind, predecessors=predecessors)
                 for kind, predecessors in zip(kinds, parents)]
        for maximum in (1, 8):
            created = []
            original_init = _CompiledCommand.__init__
            def remember(command, *args, **kwargs):
                original_init(command, *args, **kwargs)
                created.append(command)
            with patch.object(_CompiledCommand, "__init__", remember):
                group = compiler_utils._compile_command_group(nodes, descriptor, target,
                                                              max_commands_per_chunk=maximum)
            indices = {id(command): index for index, command in enumerate(created)}
            completed = set()
            for chunk in group.chunks:
                self.assertLessEqual(len(chunk.commands), maximum)
                for command in chunk.commands:
                    self.assertTrue(set(parents[indices[id(command)]]).issubset(completed))
                    self.assertNotIn("dependency", vars(command))
                completed.update(indices[id(command)] for command in chunk.commands)
            self.assertEqual(completed, set(range(len(nodes))))
        for bad in ([dict(kind=CommandKind.LD, predecessors=(0,))],
                    [dict(kind=CommandKind.LD, predecessors=(1,))]):
            with self.assertRaises(ValueError):
                compiler_utils._compile_command_group(bad, descriptor, target)
        reordered = compiler_utils._compile_command_group([
            dict(kind=CommandKind.EX, predecessors=(1,)),
            dict(kind=CommandKind.LD)], descriptor, target)
        self.assertEqual([command.kind for command in reordered.iter_commands()], [CommandKind.LD, CommandKind.EX])

    def test_independent_commands_share_one_explicit_chunk(self):
        commands = tuple(_CompiledCommand(CommandKind.EX, n_ops=1) for _ in range(3))
        group = _CompiledCommandGroup((_CompiledCommandChunk(0, commands),))
        plan = make_plan(command_groups=(group,))
        compiler_utils.validate_compiled_plan(plan)
        self.assertEqual(group.chunks[0].commands, commands)
        self.assertNotIn("commands", vars(group))
        with self.assertRaisesRegex(ValueError, "command count"):
            make_plan(command_groups=(group,), max_commands_per_chunk=2)

    def test_buffer_validation_does_not_need_variant_tables(self):
        plan = make_plan()
        with self.assertRaisesRegex(ValueError, "compiled requirements"):
            plan.validate_buffers(64, 64, compute_tile_shape=(32, 32))
        with self.assertRaisesRegex(ValueError, "tile shape"):
            plan.validate_buffers(128, 64, compute_tile_shape=(16, 32))
        plan.validate_buffers(256, 128, compute_tile_shape=(32, 32))
        compiler_utils.validate_compiled_plan(plan)
        group = plan.materialize_group(0)
        group.chunks = (_CompiledCommandChunk(0, tuple(group.iter_commands())),)
        group.slot_lifetimes = group._slot_lifetimes()
        with self.assertRaisesRegex(ValueError, "chunk type|different chunks"):
            compiler_utils.validate_compiled_plan(plan)

    def test_compiler_helpers_do_not_import_runtime_planners(self):
        tree = ast.parse(Path(compiler_utils.__file__).read_text())
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        self.assertFalse(any(module and (".runtime" in module or ".context" in module) for module in imports))


class CompiledTargetContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        cls.desc = MeshDeviceDescriptor(cls.device)

    def kernel(self):
        source = MeshTensorDescriptor((32, 64), (32, 32), torch.bfloat16)
        output = MeshTensorDescriptor((32, 64), (32, 32), torch.bfloat16)
        return MESH_KERNEL_ELEMENTWISE(source, output)

    def test_target_snapshots_buffers_and_shape_bounds(self):
        config = self.device.ccg_context.config
        previous = config.ld_buffer_size
        target = MeshDeviceCompileTarget(self.desc, self.desc.ccg_tile_mesh[:1, :])
        try:
            config.ld_buffer_size = previous // 2
            self.assertEqual(target.ld_buffer_size, previous)
        finally:
            config.ld_buffer_size = previous
        with self.assertRaisesRegex(ValueError, "compilation target"):
            target.validate_compiled_plan(make_plan())

    def test_plan_attachment_is_atomic_and_independent_of_physical_placement(self):
        target = MeshDeviceCompileTarget(self.desc)
        stats = MeshDeviceCompiledKernelStats(self.kernel(), target)
        family = compiler_utils.compiled_mapping_id(stats.kernel_desc.kernel_type)
        legal = {(1, 2): family, (2, 1): family}
        with self.assertRaisesRegex(ValueError, "finalize"):
            stats.validate_execution_shape((1, 2))
        stats.configure_mapping((1, 2))
        original = stats.compiled_plan
        plan = make_plan(compute_tile_shape=target.compute_tile_shape)
        stats.configure_mapping((1, 2), compiled_plan=plan)
        stats.validate_execution_shape((1, 1))
        with self.assertRaisesRegex(ValueError, "kernel type"):
            stats.configure_mapping((1, 2),
                                    compiled_plan=make_plan(kernel_type=MeshKernelType.LINEAR))
        self.assertEqual(stats.preferred_ccg_mesh_shape, (1, 2))
        self.assertIs(stats.compiled_plan, plan)
        stats.place(self.desc.ccg_tile_mesh[:1, :2])
        stats.unplace()
        self.assertIs(stats.compiled_plan, plan)
        stats.configure_mapping((1, 2))
        self.assertIsNot(stats.compiled_plan, original)

    def test_graph_only_compilation_requires_explicit_finalization(self):
        from neuromta.system.software.implementation.sequential import SequentialRuntime
        compiler = SequentialCompiler()
        compiler.add_kernel(self.kernel())
        graph = compiler.compile()
        self.assertFalse(graph.get_kernel_stats("kernel.0").has_compiled_plan)
        runtime = SequentialRuntime(self.device)
        with self.assertRaisesRegex(ValueError, "graph-only"):
            runtime.submit(graph)
        self.assertIs(compiler.finalize(graph, self.desc), graph)
        runtime.submit(graph)
        self.assertEqual(runtime.run(collect_jobs=False), 1)
        graph_only = MeshDeviceCompiledKernelStats(self.kernel())
        family = compiler_utils.compiled_mapping_id(self.kernel().kernel_type)
        with self.assertRaisesRegex(ValueError, "explicit compilation target"):
            graph_only.configure_mapping((1, 2), compiled_plan=make_plan())
        self.assertIsNone(graph_only.fixed_core_count)


if __name__ == "__main__":
    unittest.main()
