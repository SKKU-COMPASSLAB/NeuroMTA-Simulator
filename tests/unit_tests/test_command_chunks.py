"""Explicit chunk ordering, buffer versions, bounded merging, and compile options."""

import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.compiler_lib_tests.legacy_runtime_reference import (
    CommandKind, BufferRegion, BufferScope, BufferAccess,
    TransferOperand, BufferOperand, flatten_tile_coord, unflatten_tile_index, kernel_tensor,
)

from tests.compiler_lib_tests.legacy_runtime_reference import (
    BufferRef, CompiledKernelPlan, TileRef, _BufferLayout, _CompiledCommand,
    _CompiledCommandChunk, _CompiledCommandGroup, validate_compiled_plan,
)
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshKernelType
from neuromta.system.software.utils.runtime_utils import _BoundCommand, _merge_bound_groups
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
from neuromta.system.software.implementation.spatial import SpatialCompiler
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from test_compiled_kernel_execution import kernels


def simple_group(index, *, private=False):
    """One independent input/output value with an optional whole-group state."""
    source, output = TileRef(0, index), TileRef(1, index)
    load, store = BufferRef(BufferRegion.LD, 0, 8), BufferRef(BufferRegion.ST, 0, 8)
    retained = BufferRef(BufferRegion.LD, 0, 8, scope=BufferScope.STATE)
    reads = (TransferOperand(source, load),)
    local = (BufferOperand(load, BufferAccess.READ), BufferOperand(store, BufferAccess.WRITE))
    writes = (TransferOperand(output, store),)
    if private:
        reads += (TransferOperand(source, retained),)
        local += (BufferOperand(retained, BufferAccess.READ),)
        writes += (TransferOperand(output, retained),)
    return _CompiledCommandGroup((
        _CompiledCommandChunk(0, (_CompiledCommand(CommandKind.LD,
                                                  transfer_operands=reads),)),
        _CompiledCommandChunk(1, (_CompiledCommand(CommandKind.EX,
                                                  n_ops=8, buffer_operands=local),)),
        _CompiledCommandChunk(0, (_CompiledCommand(CommandKind.ST,
                                                  transfer_operands=writes),)),
    ))


def plan_for(groups, *, maximum=8, state_blocks=0):
    ld = 16 + 8 * state_blocks
    return CompiledKernelPlan(MeshKernelType.ELEMENTWISE, groups, mesh_bounds=(1, 1),
        ld_buffer_size=ld, st_buffer_size=16, compute_tile_shape=(32, 32), input_count=1, output_count=1,
        max_commands_per_chunk=maximum,
        buffer_layout={BufferRegion.LD: _BufferLayout(ld, 8, 8 if state_blocks else 0), BufferRegion.ST: _BufferLayout(16, 8)})


def merge_plan(plan, *, merge=True):
    external = tuple(tuple(_BoundCommand(command, (), ()) for command in group.iter_commands())
                     for group in plan.iter_groups())
    return _merge_bound_groups(external, tuple(range(len(external))), plan, 1000, 2000, merge=merge)


def assert_symbolic_values(test, plan, waves, groups=None):
    """Check every buffer read against isolated-group execution, including versions."""
    expected_reads, written_values = {}, {}
    originals = tuple(plan.iter_groups()) if groups is None else groups
    for group_id, group in enumerate(originals):
        memory = {}
        for chunk in group.chunks:
            updates = {}
            for command in chunk.commands:
                reads, writes = [], []
                for index, ref in enumerate(command.buffer_refs):
                    key = (ref.region, plan.buffer_layout[ref.region].offset(ref))
                    if command.kind == CommandKind.LD:
                        tile = command.transfer_operands[index].tile
                        writes.append((index, key, (tile.tensor_index, tile.tile_index, group_id)))
                    elif command.kind == CommandKind.ST:
                        reads.append((index, memory[key]))
                    else:
                        access = command.buffer_operands[index].access
                        if access != BufferAccess.WRITE:
                            reads.append((index, memory[key]))
                        if access != BufferAccess.READ:
                            writes.append((index, key, (id(command), index, group_id)))
                expected_reads[id(command)] = reads
                written_values[id(command)] = [(index, value) for index, _, value in writes]
                updates.update((key, value) for _, key, value in writes)
            memory.update(updates)
    memory = {}
    for wave in waves:
        updates = {}
        for bound in wave.commands:
            for index, value in expected_reads[id(bound.plan)]:
                ref = bound.plan.buffer_refs[index]
                test.assertEqual(memory[ref.region, bound._test_params["buffer_addresses"][index]], value)
            for index, value in written_values[id(bound.plan)]:
                ref = bound.plan.buffer_refs[index]
                updates[ref.region, bound._test_params["buffer_addresses"][index]] = value
        memory.update(updates)


class CommandChunkMergingTest(unittest.TestCase):
    def test_flip_two_wave_candidate_precedes_unflipped_one_wave(self):
        plan = plan_for(tuple(simple_group(index) for index in range(3)))
        before = pickle.dumps(plan)
        groups, waves, counts = merge_plan(plan)
        self.assertEqual([len(wave.commands) for wave in waves], [1, 2, 3, 2, 1])
        self.assertEqual({key: counts[key] for key in ("overlap_2", "overlap_1", "sequential")},
                         {"overlap_2": 2, "overlap_1": 0, "sequential": 1})
        self.assertEqual(groups[1][0]._test_params["buffer_addresses"], (1008,))
        self.assertEqual(groups[1][1]._test_params["buffer_addresses"], (1008, 2008))
        self.assertEqual(groups[2][0]._test_params["buffer_addresses"], (1000,))
        self.assertEqual(pickle.dumps(plan), before)
        self.assertEqual([[entry.plan for entry in wave.commands] for wave in waves],
                         [[entry.plan for entry in wave.commands] for wave in merge_plan(plan)[1]])
        # Each original group's waves remain strictly ordered after merging.
        positions = {id(entry.plan): index for index, wave in enumerate(waves) for entry in wave.commands}
        for group in plan.iter_groups():
            order = [positions[id(chunk.commands[0])] for chunk in group.chunks]
            self.assertTrue(all(a < b for a, b in zip(order, order[1:])))

    def test_symbolic_buffer_versions_survive_ping_pong_and_three_group_overlap(self):
        plan = plan_for(tuple(simple_group(index) for index in range(8)))
        _, waves, _ = merge_plan(plan)
        assert_symbolic_values(self, plan, waves)

    def test_identical_chunk_type_does_not_allow_a_live_bank_collision(self):
        groups = tuple(_CompiledCommandGroup((_CompiledCommandChunk(0, (
            _CompiledCommand(CommandKind.LD, transfer_operands=tuple((TransferOperand(ref, buffer) for ref, buffer in ((TileRef(0, index), BufferRef(BufferRegion.LD, 0, 8)),)))),)),))
                       for index in range(2))
        _, waves, counts = merge_plan(plan_for(groups))
        self.assertEqual(len(waves), 2)
        self.assertEqual(counts["sequential"], 2)

    def test_private_state_is_not_flipped_and_capacity_limits_boundary_overlap(self):
        groups = tuple(simple_group(index, private=True) for index in range(3))
        plan = plan_for(groups, state_blocks=1)
        bound, waves, counts = merge_plan(plan)
        self.assertEqual(len(waves), 9)
        self.assertEqual(counts["sequential"], 3)
        self.assertTrue(all(group[0]._test_params["buffer_addresses"][1] == 1016 for group in bound))
        plan = plan_for(groups, state_blocks=2)
        bound, waves, counts = merge_plan(plan)
        self.assertEqual(counts["overlap_2"], 1)
        self.assertEqual(counts["overlap_1"], 1)
        self.assertEqual(bound[1][0]._test_params["buffer_addresses"], (1008, 1024))
        self.assertEqual(bound[2][0]._test_params["buffer_addresses"][1], 1016)
        self.assertEqual(len(waves), 6)

    def test_both_overlap_pairs_must_fit_command_limit(self):
        first = simple_group(0)
        second = simple_group(1)
        # The second overlapped pair would contain 1 + 2 commands.
        ex = second.chunks[1].commands[0]
        second.chunks = (second.chunks[0], _CompiledCommandChunk(1, (ex, _CompiledCommand(CommandKind.EX))),
                         second.chunks[2])
        second.slot_lifetimes = second._slot_lifetimes()
        plan = plan_for((first, second), maximum=2)
        _, waves, counts = merge_plan(plan)
        self.assertEqual(counts["overlap_2"], 0)
        self.assertEqual(counts["overlap_1"], 1)
        self.assertTrue(all(len(wave.commands) <= 2 for wave in waves))

    def test_separate_invocations_cannot_merge_across_stage_boundary(self):
        plan = plan_for((simple_group(0), simple_group(1)))
        direct, waves, _ = merge_plan(plan)
        self.assertEqual(len(waves), 4)
        # The runtime calls the helper separately for every prefetch stage/core.
        staged = []
        for index, group in enumerate(tuple(plan.iter_groups())):
            external = (tuple(_BoundCommand(command, (), ()) for command in group.iter_commands()),)
            staged.extend(_merge_bound_groups(external, (index,), plan, 1000, 2000)[1])
        self.assertEqual(len(staged), 6)
        self.assertEqual(sum(len(group) for group in direct), 6)

    def test_reject_in_chunk_buffer_hazards_even_on_the_same_engine(self):
        load = lambda index: _CompiledCommand(CommandKind.LD, transfer_operands=tuple((TransferOperand(ref, buffer) for ref, buffer in ((TileRef(0, index), BufferRef(BufferRegion.LD, 0, 8)),))))
        group = _CompiledCommandGroup((_CompiledCommandChunk(0, (load(0), load(1))),))
        with self.assertRaisesRegex(ValueError, "different chunks"):
            validate_compiled_plan(plan_for((group,)))

    def test_read_requires_a_producer_in_an_earlier_wave(self):
        output = TileRef(1, 0)
        store = _CompiledCommand(CommandKind.ST, transfer_operands=tuple((TransferOperand(ref, buffer) for ref, buffer in ((output, BufferRef(BufferRegion.ST, 0, 8)),))))
        group = _CompiledCommandGroup((_CompiledCommandChunk(0, (store,)),))
        with self.assertRaisesRegex(ValueError, "earlier chunk"):
            validate_compiled_plan(plan_for((group,)))


class ChunkCompilerOptionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        cls.desc = MeshDeviceDescriptor(cls.device)

    def test_option_reaches_compile_and_explicit_finalize_for_all_families(self):
        for compiler_type in (SequentialCompiler, SpatialCompiler):
            for maximum in (1, 8):
                for family, descriptor in kernels().items():
                    with self.subTest(compiler=compiler_type.__name__, maximum=maximum, family=family):
                        compiler = compiler_type(max_commands_per_chunk=maximum)
                        compiler.add_kernel(descriptor)
                        graph = compiler.compile() if maximum == 1 else compiler.compile(self.desc)
                        if maximum == 1:
                            compiler.finalize(graph, self.desc)
                        plan = graph.get_kernel_stats("kernel.0").compiled_plan
                        self.assertEqual(plan.max_commands_per_chunk, maximum)
                        validate_compiled_plan(plan)
                        self.assertTrue(all(len(chunk.commands) <= maximum
                                            for group in plan.iter_groups() for chunk in group.chunks))
                        runtime = SequentialRuntime(self.device)
                        runtime.submit(graph)
                        self.assertEqual(runtime.run(collect_jobs=False), 1)
        for invalid in (False, True, 0, -1, 2.5, "8"):
            with self.assertRaises(ValueError):
                SequentialCompiler(max_commands_per_chunk=invalid)

    def test_actual_materialized_families_preserve_symbolic_buffer_values(self):
        from neuromta.system.software.utils.runtime_utils import build_mesh_kernel
        cases = [(self.device, name, descriptor) for name, descriptor in kernels().items()]
        tiny = MeshAccelerator(**MeshAcceleratorConfig.small(
            ccg_ld_buffer_size=64, ccg_st_buffer_size=128)).initialize()
        cases.append((tiny, "split_linear", kernels()["linear"]))
        for device, name, descriptor in cases:
            with self.subTest(kernel=name):
                mesh = device.get_ccg_tile_mesh()[:1, :1]
                compiler = SequentialCompiler(manual_ccg_tile_mesh=mesh)
                compiler.add_kernel(descriptor)
                workload = compiler.compile(MeshDeviceDescriptor(device))
                stats = workload.get_kernel_stats("kernel.0")
                runtime = SequentialRuntime(device)
                context = runtime._device_rt_context
                placements = runtime.kernel_materializer.scheduler._plan_tensor_placements(
                    context, workload, stats.kernel_desc, mesh, {})
                captured = {}
                original = stats.compiled_plan.materialize_group
                def record(group_id):
                    captured[group_id] = original(group_id)
                    return captured[group_id]
                with patch.object(stats.compiled_plan, "materialize_group", side_effect=record):
                    kernel = build_mesh_kernel(context, workload, stats,
                        runtime.kernel_materializer.mesh_kernel_class_map, core_mesh=mesh,
                        tensor_placements=dict(placements[0]))
                for core, waves in kernel.bound_chunks.items():
                    groups = tuple(captured[group_id] for group_id in kernel._test_params["group_assignments"][core])
                    assert_symbolic_values(self, stats.compiled_plan, waves, groups)

    def test_private_state_and_streaming_stay_inside_reserved_buffers(self):
        for descriptor in kernels().values():
            compiler = SequentialCompiler()
            compiler.add_kernel(descriptor)
            plan = compiler.compile(self.desc).get_kernel_stats("kernel.0").compiled_plan
            for layout in plan.buffer_layout.values():
                self.assertLessEqual(2 * layout.stream_stride + layout.state_blocks * layout.state_size, layout.extent)


if __name__ == "__main__":
    unittest.main()
