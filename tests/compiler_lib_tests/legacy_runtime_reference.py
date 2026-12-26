"""Test-only adapter for comparing the frozen expanded compiler with runtime APIs.

Production imports only compiler_lib. This adapter deliberately retains expanded
Groups so tests can compare physical execution against an independent generator.
"""
from tests.compiler_lib_tests import legacy_compiler_reference as legacy
from neuromta.system.software.utils import compiler_lib


# Export the frozen oracle API, including private constructors used by its tests.
for _name, _value in vars(legacy).items():
    if not _name.startswith('__'):
        globals()[_name] = _value


class CompiledKernelPlan(legacy.CompiledKernelPlan, compiler_lib.CompiledKernelPlan):
    """Expose oracle Groups through the production call interface for tests only."""

    @property
    def group_count(self):
        return len(self.command_groups)

    def group_metadata(self, group_id):
        if hasattr(self, '_geometry_reference'):
            return self._geometry_reference.group_metadata(group_id)
        return self.command_groups[group_id]

    def mapping_metadata(self, group_id, reference):
        if hasattr(self, '_geometry_reference'):
            return self._geometry_reference.mapping_metadata(group_id, reference)
        return self.command_groups[group_id]

    def group_program(self, group_id):
        return self._geometry_reference.group_program(group_id)

    def group_call(self, group_id):
        return self._geometry_reference.group_call(group_id)

    def estimate_group_traffic(self, group_id):
        return self._geometry_reference.estimate_group_traffic(group_id)

    def materialize_group(self, group_id):
        return self.command_groups[group_id]

    def iter_groups(self):
        return iter(self.command_groups)

    def output_tile_indices(self, group_id):
        for command in self.command_groups[group_id].iter_commands():
            if command.kind == legacy.CommandKind.ST:
                for operand in command.transfer_operands:
                    if operand.tile.tensor_index == self.input_count:
                        yield operand.tile.tile_index

    def validate_tensors(self, descriptor):
        legacy.validate_plan_tensors(descriptor, self)
        legacy._validate_group_aliases(descriptor, self.command_groups)
        return self


def compile_kernel_plan(*args, **kwargs):
    plan = legacy.compile_kernel_plan(*args, **kwargs)
    plan.__class__ = CompiledKernelPlan
    # The test oracle has no Program recipes; share geometry with the new admission API.
    plan._geometry_reference = compiler_lib.compile_kernel_plan(*args, **kwargs)
    return plan


def expanded_reference(plan):
    """Build a mutable oracle-format copy for tests that inject malformed commands."""
    if isinstance(plan, legacy.CompiledKernelPlan):
        return plan
    groups = []
    for group in plan.iter_groups():
        chunks = []
        for chunk in group.chunks:
            commands = []
            for command in chunk.commands:
                def buffer(ref):
                    return legacy.BufferRef(legacy.BufferRegion(ref.region), ref.offset, ref.size,
                        slot=ref.slot, scope=legacy.BufferScope(ref.scope), alignment=ref.alignment)
                transfers = tuple(legacy.TransferOperand(legacy.TileRef(op.tile.tensor_index, op.tile.tile_index),
                                  buffer(op.buffer), op.tensor_byte_offset) for op in command.transfer_operands)
                operands = tuple(legacy.BufferOperand(buffer(op.buffer), legacy.BufferAccess(op.access))
                                 for op in command.buffer_operands)
                commands.append(legacy._CompiledCommand(legacy.CommandKind(command.kind),
                    transfer_operands=transfers, buffer_operands=operands, n_ops=command.n_ops,
                    _test_params=command._test_params))
            chunks.append(legacy._CompiledCommandChunk(chunk.chunk_type, commands))
        groups.append(legacy._CompiledCommandGroup(chunks, input_regions=group.input_regions,
            scheduling_key=group.scheduling_key))
    layouts = {legacy.BufferRegion(region): legacy._BufferLayout(layout.extent, layout.stream_stride,
               layout.state_size, alignment=layout.alignment) for region, layout in plan.buffer_layout.items()}
    return CompiledKernelPlan(plan.kernel_type, groups, mesh_bounds=plan.mesh_bounds,
        ld_buffer_size=plan.ld_buffer_size, st_buffer_size=plan.st_buffer_size,
        compute_tile_shape=plan.compute_tile_shape, input_count=plan.input_count, output_count=plan.output_count,
        buffer_alignment=plan.buffer_alignment, max_commands_per_chunk=plan.max_commands_per_chunk,
        buffer_layout=layouts, work_grid=plan.work_grid, max_cores_per_head=plan.max_cores_per_head,
        _test_params=plan._test_params)


def validate_compiled_plan(plan):
    """Apply the oracle's detailed hazard checker to explicit test expansion."""
    return legacy.validate_compiled_plan(expanded_reference(plan))


def validate_plan_tensors(descriptor, plan):
    return legacy.validate_plan_tensors(descriptor, expanded_reference(plan))
