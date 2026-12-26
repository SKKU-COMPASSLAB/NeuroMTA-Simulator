"""Explicit compiler finalization for tests that construct a graph by hand."""

from neuromta.system.software.implementation.sequential import SequentialCompiler
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor


def target_workload(workload, runtime_context):
    if workload.compile_target is None:
        SequentialCompiler(enable_fusion=False).finalize(
            workload, MeshDeviceDescriptor(runtime_context.device))
    return workload


def bind_kernel_builder(scheduler, context):
    """Connect the production executor factory for standalone scheduler tests."""
    from neuromta.system.software.utils.runtime_utils import MeshDeviceRuntimeKernelMaterialzer
    materializer = MeshDeviceRuntimeKernelMaterialzer(scheduler)
    materializer.register_context(context)
    return materializer
