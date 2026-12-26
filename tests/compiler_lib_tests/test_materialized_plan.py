"""Exercise compact plans through the real runtime and simulator."""

from contextlib import ExitStack, nullcontext
import pickle
import unittest
from unittest.mock import patch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from neuromta.system.software.utils import compiler as compiler_module, compiler_lib
from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor
from tests.compiler_lib_tests import legacy_runtime_reference
from materialized_plan_validation import cases, compare_case


class MaterializedPlanTest(unittest.TestCase):
    def test_each_family_has_identical_physical_kernels_and_cycle_traces(self):
        for name, factory in cases().items():
            for prefetch in (False, True):
                with self.subTest(kernel=name, prefetch=prefetch):
                    result = compare_case(factory, prefetch=prefetch)
                    self.assertIsNotNone(result["compact"]["execution"])

    def test_split_state_and_nonzero_anchor_preserve_physical_addresses(self):
        for name in ("linear", "reduction"):
            for shape, anchor in (((1, 1), (1, 1)), ((2, 2), (1, 0)), ((4, 2), (0, 0))):
                with self.subTest(kernel=name, shape=shape):
                    compare_case(cases()[name], buffers=(64, 128), shape=shape, anchor=anchor)

    def test_multiple_prefetch_stages_and_slot_reuse_match(self):
        result = compare_case(cases()["linear.prefetch"], hardware="medium", cache_bytes=256)
        self.assertGreater(result["compact"]["prefetch_stages"], 1)

    def test_all_schedulers_run_compact_plans_without_recompilation(self):
        for runtime_type in (sequential.SequentialRuntime, preemptive.PreemptiveRuntime, virtual.VirtualRuntime, spatial.SpatialRuntime):
            for name in ("linear", "conv2d", "elementwise", "reduction", "sdpa", "memcopy"):
                results = []
                for compact in (False, True):
                    with self.subTest(runtime=runtime_type.__name__, kernel=name, compact=compact):
                        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                        compiler = sequential.SequentialCompiler(enable_fusion=False)
                        compiler.add_kernel(cases()[name]())
                        scope = (nullcontext() if compact else
                                 patch.object(compiler_module, "compile_kernel_plan", legacy_runtime_reference.compile_kernel_plan))
                        with scope:
                            workload = compiler.compile(MeshDeviceDescriptor(device))
                        stats = workload.get_kernel_stats("kernel.0")
                        before = pickle.dumps(stats.compiled_plan)
                        runtime = runtime_type(device)
                        runtime.submit(workload)
                        with ExitStack() as guards:
                            guards.enter_context(patch.object(compiler_module, "compile_kernel_plan", side_effect=AssertionError("runtime compile")))
                            for function in ("compile_kernel_plan", "compile_linear_plan", "compile_conv2d_plan", "compile_sdpa_plan",
                                             "compile_elementwise_plan", "compile_reduction_plan", "compile_memcopy_plan"):
                                guards.enter_context(patch.object(compiler_lib, function, side_effect=AssertionError("runtime compile")))
                            self.assertEqual(runtime.run(collect_jobs=False), 1)
                        self.assertEqual(pickle.dumps(stats.compiled_plan), before)
                        results.append((device.timestamp, device.mem_context.simulator._scheduled_read_bytes,
                                        device.mem_context.simulator._scheduled_write_bytes))
                self.assertEqual(results[0], results[1])

    def test_public_configure_mapping_accepts_compact_plan_without_expansion(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        compiler = sequential.SequentialCompiler()
        compiler.add_kernel(cases()["linear"]())
        workload = compiler.compile(MeshDeviceDescriptor(device))
        stats = workload.get_kernel_stats("kernel.0")
        target = MeshDeviceCompileTarget(MeshDeviceDescriptor(device))
        plan = compiler_lib.compile_kernel_plan(stats.kernel_desc, target)
        with patch.object(compiler_lib.CompiledKernelPlan, "materialize_group", side_effect=AssertionError("eager configure")):
            stats.configure_mapping(stats._preferred_ccg_mesh_shape, compiled_plan=plan)
        runtime = sequential.SequentialRuntime(device)
        runtime.submit(workload)
        self.assertEqual(runtime.run(collect_jobs=False), 1)

    def test_concurrent_workloads_preserve_scheduler_decisions_and_completion(self):
        for runtime_type in (sequential.SequentialRuntime, preemptive.PreemptiveRuntime, virtual.VirtualRuntime, spatial.SpatialRuntime):
            results = []
            for compact in (False, True):
                device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                runtime = runtime_type(device)
                for name in ("linear", "conv2d"):
                    compiler = sequential.SequentialCompiler(enable_fusion=False)
                    compiler.add_kernel(cases()[name]())
                    scope = (nullcontext() if compact else
                             patch.object(compiler_module, "compile_kernel_plan", legacy_runtime_reference.compile_kernel_plan))
                    with scope:
                        workload = compiler.compile(MeshDeviceDescriptor(device))
                    runtime.submit(workload)
                self.assertEqual(runtime.run(collect_jobs=False), 2)
                decisions = [(row["cycle"], row["kernels"], [mesh.tolist() for mesh in row["core_meshes"]])
                             for row in runtime._decision_log]
                results.append((device.timestamp, decisions, device.mem_context.simulator._scheduled_read_bytes,
                                device.mem_context.simulator._scheduled_write_bytes))
            with self.subTest(runtime=runtime_type.__name__):
                self.assertEqual(results[0], results[1])

    def test_target_geometry_and_buffer_checks_reject_invalid_bindings(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        target = MeshDeviceCompileTarget(MeshDeviceDescriptor(device))
        descriptor = cases()["linear"]()
        plan = compiler_lib.compile_kernel_plan(descriptor, target)
        target.validate_compiled_plan(plan)
        with self.assertRaisesRegex(ValueError, "compiled requirements"):
            plan.validate_buffers(1, 1, compute_tile_shape=target.compute_tile_shape)
        with self.assertRaisesRegex(ValueError, "Compute tile shape"):
            plan.validate_buffers(target.ld_buffer_size, target.st_buffer_size, compute_tile_shape=(1, 1))
        descriptor.input_tensors[0].shape = (1, 1)
        with self.assertRaisesRegex(ValueError, "geometry"):
            plan.validate_tensors(descriptor)


if __name__ == "__main__":
    unittest.main()
