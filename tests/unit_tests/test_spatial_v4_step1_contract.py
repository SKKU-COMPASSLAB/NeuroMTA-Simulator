"""Compiler-target and fixed-mapping metadata contracts for Spatial V4 STEP 1."""

import unittest

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import MeshDeviceRuntimeContext, mesh_relu, mesh_tensor
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
from neuromta.system.software.implementation.virtual import VirtualCompiler, VirtualRuntime
from neuromta.system.software.utils.compiler import MeshDeviceCompileTarget
from neuromta.system.software.utils.compiler_lib import compiled_mapping_id
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


class CompilerTargetContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()

    def test_context_supplies_device_and_keeps_mapping_separate_from_placement(self):
        with MeshDeviceRuntimeContext(
            self.device, default_tile_shape=(32, 32),
            default_dtype=torch.bfloat16, runtime=SequentialRuntime(self.device),
        ) as context:
            with context.new_compiler_context(compiler=SequentialCompiler()) as compiler:
                mesh_relu(mesh_tensor(32, 32).as_intermediate())
            workload = context.runtime.workloads[0].compiled_workload
            stats = workload.get_kernel_stats("kernel.0")

            self.assertIsInstance(workload.compile_target, MeshDeviceCompileTarget)
            self.assertIs(workload.compile_target.device_desc, context.device_descriptor)
            np.testing.assert_array_equal(
                workload.compile_target.ccg_tile_mesh, self.device.get_ccg_tile_mesh())
            self.assertEqual(stats.fixed_core_count, 1)  # STEP 2 sizes the compiled kernel.
            self.assertFalse(stats.is_placed)

            stats.configure_mapping((1, 2))
            mesh = self.device.get_ccg_tile_mesh()[:1, :2]
            stats.place(mesh)
            self.assertTrue(stats.is_placed)
            stats.unplace()
            self.assertEqual(stats.fixed_core_count, 2)
            self.assertEqual(stats.preferred_ccg_mesh_shape, (1, 2))
            self.assertFalse(hasattr(stats, "legal_reshapes"))
            self.assertFalse(stats.is_placed)

    def test_rejects_invalid_metadata_and_manual_mesh(self):
        target = MeshDeviceCompileTarget(MeshDeviceDescriptor(self.device))
        compiler = SequentialCompiler(manual_ccg_tile_mesh=np.array([[999]]))
        with self.assertRaisesRegex(ValueError, "outside the compilation target"):
            compiler.compile(target.device_desc)
        graph = compiler.compile()
        with self.assertRaisesRegex(ValueError, "outside the compilation target"):
            compiler.finalize(graph, target.device_desc)
        self.assertIsNone(graph.compile_target)

        with MeshDeviceRuntimeContext(
            self.device, default_tile_shape=(32, 32),
            default_dtype=torch.bfloat16, runtime=SequentialRuntime(self.device),
        ) as context:
            with context.new_compiler_context(compiler=SequentialCompiler()):
                mesh_relu(mesh_tensor(32, 32).as_intermediate())
            stats = context.runtime.workloads[0].compiled_workload.get_kernel_stats("kernel.0")
            with self.assertRaisesRegex(ValueError, "power-of-two"):
                stats.configure_mapping((3, 1))
            with self.assertRaises(AttributeError):
                stats.fixed_core_count = 2
            with self.assertRaisesRegex(ValueError, "compilation target"):
                stats.configure_mapping((8, 1))
            self.assertEqual(stats.fixed_core_count, 1)

    def test_manual_preplacement_must_match_mapping(self):
        mesh = self.device.get_ccg_tile_mesh()[:1, :2]
        compiler = SequentialCompiler(manual_ccg_tile_mesh=mesh)
        self.assertIsNone(SequentialCompiler().compile().compile_target)
        # A manually supplied physical mesh remains placed after compilation.
        # The compiler's later mapping decision must agree with that placement.
        with MeshDeviceRuntimeContext(
            self.device, default_tile_shape=(32, 32),
            default_dtype=torch.bfloat16, runtime=SequentialRuntime(self.device),
        ) as context:
            with context.new_compiler_context(compiler=compiler):
                mesh_relu(mesh_tensor(32, 32).as_intermediate())
            stats = context.runtime.workloads[0].compiled_workload.get_kernel_stats("kernel.0")
            self.assertTrue(stats.is_placed)
            np.testing.assert_array_equal(stats.ccg_tile_mesh, mesh)
            with self.assertRaisesRegex(ValueError, "manual placement"):
                stats.configure_mapping((1, 1))
            stats.configure_mapping((1, 2))
            stats.unplace()
            self.assertEqual(stats.fixed_core_count, 2)

    def test_explicit_virtual_domain_is_compilation_target(self):
        core = self.device.get_ccg_tile_mesh()
        dma = tuple(self.device.global_context.config.dma_tile_ids)
        midpoint = core.shape[0] // 2
        domains = (
            MeshSchedulingDomain("upper", core[:midpoint, :].copy(), dma[:len(dma) // 2]),
            MeshSchedulingDomain("lower", core[midpoint:, :].copy(), dma[len(dma) // 2:]),
        )
        runtime = VirtualRuntime(self.device, instances=domains)
        with MeshDeviceRuntimeContext(
            self.device, default_tile_shape=(32, 32),
            default_dtype=torch.bfloat16, runtime=runtime,
        ) as context:
            with context.new_compiler_context(
                compiler=VirtualCompiler(), domain_id="upper",
            ):
                mesh_relu(mesh_tensor(32, 32).as_intermediate())
            target = runtime.workloads[0].compiled_workload.compile_target
            np.testing.assert_array_equal(target.ccg_tile_mesh, domains[0].ccg_tile_mesh)
            with self.assertRaisesRegex(ValueError, "Unknown virtual domain"):
                with context.new_compiler_context(
                    compiler=VirtualCompiler(), domain_id="missing",
                ):
                    mesh_relu(mesh_tensor(32, 32).as_intermediate())


if __name__ == "__main__":
    unittest.main()
