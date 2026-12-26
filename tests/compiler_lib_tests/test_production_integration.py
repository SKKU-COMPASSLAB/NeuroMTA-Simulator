"""Check that every public compiler emits compact plans through its normal path."""
import ast
from pathlib import Path
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from neuromta.system.software.utils import compiler_lib
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshMemoryType
from neuromta.system.software.utils.runtime_utils import _map_command_groups
from materialized_plan_validation import cases


class ProductionIntegrationTest(unittest.TestCase):
    def test_public_compilers_create_shared_programs_without_concrete_commands(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        for compiler_type in (sequential.SequentialCompiler, preemptive.PreemptiveCompiler,
                              virtual.VirtualCompiler, spatial.SpatialCompiler):
            for family in ("linear", "conv2d", "elementwise", "reduction", "sdpa", "memcopy"):
                with self.subTest(compiler=compiler_type.__name__, family=family):
                    compiler = compiler_type(enable_fusion=False)
                    compiler.add_kernel(cases()[family]())
                    with patch.object(compiler_lib.CompiledCommand, "__init__", side_effect=AssertionError("eager command")):
                        workload = compiler.compile(MeshDeviceDescriptor(device))
                    stats = workload.get_kernel_stats("kernel.0")
                    plan = stats.compiled_plan
                    self.assertIs(type(plan), compiler_lib.CompiledKernelPlan)
                    self.assertNotIn("command_groups", vars(plan))
                    self.assertGreater(plan.group_count, 0)
                    before = pickle.dumps(plan)
                    restored = pickle.loads(before)
                    self.assertEqual(restored.group_call(0), plan.group_call(0))
                    restored_before = pickle.dumps(restored)
                    stats.configure_mapping(stats.preferred_ccg_mesh_shape, compiled_plan=restored)
                    self.assertEqual(pickle.dumps(restored), restored_before)

    def test_regular_mapping_uses_geometry_metadata_without_commands(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        for family in ("linear", "conv2d", "elementwise", "reduction", "sdpa"):
            with self.subTest(family=family):
                compiler = sequential.SequentialCompiler(enable_fusion=False)
                compiler.add_kernel(cases()[family]())
                workload = compiler.compile(MeshDeviceDescriptor(device))
                stats = workload.get_kernel_stats("kernel.0")
                placements = [SimpleNamespace(is_placed=True, mem_type=MeshMemoryType.DEVICE_MEMORY)
                              for tensor in stats.kernel_desc.input_tensors]
                before = pickle.dumps(stats.compiled_plan)
                with patch.object(compiler_lib.CompiledKernelPlan, "materialize_group", side_effect=AssertionError("eager expansion")):
                    assignment = _map_command_groups(stats, np.array([[0, 1]]), placements)
                self.assertCountEqual([group for groups in assignment.values() for group in groups],
                                      range(stats.compiled_plan.group_count))
                self.assertEqual(pickle.dumps(stats.compiled_plan), before)

    def test_production_sources_do_not_import_a_reference_compiler(self):
        root = Path(__file__).resolve().parents[2]
        self.assertFalse((root / "srcs/neuromta/system/software/utils/compiler_utils.py").exists())
        for source in (root / "srcs").rglob("*.py"):
            for node in ast.walk(ast.parse(source.read_text())):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    text = ast.unparse(node)
                    self.assertNotIn("compiler_utils", text, str(source))
                    self.assertNotIn("legacy_compiler_reference", text, str(source))
                    self.assertNotIn("legacy_runtime_reference", text, str(source))


if __name__ == "__main__":
    unittest.main()
