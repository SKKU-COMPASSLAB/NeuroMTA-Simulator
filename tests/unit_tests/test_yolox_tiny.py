"""YOLOX-Tiny topology, dense export, lazy mapping, and runtime smoke tests."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import MeshDeviceRuntimeContext, mesh_tensor
from neuromta.system.software.nn.yolox_tiny import YOLOXTiny
from neuromta.system.software.implementation import sequential
from neuromta.system.software.utils import compiler_lib as lib
from neuromta.system.software.utils.descriptor import MeshKernelType, MeshMemoryType
from neuromta.system.software.utils.runtime_utils import _map_command_groups
from scripts.experiments.common.runtime_setup import create_runtime


class YOLOXTinyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = Path(__file__).parents[1] / "fixtures/nn/ar_assistant_profiles.json"
        cls.profile = json.loads(fixture.read_text())["models"]["yolox_tiny"]
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        runtime = sequential.SequentialRuntime(cls.device)
        with MeshDeviceRuntimeContext(cls.device, (32, 32), torch.bfloat16, runtime) as context:
            with context.new_compiler_context(sequential.SequentialCompiler(enable_fusion=False)):
                cls.model = YOLOXTiny(**cls.profile["model_kwargs"])
                cls.output = cls.model.forward(mesh_tensor(*cls.model.image_shape()).to_device_memory())
                cls.output.to_device_memory()
        cls.workload = runtime.workloads[0].compiled_workload
        cls.kernels = [stats.kernel_desc for stats in cls.workload.kernel_stats_map.values()]

    def test_default_profile_shapes_schedule_and_regular_convolutions(self):
        self.assertEqual(self.model.image_shape(), tuple(self.profile["input_shape"]))
        self.assertEqual(self.output.shape, (1, 3549, 85))
        self.assertEqual(self.output.get_size(), 603330)
        self.assertEqual(self.model.feature_channels, (96, 192, 384))
        self.assertEqual(len(self.model.heads), 3)
        self.assertEqual([len(getattr(self.model, name)["blocks"]) for name in ("dark2", "dark3", "dark4", "dark5")], [1, 3, 3, 1])
        self.assertEqual([getattr(self.model, name)["main"]["weight"].shape[-1] for name in ("csp_p4", "csp_p3", "csp_n3", "csp_n4")], [384, 192, 192, 384])
        convolutions = [k for k in self.kernels if k.kernel_type == MeshKernelType.CONV2D and k.get_kwargs("operation") == "conv2d"]
        self.assertTrue(convolutions)
        self.assertTrue(all(k.get_required_kwargs("groups") == 1 for k in convolutions))
        self.assertFalse(any("depthwise" in k.input_tensors[1].parameter_id for k in convolutions))
        shapes = {t.shape for k in self.kernels for t in k.output_tensors}
        for stage in self.profile["expected_stage_shapes"]:
            with self.subTest(stage=stage["name"]):
                self.assertIn(tuple(stage["shape"]), shapes)
        self.assertEqual(sum(k.get_kwargs("operation") == "nearest_resize" for k in self.kernels), 2)
        self.assertEqual(sum(k.get_kwargs("operation") == "space_to_depth" for k in self.kernels), 1)

    def test_pan_connections_and_dense_level_order(self):
        producers = {id(t): k for k in self.kernels for t in k.output_tensors}

        def conv_source(tensor):
            kernel = producers[id(tensor)]
            while kernel.kernel_type == MeshKernelType.ELEMENTWISE:
                kernel = producers[id(kernel.input_tensors[0])]
            return kernel

        for csp, down, lateral in ((self.model.csp_n3, self.model.down_p3, self.model.reduce1), (self.model.csp_n4, self.model.down_n3, self.model.lateral0)):
            conv = next(k for k in self.kernels if len(k.input_tensors) > 1 and k.input_tensors[1] is csp["main"]["weight"])
            concatenation = producers[id(conv.input_tensors[0])]
            self.assertEqual(concatenation.get_required_kwargs("operation"), "concatenate")
            first, second = concatenation.input_tensors
            self.assertIs(conv_source(first).input_tensors[1], down["weight"])
            self.assertIs(conv_source(second).input_tensors[1], lateral["weight"])
        last = list(self.workload.kernel_stats_map.values())[-1].compiled_plan.programs[0]
        for candidate, tensor_id in ((0, 0), (2703, 0), (2704, 1), (3379, 1), (3380, 2), (3548, 2)):
            source_id, coord, weight = next(last.samples((0, candidate, 84)))
            self.assertEqual(source_id, tensor_id)
            self.assertEqual(coord, (0, candidate - (0, 2704, 3380)[tensor_id], 84))
            self.assertEqual(weight, 1)
        self.assertEqual([head["grid"].shape for head in self.model.heads], [(1, 52, 52, 2), (1, 26, 26, 2), (1, 13, 13, 2)])
        # Three EX exp groups and six sigmoid groups stay in the graph as ordinary ops.
        self.assertEqual(sum(k.kernel_type == MeshKernelType.ELEMENTWISE and k.get_kwargs("ops_per_element") == 8 for k in self.kernels), 3)
        self.assertEqual(sum(k.kernel_type == MeshKernelType.ELEMENTWISE and k.get_kwargs("ops_per_element") == 4 for k in self.kernels), 6)

    def test_default_graph_mapping_never_expands_static_programs(self):
        mesh = self.device.get_ccg_tile_mesh()
        groups = 0
        with patch.object(lib.ReindexProgram, "materialize", side_effect=AssertionError("materialization during mapping")), patch.object(lib.ReindexProgram, "samples", side_effect=AssertionError("samples during mapping")):
            for stats in self.workload.kernel_stats_map.values():
                placements = [SimpleNamespace(is_placed=True, mem_type=MeshMemoryType.DEVICE_MEMORY) for _ in stats.kernel_desc.input_tensors]
                shape = stats.preferred_ccg_mesh_shape
                mapping = _map_command_groups(stats, mesh[:shape[0], :shape[1]], placements)
                assigned = [group for values in mapping.values() for group in values]
                self.assertEqual(sorted(assigned), list(range(stats.compiled_plan.group_count)))
                groups += len(assigned)
        self.assertGreater(groups, 0)

    def test_small_graph_runs_with_four_scheduler_policies(self):
        for name in ("sequential", "preemptive", "virtual", "spatial"):
            with self.subTest(scheduler=name):
                device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                compiler_type, runtime, domains = create_runtime(device, name)
                with MeshDeviceRuntimeContext(device, (32, 32), torch.bfloat16, runtime) as context:
                    domain = domains[0].domain_id if domains else None
                    with context.new_compiler_context(compiler_type(), domain_id=domain):
                        model = YOLOXTiny(image_size=32, width=0.125)
                        result = model.forward(mesh_tensor(*model.image_shape()).to_device_memory())
                        result.to_device_memory()
                        self.assertEqual(result.shape, (1, 21, 85))
                count = len(runtime.workloads[0].compiled_workload.kernel_stats_map)
                self.assertEqual(runtime.run(collect_jobs=False), count)


if __name__ == "__main__":
    unittest.main()
