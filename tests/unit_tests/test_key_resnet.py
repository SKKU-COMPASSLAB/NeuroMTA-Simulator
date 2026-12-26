"""Pinned res8-narrow topology, skip placement, and scheduler execution."""

import json
from pathlib import Path
import unittest

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import MeshDeviceRuntimeContext, mesh_tensor
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from neuromta.system.software.nn.key_resnet import KeyResNet, KeyRes8Narrow
from neuromta.system.software.utils.descriptor import MeshKernelType
from scripts.experiments.common.runtime_setup import create_virtual_domains


class KeyResNetTest(unittest.TestCase):
    def test_default_graph_matches_reference_shapes_and_bn_skip_order(self):
        fixture = Path(__file__).parents[1] / "fixtures/nn/ar_assistant_profiles.json"
        profile = json.loads(fixture.read_text())["models"]["key_res8_narrow"]
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = sequential.SequentialRuntime(device)
        with MeshDeviceRuntimeContext(device, (32, 32), torch.bfloat16, runtime) as context:
            with context.new_compiler_context(sequential.SequentialCompiler(enable_fusion=False)):
                model = KeyRes8Narrow(**profile["model_kwargs"])
                self.assertEqual(model.feature_shape(), tuple(profile["input_shape"]))
                result = model.forward(mesh_tensor(*model.feature_shape()))
                self.assertEqual(result.shape, tuple(profile["expected_output_shapes"]["logits"]))
        kernels = [stats.kernel_desc for stats in runtime.workloads[0].compiled_workload.kernel_stats_map.values()]
        convolutions = [kernel for kernel in kernels if kernel.kernel_type == MeshKernelType.CONV2D and kernel.get_kwargs("operation") == "conv2d"]
        self.assertEqual(len(convolutions), 7)
        self.assertEqual([kernel.input_tensors[1].shape for kernel in convolutions], [(3, 3, 19, 1)] + [(3, 3, 19, 19)] * 6)
        self.assertTrue(all(len(kernel.input_tensors) == 2 for kernel in convolutions))
        self.assertEqual(convolutions[0].output_tensors[0].shape, (1, 98, 40, 19))
        self.assertTrue(all(k.output_tensors[0].shape == (1, 24, 13, 19) for k in convolutions[1:]))
        pools = [k for k in kernels if k.kernel_type == MeshKernelType.CONV2D and k.get_kwargs("operation") != "conv2d"]
        self.assertEqual([k.get_required_kwargs("kernel_size") for k in pools], [(4, 3), (24, 13)])
        self.assertEqual(pools[-1].output_tensors[0].shape, (1, 1, 1, 19))
        self.assertEqual(sum(k.kernel_type == MeshKernelType.LINEAR for k in kernels), 1)
        previous_skip = pools[0].output_tensors[0]
        previous_output = previous_skip
        cursor = kernels.index(pools[0]) + 1
        for index in range(1, 7):
            conv, relu = kernels[cursor:cursor + 2]
            self.assertIs(conv.input_tensors[0], previous_output)
            self.assertIs(relu.input_tensors[0], conv.output_tensors[0])
            cursor += 2
            affine_input = relu.output_tensors[0]
            if index % 2 == 0:
                addition = kernels[cursor]
                self.assertEqual(addition.input_tensors, [affine_input, previous_skip])
                previous_skip = affine_input = addition.output_tensors[0]
                cursor += 1
            multiply, addition = kernels[cursor:cursor + 2]
            self.assertEqual(multiply.input_tensors, [affine_input, model.bn_parameters[index - 1][0]])
            self.assertEqual(addition.input_tensors, [multiply.output_tensors[0], model.bn_parameters[index - 1][1]])
            previous_output = addition.output_tensors[0]
            cursor += 2
        self.assertEqual(cursor, kernels.index(pools[-1]))
        self.assertIs(pools[-1].input_tensors[0], previous_output)

    def test_default_profile_executes_with_all_four_schedulers(self):
        for name, compiler_type, runtime_type in (
            ("sequential", sequential.SequentialCompiler, sequential.SequentialRuntime),
            ("preemptive", preemptive.PreemptiveCompiler, preemptive.PreemptiveRuntime),
            ("virtual", virtual.VirtualCompiler, virtual.VirtualRuntime),
            ("spatial", spatial.SpatialCompiler, spatial.SpatialRuntime),
        ):
            with self.subTest(scheduler=name):
                device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                domains = create_virtual_domains(device, (1, 1)) if name == "virtual" else ()
                options = {"instances": domains, "exclusive_dma": False} if domains else {}
                runtime = runtime_type(device, **options)
                with MeshDeviceRuntimeContext(device, (32, 32), torch.bfloat16, runtime) as context:
                    for request in range(2):
                        domain = domains[request].domain_id if domains else None
                        with context.new_compiler_context(compiler_type(), workload_id=f"keyword.{request}", domain_id=domain):
                            model = KeyRes8Narrow()
                            output = model.forward(mesh_tensor(*model.feature_shape()).to_device_memory())
                            output.to_device_memory()
                expected = sum(len(workload.compiled_workload.kernel_stats_map) for workload in runtime.workloads)
                self.assertEqual(runtime.run(collect_jobs=False), expected)

    def test_invalid_model_and_input_profiles(self):
        with self.assertRaises(RuntimeError):
            KeyRes8Narrow()
        with self.assertRaises(ValueError):
            KeyResNet("res15")
        with self.assertRaises(ValueError):
            KeyRes8Narrow(num_classes=0)
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = sequential.SequentialRuntime(device)
        with MeshDeviceRuntimeContext(device, (32, 32), torch.bfloat16, runtime) as context:
            with context.new_compiler_context(sequential.SequentialCompiler()):
                model = KeyRes8Narrow(num_classes=4)
                with self.assertRaises(ValueError):
                    model.forward(mesh_tensor(1, 101, 40, 1))
                with self.assertRaises(ValueError):
                    model.forward(mesh_tensor(*model.feature_shape(), dtype=torch.float32))
                self.assertEqual(model.forward(mesh_tensor(2, 98, 40, 1)).shape, (2, 4))


if __name__ == "__main__":
    unittest.main()
