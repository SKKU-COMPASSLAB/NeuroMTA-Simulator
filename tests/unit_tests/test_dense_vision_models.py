"""Pinned dense-vision graphs, work/geometry contracts, and runtime smoke runs."""

import json
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import MeshDeviceRuntimeContext, mesh_tensor, mesh_interpolate, mesh_avg_pool2d
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
from neuromta.system.software.nn.hrvit import HRViTB1
from neuromta.system.software.nn.midas import MiDaSV21Small
from neuromta.system.software.nn.planenet import PlaneNet
from neuromta.system.software.utils import compiler_lib as lib
from neuromta.system.software.utils.descriptor import MeshKernelType, MeshMemoryType, MeshTensorDescriptor
from neuromta.system.software.utils.runtime_utils import _map_command_groups
from scripts.experiments.common.runtime_setup import create_runtime


MODELS = (("midas_v21_small", MiDaSV21Small), ("hrvit_b1", HRViTB1), ("planenet", PlaneNet))


def compile_model(model_type, options):
    device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
    runtime = SequentialRuntime(device)
    start = time.perf_counter()
    with MeshDeviceRuntimeContext(device, (32, 32), torch.bfloat16, runtime) as context:
        with context.new_compiler_context(SequentialCompiler()):
            model = model_type(**options)
            result = model.forward(mesh_tensor(*model.image_shape()).to_device_memory())
            outputs = result if isinstance(result, tuple) else (result,)
            for output in outputs:
                output.to_device_memory()
            raw = tuple(context.compiler._kernels)
    return SimpleNamespace(device=device, runtime=runtime, model=model, outputs=outputs,
                           raw=raw, workload=runtime.workloads[0].compiled_workload,
                           compile_seconds=time.perf_counter() - start)


class DenseVisionModelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        profiles = Path(__file__).parents[1] / "fixtures/nn/ar_assistant_profiles.json"
        cls.profiles = json.loads(profiles.read_text())["models"]
        cls.cases = {name: compile_model(model_type, cls.profiles[name]["model_kwargs"]) for name, model_type in MODELS}

    def test_default_shapes_payloads_and_first_convolution_work(self):
        for name, case in self.cases.items():
            profile = self.profiles[name]
            with self.subTest(model=name):
                self.assertEqual(case.model.image_shape(), tuple(profile["input_shape"]))
                self.assertEqual([t.shape for t in case.outputs], [tuple(s) for s in profile["expected_output_shapes"].values()])
                self.assertEqual(sum(t.get_size() for t in case.outputs), profile["logical_output_bytes"])
                actual_shapes = {t.shape for k in case.raw for t in k.output_tensors}
                for stage in profile["expected_stage_shapes"]:
                    self.assertEqual(case.model._test_params["stage_shapes"][stage["name"]], tuple(stage["shape"]))
                    self.assertIn(tuple(stage["shape"]), actual_shapes)
                first_conv = next(k for k in case.raw if k.kernel_type == MeshKernelType.CONV2D)
                anchor = profile["work_checks"][0]
                self.assertEqual(first_conv.get_required_kwargs("padding"), tuple(anchor["padding"]))
                self.assertEqual(lib.kernel_work_and_io(first_conv)[0], anchor["valid_macs"])

    def test_midas_encoder_repeats_and_refinement_resize_modes(self):
        case = self.cases["midas_v21_small"]
        model, kernels = case.model, case.raw
        self.assertEqual([len(stage) for stage in model.encoder_stages], [1, 3, 3, 5, 5, 6, 1])
        self.assertEqual([p["weight"].shape[2:] for p in model.scratch], [(64, 32), (128, 48), (256, 136), (512, 384)])
        self.assertTrue(all(p["bias"] is None for p in model.scratch))
        resize = [k for k in kernels if k.get_kwargs("operation") == "bilinear_resize"]
        self.assertEqual([k.get_required_kwargs("coordinate_mode") for k in resize], ["align_corners"] * 4 + ["half_pixel"])
        self.assertEqual([k.output_tensors[0].shape[1:3] for k in resize], [(12, 16), (24, 32), (48, 64), (96, 128), (192, 256)])
        convolutions = [k for k in kernels if k.kernel_type == MeshKernelType.CONV2D and k.get_kwargs("operation") == "conv2d"]
        self.assertEqual(len(convolutions), 97)
        self.assertTrue(any(k.get_required_kwargs("groups") == 816 for k in convolutions))
        self.assertEqual([k.get_required_kwargs("stride") for k in convolutions if k.input_tensors[1] is model.encoder_stages[2][0]["depthwise"]["weight"]], [(2, 2)])

    def test_hrvit_full_schedule_shared_kv_and_factored_des(self):
        case = self.cases["hrvit_b1"]
        model, kernels = case.model, case.raw
        schedule = self.profiles["hrvit_b1"]["layer_schedule"]
        for stage, expected in zip(model.stages, schedule["stages"]):
            self.assertEqual([len(b["blocks"]) for b in stage["branches"]], expected["block_repeats"])
        attention = [k for k in kernels if k.kernel_type == MeshKernelType.SDPA]
        self.assertEqual(len(attention), 70)
        self.assertTrue(all(k.input_tensors[1] is k.input_tensors[2] for k in attention))
        self.assertEqual({k.input_tensors[0].shape[-1] for k in attention}, {16, 32})
        self.assertTrue(all(len(k.input_tensors) == 3 for k in attention))
        self.assertFalse(any(k.get_kwargs("operation") == "pad" for k in kernels))
        for stage, configuration in zip(model.stages, model.CHANNELS):
            for branch, channels in zip(stage["branches"], configuration):
                expected = next(row for row in schedule["DES_factors"] if row["channels"] == channels)
                for block in branch["blocks"]:
                    self.assertEqual((block["p"], block["k"]), (expected["p"], expected["k"]))
                    self.assertEqual(block["des_right"]["weight"].shape, (expected["p"],) * 2)
                    self.assertEqual(block["des_left"]["weight"].shape, (expected["k"],) * 2)
                    self.assertEqual(block["mix3"]["weight"].shape[:2], (3, 3))
                    self.assertEqual(block["mix5"]["weight"].shape[:2], (5, 5))
        self.assertEqual(sum(k.get_kwargs("operation") == "stripe_pack" for k in kernels), 140)
        self.assertEqual(sum(k.get_kwargs("operation") == "stripe_unpack" for k in kernels), 70)
        self.assertTrue(all(k.get_required_kwargs("coordinate_mode") == "half_pixel" for k in kernels if k.get_kwargs("operation") == "bilinear_resize"))

    def test_planenet_pyramid_regressor_source_and_pruned_exports(self):
        case = self.cases["planenet"]
        model, kernels = case.model, case.raw
        self.assertEqual([len(stage) for stage in model.stages], [3, 4, 23, 3])
        self.assertEqual([stage[0]["dilation"] for stage in model.stages], [1, 1, 2, 4])
        pooling = [k for k in kernels if k.get_kwargs("operation") == "avg_pool2d"]
        self.assertEqual([k.get_required_kwargs("kernel_size") for k in pooling], [(24, 32), (12, 16), (6, 8), (3, 4)])
        fc = next(k for k in kernels if k.kernel_type == MeshKernelType.LINEAR)
        self.assertEqual(fc.input_tensors[1].shape, (30, 2048))
        producer = next(k for k in kernels if fc.input_tensors[0] in k.output_tensors)
        self.assertIs(producer.input_tensors[0], pooling[0].output_tensors[0])
        self.assertEqual(model.fusion["weight"].shape, (3, 3, 512, 4096))
        downsample = model.stages[1][0]
        reduce = next(k for k in kernels if len(k.input_tensors) > 1 and k.input_tensors[1] is downsample["reduce"]["weight"])
        spatial = next(k for k in kernels if len(k.input_tensors) > 1 and k.input_tensors[1] is downsample["spatial"]["weight"])
        self.assertEqual(reduce.get_required_kwargs("stride"), (2, 2))
        self.assertEqual(spatial.get_required_kwargs("stride"), (1, 1))
        self.assertFalse(any("normal" in name or "confidence" in name or "crf" in name.lower() for name in model.parameters))
        self.assertTrue(all(k.get_required_kwargs("coordinate_mode") == "asymmetric" for k in kernels if k.get_kwargs("operation") == "bilinear_resize"))
        self.assertEqual(sum(k.kernel_type == MeshKernelType.CONV2D and k.get_kwargs("operation") == "conv2d" for k in kernels), 118)

    def test_default_graph_mapping_and_geometry_do_not_enumerate_reindex_samples(self):
        with patch.object(lib.ReindexProgram, "samples", side_effect=AssertionError("samples during geometry")), patch.object(lib.ReindexProgram, "materialize", side_effect=AssertionError("materialization during mapping")):
            for name, case in self.cases.items():
                with self.subTest(model=name):
                    mesh = case.device.get_ccg_tile_mesh()
                    for stats in case.workload.kernel_stats_map.values():
                        height, width = stats.preferred_ccg_mesh_shape
                        placements = [SimpleNamespace(is_placed=True, mem_type=MeshMemoryType.DEVICE_MEMORY) for _ in stats.kernel_desc.input_tensors]
                        assignment = _map_command_groups(stats, mesh[:height, :width], placements)
                        self.assertEqual(sorted(g for groups in assignment.values() for g in groups), list(range(stats.compiled_plan.group_count)))
                        for group in (0, stats.compiled_plan.group_count - 1):
                            stats.compiled_plan.estimate_group_traffic(group)

    def test_input_and_constructor_validation(self):
        for name, case in self.cases.items():
            with self.subTest(model=name), self.assertRaises(ValueError):
                case.model.forward(MeshTensorDescriptor((1, 32, 32, 1), (32, 32), torch.bfloat16))
        with self.assertRaises(ValueError):
            HRViTB1(head="upernet")
        with self.assertRaises(ValueError):
            MiDaSV21Small(features=3)
        with self.assertRaises(ValueError):
            PlaneNet(num_planes=0)


class DenseVisionExecutionTest(unittest.TestCase):
    def test_tail_attention_padding_mask_and_execution(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = SequentialRuntime(device)
        with MeshDeviceRuntimeContext(device, (4, 4), torch.bfloat16, runtime) as context:
            with context.new_compiler_context(SequentialCompiler()):
                model = HRViTB1(image_size=32)
                query = mesh_tensor(1, 3, 5, 16).to_device_memory()
                value = mesh_tensor(1, 3, 5, 16).to_device_memory()
                for horizontal, name in ((True, "horizontal"), (False, "vertical")):
                    result = model._stripe_attention(query, value, 2, horizontal, name)
                    self.assertEqual(result.shape, query.shape)
                raw = tuple(context.compiler._kernels)
        attentions = [k for k in raw if k.kernel_type == MeshKernelType.SDPA]
        self.assertEqual([k.input_tensors[3]._test_params["last_valid_tokens"] for k in attentions], [5, 3])
        self.assertTrue(all(k.input_tensors[1] is k.input_tensors[2] for k in attentions))
        self.assertEqual(runtime.run(collect_jobs=False), len(runtime.workloads[0].compiled_workload.kernel_stats_map))

    def test_dense_components_in_all_four_schedulers(self):
        # Full-width network simulations are integration workloads; keep this gate small.
        for scheduler in ("sequential", "preemptive", "virtual", "spatial"):
            with self.subTest(scheduler=scheduler):
                device = MeshAccelerator(**MeshAcceleratorConfig.medium(ccg_ops_per_seconds=4_000_000_000_000)).initialize()
                compiler_type, runtime, domains = create_runtime(device, scheduler)
                with MeshDeviceRuntimeContext(device, (4, 4), torch.bfloat16, runtime) as context:
                    domain = domains[0].domain_id if domains else None
                    with context.new_compiler_context(compiler_type(), domain_id=domain):
                        midas = MiDaSV21Small(image_size=32, features=4)
                        refined = midas._residual_unit(mesh_tensor(1, 3, 5, 4).to_device_memory(), midas.fusion[0]["main"])
                        mesh_interpolate(refined, (6, 10), mode="bilinear", align_corners=True).to_device_memory()
                        hrvit = HRViTB1(image_size=32)
                        result = hrvit._block(mesh_tensor(1, 2, 3, 32).to_device_memory(), hrvit.stages[0]["branches"][0]["blocks"][0], 2, "smoke/block")
                        result.to_device_memory()
                        planenet = PlaneNet(image_size=64)
                        spatial = planenet._conv(mesh_tensor(1, 3, 5, 4).to_device_memory(), planenet._conv_parameters("smoke/spatial", 4, 8), dilation=2, same=True)
                        pool = mesh_avg_pool2d(spatial, (3, 5), stride=(3, 5))
                        vector = planenet._reindex(pool, (1, 8))
                        planes = planenet._linear(vector, planenet._linear_parameters("smoke/regressor", 8, 30))
                        planenet._reindex(planes, (1, 10, 3)).to_device_memory()
                        mesh_interpolate(planenet._cat((spatial, spatial)), (6, 10), mode="bilinear", coordinate_mode="asymmetric").to_device_memory()
                expected = len(runtime.workloads[0].compiled_workload.kernel_stats_map)
                self.assertEqual(runtime.run(collect_jobs=False), expected)


if __name__ == "__main__":
    unittest.main()
