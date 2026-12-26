"""Validate STEP 1 profiles against CPU shape, packing and sampling references."""

import ast
import json
import math
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "nn"


class NNProfileContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = json.loads((FIXTURES / "ar_assistant_profiles.json").read_text())
        cls.models = cls.profiles["models"]
        cls.contracts = json.loads((FIXTURES / "static_operator_contracts.json").read_text())
        cls.references = json.loads((FIXTURES / "ar_assistant_references.json").read_text())["references"]

    def test_six_profiles_and_runtime_boundary(self):
        expected = {
            "key_res8_narrow": [1, 98, 40, 1],
            "emformer_em24l": [1, 128, 512],
            "hrvit_b1": [1, 224, 224, 3],
            "yolox_tiny": [1, 416, 416, 3],
            "midas_v21_small": [1, 192, 256, 3],
            "planenet": [1, 192, 256, 3],
        }
        self.assertEqual(set(self.models), set(expected))
        for name, row in self.models.items():
            with self.subTest(model=name):
                self.assertEqual(row["input_shape"], expected[name])
                self.assertEqual(row["input_dtype"], "bfloat16")
                self.assertFalse(row["numeric_reference_execution_required"])
                self.assertTrue(set(row["operator_ids"]) <= set(self.contracts["operators"]))
                self.assertTrue(set(row["reference_ids"]) <= set(self.references))
                self.assertIn("sensor_preprocessing", row["excluded_npu_operations"])
        self.assertFalse(self.profiles["common"]["numeric_functionality_verified"])
        self.assertEqual(self.profiles["common"]["graph_implementation_status"], "not_implemented_in_step1")

    def test_reference_files_have_immutable_identity(self):
        for row in self.references.values():
            with self.subTest(repository=row["repository"]):
                self.assertRegex(row["commit"], r"^[0-9a-f]{40}$")
                self.assertTrue(row["files"])
                for source in row["files"]:
                    self.assertRegex(source["sha256"], r"^[0-9a-f]{64}$")
                    self.assertIn("/" + row["commit"] + "/", source["url"])
                    self.assertTrue(source["url"].endswith("/" + source["path"]))

    def test_kernel_types_stay_equal_to_production_enum(self):
        source = ROOT / "srcs/neuromta/system/software/utils/descriptor.py"
        tree = ast.parse(source.read_text())
        enum = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MeshKernelType")
        names = {target.id for node in enum.body if isinstance(node, ast.Assign)
                 for target in node.targets if isinstance(target, ast.Name)}
        self.assertEqual(names, set(self.profiles["common"]["kernel_types"]))
        self.assertEqual(len(names), 6)

    def test_key_residual_and_bn_order(self):
        row = self.models["key_res8_narrow"]
        stack = row["layer_schedule"]["residual_stack"]
        self.assertEqual(stack["repeats"], 6)
        self.assertEqual(stack["channels"], 19)
        self.assertEqual(stack["residual_add_layers"], [2, 4, 6])
        self.assertEqual(stack["batch_norm_layers"], [1, 2, 3, 4, 5, 6])
        self.assertFalse(stack["bn_affine"])
        self.assertEqual(stack["post_ops"], ["relu", "add_skip_on_even_layer", "batch_norm"])
        pooled = F.avg_pool2d(torch.zeros(1, 19, 98, 40), (4, 3))
        expected = next(stage["shape"] for stage in row["expected_stage_shapes"] if stage["name"] == "pool")
        self.assertEqual(list(pooled.permute(0, 2, 3, 1).shape), expected)

    def test_emformer_segment_coverage_and_state_capacity(self):
        row = self.models["emformer_em24l"]
        kwargs = row["model_kwargs"]
        self.assertEqual((kwargs["num_layers"], kwargs["input_dim"], kwargs["num_heads"]), (24, 512, 8))
        self.assertEqual(kwargs["input_dim"] // kwargs["num_heads"], 64)
        centers = []
        for index, segment in enumerate(row["segments"]):
            start, stop = segment["center"]
            centers.extend(range(start, stop))
            self.assertEqual(stop - start, 32)
            self.assertEqual(segment["right_valid"] + segment["right_padding"], 8)
            self.assertEqual(segment["right_source"][1] - segment["right_source"][0], segment["right_valid"])
            self.assertEqual(segment["past_left_valid"], min(start, 16))
            self.assertEqual(segment["past_memory_valid"], min(index, 4))
        self.assertEqual(centers, list(range(128)))
        self.assertEqual(row["segments"][-1]["right_padding"], 8)
        self.assertEqual(row["state_profile"]["layer_count"], 24)
        self.assertEqual(row["state_profile"]["per_layer"]["left_key"], [1, 16, 512])

    def test_hrvit_six_stage_schedule_and_attention_sharing(self):
        schedule = self.models["hrvit_b1"]["layer_schedule"]
        stages = schedule["stages"]
        self.assertEqual([stage["block_repeats"] for stage in stages],
                         [[1], [1, 1], [1, 1, 6], [1, 1, 6], [1, 1, 6, 2], [1, 1, 2, 2]])
        self.assertEqual(schedule["block_count_per_branch"], [6, 5, 20, 4])
        self.assertEqual(sum(map(sum, (stage["block_repeats"] for stage in stages))), 35)
        self.assertEqual(schedule["window_sizes"], [1, 2, 7, 7])
        self.assertEqual(schedule["branch_half_head_dims"][0], 16)
        self.assertEqual([(row["channels"], row["p"], row["k"]) for row in schedule["DES_factors"]],
                         [(32, 8, 4), (64, 8, 8), (128, 16, 8), (256, 16, 16)])
        self.assertEqual(schedule["qv_projection_output_factor"], 2)
        self.assertTrue(schedule["key_shares_value"])
        self.assertEqual(stages[-1]["output_shapes"],
                         [[1, 56, 56, 32], [1, 28, 28, 64], [1, 14, 14, 128], [1, 7, 7, 256]])

    def test_yolox_neck_sources_and_all_dense_candidates(self):
        row = self.models["yolox_tiny"]
        schedule = row["layer_schedule"]
        self.assertFalse(schedule["depthwise"])
        self.assertEqual(schedule["backbone_csp_repeats"], [1, 3, 3, 1])
        self.assertEqual(schedule["neck_csp_input_channels"], [384, 192, 192, 384])
        self.assertEqual(schedule["neck_bottom_up_concat_sources"],
                         [["downsample_pan_out2", "fpn_out1"], ["downsample_pan_out1", "fpn_out0"]])
        candidates = sum((row["input_shape"][1] // stride) ** 2 for stride in schedule["head_strides"])
        self.assertEqual(row["expected_output_shapes"]["detections"], [1, candidates, 85])
        self.assertEqual(candidates, 3549)
        self.assertTrue(row["decode_in_npu"])
        self.assertIn("nms", row["host_postprocessing"])

    def test_midas_lite3_stages_and_decoder_coordinate_modes(self):
        row = self.models["midas_v21_small"]
        schedule = row["layer_schedule"]
        stages = schedule["encoder_stages"]
        self.assertEqual([stage["repeats"] for stage in stages], [1, 3, 3, 5, 5, 6, 1])
        self.assertEqual([stage["output_channels"] for stage in stages], [24, 32, 48, 96, 136, 232, 384])
        self.assertTrue(all(not stage["se"] for stage in stages))
        self.assertEqual(schedule["encoder_stem_channels"], 32)
        self.assertEqual(schedule["fusion_output_channels"], [256, 128, 64, 64])
        self.assertEqual(row["coordinate_modes"], {"fusion": "bilinear_align_corners", "output_head": "bilinear_half_pixel"})

    def test_planenet_degridding_pyramid_and_export(self):
        row = self.models["planenet"]
        schedule = row["layer_schedule"]
        self.assertEqual([stage["blocks"] for stage in schedule["residual_stages"]], [3, 4, 23, 3])
        self.assertEqual([stage["dilation"] for stage in schedule["residual_stages"]], [1, 1, 2, 4])
        self.assertEqual(schedule["degridding_stem"][0], {"name": "conv1", "kernel": 7, "stride": 1, "channels": 16})
        self.assertEqual(schedule["plane_fc_input_features"], 2048)
        self.assertEqual(schedule["dense_fusion_channels"], 2048 + 4 * 512)
        for kernel, expected in zip(schedule["pyramid_kernel_stride"], [[1, 1], [2, 2], [4, 4], [8, 8]]):
            pooled = F.avg_pool2d(torch.zeros(1, 1, 24, 32), kernel)
            self.assertEqual(list(pooled.shape[-2:]), expected)
        self.assertFalse(row["crf_enabled"])
        self.assertEqual(row["geometry_mode"], "neural_heads_only")
        self.assertEqual(row["public_api"]["return_order"], ["planes", "segmentation_logits", "non_planar_depth"])

    def test_logical_output_bytes_exclude_storage_padding(self):
        for name, row in self.models.items():
            with self.subTest(model=name):
                logical = 2 * sum(math.prod(shape) for shape in row["expected_output_shapes"].values())
                self.assertEqual(row["logical_output_bytes"], logical)
        self.assertEqual(self.models["yolox_tiny"]["logical_output_bytes"], 603330)
        self.assertEqual(self.models["planenet"]["logical_output_bytes"], 1179708)

    def test_first_layer_valid_macs_against_cpu_window_counts(self):
        for name, row in self.models.items():
            for sample in row["work_checks"]:
                with self.subTest(model=name, sample=sample["name"]):
                    if sample["kind"] == "linear":
                        self.assertEqual(sample["macs"], sample["rows"] * sample["input_features"] * sample["output_features"])
                        continue
                    batch, height, width, channels = sample["input_shape"]
                    top, bottom, left, right = sample["padding"]
                    image = F.pad(torch.ones(batch, 1, height, width), (left, right, top, bottom))
                    windows = F.conv2d(image, torch.ones(1, 1, *sample["kernel"]), stride=sample["stride"])
                    self.assertEqual([batch, *windows.shape[-2:], sample["output_channels"]], sample["output_shape"])
                    valid = int(windows.sum()) * channels * sample["output_channels"] // sample["groups"]
                    self.assertEqual(valid, sample["valid_macs"])
                    self.assertLessEqual(valid, sample["dense_macs"])

    def test_nearest_and_bilinear_axis_cases_against_cpu(self):
        for sample in self.contracts["reference_cases"]["axis_sampling"]:
            image = torch.arange(sample["input_size"], dtype=torch.float64).reshape(1, 1, 1, -1)
            size = (1, sample["output_size"])
            nearest = F.interpolate(image, size=size, mode="nearest").flatten()
            self.assertEqual(nearest.tolist(), sample["nearest_asymmetric"])
            for flag, key in ((False, "bilinear_half_pixel_clamped"), (True, "bilinear_align_corners_clamped")):
                result = F.interpolate(image, size=size, mode="bilinear", align_corners=flag).flatten()
                torch.testing.assert_close(result, torch.tensor(sample[key], dtype=torch.float64))
            asymmetric = [min(sample["input_size"] - 1, j * sample["input_size"] / sample["output_size"])
                          for j in range(sample["output_size"])]
            torch.testing.assert_close(torch.tensor(asymmetric, dtype=torch.float64),
                                       torch.tensor(sample["bilinear_asymmetric_clamped"], dtype=torch.float64))

    def test_focus_reference_including_multi_channel_order(self):
        focus = self.contracts["operators"]["S11"]
        self.assertFalse(focus["order_argument"])
        self.assertFalse(focus["order_descriptor_field"])
        self.assertEqual(focus["offsets"], [[0, 0], [1, 0], [0, 1], [1, 1]])
        for key in ("focus_single_channel", "focus_two_channels"):
            sample = self.contracts["reference_cases"][key]
            image = torch.tensor(sample["input_flat"]).reshape(sample["input_shape"])
            result = torch.cat([image[:, dy::2, dx::2, :] for dy, dx in focus["offsets"]], dim=-1)
            self.assertEqual(list(result.shape), sample["output_shape"])
            self.assertEqual(result.flatten().tolist(), sample["expected_flat"])

    def test_pad_and_same_upper_reference_shapes(self):
        sample = self.contracts["reference_cases"]["pad"]
        _, height, width, _ = sample["input_shape"]
        padding = sample["padding"]
        image = torch.ones(1, 1, height, width)
        output = F.pad(image, (*padding[2], *padding[1]), value=sample["value"])
        self.assertEqual(list(output.permute(0, 2, 3, 1).shape), sample["output_shape"])
        self.assertEqual(int(output.sum()), height * width)
        for sample in self.contracts["reference_cases"]["same_upper"]:
            length, stride, dilation = sample["input_size"], sample["stride"], sample["dilation"]
            output_size = math.ceil(length / stride)
            total = max(0, (output_size - 1) * stride + dilation * (sample["kernel"] - 1) + 1 - length)
            self.assertEqual([output_size, total // 2, total - total // 2],
                             [sample["output_size"], sample["before"], sample["after"]])

    def test_compact_operation_parameters_do_not_contain_address_maps(self):
        operators = self.contracts["operators"]
        for key in ("S04", "S05", "S06", "S11"):
            with self.subTest(operator=key):
                self.assertFalse(operators[key]["implemented"])
                self.assertNotIn("tile_addresses", operators[key])
                self.assertNotIn("pixel_map", operators[key])
        self.assertEqual(operators["S11"]["kwargs"], [])
        self.assertEqual(operators["S05"]["kwargs"], ["coordinate_mode"])
        self.assertEqual(operators["S06"]["kwargs"], ["coordinate_mode"])


if __name__ == "__main__":
    unittest.main()
