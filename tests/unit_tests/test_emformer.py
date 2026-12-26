"""Emformer graph, streaming cache, static layout, and runtime contracts."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import MeshDeviceRuntimeContext, mesh_tensor
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
from neuromta.system.software.nn.emformer import Emformer
from neuromta.system.software.utils import compiler_lib as lib
from neuromta.system.software.utils.descriptor import MeshKernelType, MeshMemoryType
from neuromta.system.software.utils.runtime_utils import _map_command_groups
from scripts.experiments.common.runtime_setup import create_runtime
from tests.compiler_lib_tests.test_elementwise_plan import target


def tiny_options(**overrides):
    options = dict(input_dim=8, num_layers=2, num_heads=2, ffn_dim=16, segment_length=3,
                   left_context_length=2, right_context_length=1, max_memory_size=2)
    return dict(options, **overrides)


def attention_mask(descriptor):
    """Expand the model's constant-pattern metadata for a CPU contract check."""
    p = descriptor._test_params
    m, r, l, c = (p[key] for key in ("memory_tokens", "right_tokens", "left_tokens", "center_tokens"))
    mask = np.zeros((r + c + p["summary_queries"], m + r + l + c), dtype=bool)
    mask[:, m + p["right_valid"]:m + r] = True
    mask[:, m + r + l + p["center_valid"]:] = True
    if p["summary_queries"]:
        mask[-1, :m] = True
    return mask


class EmformerGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parents[1] / "fixtures/nn/ar_assistant_profiles.json"
        cls.profile = json.loads(path.read_text())["models"]["emformer_em24l"]
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        cls.runtime = SequentialRuntime(cls.device)
        with MeshDeviceRuntimeContext(cls.device, (32, 32), torch.bfloat16, cls.runtime) as context:
            with context.new_compiler_context(SequentialCompiler()):
                cls.model = Emformer(**cls.profile["model_kwargs"])
                cls.output, cls.state = cls.model.forward(mesh_tensor(*cls.profile["input_shape"]).to_device_memory())
                cls.output.to_device_memory()
                cls.raw = tuple(context.compiler._kernels)
        cls.workload = cls.runtime.workloads[0].compiled_workload

    def test_default_profile_shapes_layers_and_work(self):
        self.assertEqual(self.output.shape, tuple(self.profile["expected_output_shapes"]["features"]))
        self.assertEqual(self.output.get_size(), self.profile["logical_output_bytes"])
        self.assertEqual(len(self.model.layers), 24)
        for stage in self.profile["expected_stage_shapes"]:
            self.assertEqual(self.model._test_params["stage_shapes"][stage["name"]], tuple(stage["shape"]))
        for layer in self.model.layers:
            self.assertEqual(layer["query"]["weight"].shape, (512, 512))
            self.assertEqual(layer["key_value"]["weight"].shape, (1024, 512))
            self.assertEqual(layer["ffn_in"]["weight"].shape, (2048, 512))
            self.assertEqual(layer["ffn_out"]["weight"].shape, (512, 2048))
        query = next(k for k in self.raw if len(k.input_tensors) > 1 and k.input_tensors[1] is self.model.layers[0]["query"]["weight"])
        self.assertEqual(lib.kernel_work_and_io(query)[0], self.profile["work_checks"][0]["macs"])

    def test_four_segment_attention_and_cached_key_value_reuse(self):
        segments = self.model._test_params["segments"]
        attention = [k for k in self.raw if k.kernel_type == MeshKernelType.SDPA]
        self.assertEqual(len(attention), 96)
        for index, (actual, expected) in enumerate(zip(segments, self.profile["segments"])):
            self.assertEqual(actual["position"], expected["center"][0])
            for name in ("right_valid", "past_left_valid", "past_memory_valid"):
                self.assertEqual(actual[name], expected[name])
            for kernel in attention[index * 24:(index + 1) * 24]:
                self.assertEqual(kernel.input_tensors[0].shape, (1, 8, expected["attention_query_tokens"], 64))
                self.assertEqual(kernel.input_tensors[1].shape, (1, 8, expected["attention_key_tokens"], 64))
                self.assertIs(kernel.input_tensors[3], actual["mask"])
        # K/V projections never include cached left context; these keys already exist.
        for layer in self.model.layers:
            projections = [k for k in self.raw if len(k.input_tensors) > 1 and k.input_tensors[1] is layer["key_value"]["weight"]]
            self.assertEqual([k.input_tensors[0].shape[1] for k in projections], [40, 41, 42, 43])

    def test_summary_memory_mask_and_persistent_capacity(self):
        for segment in self.model._test_params["segments"]:
            mask = attention_mask(segment["mask"])
            p = segment["mask"]._test_params
            self.assertFalse(mask.all(axis=1).any())
            self.assertTrue(mask[-1, :p["memory_tokens"]].all())
            self.assertFalse(mask[:-1, :p["memory_tokens"]].any())
            if not p["right_valid"]:
                self.assertTrue(mask[:, p["memory_tokens"]:p["memory_tokens"] + 8].all())
        self.assertEqual((self.state.position, self.state.left_valid, self.state.memory_valid), (128, 16, 4))
        for layer in self.state.layers:
            for name in ("memory", "left_key", "left_value"):
                self.assertEqual(layer[name].shape, tuple(self.profile["state_profile"]["per_layer"][name]))
            self.assertEqual(layer["past_length"].shape, (1,))
            self.assertEqual(layer["past_length"].dtype, torch.int32)
        self.assertTrue(all(t.is_persistent and t.preferred_mem == MeshMemoryType.DEVICE_MEMORY for t in self.state.storage_descriptors))
        self.assertEqual(len({t.persistent_state_id for t in self.state.storage_descriptors}), 24 * 4)
        state_roots = set(self.state.storage_descriptors)
        for action in self.workload.main_actions:
            for tensor_id in action.release_tensor_ids:
                self.assertNotIn(self.workload.get_tensor_stats(tensor_id).tensor_desc, state_roots)

    def test_full_graph_mapping_and_geometry_without_reindex_enumeration(self):
        mesh = self.device.get_ccg_tile_mesh()
        with patch.object(lib.ReindexProgram, "samples", side_effect=AssertionError("sample enumeration during mapping")), patch.object(lib.ReindexProgram, "materialize", side_effect=AssertionError("materialization during mapping")):
            for stats in self.workload.kernel_stats_map.values():
                height, width = stats.preferred_ccg_mesh_shape
                placements = [SimpleNamespace(is_placed=True, mem_type=MeshMemoryType.DEVICE_MEMORY) for _ in stats.kernel_desc.input_tensors]
                assignment = _map_command_groups(stats, mesh[:height, :width], placements)
                self.assertEqual(sorted(g for groups in assignment.values() for g in groups), list(range(stats.compiled_plan.group_count)))
                for group in (0, stats.compiled_plan.group_count - 1):
                    stats.compiled_plan.estimate_group_traffic(group)


class EmformerStreamingTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.medium(ccg_ops_per_seconds=4_000_000_000_000)).initialize()
        self.runtime = SequentialRuntime(self.device)

    def test_tail_steady_state_reset_and_stream_isolation(self):
        with MeshDeviceRuntimeContext(self.device, (4, 4), torch.bfloat16, self.runtime) as context:
            with context.new_compiler_context(SequentialCompiler()):
                model = Emformer(**tiny_options())
                first, second = model.init_state(), model.init_state()
                ids = {t.persistent_state_id for t in first.storage_descriptors}
                self.assertFalse(ids.intersection(t.persistent_state_id for t in second.storage_descriptors))
                output, returned = model.forward(mesh_tensor(1, 8, 8), first)
                self.assertIs(returned, first)
                self.assertEqual(output.shape, (1, 8, 8))
                self.assertEqual([(s["center_valid"], s["right_valid"]) for s in model._test_params["segments"]], [(3, 1), (3, 1), (2, 0)])
                partial = model._test_params["segments"][-1]["mask"]
                self.assertTrue(attention_mask(partial)[:, -1].all())
                summaries = [k for k in context.compiler._kernels if k.kernel_type == MeshKernelType.REDUCTION and k.input_tensors[0].shape[:2] == (1, 8)]
                self.assertEqual([k.input_tensors[0].shape[-1] for k in summaries], [3] * 6 + [2] * 3)
                self.assertEqual((first.position, first.left_valid, first.memory_valid), (8, 2, 2))
                model.infer(mesh_tensor(1, 4, 8), first)
                self.assertEqual((model._test_params["segments"][-1]["past_left_valid"], model._test_params["segments"][-1]["past_memory_valid"]), (2, 2))
                model.infer(mesh_tensor(1, 4, 8), second)
                self.assertEqual((second.position, first.position), (3, 11))
                first.reset()
                start = len(context.compiler._kernels)
                model.infer(mesh_tensor(1, 4, 8), first)
                self.assertEqual((model._test_params["segments"][-1]["past_left_valid"], model._test_params["segments"][-1]["past_memory_valid"]), (0, 0))
                # No uninitialized/stale persistent tensor is read by a cold segment.
                written = set()
                for kernel in context.compiler._kernels[start:]:
                    for tensor in kernel.input_tensors:
                        if tensor.is_persistent:
                            self.assertIn(tensor, written)
                    written.update(t for t in kernel.output_tensors if t.is_persistent)

    def test_incoming_lower_layer_memory_is_stored(self):
        with MeshDeviceRuntimeContext(self.device, (4, 4), torch.bfloat16, self.runtime) as context:
            with context.new_compiler_context(SequentialCompiler()):
                model = Emformer(**tiny_options(num_layers=3))
                original = model._cache_tail
                memory_inputs = []
                state = model.init_state()
                memory_stores = {layer["memory"] for layer in state.layers}
                def capture(previous, current, valid, capacity):
                    if previous in memory_stores:
                        memory_inputs.append(current)
                    return original(previous, current, valid, capacity)
                with patch.object(model, "_cache_tail", side_effect=capture):
                    model.infer(mesh_tensor(1, 4, 8), state)
                raw = context.compiler._kernels
                producers = {tensor: index for index, kernel in enumerate(raw) for tensor in kernel.output_tensors}
                queries = [index for index, kernel in enumerate(raw) if len(kernel.input_tensors) > 1 and any(kernel.input_tensors[1] is layer["query"]["weight"] for layer in model.layers)]
                self.assertLess(producers[memory_inputs[0]], queries[0])
                for index in (1, 2):
                    self.assertLess(queries[index - 1], producers[memory_inputs[index]])
                    self.assertLess(producers[memory_inputs[index]], queries[index])
                # Current-layer output memory feeds only the next layer, not itself.
                self.assertEqual(len(set(memory_inputs)), 3)

    def test_cache_tail_exact_coordinates_across_groups(self):
        with MeshDeviceRuntimeContext(self.device, (4, 4), torch.bfloat16, self.runtime) as context:
            with context.new_compiler_context(SequentialCompiler()):
                model = Emformer(**tiny_options())
                previous, current = mesh_tensor(2, 5, 8), mesh_tensor(2, 2, 8)
                start = len(context.compiler._kernels)
                output = model._cache_tail(previous, current, 4, 5)
                raw = context.compiler._kernels[start:]
                values = {previous: np.arange(80).reshape(2, 5, 8), current: np.arange(32).reshape(2, 2, 8) + 100}
                for kernel in raw:
                    plan = lib.compile_kernel_plan(kernel, target())
                    program = plan.programs[0]
                    result = np.zeros(kernel.output_tensors[0].shape)
                    for coord in np.ndindex(result.shape):
                        result[coord] = sum(values[kernel.input_tensors[index]][source] * weight for index, source, weight in program.samples(coord))
                    values[kernel.output_tensors[0]] = result
                np.testing.assert_array_equal(values[output], np.concatenate((values[previous][:, -3:], values[current]), axis=1))

    def test_context_free_variant_and_validation(self):
        with MeshDeviceRuntimeContext(self.device, (4, 4), torch.bfloat16, self.runtime) as context:
            with context.new_compiler_context(SequentialCompiler()):
                model = Emformer(**tiny_options(left_context_length=0, right_context_length=0, max_memory_size=0))
                output, state = model.forward(mesh_tensor(2, 7, 8))
                self.assertEqual(output.shape, (2, 7, 8))
                self.assertEqual((state.left_valid, state.memory_valid), (0, 0))
                self.assertEqual(len(state.storage_descriptors), 2)
                self.assertTrue(all(layer["memory"] is None for layer in state.layers))
                with self.assertRaises(ValueError):
                    model.infer(mesh_tensor(2, 4, 8))
                other = Emformer(**tiny_options())
                for kwargs in ({"center_valid": 0}, {"right_valid": 2}, {"center_valid": 2, "right_valid": 1}):
                    with self.assertRaises(ValueError):
                        other.infer(mesh_tensor(1, 4, 8), **kwargs)
                with self.assertRaises(ValueError):
                    other.infer(mesh_tensor(1, 4, 8), state)
                for kwargs in ({"num_heads": 3}, {"tanh_on_mem": True}, {"dropout": 0.1}, {"activation": "unknown"}):
                    with self.assertRaises(ValueError):
                        Emformer(**tiny_options(**kwargs))


class EmformerExecutionTest(unittest.TestCase):
    def test_three_segments_in_all_four_schedulers(self):
        for scheduler in ("sequential", "preemptive", "virtual", "spatial"):
            with self.subTest(scheduler=scheduler):
                device = MeshAccelerator(**MeshAcceleratorConfig.medium(ccg_ops_per_seconds=4_000_000_000_000)).initialize()
                compiler_type, runtime, domains = create_runtime(device, scheduler)
                with MeshDeviceRuntimeContext(device, (4, 4), torch.bfloat16, runtime) as context:
                    domain = domains[0].domain_id if domains else None
                    with context.new_compiler_context(compiler_type(), domain_id=domain):
                        model = Emformer(**tiny_options())
                        output, state = model.forward(mesh_tensor(2, 8, 8).to_device_memory())
                        self.assertEqual(output.shape, (2, 8, 8))
                        output.to_device_memory()
                expected = len(runtime.workloads[0].compiled_workload.kernel_stats_map)
                self.assertEqual(runtime.run(collect_jobs=False), expected)
                self.assertEqual(len(runtime.persistent_state_placements), 8)
                self.assertEqual(state.position, 8)

    def test_dependent_calls_reuse_fixed_state_placements(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.medium(ccg_ops_per_seconds=4_000_000_000_000)).initialize()
        compiler_type, runtime, _ = create_runtime(device, "spatial")
        with MeshDeviceRuntimeContext(device, (4, 4), torch.bfloat16, runtime) as context:
            with context.new_compiler_context(compiler_type(), workload_id="segment0"):
                model = Emformer(**tiny_options(num_layers=1))
                output, state = model.infer(mesh_tensor(1, 4, 8).to_device_memory())
                output.to_device_memory()
            with context.new_compiler_context(compiler_type(), workload_id="segment1", dependent_workload_ids=("segment0",)):
                output, same = model.infer(mesh_tensor(1, 4, 8).to_device_memory(), state)
                output.to_device_memory()
                self.assertIs(same, state)
        expected = sum(len(workload.compiled_workload.kernel_stats_map) for workload in runtime.workloads)
        self.assertEqual(runtime.run(collect_jobs=False), expected)
        self.assertEqual(len(runtime.persistent_state_placements), 4)
        self.assertEqual(state.position, 6)


if __name__ == "__main__":
    unittest.main()
