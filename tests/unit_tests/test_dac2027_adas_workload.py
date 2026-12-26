"""ADAS model selection, decoded batch export, and shared runtime integration."""

import unittest

import torch

from neuromta.system.software.api import MeshDeviceRuntimeContext
from neuromta.system.software.utils.descriptor import MeshMemoryType, MeshKernelType
from scripts.dac2027.common.device_setup import create_device, workload_device_options
from scripts.dac2027.common.runtime_setup import create_runtime
from scripts.dac2027.common.workload import adas, load_workload_config


class ADASWorkloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config, _ = load_workload_config("adas")
        device = create_device(**workload_device_options(cls.config)).initialize()
        compiler, runtime, _ = create_runtime(device, "sequential")
        cls.outputs = {}
        with MeshDeviceRuntimeContext(device, (32,32), torch.bfloat16, runtime) as context:
            for kind in ("object.det", "driver.monitor"):
                with context.new_compiler_context(compiler(), workload_id=kind):
                    cls.outputs[kind] = adas.build_workload(kind, cls.config)
        cls.workloads = {state.workload_id: state.compiled_workload for state in runtime.workloads}

    def test_default_config_and_metadata_describe_dense_decoded_output(self):
        metadata = self.config.metadata()
        self.assertEqual(adas.Config().object_width, .375)
        self.assertEqual(self.config.object_width, .375)
        self.assertEqual(metadata["models"], {"object.det": "YOLOXTiny", "road.seg": "FastSCNN",
                                               "driver.monitor": "MobileNetV3Large"})
        self.assertEqual(metadata["output_shapes"]["object.det"], ((4,3549,15),))
        self.assertEqual(metadata["output_shapes"]["driver.monitor"], (1,4))
        self.assertIn("including YOLOX box decoding", metadata["boundary"])
        self.assertIn("NMS excluded", metadata["boundary"])
        requests = adas.build_requests(self.config)
        self.assertEqual([r["workload_kind"] for r in requests], list(adas.WORKLOADS))
        self.assertTrue(all(r["arrival_ms"] == 0 for r in requests))

    def test_real_od_is_tiny_with_four_images_and_one_dram_output(self):
        outputs = self.outputs["object.det"]
        self.assertIsInstance(outputs, tuple)
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0].shape, (4,3549,15))
        self.assertEqual(outputs[0].preferred_mem, MeshMemoryType.DEVICE_MEMORY)
        kernels = [stats.kernel_desc for stats in self.workloads["object.det"].kernel_stats_map.values()]
        convolutions = [k for k in kernels if k.kernel_type == MeshKernelType.CONV2D
                        and k.get_kwargs("operation") == "conv2d"]
        self.assertEqual(convolutions[0].input_tensors[1].shape, (3,3,24,12))
        self.assertTrue(all(k.get_required_kwargs("groups") == 1 for k in convolutions))
        self.assertTrue(all("YOLOXTiny:" in k.input_tensors[1].parameter_id for k in convolutions))
        self.assertEqual(sum(k.get_kwargs("operation") == "nearest_resize" for k in kernels), 2)
        self.assertIs(kernels[-1].output_tensors[0], outputs[0])

    def test_real_dm_uses_large_classifier_and_preserves_four_classes(self):
        output = self.outputs["driver.monitor"]
        self.assertEqual(output.shape, (1,4))
        self.assertEqual(output.preferred_mem, MeshMemoryType.DEVICE_MEMORY)
        kernels = [stats.kernel_desc for stats in self.workloads["driver.monitor"].kernel_stats_map.values()]
        convolutions = [k for k in kernels if k.kernel_type == MeshKernelType.CONV2D
                        and k.get_kwargs("operation") == "conv2d"]
        self.assertTrue(all("MobileNetV3Large:" in k.input_tensors[1].parameter_id for k in convolutions))
        weights = {k.input_tensors[1].shape for k in convolutions}
        self.assertIn((1,1,1280,960), weights)
        self.assertIn((1,1,4,1280), weights)

    def test_three_real_tasks_complete_in_four_runtimes(self):
        config = adas.Config(object_image_size=32, road_image_size=(192,192), driver_image_size=32,
                             ccg_ops_per_seconds="512GOPS")
        for name in ("sequential", "preemptive", "virtual", "spatial"):
            with self.subTest(scheduler=name):
                device = create_device(**workload_device_options(config)).initialize()
                compiler, runtime, domains = create_runtime(device, name, domain_size_ratio=config.domain_size_ratio,
                                                            domain_ids=adas.WORKLOADS)
                outputs = {}
                with MeshDeviceRuntimeContext(device, (32,32), torch.bfloat16, runtime) as context:
                    for request in adas.build_requests(config):
                        kind = request["workload_kind"]
                        domain = domains[request["domain_index"]].domain_id if domains else None
                        with context.new_compiler_context(compiler(), workload_id=kind, domain_id=domain):
                            outputs[kind] = adas.build_workload(kind, config)
                self.assertEqual(outputs["object.det"][0].shape, config.metadata()["output_shapes"]["object.det"][0])
                self.assertEqual(outputs["road.seg"][0].shape, (1,192,192,19))
                self.assertEqual(outputs["driver.monitor"].shape, (1,4))
                count = sum(len(state.compiled_workload.kernel_stats_map) for state in runtime.workloads)
                self.assertEqual(runtime.run(collect_jobs=False), count)
                self.assertTrue(all(state.is_completed for state in runtime.workloads))


if __name__ == "__main__":
    unittest.main()
