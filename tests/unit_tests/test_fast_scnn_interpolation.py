"""FastSCNN sampling and direct final-output writes without a DRAM copy."""

import unittest
from unittest.mock import patch

import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.api import MeshDeviceRuntimeContext, mesh_tensor
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from neuromta.system.software.nn.fast_scnn import FastSCNN
from neuromta.system.software.utils import runtime_utils
from neuromta.system.software.utils.descriptor import MeshKernelType, MeshMemoryType
from scripts.dac2027.common.device_setup import create_device, workload_device_options
from scripts.dac2027.common.workload import adas


class FastSCNNInterpolationTest(unittest.TestCase):
    def test_full_resolution_road_graph_ends_with_interpolation_into_dram(self):
        config = adas.Config(ccg_ops_per_seconds="512GOPS", dma_ch_per_instance=2)
        device = create_device(**workload_device_options(config)).initialize()
        runtime = sequential.SequentialRuntime(device)
        with MeshDeviceRuntimeContext(device, (32,32), torch.bfloat16, runtime) as context:
            with context.new_compiler_context(sequential.SequentialCompiler()):
                outputs = adas.build_workload("road.seg", config)
                raw = tuple(context.compiler._kernels)

        self.assertEqual(len(outputs), 1)
        output = outputs[0]
        self.assertEqual(output.shape, (1,1024,2048,19))
        self.assertEqual(output.preferred_mem, MeshMemoryType.DEVICE_MEMORY)
        resizes = [kernel for kernel in raw if kernel.get_kwargs("operation") == "bilinear_resize"]
        self.assertEqual(len(resizes), 6)
        self.assertTrue(all(kernel.get_required_kwargs("coordinate_mode") == "align_corners" for kernel in resizes))
        self.assertIs(raw[-1], resizes[-1])
        self.assertIs(raw[-1].output_tensors[0], output)
        self.assertFalse(any(output in kernel.input_tensors for kernel in raw))
        self.assertTrue(all(tensor.preferred_mem == MeshMemoryType.LOCAL_CACHE
                            for kernel in resizes[:-1] for tensor in kernel.output_tensors))

        workload = runtime.workloads[0].compiled_workload
        final = tuple(workload.kernel_stats_map.values())[-1]
        self.assertEqual(final.kernel_desc.kernel_type, MeshKernelType.ELEMENTWISE)
        self.assertEqual(final.kernel_desc.get_required_kwargs("operation"), "bilinear_resize")
        self.assertIs(final.kernel_desc.output_tensors[0], output)
        self.assertGreater(final.compiled_plan.group_count, 0)

    def test_materialized_resize_writes_each_output_tile_once_in_four_runtimes(self):
        for compiler_type, runtime_type in (
                (sequential.SequentialCompiler, sequential.SequentialRuntime),
                (preemptive.PreemptiveCompiler, preemptive.PreemptiveRuntime),
                (virtual.VirtualCompiler, virtual.VirtualRuntime),
                (spatial.SpatialCompiler, spatial.SpatialRuntime)):
            with self.subTest(runtime=runtime_type.__name__):
                device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
                runtime = runtime_type(device)
                with MeshDeviceRuntimeContext(device, (32,32), torch.bfloat16, runtime) as context:
                    with context.new_compiler_context(compiler_type()):
                        source = mesh_tensor(1,4,8,19)
                        output = FastSCNN._resize(source, 32, 64).to_device_memory()

                transfers = []
                build = runtime_utils.build_mesh_kernel

                def capture(*args, **kwargs):
                    kernel = build(*args, **kwargs)
                    transfers.extend(kernel.iter_transfers())
                    return kernel

                with patch.object(runtime_utils, "build_mesh_kernel", side_effect=capture):
                    self.assertEqual(runtime.run(collect_jobs=False), 1)

                dma_ids = set(runtime._device_rt_context.dma_tile_ids)
                self.assertEqual(sum(size for src,dst,size in transfers if src in dma_ids), 0)
                self.assertEqual(sum(size for src,dst,size in transfers if dst in dma_ids),
                                 output.get_n_tiles() * output.get_tile_size())
                self.assertEqual(len(runtime.workloads[0].kernel_log), 1)


if __name__ == "__main__":
    unittest.main()
