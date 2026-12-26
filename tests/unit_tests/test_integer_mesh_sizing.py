"""Integer preferred shapes must survive compile, remap, and real execution."""

import math
import unittest

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig, MESH_TILE_COORDS
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
from neuromta.system.software.implementation.preemptive import PreemptiveCompiler, PreemptiveRuntime
from neuromta.system.software.implementation.virtual import VirtualCompiler, VirtualRuntime
from neuromta.system.software.implementation.spatial import SpatialCompiler, SpatialRuntime, SpatialScheduler
from neuromta.system.software.utils.compiler_lib import runtime_mesh_shapes, _shape_key
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_LINEAR
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


def device():
    return MeshAccelerator(**MeshAcceleratorConfig.medium(
        icnt_mesh_shape=(6,5), ccg_tile_coords=MESH_TILE_COORDS((6,4),offset=(0,1)),
        dma_tile_coords=[(0,0)])).initialize()


def kernel(shape=(96,128)):
    source=MeshTensorDescriptor(shape,(32,32),torch.bfloat16).to_device_memory()
    target=MeshTensorDescriptor(shape,(32,32),torch.bfloat16).to_device_memory()
    return MESH_KERNEL_ELEMENTWISE(source,target)


class IntegerMeshSizingTest(unittest.TestCase):
    def test_full_integer_domain_and_nine_work_items(self):
        hardware=device(); desc=MeshDeviceDescriptor(hardware)
        for shape,expected in (((256,128),(6,4)),((96,96),(3,3))):
            compiler=SpatialCompiler(sizing_policy='largest_useful'); compiler.add_kernel(kernel(shape))
            stats=compiler.compile(desc).get_kernel_stats('kernel.0')
            self.assertEqual(stats.preferred_ccg_mesh_shape,expected)
            self.assertEqual(stats.fixed_core_count,math.prod(expected))
        self.assertEqual(runtime_mesh_shapes(stats,9,(6,4))[0],(3,3))
        compiler=SpatialCompiler(manual_ccg_tile_mesh=hardware.get_ccg_tile_mesh()[:5,:3])
        compiler.add_kernel(kernel((160,96)))
        stats=compiler.compile(desc).get_kernel_stats('kernel.0')
        self.assertEqual(stats.preferred_ccg_mesh_shape,(5,3))
        self.assertEqual(runtime_mesh_shapes(stats,15,(6,4))[0],(5,3))
        for invalid in ((True,3),(0,3),(-1,3),(2.5,3),(2,),(8,4)):
            with self.subTest(shape=invalid),self.assertRaises(ValueError):
                stats.configure_mapping(invalid,compiled_plan=stats.compiled_plan)
        stats.configure_mapping((np.int64(5),np.int64(3)),compiled_plan=stats.compiled_plan)
        self.assertEqual(stats.preferred_ccg_mesh_shape,(5,3))

    def test_dataflow_ranking_accepts_non_power_of_two_candidates(self):
        source=MeshTensorDescriptor((96,1024),(32,32),torch.bfloat16)
        weight=MeshTensorDescriptor((160,1024),(32,32),torch.bfloat16)
        out=MeshTensorDescriptor((96,160),(32,32),torch.bfloat16)
        op=MESH_KERNEL_LINEAR(source,weight,out)
        # Same-area alternatives remain dataflow-ranked, even with odd axes.
        self.assertLess(_shape_key(op,(3,5),(3,5),(6,8)),_shape_key(op,(5,3),(3,5),(6,8)))

    def test_all_runtimes_execute_an_odd_preferred_shape(self):
        for compiler_type,runtime_type in ((SequentialCompiler,SequentialRuntime),
                (PreemptiveCompiler,PreemptiveRuntime),(VirtualCompiler,VirtualRuntime),
                (SpatialCompiler,SpatialRuntime)):
            with self.subTest(runtime=runtime_type.__name__):
                hardware=device(); mesh=hardware.get_ccg_tile_mesh()[:3,:3]
                compiler=compiler_type(manual_ccg_tile_mesh=mesh)
                compiler.add_kernel(kernel((96,96)))
                workload=compiler.compile(MeshDeviceDescriptor(hardware))
                if runtime_type is VirtualRuntime:
                    domain=MeshSchedulingDomain('odd',mesh,tuple(hardware.global_context.config.dma_tile_ids))
                    runtime=runtime_type(hardware,instances=(domain,),require_full_coverage=False)
                elif runtime_type is SpatialRuntime:
                    runtime=runtime_type(hardware,scheduler=SpatialScheduler(resize_threshold=1))
                else:
                    runtime=runtime_type(hardware)
                runtime.submit(workload,workload_id='odd')
                self.assertEqual(runtime.run(collect_jobs=False),1)
                self.assertEqual(runtime.workloads[0].kernel_log[0].placement.core_mesh.shape,(3,3))
                self.assertTrue(all(runtime._device_rt_context.ccg_kernel_vacancy.values()))

    def test_all_families_materialize_on_three_cores(self):
        from materialized_plan_validation import cases
        for name in ('linear','conv2d','sdpa','elementwise','reduction','memcopy'):
            with self.subTest(kernel=name):
                hardware=device()
                compiler=SpatialCompiler(manual_ccg_tile_mesh=hardware.get_ccg_tile_mesh()[:3,:1])
                compiler.add_kernel(cases()[name]())
                workload=compiler.compile(MeshDeviceDescriptor(hardware))
                runtime=SpatialRuntime(hardware)
                runtime.submit(workload)
                self.assertEqual(runtime.run(collect_jobs=False),1)
                self.assertEqual(runtime.workloads[0].kernel_log[0].placement.core_mesh.shape,(3,1))
                self.assertTrue(all(runtime._device_rt_context.ccg_kernel_vacancy.values()))

    def test_virtual_domain_target_compile_uses_all_24_tiles(self):
        from functools import partial
        from unittest.mock import patch
        from neuromta.system.software.api import MeshDeviceRuntimeContext, mesh_tensor, mesh_add, mesh_store
        from neuromta.system.software.utils.compiler_lib import select_kernel_mapping
        from neuromta.system.software.utils.descriptor import MeshMemoryType
        hardware=device(); mesh=hardware.get_ccg_tile_mesh()
        domain=MeshSchedulingDomain('whole',mesh,tuple(hardware.global_context.config.dma_tile_ids))
        runtime=VirtualRuntime(hardware,instances=(domain,))
        with patch('neuromta.system.software.utils.compiler.select_kernel_mapping',partial(select_kernel_mapping,sizing_policy='largest_useful')):
            with MeshDeviceRuntimeContext(hardware,runtime=runtime,default_tile_shape=(32,32),default_dtype=torch.bfloat16) as context:
                with context.new_compiler_context(VirtualCompiler(),domain_id='whole'):
                    x=mesh_tensor(256,128,preferred_mem=MeshMemoryType.DEVICE_MEMORY)
                    mesh_store(mesh_add(x,1),mesh_tensor(256,128,preferred_mem=MeshMemoryType.DEVICE_MEMORY))
        self.assertEqual(runtime.workloads[0].compiled_workload.get_kernel_stats('kernel.0').preferred_ccg_mesh_shape,(6,4))
        runtime.run(collect_jobs=False)
        self.assertEqual(runtime.workloads[0].kernel_log[0].placement.core_mesh.shape,(6,4))


if __name__=='__main__':
    unittest.main()
