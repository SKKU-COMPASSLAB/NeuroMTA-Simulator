"""Exercise V1 through the constructor and logs used by current scripts."""

import unittest
from types import SimpleNamespace

import torch

from neuromta.system.hardware.mesh_accelerator import (
    MESH_TILE_COORDS, MeshAccelerator, MeshAcceleratorConfig,
)
from neuromta.system.software.api import (
    MeshDeviceRuntimeContext, mesh_relu, mesh_sdpa, mesh_tensor,
)
from neuromta.system.software.implementation.spatial_v1.spatial import (
    SpatialCompiler, SpatialRuntime, SpatialScheduler,
)


class SpatialV1CompatibilityTest(unittest.TestCase):
    def _device(self):
        config = MeshAcceleratorConfig.medium(
            icnt_mesh_shape=(1, 4),
            ccg_tile_coords=MESH_TILE_COORDS((1, 2), offset=(0, 1)),
            dma_tile_coords=MESH_TILE_COORDS((1, 4), offset=(0, 0), stride=(1, 3)),
        )
        return MeshAccelerator(**config).initialize()

    def test_current_constructor_hook_and_coarse_profile(self):
        device = self._device()
        records = []
        scheduler = SpatialScheduler(
            admission_policy=SimpleNamespace(window_cap=2),
            tensor_modes=("auto",), profile_search=True,
            decision_hook=lambda context, rows: records.extend(rows),
        )
        with MeshDeviceRuntimeContext(
            device=device, default_tile_shape=(32, 32),
            default_dtype=torch.bfloat16,
            runtime=SpatialRuntime(device, scheduler=scheduler),
        ) as context:
            for _ in range(2):
                with context.new_compiler_context(compiler=SpatialCompiler()):
                    mesh_relu(mesh_tensor(32, 32).as_intermediate())
            self.assertEqual(len(context.runtime.run()), 2)
        self.assertTrue(records)
        self.assertTrue(scheduler.profile_log)
        for row in records:
            self.assertIn("core_meshes", row)
            self.assertIn("score", row)
            self.assertIn("scheduler_cpu_seconds", row)
        self.assertTrue(any(row["selected_kernel_ids"]
                            for row in scheduler.profile_log))

    def test_sdpa_uses_supported_mapping_api(self):
        device = self._device()
        with MeshDeviceRuntimeContext(
            device=device, default_tile_shape=(32, 32),
            default_dtype=torch.bfloat16,
            runtime=SpatialRuntime(device, scheduler=SpatialScheduler()),
        ) as context:
            with context.new_compiler_context(compiler=SpatialCompiler()):
                q = mesh_tensor(1, 1, 32, 32, tile_shape=(1, 1, 32, 32)).as_intermediate()
                k = mesh_tensor(1, 1, 32, 32, tile_shape=(1, 1, 32, 32)).to_device_memory()
                v = mesh_tensor(1, 1, 32, 32, tile_shape=(1, 1, 32, 32)).to_device_memory()
                mesh_sdpa(q, k, v, is_causal=True)
            self.assertEqual(len(context.runtime.run()), 1)


if __name__ == "__main__":
    unittest.main()
