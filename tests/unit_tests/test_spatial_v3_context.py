"""Actual-event state invariants for the V3 spatial scheduler foundation."""

import unittest

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext,
)
from neuromta.system.software.implementation.spatial_v3.spatial_utils import (
    ActiveResourceScope, SpatialResourceSpec, snapshot_base_context,
)
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor, TensorPlacementDescriptor, MeshMemoryType
from neuromta.system.software.utils.compiler import MeshDeviceCompiledTensorStats
from neuromta.system.software.utils.scheduler import MeshSchedulingContext


class _PlacedTensor(MeshDeviceCompiledTensorStats):
    def __init__(self, tile_id, address):
        super().__init__(MeshTensorDescriptor((32,), (32,), torch.bfloat16))
        self.place(TensorPlacementDescriptor(MeshMemoryType.LOCAL_CACHE,
            (tile_id,), (0,), 0, address, 64, 64, 1, 1, extent_bytes=64))


class SpatialV3ContextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()

    def setUp(self):
        self.runtime = MeshAcceleratorRuntimeContext(self.device)
        self.spec = SpatialResourceSpec.from_runtime(self.runtime)
        self.a_tile, self.b_tile, self.c_tile = self.spec.ccg_tile_ids[:3]
        self.a_tensor = _PlacedTensor(self.a_tile, 1024)
        self.b_tensor = _PlacedTensor(self.b_tile, 2048)
        self.persistent_tensor = _PlacedTensor(self.spec.dma_tile_ids[0], 4096)
        self.a = self._scope("A", self.a_tile, self.a_tensor, 100)
        self.b = self._scope("B", self.b_tile, self.b_tensor, 200)
        self.runtime.ccg_kernel_vacancy[self.a_tile] = False
        self.runtime.ccg_kernel_vacancy[self.b_tile] = False

    def _scope(self, name, tile, tensor, byte_count):
        noc = np.zeros(self.spec.noc_valid_links.shape)
        noc[0, 0, 2] = byte_count
        dma = np.zeros(len(self.spec.dma_service_ids))
        dma[0] = byte_count
        return ActiveResourceScope.from_dispatch(name, np.array([[tile]]), 1000, noc, dma,
                                                 tensor_stats=(tensor,))

    def _snapshot(self, scopes):
        return snapshot_base_context(
            self.runtime,
            MeshSchedulingContext(self.device.timestamp, (), tuple(scopes)),
            scopes,
            committed_tensor_stats=(self.a_tensor, self.b_tensor),
            persistent_state_placements={"state": self.persistent_tensor},
        )

    def test_physical_resource_indexing_and_capacity(self):
        noc = self.device.icnt_context.config
        memory = self.device.mem_context
        self.assertFalse(self.spec.noc_valid_links[0, 0, 0])
        self.assertTrue(self.spec.noc_valid_links[0, 0, 1])
        self.assertTrue(self.spec.noc_valid_links[0, 0, 2])
        self.assertFalse(self.spec.noc_valid_links[0, 0, 3])
        self.assertTrue(self.spec.noc_valid_links[0, 1, 3])
        expected_link_rate = (noc.flit_size * noc.lightweight_flits_per_cycle_per_channel
                              * noc.subnets * self.spec.clock_hz)
        self.assertEqual(self.spec.noc_link_bytes_per_second, expected_link_rate)
        self.assertAlmostEqual(float(self.spec.dma_bytes_per_second.sum()),
                               memory.peak_bandwidth_per_cycle * self.spec.clock_hz)
        self.assertEqual(set(self.spec.dma_tile_to_service), set(self.spec.dma_tile_ids))
        self.assertTrue(self.spec.dma_writes_can_outlive_job)
        with self.assertRaises(ValueError):
            self.spec.noc_valid_links[0, 0, 0] = True

    def test_replacement_keeps_other_execution_and_live_tensor(self):
        base = self._snapshot({"A": self.a, "B": self.b})
        after_a = base.retire_observed_resources(
            completed_execution_ids=("A",), retired_transfer_ids=("A",),
            released_tensor_stats=(self.a_tensor,),
        )
        self.assertEqual(set(after_a.active_scopes), {"B"})
        self.assertEqual(after_a.active_scopes["B"].noc_bytes[0, 0, 2], 200)
        self.assertIn(self.b_tensor, after_a.tensor_inventory)
        self.assertTrue(after_a.ccg_vacancy[self.a_tile])
        self.assertFalse(after_a.ccg_vacancy[self.b_tile])

        # Runtime has retired A and admitted C; B's footprint stays fixed.
        self.runtime.ccg_kernel_vacancy[self.a_tile] = True
        self.runtime.ccg_kernel_vacancy[self.c_tile] = False
        c = self._scope("C", self.c_tile, _PlacedTensor(self.c_tile, 3072), 300)
        next_base = self._snapshot({"B": self.b, "C": c})
        self.assertEqual(next_base.active_scopes["B"].noc_bytes[0, 0, 2], 200)
        self.assertIn(self.b_tensor, next_base.tensor_inventory)
        self.assertEqual(int(next_base.active_scopes["B"].mesh[0, 0]), self.b_tile)

    def test_elapsed_time_and_trial_mutation_do_not_change_base(self):
        base = self._snapshot({"A": self.a, "B": self.b})
        self.device._timestamp += 100
        later = self._snapshot({"A": self.a, "B": self.b})
        self.assertEqual(later.active_scopes["B"].n_ops, base.active_scopes["B"].n_ops)
        np.testing.assert_array_equal(later.active_scopes["B"].noc_bytes,
                                      base.active_scopes["B"].noc_bytes)
        self.assertIs(later.active_scopes["B"].refresh_from_observed_state(), self.b)
        with self.assertRaises(ValueError):
            self.b.refresh_from_observed_state(remaining_n_ops=500)

        first = base.copy_for_window()
        first.local_cache_vacancy[self.b_tile].clear()
        first.device_memory_vacancy[self.spec.dma_tile_ids[0]].clear()
        first.ccg_vacancy[self.b_tile] = True
        first.persistent_updates["new"] = self.a_tensor
        first.persistent_state_placements.clear()
        second = base.copy_for_window()
        self.assertTrue(second.local_cache_vacancy[self.b_tile])
        self.assertTrue(second.device_memory_vacancy[self.spec.dma_tile_ids[0]])
        self.assertFalse(second.ccg_vacancy[self.b_tile])
        self.assertFalse(second.persistent_updates)
        self.assertIn("state", second.persistent_state_placements)

        # Window-local edits to ordinary placement descriptors are isolated too.
        first.tensor_inventory[self.b_tensor].base_offset += 128
        self.assertEqual(base.tensor_inventory[self.b_tensor].resolve_tile((0, 0)).addr, 2048)
        self.assertEqual(second.tensor_inventory[self.b_tensor].resolve_tile((0, 0)).addr, 2048)

        # Even mutating live descriptors cannot rewrite the copied inventory.
        self.b_tensor.tile_placement.base_offset = 9999
        self.assertEqual(base.tensor_inventory[self.b_tensor].resolve_tile((0, 0)).addr, 2048)

    def test_compute_transfer_and_tensor_lifetimes_are_separate(self):
        base = self._snapshot({"A": self.a, "B": self.b})
        compute_done = base.retire_observed_resources(completed_execution_ids=("A",))
        self.assertFalse(compute_done.active_scopes["A"].compute_reserved)
        self.assertTrue(compute_done.active_scopes["A"].transfer_reserved)
        self.assertIn(self.a_tensor, compute_done.tensor_inventory)
        # The runtime may release a tensor after write acceptance while DRAM
        # service is still outstanding; these two lifetimes are independent.
        tensor_released = compute_done.retire_observed_resources(
            released_tensor_stats=(self.a_tensor,))
        self.assertTrue(tensor_released.active_scopes["A"].transfer_reserved)
        self.assertNotIn(self.a_tensor, tensor_released.tensor_inventory)
        transfers_done = compute_done.retire_observed_resources(retired_transfer_ids=("A",))
        self.assertNotIn("A", transfers_done.active_scopes)
        self.assertIn(self.a_tensor, transfers_done.tensor_inventory)
        tensor_done = transfers_done.retire_observed_resources(released_tensor_stats=(self.a_tensor,))
        self.assertNotIn(self.a_tensor, tensor_done.tensor_inventory)

    def test_runtime_ownership_must_match_active_scope(self):
        self.runtime.ccg_kernel_vacancy[self.b_tile] = True
        with self.assertRaises(RuntimeError):
            self._snapshot({"A": self.a, "B": self.b})


if __name__ == "__main__":
    unittest.main()
