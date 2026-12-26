"""NoC-only assigned demand, physical ownership, and raw DMA lifetimes."""

import unittest
from unittest.mock import patch
import numpy as np

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext
from neuromta.system.software.implementation.spatial import SpatialPolicy, SpatialScheduler, SpatialWeights
from neuromta.system.software.implementation.spatial_utils import (
    SpatialContribution, SpatialResourceSpec, SpatialTransferContribution,
    SpatialWorkingState, build_spatial_pressure, project_noc_to_ccg,
)


class SpatialV4Step2LedgerTest(unittest.TestCase):
    def setUp(self):
        self.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        self.context = MeshAcceleratorRuntimeContext(self.device)
        self.scheduler = SpatialScheduler(spatial_policy=SpatialPolicy(weights=SpatialWeights(noc=0.6)))
        self.scheduler.bind_runtime_context(self.context)
        self.spec = self.scheduler.ledger.spec
        self.core_ids = self.spec.ccg_ids[:2]
        self.positions = [self.spec.ccg_positions[core] for core in self.core_ids]
        self.link = tuple(np.argwhere(self.spec.noc_valid_links)[0])

    def contribution(self, execution, core, *, trailing=False):
        noc = np.zeros(self.spec.noc_valid_links.shape)
        noc[self.link] = self.spec.noc_bytes_capacity[self.link]
        dma = np.zeros(len(self.spec.dma_service_ids))
        dma[0] = 4096
        transfer = SpatialTransferContribution(execution, dma) if trailing else None
        return SpatialContribution(execution, (core,), noc, dma, transfer)

    def test_link_capacity_and_dma_identity_are_independent_of_core_rates(self):
        self.assertEqual(self.spec.noc_valid_links.shape[-1], 4)
        self.assertTrue(np.all(self.spec.noc_bytes_capacity[~self.spec.noc_valid_links] == 0))
        self.assertEqual(len(self.spec.dma_service_ids), len(self.device.global_context.config.dma_tile_ids))
        self.assertFalse(hasattr(self.spec, "core_ops_capacity"))
        self.assertFalse(hasattr(self.spec, "dma_bytes_capacity"))
        with self.assertRaises(ValueError):
            self.spec.ccg_mesh.flat[0] = -1

    def test_projection_uses_incoming_outgoing_max_and_ablation(self):
        core = self.core_ids[0]
        y, x = self.spec.ccg_noc_coords[core]
        noc = np.zeros(self.spec.noc_valid_links.shape)
        direction, neighbor = (2, x+1) if self.spec.noc_valid_links[y, x, 2] else (3, x-1)
        reverse = 3 if direction == 2 else 2
        noc[y, x, direction], noc[y, neighbor, reverse] = 3, 5
        projected = project_noc_to_ccg(self.spec, noc)
        self.assertEqual(projected[self.positions[0]], 5)
        invalid = tuple(np.argwhere(~self.spec.noc_valid_links)[0])
        noc[invalid] = 100
        np.testing.assert_array_equal(project_noc_to_ccg(self.spec, noc), projected)
        np.testing.assert_allclose(build_spatial_pressure(self.spec, noc, SpatialWeights(noc=0.6)), projected * .6)
        self.assertEqual(build_spatial_pressure(self.spec, noc, SpatialWeights(noc=0)).sum(), 0)

    def test_untracked_reservation_and_provisional_ownership_are_respected(self):
        self.context.ccg_kernel_vacancy[self.core_ids[0]] = False
        state = SpatialWorkingState.empty_from_runtime(self.spec, self.context, SpatialWeights())
        self.assertTrue(state.B[self.positions[0]])
        self.assertEqual(state.U.sum(), 0)
        self.assertFalse(hasattr(state, "C"))
        self.assertFalse(hasattr(state, "D"))
        trial = state.copy()
        trial.add_provisional(self.contribution("next", self.core_ids[1]))
        self.assertFalse(state.B[self.positions[1]])
        self.assertTrue(trial.B[self.positions[1]])
        self.assertEqual(trial.N[self.link], 1)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            trial.add_provisional(self.contribution("again", self.core_ids[1]))

    def test_dma_raw_diagnostics_do_not_add_pressure(self):
        demand = self.contribution("copy", self.core_ids[0])
        state = self.scheduler.ledger.state.copy()
        state.add_provisional(SpatialContribution(demand.execution_id, demand.owned_core_ids,
                             np.zeros_like(demand.noc_bytes), demand.dma_bytes))
        self.assertEqual(state.U.sum(), 0)
        self.assertTrue(state.B[self.positions[0]])
        self.assertEqual(demand.dma_bytes[0], 4096)

    def test_completion_removes_only_the_completed_route_contribution(self):
        for i, core in enumerate(self.core_ids):
            self.context.ccg_kernel_vacancy[core] = False
            self.scheduler.record_dispatched_kernel(f"w{i}", "k", self.contribution(f"e{i}", core))
        self.assertEqual(self.scheduler.ledger.state.N[self.link], 2)
        self.context.ccg_kernel_vacancy[self.core_ids[0]] = True
        self.scheduler.on_complete("w0", "k", 100)
        self.assertEqual(self.scheduler.ledger.state.N[self.link], 1)
        self.assertFalse(self.scheduler.ledger.state.B[self.positions[0]])
        self.assertTrue(self.scheduler.ledger.state.B[self.positions[1]])

    def test_trailing_write_keeps_raw_engine_bytes_but_no_noc_pressure(self):
        core = self.core_ids[0]
        self.context.ccg_kernel_vacancy[core] = False
        self.scheduler.record_dispatched_kernel("w", "k", self.contribution("e", core, trailing=True))
        self.context.ccg_kernel_vacancy[core] = True
        with patch.object(self.device.mem_context, "outstanding_retirement_cycle", return_value=120):
            self.scheduler.on_complete("w", "k", 100)
        ledger = self.scheduler.ledger
        self.assertEqual(ledger.state.N.sum(), 0)
        self.assertFalse(ledger.state.B[self.positions[0]])
        self.assertEqual(ledger.active_transfers["e"].dma_bytes[0], 4096)
        self.scheduler._retire_finished_transfers(119)
        self.assertIn("e", ledger.active_transfers)
        self.scheduler._retire_finished_transfers(120)
        self.assertFalse(ledger.active_transfers)

    def test_invalid_routes_and_duplicate_dispatch_are_rejected(self):
        core = self.core_ids[0]
        demand = self.contribution("e", core)
        self.context.ccg_kernel_vacancy[core] = False
        self.scheduler.record_dispatched_kernel("w", "k", demand)
        with self.assertRaisesRegex(ValueError, "already active"):
            self.scheduler.record_dispatched_kernel("w", "k", demand)
        noc = demand.noc_bytes.copy()
        noc[tuple(np.argwhere(~self.spec.noc_valid_links)[0])] = 10
        malformed = SpatialContribution("bad", (self.core_ids[1],), noc, demand.dma_bytes)
        with self.assertRaisesRegex(ValueError, "physical resources"):
            self.scheduler.record_dispatched_kernel("other", "k", malformed)


if __name__ == '__main__':
    unittest.main()
