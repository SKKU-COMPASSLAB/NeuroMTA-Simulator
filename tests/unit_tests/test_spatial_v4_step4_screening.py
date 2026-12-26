"""Certified-shape anchor screening for Spatial V4."""

from types import SimpleNamespace
import unittest

import numpy as np

from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext,
    MESH_TILE_COORDS,
)
from neuromta.system.software.implementation.spatial import (
    SpatialPolicy, SpatialScheduler,
)
from neuromta.system.software.implementation.spatial_utils import (
    select_spatial_mesh,
)
from neuromta.system.software.utils.compiler_lib import compiled_mapping_id
from neuromta.system.software.utils.descriptor import MeshKernelType
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


class SpatialV4Step4ScreeningTest(unittest.TestCase):
    def setUp(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.medium(
            icnt_mesh_shape=(10,10), ccg_tile_coords=MESH_TILE_COORDS((8,8),offset=(1,1)),
            dma_tile_coords=[(0,0)])).initialize()
        context = MeshAcceleratorRuntimeContext(device)
        scheduler = SpatialScheduler()
        scheduler.bind_runtime_context(context)
        self.state = scheduler.ledger.state.copy()
        self.mesh = self.state.spec.ccg_mesh
        self.domain = MeshSchedulingDomain(
            "device", self.mesh, tuple(context.dma_tile_ids))
        self.variant = compiled_mapping_id(MeshKernelType.LINEAR)

    def stats(self, preferred=(2, 2), shapes=((2, 2), (1, 4), (4, 1)),
              manual=None):
        return SimpleNamespace(
            fixed_core_count=preferred[0] * preferred[1],
            preferred_ccg_mesh_shape=preferred,
            compiled_plan=SimpleNamespace(mesh_bounds=self.mesh.shape, work_grid=(4, 4)),
            validate_execution_shape=lambda shape: None,
            kernel_desc=SimpleNamespace(kernel_type=MeshKernelType.ELEMENTWISE),
            is_placed=manual is not None,
            ccg_tile_mesh=manual,
        )

    def test_selection_matches_exhaustive_window_sum(self):
        rng = np.random.default_rng(7)
        self.state.U[:] = rng.random(self.mesh.shape)
        self.state.B[0, 0] = True
        self.state.B[1, 5] = True
        stats = self.stats()
        shapes = ((2, 2),)
        expected = []
        for rank, (h, w) in enumerate(shapes):
            for y in range(self.mesh.shape[0] - h + 1):
                for x in range(self.mesh.shape[1] - w + 1):
                    if not self.state.B[y:y+h, x:x+w].any():
                        expected.append((self.state.U[y:y+h, x:x+w].sum(), rank, y, x))
        score, rank, y, x = min(expected)
        selected = select_spatial_mesh(self.state, stats, self.domain)
        self.assertEqual(selected[:2], (shapes[rank], (y, x)))
        self.assertAlmostEqual(selected[2], score)
        self.assertEqual(select_spatial_mesh(self.state, stats, self.domain), selected)

    def test_zero_pressure_prefers_shape_then_row_major(self):
        stats = self.stats()
        self.assertEqual(select_spatial_mesh(self.state, stats, self.domain),
                         ((2, 2), (0, 0), 0.0))
        self.state.U[:] = 0.1
        self.assertEqual(select_spatial_mesh(self.state, stats, self.domain),
                         ((2, 2), (0, 0), 0.4))
        self.state.U[:] = 0
        self.state.B[0, 0] = True
        self.assertEqual(select_spatial_mesh(self.state, stats, self.domain),
                         ((2, 2), (0, 1), 0.0))
        self.state.B[:] = True
        self.assertIsNone(select_spatial_mesh(self.state, stats, self.domain))

    def test_sum_beats_peak_and_mean_tie_breaks(self):
        domain = MeshSchedulingDomain("row", self.mesh[:1, :5], self.domain.dma_ids)
        self.state.U[0, :5] = [5, 0, 0, 3, 3]
        self.state.B[0, 2] = True
        stats = self.stats(preferred=(1, 2), shapes=((1, 2),))
        self.assertEqual(select_spatial_mesh(self.state, stats, domain),
                         ((1, 2), (0, 0), 5.0))

    def test_ordered_shrinking_keeps_first_feasible_size_and_floor(self):
        stats = self.stats(preferred=(4,4))
        self.state.U[:] = 1
        # The smaller window has a lower sum, but cannot displace a feasible larger one.
        selected = select_spatial_mesh(self.state,stats,self.domain,shapes=((3,4),(3,3)))
        self.assertEqual(selected,((3,4),(0,0),12.0))
        self.state.B[:] = True
        self.state.B[:3,:3] = False
        self.assertEqual(select_spatial_mesh(self.state,stats,self.domain)[:2],((3,3),(0,0)))
        self.state.B[2,:] = True
        # Six free cores do not authorize crossing the floor of eight.
        self.assertIsNone(select_spatial_mesh(self.state,stats,self.domain))
        with self.assertRaisesRegex(ValueError,'threshold'):
            select_spatial_mesh(self.state,stats,self.domain,shapes=((2,3),))

    def test_manual_placement_has_only_its_exact_anchor(self):
        manual = self.mesh[1:3, 3:5]
        stats = self.stats(manual=manual)
        self.assertEqual(select_spatial_mesh(self.state, stats, self.domain),
                         ((2, 2), (1, 3), 0.0))
        self.state.B[1, 3] = True
        self.assertIsNone(select_spatial_mesh(self.state, stats, self.domain))
        with self.assertRaises(ValueError):
            select_spatial_mesh(self.state, self.stats(manual=np.array([[999, 998], [997, 996]])), self.domain)

    def test_reshaping_keeps_full_demand_when_transposed_rectangle_fits(self):
        self.state.B[:] = True
        self.state.B[:, 3:] = False
        selected = select_spatial_mesh(self.state, self.stats(preferred=(3,7)), self.domain)
        self.assertEqual(selected[:2], ((7,3),(0,3)))
        self.assertEqual(np.prod(selected[0]), 21)

    def test_alternative_rectangle_outside_alternating_path_fits(self):
        self.state.B[:] = True
        self.state.B[:3, 3:] = False
        stats = self.stats(preferred=(3,7))
        stats.compiled_plan.mesh_bounds = (3,7)
        selected = select_spatial_mesh(self.state, stats, self.domain)
        self.assertEqual(selected[:2], ((3,5),(0,3)))
        self.assertGreaterEqual(np.prod(selected[0]), 11)

    def test_eight_by_four_reaches_exact_half_area_floor(self):
        self.state.B[:] = True
        self.state.B[:, :4] = False
        selected = select_spatial_mesh(self.state, self.stats(preferred=(8,8)), self.domain)
        self.assertEqual(selected[:2], ((8,4),(0,0)))
        self.state.B[7, :] = True
        self.assertIsNone(select_spatial_mesh(self.state, self.stats(preferred=(8,8)), self.domain))

    def test_larger_area_beats_smaller_low_pressure_rectangle(self):
        self.state.B[:] = True
        self.state.B[:3,:4] = False
        self.state.B[5:7,:4] = False
        self.state.U[:3,:4] = 100
        selected = select_spatial_mesh(self.state, self.stats(preferred=(4,4)), self.domain)
        self.assertEqual(selected, ((3,4),(0,0),1200.0))

    def test_pressure_competes_across_equal_area_shapes(self):
        self.state.U[:] = 1
        self.state.U[:4,3] = 0
        selected = select_spatial_mesh(self.state, self.stats(preferred=(2,2)), self.domain)
        self.assertEqual(selected, ((4,1),(0,3),0.0))
        # The preferred square wins deterministic ties when pressure is disabled.
        self.state.U[:] = 0
        self.assertEqual(select_spatial_mesh(self.state, self.stats(), self.domain), ((2,2),(0,0),0.0))

    def test_shapes_cannot_increase_area_during_search(self):
        with self.assertRaisesRegex(ValueError, 'area order'):
            select_spatial_mesh(self.state, self.stats(preferred=(4,4)), self.domain,
                                shapes=((2,4),(3,3)))

    def test_fragmented_domain_and_physical_boundaries(self):
        fragment = self.mesh[:2, :2].copy()
        fragment[1, 0] = -1
        domain = MeshSchedulingDomain("fragment", fragment, self.domain.dma_ids)
        stats = self.stats(preferred=(1, 2), shapes=((1, 2), (2, 1)))
        self.assertEqual(select_spatial_mesh(self.state, stats, domain),
                         ((1, 2), (0, 0), 0.0))
        self.state.B[0, 1] = True
        self.assertEqual(select_spatial_mesh(self.state, stats, domain)[:2], ((1, 1), (0, 0)))
        swapped = MeshSchedulingDomain("swapped", self.mesh[:1, :2][:, ::-1], self.domain.dma_ids)
        self.state.B[:] = False
        self.assertEqual(select_spatial_mesh(self.state, stats, swapped)[:2], ((1, 1), (0, 0)))


if __name__ == "__main__":
    unittest.main()
