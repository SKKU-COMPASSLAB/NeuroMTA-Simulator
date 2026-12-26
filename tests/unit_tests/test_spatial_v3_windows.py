"""Complete-prefix sampling and admission selection for V3 STEP 6."""

from compiler_test_utils import target_workload

import unittest
from unittest.mock import patch
import math
from types import SimpleNamespace

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext,
)
from neuromta.system.software.implementation.spatial_v3 import spatial_utils as su
from neuromta.system.software.utils.compiler import MeshDeviceCompiledWorkload
from neuromta.system.software.utils.descriptor import MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
from neuromta.system.software.utils.scheduler import (
    MeshReadyKernelInfo, MeshSchedulingContext, MeshSchedulingDomain,
)


def _ready(execution_id):
    return MeshReadyKernelInfo(
        execution_id=execution_id, workload_id=execution_id,
        ready_cycle=0, waiting_cycles=0, kernel_index=0,
        arrival_cycle=0, submission_index=0, kernel_id="kernel")


class SpatialV3WindowSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()

    def setUp(self):
        self.runtime = MeshAcceleratorRuntimeContext(self.device)
        self.mesh = self.device.get_ccg_tile_mesh()
        self.policy = su.SpatialAdmissionPolicy(
            lambda_pressure=0, mu_movement=0,
            window_cap=4, seed_probe_budget=0)
        self.empty_base = self._base()

    def _base(self, active_tiles=()):
        spec = su.SpatialResourceSpec.from_runtime(self.runtime)
        scopes = {}
        for name, tile in active_tiles:
            self.runtime.ccg_kernel_vacancy[int(tile)] = False
            scopes[name] = su.ActiveResourceScope.from_dispatch(
                name, [[int(tile)]], 100,
                np.zeros(spec.noc_valid_links.shape),
                np.zeros(len(spec.dma_service_ids)))
        return su.snapshot_base_context(
            self.runtime,
            MeshSchedulingContext(
                self.device.timestamp, (), tuple(scopes)),
            scopes, committed_tensor_stats=(),
            persistent_state_placements={})

    def _kernel(self, execution_id, tile, *, output_tiles=1):
        domain_mesh = (
            np.asarray(tile, dtype=int) if isinstance(tile, np.ndarray)
            else np.array([[int(tile)]]))
        domain = MeshSchedulingDomain(
            execution_id, domain_mesh,
            tuple(self.runtime.dma_tile_ids))
        source = MeshTensorDescriptor(
            (1, 4 * output_tiles), (1, 4), torch.bfloat16).as_weight()
        target = MeshTensorDescriptor(
            (1, 4 * output_tiles), (1, 4), torch.bfloat16)
        workload = MeshDeviceCompiledWorkload()
        workload.add_tensor_stats("source", source)
        workload.add_tensor_stats("target", target)
        workload.add_kernel_stats(
            "kernel", MESH_KERNEL_ELEMENTWISE(
                source, target, ops_per_element=1))
        return su.build_kernel_spec(
            execution_id, target_workload(workload, self.runtime), "kernel",
            self.runtime, domain, base_context=self.empty_base)

    def _prepared(self, targets, base=None, policy=None):
        return su.prepare_references(
            targets, {item.execution_id: _ready(item.execution_id)
                      for item in targets},
            base or self.empty_base, self.runtime,
            policy or self.policy)

    def test_growth_retains_placement_after_effective_core_floor(self):
        # Compiled packets stay independently movable to the full target mesh.
        # Use enough work per packet to test growth past a three-core lane floor.
        target = self._kernel("A", self.mesh[:1, :4], output_tiles=10240)
        prepared = self._prepared((target,))
        working = self.empty_base.copy_for_window()
        choice = su.search_mesh_and_tensors(
            target, 4, self.empty_base, working, {},
            prepared.references, self.policy, self.runtime,
            tensor_modes=("auto",), min_effective_cores=3)
        self.assertIsNotNone(choice)
        self.assertGreaterEqual(
            choice.placement.usage.eta * choice.placement.mesh.size, 3)
        self.assertTrue(all(self.empty_base.ccg_vacancy.values()))

    def test_static_work_class_protects_large_mac_and_balances_peer(self):
        from neuromta.system.software.utils.descriptor import MeshKernelType
        mesh = self.mesh.flat[:32].reshape(4, 8).copy()
        placement = SimpleNamespace(
            mesh=mesh, usage=SimpleNamespace(eta=1.0))
        specs = (
            SimpleNamespace(execution_id="large", n_ops=1_000_000_000,
                            n_ccg_req=32,
                            descriptor=SimpleNamespace(
                                kernel_type=MeshKernelType.CONV2D)),
            SimpleNamespace(execution_id="small", n_ops=1_000_000,
                            n_ccg_req=32,
                            descriptor=SimpleNamespace(
                                kernel_type=MeshKernelType.LINEAR)),
        )
        prepared = su.SpatialPreparedReferences(
            {key: su.SpatialAdmissionReference(32, 1, 0, 0)
             for key in ("large", "small")},
            {key: placement for key in ("large", "small")}, ())
        floors = su._placement_core_floors(specs, prepared, self.policy)
        self.assertEqual(floors["large"], 32)
        self.assertNotIn("small", floors)
        peer = SimpleNamespace(
            execution_id="small", n_ops=1_000_000_000, n_ccg_req=32,
            descriptor=SimpleNamespace(kernel_type=MeshKernelType.LINEAR))
        floors = su._placement_core_floors(
            (specs[0], peer), prepared, self.policy)
        self.assertEqual(floors, {"large": 16, "small": 16})

    def test_large_collective_is_protected_beside_cache_resident_peer(self):
        from neuromta.system.software.utils.descriptor import MeshKernelType
        mesh = self.mesh.flat[:32].reshape(4, 8).copy()
        placement = SimpleNamespace(
            mesh=mesh, usage=SimpleNamespace(eta=1.0))
        specs = tuple(SimpleNamespace(
            execution_id=key,
            descriptor=SimpleNamespace(kernel_type=MeshKernelType.REDUCTION))
            for key in ("large", "small"))
        prepared = su.SpatialPreparedReferences(
            {"large": su.SpatialAdmissionReference(
                32, 1, 0, 0, footprint_bytes=8 * 1024 * 1024),
             "small": su.SpatialAdmissionReference(
                 32, 1, 0, 0, footprint_bytes=512 * 1024)},
            {"large": placement, "small": placement}, ())
        floors = su._placement_core_floors(specs, prepared, self.policy)
        self.assertEqual(floors, {"large": 32})

    def test_no_ready_targets_selects_no_admission(self):
        prepared = su.SpatialPreparedReferences({}, {}, ())
        result = su.search_windows(
            (), self.empty_base, prepared, self.policy,
            self.runtime)
        self.assertEqual(result.attempted_windows, 0)
        self.assertEqual(len(result.candidates), 1)
        self.assertTrue(result.selected.is_empty)
        self.assertEqual(result.selected.evaluation.score, 0.0)

    def test_each_ready_kernel_has_solo_anchor_even_with_one_prefix(self):
        targets = (
            self._kernel("A", int(self.mesh[0, 0])),
            self._kernel("B", int(self.mesh[0, 1])),
        )
        policy = su.SpatialAdmissionPolicy(
            lambda_pressure=0, mu_movement=0,
            window_cap=1, seed_probe_budget=0)
        prepared = self._prepared(targets, policy=policy)
        result = su.search_windows(
            targets, self.empty_base, prepared, policy, self.runtime)
        self.assertEqual(result.attempted_windows, 1)
        self.assertIn(("A",), [item.kernel_ids for item in result.candidates])
        self.assertIn(("B",), [item.kernel_ids for item in result.candidates])

    def test_positive_admission_and_no_admission_both_present(self):
        tile = int(self.mesh[0, 1])
        active = self._base((("B", int(self.mesh[0, 0])),))
        target = self._kernel("C", tile)
        prepared = self._prepared((target,), active)
        result = su.search_windows(
            (target,), active, prepared, self.policy,
            self.runtime)
        self.assertEqual(
            [candidate.kernel_ids for candidate in result.candidates],
            [(), ("C",)])
        self.assertEqual(result.selected.kernel_ids, ("C",))
        self.assertGreater(result.selected.evaluation.score, 0)
        self.assertEqual(result.complete_windows, 1)
        self.assertEqual(set(active.active_scopes), {"B"})
        self.assertTrue(active.ccg_vacancy[tile])
        self.assertTrue(self.runtime.ccg_kernel_vacancy[tile])

    def test_failed_two_kernel_prefix_is_discarded_and_longer_prefix_tried(self):
        first_tile = int(self.mesh[0, 0])
        next_tile = int(self.mesh[0, 1])
        targets = (
            self._kernel("A", first_tile),
            self._kernel("B", first_tile),
            self._kernel("C", next_tile),
        )
        prepared = self._prepared(targets)
        result = su.search_windows(
            targets, self.empty_base, prepared,
            self.policy, self.runtime)
        self.assertEqual(result.attempted_windows, 3)
        self.assertEqual(result.complete_windows, 1)
        self.assertEqual(result.incomplete_windows, 2)
        self.assertEqual(
            [candidate.kernel_ids for candidate in result.candidates],
            [(), ("A",), ("B",), ("C",)])
        self.assertEqual(result.selected.kernel_ids, ("A",))
        self.assertTrue(all(self.empty_base.ccg_vacancy.values()))

    def test_failed_pair_can_become_complete_triple_after_rebudget(self):
        free = tuple(int(tile) for tile in self.mesh[0, :4])
        occupied = tuple(
            int(tile) for tile in self.empty_base.spec.ccg_tile_ids
            if int(tile) not in free)
        active = su.ActiveResourceScope.from_dispatch(
            "running", np.array([occupied]), 100,
            np.zeros(self.empty_base.spec.noc_valid_links.shape),
            np.zeros(len(self.empty_base.spec.dma_service_ids)))
        base = su.SpatialBaseContext(
            0, self.empty_base.spec, (active,),
            {tile: tile in free for tile in self.empty_base.spec.ccg_tile_ids},
            self.empty_base.local_cache_vacancy,
            self.empty_base.device_memory_vacancy, {}, {})
        targets = (
            self._kernel("A", self.mesh[:1, :3], output_tiles=3),
            self._kernel("B", free[2]),
            self._kernel("C", free[3]),
        )
        references = {
            item.execution_id: su.SpatialAdmissionReference(
                item.n_ccg_req, 1, 0, 0)
            for item in targets
        }

        def mapped(kernel_spec, mesh, runtime_context, working, modes):
            tensor_plan = su.TensorPlacementPlan(
                (), (), (),
                {key: tuple(ranges) for key, ranges in
                 working.local_cache_vacancy.items()},
                {key: tuple(ranges) for key, ranges in
                 working.device_memory_vacancy.items()})
            usage = su.SpatialTrafficUsage(
                100, np.zeros(base.spec.noc_valid_links.shape),
                np.zeros(len(base.spec.dma_service_ids)),
                np.zeros(len(base.spec.dma_service_ids)),
                1, 100 * mesh.size,
                min(1, mesh.size / kernel_spec.n_ccg_req), math.inf)
            return (su.SpatialPlacement(mesh, tensor_plan, usage),)

        standalones = {
            item.execution_id: mapped(
                item, item.domain.ccg_tile_mesh[:1, :1],
                self.runtime, base.copy_for_window(), ("auto",))[0]
            for item in targets
        }
        prepared = su.SpatialPreparedReferences(
            references, standalones, ())
        with patch.object(
                su, "_placement_alternatives", side_effect=mapped):
            result = su.search_windows(
                targets, base, prepared, self.policy,
                self.runtime, tensor_modes=("auto",))
        self.assertEqual(result.attempted_windows, 3)
        self.assertEqual(result.complete_windows, 2)
        self.assertEqual(result.incomplete_windows, 1)
        self.assertEqual(
            [candidate.kernel_ids for candidate in result.candidates],
            [(), ("A",), ("A", "B", "C"), ("A",), ("B",), ("C",)])
        self.assertEqual(
            result.candidates[1].placements["A"].mesh.size, 3)
        self.assertEqual(
            result.candidates[2].placements["A"].mesh.size, 2)
        self.assertEqual(result.selected.kernel_ids,
                         ("A", "B", "C"))
        self.assertTrue(all(base.ccg_vacancy[tile] for tile in free))

    def test_high_pressure_does_not_prune_larger_window(self):
        active = self._base((("running", int(self.mesh[0, 0])),))
        targets = (
            self._kernel("A", int(self.mesh[0, 1])),
            self._kernel("B", int(self.mesh[0, 2])),
        )
        policy = su.SpatialAdmissionPolicy(
            lambda_pressure=1e20, mu_movement=0,
            window_cap=2, seed_probe_budget=0)
        prepared = self._prepared(targets, active, policy)
        result = su.search_windows(
            targets, active, prepared, policy, self.runtime,
            tensor_modes=("dram",))
        self.assertEqual(result.attempted_windows, 2)
        self.assertEqual(result.complete_windows, 2)
        self.assertEqual(result.selected.kernel_ids, ("B",))
        self.assertTrue(result.candidates[1].evaluation.feasible)
        self.assertGreater(result.selected.evaluation.score, 0)
        self.assertEqual(set(active.active_scopes), {"running"})

    def test_idle_fallback_dispatches_even_with_negative_soft_score(self):
        target = self._kernel("A", int(self.mesh[0, 0]))
        policy = su.SpatialAdmissionPolicy(
            lambda_pressure=1e20, mu_movement=0,
            window_cap=1, seed_probe_budget=0)
        prepared = self._prepared((target,), policy=policy)
        result = su.search_windows(
            (target,), self.empty_base, prepared,
            policy, self.runtime, tensor_modes=("dram",))
        self.assertEqual(result.candidates[0].kernel_ids, ())
        self.assertEqual(result.selected.kernel_ids, ("A",))
        self.assertFalse(result.selected.idle_fallback)
        self.assertGreater(result.selected.evaluation.score, 0)
        self.assertIs(result.candidates[1], result.selected)

    def test_transfer_only_tail_does_not_deadlock_ready_work(self):
        spec = self.empty_base.spec
        noc = np.zeros(spec.noc_valid_links.shape)
        dma = np.ones(len(spec.dma_service_ids))
        tail = su.ActiveResourceScope(
            "finished", np.empty((0, 0), dtype=int), 0, noc, dma,
            compute_reserved=False, transfer_reserved=True,
            reference_work_per_second=1,
            retained_noc_bytes_per_second=noc,
            retained_dma_bytes_per_second=dma)
        base = su.SpatialBaseContext(
            0, spec, (tail,), self.empty_base.ccg_vacancy,
            self.empty_base.local_cache_vacancy,
            self.empty_base.device_memory_vacancy, {}, {})
        target = self._kernel("A", int(self.mesh[0, 0]))
        policy = su.SpatialAdmissionPolicy(
            lambda_pressure=1e20, mu_movement=0,
            window_cap=1, seed_probe_budget=0)
        prepared = self._prepared((target,), base, policy)
        result = su.search_windows(
            (target,), base, prepared, policy,
            self.runtime, tensor_modes=("dram",))
        self.assertEqual(result.selected.kernel_ids, ("A",))
        self.assertTrue(result.selected.idle_fallback)
        self.assertIn("finished", base.active_scopes)

    def test_actual_retirement_allows_b_to_continue_beside_c(self):
        a_tile, b_tile = (int(self.mesh[0, 0]),
                          int(self.mesh[0, 1]))
        before = self._base((("A", a_tile), ("B", b_tile)))
        after = before.retire_observed_resources(
            completed_execution_ids=("A",),
            retired_transfer_ids=("A",))
        self.assertEqual(set(after.active_scopes), {"B"})
        self.assertTrue(after.ccg_vacancy[a_tile])
        target = self._kernel("C", a_tile)
        prepared = self._prepared((target,), after)
        result = su.search_windows(
            (target,), after, prepared, self.policy,
            self.runtime)
        self.assertEqual(result.selected.kernel_ids, ("C",))
        self.assertEqual(int(
            result.selected.placements["C"].mesh[0, 0]), a_tile)
        self.assertFalse(after.ccg_vacancy[b_tile])
        self.assertTrue(after.ccg_vacancy[a_tile])
        self.assertEqual(set(before.active_scopes), {"A", "B"})

    def test_minimum_capacity_is_the_only_prefix_pruning_bound(self):
        first_tile = int(self.mesh[0, 0])
        targets = (
            self._kernel("A", first_tile),
            self._kernel("B", int(self.mesh[0, 1])),
            self._kernel("C", int(self.mesh[0, 2])),
        )
        occupied = tuple(int(tile) for tile in self.empty_base.spec.ccg_tile_ids
                         if int(tile) != first_tile)
        all_occupied = su.ActiveResourceScope.from_dispatch(
            "running", np.array([occupied]), 100,
            np.zeros(self.empty_base.spec.noc_valid_links.shape),
            np.zeros(len(self.empty_base.spec.dma_service_ids)))
        vacancy = {tile: tile == first_tile
                   for tile in self.empty_base.spec.ccg_tile_ids}
        base = su.SpatialBaseContext(
            0, self.empty_base.spec, (all_occupied,),
            vacancy, self.empty_base.local_cache_vacancy,
            self.empty_base.device_memory_vacancy, {}, {})
        prepared = self._prepared(targets, base)
        result = su.search_windows(
            targets, base, prepared, self.policy,
            self.runtime)
        self.assertEqual(result.attempted_windows, 2)
        self.assertTrue(result.stopped_by_minimum)
        self.assertEqual(result.complete_windows, 1)
        self.assertEqual(result.incomplete_windows, 0)

    def test_zero_tie_and_nonempty_movement_tie_break(self):
        demand = su.SpatialResourceDemand(
            np.zeros(self.empty_base.spec.noc_valid_links.shape),
            np.zeros(len(self.empty_base.spec.dma_service_ids)))

        def candidate(ids, score, movement):
            evaluation = su.SpatialAdmissionEvaluation(
                True, score, 0, 0, 0, 0, movement, demand)
            plan = {key: object() for key in ids}
            budgets = {key: 1 for key in ids}
            return su.snapshot_candidate(plan, budgets, evaluation)

        empty = candidate((), 0, 0)
        zero = candidate(("A",), 0, 0)
        self.assertIs(su.select_candidate((zero, empty), ("A",)), empty)
        high_movement = candidate(("A",), 1, 2)
        low_movement = candidate(("A", "B"), 1, 1)
        self.assertIs(
            su.select_candidate(
                (empty, high_movement, low_movement), ("A", "B")),
            low_movement)
        a = candidate(("A",), 1, 1)
        b = candidate(("B",), 1, 1)
        self.assertIs(
            su.select_candidate((empty, b, a), ("A", "B")), a)

    def test_candidate_snapshot_owns_its_plan_maps(self):
        demand = su.SpatialResourceDemand(
            np.zeros(self.empty_base.spec.noc_valid_links.shape),
            np.zeros(len(self.empty_base.spec.dma_service_ids)))
        evaluation = su.SpatialAdmissionEvaluation(
            True, 1, 0, 0, 0, 0, 0, demand)
        placement = object()
        plan = {"A": placement}
        budgets = {"A": 1}
        candidate = su.snapshot_candidate(plan, budgets, evaluation)
        plan.clear()
        budgets["A"] = 99
        self.assertIs(candidate.placements["A"], placement)
        self.assertEqual(candidate.budgets["A"], 1)
        with self.assertRaises(TypeError):
            candidate.budgets["A"] = 2

    def test_missing_reference_reports_ready_kernel(self):
        target = self._kernel("A", int(self.mesh[0, 0]))
        prepared = su.SpatialPreparedReferences({}, {}, ())
        with self.assertRaisesRegex(ValueError, "A"):
            su.search_windows(
                (target,), self.empty_base, prepared,
                self.policy, self.runtime)


if __name__ == "__main__":
    unittest.main()
