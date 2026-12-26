"""Bounded private placement search for V3 STEP 5."""

from dataclasses import replace
from unittest.mock import patch
import math
from compiler_test_utils import target_workload

import unittest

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


class SpatialV3PlacementSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()

    def setUp(self):
        self.runtime = MeshAcceleratorRuntimeContext(self.device)
        self.base = su.snapshot_base_context(
            self.runtime,
            MeshSchedulingContext(self.device.timestamp, (), ()),
            {}, committed_tensor_stats=(),
            persistent_state_placements={})
        self.policy = su.SpatialAdmissionPolicy(
            lambda_pressure=0, mu_movement=0,
            seed_probe_budget=1)

    def _kernel(self, execution_id, domain_shape=(1, 2), output_tiles=2):
        mesh = self.device.get_ccg_tile_mesh()[
            :domain_shape[0], :domain_shape[1]]
        domain = MeshSchedulingDomain(
            execution_id, mesh, tuple(self.runtime.dma_tile_ids))
        source = MeshTensorDescriptor(
            (1, 4 * output_tiles), (1, 4), torch.bfloat16)
        target = MeshTensorDescriptor(
            (1, 4 * output_tiles), (1, 4), torch.bfloat16)
        descriptor = MESH_KERNEL_ELEMENTWISE(
            source, target, ops_per_element=1)
        workload = MeshDeviceCompiledWorkload()
        workload.add_tensor_stats("source", source)
        workload.add_tensor_stats("target", target)
        workload.add_kernel_stats("kernel", descriptor)
        spec = su.build_kernel_spec(
            execution_id, target_workload(workload, self.runtime), "kernel", self.runtime, domain,
            base_context=self.base)
        return spec

    def _references(self, specs):
        prepared = su.prepare_references(
            specs, {spec.execution_id: _ready(spec.execution_id)
                    for spec in specs},
            self.base, self.runtime, self.policy)
        return prepared.references

    def test_row_major_seeds_skip_fragmentation_and_obey_probe_bound(self):
        spec = self._kernel("A", (2, 3), output_tiles=6)
        working = self.base.copy_for_window()
        domain = spec.domain.ccg_tile_mesh
        working.ccg_vacancy[int(domain[0, 0])] = False
        working.ccg_vacancy[int(domain[0, 2])] = False
        policy = su.SpatialAdmissionPolicy(seed_probe_budget=1)
        seeds = su.legal_seeds(
            spec, 3, self.runtime, working, policy,
            tensor_modes=("dram",))
        self.assertEqual(len(seeds), 2)
        self.assertEqual(
            [int(seed.mesh[0, 0]) for seed in seeds],
            [int(domain[0, 1]), int(domain[1, 0])])
        self.assertTrue(all(seed.mesh.shape == (1, 1) for seed in seeds))
        self.assertFalse(working.ccg_vacancy[int(domain[0, 0])])
        self.assertEqual(sum(self.runtime.ccg_kernel_vacancy.values()),
                         len(self.runtime.ccg_kernel_vacancy))

    def test_kernel_minimum_larger_than_one_shapes_seed(self):
        spec = replace(
            self._kernel("A", (1, 3), output_tiles=3),
            min_ccg=2)
        working = self.base.copy_for_window()
        self.assertEqual(
            su.legal_seeds(
                spec, 1, self.runtime, working, self.policy,
                tensor_modes=("dram",)), ())
        seeds = su.legal_seeds(
            spec, 2, self.runtime, working, self.policy,
            tensor_modes=("dram",))
        self.assertTrue(seeds)
        self.assertEqual(seeds[0].mesh.size, 2)
        np.testing.assert_array_equal(
            seeds[0].mesh, spec.domain.ccg_tile_mesh[:1, :2])

    def test_asymmetric_growth_respects_budget_and_free_tiles(self):
        spec = self._kernel("A", (2, 3), output_tiles=6)
        working = self.base.copy_for_window()
        domain = spec.domain.ccg_tile_mesh
        initial = domain[:1, :1]
        extensions = su._mesh_extensions(
            spec, initial, 3, working)
        self.assertEqual(
            [tuple(mesh.shape) for mesh in extensions],
            [(2, 1), (1, 2)])
        self.assertEqual(
            [tuple(mesh.shape) for mesh in su._mesh_extensions(
                spec, domain[:1, :2], 3, working)],
            [(1, 3)])
        working.ccg_vacancy[int(domain[1, 0])] = False
        self.assertEqual(
            [tuple(mesh.shape) for mesh in su._mesh_extensions(
                spec, initial, 3, working)],
            [(1, 2)])

    def test_growth_crosses_lower_score_before_later_improvement(self):
        spec = self._kernel("A", (1, 3), output_tiles=3)
        working = self.base.copy_for_window()
        policy = su.SpatialAdmissionPolicy(
            lambda_pressure=0, mu_movement=1, seed_probe_budget=0)
        references = {"A": su.SpatialAdmissionReference(
            3, 1, 0, 0)}
        visited = []

        def mapped(kernel_spec, mesh, runtime_context, window, modes):
            size = mesh.size
            visited.append(size)
            # Model a temporary DRAM read that disappears once three
            # tiles provide enough local cache for the tensor.
            read = np.zeros(len(self.base.spec.dma_service_ids))
            if size == 2:
                read[0] = 100
            usage = su.SpatialTrafficUsage(
                100, np.zeros(self.base.spec.noc_valid_links.shape),
                read, np.zeros(len(self.base.spec.dma_service_ids)),
                1.0, 100 * size, size / 3,
                100 / read.sum() if read.sum() else math.inf)
            return (su.SpatialPlacement(mesh, None, usage),)

        with patch.object(su, "_placement_alternatives", side_effect=mapped):
            choice = su.search_mesh_and_tensors(
                spec, 3, self.base, working, {}, references,
                policy, self.runtime)
        self.assertIn(2, visited)
        self.assertIn(3, visited)
        self.assertEqual(choice.placement.mesh.size, 3)
        self.assertAlmostEqual(choice.evaluation.score, math.log(2))
        self.assertEqual(working.ccg_vacancy, dict(self.base.ccg_vacancy))

    def test_selected_placement_applies_only_to_private_window(self):
        first = self._kernel("A", (1, 1), output_tiles=1)
        second = self._kernel("B", (1, 1), output_tiles=1)
        references = self._references((first, second))
        working = self.base.copy_for_window()
        independent = self.base.copy_for_window()
        choice = su.search_mesh_and_tensors(
            first, 1, self.base, working, {},
            references, self.policy, self.runtime,
            tensor_modes=("auto", "dram"))
        self.assertIsNotNone(choice)
        self.assertEqual(choice.placement.mesh.size, 1)
        self.assertEqual(working.ccg_vacancy, dict(self.base.ccg_vacancy))
        self.assertFalse(working.tensor_inventory)
        with self.assertRaises(ValueError):
            su.apply_provisional(independent, choice)
        su.apply_provisional(working, choice)
        self.assertTrue(all(
            not working.ccg_vacancy[int(tile)]
            for tile in choice.placement.mesh.flat))
        self.assertEqual(independent.ccg_vacancy,
                         dict(self.base.ccg_vacancy))
        self.assertFalse(independent.tensor_inventory)
        self.assertTrue(working.tensor_inventory)
        self.assertTrue(all(self.runtime.ccg_kernel_vacancy.values()))
        later = su.search_mesh_and_tensors(
            second, 1, self.base, working,
            {"A": choice.placement}, references,
            self.policy, self.runtime, tensor_modes=("dram",))
        self.assertIsNone(later)
        self.assertTrue(working.tensor_inventory)
        self.assertTrue(all(self.base.ccg_vacancy.values()))

    def test_seed_tensor_modes_and_fixed_committed_placement(self):
        spec = self._kernel("A", (1, 2), output_tiles=2)
        working = self.base.copy_for_window()
        seeds = su.legal_seeds(
            spec, 2, self.runtime, working, self.policy,
            tensor_modes=("local", "dram"))
        self.assertTrue(seeds)
        self.assertEqual(len(seeds[0].placements), 2)
        volumes = [placement.usage.total_dma_bytes
                   for placement in seeds[0].placements]
        self.assertEqual(volumes[0], 0)
        self.assertGreater(volumes[1], 0)

        source = spec.descriptor.input_tensors[0]
        stats = spec.workload.get_tensor_stats(source)
        stats = spec.workload.get_tensor_stats(source)
        storage = self.runtime.plan_tensor_storage(source, list(self.runtime.dma_tile_ids), local=False)
        self.runtime.reserve_tensor_storage(storage)
        stats.place(storage)
        fixed = spec.domain.ccg_tile_mesh[:1, :1]
        spec.kernel_stats.place(fixed)
        base = su.snapshot_base_context(
            self.runtime,
            MeshSchedulingContext(self.device.timestamp, (), ()),
            {}, committed_tensor_stats=(stats,),
            persistent_state_placements={})
        fixed_spec = su.build_kernel_spec(
            "A", target_workload(spec.workload, self.runtime), "kernel", self.runtime, spec.domain,
            base_context=base)
        expected_address = stats[(0, 0)].addr
        stats.tile_placement.base_offset += 128
        fixed_seeds = su.legal_seeds(
            fixed_spec, 2, self.runtime, base.copy_for_window(),
            self.policy, tensor_modes=("auto", "dram"))
        self.assertEqual(len(fixed_seeds), 1)
        np.testing.assert_array_equal(fixed_seeds[0].mesh, fixed)
        self.assertEqual(fixed_spec.min_ccg, 1)
        reference = su.SpatialAdmissionReference(
            fixed_spec.n_ccg_req, 1, 0, 0)
        window = base.copy_for_window()
        choice = su.search_mesh_and_tensors(
            fixed_spec, 2, base, window, {},
            {"A": reference}, self.policy, self.runtime,
            tensor_modes=("auto", "dram"))
        np.testing.assert_array_equal(choice.placement.mesh, fixed)
        mapped = dict(
            choice.placement.tensor_plan.tensor_placements)[stats]
        self.assertEqual(mapped.resolve_tile((0, 0)).addr, expected_address)
        su.apply_provisional(window, choice)
        self.assertFalse(window.ccg_vacancy[int(fixed[0, 0])])
        self.assertEqual(
            window.tensor_inventory[stats].resolve_tile((0, 0)).addr,
            expected_address)

    def test_mapping_cache_reuses_only_equal_event_state(self):
        target = self._kernel("A")
        mesh = target.domain.ccg_tile_mesh[:1, :1]
        original = su.prepare_placement
        with patch.object(su, "prepare_placement", wraps=original) as mapped:
            first = su._placement_alternatives(
                target, mesh, self.runtime,
                self.base.copy_for_window(), ("auto",))
            second = su._placement_alternatives(
                target, mesh, self.runtime,
                self.base.copy_for_window(), ("auto",))
            self.assertIs(first, second)
            self.assertEqual(mapped.call_count, 1)
            occupied = self.base.copy_for_window()
            occupied.ccg_vacancy[int(mesh[0, 0])] = False
            self.assertEqual(su._placement_alternatives(
                target, mesh, self.runtime, occupied, ("auto",)), ())
            self.assertEqual(mapped.call_count, 2)

    def test_earlier_provisional_tensor_and_mesh_stay_fixed(self):
        tiles = self.device.get_ccg_tile_mesh()
        source = MeshTensorDescriptor(
            (1, 4), (1, 4), torch.bfloat16).as_weight()
        left_output = MeshTensorDescriptor(
            (1, 4), (1, 4), torch.bfloat16)
        right_output = MeshTensorDescriptor(
            (1, 4), (1, 4), torch.bfloat16)
        workload = MeshDeviceCompiledWorkload()
        for name, tensor in (("source", source),
                             ("left", left_output),
                             ("right", right_output)):
            workload.add_tensor_stats(name, tensor)
        workload.add_kernel_stats(
            "left_kernel", MESH_KERNEL_ELEMENTWISE(source, left_output))
        workload.add_kernel_stats(
            "right_kernel", MESH_KERNEL_ELEMENTWISE(source, right_output))
        left_domain = MeshSchedulingDomain(
            "left", tiles[:1, :1], tuple(self.runtime.dma_tile_ids))
        right_domain = MeshSchedulingDomain(
            "right", tiles[:1, 1:2], tuple(self.runtime.dma_tile_ids))
        left = su.build_kernel_spec(
            "A", target_workload(workload, self.runtime), "left_kernel", self.runtime, left_domain,
            base_context=self.base)
        right = su.build_kernel_spec(
            "B", target_workload(workload, self.runtime), "right_kernel", self.runtime, right_domain,
            base_context=self.base)
        prepared = su.prepare_references(
            (left, right), {"A": _ready("A"), "B": _ready("B")},
            self.base, self.runtime, self.policy)
        working = self.base.copy_for_window()
        first = su.search_mesh_and_tensors(
            left, 1, self.base, working, {},
            prepared.references, self.policy, self.runtime)
        self.assertIsNotNone(first)
        su.apply_provisional(working, first)
        source_stats = workload.get_tensor_stats(source)
        first_location = working.tensor_inventory[source_stats]
        second = su.search_mesh_and_tensors(
            right, 1, self.base, working,
            {"A": first.placement}, prepared.references,
            self.policy, self.runtime)
        self.assertIsNotNone(second)
        second_location = dict(
            second.placement.tensor_plan.tensor_placements)[source_stats]
        self.assertEqual(first_location, second_location)
        su.apply_provisional(working, second)
        self.assertEqual(working.tensor_inventory[source_stats],
                         first_location)
        self.assertFalse(working.ccg_vacancy[int(tiles[0, 0])])
        self.assertFalse(working.ccg_vacancy[int(tiles[0, 1])])
        self.assertTrue(self.base.ccg_vacancy[int(tiles[0, 0])])
        self.assertTrue(self.base.ccg_vacancy[int(tiles[0, 1])])

    def test_failed_search_reports_probed_trials(self):
        spec = self._kernel("A", (1, 1), output_tiles=1)
        demand = su.SpatialResourceDemand(
            np.zeros(self.base.spec.noc_valid_links.shape),
            np.zeros(len(self.base.spec.dma_service_ids)))
        rejected = su.SpatialAdmissionEvaluation(
            False, -math.inf, 0, 0, 0, 0, 0, demand)
        diagnostics = {"stale": 1}
        working = self.base.copy_for_window()
        with patch.object(su, "evaluate_admission", return_value=rejected):
            choice = su.search_mesh_and_tensors(
                spec, 1, self.base, working, {},
                {"A": su.SpatialAdmissionReference(1, 1, 0, 0)},
                self.policy, self.runtime,
                tensor_modes=("dram",), diagnostics=diagnostics)
        self.assertIsNone(choice)
        self.assertGreater(diagnostics["probed_seeds"], 0)
        self.assertGreater(diagnostics["scored_trials"], 0)
        self.assertNotIn("stale", diagnostics)
        self.assertEqual(working.ccg_vacancy,
                         dict(self.base.ccg_vacancy))

    def test_negative_admission_score_still_returns_legal_choice(self):
        spec = self._kernel("A", (1, 1), output_tiles=1)
        policy = su.SpatialAdmissionPolicy(
            lambda_pressure=0, mu_movement=1, seed_probe_budget=0)
        references = {"A": su.SpatialAdmissionReference(
            spec.n_ccg_req, 1, 0, 0)}
        choice = su.search_mesh_and_tensors(
            spec, 1, self.base, self.base.copy_for_window(), {},
            references, policy, self.runtime,
            tensor_modes=("dram",))
        self.assertIsNotNone(choice)
        self.assertTrue(choice.evaluation.feasible)
        self.assertLess(choice.evaluation.score, 0)

    def test_failed_and_stale_choice_cannot_mutate_window(self):
        first = self._kernel("A")
        references = self._references((first,))
        working = self.base.copy_for_window()
        self.assertIsNone(su.search_mesh_and_tensors(
            first, 0, self.base, working, {},
            references, self.policy, self.runtime))
        choice = su.search_mesh_and_tensors(
            first, 1, self.base, working, {},
            references, self.policy, self.runtime,
            tensor_modes=("dram",))
        self.assertIsNotNone(choice)
        tile = int(first.domain.ccg_tile_mesh[0, 0])
        working.ccg_vacancy[tile] = False
        previous_inventory = dict(working.tensor_inventory)
        with self.assertRaises(ValueError):
            su.apply_provisional(working, choice)
        self.assertEqual(working.tensor_inventory, previous_inventory)
        self.assertFalse(self.base.ccg_vacancy[tile] is False)


    def test_max_first_skips_occupied_rectangles_before_mapping(self):
        spec = self._kernel("A", (2, 4), output_tiles=8)
        references = self._references((spec,))
        working = self.base.copy_for_window()
        domain = spec.domain.ccg_tile_mesh
        working.ccg_vacancy[int(domain[0, 0])] = False
        diagnostics = {}
        original = su.prepare_placement
        with patch.object(su, "prepare_placement", wraps=original) as mapped:
            choice = su.search_mesh_max_first(
                spec, 8, self.base, working, {}, references,
                self.policy, self.runtime, tensor_modes=("dram",),
                diagnostics=diagnostics,
                preferred_shape=(2, 4))
        self.assertIsNotNone(choice)
        self.assertEqual(choice.placement.mesh.size, 6)
        np.testing.assert_array_equal(
            choice.placement.mesh, domain[:, 1:4])
        self.assertGreater(diagnostics["geometric_probes"], mapped.call_count)
        self.assertEqual(working.ccg_vacancy[int(domain[0, 1])], True)
        self.assertTrue(all(self.runtime.ccg_kernel_vacancy.values()))

    def test_max_first_halves_only_after_every_shape_fails(self):
        spec = self._kernel("A", (2, 4), output_tiles=8)
        references = self._references((spec,))
        working = self.base.copy_for_window()
        domain = spec.domain.ccg_tile_mesh
        working.ccg_vacancy[int(domain[0, 0])] = False
        working.ccg_vacancy[int(domain[1, 3])] = False
        diagnostics = {}
        choice = su.search_mesh_max_first(
            spec, 8, self.base, working, {}, references,
            self.policy, self.runtime, tensor_modes=("dram",),
            diagnostics=diagnostics, preferred_shape=(2, 4))
        self.assertIsNotNone(choice)
        self.assertEqual(choice.placement.mesh.size, 3)
        self.assertEqual(diagnostics["halving_steps"], 1)
        self.assertTrue(all(
            working.ccg_vacancy[tile]
            for tile in (int(domain[0, 1]), int(domain[0, 2]))))

    def test_max_first_never_reshapes_fixed_mesh(self):
        spec = self._kernel("A", (2, 4), output_tiles=8)
        fixed = spec.domain.ccg_tile_mesh[:1, :2].copy()
        spec = replace(spec, fixed_mesh=fixed)
        references = self._references((spec,))
        working = self.base.copy_for_window()
        choice = su.search_mesh_max_first(
            spec, 8, self.base, working, {}, references,
            self.policy, self.runtime, tensor_modes=("dram",))
        np.testing.assert_array_equal(choice.placement.mesh, fixed)
        working.ccg_vacancy[int(fixed[0, 0])] = False
        diagnostics = {}
        self.assertIsNone(su.search_mesh_max_first(
            spec, 8, self.base, working, {}, references,
            self.policy, self.runtime, tensor_modes=("dram",),
            diagnostics=diagnostics))
        self.assertEqual(diagnostics["halving_steps"], 0)




if __name__ == "__main__":
    unittest.main()
