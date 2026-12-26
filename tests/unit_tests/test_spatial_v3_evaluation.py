"""Hand-checked pressure and admission scoring for V3 STEP 3."""

import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from neuromta.system.software.implementation.spatial_v3.spatial_utils import (
    ActiveResourceScope, SpatialAdmissionPolicy, SpatialAdmissionReference,
    SpatialBaseContext, SpatialPlacement, SpatialResourceSpec, SpatialTrafficUsage,
    calculate_offered_demand, evaluate_admission, prepare_admission_base,
    weighted_demand_overlap,
)


def _spec():
    valid = np.zeros((2, 2, 4), dtype=bool)
    valid[1:, :, 0] = True
    valid[:-1, :, 1] = True
    valid[:, :-1, 2] = True
    valid[:, 1:, 3] = True
    return SpatialResourceSpec(
        noc_shape=(2, 2), ccg_shape=(2, 2),
        ccg_tile_ids=(0, 1, 2, 3), dma_tile_ids=(4,),
        dma_service_ids=(0,), dma_tile_to_service={4: 0},
        clock_hz=1.0, ccg_ops_per_second=100.0,
        noc_link_bytes_per_second=100.0,
        dma_bytes_per_second=np.array([100.0]),
        noc_valid_links=valid, noc_weights=valid.astype(float),
        dma_weights=np.array([1.0]), dma_writes_can_outlive_job=False,
    )


def _traffic(spec, amount=0.0, link=(0, 0, 2)):
    noc = np.zeros(spec.noc_valid_links.shape)
    noc[link] = amount
    return noc


def _usage(spec, noc=0.0, read=0.0, write=0.0, *,
           link=(0, 0, 2), rate=100.0, adequacy=1.0):
    return SpatialTrafficUsage(
        100.0, _traffic(spec, noc, link),
        np.array([read]), np.array([write]), 1.0, rate,
        adequacy, 1.0,
    )


def _placement(tile, usage):
    return SpatialPlacement(np.array([[tile]]), None, usage)


def _base(spec, active=()):
    occupied = {int(tile) for scope in active for tile in scope.mesh.flat}
    return SpatialBaseContext(
        0, spec, active,
        {tile: tile not in occupied for tile in spec.ccg_tile_ids},
        {tile: ((0, 1000),) for tile in spec.ccg_tile_ids},
        {4: ((0, 1000),)}, {}, {},
    )


def _reference(usage, *, req=1, weight=1):
    return SpatialAdmissionReference(
        req, weight, usage.total_dma_bytes, usage.noc_byte_hops,
    )


class SpatialV3EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.spec = _spec()
        self.policy = SpatialAdmissionPolicy(
            lambda_pressure=1, mu_movement=1, theta_dma=1,
            theta_noc=1, epsilon_dma=1, epsilon_noc=1,
            noc_class_weight=1, dma_class_weight=1,
        )

    def test_one_resource_and_no_admission(self):
        spec = self.spec
        active = ActiveResourceScope.from_dispatch(
            "A", [[0]], 100, _traffic(spec, 50),
            np.array([0.0]), reference_work_per_second=100)
        base = _base(spec, (active,))
        cache = prepare_admission_base(base, self.policy)
        self.assertAlmostEqual(cache.pressure, 0.0)
        empty = evaluate_admission(base, {}, {}, self.policy, base_cache=cache)
        self.assertTrue(empty.feasible)
        self.assertEqual(empty.score, 0.0)
        self.assertEqual(empty.pressure_delta, 0.0)
        usage = _usage(spec, 100)
        result = evaluate_admission(
            base, {"B": _placement(1, usage)}, {"B": _reference(usage)},
            self.policy, base_cache=cache)
        self.assertAlmostEqual(result.combined_pressure, 1 / 3)
        self.assertAlmostEqual(result.pressure_delta, 1 / 3)
        self.assertAlmostEqual(result.utility, math.log(2))
        self.assertAlmostEqual(result.score, math.log(2) - 1 / 3)
        self.assertEqual(cache.pressure, 0.0)

    def test_disjoint_links_and_pairwise_hotspot_expansion(self):
        spec = self.spec
        a = _usage(spec, 50)
        b = _usage(spec, 50, link=(0, 0, 1))
        c = _usage(spec, 50)
        da = calculate_offered_demand(a, spec)
        db = calculate_offered_demand(b, spec)
        dc = calculate_offered_demand(c, spec)
        self.assertEqual(weighted_demand_overlap(da, db, spec, self.policy), 0)
        self.assertAlmostEqual(weighted_demand_overlap(da, dc, spec, self.policy), 1 / 9)
        base = _base(spec)
        refs = {"A": _reference(a), "B": _reference(b), "C": _reference(c)}
        disjoint = evaluate_admission(base, {"A": _placement(0, a),
                                             "B": _placement(1, b)}, refs, self.policy)
        shared = evaluate_admission(base, {"A": _placement(0, a),
                                           "C": _placement(2, c)}, refs, self.policy)
        self.assertAlmostEqual(disjoint.combined_pressure, 0.0)
        self.assertAlmostEqual(shared.combined_pressure, 2 / 9)
        self.assertAlmostEqual(shared.combined_pressure - disjoint.combined_pressure,
                               2 * weighted_demand_overlap(da, dc, spec, self.policy))

    def test_read_write_channels_share_controller_and_soft_overload(self):
        spec = self.spec
        first = _usage(spec, read=30, write=40)
        second = _usage(spec, read=20, write=10)
        a = calculate_offered_demand(first, spec)
        b = calculate_offered_demand(second, spec)
        self.assertAlmostEqual(a.dma[0], 0.7)
        self.assertAlmostEqual(b.dma[0], 0.3)
        self.assertAlmostEqual(weighted_demand_overlap(a, b, spec, self.policy), (0.7 / 1.7) * (0.3 / 1.3))
        result = evaluate_admission(
            _base(spec),
            {"A": _placement(0, first), "B": _placement(1, second)},
            {"A": _reference(first), "B": _reference(second)}, self.policy)
        self.assertTrue(result.feasible)
        self.assertAlmostEqual(result.combined_pressure, 2 * (0.7 / 1.7) * (0.3 / 1.3))
        overloaded = _usage(spec, read=150)
        result = evaluate_admission(
            _base(spec), {"A": _placement(0, overloaded)},
            {"A": _reference(overloaded)}, self.policy)
        self.assertTrue(result.feasible)
        self.assertGreater(result.combined_demand.dma[0], 1)

    def test_movement_uses_fixed_references_and_replacement_is_pure(self):
        spec = self.spec
        base = _base(spec)
        cache = prepare_admission_base(base, self.policy)
        original = _usage(spec, noc=50, read=50)
        moved = _usage(spec, noc=100, read=100)
        reference = _reference(original, req=2, weight=3)
        a = evaluate_admission(
            base, {"A": _placement(0, original)}, {"A": reference},
            self.policy, base_cache=cache)
        b = evaluate_admission(
            base, {"A": _placement(0, moved)}, {"A": reference},
            self.policy, base_cache=cache)
        self.assertAlmostEqual(a.utility, 3 * math.log1p(0.5))
        self.assertEqual(a.movement, 0)
        self.assertAlmostEqual(b.movement, 2 * math.log(2))
        self.assertEqual(a.base_pressure, b.base_pressure)
        self.assertEqual(cache.pressure, 0.0)
        self.assertAlmostEqual(a.combined_pressure, 0.0)

    def test_transfer_only_scope_retains_rate_and_zero_work_is_rejected(self):
        spec = self.spec
        active = ActiveResourceScope.from_dispatch(
            "A", [[0]], 100, _traffic(spec, 50),
            np.array([50.0]), reference_work_per_second=100)
        tail = active.without_compute()
        self.assertFalse(tail.compute_reserved)
        demand = calculate_offered_demand(tail, spec)
        self.assertAlmostEqual(demand.noc[0, 0, 2], 0.5)
        self.assertAlmostEqual(demand.dma[0], 0.5)
        self.assertAlmostEqual(prepare_admission_base(
            _base(spec, (tail,)), self.policy).pressure, 0.0)
        missing = ActiveResourceScope.from_dispatch(
            "B", [[1]], 0, _traffic(spec, 50), np.array([0.0]),
            reference_work_per_second=100)
        with self.assertRaises(ValueError):
            calculate_offered_demand(missing, spec)

    def test_memcopy_service_rate_and_resource_class_weights(self):
        spec = self.spec
        copy = _usage(spec, noc=100, read=100, rate=25)
        offered = calculate_offered_demand(copy, spec)
        self.assertAlmostEqual(offered.noc[0, 0, 2], 0.25)
        dispatched = ActiveResourceScope.from_placement(
            "copy", _placement(0, copy))
        np.testing.assert_allclose(
            calculate_offered_demand(dispatched, spec).dma, offered.dma)
        policy = SpatialAdmissionPolicy(
            lambda_pressure=1, mu_movement=0,
            noc_class_weight=2, dma_class_weight=3)
        result = evaluate_admission(
            _base(spec), {"copy": _placement(0, copy)},
            {"copy": _reference(copy)}, policy)
        self.assertAlmostEqual(result.combined_pressure, 0.0)
        self.assertAlmostEqual(result.score, math.log(2))

    def test_zero_volume_reference_uses_explicit_normalization_floor(self):
        spec = self.spec
        usage = _usage(spec, noc=20, read=10)
        policy = SpatialAdmissionPolicy(
            lambda_pressure=0, mu_movement=1,
            epsilon_dma=5, epsilon_noc=10)
        reference = SpatialAdmissionReference(1, 1, 0, 0, footprint_bytes=100)
        result = evaluate_admission(
            _base(spec), {"A": _placement(0, usage)},
            {"A": reference}, policy)
        expected = math.log1p(10 / 100) + math.log1p(20 / 100) + policy.spill_penalty
        self.assertAlmostEqual(result.movement, expected)
        self.assertAlmostEqual(result.score, math.log(2) - expected)
        self.assertLess(result.movement, 2)

    def test_zero_reference_spill_and_reduced_traffic(self):
        spec = self.spec
        reference = SpatialAdmissionReference(
            1, 1, 0, 100, footprint_bytes=1000)
        placement = _placement(0, _usage(spec, noc=20, read=1000))
        result = evaluate_admission(
            _base(spec), {"A": placement}, {"A": reference}, self.policy)
        self.assertAlmostEqual(result.movement, math.log(2) + self.policy.spill_penalty)
        self.assertGreaterEqual(result.movement, 0)
        self.assertEqual(result.pressure_delta, 0)

    def test_compact_reuse_is_bounded_and_separate_from_movement(self):
        spec = self.spec
        reference = SpatialAdmissionReference(
            8, 1, 1_000_000, 1_000_000,
            footprint_bytes=100_000, compact_reuse_eligible=True)
        usage = _usage(spec, noc=0, read=0)
        result = evaluate_admission(
            _base(spec), {"A": _placement(0, usage)},
            {"A": reference}, self.policy)
        self.assertEqual(result.movement, 0)
        self.assertEqual(result.reuse, 1)
        self.assertAlmostEqual(result.score, result.utility + 1)
        disabled = SpatialAdmissionReference(
            8, 1, 1_000_000, 1_000_000,
            footprint_bytes=100_000, compact_reuse_eligible=False)
        plain = evaluate_admission(
            _base(spec), {"A": _placement(0, usage)},
            {"A": disabled}, self.policy)
        self.assertEqual(plain.reuse, 0)

    def test_logical_footprint_deduplicates_views(self):
        from neuromta.system.software.utils.descriptor import MeshTensorDescriptor
        from neuromta.system.software.implementation.spatial_v3 import spatial_utils as su
        parent = MeshTensorDescriptor((4, 4), (2, 2), torch.bfloat16)
        view = MeshTensorDescriptor((4, 4), (2, 2), torch.bfloat16)
        view.bind_view(parent, "reshape")
        output = MeshTensorDescriptor((4, 4), (2, 2), torch.bfloat16)
        descriptor = SimpleNamespace(
            input_tensors=(parent, view), output_tensors=(output,))
        self.assertEqual(su._logical_tensor_footprint(descriptor), 64)

    def test_feasibility_is_independent_of_score(self):
        spec = self.spec
        usage = _usage(spec, noc=150)
        reference = _reference(usage)
        base = _base(spec)
        bad = evaluate_admission(
            base, {"A": _placement(0, usage), "B": _placement(0, usage)},
            {"A": reference, "B": reference}, self.policy)
        self.assertFalse(bad.feasible)
        self.assertEqual(bad.score, -math.inf)
        negative = evaluate_admission(
            base, {"A": _placement(0, usage)}, {"A": reference}, self.policy)
        self.assertTrue(negative.feasible)
        self.assertGreater(negative.score, 0)
        self.assertEqual(negative.pressure_delta, 0)
        self.assertEqual(base.ccg_vacancy[0], True)


if __name__ == "__main__":
    unittest.main()
