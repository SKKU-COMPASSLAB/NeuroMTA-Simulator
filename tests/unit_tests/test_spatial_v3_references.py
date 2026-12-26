"""Fixed standalone references and weighted tile budgets for V3 STEP 4."""

from types import SimpleNamespace
from dataclasses import replace
import math
from compiler_test_utils import target_workload

import unittest

import numpy as np
import torch

from neuromta.system.hardware.mesh_accelerator import (
    MeshAccelerator, MeshAcceleratorConfig, MeshAcceleratorRuntimeContext,
)
from neuromta.system.software.implementation.spatial_v3.spatial_utils import (
    ActiveResourceScope, SpatialAdmissionPolicy, SpatialAdmissionReference,
    assign_tile_budgets, build_kernel_spec, prepare_references,
    preferred_standalone_cores,
    snapshot_base_context,
)
from neuromta.system.software.utils.compiler import MeshDeviceCompiledWorkload
from neuromta.system.software.utils.descriptor import (
    MeshMemoryBankDescriptor, MeshTensorDescriptor,
)
from neuromta.system.software.utils.kernel import (
    MESH_KERNEL_ELEMENTWISE, MESH_KERNEL_REDUCTION,
)
from neuromta.system.software.utils.scheduler import (
    MeshReadyKernelInfo, MeshSchedulingContext, MeshSchedulingDomain,
)


def _tensor():
    return MeshTensorDescriptor((4, 8), (4, 4), torch.bfloat16)


def _ready(execution_id, *, priority=0, weight=1):
    return MeshReadyKernelInfo(
        execution_id=execution_id, workload_id=execution_id,
        ready_cycle=0, waiting_cycles=0, kernel_index=0,
        arrival_cycle=0, submission_index=0,
        kernel_id="kernel", priority=priority, weight=weight,
    )


class SpatialV3ReferencesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()

    def setUp(self):
        self.runtime = MeshAcceleratorRuntimeContext(self.device)
        self.domain = MeshSchedulingDomain(
            "device", self.device.get_ccg_tile_mesh(),
            tuple(self.runtime.dma_tile_ids))
        self.policy = SpatialAdmissionPolicy()
        self.first_tile = int(self.domain.ccg_tile_mesh[0, 0])
        self.runtime.ccg_kernel_vacancy[self.first_tile] = False
        scope = ActiveResourceScope.from_dispatch(
            "running", [[self.first_tile]], 100,
            np.zeros((*self.device.icnt_context.config.shape, 4)),
            np.zeros(len(self.runtime.dma_tile_ids)))
        self.base = snapshot_base_context(
            self.runtime,
            MeshSchedulingContext(self.device.timestamp, (), ("running",)),
            {"running": scope}, committed_tensor_stats=(),
            persistent_state_placements={})

    def _kernel(self, execution_id, *, committed=False):
        source, target = _tensor(), _tensor()
        descriptor = MESH_KERNEL_ELEMENTWISE(source, target, ops_per_element=1)
        workload = MeshDeviceCompiledWorkload()
        workload.add_tensor_stats("source", source)
        workload.add_tensor_stats("target", target)
        workload.add_kernel_stats("kernel", descriptor)
        if committed:
            stats = workload.get_tensor_stats(source)
            storage = self.runtime.plan_tensor_storage(source, list(self.runtime.dma_tile_ids), local=False)
            self.runtime.reserve_tensor_storage(storage)
            stats.place(storage)
            base = snapshot_base_context(
                self.runtime,
                MeshSchedulingContext(self.device.timestamp, (), ("running",)),
                self.base.active_scopes, committed_tensor_stats=(stats,),
                persistent_state_placements={})
        else:
            base = self.base
        spec = build_kernel_spec(
            execution_id, target_workload(workload, self.runtime), "kernel", self.runtime, self.domain,
            base_context=base)
        return spec, base, workload

    def test_canonical_reference_ignores_active_compute_but_preserves_tensor(self):
        spec, base, workload = self._kernel("A", committed=True)
        source = workload.get_tensor_stats("source")
        expected = source[(0, 0)].addr
        source.tile_placement.base_offset += 128
        ready = {"A": _ready("A")}
        with self.assertLogs(
                "neuromta.system.software.implementation.spatial_v3.spatial_utils",
                level="INFO") as captured:
            prepared = prepare_references(
                (spec,), ready, base, self.runtime, self.policy)
        placement = prepared.standalone_placements["A"]
        self.assertEqual(tuple(placement.mesh.shape), (1, 2))
        self.assertEqual(int(placement.mesh[0, 0]), self.first_tile)
        self.assertFalse(base.ccg_vacancy[self.first_tile])
        self.assertFalse(self.runtime.ccg_kernel_vacancy[self.first_tile])
        fixed = dict(placement.tensor_plan.tensor_placements)[source]
        self.assertEqual(fixed.resolve_tile((0, 0)).addr, expected)
        reference = prepared.references["A"]
        self.assertEqual(reference.n_ccg_req, spec.n_ccg_req)
        self.assertEqual(reference.dma_bytes, placement.usage.total_dma_bytes)
        self.assertEqual(reference.noc_byte_hops, placement.usage.noc_byte_hops)
        self.assertTrue(any("score_weight=" in line for line in captured.output))
        self.assertTrue(any("window_cap=" in line for line in captured.output))
        again = prepare_references(
            (spec,), ready, base, self.runtime, self.policy)
        np.testing.assert_array_equal(
            placement.mesh, again.standalone_placements["A"].mesh)
        self.assertEqual(reference, again.references["A"])
        with self.assertRaises(TypeError):
            prepared.references["A"] = reference

    def test_single_kernel_mesh_target_is_chosen_before_placement(self):
        spec, _, _ = self._kernel("A")
        policy = SpatialAdmissionPolicy(max_tensor_tiles_per_core=256)
        for side, expected in ((256, 2), (512, 2), (2048, 32)):
            source = MeshTensorDescriptor((side, side), (32, 32), torch.bfloat16)
            output = MeshTensorDescriptor((side, side), (32, 32), torch.bfloat16)
            descriptor = MESH_KERNEL_ELEMENTWISE(source, output)
            candidate = replace(
                spec, kernel_stats=SimpleNamespace(kernel_desc=descriptor),
                n_ccg_cap=32, n_ccg_req=32)
            self.assertEqual(preferred_standalone_cores(candidate, policy), expected)
        source = MeshTensorDescriptor((512, 512), (32, 32), torch.bfloat16)
        output = MeshTensorDescriptor((512, 1), (32, 1), torch.bfloat16)
        descriptor = MESH_KERNEL_REDUCTION(source, output)
        candidate = replace(
            spec, kernel_stats=SimpleNamespace(kernel_desc=descriptor),
            n_ccg_cap=32, n_ccg_req=32)
        self.assertEqual(preferred_standalone_cores(candidate, policy), 1)
        large_source = MeshTensorDescriptor((2048, 2048), (32, 32), torch.bfloat16)
        large_output = MeshTensorDescriptor((2048, 1), (32, 1), torch.bfloat16)
        large = replace(candidate, kernel_stats=SimpleNamespace(
            kernel_desc=MESH_KERNEL_REDUCTION(large_source, large_output)))
        self.assertEqual(preferred_standalone_cores(large, policy), 32)
        fixed = self.domain.ccg_tile_mesh[:1, :4]
        self.assertEqual(preferred_standalone_cores(
            replace(candidate, fixed_mesh=fixed), policy), 4)

    def test_priority_and_admission_opportunity_age_are_frozen(self):
        spec, base, _ = self._kernel("A")
        info = _ready("A", priority=10, weight=2)
        prepared = prepare_references(
            (spec,), {"A": info}, base, self.runtime, self.policy,
            admission_opportunities={"A": 2})
        expected = 2 * math.exp(self.policy.priority_gain * 10) * (
            1 + self.policy.aging_gain * 2)
        self.assertAlmostEqual(prepared.references["A"].weight, expected)
        self.assertEqual(prepared.weight_log[0][:4], ("A", 2.0, 10, 2))
        self.assertEqual(prepared.references["A"].n_ccg_req, spec.n_ccg_req)
        with self.assertRaises(ValueError):
            prepare_references(
                (spec,), {"A": info}, base, self.runtime, self.policy,
                admission_opportunities={"A": -1})

    def test_budget_reserves_every_minimum_then_distributes_by_weight(self):
        specs = tuple(SimpleNamespace(
            execution_id=name, min_ccg=1, n_ccg_cap=4)
            for name in ("A", "B", "C"))
        refs = {name: SpatialAdmissionReference(4, weight, 0, 0)
                for name, weight in (("A", 3), ("B", 1), ("C", 1))}
        base = SimpleNamespace(ccg_vacancy=dict.fromkeys(range(8), True))
        budget = assign_tile_budgets(specs, refs, base)
        self.assertEqual(sum(budget.values()), 8)
        self.assertTrue(all(value >= 1 for value in budget.values()))
        self.assertGreater(budget["A"], budget["B"])
        self.assertGreater(budget["A"], budget["C"])
        self.assertEqual(sum(assign_tile_budgets(specs[:1], refs, base).values()), 4)
        self.assertEqual(refs["A"].n_ccg_req, 4)
        self.assertTrue(any(budget[name] / refs[name].n_ccg_req < 1
                            for name in budget))
        with self.assertRaises(TypeError):
            budget["A"] = 0

    def test_two_kernel_window_reduces_budget_without_changing_reference(self):
        specs = (
            SimpleNamespace(execution_id="A", min_ccg=1, n_ccg_cap=3),
            SimpleNamespace(execution_id="B", min_ccg=1, n_ccg_cap=3),
        )
        refs = {name: SpatialAdmissionReference(3, 1, 0, 0)
                for name in ("A", "B")}
        base = SimpleNamespace(ccg_vacancy=dict.fromkeys(range(3), True))
        single = assign_tile_budgets(specs[:1], refs, base)
        pair = assign_tile_budgets(specs, refs, base)
        self.assertEqual(single["A"], 3)
        self.assertEqual(set(pair), {"A", "B"})
        self.assertEqual(sum(pair.values()), 3)
        self.assertTrue(all(pair[name] >= 1 for name in pair))
        self.assertEqual(refs["A"].n_ccg_req, 3)
        self.assertEqual(refs["B"].n_ccg_req, 3)
        self.assertTrue(any(pair[name] / refs[name].n_ccg_req < 1
                            for name in pair))
        impossible = (
            SimpleNamespace(execution_id="A", min_ccg=2, n_ccg_cap=3),
            SimpleNamespace(execution_id="B", min_ccg=2, n_ccg_cap=3),
        )
        self.assertIsNone(assign_tile_budgets(impossible, refs, base))

    def test_references_and_ready_order_stay_fixed_across_windows(self):
        first, base, _ = self._kernel("A")
        second, _, _ = self._kernel("B")
        ordered = (second, first)
        ready = {"A": _ready("A", weight=1),
                 "B": _ready("B", weight=2)}
        prepared = prepare_references(
            ordered, ready, base, self.runtime, self.policy,
            admission_opportunities={"B": 3})
        self.assertEqual(tuple(prepared.references), ("B", "A"))
        self.assertEqual(tuple(row[0] for row in prepared.weight_log),
                         ("B", "A"))
        frozen = tuple((key, value.n_ccg_req, value.weight,
                        value.dma_bytes, value.noc_byte_hops)
                       for key, value in prepared.references.items())
        limited = SimpleNamespace(
            ccg_vacancy=dict.fromkeys(range(3), True))
        one = assign_tile_budgets(
            ordered[:1], prepared.references, limited)
        pair = assign_tile_budgets(
            ordered, prepared.references, limited)
        self.assertEqual(one["B"], second.n_ccg_cap)
        self.assertEqual(sum(pair.values()), 3)
        self.assertTrue(all(pair[item.execution_id] >= item.min_ccg
                            for item in ordered))
        self.assertEqual(
            frozen,
            tuple((key, value.n_ccg_req, value.weight,
                   value.dma_bytes, value.noc_byte_hops)
                  for key, value in prepared.references.items()))

    def test_preplaced_kernel_keeps_fixed_mesh_in_reference(self):
        spec, base, workload = self._kernel("A")
        fixed = self.domain.ccg_tile_mesh[:1, :1]
        workload.get_kernel_stats("kernel").place(fixed)
        placed_spec = build_kernel_spec(
            "A", target_workload(workload, self.runtime), "kernel", self.runtime, self.domain,
            base_context=base)
        prepared = prepare_references(
            (placed_spec,), {"A": _ready("A")},
            base, self.runtime, self.policy)
        np.testing.assert_array_equal(
            prepared.standalone_placements["A"].mesh, fixed)
        self.assertEqual(prepared.references["A"].n_ccg_req,
                         placed_spec.n_ccg_req)

    def test_policy_validates_search_budgets_and_reference_floors(self):
        self.assertGreater(self.policy.epsilon_dma, 0)
        self.assertGreater(self.policy.epsilon_noc, 0)
        self.assertGreater(self.policy.window_cap, 0)
        self.assertGreaterEqual(self.policy.seed_probe_budget, 0)
        with self.assertRaises(ValueError):
            SpatialAdmissionPolicy(window_cap=0)
        with self.assertRaises(ValueError):
            SpatialAdmissionPolicy(seed_probe_budget=-1)
        with self.assertRaises(ValueError):
            SpatialAdmissionPolicy(epsilon_dma=0)


if __name__ == "__main__":
    unittest.main()
