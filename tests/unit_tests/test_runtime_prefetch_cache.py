"""Tensor placement respects prefetch floors without owning physical buffers."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import sequential, spatial
from neuromta.system.software.utils.compiler import MeshDeviceCompiledTensorStats
from neuromta.system.software.utils.descriptor import MeshMemoryType
from neuromta.system.software.utils.runtime_utils import _tensor_cache_vacancy, plan_kernel_tensors
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain
from test_compiled_kernel_execution import tensor


class PrefetchCacheBudgetTest(unittest.TestCase):
    def test_fragmented_free_ranges_and_active_prefetch_are_counted_once(self):
        context = SimpleNamespace(local_cache_vacancy={0: [(0, 32), (64, 128)], 1: [(0, 64)]},
                                  _prefetch_cache_reserve_bytes={0: 40, 1: 32},
                                  _prefetch_reserved_bytes={0: 24, 1: 64})
        before = deepcopy(context.local_cache_vacancy)
        self.assertEqual(_tensor_cache_vacancy(context), {0: [(0, 32), (64, 112)], 1: [(0, 64)]})
        self.assertEqual(context.local_cache_vacancy, before)
        snapshot = {0: [(0, 8)], 1: []}
        self.assertEqual(_tensor_cache_vacancy(context, snapshot), {0: [], 1: []})
        self.assertEqual(snapshot, {0: [(0, 8)], 1: []})

    def test_warmup_allocation_and_scheduled_allocation_share_domain_floor(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = sequential.SequentialRuntime(device, prefetch_cache_reserve_ratio=0.25)
        context = runtime._device_rt_context
        core = int(device.get_ccg_tile_mesh()[0, 0])
        initial = deepcopy(context.local_cache_vacancy)
        capacity = sum(end - start for start, end in initial[core])
        self.assertEqual(context._prefetch_cache_reserve_bytes[core], capacity // 4)
        # Fits on one CCG without the policy, but exceeds its tensor allowance.
        tiles = (capacity - capacity // 4) // 2048 + 1
        descriptor = tensor((32, 32 * tiles), (32, 32)).to_local_cache()
        stats = MeshDeviceCompiledTensorStats(descriptor)
        kernel = SimpleNamespace(input_tensors=[descriptor], output_tensors=[])
        workload = SimpleNamespace(get_tensor_stats=lambda desc: stats)
        domain = MeshSchedulingDomain("isolated", device.get_ccg_tile_mesh()[:1, :1], tuple(context.dma_tile_ids))
        plan = plan_kernel_tensors(context, workload, kernel, domain.ccg_tile_mesh, {}, domain)
        self.assertEqual(plan[0][0][1].mem_type, MeshMemoryType.DEVICE_MEMORY)
        # Other domains have abundant free cache, but cannot supply this tensor.
        self.assertEqual(context.local_cache_vacancy, initial)
        self.assertTrue(runtime.kernel_materializer.place_tensor_stats(stats, ccg_ids=[core]))
        self.assertEqual(stats.mem_type, MeshMemoryType.DEVICE_MEMORY)
        self.assertEqual(context.local_cache_vacancy, initial)

    def test_full_domain_fallback_and_batch_snapshots_keep_each_core_floor(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        runtime = spatial.SpatialRuntime(device, prefetch_cache_reserve_ratio=0.25)
        context = runtime._device_rt_context
        mesh = device.get_ccg_tile_mesh()[:1, :1]
        core = int(mesh[0, 0])
        capacity = sum(end - start for start, end in context.local_cache_vacancy[core])
        descriptor = tensor((32, 32 * (capacity // 2048)), (32, 32)).to_local_cache()
        stats = MeshDeviceCompiledTensorStats(descriptor)
        kernel = SimpleNamespace(input_tensors=[descriptor], output_tensors=[])
        workload = SimpleNamespace(get_tensor_stats=lambda desc: stats)
        snapshot = deepcopy(context.local_cache_vacancy)
        for _ in range(2):
            plan = plan_kernel_tensors(context, workload, kernel, mesh, {}, local_vacancy_snapshot=snapshot)
            self.assertIsNotNone(plan)
            placement = plan[0][0][1]
            self.assertEqual(placement.mem_type, MeshMemoryType.LOCAL_CACHE)
            self.assertGreater(len(placement.owner_ids), 1)
            for bank in plan[1]:
                context._update_memory_allocation_info(snapshot[bank.owner_id], bank.addr, bank.size)
            for owner, ranges in snapshot.items():
                self.assertGreaterEqual(sum(end - start for start, end in ranges), context._prefetch_cache_reserve_bytes[owner])

    def test_zero_ratio_preserves_available_ranges_and_full_ratio_hides_them(self):
        for ratio in (0.0, 1.0):
            device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
            runtime = sequential.SequentialRuntime(device, prefetch_cache_reserve_ratio=ratio)
            context = runtime._device_rt_context
            vacancy = _tensor_cache_vacancy(context)
            self.assertEqual(vacancy, context.local_cache_vacancy if ratio == 0 else {core: [] for core in context.ccg_tile_ids})

    def test_invalid_reserve_ratio_is_rejected(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        for value in (True, -0.1, 1.1, float("nan"), float("inf"), "0.25", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "prefetch_cache_reserve_ratio"):
                sequential.SequentialRuntime(device, prefetch_cache_reserve_ratio=value)


if __name__ == "__main__":
    unittest.main()
