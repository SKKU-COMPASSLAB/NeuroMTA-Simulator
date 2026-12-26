"""Deadline events, ordering after dropped requests, and reservation cleanup."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation import sequential, preemptive, virtual, spatial
from neuromta.system.software.utils.runtime import MeshKernelState
from test_compiled_kernel_execution import compile_one, kernels


class RuntimeSLOTest(unittest.TestCase):
    def prepare(self, runtime_type=sequential.SequentialRuntime):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        return device, runtime_type(device, prefetch_cache_reserve_ratio=.25)

    def submit(self, runtime, device, key, *, budget=None, arrival=0, parents=(), mode='terminal'):
        workload, _ = compile_one(device, kernels()['linear'])
        return runtime.submit(workload, workload_id=key, arrival_cycle=arrival, slo_cycles=budget,
                              dependent_workload_ids=parents, dependency_mode=mode)

    def test_all_policies_expire_waiting_requests_and_drain_real_rpc(self):
        for cls in (sequential.SequentialRuntime, preemptive.PreemptiveRuntime, virtual.VirtualRuntime, spatial.SpatialRuntime):
            with self.subTest(runtime=cls.__name__):
                device, runtime = self.prepare(cls)
                before = deepcopy(runtime._device_rt_context.local_cache_vacancy)
                for i in range(3):
                    self.submit(runtime, device, f'r{i}', budget=10, arrival=i*5, parents=(f'r{i-1}',) if i else ())
                self.assertEqual(runtime.run(collect_jobs=False), 1)
                first, second, third = runtime.workloads
                self.assertEqual([s.violation_cycle for s in runtime.workloads], [10, 15, 20])
                self.assertGreater(first.termination_cycle, third.termination_cycle)
                self.assertEqual(third.dependency_release_cycle, first.termination_cycle)
                self.assertIsNone(second.start_cycle)
                self.assertTrue(all(s.is_terminal and not s.is_completed for s in runtime.workloads))
                self.assertEqual(first.kernel_log[0].state, MeshKernelState.ABORTED)
                self.assertFalse(runtime._running_kernel_ids)
                self.assertFalse(runtime.kernel_materializer.scheduler._kernel_prefetch_plans)
                self.assertFalse(runtime._device_rt_context._prefetch_reserved_bytes)
                self.assertEqual(runtime._device_rt_context.local_cache_vacancy, before)
                self.assertTrue(all(runtime._device_rt_context.ccg_kernel_vacancy.values()))
                if cls is spatial.SpatialRuntime:
                    self.assertFalse(runtime.kernel_materializer.scheduler._active_by_kernel)

    def test_later_request_can_succeed_after_predecessor_violation(self):
        device, runtime = self.prepare()
        self.submit(runtime, device, 'r0', budget=10)
        self.submit(runtime, device, 'r1', budget=100_000, arrival=5, parents=('r0',))
        runtime.run(collect_jobs=False)
        first, second = runtime.workloads
        self.assertEqual(first.status, 'SLO_VIOLATED')
        self.assertEqual(second.status, 'COMPLETED')
        self.assertGreaterEqual(second.start_cycle, first.termination_cycle)
        self.assertEqual(second.deadline_cycle, 100_005)

    def test_deadline_before_exact_completion_and_after(self):
        device, runtime = self.prepare()
        self.submit(runtime, device, 'probe', budget=100_000)
        runtime.run(collect_jobs=False)
        completion = runtime.workloads[0].completion_cycle
        for budget, success in ((completion - 1, False), (completion, True), (completion + 1, True)):
            device, runtime = self.prepare()
            self.submit(runtime, device, 'r', budget=budget)
            runtime.run(collect_jobs=False)
            self.assertEqual(runtime.workloads[0].is_completed, success, (budget, completion))

    def test_success_dependency_failure_does_not_deadlock(self):
        device, runtime = self.prepare()
        self.submit(runtime, device, 'r0', budget=1)
        self.submit(runtime, device, 'r1', parents=('r0',), mode='success')
        runtime.run(collect_jobs=False)
        self.assertEqual(runtime.workloads[1].status, 'DEPENDENCY_FAILED')
        self.assertIsNone(runtime.workloads[1].violation_cycle)

    def test_report_excludes_aborted_responses_from_success_statistics(self):
        from scripts.dac2027.common.reporting import save_slo_profiles, summarize_slo_requests
        device, runtime = self.prepare()
        self.submit(runtime, device, 'r0', budget=10)
        self.submit(runtime, device, 'r1', budget=100_000, arrival=5, parents=('r0',))
        runtime.run(collect_jobs=False)
        records = [{'workload_id': f'r{i}', 'request_index': i, 'period_ms': 1, 'slo_ms': 50} for i in range(2)]
        with TemporaryDirectory() as directory:
            rows = save_slo_profiles(runtime, Path(directory), {'r0': 'task', 'r1': 'task'}, records)
        self.assertIsNone(rows[0]['response_ms'])
        self.assertIsNotNone(rows[1]['response_ms'])
        summaries = summarize_slo_requests(rows, 100, device.global_context.config.processor_clock_freq, ['task'])
        self.assertEqual(summaries[0]['slo_violation_rate'], .5)
        self.assertEqual(summaries[0]['mean_response_ms'], rows[1]['response_ms'])

    def test_missing_dependency_cycle_and_invalid_budget_fail(self):
        for parents in (('missing',), ('r1',)):
            device, runtime = self.prepare()
            self.submit(runtime, device, 'r0', parents=parents)
            if parents == ('r1',):
                self.submit(runtime, device, 'r1', parents=('r0',))
            with self.assertRaises(ValueError):
                runtime.run(collect_jobs=False)
        device, runtime = self.prepare()
        for budget in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                self.submit(runtime, device, 'r', budget=budget)


if __name__ == '__main__':
    unittest.main()
