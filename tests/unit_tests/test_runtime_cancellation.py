"""Command-boundary termination preserves issued RPCs and unrelated jobs."""
import unittest
import numpy as np
from neuromta.framework import jit_prototype, new_parallel_thread
from neuromta.framework.profiler import CommandTracer
from neuromta.system.hardware.base_accelerator import HostJob
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig


@jit_prototype
def _compute_pair(core):
    core.compute(n_ops=10_000_000)
    core.compute(n_ops=20_000_000)


@jit_prototype
def _parallel_pairs(core):
    for _ in range(2):
        with new_parallel_thread():
            _compute_pair(core)
    core.parallel_merge()
    core.compute(n_ops=30_000_000)


@jit_prototype
def _never_compile(core):
    raise AssertionError('A cancelled queued prototype was compiled.')


@jit_prototype
def _dma_then_compute(core, address, sync):
    core.dma_read_memory(address, 4096, sync=sync)
    core.compute(n_ops=20_000_000)


class RuntimeCancellationTest(unittest.TestCase):
    def prepare(self, function, *args):
        device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
        core_id = int(device.get_ccg_tile_mesh()[0, 0])
        tracer = CommandTracer(device)
        job = HostJob().enable_termination()
        job.device, job.core_mesh = device, np.array([[core_id]])
        job.add_program('commands', function(device.get_ccg_tile(core_id), *args))
        job.dispatch()
        return device, core_id, tracer, job

    def drain(self, device, job):
        device.host_run_until(stop_condition=lambda: job.is_terminated, max_timestamp=device.timestamp + 100_000_000)
        self.assertTrue(job.is_terminated)
        self.assertFalse(job._main_kernels)
        self.assertFalse(job._pending_rpc)
        self.assertFalse(job.is_committed)

    def test_command_and_recursive_threadgroup_suffix_are_not_executed(self):
        for function, expected in ((_compute_pair, 1), (_parallel_pairs, 2)):
            device, core, tracer, job = self.prepare(function)
            device.host_run_until(max_timestamp=20)
            job.request_termination()
            job.request_termination()
            self.drain(device, job)
            commands = [command for stream in tracer.command_trace[core].values() for command in stream if command.cmd_id == 'compute']
            self.assertEqual(len(commands), expected)
            self.assertTrue(all(command.kwargs == {'n_ops': 10_000_000} for command in commands))

    def test_queued_prototypes_removed_and_other_owner_kept(self):
        device, core, tracer, job = self.prepare(_compute_pair)
        job_program = _never_compile(device.get_ccg_tile(core))
        job_program.dispatch('commands', host_job=job)
        other = HostJob().enable_termination()
        other.device, other.core_mesh = device, np.array([[core]])
        other.add_program('commands', _compute_pair(device.get_ccg_tile(core)))
        other.dispatch()
        device.host_run_until(max_timestamp=20)
        job.request_termination()
        self.drain(device, job)
        device.host_run_until(stop_condition=lambda: other.is_completed, max_timestamp=device.timestamp + 100_000_000)
        self.assertTrue(other.is_completed)

    def test_sync_and_async_issued_rpc_drain_before_job_termination(self):
        for sync in (True, False):
            device = MeshAccelerator(**MeshAcceleratorConfig.small()).initialize()
            core = int(device.get_ccg_tile_mesh()[0, 0])
            address = device.mem_context.get_instance_addr(0, 0)
            tracer = CommandTracer(device)
            job = HostJob().enable_termination()
            job.device, job.core_mesh = device, np.array([[core]])
            job.add_program('commands', _dma_then_compute(device.get_ccg_tile(core), address, sync))
            job.dispatch()
            device.host_run_until(stop_condition=lambda: bool(job._pending_rpc), max_timestamp=100)
            self.assertTrue(job._pending_rpc)
            before = device.timestamp
            job.request_termination()
            self.assertFalse(job.is_terminated)
            self.drain(device, job)
            self.assertGreater(device.timestamp, before)
            commands = [command for stream in tracer.command_trace[core].values() for command in stream]
            self.assertFalse(any(command.cmd_id == 'compute' for command in commands))

    def test_prefetch_barrier_is_released_after_all_main_paths_are_truncated(self):
        from tests.unit_tests.test_runtime_prefetch import PrefetchExecutionTest
        from neuromta.system.software.utils.runtime_utils import build_mesh_kernel, _materialize_mesh_kernel_job
        device, runtime, workload, stats, mesh, vacancy = PrefetchExecutionTest().prepare()
        kernel = build_mesh_kernel(runtime._device_rt_context, workload, stats,
            runtime.kernel_materializer.mesh_kernel_class_map, core_mesh=mesh,
            prefetch=True, local_vacancy_snapshot=vacancy)
        job = _materialize_mesh_kernel_job(device, mesh, kernel).enable_termination()
        job.dispatch()
        device.host_run_until(max_timestamp=6_000_000)
        self.assertTrue(any(root.is_blocked for root in job._main_kernels))
        job.request_termination()
        self.drain(device, job)


if __name__ == '__main__':
    unittest.main()
