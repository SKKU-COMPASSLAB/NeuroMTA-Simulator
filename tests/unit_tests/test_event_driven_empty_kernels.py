"""Empty execution steps must not wait for events on unrelated cores."""

import unittest

from neuromta.framework import (
    Core, CoreCycleModel, Device, RPCMessage, ThreadGroup, VariableHandle,
    get_global_kernel_context, jit_prototype, new_parallel_thread,
)


@jit_prototype
def empty(core):
    pass


@jit_prototype
def timed(core, cycles):
    core.custom_command_with_ambiguous_func(lambda: None, cycles=cycles)


@jit_prototype
def short_work(core, parallel):
    for _ in range(3):
        if parallel:
            with new_parallel_thread():
                empty(core)
            core.parallel_merge()
        else:
            empty(core)
        timed(core, 1)


class EmptyServiceCore(Core):
    def empty_service(self):
        """RPC with no commands still needs a response and queue cleanup."""


class EventDrivenEmptyKernelTest(unittest.TestCase):
    def device(self):
        device = Device()
        device.workers = [EmptyServiceCore(index, CoreCycleModel()) for index in range(3)]
        return device.initialize()

    def run_until(self, device, condition, *, event_driven=True, limit=100):
        """Bound the number of engine steps so lost wakeups fail the test."""
        for count in range(limit):
            if condition():
                return count
            device.run_single_step(event_driven_mode=event_driven)
        self.fail("The engine did not finish pending work within the step limit.")

    def short_latency(self, *, competing, parallel, event_driven=True):
        device = self.device()
        core = device.workers[0]
        work = short_work(core, parallel).compile()
        core.dispatch_main_kernel("work", work)
        if competing:
            device.workers[2].dispatch_main_kernel("long", timed(device.workers[2], 1_000_000))
        self.run_until(device, lambda: core.is_idle, event_driven=event_driven)
        return work.commit_time

    def test_nested_empty_work_is_independent_of_other_cores(self):
        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                alone = self.short_latency(competing=False, parallel=parallel)
                competing = self.short_latency(competing=True, parallel=parallel)
                self.assertEqual(competing, alone)
                self.assertLess(competing, 100)

    def test_fixed_step_mode_still_completes_empty_work(self):
        self.assertLess(self.short_latency(competing=True, parallel=True, event_driven=False), 100)

    def test_finished_parallel_sibling_does_not_force_cycle_by_cycle_updates(self):
        device = self.device()
        core = device.workers[0]
        group = ThreadGroup()
        group.append(empty(core).compile())
        group.append(timed(core, 100_000).compile())
        self.assertEqual(group.get_remaining_cycles(core), 100_000)
        group.update_cycle_time(core, 100_000)
        self.assertTrue(group.is_finished(core))
        self.assertEqual(group.get_remaining_cycles(core), 0)

    def test_blocked_parallel_sibling_is_not_runnable(self):
        device = self.device()
        core = device.workers[0]
        blocked = timed(core, 10).compile()
        blocked.set_blocked(core, True)
        group = ThreadGroup()
        group.append(empty(core).compile())
        group.append(blocked)
        self.assertIsNone(group.get_remaining_cycles(core))
        self.assertFalse(group.is_finished(core))
        blocked.set_blocked(core, False)
        self.assertEqual(group.get_remaining_cycles(core), 10)

    def test_empty_main_kernel_retires_and_starts_queued_work(self):
        device = self.device()
        core = device.workers[0]
        first, second = empty(core).compile(), timed(core, 1).compile()
        hooks = []
        core.register_kernel_debug_hook(lambda _, kernel: hooks.append(kernel), filter_rpc=False)
        core.dispatch_main_kernel("work", first)
        core.dispatch_main_kernel("work", second)
        device.workers[2].dispatch_main_kernel("long", timed(device.workers[2], 1_000_000))
        self.run_until(device, lambda: core.is_idle)
        self.assertIsNotNone(first.issue_time)
        self.assertEqual(first.commit_time, 0)
        self.assertLess(second.commit_time, 100)
        self.assertEqual(hooks.count(first), 1)
        self.assertEqual(hooks.count(second), 1)

    def test_empty_rpc_sends_response_before_unrelated_work_finishes(self):
        device = self.device()
        source, service, competitor = device.workers
        request = RPCMessage(source.core_id, service.core_id, "empty_service")

        @jit_prototype
        def caller(core):
            core.async_rpc_send_req_msg(request)
            core.async_rpc_wait_rsp_msg(request)
            timed(core, 1)

        work = caller(source).compile()
        source.dispatch_main_kernel("caller", work)
        competitor.dispatch_main_kernel("long", timed(competitor, 1_000_000))
        self.run_until(device, lambda: source.is_idle and service.is_idle)
        self.assertLess(work.commit_time, 100)
        self.assertFalse(source._suspended_rpc_req_msg)
        self.assertFalse(service._dispatched_rpc_msg_mappings)

    def test_zero_cycle_blocking_command_waits_and_executes_once(self):
        device = self.device()
        core = device.workers[0]
        calls = []

        def block():
            calls.append("issue")
            get_global_kernel_context().set_blocked(core, True)

        @jit_prototype
        def waiting(core):
            core.custom_command_with_ambiguous_func(block, cycles=0)
            timed(core, 1)

        work = waiting(core).compile()
        core.dispatch_main_kernel("wait", work)
        self.assertIsNone(work.get_remaining_cycles(core))
        self.assertTrue(work.is_blocked)
        self.assertEqual(work._execution_cursor, 0)
        self.assertEqual(calls, ["issue"])
        work.set_blocked(core, False)
        self.run_until(device, lambda: core.is_idle)
        self.assertEqual(calls, ["issue"])

    def test_barrier_after_empty_step_waits_for_both_participants(self):
        device = self.device()
        arrivals, epoch = VariableHandle("arrivals"), VariableHandle("epoch")
        observations = []

        @jit_prototype
        def participant(core, delay):
            empty(core)
            timed(core, delay)
            core.var_atomic_barrier(arrivals, epoch, 2)
            core.custom_command_with_ambiguous_func(
                lambda: observations.append((core.core_id, epoch.value, device.timestamp)), cycles=1)

        for core, delay in zip(device.workers[:2], (1, 1000)):
            core.dispatch_main_kernel("barrier", participant(core, delay))
        self.run_until(device, lambda: all(core.is_idle for core in device.workers))
        self.assertEqual(len(observations), 2)
        self.assertTrue(all(epoch_value == 1 and time >= 1000
                            for _, epoch_value, time in observations))
        self.assertEqual(arrivals.value, 0)


if __name__ == "__main__":
    unittest.main()
