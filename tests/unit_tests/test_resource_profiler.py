"""Physical-resource accounting, hook transparency, and profile exports."""

from compiler_test_utils import bind_kernel_builder

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from neuromta.component.context.icnt_context import IcntSimulator
from neuromta.component.context.mem_context import MemorySimulator
from neuromta.component.profiler import ResourceProfiler
from neuromta.component.profiler.profiler import _BusyIntervals, _Runs, _window_totals
from neuromta.framework.core import Command, jit_prototype
from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig
from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
from neuromta.system.software.implementation.preemptive import PreemptiveCompiler, PreemptiveRuntime
from neuromta.system.software.implementation.spatial import SpatialCompiler, SpatialRuntime, SpatialScheduler
from neuromta.system.software.implementation.spatial_utils import generate_spatial_schedule
from neuromta.system.hardware.mesh_accelerator import MeshAcceleratorRuntimeContext
from neuromta.system.software.implementation.virtual import VirtualCompiler, VirtualRuntime
from neuromta.system.software.utils.descriptor import MeshDeviceDescriptor, MeshTensorDescriptor
from neuromta.system.software.utils.kernel import MESH_KERNEL_ELEMENTWISE
from neuromta.system.software.utils.scheduler import MeshSchedulingDomain


@jit_prototype
def long_compute(core):
    core.compute(n_ops=4_000_000)


class ResourceProfilerTest(unittest.TestCase):
    def device(self, *, channels=1):
        config = MeshAcceleratorConfig.small()
        config["mem_config"].n_channel_per_instance = channels
        # Serialization accounting tests intentionally use an exact 64 B/cycle
        # bus; protocol-dependent rates are exercised in bandwidth tests.
        config["mem_config"].lightweight_channel_bandwidth_bytes_per_cycle = 64
        return MeshAccelerator(**config).initialize()

    def test_interval_search_matches_full_history_for_half_open_windows(self):
        runs, busy = _Runs(), _BusyIntervals()
        for start, end, rate in ((0, 5, 64), (5, 6, 8), (8, 15, 64), (15, 19, 64), (25, 30, 16)):
            runs.add(start, end, rate)
        # Compute completion order need not match issue order.
        for start, end in ((12, 19), (1, 5), (8, 13), (25, 30)):
            busy.add(start, end)
        for series in (runs, busy):
            all_segments = list(series.segments())
            for start in range(33):
                for length in (1, 3, 7, 40):
                    end = start + length
                    with self.subTest(series=type(series).__name__, start=start, end=end):
                        selected = list(series.segments(start, end))
                        self.assertEqual(selected, [row for row in all_segments if row[0] < end and row[1] > start])
                        for width in (1, 4, 13):
                            np.testing.assert_array_equal(
                                _window_totals(selected, start, end, width),
                                _window_totals(all_segments, start, end, width))

    def test_compute_union_warmup_and_common_denominator(self):
        device = self.device()
        with ResourceProfiler(device, start_cycle=5, end_cycle=16,
                              window_cycles=4) as profiler:
            core = device.ccg_tiles[0]
            for start, end in ((7, 12), (2, 8), (15, 20), (9, 11)):
                core.run_command_debug_hook(None, Command("compute"), start, end)
            core.run_command_debug_hook(None, Command("async_rpc_wait_rsp_msg"), 0, 99)
            result = profiler.summary()
            row = result["ccg"][0]
            self.assertEqual(row["compute_busy_cycles"], 8)
            self.assertAlmostEqual(row["utilization"], 8 / 11)
            self.assertEqual(result["ccg"][1]["utilization"], 0)
            self.assertAlmostEqual(result["mean_ccg_utilization"], 1 / 11)
            windows = list(profiler._timeseries("ccg", 16))[:3]
            self.assertEqual([r["compute_busy_cycles"] for r in windows], [4, 3, 1])
            json.dumps(result, allow_nan=False)

    def test_unfinished_compute_snapshot_is_pure_and_survives_detach(self):
        device = self.device()
        profiler = ResourceProfiler(device, noc=False, dma=False, window_cycles=2)
        long_compute(device.ccg_tiles[0]).dispatch(slot_id="EX")
        device.host_run_until(max_timestamp=5)
        timestamp = device.timestamp
        before = profiler.summary()
        self.assertEqual(device.timestamp, timestamp)
        self.assertGreater(before["ccg"][0]["compute_busy_cycles"], 0)
        self.assertLessEqual(before["ccg"][0]["utilization"], 1)
        profiler.detach()
        device.host_run_until(max_timestamp=10)
        after = profiler.summary()
        self.assertEqual(before["ccg"], after["ccg"])
        self.assertEqual(after["config"]["end_cycle"], 5)

    def test_request_interval_views_clip_compute_and_preexisting_transfers(self):
        device = self.device()
        with ResourceProfiler(device, end_cycle=20, window_cycles=3) as source:
            key = next(iter(source._noc))
            core = device.ccg_tiles[0]
            core.run_command_debug_hook(None, Command("compute"), 1, 11)
            # A request starting at cycle 5 must see service reserved earlier.
            source._on_noc(key, 2, 12, 10, 64, 1)
            source._on_dma((0, 0), 3, 13, 640, False, 64)
            before = source.summary()
            handles = dict(source._core_handles)
            with source.interval(5, 9) as first:
                report = first.summary()
                self.assertEqual(report["config"]["measurement_cycles"], 4)
                self.assertEqual(report["ccg"][0]["compute_busy_cycles"], 4)
                self.assertEqual(sum(r["bytes"] for r in report["noc"]), 256)
                self.assertEqual(sum(r["bytes"] for r in report["dma"]), 256)
                windows = list(first._timeseries("noc", 9))
                active = [r for r in windows if r["bytes"]]
                self.assertEqual([(r["window_start_cycle"], r["window_end_cycle"], r["bytes"])
                                  for r in active], [(5, 8, 192), (8, 9, 64)])
            second = source.interval(8, 12).summary()
            self.assertEqual(second["ccg"][0]["compute_busy_cycles"], 3)
            self.assertEqual(sum(r["bytes"] for r in second["dma"]), 256)
            self.assertEqual(source._core_handles, handles)
            self.assertEqual(source.summary(), before)
            for bounds in ((-1, 8), (5, 5), (5, 21)):
                with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                    source.interval(*bounds)
            with self.assertRaises(ValueError):
                first.interval(4, 7)

    def test_interval_view_observes_pending_compute_without_owning_hooks(self):
        device = self.device()
        with ResourceProfiler(device, noc=False, dma=False) as source:
            long_compute(device.ccg_tiles[0]).dispatch(slot_id="EX")
            device.host_run_until(max_timestamp=5)
            with source.interval(2, 5) as request:
                report = request.summary()
                self.assertEqual(report["ccg"][0]["compute_busy_cycles"], 3)
            device.host_run_until(max_timestamp=10)
            self.assertEqual(request.summary()["ccg"], report["ccg"])
            self.assertGreater(source.summary()["ccg"][0]["compute_busy_cycles"], 3)

    def configure_noc(self, device):
        config = device.icnt_context.config
        config.flit_size = 8
        config.lightweight_flits_per_cycle_per_channel = 3
        config.lightweight_injection_flits_per_cycle = 3
        config.lightweight_egress_flits_per_cycle = 3
        config.lightweight_router_latency_cycles = 0
        config.lightweight_link_latency_cycles = 0
        config.lightweight_packet_startup_cycles = 0

    def noc_request(self, simulator, device, **options):
        return simulator.send_request(src_core_id=device.ccg_tiles[0].core_id,
                                      dst_core_id=device.mem_tiles[0].core_id,
                                      data_size=33, is_write=True, **options)

    def test_noc_padding_partial_cycle_and_unused_links(self):
        device = self.device()
        self.configure_noc(device)
        with ResourceProfiler(device, start_cycle=2, end_cycle=5,
                              window_cycles=2) as profiler:
            detail = self.noc_request(device.icnt_context.simulator, device, profile=True)
            link = next(r for r in detail["payloads"][0]["resources"]
                        if r["kind"] == "physical_channel")
            self.assertEqual((link["start_cycle"], link["finish_cycle"]), (1, 3))
            rows = profiler.summary()["noc"]
            active = [r for r in rows if r["bytes"]]
            self.assertEqual(len(rows), 96)
            self.assertEqual(len(active), 1)
            # Five 8-byte flits: 24 bytes in cycle 1, 16 in cycle 2.
            self.assertEqual(active[0]["bytes"], 16)
            self.assertEqual(active[0]["max_bytes_per_cycle"], 8)
            self.assertEqual(active[0]["min_bytes_per_cycle"], 0)
            self.assertAlmostEqual(active[0]["avg_bytes_per_cycle"], 16 / 3)
            self.assertAlmostEqual(active[0]["avg_gbps"], 16 / 3 * profiler.clock_hz / 1e9)

    def test_noc_flit_bytes_counted_on_each_hop_and_subnet(self):
        device = self.device()
        device.icnt_context.config.max_payload_size = 1
        with ResourceProfiler(device, end_cycle=1000, window_cycles=100) as profiler:
            source, target = device.ccg_tiles[0].core_id, device.ccg_tiles[-1].core_id
            simulator = device.icnt_context.simulator
            detail = simulator.send_request(source, target, 65, True, profile=True)
            expected = sum(p["n_flits"] * simulator.config.flit_size * p["hop_count"]
                           for p in detail["payloads"])
            rows = profiler.summary()["noc"]
            self.assertEqual(sum(row["bytes"] for row in rows), expected)
            self.assertEqual({row["subnet"] for row in rows if row["bytes"]}, {0, 1})

    def test_long_service_spanning_complete_and_partial_windows(self):
        device = self.device()
        config = device.icnt_context.config
        config.lightweight_packet_startup_cycles = 0
        config.lightweight_router_latency_cycles = 0
        config.lightweight_link_latency_cycles = 0
        with ResourceProfiler(device, start_cycle=1, end_cycle=20,
                              window_cycles=4) as profiler:
            device.icnt_context.simulator.send_request(
                device.ccg_tiles[0].core_id, device.mem_tiles[0].core_id,
                20 * config.flit_size, True)
            # Link serialization is [1, 21); the selected interval is fully busy.
            row = next(row for row in profiler.summary()["noc"] if row["bytes"])
            self.assertEqual(row["bytes"], 19 * config.flit_size)
            self.assertEqual(row["avg_utilization"], 1)
            self.assertEqual(row["max_bytes_per_cycle"], config.flit_size)
            self.assertEqual(row["min_bytes_per_cycle"], config.flit_size)

    def test_bidirectional_shared_links_share_one_capacity(self):
        device = self.device()
        config = device.icnt_context.config
        config.subnets = 1
        config.lightweight_channel_mode = "bidirectional_shared"
        with ResourceProfiler(device, end_cycle=20, window_cycles=20) as profiler:
            sim = device.icnt_context.simulator
            a, b = device.ccg_tiles[0].core_id, device.mem_tiles[0].core_id
            sim.send_request(a, b, 64, True)
            sim.send_request(b, a, 64, True)
            rows = profiler.summary()["noc"]
            active = [row for row in rows if row["bytes"]]
            self.assertEqual(len(rows), 24)
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]["direction"], "shared")
            self.assertEqual(active[0]["bytes"], 128)
            self.assertLessEqual(active[0]["avg_utilization"], 1)

    def test_dma_read_write_partial_windows_and_multiple_channels(self):
        device = self.device(channels=2)
        config = device.mem_context.config
        config.lightweight_address_mapping = "contiguous"
        for field in ("lightweight_read_latency_cycles", "lightweight_write_latency_cycles",
                      "lightweight_instance_command_issue_gap_cycles", "lightweight_command_issue_gap_cycles",
                      "lightweight_read_to_write_turnaround_cycles", "lightweight_write_to_read_turnaround_cycles",
                      "lightweight_row_hit_latency_cycles", "lightweight_row_miss_penalty_cycles",
                      "lightweight_row_conflict_penalty_cycles", "lightweight_bank_group_penalty_cycles"):
            setattr(config, field, 0)
        with ResourceProfiler(device, end_cycle=4, window_cycles=1) as profiler:
            sim = device.mem_context.simulator
            address = sim.mem_addr_offset
            sim.send_request(address, 70, False)
            sim.send_request(address + 128, 18, True)
            sim.send_requests([address + sim.config.channel_size], 32, False)
            rows = profiler.summary()["dma"]
            self.assertEqual(len(rows), 8)  # Four DMA instances, two channels each.
            first = rows[0]
            self.assertEqual((first["read_bytes"], first["write_bytes"], first["bytes"]), (70, 18, 88))
            self.assertEqual(first["max_bytes_per_cycle"], 64)
            self.assertEqual(first["min_bytes_per_cycle"], 0)
            self.assertEqual(first["avg_utilization"], 88 / (4 * 64))
            self.assertEqual(rows[1]["bytes"], 32)
            self.assertEqual(profiler.summary(end_cycle=1)["dma"][0]["bytes"], 64)

    def test_write_accept_does_not_count_future_bus_service_as_completed(self):
        device = self.device()
        config = device.mem_context.config
        config.lightweight_write_completion_policy = "accept"
        config.lightweight_row_miss_penalty_cycles = 10
        config.lightweight_enable_latency_amortization = False
        with ResourceProfiler(device, end_cycle=12, window_cycles=1) as profiler:
            result = device.mem_context.simulator.send_request(
                device.mem_context.mem_addr_offset, 64, True, profile=True)
            self.assertLess(result["accept_finish_cycle"], result["retire_finish_cycle"])
            early = profiler.summary(end_cycle=result["accept_finish_cycle"])
            self.assertEqual(sum(row["bytes"] for row in early["dma"]), 0)
            self.assertEqual(sum(row["bytes"] for row in profiler.summary()["dma"]), 64)

    def test_hooks_preserve_detailed_results_and_survive_reset(self):
        device = self.device()
        for kind in ("noc", "dma"):
            with self.subTest(kind=kind):
                original = (IcntSimulator(device.icnt_context.config) if kind == "noc"
                            else MemorySimulator(device.mem_context.config))
                observed = (IcntSimulator(device.icnt_context.config) if kind == "noc"
                            else MemorySimulator(device.mem_context.config))
                events = []
                register = (observed.register_link_service_hook if kind == "noc"
                            else observed.register_channel_service_hook)
                unregister = (observed.unregister_link_service_hook if kind == "noc"
                              else observed.unregister_channel_service_hook)
                handle = register(lambda *event: events.append(event))
                for _ in range(2):
                    if kind == "noc":
                        first = self.noc_request(original, device, profile=True)
                        second = self.noc_request(observed, device, profile=True)
                    else:
                        first = original.send_request(original.mem_addr_offset, 65, True, profile=True)
                        second = observed.send_request(observed.mem_addr_offset, 65, True, profile=True)
                    self.assertEqual(first, second)
                    original.reset()
                    observed.reset()
                self.assertGreater(len(events), 1)
                unregister(handle)
                count = len(events)
                if kind == "noc":
                    self.noc_request(observed, device)
                else:
                    observed.send_request(observed.mem_addr_offset, 65, True)
                self.assertEqual(len(events), count)

    def test_directory_export_and_optional_time_series(self):
        device = self.device()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "nested" / "profile"
            with ResourceProfiler(device, directory, start_cycle=1, end_cycle=8,
                                  window_cycles=3, save_timeseries=True) as profiler:
                device.mem_context.simulator.send_request(device.mem_context.mem_addr_offset, 100, False)
            self.assertEqual({path.name for path in directory.iterdir()},
                             {"config.json", "ccg_summary.csv", "noc_summary.csv", "dma_summary.csv",
                              "ccg_timeseries.csv", "noc_timeseries.csv", "dma_timeseries.csv"})
            config = json.loads((directory / "config.json").read_text())
            self.assertEqual(config["measurement_cycles"], 7)
            self.assertEqual(config["clock_hz"], device.global_context.config.processor_clock_freq)
            with (directory / "dma_timeseries.csv").open() as stream:
                windows = list(csv.DictReader(stream))
            self.assertEqual(windows[2]["window_end_cycle"], "8")
            with (directory / "dma_summary.csv").open() as stream:
                summary = list(csv.DictReader(stream))
            self.assertAlmostEqual(sum(float(r["bytes"]) for r in windows),
                                   sum(float(r["bytes"]) for r in summary))
            profiler.save(save_timeseries=False)
            self.assertFalse(list(directory.glob("*_timeseries.csv")))

    def test_invalid_settings_and_unsupported_backends(self):
        device = self.device()
        for arguments in ({"window_cycles": 0}, {"window_cycles": True},
                          {"start_cycle": -1}, {"start_cycle": 8, "end_cycle": 8}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                ResourceProfiler(device, **arguments)
        with self.assertRaises(TypeError):
            ResourceProfiler(device, noc=1)
        device.icnt_context._simulator = None
        with self.assertRaisesRegex(NotImplementedError, "lightweight"):
            ResourceProfiler(device)
        with ResourceProfiler(device, noc=False, dma=False, end_cycle=1) as profiler:
            self.assertEqual(profiler.summary()["noc"], [])
            self.assertEqual(profiler.summary()["dma"], [])

    def test_provisional_scheduler_candidates_are_not_hardware_activity(self):
        device = self.device()
        context = MeshAcceleratorRuntimeContext(device)
        scheduler = SpatialScheduler()
        scheduler.bind_runtime_context(context)
        bind_kernel_builder(scheduler, context)
        compiler = SpatialCompiler(sizing_policy="largest_useful")
        source, output = [MeshTensorDescriptor((4, 8), (4, 4), torch.bfloat16)
                          .to_device_memory() for _ in range(2)]
        compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, output))
        workload = compiler.compile(MeshDeviceDescriptor(device))
        domain = MeshSchedulingDomain("device", device.get_ccg_tile_mesh(),
                                      tuple(context.dma_tile_ids))
        actions = {"ready": (SimpleNamespace(kernel_id="kernel.0"),
                             SimpleNamespace(compiled_workload=workload), domain, None)}
        with ResourceProfiler(device, end_cycle=100) as profiler:
            plan = generate_spatial_schedule(
                tuple(actions), actions, context, {}, scheduler.ledger,
                scheduler.spatial_policy, scheduler=scheduler)
            self.assertTrue(plan)
            self.assertGreater(plan[0][1].contribution.dma_bytes.sum(), 0)
            report = profiler.summary()
            self.assertEqual(sum(row["compute_busy_cycles"] for row in report["ccg"]), 0)
            self.assertEqual(sum(row["bytes"] for row in report["noc"]), 0)
            self.assertEqual(sum(row["bytes"] for row in report["dma"]), 0)

    def test_multiple_observers_and_context_exception_cleanup(self):
        device = self.device()
        first = ResourceProfiler(device, end_cycle=100)
        try:
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                with ResourceProfiler(device, end_cycle=100) as second:
                    device.mem_context.simulator.send_request(
                        device.mem_context.mem_addr_offset, 64, False)
                    self.assertEqual(first.summary()["dma"], second.summary()["dma"])
                    raise RuntimeError("injected failure")
            device.mem_context.simulator.send_request(
                device.mem_context.mem_addr_offset + 64, 64, False)
            self.assertEqual(sum(row["bytes"] for row in first.summary()["dma"]), 128)
            self.assertEqual(sum(row["bytes"] for row in second.summary()["dma"]), 64)
        finally:
            first.detach()

    def test_real_workload_completion_cycles_unchanged_for_all_schedulers(self):
        policies = ((SequentialCompiler, SequentialRuntime),
                    (PreemptiveCompiler, PreemptiveRuntime),
                    (SpatialCompiler, SpatialRuntime), (VirtualCompiler, VirtualRuntime))
        for compiler_type, runtime_type in policies:
            results = []
            for enabled in (False, True):
                with self.subTest(policy=runtime_type.__name__, enabled=enabled):
                    device = self.device()
                    domains = None
                    if runtime_type is VirtualRuntime:
                        mesh, dmas = device.get_ccg_tile_mesh(), tuple(device.global_context.config.dma_tile_ids)
                        domains = (MeshSchedulingDomain("a", mesh[:2, :], dmas[:2]),
                                   MeshSchedulingDomain("b", mesh[2:, :], dmas[2:]))
                        runtime = runtime_type(device, instances=domains,
                                               require_full_coverage=True, exclusive_dma=True)
                    else:
                        runtime = runtime_type(device)
                    profiler = ResourceProfiler(device) if enabled else None
                    try:
                        for index in range(2):
                            source, output = [MeshTensorDescriptor((64, 64), (32, 32), torch.bfloat16)
                                              .to_device_memory() for _ in range(2)]
                            compiler = compiler_type()
                            compiler.add_kernel(MESH_KERNEL_ELEMENTWISE(source, output, ops_per_element=100))
                            workload = compiler.compile(MeshDeviceDescriptor(device))
                            runtime.submit(workload, workload_id=f"w{index}",
                                           domain_id=domains[index].domain_id if domains else None)
                        self.assertEqual(runtime.run(collect_jobs=False), 2)
                        results.append((device.timestamp, [state.completion_cycle for state in runtime.workloads]))
                        if profiler is not None:
                            report = profiler.summary()
                            self.assertGreater(sum(row["compute_busy_cycles"] for row in report["ccg"]), 0)
                            self.assertGreater(sum(row["bytes"] for row in report["noc"]), 0)
                            self.assertGreater(sum(row["bytes"] for row in report["dma"]), 0)
                            for target in ("ccg", "noc", "dma"):
                                for row in report[target]:
                                    value = row["utilization" if target == "ccg" else "avg_utilization"]
                                    self.assertTrue(0 <= value <= 1)
                    finally:
                        if profiler is not None:
                            profiler.detach()
            self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
