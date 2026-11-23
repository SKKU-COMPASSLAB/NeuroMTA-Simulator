"""Event-based CCG, lightweight NoC, and lightweight DMA resource profiles.

Intervals use processor cycles and half-open boundaries. Compact numeric runs
preserve exact clipping at warmup, snapshots, and future service reservations;
no command objects or per-cycle samples are retained. CSV windows are anchored
at start_cycle and include idle resources and a possibly shorter final window.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from copy import copy
import csv
import json
from numbers import Integral
from pathlib import Path

import numpy as np

from neuromta.framework.core import Command, Kernel, ThreadGroup

__all__ = ["ResourceProfiler"]


def _cycle(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, Integral)
            or value < (1 if positive else 0)):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer.")
    return int(value)


class _Runs:
    """Packed constant-rate segments, coalescing consecutive equal rates."""

    def __init__(self):
        self.starts = array("q")
        self.ends = array("q")
        self.rates = array("d")

    def add(self, start, end, rate):
        if start >= end or rate == 0:
            return
        if self.ends and self.ends[-1] == start and self.rates[-1] == rate:
            self.ends[-1] = end
        else:
            self.starts.append(start)
            self.ends.append(end)
            self.rates.append(rate)

    def segments(self, start=None, end=None):
        """Select overlapping runs; reservations on each resource are ordered."""
        first = 0 if start is None else bisect_right(self.ends, start)
        last = len(self.starts) if end is None else bisect_left(self.starts, end)
        return ((self.starts[index], self.ends[index], self.rates[index])
                for index in range(first, last))


class _BusyIntervals:
    """Sorted union of compute intervals, including out-of-order completions."""

    def __init__(self):
        self.starts = array("q")
        self.ends = array("q")

    def add(self, start, end):
        if start >= end:
            return
        if not self.ends or start > self.ends[-1]:
            self.starts.append(start)
            self.ends.append(end)
        elif start >= self.starts[-1]:
            self.ends[-1] = max(self.ends[-1], end)
        else:
            left = bisect_left(self.ends, start)
            right = bisect_right(self.starts, end)
            if left < right:
                start = min(start, self.starts[left])
                end = max(end, self.ends[right - 1])
            self.starts[left:right] = array("q", [start])
            self.ends[left:right] = array("q", [end])

    def segments(self, start=None, end=None):
        """Select overlapping intervals from the sorted compute union."""
        first = 0 if start is None else bisect_right(self.ends, start)
        last = len(self.starts) if end is None else bisect_left(self.starts, end)
        return ((self.starts[index], self.ends[index], 1.0)
                for index in range(first, last))


def _window_totals(segments, start, end, width):
    """Integrate runs in O(number of runs + windows), independent of cycles."""
    count = (end - start + width - 1) // width
    values = np.zeros(count, dtype=float)
    difference = np.zeros(count + 1, dtype=float)
    for begin, finish, rate in segments:
        begin, finish = max(begin, start), min(finish, end)
        if begin >= finish:
            continue
        first, last = (begin - start) // width, (finish - 1 - start) // width
        if first == last:
            values[first] += (finish - begin) * rate
        else:
            values[first] += (start + (first + 1) * width - begin) * rate
            values[last] += (finish - start - last * width) * rate
            if first + 1 < last:
                # Range addition avoids visiting every fully covered window.
                amount = width * rate
                difference[first + 1] += amount
                difference[last] -= amount
    np.cumsum(difference, out=difference)
    values += difference[:-1]
    return values


class ResourceProfiler:
    """Measure physical resources on one initialized mesh accelerator.

    Construction attaches observers immediately. A context manager saves to
    output_dir on successful exit and always detaches. Alternatively call
    summary()/save() for non-destructive snapshots and detach() when finished.

    With end_cycle=None, snapshots end at the current device timestamp; future
    reservations are clipped. An explicit end allows a common fixed experiment
    horizon, including trailing idle time. Only lightweight NoC/DMA backends
    are supported; disable their targets to profile CCGs on other backends.

    interval(start_cycle, end_cycle) creates a lightweight profiler view sharing
    the captured events, with its own denominator and window boundaries. This
    measures whole-device activity during a request, including concurrent work;
    it does not attribute traffic to the request that initiated it.
    """

    def __init__(self, device, output_dir=None, *, start_cycle=0,
                 end_cycle=None, window_cycles=100_000,
                 save_timeseries=False, ccg=True, noc=True, dma=True):
        self.device = device
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.start_cycle = _cycle(start_cycle, "start_cycle")
        self.end_cycle = (None if end_cycle is None else
                          _cycle(end_cycle, "end_cycle"))
        if self.end_cycle is not None and self.end_cycle <= self.start_cycle:
            raise ValueError("end_cycle must be greater than start_cycle.")
        self.window_cycles = _cycle(window_cycles, "window_cycles", positive=True)
        for name, value in (("save_timeseries", save_timeseries),
                            ("ccg", ccg), ("noc", noc), ("dma", dma)):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be bool.")
        if not device.is_initialized:
            raise ValueError("Initialize the accelerator before attaching a profiler.")
        if noc and not device.icnt_context.is_icnt_simulator_enabled:
            raise NotImplementedError("NoC profiling requires the lightweight backend.")
        if dma and not device.mem_context.is_simulator_available:
            raise NotImplementedError("DMA profiling requires the lightweight backend.")
        self.save_timeseries = save_timeseries
        self.targets = {"ccg": ccg, "noc": noc, "dma": dma}
        self.clock_hz = device.global_context.config.processor_clock_freq
        self._cores = {core.core_id: core for core in device.ccg_tiles} if ccg else {}
        self._ccg = {key: _BusyIntervals() for key in self._cores}
        self._noc_sim = device.icnt_context.simulator if noc else None
        self._dma_sim = device.mem_context.simulator if dma else None
        self._noc = {key: _Runs() for key in self._noc_sim.physical_channel_keys()} if noc else {}
        config = device.mem_context.config
        self._dma = {(instance, channel): (_Runs(), _Runs())
                     for instance in range(config.n_instance)
                     for channel in range(config.n_channel_per_instance)} if dma else {}
        self._core_handles = {}
        self._noc_handle = self._dma_handle = None
        self._observed_until = None
        self._attachment_start = int(device.timestamp)
        self._source = None
        self.attach()

    def interval(self, start_cycle, end_cycle, output_dir=None, *, window_cycles=None):
        """Profile a captured subinterval without duplicating hooks or event data.

        Derive request views after their completion, using actual execution
        boundaries. Events reserved before the request but serviced inside its
        interval are included. Overlapping views intentionally share activity.
        Saving or detaching a view never changes its source collector.
        """
        start = _cycle(start_cycle, "start_cycle")
        end = _cycle(end_cycle, "end_cycle")
        if not max(self.start_cycle, self._attachment_start) <= start < end <= self._resolve_end(None):
            raise ValueError("The requested interval must be nonempty and inside the captured interval.")
        view = copy(self)
        view.start_cycle, view.end_cycle = start, end
        view.output_dir = None if output_dir is None else Path(output_dir)
        view.window_cycles = (self.window_cycles if window_cycles is None else
                              _cycle(window_cycles, "window_cycles", positive=True))
        view._source = self if self._source is None else self._source
        # Event arrays are shared; observer registrations remain source-owned.
        view._core_handles = {}
        view._noc_handle = view._dma_handle = None
        return view

    def attach(self):
        """Attach once; multiple independent profilers may observe one device."""
        if self._source is not None:
            return self
        if self._core_handles or self._noc_handle is not None or self._dma_handle is not None:
            return self
        self._observed_until = None
        self._attachment_start = int(self.device.timestamp)
        try:
            for core_id, core in self._cores.items():
                if core_id not in self._core_handles:
                    self._core_handles[core_id] = core.register_command_debug_hook(self._on_compute)
            if self._noc_sim is not None and self._noc_handle is None:
                self._noc_handle = self._noc_sim.register_link_service_hook(self._on_noc)
            if self._dma_sim is not None and self._dma_handle is None:
                self._dma_handle = self._dma_sim.register_channel_service_hook(self._on_dma)
        except Exception:
            self.detach()
            raise
        return self

    def detach(self):
        """Remove only this profiler's hooks, retaining its measurements."""
        if self._core_handles or self._noc_handle is not None or self._dma_handle is not None:
            self._observed_until = int(self.device.timestamp)
        for core_id, handle in self._core_handles.items():
            core = self._cores[core_id]
            for root in (*core._dispatched_main_kernels.values(),
                         *core._dispatched_rpc_kernels.values()):
                for start in self._pending_compute(root):
                    self._ccg[core_id].add(*self._clip(
                        max(start, self._attachment_start), self._observed_until))
            self._cores[core_id].unregister_command_debug_hook(handle)
        self._core_handles.clear()
        if self._noc_handle is not None:
            self._noc_sim.unregister_link_service_hook(self._noc_handle)
            self._noc_handle = None
        if self._dma_handle is not None:
            self._dma_sim.unregister_channel_service_hook(self._dma_handle)
            self._dma_handle = None

    def __enter__(self):
        return self.attach()

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None and self.output_dir is not None:
                self.save()
        finally:
            self.detach()

    def _clip(self, start, end):
        return (max(start, self.start_cycle),
                min(end, self.end_cycle) if self.end_cycle is not None else end)

    def _on_compute(self, core, kernel, command, issue_time, commit_time):
        if command.cmd_id == "compute":
            start, end = self._clip(max(issue_time, self._attachment_start), commit_time)
            self._ccg[core.core_id].add(start, end)

    def _transfer(self, series, start, end, size, capacity):
        # Serialization uses full-capacity cycles followed by a possible
        # partial final cycle. Uniformly spreading bytes over ceil(size/rate)
        # would give incorrect values when a window cuts through the transfer.
        full_cycles, remainder = divmod(size, capacity)
        full_end = start + int(full_cycles)
        begin, finish = self._clip(start, min(full_end, end))
        series.add(begin, finish, capacity)
        if remainder:
            begin, finish = self._clip(full_end, min(full_end + 1, end))
            series.add(begin, finish, remainder)

    def _on_noc(self, key, start, end, n_flits, flit_size, flits_per_cycle):
        self._transfer(self._noc[key], start, end, n_flits * flit_size,
                       flit_size * flits_per_cycle)

    def _on_dma(self, key, start, end, size, is_write, bandwidth):
        self._transfer(self._dma[key][int(is_write)], start, end, size, bandwidth)

    def _resolve_end(self, end_cycle):
        end = self.end_cycle if end_cycle is None else _cycle(end_cycle, "end_cycle")
        if end is None:
            end = (int(self.device.timestamp) if self._observed_until is None
                   else self._observed_until)
        if end <= self.start_cycle:
            raise ValueError("The measurement interval must contain at least one cycle.")
        if self.end_cycle is not None and end > self.end_cycle:
            raise ValueError("A snapshot cannot exceed the configured end_cycle.")
        return end

    def _lengths(self, end):
        count = (end - self.start_cycle + self.window_cycles - 1) // self.window_cycles
        lengths = np.full(count, self.window_cycles, dtype=float)
        lengths[-1] = end - self.start_cycle - (count - 1) * self.window_cycles
        return lengths

    def _values(self, series, end):
        return _window_totals(series.segments(self.start_cycle, end), self.start_cycle, end, self.window_cycles)

    @staticmethod
    def _pending_compute(node):
        """Inspect issued, unfinished commands without compiling or stepping."""
        if isinstance(node, Command):
            if node.cmd_id == "compute" and node.issue_time is not None and node.commit_time is None:
                yield node.issue_time
        elif isinstance(node, ThreadGroup):
            for child in node:
                yield from ResourceProfiler._pending_compute(child)
        elif isinstance(node, Kernel):
            if node._execution_cursor < len(node._execution_steps):
                yield from ResourceProfiler._pending_compute(node._execution_steps[node._execution_cursor])

    def _compute_values(self, core_id, end):
        intervals = self._ccg[core_id]
        core = self._cores[core_id]
        observer = self if self._source is None else self._source
        pending = ([start for root in (*core._dispatched_main_kernels.values(),
                                      *core._dispatched_rpc_kernels.values())
                    for start in self._pending_compute(root)]
                   if core_id in observer._core_handles else [])
        if pending:
            # Open computations contribute only elapsed time, never future work.
            trial = _BusyIntervals()
            trial.starts = intervals.starts[:]
            trial.ends = intervals.ends[:]
            for start in pending:
                trial.add(*self._clip(max(start, self._attachment_start),
                                     min(end, int(self.device.timestamp))))
            intervals = trial
        return self._values(intervals, end)

    def _bandwidth(self, values, lengths, capacity):
        bandwidth = values / lengths
        active = bandwidth[values > 0]
        average = float(values.sum() / lengths.sum())
        result = {
            "bytes": float(values.sum()),
            "avg_bytes_per_cycle": average,
            "max_bytes_per_cycle": float(bandwidth.max()),
            "min_bytes_per_cycle": float(bandwidth.min()),
            "min_active_bytes_per_cycle": float(active.min()) if active.size else 0.0,
            "peak_bytes_per_cycle": capacity,
            "avg_utilization": average / capacity,
        }
        for prefix in ("avg", "max", "min", "min_active"):
            result[f"{prefix}_gbps"] = result[f"{prefix}_bytes_per_cycle"] * self.clock_hz / 1e9
        return result

    def _noc_identity(self, key):
        return {"link_id": json.dumps(key, separators=(",", ":")),
                "subnet": key[1], "src_y": key[2][0], "src_x": key[2][1],
                "dst_y": key[3][0], "dst_x": key[3][1],
                "direction": key[4] if len(key) == 5 else "shared"}

    def _dma_identity(self, key):
        return {"instance_id": key[0], "channel_id": key[1],
                "dma_id": self.device.mem_context.get_dma_id_with_instance_id(key[0])}

    def _config(self, end):
        memory = self.device.mem_context.config
        return {
            "schema_version": 1, "start_cycle": self.start_cycle, "end_cycle": end,
            "measurement_cycles": end - self.start_cycle,
            "window_cycles": self.window_cycles, "clock_hz": self.clock_hz,
            "save_timeseries": self.save_timeseries, "targets": dict(self.targets),
            "device_timestamp": int(self.device.timestamp),
            "units": {"bandwidth": "bytes/cycle", "gbps": "decimal GB/s",
                      "utilization": "fraction", "intervals": "[start, end)"},
            "bandwidth_extrema": "fixed-window averages, including idle windows",
            "serialization": "full-capacity cycles then residual bytes in the final cycle",
            "activity_scope": "whole device, including concurrent workloads",
            "ccg": {"core_ids": [core.core_id for core in self.device.ccg_tiles],
                    "ops_per_seconds_per_ccg": self.device.ccg_context.config.ops_per_seconds},
            "noc": self.device.icnt_context.config.summary(),
            "dma": {key: value for key, value in vars(memory).items()
                    if key != "dramsim3_config"},
        }

    def summary(self, *, end_cycle=None):
        """Return JSON-compatible summaries; taking a snapshot changes no state."""
        end = self._resolve_end(end_cycle)
        lengths = self._lengths(end)
        result = {"config": self._config(end), "ccg": [], "noc": [], "dma": []}
        for core_id in self._ccg:
            busy = float(self._compute_values(core_id, end).sum())
            result["ccg"].append({"core_id": core_id, "compute_busy_cycles": busy,
                                  "measurement_cycles": end - self.start_cycle,
                                  "utilization": busy / (end - self.start_cycle)})
        rate = (self.device.icnt_context.config.flit_size *
                self.device.icnt_context.config.lightweight_flits_per_cycle_per_channel)
        for key, series in self._noc.items():
            result["noc"].append({**self._noc_identity(key),
                                   **self._bandwidth(self._values(series, end), lengths, rate)})
        rate = self.device.mem_context.config.lightweight_channel_bandwidth_bytes_per_cycle
        for key, (reads, writes) in self._dma.items():
            read, write = self._values(reads, end), self._values(writes, end)
            row = {**self._dma_identity(key), **self._bandwidth(read + write, lengths, rate)}
            for prefix, values in (("read", read), ("write", write)):
                row.update({f"{prefix}_{field}": value for field, value in
                            self._bandwidth(values, lengths, rate).items()})
            result["dma"].append(row)
        result["mean_ccg_utilization"] = (float(np.mean([row["utilization"] for row in result["ccg"]]))
                                            if result["ccg"] else 0.0)
        return result

    def _timeseries(self, target, end):
        lengths = self._lengths(end)
        sources = self._ccg if target == "ccg" else self._noc if target == "noc" else self._dma
        for key, series in sources.items():
            if target == "ccg":
                identity = {"core_id": key}
                values = self._compute_values(key, end)
            elif target == "noc":
                identity = self._noc_identity(key)
                values = self._values(series, end)
            else:
                identity = self._dma_identity(key)
                read, write = (self._values(item, end) for item in series)
                values = read + write
            for index, length in enumerate(lengths):
                start = self.start_cycle + index * self.window_cycles
                row = {**identity, "window_start_cycle": start,
                       "window_end_cycle": start + int(length)}
                if target == "ccg":
                    row.update(compute_busy_cycles=float(values[index]),
                               utilization=float(values[index] / length))
                else:
                    capacity = (self.device.icnt_context.config.flit_size *
                                self.device.icnt_context.config.lightweight_flits_per_cycle_per_channel
                                if target == "noc" else
                                self.device.mem_context.config.lightweight_channel_bandwidth_bytes_per_cycle)
                    bandwidth = float(values[index] / length)
                    row.update(bytes=float(values[index]), bytes_per_cycle=bandwidth,
                               gbps=bandwidth * self.clock_hz / 1e9,
                               utilization=bandwidth / capacity)
                    if target == "dma":
                        row.update(read_bytes=float(read[index]), write_bytes=float(write[index]),
                                   read_bytes_per_cycle=float(read[index] / length),
                                   write_bytes_per_cycle=float(write[index] / length))
                yield row

    @staticmethod
    def _write_csv(path, rows, fields=None):
        rows = iter(rows)
        first = next(rows, None)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(first) if first is not None else fields)
            writer.writeheader()
            if first is not None:
                writer.writerow(first)
            writer.writerows(rows)

    def save(self, output_dir=None, *, end_cycle=None, save_timeseries=None):
        """Write config.json, three summaries, and optional per-window CSVs."""
        directory = self.output_dir if output_dir is None else Path(output_dir)
        if directory is None:
            raise ValueError("Specify output_dir in the constructor or save().")
        include = self.save_timeseries if save_timeseries is None else save_timeseries
        if not isinstance(include, bool):
            raise TypeError("save_timeseries must be bool.")
        report = self.summary(end_cycle=end_cycle)
        report["config"]["save_timeseries"] = include
        end = report["config"]["end_cycle"]
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "config.json").open("w") as stream:
            json.dump(report["config"], stream, indent=2, allow_nan=False)
        for target in ("ccg", "noc", "dma"):
            # Disabled targets still have a readable CSV with an identity header.
            identity = {"ccg": ["core_id"], "noc": ["link_id"],
                        "dma": ["instance_id", "channel_id"]}[target]
            self._write_csv(directory / f"{target}_summary.csv", report[target], identity)
            path = directory / f"{target}_timeseries.csv"
            if include:
                self._write_csv(path, self._timeseries(target, end),
                                identity + ["window_start_cycle", "window_end_cycle"])
            elif path.is_file():
                # Do not leave stale time series after overwriting a report.
                path.unlink()
        return report
