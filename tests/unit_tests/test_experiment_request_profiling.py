"""Request windows exclude release gaps and retain concurrent device activity."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.experiments.common.device_setup import DeviceConfigType
from scripts.experiments.common.simulation import simulate_workloads
from scripts.experiments.common.visualization import read_profile_csv


class TinyConfig:
    def metadata(self):
        return {"model": "profiling-smoke"}


def build_tiny_workload(kind, config):
    from neuromta.system.software.api import MeshMemoryType, mesh_relu, mesh_store, mesh_tensor
    source = mesh_tensor(64, 64, tile_shape=(32, 32), preferred_mem=MeshMemoryType.DEVICE_MEMORY)
    output = mesh_relu(source)
    return mesh_store(output, mesh_tensor(64, 64, tile_shape=(32, 32),
                                          preferred_mem=MeshMemoryType.DEVICE_MEMORY))


class ExperimentRequestProfilingTest(unittest.TestCase):
    def test_shared_simulation_exports_exact_request_windows_for_all_schedulers(self):
        with tempfile.TemporaryDirectory() as temporary:
            for scheduler in ("sequential", "virtual", "preemptive", "spatial"):
                with self.subTest(scheduler=scheduler):
                    root = Path(temporary) / scheduler
                    root.mkdir()
                    task = {"name": "request-profiling", "scheduler": scheduler,
                            "window_cycles": 100_000, "save_timeseries": True}
                    with redirect_stdout(io.StringIO()):
                        metadata = simulate_workloads(
                            task, root, experiment="profiling-test",
                            device_config=DeviceConfigType.SMALL, config=TinyConfig(),
                            requests=[("first", "tiny"), ("concurrent", "tiny"), ("later", "tiny")],
                            arrivals_ms={"first": 0, "concurrent": 0, "later": 1},
                            build_workload=build_tiny_workload,
                            domain_size_ratio=(1, 1), workload_domains={"first": 0, "concurrent": 1, "later": 0},
                            profile_requests=True)
                    rows = read_profile_csv(root / "request_utilization.csv")
                    responses = {r["workload_id"]: r for r in
                                 read_profile_csv(root / "workload_profile.csv")}
                    full = json.loads((root / "resources/config.json").read_text())
                    self.assertEqual(len(rows), 3)
                    self.assertEqual(metadata["resource_measurement"]["primary_scope"],
                                     "request_execution_windows")
                    for row in rows:
                        response = responses[row["workload_id"]]
                        directory = root / row["resource_dir"]
                        cfg = json.loads((directory / "config.json").read_text())
                        self.assertEqual(cfg["start_cycle"], int(response["start_cycle"]))
                        self.assertEqual(cfg["end_cycle"], int(response["completion_cycle"]))
                        self.assertEqual(cfg["measurement_cycles"], int(row["measurement_cycles"]))
                        self.assertLess(cfg["measurement_cycles"], full["measurement_cycles"] / 2)
                        for target in ("ccg", "noc", "dma"):
                            self.assertTrue(0 < float(row[f"{target}_utilization_percent"]) <= 100)
                            summary = read_profile_csv(directory / f"{target}_summary.csv")
                            windows = read_profile_csv(directory / f"{target}_timeseries.csv")
                            self.assertTrue(all(cfg["start_cycle"] <= int(w["window_start_cycle"])
                                                < int(w["window_end_cycle"]) <= cfg["end_cycle"]
                                                for w in windows))
                            field = "compute_busy_cycles" if target == "ccg" else "bytes"
                            self.assertAlmostEqual(sum(float(w[field]) for w in windows),
                                                   sum(float(s[field]) for s in summary))


if __name__ == "__main__":
    unittest.main()
