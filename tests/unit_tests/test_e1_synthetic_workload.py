"""Synthetic graph contracts and the complete spawned E1 execution path."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.experiments import e1_synthetic_workload as experiment
from scripts.experiments.common.device_setup import DeviceConfigType, create_device
from scripts.experiments.common.execution import run_parallel_tasks
from scripts.experiments.common.runtime_setup import create_runtime, create_virtual_domains
from scripts.experiments.common.workload_setup import (
    SyntheticWorkloadConfig, WORKLOAD_PAIRS, build_synthetic_workload,
)
from neuromta.system.software.api import MeshDeviceRuntimeContext
from neuromta.system.software.utils.compiler_lib import kernel_work_and_io
from neuromta.system.software.utils.descriptor import MeshKernelType


def fail_process(task):
    """Use a quiet, deterministic nonzero child exit for coordinator validation."""
    raise SystemExit(7)


class SyntheticE1Test(unittest.TestCase):
    def test_default_graphs_have_specified_shapes_and_layer_counts(self):
        device = create_device(DeviceConfigType.SMALL).initialize()
        compiler, runtime, _ = create_runtime(device, "sequential")
        ratios = {}
        with MeshDeviceRuntimeContext(device, (32, 32), torch.bfloat16, runtime) as context:
            for kind in ("compute_intensive", "memory_intensive", "compute_intensive"):
                with context.new_compiler_context(compiler()):
                    output = build_synthetic_workload(kind)
                self.assertEqual(output.shape, (1, 1000))
                workload = runtime.workloads[-1].compiled_workload
                stats = list(workload.kernel_stats_map.values())
                descriptors = [s.kernel_desc for s in stats]
                if kind == "compute_intensive":
                    conv = [k for k in descriptors if k.kernel_type == MeshKernelType.CONV2D]
                    self.assertEqual(len(conv), 8)
                    self.assertEqual(sum(k.get_required_kwargs("operation") == "conv2d" for k in conv), 4)
                    self.assertEqual(sum(k.kernel_type == MeshKernelType.LINEAR for k in descriptors), 1)
                    classifier = next(k for k in descriptors if k.kernel_type == MeshKernelType.LINEAR)
                    self.assertEqual(classifier.input_tensors[0].shape, (1, 50176))
                else:
                    linear = [k for k in descriptors if k.kernel_type == MeshKernelType.LINEAR]
                    self.assertEqual(len(linear), 8)
                    self.assertEqual(linear[0].input_tensors[0].shape, (1, 150528))
                    self.assertEqual(linear[0].output_tensors[0].shape, (1, 1024))
                work = [kernel_work_and_io(k) for k in descriptors]
                ratios[kind] = sum(w[1] for w in work) / sum(w[2] for w in work)
        self.assertGreater(ratios["compute_intensive"], ratios["memory_intensive"])
        first, _, third = runtime.workloads
        self.assertFalse(set(first.compiled_workload.tensor_stats_map.values()) &
                         set(third.compiled_workload.tensor_stats_map.values()))

    def test_virtual_y_split_covers_small_mesh_and_shares_dma(self):
        device = create_device(DeviceConfigType.SMALL).initialize()
        _, runtime, domains = create_runtime(device, "virtual")
        self.assertEqual([d.ccg_tile_mesh.shape for d in domains], [(2, 3), (2, 3)])
        first, second = (set(d.ccg_tile_mesh.flat) for d in domains)
        self.assertFalse(first & second)
        self.assertEqual(first | second, set(device.get_ccg_tile_mesh().flat))
        for domain in domains:
            self.assertEqual(set(domain.dma_ids), set(device.global_context.config.dma_tile_ids))
            self.assertIs(runtime.get_compilation_domain(domain.domain_id), domain)

    def test_virtual_domains_bisect_into_square_rectangles_with_full_coverage(self):
        cases = [((4, 3), 2, (2, 3)), ((4, 3), 4, (1, 3)),
                 ((4, 4), 4, (2, 2)), ((4, 4), 16, (1, 1)),
                 ((2, 8), 4, (2, 2)), ((8, 2), 4, (2, 2)),
                 ((3, 8), 8, (3, 1)), ((1, 8), 4, (1, 2)),
                 ((8, 1), 4, (2, 1)), ((3, 5), 1, (3, 5))]
        for shape, count, expected in cases:
            with self.subTest(shape=shape, domain_size_ratio=[1] * count):
                mesh = np.arange(np.prod(shape)).reshape(shape)
                device = SimpleNamespace(
                    get_ccg_tile_mesh=lambda: mesh,
                    global_context=SimpleNamespace(config=SimpleNamespace(dma_tile_ids=(100, 101))))
                original = mesh.copy()
                domains = create_virtual_domains(device, domain_size_ratio=[np.int64(1)] * count)
                self.assertEqual(len(domains), count)
                self.assertEqual([d.domain_id for d in domains],
                                 [f"virtual.{i}" for i in range(count)])
                self.assertEqual([d.ccg_tile_mesh.shape for d in domains], [expected] * count)
                assigned = [int(tile) for domain in domains for tile in domain.ccg_tile_mesh.flat]
                self.assertEqual(sorted(assigned), sorted(mesh.flat))
                for domain in domains:
                    self.assertEqual(set(domain.dma_ids), {100, 101})
                np.testing.assert_array_equal(mesh, original)

    def test_virtual_domain_count_rejects_invalid_or_indivisible_values(self):
        device = SimpleNamespace(get_ccg_tile_mesh=lambda: np.arange(12).reshape(4, 3))
        for ratios in ([], [0, 1], [-1, 3], [1, 2], [1] * 8, [1] * 16,
                       [1.0, 1], [True, 1], "2", None):
            with self.subTest(domain_size_ratio=ratios), self.assertRaises(ValueError):
                create_virtual_domains(device, domain_size_ratio=ratios)

    def test_all_twelve_cases_run_in_distinct_processes_and_export_profiles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "e1"
            visualized = []

            def visualize_after_results(output_dir):
                self.assertEqual(output_dir, root)
                self.assertTrue((output_dir / "response_times.csv").is_file())
                self.assertTrue((output_dir / "manifest.json").is_file())
                visualized.append(output_dir)

            with patch.object(experiment, "visualize", side_effect=visualize_after_results):
                with redirect_stdout(io.StringIO()):
                    results = experiment.run([
                        "-o", str(root), "--image-size", "16", "--cnn-channels", "4", "8", "16", "16",
                        "--mlp-hidden-dim", "32", "--num-classes", "8", "--max-parallel", "2",
                        "--window-cycles", "1000", "--save-timeseries", "--visualize",
                    ])
            self.assertEqual(visualized, [root])
            self.assertEqual(len(results), 12)
            self.assertEqual(len({r["process_id"] for r in results}), 12)
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(len(manifest["runs"]), 12)
            with (root / "response_times.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 24)
            for result in results:
                directory = root / result["case"] / result["scheduler"]
                self.assertEqual(result["submitted_workloads"], 2)
                self.assertEqual(result["ordering_policy"], "FRFCFS")
                self.assertEqual(result["compiler_sizing_policy"], "arithmetic_intensity")
                with (directory / "workload_profile.csv").open() as stream:
                    responses = list(csv.DictReader(stream))
                self.assertEqual(len(responses), 2)
                self.assertEqual(sum(int(r["kernel_count"]) for r in responses), result["completed_jobs"])
                for response in responses:
                    self.assertEqual(int(response["response_cycles"]),
                                     int(response["completion_cycle"]) - int(response["arrival_cycle"]))
                config = json.loads((directory / "resources/config.json").read_text())
                self.assertEqual(config["end_cycle"], result["completion_cycle"])
                for target, expected_rows in (("ccg", 12), ("noc", 96), ("dma", 4)):
                    with (directory / f"resources/{target}_summary.csv").open() as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual(len(rows), expected_rows)
                    self.assertTrue((directory / f"resources/{target}_timeseries.csv").is_file())
                    for row in rows:
                        value = float(row["utilization" if target == "ccg" else "avg_utilization"])
                        self.assertGreaterEqual(value, 0)
                        self.assertLessEqual(value, 1 + 1e-9)
                if result["scheduler"] == "virtual":
                    self.assertFalse(result["virtual_exclusive_dma"])
                    self.assertEqual(len(result["domains"]), 2)

    def test_invalid_cli_parameters_are_rejected_before_launch(self):
        for arguments in (["--max-parallel", "0"], ["--window-cycles", "0"],
                          ["--image-size", "8"], ["--mlp-hidden-dim", "0"],
                          ["--cases", "compute_compute", "compute_compute"]):
            with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    experiment.parse_args(arguments)
        self.assertEqual(len(WORKLOAD_PAIRS), 3)
        self.assertEqual(SyntheticWorkloadConfig().image_shape, (1, 224, 224, 3))

    def test_visualization_preserves_responses_and_includes_idle_capacity(self):
        from scripts.experiments.common.reporting import write_csv

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            resources = root / "compute_memory" / "spatial" / "resources"
            resources.mkdir(parents=True)
            (root / "manifest.json").write_text(json.dumps({"runs": [
                {"case": "compute_memory", "scheduler": "spatial"}]}))
            write_csv(root / "response_times.csv", [
                {"case": "compute_memory", "scheduler": "spatial",
                 "workload_id": "compute_intensive.0", "response_ms": 2.5},
                {"case": "compute_memory", "scheduler": "spatial",
                 "workload_id": "memory_intensive.1", "response_ms": 4.0},
                # Stale results outside the active manifest must be ignored.
                {"case": "compute_compute", "scheduler": "sequential",
                 "workload_id": "compute_intensive.0", "response_ms": 999},
            ])
            write_csv(resources / "ccg_summary.csv", [
                {"utilization": 0.8}, {"utilization": 0.0}])
            for target in ("noc", "dma"):
                write_csv(resources / f"{target}_summary.csv", [
                    {"avg_bytes_per_cycle": 20, "peak_bytes_per_cycle": 40},
                    {"avg_bytes_per_cycle": 0, "peak_bytes_per_cycle": 60},
                ])
            captured = {}
            from scripts.experiments.common.visualization import plot_grouped_boxplots

            def capture(figure, path, **kwargs):
                captured[path.name] = [bar.get_height()
                                       for ax in figure.axes for bar in ax.patches if hasattr(bar, "get_height")]

            with patch("matplotlib.figure.Figure.savefig", new=capture), patch(
                    "scripts.experiments.common.visualization.plot_grouped_boxplots",
                    wraps=plot_grouped_boxplots) as boxes:
                with redirect_stdout(io.StringIO()):
                    paths = experiment.visualize(root)
            self.assertEqual(set(captured), {
                "fig_e1_resopnse_time.png", "fig_e1_ccg_utilization.png",
                "fig_e1_noc_utilization.png", "fig_e1_dma_utilization.png"})
            self.assertEqual(len(paths), 4)
            self.assertEqual(captured["fig_e1_resopnse_time.png"], [2.5, 4.0])
            self.assertAlmostEqual(captured["fig_e1_ccg_utilization.png"][0], 40)
            self.assertEqual(boxes.call_args.args[2], {"spatial": [[50, 0]]})
            self.assertEqual(captured["fig_e1_noc_utilization.png"], [])
            self.assertAlmostEqual(captured["fig_e1_dma_utilization.png"][0], 20)

            (resources / "dma_summary.csv").unlink()
            with patch("matplotlib.figure.Figure.savefig") as save:
                with self.assertRaises(FileNotFoundError):
                    experiment.visualize(root)
                save.assert_not_called()

    def test_child_failure_propagates_and_leaves_no_active_workers(self):
        before = {p.pid for p in mp.active_children()}
        with self.assertRaisesRegex(RuntimeError, "broken.*exitcode=7"):
            run_parallel_tasks(fail_process, [{"name": "broken"}], max_parallel=2)
        self.assertEqual({p.pid for p in mp.active_children()}, before)


if __name__ == "__main__":
    unittest.main()
