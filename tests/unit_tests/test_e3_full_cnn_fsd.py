"""E3 request streams, unequal domain sizes, and mean/worst plotting contracts."""

from collections import Counter
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.experiments import e3_full_cnn_fsd as e3
from scripts.experiments.common.reporting import response_summary, slo_fields, write_csv
from scripts.experiments.common.runtime_setup import create_virtual_domains
from scripts.experiments.common.workload_setup import (
    FSD_SLO_MS, FSD_WORKLOADS, FSDWorkloadConfig, VisionWorkloadConfig,
    build_fsd_requests, build_fsd_workload, build_vision_workload,
)


class FullCNNFSDTest(unittest.TestCase):
    def test_periodic_default_requests_and_common_cli_dispatch(self):
        config = e3.parse_args([]).workload_config
        self.assertEqual(config, FSDWorkloadConfig(camera_batch_size=4))
        requests = build_fsd_requests(config)
        self.assertEqual(len(requests), 17)
        self.assertEqual(len({r["workload_id"] for r in requests}), 17)
        self.assertEqual(Counter(r["workload_kind"] for r in requests),
                         {"camera.det": 4, "lane.seg": 5, "driver.monitor": 8})
        self.assertEqual([r["workload_id"] for r in requests if r["workload_kind"] == "camera.det"],
                         [f"camera.det.{i}" for i in range(4)])
        for kind, count in zip(FSD_WORKLOADS, (4, 5, 8)):
            rows = [r for r in requests if r["workload_kind"] == kind]
            self.assertEqual(sorted({r["arrival_ms"] for r in rows}),
                             [i * FSD_SLO_MS[kind] for i in range(count)])
            self.assertTrue(all(r["slo_ms"] == FSD_SLO_MS[kind] for r in rows))
            self.assertTrue(all(r["domain_index"] == FSD_WORKLOADS.index(kind) for r in rows))
        self.assertTrue(all(r["arrival_ms"] < 200 for r in requests))
        with patch.object(e3, "main") as main, patch.object(e3, "visualize") as visualize:
            e3.run(["-o", "/tmp/e3_saved", "--skip-main", "--visualize"])
            main.assert_not_called()
            visualize.assert_called_once_with(Path("/tmp/e3_saved"))

    def test_camera_graph_batches_images_and_e2_remains_batch_one(self):
        import torch
        from neuromta.system.software.api import MeshDeviceRuntimeContext
        from scripts.experiments.common.device_setup import DeviceConfigType, create_device
        from scripts.experiments.common.runtime_setup import create_runtime

        device = create_device(DeviceConfigType.MEDIUM).initialize()
        compiler, runtime, _ = create_runtime(device, "sequential")
        config = FSDWorkloadConfig(camera_image_size=32, camera_depth=0.1,
                                   camera_width=0.125, camera_batch_size=4)
        with MeshDeviceRuntimeContext(device, (32, 32), torch.bfloat16, runtime) as context:
            with context.new_compiler_context(compiler(), workload_id="batch"):
                outputs = build_fsd_workload("camera.det", config)
                self.assertEqual([o.shape for o in outputs],
                                 [(4, 4, 4, 15), (4, 2, 2, 15), (4, 1, 1, 15)])
            with context.new_compiler_context(compiler(), workload_id="single"):
                outputs = build_vision_workload(VisionWorkloadConfig(32, 10, 0.1, 0.125))
                self.assertTrue(all(o.shape[0] == 1 for o in outputs))
        self.assertEqual(len(runtime.workloads), 2)
        stats = runtime.workloads[0].compiled_workload.kernel_stats_map.values()
        self.assertTrue(any(t.shape == (4, 32, 32, 3) for s in stats for t in s.kernel_desc.input_tensors))
        # The separately retained independent-camera script uses the shared defaults.
        independent = build_fsd_requests(FSDWorkloadConfig())
        self.assertEqual(Counter(r["workload_kind"] for r in independent)["camera.det"], 16)

    def test_ratio_merges_preserve_physical_rectangles_and_coverage(self):
        mesh = np.arange(64).reshape(8, 8)
        device = SimpleNamespace(
            get_ccg_tile_mesh=lambda: mesh,
            global_context=SimpleNamespace(config=SimpleNamespace(dma_tile_ids=(100, 101))))
        for ratios in ([2, 1, 1], [1, 2, 1], [3, 1, 4], [1, 1, 2, 4], e3.FSD_DOMAIN_SIZE_RATIO):
            with self.subTest(ratios=ratios):
                domains = create_virtual_domains(device, domain_size_ratio=ratios)
                self.assertEqual([d.ccg_tile_mesh.size for d in domains],
                                 [64 * ratio // sum(ratios) for ratio in ratios])
                assigned = [tile for domain in domains for tile in domain.ccg_tile_mesh.flat]
                self.assertEqual(sorted(assigned), list(range(64)))
                for domain in domains:
                    y, x = np.divmod(domain.ccg_tile_mesh, 8)
                    np.testing.assert_array_equal(domain.ccg_tile_mesh,
                                                  mesh[y.min():y.max() + 1, x.min():x.max() + 1])
                    self.assertEqual(set(domain.dma_ids), {100, 101})
        domains = create_virtual_domains(device, [2, 1, 1])
        self.assertEqual([d.ccg_tile_mesh.shape for d in domains], [(4, 8), (4, 4), (4, 4)])
        domains = create_virtual_domains(device, e3.FSD_DOMAIN_SIZE_RATIO)
        self.assertEqual([d.ccg_tile_mesh.size for d in domains], [16, 32, 16])
        self.assertEqual([d.ccg_tile_mesh.shape for d in domains], [(4, 4), (4, 8), (4, 4)])
        for ratios in ([3, 1], [2, 1], [0, 4], [2.0, 1, 1], [True, 1], []):
            with self.subTest(invalid=ratios), self.assertRaises(ValueError):
                create_virtual_domains(device, ratios)

    def test_response_overlays_and_slack_pairs_remain_visible_with_both_signs(self):
        config = FSDWorkloadConfig(camera_batch_size=4)
        requests = build_fsd_requests(config)
        rows = []
        for i, request in enumerate(requests):
            response = 10 + 3 * i
            rows.append({"scheduler": "spatial", "workload_id": request["workload_id"],
                         "workload_kind": request["workload_kind"], "response_ms": response,
                         "start_cycle": i * 100, "completion_cycle": i * 100 + 50,
                         **slo_fields(response, request["slo_ms"])})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            resource_dir = root / "spatial" / "resources"
            resource_dir.mkdir(parents=True)
            (root / "manifest.json").write_text(json.dumps({
                "experiment": "e3_full_cnn_fsd", "workload_config": asdict(config),
                "runs": [{"scheduler": "spatial"}]}))
            write_csv(root / "response_times.csv", rows)
            write_csv(root / "request_utilization.csv", [
                {"scheduler": "spatial", "workload_id": r["workload_id"],
                 "workload_kind": r["workload_kind"], "start_cycle": r["start_cycle"],
                 "completion_cycle": r["completion_cycle"], "measurement_cycles": 50,
                 "activity_scope": "device_during_request_execution",
                 "resource_dir": f"resources/requests/{i:04d}",
                 "ccg_utilization_percent": 25 + i, "noc_utilization_percent": 50,
                 "dma_utilization_percent": 50} for i, r in enumerate(rows)])
            write_csv(resource_dir / "ccg_summary.csv", [{"utilization": 0.5}, {"utilization": 0}])
            for target in ("noc", "dma"):
                write_csv(resource_dir / f"{target}_summary.csv", [
                    {"avg_bytes_per_cycle": 10, "peak_bytes_per_cycle": 20}])
            for i, row in enumerate(rows):
                request_dir = resource_dir / "requests" / f"{i:04d}"
                request_dir.mkdir(parents=True)
                write_csv(request_dir / "noc_summary.csv", [
                    {"avg_bytes_per_cycle": i + 1, "peak_bytes_per_cycle": 100},
                    {"avg_bytes_per_cycle": 0, "peak_bytes_per_cycle": 20}])
            captured = {}
            from scripts.experiments.common.visualization import plot_grouped_boxplots

            def capture(fig, path, **kwargs):
                captured[path.name] = [(bar.get_height(), bar.get_hatch(), bar.get_zorder(),
                                       bar.get_x(), bar.get_width())
                                       for ax in fig.axes for bar in ax.patches if hasattr(bar, "get_height")]

            with patch("matplotlib.figure.Figure.savefig", new=capture), patch(
                    "scripts.experiments.common.visualization.plot_grouped_boxplots",
                    wraps=plot_grouped_boxplots) as boxes, redirect_stdout(io.StringIO()):
                paths = e3.visualize(root)
            self.assertEqual(len(paths), 5)
            self.assertEqual(captured["fig_e3_ccg_utilization.png"][0][0], 25)
            request_ids = [r["workload_id"] for kind in FSD_WORKLOADS
                           for r in requests if r["workload_kind"] == kind]
            expected_utilization = {r["workload_id"]: 25 + i for i, r in enumerate(rows)}
            self.assertEqual([b[0] for b in captured["fig_e3_ccg_utilization.png"]],
                             [expected_utilization[key] for key in request_ids])
            for target in ("ccg", "dma"):
                self.assertEqual(len(captured[f"fig_e3_{target}_utilization.png"]), 17)
            expected_links = {r["workload_id"]: [i + 1, 0] for i, r in enumerate(rows)}
            self.assertEqual(boxes.call_args.args[2],
                             {"spatial": [expected_links[key] for key in request_ids]})
            self.assertEqual(captured["fig_e3_noc_utilization.png"], [])
            for metric, filename in (("response", "fig_e3_response_time.png"), ("slack", "fig_e3_slo_slack.png")):
                bars = captured[filename]
                for i, kind in enumerate(FSD_WORKLOADS):
                    values = [float(row["response_ms"]) for row in rows if row["workload_kind"] == kind]
                    if metric == "slack":
                        values = [FSD_SLO_MS[kind] - value for value in values]
                    worst = max(values) if metric == "response" else min(values)
                    self.assertAlmostEqual(bars[i][0], worst)
                    self.assertEqual(bars[i][1], "///")
                    self.assertAlmostEqual(bars[i + 3][0], sum(values) / len(values))
                    self.assertIsNone(bars[i + 3][1])
                    self.assertLess(bars[i][2], bars[i + 3][2])
                    if metric == "slack":
                        # Mean is left of worst with a real gap, regardless of
                        # either value's sign or relative bar length.
                        self.assertLess(bars[i + 3][3] + bars[i + 3][4], bars[i][3])
                    else:
                        self.assertEqual(bars[i][3:], bars[i + 3][3:])
            self.assertLess(min(bar[0] for bar in captured["fig_e3_slo_slack.png"]), 0)
            summary = response_summary(rows)
            self.assertEqual(summary["worst_response_ms"], max(row["response_ms"] for row in rows))
            self.assertEqual(summary["worst_slack_ms"], min(row["slack_ms"] for row in rows))
            (root / "request_utilization.csv").unlink()
            with self.assertRaisesRegex(ValueError, "rerun E3"):
                e3.visualize(root)


if __name__ == "__main__":
    unittest.main()
