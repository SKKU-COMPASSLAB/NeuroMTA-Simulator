"""E2 defaults, virtual partitioning, and response SLO reporting contracts."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.experiments import e1_synthetic_workload as e1
from scripts.experiments import e2_concurrent_vision as e2
from scripts.experiments.common.device_setup import DeviceConfigType, create_device
from scripts.experiments.common.reporting import slo_fields, write_csv
from scripts.experiments.common.runtime_setup import create_runtime
from scripts.experiments.common.workload_setup import CAMERAS, VisionWorkloadConfig


class ConcurrentVisionTest(unittest.TestCase):
    def test_defaults_common_flags_and_visualization_only_mode(self):
        args = e2.parse_args([])
        self.assertEqual(args.workload_config, VisionWorkloadConfig(416, 10, 0.33, 0.25))
        self.assertEqual(args.slo_ms, 50)
        self.assertEqual(args.workload_config.output_shapes,
                         ((1, 52, 52, 15), (1, 26, 26, 15), (1, 13, 13, 15)))
        first = e1.parse_args([])
        for name in ("visualize", "skip_main", "save_timeseries", "max_parallel", "schedulers"):
            self.assertEqual(getattr(args, name), getattr(first, name))
        with patch.object(e2, "main") as main, patch.object(e2, "visualize") as visualize:
            e2.run(["-o", "/tmp/e2_saved", "--skip-main", "--visualize"])
            main.assert_not_called()
            visualize.assert_called_once_with(Path("/tmp/e2_saved"))
        for arguments in (["--max-parallel", "0"], ["--window-cycles", "0"],
                          ["--image-size", "31"], ["--slo-ms", "0"],
                          ["--slo-ms", "nan"], ["--width", "inf"],
                          ["--schedulers", "virtual", "virtual"]):
            with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    e2.parse_args(arguments)

    def test_four_virtual_camera_domains_cover_medium_mesh(self):
        device = create_device(DeviceConfigType.MEDIUM).initialize()
        _, runtime, domains = create_runtime(device, "virtual", domain_size_ratio=[1, 1, 1, 1])
        self.assertEqual([d.ccg_tile_mesh.shape for d in domains], [(4, 4)] * 4)
        assigned = [int(tile) for domain in domains for tile in domain.ccg_tile_mesh.flat]
        self.assertEqual(sorted(assigned), sorted(device.get_ccg_tile_mesh().flat))
        for domain in domains:
            self.assertEqual(set(domain.dma_ids), set(device.global_context.config.dma_tile_ids))
            self.assertIs(runtime.get_compilation_domain(domain.domain_id), domain)

    def test_slack_includes_wait_and_plot_retains_deadline_misses(self):
        # A response on the deadline meets the SLO; late responses retain negative slack.
        self.assertEqual(slo_fields(50, 50), {"slo_ms": 50, "slack_ms": 0,
                                            "deadline_met": True, "slo_violation": False})
        self.assertEqual(slo_fields(60, 50)["slack_ms"], -10)
        self.assertTrue(slo_fields(60, 50)["slo_violation"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            resource_dir = root / "spatial" / "resources"
            resource_dir.mkdir(parents=True)
            (root / "manifest.json").write_text(json.dumps({
                "experiment": "e2_concurrent_vision", "runs": [{"scheduler": "spatial"}]}))
            write_csv(root / "response_times.csv", [
                {"scheduler": "spatial", "workload_id": f"camera.{camera}",
                 "response_ms": response, **slo_fields(response, 50)}
                for camera, response in zip(CAMERAS, (10, 50, 60, 70))])
            write_csv(resource_dir / "ccg_summary.csv", [{"utilization": 1}, {"utilization": 0}])
            for target in ("noc", "dma"):
                write_csv(resource_dir / f"{target}_summary.csv", [
                    {"avg_bytes_per_cycle": 10, "peak_bytes_per_cycle": 20},
                    {"avg_bytes_per_cycle": 0, "peak_bytes_per_cycle": 80}])
            captured = {}
            from scripts.experiments.common.visualization import plot_grouped_boxplots

            def capture(fig, path, **kwargs):
                captured[path.name] = [bar.get_height() for ax in fig.axes for bar in ax.patches
                                       if hasattr(bar, "get_height")]

            with patch("matplotlib.figure.Figure.savefig", new=capture), patch(
                    "scripts.experiments.common.visualization.plot_grouped_boxplots",
                    wraps=plot_grouped_boxplots) as boxes:
                with redirect_stdout(io.StringIO()):
                    paths = e2.visualize(root)
            self.assertEqual(len(paths), 5)
            self.assertEqual(captured["fig_e2_response_time.png"], [10, 50, 60, 70])
            self.assertEqual(captured["fig_e2_slo_slack.png"], [40, 0, -10, -20])
            self.assertEqual(captured["fig_e2_ccg_utilization.png"], [50])
            self.assertEqual(captured["fig_e2_noc_utilization.png"], [])
            self.assertEqual(boxes.call_args.args[2], {"spatial": [[50, 0]]})
            self.assertEqual(captured["fig_e2_dma_utilization.png"], [10])


if __name__ == "__main__":
    unittest.main()
