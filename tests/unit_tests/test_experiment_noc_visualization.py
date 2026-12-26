"""Link normalization and distribution plots shared by E1/E2/E3."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.experiments.common.reporting import write_csv
from scripts.experiments.common.visualization import noc_link_utilization, plot_grouped_boxplots


class NoCVisualizationTest(unittest.TestCase):
    def test_each_link_uses_its_own_capacity_and_idle_links_remain(self):
        with tempfile.TemporaryDirectory() as directory:
            write_csv(Path(directory) / "noc_summary.csv", [
                {"avg_bytes_per_cycle": 8, "peak_bytes_per_cycle": 16},
                {"avg_bytes_per_cycle": 8, "peak_bytes_per_cycle": 32},
                {"avg_bytes_per_cycle": 0, "peak_bytes_per_cycle": 16}])
            self.assertEqual(noc_link_utilization(directory), [50, 25, 0])

    def test_invalid_link_capacity_and_measurements_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for average, peak in ((1, 0), (1, -1), (-1, 16), (float("nan"), 16)):
                with self.subTest(average=average, peak=peak):
                    write_csv(Path(directory) / "noc_summary.csv", [
                        {"avg_bytes_per_cycle": average, "peak_bytes_per_cycle": peak}])
                    with self.assertRaises(ValueError):
                        noc_link_utilization(directory)

    def test_boxes_show_quartiles_median_mean_and_full_range(self):
        from matplotlib.axes import Axes

        original = Axes.boxplot
        captured = []

        def record(ax, *args, **kwargs):
            artists = original(ax, *args, **kwargs)
            captured.append(artists)
            return artists

        with tempfile.TemporaryDirectory() as directory, patch.object(Axes, "boxplot", new=record):
            path = plot_grouped_boxplots(
                Path(directory) / "noc.png", ["A", "B"],
                {"sequential": [[0, 0, 25, 50, 100], None],
                 "spatial": [None, [0, 0]]}, title="NoC", ylabel="Utilization (%)")
            self.assertTrue(path.is_file())
        first = captured[0]
        self.assertEqual(sorted(set(first["boxes"][0].get_path().vertices[:, 1])), [0, 50])
        self.assertEqual(first["medians"][0].get_ydata()[0], 25)
        self.assertEqual(first["means"][0].get_ydata()[0], 35)
        self.assertEqual([line.get_ydata()[-1] for line in first["whiskers"]], [0, 100])
        self.assertEqual(captured[1]["medians"][0].get_ydata()[0], 0)


if __name__ == "__main__":
    unittest.main()
