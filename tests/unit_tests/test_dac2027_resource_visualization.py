"""Task-window distributions, per-channel normalization and saved plot values."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.dac2027.common.registry import WORKLOAD_LABELS
from scripts.dac2027.common.reporting import write_csv
from scripts.dac2027.common.visualization import (
    dma_channel_utilization, load_resource_results,
    noc_link_utilization, plot_dma_utilization, plot_resource_boxplots,
)


class DACResourceVisualizationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = self.root / 'vr' / 'respas'
        windows, requests = [], []
        for index, kind in enumerate(WORKLOAD_LABELS['vr']):
            relative = Path('resources/requests') / f'{index:04d}'
            directory = self.directory / relative
            directory.mkdir(parents=True)
            (directory / 'config.json').write_text(json.dumps({'start_cycle': 10, 'end_cycle': 30}))
            write_csv(directory / 'ccg_summary.csv', [
                {'core_id': index, 'utilization': value} for index, value in enumerate((0, .25, 1))])
            write_csv(directory / 'noc_summary.csv', [
                {'avg_bytes_per_cycle': average, 'peak_bytes_per_cycle': peak}
                for average, peak in ((0, 16), (8, 16), (8, 32))])
            write_csv(directory / 'dma_summary.csv', [
                {'instance_id': engine, 'channel_id': channel, 'avg_bytes_per_cycle': average,
                 'peak_bytes_per_cycle': peak}
                for engine, channel, average, peak in ((1, 0, 6, 8), (0, 1, 4, 16), (0, 0, 0, 8))])
            requests.append({'workload_id': f'{kind}.0', 'start_cycle': 10, 'completion_cycle': 30})
            windows.append({'workload_id': f'{kind}.0', 'workload_kind': kind, 'start_cycle': 10,
                'completion_cycle': 30, 'measurement_cycles': 20,
                'activity_scope': 'device_during_request_execution', 'resource_dir': relative.as_posix()})
        write_csv(self.directory / 'workload_profile.csv', requests)
        write_csv(self.directory / 'request_utilization.csv', windows)
        self.resource_dir = self.directory / windows[0]['resource_dir']
        self.results = {('vr', 'respas'): {kind: 1 for kind in WORKLOAD_LABELS['vr']}}

    def test_interval_data_retains_idle_resources_and_per_resource_capacities(self):
        resources = load_resource_results(self.root, self.results)
        self.assertEqual(set(resources), {('vr', 'respas')})
        for task in resources['vr', 'respas'].values():
            self.assertEqual(task['ccg'], [0, 25, 100])
            self.assertEqual(task['noc'], [0, 50, 25])
            self.assertEqual(task['dma'], {(1, 0): 75, (0, 1): 25, (0, 0): 0})

    def test_invalid_capacity_duplicate_channel_and_mismatched_interval(self):
        for target, reader in (('noc', noc_link_utilization), ('dma', dma_channel_utilization)):
            with self.subTest(target=target):
                path = self.resource_dir / f'{target}_summary.csv'
                content = path.read_text()
                write_csv(path, [{'instance_id': 0, 'channel_id': 0, 'avg_bytes_per_cycle': 1, 'peak_bytes_per_cycle': 0}])
                with self.assertRaises(ValueError):
                    reader(self.resource_dir)
                path.write_text(content)
        path = self.resource_dir / 'dma_summary.csv'
        content = path.read_text()
        path.write_text(content + content.splitlines()[1] + '\n')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            dma_channel_utilization(self.resource_dir)
        path.write_text(content)
        (self.resource_dir / 'config.json').write_text(json.dumps({'start_cycle': 0, 'end_cycle': 30}))
        with self.assertRaisesRegex(ValueError, 'interval'):
            load_resource_results(self.root, self.results)

    def test_boxplot_statistics_and_dma_bar_identities(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.axes import Axes
        from matplotlib.figure import Figure

        resources = load_resource_results(self.root, self.results)
        captured, boxes = {}, []
        save, boxplot = Figure.savefig, Axes.boxplot

        def record_save(fig, path, **kwargs):
            self.assertEqual(kwargs['bbox_inches'], 'tight')
            self.assertEqual(kwargs['pad_inches'], 0)
            captured[Path(path).name] = fig
            return save(fig, path, **kwargs)

        def record_boxplot(ax, *args, **kwargs):
            self.assertEqual(kwargs['whis'], (0, 100))
            artists = boxplot(ax, *args, **kwargs)
            boxes.append(artists)
            return artists

        with patch.object(Figure, 'savefig', record_save), patch.object(Axes, 'boxplot', record_boxplot):
            paths = plot_resource_boxplots(self.root, resources, 'ccg')
            paths += plot_resource_boxplots(self.root, resources, 'noc')
            paths += plot_dma_utilization(self.root, resources)
        self.assertEqual(len(paths), 6)
        self.assertTrue(all(path.is_file() and path.stat().st_size > 0 for path in paths))
        self.assertEqual([line.get_ydata()[0] for line in boxes[0]['medians']], [25, 25])
        self.assertAlmostEqual(boxes[0]['means'][0].get_ydata()[0], 125 / 3)
        self.assertEqual([line.get_ydata()[-1] for line in boxes[0]['whiskers']], [0, 100, 0, 100])
        self.assertEqual([line.get_ydata()[0] for line in boxes[1]['means']], [25, 25])
        for ax in captured['dma_utilization.png'].axes:
            self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], ['D0/C0', 'D0/C1', 'D1/C0'])
            self.assertEqual([bar.get_height() for bar in ax.patches], [0, 25, 75])
        for fig in captured.values():
            self.assertFalse(fig._suptitle)
            self.assertTrue(all(ax.get_title() == '' for ax in fig.axes))


if __name__ == '__main__':
    unittest.main()
