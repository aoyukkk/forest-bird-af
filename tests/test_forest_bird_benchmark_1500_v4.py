"""Protocol v4 boundaries, spatial grouping, CLI and frozen historical replay."""
from pathlib import Path
import json
import subprocess
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1] / 'scripts/tools'
sys.path.insert(0, str(TOOLS))
import forest_bird_benchmark_1500 as bench


class ProtocolTests(unittest.TestCase):
    body = dict(kind='bird', box_xyxy=[0, 0, 40, 40], score=.4)
    head = dict(kind='head', box_xyxy=[1, 1, 9, 9], score=.5)
    eye = dict(kind='eye', point_xy=[5, 5], score=.6)

    def value(self, cs, labels=None):
        gt = dict(presence='absent' if labels is None else 'present', items=labels or [])
        return bench.v4.frame(gt, cs, bench.bm.FIRMWARE_THRESHOLDS)[0]

    def test_priority_and_dedup(self):
        self.assertEqual(self.value([dict(self.eye, score=.5999)]), 0)
        self.assertEqual(self.value([self.body]), -.70)
        self.assertEqual(self.value([self.body, self.head]), -.85)
        self.assertEqual(self.value([self.eye, self.body, self.head] * 3), -1.)
        self.assertAlmostEqual(self.value([self.body, dict(self.head, score=1, box_xyxy=[60, 60, 65, 65])]), -.94)
        self.assertEqual(self.value([dict(self.eye, point_xy=[10*i, 1], score=1) for i in range(10)]), -1.25)

    def test_partial_visibility_and_background(self):
        gt = [self.body, self.head, self.eye]
        wrong = dict(self.eye, point_xy=[90, 90], score=1)
        self.assertEqual(self.value([], gt), 0.)
        self.assertEqual(self.value([wrong], gt), -.8)
        self.assertEqual(self.value([wrong, self.body], gt), -.3)
        self.assertEqual(self.value([wrong, self.eye], gt), -.3)
        self.assertEqual(self.value([self.body], gt), .55)
        self.assertEqual(self.value([self.body], [self.body]), 1.)
        self.assertEqual(self.value([self.head], [self.head]), 1.)
        self.assertEqual(self.value([self.eye], gt), 1.)
        self.assertEqual(self.value([dict(self.head, box_xyxy=[7, 7, 9, 9])], gt), .8)

    def test_cli_default_and_archive(self):
        for args, filename in [([], 'leaderboard-v4.json'), (['--protocol', 'v3'], 'leaderboard.json')]:
            output = subprocess.check_output([sys.executable, '-B', str(TOOLS / 'forest_bird_benchmark_1500.py'),
                                              'leaderboard', *args])
            self.assertEqual(json.loads(output), bench.bm.read_json(bench.DATA / filename))

    def test_stock(self):
        report = bench.measure(*bench.load(), protocol='v4')
        self.assertEqual(report, bench.bm.read_json(bench.DATA / 'firmware-composite-af-v4.json')['firmware'])
        self.assertEqual(report['composite_af_v4']['explicit_empty_frames'], 502)
        self.assertEqual(report['negative']['fp_frames'], 118)
        self.assertAlmostEqual(report['score_1500'], 54.04909018)
        self.assertAlmostEqual(report['score_1500'] + report['negative_penalty'], report['score_1000'])
