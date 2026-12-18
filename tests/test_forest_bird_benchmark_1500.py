"""Regression tests for the published 1500-image score and negative cohort."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/tools'))
import forest_bird_benchmark_1500 as bench


class Benchmark1500Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.refs, cls.stock = bench.load()
        cls.neg = [r for r in cls.manifest['images'] if r['cohort'] == 'negative']

    def test_stock_and_cohorts(self):
        self.assertEqual(len(self.neg), 500)
        result = bench.measure(self.manifest, self.refs, self.stock)
        saved = bench.bm.read_json(bench.DATA / 'firmware-composite-af-v3.json')
        self.assertEqual(result, saved['firmware'])
        self.assertEqual(result['composite_af_v3']['explicit_empty_frames'], 502)
        self.assertEqual(result['composite_af_v3']['present_frames'], 998)
        self.assertEqual(result['negative']['fp_frames'], 118)
        self.assertEqual(result['negative']['eye_fp_frames'], 6)
        self.assertAlmostEqual(result['score_1500'], 61.39386172)
        self.assertAlmostEqual(result['score_1000'], 66.6232, places=4)
        self.assertAlmostEqual(result['eye_ap_1000'], .594, places=4)

    def test_missing_duplicate_and_hash_mismatch_are_not_abstentions(self):
        missing = self.stock.copy()
        key = self.neg[0]['image_id']
        row = missing.pop(key)
        with self.assertRaises(ValueError):
            bench.measure(self.manifest, self.refs, missing)
        with self.assertRaises(ValueError):
            bench.bm.indexed([row, row])
        missing[key] = dict(row, input_sha256='0' * 64)
        with self.assertRaises(ValueError):
            bench.measure(self.manifest, self.refs, missing)

    def test_negative_thresholds_no_eye_surcharge_and_frame_floor(self):
        rows = {k: dict(v, candidates=[]) for k, v in self.stock.items()}
        silent = bench.measure(self.manifest, self.refs, rows)
        self.assertEqual(silent['score_1500'], 0)
        for r, (kind, score) in zip(self.neg, bench.bm.FIRMWARE_THRESHOLDS.items()):
            rows[r['image_id']]['candidates'] = [dict(kind=kind, score=score, box_xyxy=[1, 1, 9, 9])]
        rows[self.neg[3]['image_id']]['candidates'] = [dict(kind='eye', score=.599, point_xy=[3, 4])]
        rows[self.neg[4]['image_id']]['candidates'] = [
            dict(kind='head', score=1, box_xyxy=[10, 10, 20, 20])] * 6
        m = bench.measure(self.manifest, self.refs, rows)
        self.assertEqual(m['negative']['fp_frames'], 4)
        self.assertEqual(m['negative']['eye_fp_frames'], 1)
        self.assertAlmostEqual(m['negative_penalty'], (3 * .4 + .55) * 100 / 998)
        self.assertAlmostEqual(m['score_1500'], -m['negative_penalty'])

    def test_old_empty_image_is_not_counted_twice(self):
        rows = copy.deepcopy(self.stock)
        key = next(k for k, r in self.refs.items() if k.startswith('fb_') and r['presence'] == 'absent')
        rows[key]['candidates'] = [dict(kind='eye', score=1, point_xy=[2, 2])]
        res = bench.measure(self.manifest, self.refs, rows)
        self.assertEqual(res['negative']['fp_frames'], 118)
        self.assertEqual(res['composite_af_v3']['explicit_empty_selected'], 119)
        self.assertAlmostEqual(res['negative_penalty'], 5.2293, places=4)

    def test_all_published_predictions_replay(self):
        result = bench.leaderboard(self.manifest, self.refs, self.stock)
        self.assertEqual(result, bench.bm.read_json(bench.DATA / 'leaderboard.json'))
        self.assertEqual(len(result['ranking']), 8)
        for score in result['scores'].values():
            self.assertAlmostEqual(score['score_1000'] - score['negative_penalty'], score['score_1500'])
            self.assertGreaterEqual(score['eye_ap_1000'], score['eye_ap_1500'])


if __name__ == '__main__':
    unittest.main()
