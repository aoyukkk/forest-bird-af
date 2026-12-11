from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/tools'))
from forest_bird_benchmark import (BENCHMARK, BENCHMARK_500, FIRMWARE_THRESHOLDS, comparison, indexed,
                                   load_data, maximum_matches, measure, score_composite_v3, validate_predictions)
import forest_bird_benchmark_1000 as bm1000


def eye(x, y=10, score=.9):
    return dict(kind='eye', point_xy=[x, y], score=score)


class BenchmarkTests(unittest.TestCase):
    def test_eye_assignment_maximizes_one_to_one_matches(self):
        self.assertEqual(maximum_matches([eye(14), eye(10)], [eye(10), eye(18)], 'eye'), 2)
        self.assertEqual(maximum_matches([eye(14), eye(14)], [eye(10)], 'eye'), 1)
        self.assertEqual(maximum_matches([eye(14.01)], [eye(10)], 'eye'), 0)

    def test_box_threshold_and_clipping(self):
        straight = dict(kind='bird', box_xyxy=[0, 0, 20, 10])
        edge = dict(kind='bird', box_xyxy=[-1, 0, 10, 10])
        self.assertEqual(maximum_matches([edge], [straight], 'bird'), 1)
        edge['box_xyxy'][2] = 9.99
        self.assertEqual(maximum_matches([edge], [straight], 'bird'), 0)

    def test_size_tolerance_preserves_old_hits_and_rejects_offset_or_huge_boxes(self):
        def box(coords): return dict(kind='bird', box_xyxy=coords)
        ref = box([100, 100, 120, 120])
        big, small = box([92,92,128,128]), box([106,102,114,118])
        shifted, huge = box([79,100,110,120]), box([80,80,140,140])
        self.assertEqual(maximum_matches([big], [ref], 'bird'), 0)
        self.assertEqual(maximum_matches([small], [ref], 'bird'), 0)
        for cand in (big,small,ref):
            self.assertEqual(maximum_matches([cand], [ref], 'bird', tolerant_boxes=True), 1)
        for cand in (shifted,huge):
            self.assertEqual(maximum_matches([cand], [ref], 'bird', tolerant_boxes=True), 0)
        self.assertEqual(maximum_matches([big,small], [ref], 'bird', tolerant_boxes=True), 1)

    def test_relaxed_metrics_do_not_change_eye_guidance_or_old_counts(self):
        ref = dict(kind='head', box_xyxy=[100,100,120,120])
        head = dict(kind='head', box_xyxy=[92,92,128,128], score=.9)
        refs = {'a':dict(presence='present',group='g',items=[ref,eye(111,111)])}
        rows = {'a':dict(candidates=[head,eye(115.1,111)])}
        strict, old = measure(refs,rows,FIRMWARE_THRESHOLDS)
        relaxed, new = measure(refs,rows,FIRMWARE_THRESHOLDS,include_tolerant=True)
        self.assertEqual({k:relaxed[k] for k in strict}, strict)
        self.assertEqual(relaxed['detection_box_tolerant']['head']['tp'], 1)
        self.assertEqual(relaxed['detection_box_tolerant']['eye']['tp'], 0)
        self.assertEqual({k:new[0][k] for k in old[0]}, old[0])

    def test_partial_parts_and_explicit_empty_remain_separate(self):
        bird = dict(kind='bird', box_xyxy=[0, 0, 20, 20], score=.8)
        refs = {'a': dict(presence='present', group='g', items=[bird]),
                'b': dict(presence='absent', group='h', items=[]),
                'c': dict(presence='present', group='i', items=[eye(10), bird])}
        pred = {'a': dict(candidates=[eye(10)]), 'b': dict(candidates=[eye(10)]),
                'c': dict(candidates=[bird, eye(17)])}
        result, detail = measure(refs, pred, FIRMWARE_THRESHOLDS)
        self.assertEqual(result['detection']['eye']['ignored_predictions'], 1)
        self.assertEqual(result['detection']['eye']['fp'], 2)
        g = result['guidance']
        self.assertEqual(g['supported'], 2)
        self.assertEqual(g['explicit_empty_selection_rate'], 1.)
        self.assertEqual((g['labelled_eye_hit_4px'], g['labelled_eye_hit_8px']), (0, 1))
        self.assertEqual(g['eye_selected_unassessed'], 1)
        self.assertEqual(detail[2]['selected_kind'], 'eye')

    def test_presence_abstention_and_no_empty_denominator(self):
        refs = {'a': dict(presence='present', group='g', items=[eye(10)])}
        old, old_detail = measure(refs, {'a': dict(candidates=[])}, FIRMWARE_THRESHOLDS)
        _, new_detail = measure(refs, {'a': dict(candidates=[eye(10)])}, FIRMWARE_THRESHOLDS)
        self.assertIsNone(old['guidance']['explicit_empty_selection_rate'])
        self.assertEqual(old['guidance']['abstain_present'], 1)
        self.assertEqual(comparison(old_detail, new_detail)['gained_ids'], ['a'])

    def test_predictions_require_all_ids_hashes_and_finite_coordinates(self):
        manifest = {'images': [dict(image_id='a', input_sha256='a' * 64)]}
        row = dict(image_id='a', input_sha256='a' * 64, candidates=[eye(10)])
        validate_predictions(indexed([row]), manifest)
        for invalid in ({}, {'a': dict(row, input_sha256='b' * 64)},
                        {'a': dict(row, candidates=[eye(float('nan'))])},
                        {'a': dict(row, candidates=[eye(10, score=float('inf'))])}):
            with self.assertRaises(ValueError):
                validate_predictions(invalid, manifest)
        with self.assertRaises(ValueError):
            indexed([row, deepcopy(row)])

    def test_committed_firmware_scores_reproduce_on_all_splits(self):
        for split in ('train', 'val', 'test'):
            with self.subTest(split=split):
                manifest, refs, baseline = load_data(split)
                validate_predictions(baseline, manifest)
                result, _ = measure(refs, baseline, FIRMWARE_THRESHOLDS)
                saved = json.loads((BENCHMARK / f'firmware-{split}.json').read_text())['firmware']
                self.assertEqual(result, {k: saved[k] for k in result})

    def test_full_benchmark_has_exact_frozen_cohort_and_reproducible_firmware_score(self):
        cohort = json.loads((BENCHMARK_500 / 'cohort.json').read_text())
        manifest, refs, baseline = load_data('benchmark500')
        old_train, _, _ = load_data('train')
        old_val, _, _ = load_data('val')
        old_test, _, _ = load_data('test')
        train = {r['image_id']: r for r in old_train['images']}
        quarantine = {k for k, r in train.items() if r['group'] == 'fb_0496'}
        thin = set(sorted((k for k, r in train.items() if r['group'] == 'fb_0001'),
                          key=lambda k: hashlib.sha256(f'forest-bird-af-500-v1:{k}'.encode()).hexdigest())[:14])
        expect = (set(train) - quarantine - thin) | {r['image_id'] for m in (old_val, old_test) for r in m['images']}
        self.assertEqual(len(expect), 500)
        self.assertEqual(cohort['image_ids'], sorted(expect))
        self.assertEqual([r['image_id'] for r in manifest['images']], sorted(expect))
        validate_predictions(baseline, manifest)
        with self.assertRaises(ValueError):
            validate_predictions({k: v for k, v in baseline.items() if k in train}, manifest)
        result, _ = measure(refs, baseline, FIRMWARE_THRESHOLDS)
        saved = json.loads((BENCHMARK_500 / 'firmware.json').read_text())['firmware']
        self.assertEqual(result, {k: saved[k] for k in result})
        self.assertEqual(result['guidance']['explicit_empty'], 2)
        expanded, _ = measure(refs, baseline, FIRMWARE_THRESHOLDS, include_tolerant=True)
        current = json.loads((BENCHMARK_500 / 'firmware-box-tolerant-v1.json').read_text())
        self.assertEqual(expanded, {k: current['firmware'][k] for k in expanded})
        self.assertEqual(current['metric_protocol']['primary'], 'box_tolerant_macro_f1')

    def test_composite_v3_hierarchy_adaptive_eye_and_cooccurrence(self):
        # Head diagonal = hypot(40, 30) = 50 -> adaptive eye radius = clamp(0.15 * 50, 2.5, 6.0) = 6.0 px.
        head = dict(kind='head', box_xyxy=[100, 100, 140, 130])
        bird = dict(kind='bird', box_xyxy=[80, 90, 180, 170])
        gt = dict(presence='present', group='g', items=[bird, head, eye(120, 115)])
        # Eye within 6px inside head -> +1.00
        r_eye = score_composite_v3({'a': gt}, {'a': dict(candidates=[eye(125.5, 115, score=0.9)])})
        self.assertAlmostEqual(r_eye['score_v3'], 100.0)
        self.assertAlmostEqual(r_eye['eye_hit_rate_adaptive'], 1.0)
        # Head hit away from eye (>6px from eye) when eye is labelled -> +0.80
        r_head = score_composite_v3({'a': gt}, {'a': dict(candidates=[dict(kind='head', box_xyxy=[100, 102, 116, 126], score=0.8)])})
        self.assertAlmostEqual(r_head['score_v3'], 80.0)
        # Body hit when head/eye labelled -> +0.55
        r_body = score_composite_v3({'a': gt}, {'a': dict(candidates=[dict(kind='bird', box_xyxy=[145, 140, 175, 165], score=0.7)])})
        self.assertAlmostEqual(r_body['score_v3'], 55.0)
        # Primary outside + co-occurring eye -> correctable_outside = 0.00, 1 BG box forgiven (grace=1)
        r_co_eye = score_composite_v3({'a': gt}, {'a': dict(candidates=[eye(10, 10, score=0.95), eye(120, 115, score=0.70)])})
        self.assertAlmostEqual(r_co_eye['score_v3'], 0.0)
        self.assertAlmostEqual(r_co_eye['background_box_penalty'], 0.0)
        self.assertEqual(r_co_eye['correctable_outside_count'], 1)
        # Primary outside + co-occurring body only -> -0.10, grace=1 keeps extra penalty 0
        r_co_body = score_composite_v3({'a': gt}, {'a': dict(candidates=[eye(10, 10, score=0.95), dict(kind='bird', box_xyxy=[145, 140, 175, 165], score=0.70)])})
        self.assertAlmostEqual(r_co_body['score_v3'], -10.0)
        self.assertAlmostEqual(r_co_body['background_box_penalty'], 0.0)
        # Pure outside with 1 BG box -> -0.40, NO double-counting from BG box penalty
        r_pure1 = score_composite_v3({'a': gt}, {'a': dict(candidates=[eye(10, 10, score=0.95)])})
        self.assertAlmostEqual(r_pure1['score_v3'], -40.0)
        self.assertAlmostEqual(r_pure1['background_box_penalty'], 0.0)

    def test_composite_v3_confidence_weighted_bg_penalty_and_multibird_immunity(self):
        bird1 = dict(kind='bird', box_xyxy=[10, 10, 60, 60])
        bird2 = dict(kind='bird', box_xyxy=[200, 100, 260, 160])
        gt = dict(presence='present', group='g', items=[bird1, bird2, eye(35, 35), eye(230, 130)])
        # Many true boxes on a multi-bird frame + 1 stray BG box -> 0 background penalty
        true_many = [
            eye(35, 35, score=0.95), eye(230, 130, score=0.90),
            dict(kind='bird', box_xyxy=[10, 10, 60, 60], score=0.9),
            dict(kind='bird', box_xyxy=[200, 100, 260, 160], score=0.9),
            dict(kind='bird', box_xyxy=[12, 12, 58, 58], score=0.8),
            dict(kind='bird', box_xyxy=[300, 200, 320, 220], score=0.95),  # 1 stray BG box forgiven
        ]
        r_multi = score_composite_v3({'a': gt}, {'a': dict(candidates=true_many)})
        self.assertAlmostEqual(r_multi['score_v3'], 100.0)
        self.assertAlmostEqual(r_multi['background_box_penalty'], 0.0)
        # 2 BG boxes: lowest-conf forgiven; 2nd at threshold (w=0 -> -0.03) vs 2nd at 1.0 (w=1 -> -0.09)
        bg_lo = [eye(35, 35, score=0.95), dict(kind='bird', box_xyxy=[300, 200, 320, 220], score=0.40),
                 dict(kind='bird', box_xyxy=[320, 200, 340, 220], score=0.40)]
        bg_hi = [eye(35, 35, score=0.95), dict(kind='bird', box_xyxy=[300, 200, 320, 220], score=0.40),
                 dict(kind='bird', box_xyxy=[320, 200, 340, 220], score=1.00)]
        r_lo = score_composite_v3({'a': gt}, {'a': dict(candidates=bg_lo)})
        r_hi = score_composite_v3({'a': gt}, {'a': dict(candidates=bg_hi)})
        self.assertAlmostEqual(r_lo['score_v3'], 97.0)
        self.assertAlmostEqual(r_hi['score_v3'], 91.0)
        # Massive spam on a pure-outside frame respects total floor -0.55 (-55.0)
        spam_pure = [dict(kind='bird', box_xyxy=[300 + i, 200, 310 + i, 210], score=0.99) for i in range(12)]
        r_floor = score_composite_v3({'a': gt}, {'a': dict(candidates=spam_pure)})
        self.assertAlmostEqual(r_floor['score_v3'], -55.0)

    def test_benchmark_1000_committed_v3_and_legacy_baselines_reproduce(self):
        _, subsets = bm1000.load()
        refs_all = {k: v for _, ds in subsets.items() for k, v in ds[1].items()}
        stock_all = {k: v for _, ds in subsets.items() for k, v in ds[2].items()}
        saved_v3 = json.loads((bm1000.DATA / 'firmware-composite-af-v3.json').read_text(encoding='utf-8'))['firmware']
        for name, ds in subsets.items():
            got = bm1000.measure(ds[1], stock_all, group_ready=(name == 'hard'), include_composite=True)
            self.assertEqual(got, saved_v3['cohorts'][name])
        got_pooled = bm1000.measure(refs_all, stock_all, group_ready=False, include_composite=True)
        self.assertEqual(got_pooled, saved_v3['pooled'])
        saved_v1 = json.loads((bm1000.DATA / 'firmware-box-tolerant-v1.json').read_text(encoding='utf-8'))['firmware']
        got_v1_pooled = bm1000.measure(refs_all, stock_all, group_ready=False, include_composite=False)
        self.assertEqual(got_v1_pooled, saved_v1['pooled'])
