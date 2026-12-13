from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/tools'))
from forest_bird_benchmark import (BENCHMARK, BENCHMARK_500, FIRMWARE_THRESHOLDS, comparison, indexed,
                                   load_data, maximum_matches, measure, score_composite_v3, score_detection_ap_v1,
                                   score_eye_ap_v1, validate_predictions)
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
        saved_eye = json.loads((bm1000.DATA / 'firmware-eye-ap-v1.json').read_text(encoding='utf-8'))['firmware']
        for name, ds in subsets.items():
            got_e = bm1000.measure(ds[1], stock_all, group_ready=(name == 'hard'), include_composite=True, include_eye_ap=True)
            self.assertEqual(got_e, saved_eye['cohorts'][name])
        got_e_pooled = bm1000.measure(refs_all, stock_all, group_ready=False, include_composite=True, include_eye_ap=True)
        self.assertEqual(got_e_pooled, saved_eye['pooled'])

    def test_detection_ap_v1_perfect_and_all_wrong(self):
        refs = {
            'a': dict(presence='present', group='g1', items=[
                dict(kind='bird', box_xyxy=[10, 10, 110, 110]),
                dict(kind='head', box_xyxy=[20, 20, 60, 50]),
                eye(40, 35),
            ]),
            'b': dict(presence='absent', group='g2', items=[]),
        }
        perfect = {
            'a': dict(candidates=[
                dict(kind='bird', box_xyxy=[10, 10, 110, 110], score=0.95),
                dict(kind='head', box_xyxy=[20, 20, 60, 50], score=0.90),
                eye(40, 35, score=0.85),
            ]),
            'b': dict(candidates=[]),
        }
        rep_ok = score_detection_ap_v1(refs, perfect)
        self.assertAlmostEqual(rep_ok['bird']['ap50'], 1.0)
        self.assertAlmostEqual(rep_ok['bird']['ap50_95'], 1.0)
        self.assertAlmostEqual(rep_ok['head']['ap50'], 1.0)
        self.assertAlmostEqual(rep_ok['head']['ap50_95'], 1.0)
        self.assertAlmostEqual(rep_ok['eye']['ap'], 1.0)
        self.assertAlmostEqual(rep_ok['mAP'], 1.0)
        self.assertAlmostEqual(rep_ok['bird']['operating_point']['precision'], 1.0)
        self.assertAlmostEqual(rep_ok['bird']['operating_point']['recall'], 1.0)

        wrong = {
            'a': dict(candidates=[
                dict(kind='bird', box_xyxy=[200, 150, 260, 210], score=0.95),
                dict(kind='head', box_xyxy=[210, 160, 240, 190], score=0.90),
                eye(225, 175, score=0.85),
            ]),
            'b': dict(candidates=[
                dict(kind='bird', box_xyxy=[10, 10, 50, 50], score=0.80),
            ]),
        }
        rep_bad = score_detection_ap_v1(refs, wrong)
        self.assertAlmostEqual(rep_bad['bird']['ap50'], 0.0)
        self.assertAlmostEqual(rep_bad['bird']['ap50_95'], 0.0)
        self.assertAlmostEqual(rep_bad['head']['ap50'], 0.0)
        self.assertAlmostEqual(rep_bad['eye']['ap'], 0.0)
        self.assertAlmostEqual(rep_bad['mAP'], 0.0)
        self.assertAlmostEqual(rep_bad['bird']['operating_point']['precision'], 0.0)
        self.assertAlmostEqual(rep_bad['bird']['operating_point']['recall'], 0.0)

    def test_detection_ap_v1_hand_calculated_boxes_and_adaptive_eyes(self):
        refs = {
            'a': dict(presence='present', group='g1', items=[
                dict(kind='bird', box_xyxy=[0, 0, 100, 100]),
                dict(kind='head', box_xyxy=[100, 100, 140, 130]),  # diag=50 -> radius=6.0
                eye(120, 115),
            ]),
            'b': dict(presence='present', group='g2', items=[
                dict(kind='bird', box_xyxy=[0, 0, 100, 100]),
                dict(kind='head', box_xyxy=[10, 10, 18, 16]),      # diag=10 -> radius=2.5
                eye(14, 13),
            ]),
            'c': dict(presence='present', group='g3', items=[
                eye(200, 200),                                      # no head -> fallback radius=4.0
            ]),
            'd': dict(presence='absent', group='g4', items=[]),
        }
        preds = {
            'a': dict(candidates=[
                dict(kind='bird', box_xyxy=[0, 0, 100, 100], score=0.90),       # TP (IoU=1.0)
                dict(kind='bird', box_xyxy=[0, 0, 100, 100], score=0.70),       # FP (dup)
                dict(kind='head', box_xyxy=[100, 100, 140, 130], score=0.90),   # TP
                dict(kind='eye', box_xyxy=[122, 112, 128, 118], score=0.95),    # box center (125,115), d=5<=6 TP
            ]),
            'b': dict(candidates=[
                dict(kind='bird', box_xyxy=[20, 0, 120, 100], score=0.30),      # IoU=2/3: TP at <=0.65, FP at >=0.70
                eye(17.0, 13.0, score=0.85),                                    # d=3.0 > 2.5 -> FP
                eye(16.5, 13.0, score=0.20),                                    # d=2.5 <= 2.5 -> TP
            ]),
            'c': dict(candidates=[
                eye(204.0, 200.0, score=0.75),                                  # d=4.0 <= 4.0 -> TP
            ]),
            'd': dict(candidates=[
                dict(kind='bird', box_xyxy=[10, 10, 50, 50], score=0.80),       # FP (absent frame)
            ]),
        }
        rep = score_detection_ap_v1(refs, preds, FIRMWARE_THRESHOLDS)
        # Bird: AP50 = 76/101, AP50:95 = 61/101, operating point @0.40: tp=1, fp=2 -> P=1/3, R=1/2
        self.assertAlmostEqual(rep['bird']['ap50'], 76.0 / 101.0, places=12)
        self.assertAlmostEqual(rep['bird']['ap50_95'], 61.0 / 101.0, places=12)
        self.assertAlmostEqual(rep['bird']['operating_point']['precision'], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(rep['bird']['operating_point']['recall'], 0.5, places=12)
        # Head: 1 TP out of 2 GTs -> AP50 = 51/101, AP50:95 = 51/101
        self.assertAlmostEqual(rep['head']['ap50'], 51.0 / 101.0, places=12)
        self.assertAlmostEqual(rep['head']['ap50_95'], 51.0 / 101.0, places=12)
        # Eye: AP = 84.25/101, operating point @0.60: tp=2, fp=1 -> P=2/3, R=2/3
        self.assertAlmostEqual(rep['eye']['ap'], 84.25 / 101.0, places=12)
        self.assertAlmostEqual(rep['eye']['operating_point']['precision'], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(rep['eye']['operating_point']['recall'], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(rep['mAP'], (76.0 + 51.0 + 84.25) / (3.0 * 101.0), places=12)

        # Eye-only protocol must match detection-ap-v1 eye block exactly and omit bird/head box AP
        rep_eye = score_eye_ap_v1(refs, preds, FIRMWARE_THRESHOLDS)
        self.assertEqual(rep_eye['protocol'], 'eye-ap-v1')
        self.assertNotIn('bird', rep_eye)
        self.assertNotIn('head', rep_eye)
        self.assertAlmostEqual(rep_eye['eye_ap'], 84.25 / 101.0, places=12)
        self.assertEqual(rep_eye['eye'], rep['eye'])
