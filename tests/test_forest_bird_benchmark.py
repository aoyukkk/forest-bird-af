from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/tools'))
from forest_bird_benchmark import (BENCHMARK, BENCHMARK_500, FIRMWARE_THRESHOLDS, comparison, indexed,
                                   load_data, maximum_matches, measure, validate_predictions)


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
