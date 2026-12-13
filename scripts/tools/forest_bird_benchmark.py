"""Score Forest Bird Benchmark 500 or a historical split (standard library only)."""
import argparse
import bisect
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / 'benchmark' / 'v1'
BENCHMARK_500 = ROOT / 'benchmark' / '500'
PARTS = ('eye', 'head', 'bird')
SLOTS = {0: 'bird', 4: 'bird', 1: 'head', 2: 'eye', 3: 'eye'}
W, H = 384, 256
FIRMWARE_THRESHOLDS = dict(eye=.6, head=.5, bird=.4)
FIRMWARE_BODY = 'e8d371e77efc3035d0c633c8c90aa4851f1675e5abcf7999edb23adc6439722b'
STRICT_BOX_IOU = .50
TOLERANT_BOX_IOU = .30
COMPOSITE_V3_PROTOCOL = dict(
    id='composite-af-v3',
    scale=100.0,
    eye_hit=1.0,
    head_when_eye_labelled=0.80,
    body_when_finer_labelled=0.55,
    abstain=0.0,
    correctable_outside_with_eye_or_head=0.0,
    correctable_outside_with_body=-0.10,
    pure_outside=-0.40,
    explicit_empty_selected=-0.40,
    eye_radius_min_px=2.5,
    eye_radius_max_px=6.0,
    eye_radius_head_diag_ratio=0.15,
    eye_radius_fallback_px=4.0,
    bg_box_grace_count=1,
    bg_box_base_penalty=0.03,
    bg_box_conf_penalty=0.06,
    bg_box_frame_cap=0.40,
    frame_score_floor=-0.55,
)
EYE_AP_V1_PROTOCOL = dict(
    id='eye-ap-v1',
    plane=[W, H],
    ap_interpolation_points=101,
    eye_radius_min_px=2.5,
    eye_radius_max_px=6.0,
    eye_radius_head_diag_ratio=0.15,
    eye_radius_fallback_px=4.0,
    note='Eye-only point AP (omits bird/head box AP to avoid cross-brand box-tightness convention bias).',
)
DETECTION_AP_IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
DETECTION_AP_V1_PROTOCOL = dict(
    id='detection-ap-v1',
    plane=[W, H],
    iou_thresholds=list(DETECTION_AP_IOU_THRESHOLDS),
    ap_interpolation_points=101,
    eye_radius_min_px=2.5,
    eye_radius_max_px=6.0,
    eye_radius_head_diag_ratio=0.15,
    eye_radius_fallback_px=4.0,
    map_components=['bird_ap50', 'head_ap50', 'eye_ap'],
)


def sha_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def indexed(rows):
    out = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('image_id'), str):
            raise ValueError('Expected an object with a string image_id')
        key = row['image_id']
        if key in out:
            raise ValueError(f'Duplicate image_id: {key}')
        out[key] = row
    return out


def jsonl(path):
    return indexed(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip())


def load_data(split):
    lock = read_json(BENCHMARK / 'lock.json')
    for name, value in lock['source_sha256'].items():
        # Ignore Git checkout line endings for source JSON/JSONL only.
        raw = (ROOT / name).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(raw).hexdigest() != value:
            raise ValueError(f'Frozen benchmark source changed: {name}')
    if (lock['firmware_body_sha256'] != FIRMWARE_BODY
            or any(read_json(ROOT / name)['model_body_sha256'] != FIRMWARE_BODY
                   for name in lock['native_runtime_locks'])):
        raise ValueError('Firmware model identity mismatch')
    labels = jsonl(ROOT / lock['labels'])
    first_pass = jsonl(ROOT / lock['first_pass'])
    images = indexed(read_json(ROOT / lock['split_manifest'])['images'])
    assets = lock['input_archives']
    all_preds = indexed(row for name in lock['native_predictions'] for row in jsonl(ROOT / name).values())
    groups = defaultdict(set)
    hashes = set()
    for key, image in images.items():
        groups[image['leakage_group_id']].add(image['split'])
        if image['input_sha256'] in hashes:
            raise ValueError(f'Duplicate exact input in benchmark: {key}')
        hashes.add(image['input_sha256'])
    if any(len(v) != 1 for v in groups.values()):
        raise ValueError('Group leakage in frozen split')
    cohort, selected_ids = None, None
    if split == 'benchmark500':
        cohort = read_json(BENCHMARK_500 / 'cohort.json')
        if (cohort['benchmark'] != 'forest-bird-af-500-v1'
                or len(cohort['image_ids']) != 500 or len(set(cohort['image_ids'])) != 500
                or not set(cohort['image_ids']) <= images.keys()):
            raise ValueError('Invalid frozen 500-image cohort')
        selected_ids = set(cohort['image_ids'])
    manifest, refs, baseline = [], {}, {}
    for key, r in sorted(images.items()):
        if (selected_ids is not None and key not in selected_ids) or (selected_ids is None and r['split'] != split):
            continue
        gt, src, native = labels[key], first_pass[key], all_preds[key]
        a = gt['annotation_image']
        if (not src['confirmed'] or src['review_status'] != 'confirmed'
                or any(gt[k] != src[k] for k in ('items', 'presence', 'revision', 'annotation_image'))
                or gt['presence'] not in ('present', 'absent')
                or gt['split'] != r['split'] or not gt['in_queue']
                or a['png_sha256'] != r['png_sha256']
                or not a['input_chw_u8_sha256'] == r['input_sha256'] == native['input_sha256']
                or not a['preprocess_id'] == r['preprocess_id'] == native['preprocess_id']
                or [a['width'], a['height']] != [W, H]):
            raise ValueError(f'Label/input/native provenance mismatch: {key}')
        refs[key] = dict(presence=gt['presence'], items=[i for i in gt['items'] if i['kind'] in PARTS],
                         group=r['leakage_group_id'])
        manifest.append(dict(image_id=key, input_sha256=r['input_sha256'], png_sha256=r['png_sha256'],
                             png=f'input-png/{key}.png', chw=f'input-chw-u8/{key}.bin',
                             archive=assets[r['batch']]['file'], group=r['leakage_group_id']))
        if cohort:
            manifest[-1]['historical_split'] = r['split']
        baseline[key] = dict(image_id=key, input_sha256=r['input_sha256'], candidates=[
            dict(kind=SLOTS[c['class_slot']], box_xyxy=c['box_input_xyxy'], score=c['native_integer_score'] / 1000)
            for c in native['candidates'] if c['class_slot'] in SLOTS])
    archives = sorted((a for a in assets.values() if any(r['archive'] == a['file'] for r in manifest)),
                      key=lambda a: a['file'])
    if len(manifest) != (500 if cohort else lock['split_counts'][split]):
        raise ValueError('Frozen split count mismatch')
    info = dict(benchmark=cohort['benchmark'] if cohort else 'forest-bird-af-v1', split=split, width=W,
                height=H, archives=archives, images=manifest)
    if cohort:
        if (Counter(r['historical_split'] for r in manifest) != cohort['historical_split_counts']
                or Counter(r['presence'] for r in refs.values()) != cohort['presence_counts']
                or len({r['group'] for r in manifest}) != cohort['group_count']):
            raise ValueError('Frozen cohort composition mismatch')
        info['cohort_sha256'] = sha_file(BENCHMARK_500 / 'cohort.json')
    return info, refs, baseline


def numbers(value, count):
    return (isinstance(value, list) and len(value) == count
            and all(type(x) in (int, float) and math.isfinite(x) for x in value))


def center(item):
    if 'point_xy' in item:
        return item['point_xy']
    x, y, r, b = item['box_xyxy']
    return [(x + r) / 2, (y + b) / 2]


def validate_predictions(rows, manifest):
    expected = {r['image_id']: r['input_sha256'] for r in manifest['images']}
    if set(rows) != set(expected):
        raise ValueError(f'Image set mismatch; missing={sorted(set(expected) - set(rows))[:8]}, '
                         f'extra={sorted(set(rows) - set(expected))[:8]}')
    for key, row in rows.items():
        if row.get('input_sha256') != expected[key] or not isinstance(row.get('candidates'), list):
            raise ValueError(f'Input hash or candidates mismatch: {key}')
        for i, c in enumerate(row['candidates']):
            def bad(message):
                raise ValueError(f'{key} candidate {i}: {message}')
            if not isinstance(c, dict) or c.get('kind') not in PARTS:
                bad('Expected eye/head/bird')
            if not numbers([c.get('score')], 1) or not 0 <= c['score'] <= 1:
                bad('Score must be finite in [0,1]')
            if 'box_xyxy' in c:
                b = c['box_xyxy']
                if (not numbers(b, 4) or not max(0, b[0]) < min(W, b[2])
                        or not max(0, b[1]) < min(H, b[3])):
                    bad('Box must have positive area inside the input')
            elif c['kind'] != 'eye' or 'point_xy' not in c:
                bad('Head/bird require a box; eye requires a point or a box')
            if 'point_xy' in c and (c['kind'] != 'eye' or not numbers(c['point_xy'], 2)):
                bad('Only eye may provide an explicit point')
            x, y = center(c)
            if not (0 <= x < W and 0 <= y < H):
                bad('Point/center outside the input plane')


def ratio(a, b):
    return a / b if b else None


def iou(a, b):
    def clip(x):
        return [max(0., x[0]), max(0., x[1]), min(W, x[2]), min(H, x[3])]
    a, b = clip(a), clip(b)
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    denom = area(a) + area(b) - intersection
    return intersection / denom if denom > 0.0 else 0.0


def box_match(prediction, reference, tolerant=False):
    reference_box = reference['box_xyxy']
    overlap = iou(prediction['box_xyxy'], reference_box)
    if overlap >= STRICT_BOX_IOU:
        return True
    if not tolerant or overlap < TOLERANT_BOX_IOU:
        return False
    x, y = center(prediction)
    l, t, r, b = reference_box
    return l <= x <= r and t <= y <= b


def maximum_matches(pred, truth, kind, radius=4, *, tolerant_boxes=False):
    """Maximum one-to-one matches at the submitted operating point (not AP)."""
    neighbors = []
    for p in pred:
        neighbors.append([j for j, t in enumerate(truth)
                          if (math.dist(center(p), center(t)) <= radius if kind == 'eye'
                              else box_match(p, t, tolerant_boxes))])
    # Iterative augmenting paths: no Python recursion limit on crowds.
    owner = {}
    for start in range(len(pred)):
        queue, predecessor, seen = [start], {}, {start}
        free = None
        for i in queue:
            for j in neighbors[i]:
                if j in predecessor:
                    continue
                predecessor[j] = i
                if j not in owner:
                    free = j
                    break
                k = owner[j]
                if k not in seen:
                    queue.append(k)
                    seen.add(k)
            if free is not None:
                break
        while free is not None:
            i = predecessor[free]
            old = next((j for j, k in owner.items() if k == i), None)
            owner[free] = i
            free = old
    return len(owner)


def summarize_detection(c):
    return dict(c, precision=ratio(c['tp'], c['tp'] + c['fp']), recall=ratio(c['tp'], c['tp'] + c['fn']),
                f1=ratio(2 * c['tp'], 2 * c['tp'] + c['fp'] + c['fn']))


def select(candidates, thresholds):
    for kind in PARTS:
        eligible = [c for c in candidates if c['kind'] == kind and c['score'] >= thresholds[kind]]
        if eligible:
            return max(eligible, key=lambda c: c['score'])
    return None


def measure(refs, rows, thresholds, *, include_tolerant=False):
    kinds = {k:k for k in ('bird', 'head', 'eye')} | {'eye_8px':'eye'}
    if include_tolerant:
        kinds.update(bird_tolerant='bird', head_tolerant='head')
    metrics = {k: Counter(tp=0, fp=0, fn=0, labelled_images=0, evaluated_images=0,
                          ignored_predictions=0) for k in kinds}
    totals = Counter(present=0, supported=0, outside_labelled_geometry=0, abstain_present=0,
                     present_no_support_geometry=0, explicit_empty=0, empty_selected=0, empty_abstain=0,
                     labelled_eye_frames=0, labelled_eye_hit_4px=0, labelled_eye_hit_8px=0,
                     labelled_eye_selected_miss_4px=0, eye_selected_unassessed=0)
    by_group = defaultdict(Counter)
    detail = []
    for key, gt in refs.items():
        items, candidates = gt['items'], rows[key]['candidates']
        present = gt['presence'] == 'present'
        expected = {k: [i for i in items if i['kind'] == k] for k in PARTS}
        stats = {}
        for name, c in metrics.items():
            kind = kinds[name]
            truth = expected[kind]
            predictions = [p for p in candidates if p['kind'] == kind]
            c['labelled_images'] += bool(truth)
            if not truth and present:
                c['ignored_predictions'] += len(predictions)
                stats[name] = None
                continue
            hits = maximum_matches(predictions, truth, kind, 8 if name == 'eye_8px' else 4,
                                   tolerant_boxes=name.endswith('_tolerant'))
            stats[name] = dict(tp=hits, fp=len(predictions) - hits, fn=len(truth) - hits)
            c.update(stats[name])
            c['evaluated_images'] += 1
        picked = select(candidates, thresholds)
        point = center(picked) if picked else None
        distance = min((math.dist(point, center(t)) for t in expected['eye']), default=None) if picked else None
        is_eye = picked is not None and picked['kind'] == 'eye'
        totals['labelled_eye_frames'] += bool(expected['eye'])
        if is_eye and expected['eye']:
            totals['labelled_eye_hit_4px'] += distance <= 4
            totals['labelled_eye_hit_8px'] += distance <= 8
            totals['labelled_eye_selected_miss_4px'] += distance > 4
        elif is_eye and present:
            totals['eye_selected_unassessed'] += 1
        if not present:
            totals['explicit_empty'] += 1
            result = 'empty_selected' if picked else 'empty_abstain'
        else:
            totals['present'] += 1
            if picked is None:
                result = 'abstain_present'
            elif (distance is not None and distance <= 4) or any(
                b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3]
                for kind in ('head', 'bird') for b in (i['box_xyxy'] for i in expected[kind])
            ):
                result = 'supported'
            else:
                result = 'outside_labelled_geometry' if items else 'present_no_support_geometry'
        totals[result] += 1
        g = by_group[gt['group']]
        g['images'] += 1
        g['present'] += present
        g['supported'] += result == 'supported'
        tolerant_stats = {k:stats.pop(k+'_tolerant') for k in ('bird','head')} if include_tolerant else None
        row_detail = dict(image_id=key, group=gt['group'], presence=gt['presence'], guidance=result,
                           selected_kind=picked['kind'] if picked else None, selected_point_xy=point,
                           nearest_labelled_eye_px=distance, detection=stats)
        if include_tolerant:
            row_detail['detection_box_tolerant'] = dict(tolerant_stats, eye=stats['eye'])
        detail.append(row_detail)
    groups = [dict(group=k, **dict(v), support_rate=ratio(v['supported'], v['present']))
              for k, v in sorted(by_group.items())]
    rates = [v['support_rate'] for v in groups if v['support_rate'] is not None]
    detection = {k: summarize_detection(metrics[k]) for k in ('bird','head','eye','eye_8px')}
    f1s = [detection[k]['f1'] for k in PARTS]
    report = dict(images=len(refs), detection=detection, strict_macro_f1=sum(f1s) / 3 if None not in f1s else None,
                guidance=dict(totals, thresholds=thresholds,
                              geometric_support_rate=ratio(totals['supported'], totals['present']),
                              group_macro_geometric_support_rate=ratio(sum(rates), len(rates)),
                              labelled_eye_hit_rate_4px=ratio(totals['labelled_eye_hit_4px'], totals['labelled_eye_frames']),
                              explicit_empty_selection_rate=ratio(totals['empty_selected'], totals['explicit_empty'])),
                groups=groups)
    if include_tolerant:
        tolerant = {k:summarize_detection(metrics[k+'_tolerant']) for k in ('bird','head')}
        tolerant['eye'] = detection['eye']
        f1s = [tolerant[k]['f1'] for k in PARTS]
        report.update(detection_box_tolerant=tolerant,
                      box_tolerant_macro_f1=sum(f1s) / 3 if None not in f1s else None)
    return report, detail


def classify_guidance_point(point, gt):
    """Classify a candidate center against reference parts using adaptive eye tolerance."""
    items = gt['items']
    birds = [i['box_xyxy'] for i in items if i['kind'] == 'bird']
    heads = [i['box_xyxy'] for i in items if i['kind'] == 'head']
    eyes = [center(i) for i in items if i['kind'] == 'eye']
    in_head = any(b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3] for b in heads)
    in_bird = any(b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3] for b in birds)
    hit_eye = False
    if eyes:
        nearest_eye = min(eyes, key=lambda e: math.dist(point, e))
        dist = math.dist(point, nearest_eye)
        radius = COMPOSITE_V3_PROTOCOL['eye_radius_fallback_px']
        if heads:
            enclosing = [b for b in heads if b[0] <= nearest_eye[0] <= b[2] and b[1] <= nearest_eye[1] <= b[3]]
            ref_head = (min(enclosing, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if enclosing
                        else min(heads, key=lambda b: math.dist(nearest_eye, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))))
            radius = max(COMPOSITE_V3_PROTOCOL['eye_radius_min_px'],
                         min(COMPOSITE_V3_PROTOCOL['eye_radius_max_px'],
                             COMPOSITE_V3_PROTOCOL['eye_radius_head_diag_ratio']
                             * math.hypot(ref_head[2] - ref_head[0], ref_head[3] - ref_head[1])))
        hit_eye = dist <= radius and (in_head or not heads)
    if hit_eye:
        return 'eye'
    if in_head:
        return 'head'
    if in_bird:
        return 'bird'
    return 'outside'


def _normalized_excess_confidence(score, threshold):
    if threshold >= 1.0:
        return 1.0
    return max(0.0, min(1.0, (score - threshold) / (1.0 - threshold)))


def _background_box_penalty(bg_weights):
    grace = COMPOSITE_V3_PROTOCOL['bg_box_grace_count']
    if len(bg_weights) <= grace:
        return 0.0
    ordered = sorted(bg_weights)
    penalized = ordered[grace:]
    base = COMPOSITE_V3_PROTOCOL['bg_box_base_penalty']
    slope = COMPOSITE_V3_PROTOCOL['bg_box_conf_penalty']
    return min(COMPOSITE_V3_PROTOCOL['bg_box_frame_cap'], sum(base + slope * w for w in penalized))


def score_composite_v3(refs, rows, thresholds=None):
    """Compute composite-af-v3: hierarchical AF guidance score minus confidence-weighted excess background-box penalty."""
    thr = FIRMWARE_THRESHOLDS if thresholds is None else thresholds
    p = COMPOSITE_V3_PROTOCOL
    sum_v2 = sum_v3 = pen_sum = 0.0
    present = explicit_empty = empty_selected = 0
    supported = eye_labelled = eye_hits = head_only = body_only = abstain = 0
    outside = pure_outside = correctable_outside = 0
    admitted_total = bg_total = bg_hi_080 = 0

    for key, gt in refs.items():
        cands = [c for c in rows[key]['candidates'] if c['score'] >= thr[c['kind']]]
        picked = select(cands, thr)
        if gt['presence'] != 'present':
            explicit_empty += 1
            if picked is not None:
                empty_selected += 1
                bg_w = [_normalized_excess_confidence(c['score'], thr[c['kind']]) for c in cands]
                iv2 = p['explicit_empty_selected']
                iv3 = max(p['frame_score_floor'], iv2 - _background_box_penalty(bg_w))
                sum_v2 += iv2
                sum_v3 += iv3
                pen_sum += iv2 - iv3
            continue

        present += 1
        admitted_total += len(cands)
        kinds = {i['kind'] for i in gt['items']}
        has_eye, has_head = 'eye' in kinds, 'head' in kinds
        if has_eye:
            eye_labelled += 1
        classes = [classify_guidance_point(center(c), gt) for c in cands]
        if picked is None:
            abstain += 1
            iv2 = p['abstain']
        else:
            cls_p = classify_guidance_point(center(picked), gt)
            if cls_p == 'outside':
                outside += 1
                if 'eye' in classes or 'head' in classes:
                    correctable_outside += 1
                    iv2 = p['correctable_outside_with_eye_or_head']
                elif 'bird' in classes:
                    correctable_outside += 1
                    iv2 = p['correctable_outside_with_body']
                else:
                    pure_outside += 1
                    iv2 = p['pure_outside']
            else:
                supported += 1
                if cls_p == 'eye':
                    eye_hits += 1
                    iv2 = p['eye_hit']
                elif cls_p == 'head':
                    head_only += 1
                    iv2 = p['head_when_eye_labelled'] if has_eye else p['eye_hit']
                else:
                    body_only += 1
                    iv2 = p['body_when_finer_labelled'] if (has_head or has_eye) else p['eye_hit']

        bg_w = []
        for c, cls_c in zip(cands, classes):
            if cls_c == 'outside':
                bg_w.append(_normalized_excess_confidence(c['score'], thr[c['kind']]))
                if c['score'] >= 0.80:
                    bg_hi_080 += 1
        bg_total += len(bg_w)
        iv3 = max(p['frame_score_floor'], iv2 - _background_box_penalty(bg_w))
        sum_v2 += iv2
        sum_v3 += iv3
        pen_sum += iv2 - iv3

    scale = p['scale']
    return dict(
        protocol=p['id'],
        thresholds={k: thr[k] for k in PARTS},
        present_frames=present,
        explicit_empty_frames=explicit_empty,
        explicit_empty_selected=empty_selected,
        score_v3=scale * sum_v3 / present if present else None,
        score_v2=scale * sum_v2 / present if present else None,
        background_box_penalty=-scale * pen_sum / present if present else None,
        support_rate=ratio(supported, present),
        eye_hit_rate_adaptive=ratio(eye_hits, eye_labelled),
        head_only_rate=ratio(head_only, present),
        body_only_rate=ratio(body_only, present),
        abstain_rate=ratio(abstain, present),
        outside_primary_count=outside,
        outside_primary_rate=ratio(outside, present),
        pure_outside_count=pure_outside,
        pure_outside_rate=ratio(pure_outside, present),
        correctable_outside_count=correctable_outside,
        correctable_outside_rate=ratio(correctable_outside, present),
        avg_admitted_boxes=ratio(admitted_total, present),
        avg_background_boxes=ratio(bg_total, present),
        high_conf_background_boxes_080=bg_hi_080,
    )


def adaptive_eye_radius(eye_pt, head_boxes):
    """Adaptive eye tolerance matching classify_guidance_point (2.5-6.0px, 0.15*head diag, 4px fallback)."""
    p = DETECTION_AP_V1_PROTOCOL
    if not head_boxes:
        return p['eye_radius_fallback_px']
    enclosing = [b for b in head_boxes if b[0] <= eye_pt[0] <= b[2] and b[1] <= eye_pt[1] <= b[3]]
    ref_head = (min(enclosing, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if enclosing
                else min(head_boxes, key=lambda b: math.dist(eye_pt, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))))
    diag = math.hypot(ref_head[2] - ref_head[0], ref_head[3] - ref_head[1])
    return max(p['eye_radius_min_px'], min(p['eye_radius_max_px'], p['eye_radius_head_diag_ratio'] * diag))


def coco_ap_101(cum_tps, total_gt):
    """Compute COCO 101-point interpolated AP in [0, 1] and the 101-point precision envelope."""
    if total_gt == 0:
        return None, []
    if not cum_tps:
        return 0.0, [0.0] * 101
    mpre = [tp / (i + 1) for i, tp in enumerate(cum_tps)]
    for i in range(len(mpre) - 2, -1, -1):
        if mpre[i] < mpre[i + 1]:
            mpre[i] = mpre[i + 1]
    cum_x100 = [tp * 100 for tp in cum_tps]
    pr_101 = []
    ap_sum = 0.0
    for k in range(101):
        idx = bisect.bisect_left(cum_x100, k * total_gt)
        val = mpre[idx] if idx < len(mpre) else 0.0
        pr_101.append(val)
        ap_sum += val
    return ap_sum / 101.0, pr_101


def _sample_pr_curve(scores, cum_tps, total_gt, op_index, max_points=200):
    n = len(cum_tps)
    if n == 0 or total_gt == 0:
        return []
    indices = {0, n - 1}
    if op_index is not None and 0 <= op_index < n:
        indices.add(op_index)
    if n <= max_points:
        indices.update(range(n))
    else:
        half = max(max_points // 2, 2)
        for k in range(half):
            indices.add(int(round(k * (n - 1) / (half - 1))))
        cum_x = [tp * 100 for tp in cum_tps]
        for k in range(101):
            idx = bisect.bisect_left(cum_x, k * total_gt)
            if idx < n:
                indices.add(idx)
    return [dict(recall=cum_tps[i] / total_gt, precision=cum_tps[i] / (i + 1), score=scores[i])
            for i in sorted(indices)]


def _operating_point_ap_stats(scores, cum_tps, total_gt, threshold):
    n_op = 0
    for s in scores:
        if s >= threshold:
            n_op += 1
        else:
            break
    tp_op = cum_tps[n_op - 1] if n_op > 0 else 0
    fp_op = n_op - tp_op
    fn_op = total_gt - tp_op
    stats = dict(threshold=threshold, predictions=n_op, tp=tp_op, fp=fp_op, fn=fn_op,
                 precision=ratio(tp_op, n_op), recall=ratio(tp_op, total_gt),
                 f1=ratio(2 * tp_op, 2 * tp_op + fp_op + fn_op))
    return stats, (n_op - 1) if n_op > 0 else None


def _evaluate_eye_ap_entry(refs, rows, image_ids, eye_threshold, *, include_pr_curve=True, max_curve_points=200):
    gt_eyes_by_img = {}
    total_eye_gt = 0
    for iid in image_ids:
        items = refs[iid]['items']
        heads = [i['box_xyxy'] for i in items if i['kind'] == 'head']
        eyes = []
        for i in items:
            if i['kind'] == 'eye':
                pt = center(i)
                eyes.append((pt, adaptive_eye_radius(pt, heads)))
        gt_eyes_by_img[iid] = eyes
        total_eye_gt += len(eyes)

    eye_preds = []
    for iid in image_ids:
        for orig_idx, c in enumerate(rows[iid]['candidates']):
            if c['kind'] == 'eye':
                eye_preds.append((float(c['score']), iid, orig_idx, center(c)))
    eye_preds.sort(key=lambda x: (-x[0], x[1], x[2]))
    eye_scores = [x[0] for x in eye_preds]

    matched_e = {iid: [False] * len(gt_eyes_by_img[iid]) for iid in image_ids}
    eye_cum_tps = []
    cum_tp = 0
    for _, iid, _, pt in eye_preds:
        gts = gt_eyes_by_img[iid]
        best_j, best_d = -1, float('inf')
        if gts:
            flags = matched_e[iid]
            for j, (gpt, rad) in enumerate(gts):
                if flags[j]:
                    continue
                d = math.dist(pt, gpt)
                if d <= rad and d < best_d:
                    best_d, best_j = d, j
        if best_j >= 0:
            matched_e[iid][best_j] = True
            cum_tp += 1
        eye_cum_tps.append(cum_tp)

    eye_ap, eye_pr_101 = coco_ap_101(eye_cum_tps, total_eye_gt)
    eye_op_stats, eye_op_idx = _operating_point_ap_stats(eye_scores, eye_cum_tps, total_eye_gt, float(eye_threshold))
    eye_entry = dict(gt_count=total_eye_gt, pred_count=len(eye_preds), ap=eye_ap,
                     max_recall=ratio(eye_cum_tps[-1], total_eye_gt) if eye_cum_tps else (0.0 if total_eye_gt else None),
                     operating_point=eye_op_stats)
    if include_pr_curve:
        eye_entry['pr_101'] = eye_pr_101
        eye_entry['pr_curve'] = _sample_pr_curve(eye_scores, eye_cum_tps, total_eye_gt, eye_op_idx, max_points=max_curve_points)
    return eye_entry


def score_eye_ap_v1(refs, rows, thresholds=None, *, include_pr_curve=True, max_curve_points=200):
    """Compute eye-ap-v1: COCO 101-point adaptive-radius point AP for bird eyes only (box-convention agnostic)."""
    thr = FIRMWARE_THRESHOLDS if thresholds is None else thresholds
    image_ids = sorted(refs)
    eye_entry = _evaluate_eye_ap_entry(refs, rows, image_ids, thr['eye'],
                                       include_pr_curve=include_pr_curve, max_curve_points=max_curve_points)
    return dict(
        protocol=EYE_AP_V1_PROTOCOL['id'],
        images=len(image_ids),
        present_images=sum(1 for iid in image_ids if refs[iid]['presence'] == 'present'),
        absent_images=sum(1 for iid in image_ids if refs[iid]['presence'] != 'present'),
        eye_threshold=float(thr['eye']),
        eye_ap=eye_entry['ap'],
        eye=eye_entry,
    )


def score_detection_ap_v1(refs, rows, thresholds=None, *, include_pr_curve=True, max_curve_points=200):
    """Compute detection-ap-v1: COCO 101-point AP50/AP50:95 for bird/head boxes, adaptive-radius point AP for eyes."""
    thr = FIRMWARE_THRESHOLDS if thresholds is None else thresholds
    image_ids = sorted(refs)
    per_class = {}

    for kind in ('bird', 'head'):
        gt_by_img = {iid: [i['box_xyxy'] for i in refs[iid]['items'] if i['kind'] == kind] for iid in image_ids}
        total_gt = sum(len(v) for v in gt_by_img.values())
        preds = []
        for iid in image_ids:
            for orig_idx, c in enumerate(rows[iid]['candidates']):
                if c['kind'] == kind:
                    preds.append((float(c['score']), iid, orig_idx, c['box_xyxy']))
        preds.sort(key=lambda x: (-x[0], x[1], x[2]))
        scores = [x[0] for x in preds]

        aps_by_iou = {}
        cum_tps_50 = []
        pr_101_50 = []
        for iou_thr in DETECTION_AP_IOU_THRESHOLDS:
            matched = {iid: [False] * len(gt_by_img[iid]) for iid in image_ids}
            cum_tps = []
            cum_tp = 0
            for _, iid, _, pbox in preds:
                gts = gt_by_img[iid]
                best_j, best_ov = -1, -1.0
                if gts:
                    flags = matched[iid]
                    for j, gbox in enumerate(gts):
                        if flags[j]:
                            continue
                        ov = iou(pbox, gbox)
                        if ov >= iou_thr and ov > best_ov:
                            best_ov, best_j = ov, j
                if best_j >= 0:
                    matched[iid][best_j] = True
                    cum_tp += 1
                cum_tps.append(cum_tp)
            ap_val, pr_101 = coco_ap_101(cum_tps, total_gt)
            aps_by_iou[f'{iou_thr:.2f}'] = ap_val
            if abs(iou_thr - 0.50) < 1e-9:
                cum_tps_50, pr_101_50 = cum_tps, pr_101

        ap50 = aps_by_iou['0.50']
        valid = [v for v in aps_by_iou.values() if v is not None]
        ap50_95 = sum(valid) / len(valid) if len(valid) == len(DETECTION_AP_IOU_THRESHOLDS) else None
        op_stats, op_idx = _operating_point_ap_stats(scores, cum_tps_50, total_gt, float(thr[kind]))
        entry = dict(gt_count=total_gt, pred_count=len(preds), ap50=ap50, ap50_95=ap50_95,
                     ap_by_iou=aps_by_iou,
                     max_recall_50=ratio(cum_tps_50[-1], total_gt) if cum_tps_50 else (0.0 if total_gt else None),
                     operating_point=op_stats)
        if include_pr_curve:
            entry['pr_101'] = pr_101_50
            entry['pr_curve'] = _sample_pr_curve(scores, cum_tps_50, total_gt, op_idx, max_points=max_curve_points)
        per_class[kind] = entry

    per_class['eye'] = _evaluate_eye_ap_entry(refs, rows, image_ids, thr['eye'],
                                              include_pr_curve=include_pr_curve, max_curve_points=max_curve_points)

    comps = [per_class['bird']['ap50'], per_class['head']['ap50'], per_class['eye']['ap']]
    m_ap = sum(comps) / 3.0 if all(v is not None for v in comps) else None
    return dict(
        protocol=DETECTION_AP_V1_PROTOCOL['id'],
        images=len(image_ids),
        present_images=sum(1 for iid in image_ids if refs[iid]['presence'] == 'present'),
        absent_images=sum(1 for iid in image_ids if refs[iid]['presence'] != 'present'),
        thresholds={k: float(thr[k]) for k in ('bird', 'head', 'eye')},
        mAP=m_ap,
        bird=per_class['bird'],
        head=per_class['head'],
        eye=per_class['eye'],
    )


def comparison(firmware, other):
    old, new = (indexed(rows) for rows in (firmware, other))
    gain, loss = [], []
    for key in old:
        a, b = old[key]['guidance'] == 'supported', new[key]['guidance'] == 'supported'
        if not a and b:
            gain.append(key)
        elif a and not b:
            loss.append(key)
    return dict(geometry_gain=len(gain), geometry_loss=len(loss), net=len(gain) - len(loss),
                gained_ids=gain, lost_ids=loss)


def prepare_inputs(manifest, archive_dir, target):
    if target.exists():
        raise ValueError(f'Use a new output directory: {target}')
    with ExitStack() as stack:
        zips = {}
        for a in manifest['archives']:
            p = archive_dir / a['file']
            if p.stat().st_size != a['bytes'] or sha_file(p) != a['sha256']:
                raise ValueError(f'Archive checksum mismatch: {a["file"]}')
            zips[a['file']] = stack.enter_context(ZipFile(p))
        # Look up exact known members, never extract arbitrary archive paths.
        pngs = {}
        for r in manifest['images']:
            raw = zips[r['archive']].read(r['png'])
            if hashlib.sha256(raw).hexdigest() != r['png_sha256']:
                raise ValueError(f'PNG checksum mismatch: {r["image_id"]}')
            pngs[r['png']] = raw
        (target / 'input-png').mkdir(parents=True, exist_ok=False)
        for name, raw in pngs.items():
            with (target / name).open('xb') as stream:
                stream.write(raw)
    return verify_inputs(manifest, target)


def verify_inputs(manifest, directory):
    for r in manifest['images']:
        if sha_file(directory / r['png']) != r['png_sha256']:
            raise ValueError(f'PNG checksum mismatch: {r["image_id"]}')
    return dict(split=manifest['split'], verified_pngs=len(manifest['images']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('manifest', 'prepare-inputs', 'verify-inputs', 'export-firmware', 'score'))
    p.add_argument('--split', choices=('benchmark500', 'train', 'val', 'test'), default='benchmark500')
    p.add_argument('--archives', type=Path, help='Directory with existing GitHub Release ZIPs')
    p.add_argument('--inputs', type=Path, help='Directory containing input-png/')
    p.add_argument('--predictions', type=Path, help='New model JSONL; omitted to score Nikon firmware baseline')
    p.add_argument('--output', type=Path, help='New output file; omitted to print to stdout')
    p.add_argument('--metric-protocol', choices=('box-tolerant-v1', 'strict-v1', 'eye-ap-v1', 'detection-ap-v1'), default='box-tolerant-v1',
                   help='Default adds box-tolerant F1; eye-ap-v1 adds box-agnostic Eye AP/PR; detection-ap-v1 adds 3-class AP/PR; strict-v1 replays legacy reports')
    p.add_argument('--details', action='store_true', help='Include per-image assignments and guidance')
    for kind, threshold in FIRMWARE_THRESHOLDS.items():
        p.add_argument(f'--{kind}-threshold', type=float, default=threshold, help='Guidance only; choose on val')
    a = p.parse_args()
    try:
        manifest, refs, baseline = load_data(a.split)
        if a.action == 'export-firmware':
            validate_predictions(baseline, manifest)
            rows = ''.join(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n' for row in baseline.values())
            if a.output:
                with a.output.open('x', encoding='utf-8', newline='\n') as stream:
                    stream.write(rows)
            else:
                print(rows, end='')
            return
        if a.action == 'manifest':
            report = manifest
        elif a.action in ('prepare-inputs', 'verify-inputs'):
            if not a.inputs or (a.action == 'prepare-inputs' and not a.archives):
                p.error('Specify --inputs and, for prepare-inputs, --archives')
            report = prepare_inputs(manifest, a.archives, a.inputs) if a.action == 'prepare-inputs' else verify_inputs(manifest, a.inputs)
        else:
            thresholds = {k: getattr(a, f'{k}_threshold') for k in PARTS}
            if any(not 0 <= v <= 1 for v in thresholds.values()):
                p.error('Guidance thresholds must be finite and in [0,1]')
            if not a.predictions and thresholds != FIRMWARE_THRESHOLDS:
                p.error('Firmware baseline thresholds are locked')
            verified = verify_inputs(manifest, a.inputs) if a.inputs else None
            validate_predictions(baseline, manifest)
            tolerant = a.metric_protocol in ('box-tolerant-v1', 'eye-ap-v1')
            include_eye_ap = a.metric_protocol == 'eye-ap-v1'
            include_ap = a.metric_protocol == 'detection-ap-v1'
            factory, factory_detail = measure(refs, baseline, FIRMWARE_THRESHOLDS, include_tolerant=tolerant)
            if include_eye_ap:
                factory['eye_ap_v1'] = score_eye_ap_v1(refs, baseline, FIRMWARE_THRESHOLDS)
            if include_ap:
                factory['detection_ap_v1'] = score_detection_ap_v1(refs, baseline, FIRMWARE_THRESHOLDS)
            report = dict(benchmark=manifest['benchmark'], split=a.split,
                          firmware=dict(model='Nikon Z8 C3.11 resource744', body_sha256=FIRMWARE_BODY,
                                        provenance='archived original model + original firmware IPU postprocess on frozen inputs; not in-camera AF',
                                        **factory), verified_inputs=verified)
            if a.metric_protocol == 'box-tolerant-v1':
                report['metric_protocol'] = dict(id=a.metric_protocol, primary='box_tolerant_macro_f1',
                                                 strict_box_iou=STRICT_BOX_IOU, tolerant_box_iou=TOLERANT_BOX_IOU,
                                                 extra_match_requires_prediction_center_in_reference=True,
                                                 eye_distance_px=4)
            elif include_eye_ap:
                report['metric_protocol'] = EYE_AP_V1_PROTOCOL
            elif include_ap:
                report['metric_protocol'] = DETECTION_AP_V1_PROTOCOL
            if 'cohort_sha256' in manifest:
                report['cohort_sha256'] = manifest['cohort_sha256']
                report['branch_false_locks'] = dict(rate=None, status='not_annotated',
                                                   reason='First-round labels do not identify foreground branch surfaces')
            if a.details:
                report['firmware']['per_image'] = factory_detail
            if a.predictions:
                predicted = jsonl(a.predictions)
                validate_predictions(predicted, manifest)
                result, detail = measure(refs, predicted, thresholds, include_tolerant=tolerant)
                if include_eye_ap:
                    result['eye_ap_v1'] = score_eye_ap_v1(refs, predicted, thresholds)
                if include_ap:
                    result['detection_ap_v1'] = score_detection_ap_v1(refs, predicted, thresholds)
                report['candidate'] = dict(predictions_sha256=sha_file(a.predictions), **result)
                report['paired_guidance_vs_firmware'] = comparison(factory_detail, detail)
                if a.details:
                    report['candidate']['per_image'] = detail
        serialized = json.dumps(report, indent=2, allow_nan=False) + '\n'
        if a.output:
            with a.output.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(serialized)
        else:
            print(serialized, end='')
    except (ValueError, OSError, KeyError) as exc:
        p.exit(2, f'Benchmark error: {exc}\n')


if __name__ == '__main__':
    main()
