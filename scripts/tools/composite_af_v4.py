"""Composite AF v4. The frozen v3 implementation and historical scores stay separate."""
from collections import Counter
import math

import forest_bird_benchmark as bm


PROTOCOL = dict(
    bm.COMPOSITE_V3_PROTOCOL, id='composite-af-v4',
    correctable_outside_with_eye_or_head=-.30, correctable_outside_with_body=-.30,
    pure_outside=-.80, explicit_empty_selected=dict(bird=-.70, head=-.85, eye=-1.00),
    frame_score_floor=-1.25, duplicate_iou=.50, duplicate_eye_px=4.,
    background_unit='spatial-target', grouping='body-head-eye-v1',
)


def background_weights(candidates, thresholds):
    """Consolidate spatial proxies, not all boxes connected by a chain of overlaps."""
    groups = []
    def weight(c):
        return bm._normalized_excess_confidence(c['score'], thresholds[c['kind']])

    def matches(c, g):
        kind = c['kind']
        if kind in g:
            if kind == 'eye':
                return math.dist(bm.center(c), bm.center(g[kind])) <= PROTOCOL['duplicate_eye_px']
            return bm.iou(c['box_xyxy'], g[kind]['box_xyxy']) >= PROTOCOL['duplicate_iou']
        # Attach to a containing head first, otherwise to a body.
        parent = g.get('head', g.get('bird'))
        if not parent:
            return False
        x, y = bm.center(c)
        l, t, r, b = parent['box_xyxy']
        return l <= x <= r and t <= y <= b

    for kind in ('bird', 'head', 'eye'):
        ordered = sorted((c for c in candidates if c['kind'] == kind),
                         key=lambda c: (-c['score'], *bm.center(c), *c.get('box_xyxy', [])))
        for c in ordered:
            matching = [g for g in groups if matches(c, g)]
            if not matching:
                groups.append({kind: c, 'weight': weight(c)})
                continue
            def priority(g):
                parent = g.get(kind) or g.get('head') or g['bird']
                return bm.PARTS.index(parent['kind']), math.dist(bm.center(parent), bm.center(c))
            group = min(matching, key=priority)
            group.setdefault(kind, c)
            group['weight'] = max(group['weight'], weight(c))
    return [g['weight'] for g in groups]


def frame(gt, candidates, thresholds):
    p = PROTOCOL
    cs = [c for c in candidates if c['score'] >= thresholds[c['kind']]]
    picked = bm.select(cs, thresholds)
    if picked is None:
        return 0., 'abstain' if gt['presence'] == 'present' else 'quiet', 0.
    if gt['presence'] != 'present':
        outcome = 'false_' + picked['kind']
        base = p['explicit_empty_selected'][picked['kind']]
        background = cs
    else:
        labels = {c['kind'] for c in gt['items']}
        classes = [bm.classify_guidance_point(bm.center(c), gt) for c in cs]
        background = [c for c, k in zip(cs, classes) if k == 'outside']
        outcome = classes[cs.index(picked)]
        if outcome == 'outside':
            if len(background) == len(cs):
                outcome, base = 'pure_outside', p['pure_outside']
            else:
                outcome = 'correctable_outside'
                base = (p['correctable_outside_with_body'] if set(classes) <= {'bird', 'outside'}
                        else p['correctable_outside_with_eye_or_head'])
        elif outcome == 'bird' and labels & {'eye', 'head'}:
            base = p['body_when_finer_labelled']
        elif outcome == 'head' and 'eye' in labels:
            base = p['head_when_eye_labelled']
        else:
            base = p['eye_hit']
    extra = bm._background_box_penalty(background_weights(background, thresholds)) if len(background) > 1 else 0.
    value = max(p['frame_score_floor'], base - extra)
    return value, outcome, base - value


def score(refs, rows, thresholds=None):
    thresholds = thresholds or bm.FIRMWARE_THRESHOLDS
    counts = Counter()
    present = 0
    total = extra = 0.
    for key, gt in refs.items():
        value, outcome, penalty = frame(gt, rows[key]['candidates'], thresholds)
        present += gt['presence'] == 'present'
        total += value
        extra += penalty
        counts[outcome] += 1
    return dict(protocol=PROTOCOL['id'], thresholds=thresholds, present_frames=present,
                explicit_empty_frames=len(refs)-present,
                explicit_empty_selected=sum(counts['false_' + k] for k in bm.PARTS),
                outcomes=dict(counts), score_v4=100 * total / present if present else None,
                extra_penalty=100 * extra / present if present else None)
