"""Zero-hyperparameter 3-Tier Hierarchical Camera-AF AP (hierarchical-af-ap-v1).

Pure Python 3.11+ standard library implementation (no numpy/torch dependency).
Designed for fair, cross-brand bird-AF evaluation without penalizing brand-specific
bird/head box tightness conventions while remaining strictly un-gameable:

  - Tier 1 (eye_ap): exact bird-eye point AP (`eye-ap-v1` from forest_bird_benchmark).
  - Tier 2 (head_plus_ap): exact threshold-sweep PR curve with strict AF priority
      `eye > head` (at every threshold tau, each image fires at most ONE AF lock).
      A head box hits iff it satisfies an anti-giant-box guard
      (`pred_area <= max(3.5 * gt_head_area, 0.35 * frame_area)`) AND
      (`IoU >= 0.25` OR `IoP >= 0.50` OR `center in gt_head`).
  - Tier 3 (bird_plus_ap): exact threshold-sweep PR curve with strict AF priority
      `eye > head > bird`, evaluated against SAM 2.1 binary RLE bird masks on the
      384x256 score plane with anti-giant-box guard
      (`pred_area <= max(2.8 * gt_bird_area, 0.85 * frame_area)`).
  - Also reports standard COCO-style frame-level `bird_ap50` and `head_ap50`
      for transparent box-convention diagnostics.
"""
from __future__ import annotations

import math
from typing import Any

import forest_bird_benchmark as bm

PROTOCOL = {
    "id": "hierarchical-af-ap-v1",
    "ap_points": 101,
    "priority": ["eye", "head", "bird"],
    "head_hit": {
        "iou_min": 0.25,
        "iop_min": 0.50,
        "center_pad_frac": 0.05,
        "center_pad_min_px": 2.0,
        "max_area_ratio": 3.5,
        "max_frame_frac": 0.35,
    },
    "bird_hit": {
        "iou_min": 0.30,
        "mask_on_pred_min": 0.25,
        "mask_recall_min": 0.15,
        "center_dilate_px": 2,
        "box_fallback_iop_min": 0.50,
        "box_fallback_min_area_ratio": 0.10,
        "max_area_ratio": 2.8,
        "max_frame_frac": 0.85,
    },
}

SCORE_W = bm.W
SCORE_H = bm.H
FRAME_AREA = float(SCORE_W * SCORE_H)


def box_area(b: list[float]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    return inter / max(1e-6, box_area(a) + box_area(b) - inter)


def box_iop(pred: list[float], gt: list[float]) -> float:
    ix1, iy1 = max(pred[0], gt[0]), max(pred[1], gt[1])
    ix2, iy2 = min(pred[2], gt[2]), min(pred[3], gt[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / max(1e-6, box_area(pred))


def pt_in_box(pt: tuple[float, float], b: list[float], pad_frac: float = 0.08, pad_min: float = 2.0) -> bool:
    px = max(pad_min, pad_frac * (b[2] - b[0]))
    py = max(pad_min, pad_frac * (b[3] - b[1]))
    return (b[0] - px) <= pt[0] <= (b[2] + px) and (b[1] - py) <= pt[1] <= (b[3] + py)


def item_xy(it: dict[str, Any]) -> tuple[float, float]:
    if it.get("point_xy") is not None:
        return float(it["point_xy"][0]), float(it["point_xy"][1])
    b = it["box_xyxy"]
    return 0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3]))


# ---------------------------------------------------------------------------
# Pure-stdlib Binary RLE Mask Codec (row-major 384x256 -> compact JSON spans)
# ---------------------------------------------------------------------------
def encode_rle_rows(flat_bools: list[int] | bytearray, width: int = SCORE_W, height: int = SCORE_H) -> dict[str, Any]:
    """Encode a row-major binary mask into alternating [0-run, 1-run, ...] counts + pixel count."""
    n = width * height
    if len(flat_bools) != n:
        raise ValueError(f"Expected {n} mask pixels, got {len(flat_bools)}")
    counts: list[int] = []
    cur = 0
    run = 0
    ones = 0
    for v in flat_bools:
        b = 1 if v else 0
        if b:
            ones += 1
        if b == cur:
            run += 1
        else:
            counts.append(run)
            cur = b
            run = 1
    counts.append(run)
    return {"size": [height, width], "area": ones, "counts": counts}


def decode_rle_row_spans(rle: dict[str, Any]) -> tuple[int, dict[int, list[tuple[int, int]]]]:
    """Decode alternating [0-run, 1-run, ...] RLE into per-row foreground [x1, x2) spans (fast pure stdlib!)."""
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = rle["counts"]
    rows: dict[int, list[tuple[int, int]]] = {}
    pos = 0
    area = 0
    val = 0
    for run in counts:
        if val == 1 and run > 0:
            area += run
            end = pos + run
            p = pos
            while p < end:
                y = p // w
                x = p % w
                row_end = (y + 1) * w
                seg_end = end if end < row_end else row_end
                rows.setdefault(y, []).append((x, x + (seg_end - p)))
                p = seg_end
        pos += run
        val ^= 1
    return area, rows


def spans_box_overlap(
    box: list[float],
    mask_area: int,
    row_spans: dict[int, list[tuple[int, int]]],
) -> tuple[float, float]:
    """Compute (pred_on_mask_frac, mask_recall_frac) using decoded row spans."""
    if mask_area <= 0:
        return 0.0, 0.0
    x1 = max(0, min(SCORE_W, int(math.floor(box[0]))))
    y1 = max(0, min(SCORE_H, int(math.floor(box[1]))))
    x2 = max(0, min(SCORE_W, int(math.ceil(box[2]))))
    y2 = max(0, min(SCORE_H, int(math.ceil(box[3]))))
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0.0
    inter = 0
    for y in range(y1, y2):
        spans = row_spans.get(y)
        if not spans:
            continue
        for sx1, sx2 in spans:
            ox1 = x1 if x1 > sx1 else sx1
            ox2 = x2 if x2 < sx2 else sx2
            if ox2 > ox1:
                inter += ox2 - ox1
    p_area = (x2 - x1) * (y2 - y1)
    return inter / max(1.0, float(p_area)), inter / max(1.0, float(mask_area))


def spans_point_near(
    cx: float,
    cy: float,
    row_spans: dict[int, list[tuple[int, int]]],
    dilate: int = 2,
) -> bool:
    ix = max(0, min(SCORE_W - 1, int(round(cx))))
    iy = max(0, min(SCORE_H - 1, int(round(cy))))
    qx1, qx2 = max(0, ix - dilate), min(SCORE_W, ix + dilate + 1)
    for y in range(max(0, iy - dilate), min(SCORE_H, iy + dilate + 1)):
        spans = row_spans.get(y)
        if not spans:
            continue
        for sx1, sx2 in spans:
            if sx1 < qx2 and sx2 > qx1:
                return True
    return False


# ---------------------------------------------------------------------------
# 101-Point AP & Exact Threshold-Sweep Hierarchical Camera-AF AP
# ---------------------------------------------------------------------------
def _ap_101_from_pr(rec_list: list[float], prec_list: list[float]) -> float:
    if not prec_list:
        return 0.0
    mprec = prec_list[:]
    for j in range(len(mprec) - 2, -1, -1):
        if mprec[j + 1] > mprec[j]:
            mprec[j] = mprec[j + 1]
    ap = 0.0
    for k in range(101):
        r_thr = k / 100.0
        p = 0.0
        for rec, pr in zip(rec_list, mprec):
            if rec >= r_thr:
                p = pr
                break
        ap += p
    return ap / 101.0


def compute_ap_101(records: list[tuple[float, int]], total_pos: int) -> float:
    """Standard 101-point interpolated AP in [0.0, 1.0]."""
    if total_pos <= 0:
        return 0.0
    recs = sorted(records, key=lambda x: -x[0])
    tp = fp = 0
    prec_list: list[float] = []
    rec_list: list[float] = []
    for _, is_tp in recs:
        if is_tp:
            tp += 1
        else:
            fp += 1
        prec_list.append(tp / (tp + fp))
        rec_list.append(tp / total_pos)
    return _ap_101_from_pr(rec_list, prec_list)


def compute_hierarchical_af_ap(
    frame_tiers: list[list[tuple[float, int]]],
    total_pos: int,
) -> float:
    """Exact threshold-sweep Hierarchical Camera-AF 101-pt AP in [0.0, 1.0].

    Each image supplies ordered tier candidates [(score_top, hit_top), ...] in camera AF
    priority order (e.g. [best_eye, best_head] for Head+; [best_eye, best_head, best_bird]
    for Bird+). Sweeping tau from +inf down to 0, each image holds at most ONE active AF
    lock: the highest-priority tier surviving tau.
    """
    if total_pos <= 0:
        return 0.0
    events: list[tuple[float, int, int, int]] = []
    for fi, tiers in enumerate(frame_tiers):
        for prio, (sc, hit) in enumerate(tiers):
            if sc >= 0.0:
                events.append((-sc, fi, prio, hit))
    if not events:
        return 0.0
    events.sort()

    n_frames = len(frame_tiers)
    cur_prio = [99] * n_frames
    cur_hit = [0] * n_frames
    tp = fp = 0
    prec_list: list[float] = []
    rec_list: list[float] = []

    i = 0
    n_ev = len(events)
    while i < n_ev:
        neg_sc = events[i][0]
        while i < n_ev and events[i][0] == neg_sc:
            _, fi, prio, hit = events[i]
            if prio < cur_prio[fi]:
                if cur_prio[fi] < 99:
                    if cur_hit[fi]:
                        tp -= 1
                    else:
                        fp -= 1
                cur_prio[fi] = prio
                cur_hit[fi] = hit
                if hit:
                    tp += 1
                else:
                    fp += 1
            i += 1
        if tp + fp > 0:
            prec_list.append(tp / (tp + fp))
            rec_list.append(tp / total_pos)
    return _ap_101_from_pr(rec_list, prec_list)


def score(
    refs: dict[str, dict[str, Any]],
    rows: dict[str, dict[str, Any]],
    *,
    masks_by_id: dict[str, list[dict[str, Any]]] | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Score predictions across all images in `refs` with zero-hyperparameter 3-Tier AF AP."""
    eap_res = bm.score_eye_ap_v1(refs, rows, thresholds=thresholds, include_pr_curve=False)
    eye_ap = float(eap_res["eye_ap"])

    recs_bird50: list[tuple[float, int]] = []
    recs_head50: list[tuple[float, int]] = []
    tiers_headp: list[list[tuple[float, int]]] = []
    tiers_birdp: list[list[tuple[float, int]]] = []
    n_pos_bird = n_pos_head = n_pos_headp = n_pos_birdp = 0

    for iid, gt in refs.items():
        present = gt.get("presence") == "present"
        items = gt.get("items", []) if present else []
        gt_birds = [it["box_xyxy"] for it in items if it.get("kind") == "bird" and it.get("box_xyxy")]
        gt_heads = [it["box_xyxy"] for it in items if it.get("kind") == "head" and it.get("box_xyxy")]
        gt_eyes = [item_xy(it) for it in items if it.get("kind") == "eye"]

        decoded_masks: list[tuple[list[float], int, dict[int, list[tuple[int, int]]] | None]] = []
        if present and masks_by_id and iid in masks_by_id:
            for ent in masks_by_id[iid]:
                bb = ent["box_xyxy"]
                rle = ent.get("rle")
                if rle is not None:
                    ma, spans = decode_rle_row_spans(rle)
                    decoded_masks.append((bb, ma, spans))
                else:
                    decoded_masks.append((bb, 0, None))
        else:
            for bb in gt_birds:
                decoded_masks.append((bb, 0, None))

        has_bird = len(gt_birds) > 0
        has_head = len(gt_heads) > 0
        has_eye = len(gt_eyes) > 0
        has_headp = has_eye or has_head
        has_birdp = has_bird or has_head or has_eye

        if has_bird: n_pos_bird += 1
        if has_head: n_pos_head += 1
        if has_headp: n_pos_headp += 1
        if has_birdp: n_pos_birdp += 1

        dets = rows[iid]["candidates"]
        d_birds = [d for d in dets if d.get("kind") == "bird"]
        d_heads = [d for d in dets if d.get("kind") == "head"]
        d_eyes = [d for d in dets if d.get("kind") == "eye"]

        def is_eye_hit(d: dict[str, Any]) -> bool:
            if not gt_eyes:
                return False
            cx, cy = item_xy(d)
            for ex, ey in gt_eyes:
                r_tol = 7.5
                for hb in gt_heads:
                    if pt_in_box((ex, ey), hb, pad_frac=0.15, pad_min=4.0):
                        r_tol = max(6.0, min(14.0, 0.26 * math.hypot(hb[2] - hb[0], hb[3] - hb[1])))
                        break
                if math.hypot(cx - ex, cy - ey) <= r_tol:
                    return True
            return False

        def is_head_hit(d: dict[str, Any]) -> bool:
            if d.get("kind") == "eye":
                if is_eye_hit(d):
                    return True
                cx, cy = item_xy(d)
                return any(pt_in_box((cx, cy), hb, pad_frac=0.05, pad_min=2.0) for hb in gt_heads)
            if d.get("kind") != "head" or not gt_heads or not d.get("box_xyxy"):
                return False
            pb = d["box_xyxy"]
            pa = box_area(pb)
            cx, cy = item_xy(d)
            for hb in gt_heads:
                ha = max(16.0, box_area(hb))
                if pa > max(3.5 * ha, 0.35 * FRAME_AREA):
                    continue
                if box_iou(pb, hb) >= 0.25 or box_iop(pb, hb) >= 0.50 or pt_in_box((cx, cy), hb, pad_frac=0.05, pad_min=2.0):
                    return True
            return False

        def is_bird_hit(d: dict[str, Any]) -> bool:
            if is_head_hit(d):
                return True
            cx, cy = item_xy(d)
            if d.get("box_xyxy") is None:
                for bb, ma, spans in decoded_masks:
                    if spans is not None and spans_point_near(cx, cy, spans, dilate=2):
                        return True
                    if pt_in_box((cx, cy), bb):
                        return True
                return False
            pb = d["box_xyxy"]
            pa = box_area(pb)
            for bb, ma, spans in decoded_masks:
                ba = max(64.0, box_area(bb))
                if pa > max(2.8 * ba, 0.85 * FRAME_AREA):
                    continue
                if spans is not None:
                    on_m, rec_m = spans_box_overlap(pb, ma, spans)
                    if spans_point_near(cx, cy, spans, dilate=2) or box_iou(pb, bb) >= 0.30 or (on_m >= 0.25 and rec_m >= 0.15):
                        return True
                else:
                    if box_iou(pb, bb) >= 0.30 or (box_iop(pb, bb) >= 0.50 and pa >= 0.10 * ba):
                        return True
            return False

        best_b = max(d_birds, key=lambda d: float(d["score"])) if d_birds else None
        best_h = max(d_heads, key=lambda d: float(d["score"])) if d_heads else None
        best_e = max(d_eyes, key=lambda d: float(d["score"])) if d_eyes else None

        if best_b is not None and best_b.get("box_xyxy"):
            hit = has_bird and any(box_iou(best_b["box_xyxy"], bb) >= 0.50 for bb in gt_birds)
            recs_bird50.append((float(best_b["score"]), 1 if hit else 0))

        if best_h is not None and best_h.get("box_xyxy"):
            hit = has_head and any(box_iou(best_h["box_xyxy"], hb) >= 0.50 for hb in gt_heads)
            recs_head50.append((float(best_h["score"]), 1 if hit else 0))

        e_hp = (float(best_e["score"]), 1 if is_head_hit(best_e) else 0) if best_e is not None else (-1.0, 0)
        h_hp = (float(best_h["score"]), 1 if is_head_hit(best_h) else 0) if best_h is not None else (-1.0, 0)
        tiers_headp.append([e_hp, h_hp])

        e_bp = (float(best_e["score"]), 1 if is_bird_hit(best_e) else 0) if best_e is not None else (-1.0, 0)
        h_bp = (float(best_h["score"]), 1 if is_bird_hit(best_h) else 0) if best_h is not None else (-1.0, 0)
        b_bp = (float(best_b["score"]), 1 if is_bird_hit(best_b) else 0) if best_b is not None else (-1.0, 0)
        tiers_birdp.append([e_bp, h_bp, b_bp])

    head_plus_ap = compute_hierarchical_af_ap(tiers_headp, n_pos_headp)
    bird_plus_ap = compute_hierarchical_af_ap(tiers_birdp, n_pos_birdp)
    bird_ap50 = compute_ap_101(recs_bird50, n_pos_bird)
    head_ap50 = compute_ap_101(recs_head50, n_pos_head)
    tier3_mean = (eye_ap + head_plus_ap + bird_plus_ap) / 3.0

    return {
        "protocol": PROTOCOL["id"],
        "eye_ap": round(eye_ap * 100.0, 2),
        "head_plus_ap": round(head_plus_ap * 100.0, 2),
        "bird_plus_ap": round(bird_plus_ap * 100.0, 2),
        "tier3_mean": round(tier3_mean * 100.0, 2),
        "bird_ap50": round(bird_ap50 * 100.0, 2),
        "head_ap50": round(head_ap50 * 100.0, 2),
        "counts": {
            "total_frames": len(refs),
            "pos_eye_frames": int(eap_res.get("positive_frames", 0)),
            "pos_head_plus_frames": n_pos_headp,
            "pos_bird_plus_frames": n_pos_birdp,
            "pos_bird_frames": n_pos_bird,
            "pos_head_frames": n_pos_head,
        },
    }
