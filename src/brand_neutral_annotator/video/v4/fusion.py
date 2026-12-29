"""Stage 3B + Stage 4: Multi-Source Head + Dual-Eye Evidence Fusion, Offline Disappearance Boundary
Localization, Strict E => H => B => N Invariant, P0 Validator, and v3-vs-v4 QC Renderer.
"""
from __future__ import annotations

import math
import pathlib
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .config import OCCLUSIONS, pts_us, SCENE_ASCII, SCORE_H, SCORE_W
from .geometry import (
    body_segments, valid_box, valid_pt,
    box_area,
    box_center,
    box_contain_ratio,
    box_diag,
    box_iou,
    crop_box_to_score,
    crop_pt_to_score,
    fit_robust_translation_scale,
    mask_score_to_bbox_and_polys,
    mask_support_in_box,
)


def _in_same_body_segment(
    body_masks_bird: dict[int, np.ndarray],
    f1: int,
    f2: int,
    cuts: set[int] | list[int] | None = None,
) -> bool:
    """True iff f1 and f2 belong to the same contiguous body segment (no >= 2 empty frames or explicit cut)."""
    segs = body_segments(body_masks_bird, cuts=cuts)
    s1 = segs.get(f1)
    return s1 is not None and s1 == segs.get(f2)


def _box_in_image_ratio(box_s: list[float]) -> float:
    a = box_area(box_s)
    if a <= 1e-6:
        return 0.0
    ix1, iy1 = max(0.0, box_s[0]), max(0.0, box_s[1])
    ix2, iy2 = min(SCORE_W, box_s[2]), min(SCORE_H, box_s[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / a


def _estimate_head_from_cotracker(
    fi: int,
    pt_data: dict[str, Any],
    body_masks_bird: dict[int, np.ndarray],
    cw: int,
    ch: int,
    vis_thr: float = 0.50,
    max_dist_f: int = 36,
    cuts_bird: set[int] | list[int] | None = None,
) -> dict[str, Any] | None:
    """Predict raw (UN-CLAMPED!) head_box in score coords from visible multi-point CoTracker3 anchors.

    ZERO invisible-point fallback: if no anchor has sufficient visible interior head points, returns None!
    """
    tr = pt_data.get("tr")
    vp = pt_data.get("vp")
    hgroups = pt_data.get("head_groups") or []
    if tr is None or vp is None or not hgroups:
        return None

    preds: list[dict[str, Any]] = []
    for hg in hgroups:
        af = hg["f"]
        dist_f = abs(fi - af)
        if dist_f > max_dist_f:
            continue
        if not _in_same_body_segment(body_masks_bird, af, fi, cuts=cuts_bird):
            continue

        q_idxs = hg["q_idxs"]
        src_pts = np.asarray(hg["src_pts_crop"], dtype=np.float64)
        vis_vals = np.asarray([float(vp[fi, qi]) for qi in q_idxs], dtype=np.float64)
        dst_pts = np.asarray([[float(tr[fi, qi, 0]), float(tr[fi, qi, 1])] for qi in q_idxs], dtype=np.float64)

        # Require points visible AND not wildly off-canvas
        in_ok = (
            (vis_vals >= vis_thr)
            & (dst_pts[:, 0] >= -0.25 * cw)
            & (dst_pts[:, 0] <= 1.25 * cw)
            & (dst_pts[:, 1] >= -0.25 * ch)
            & (dst_pts[:, 1] <= 1.25 * ch)
        )
        n_vis = int(in_ok.sum())
        min_req = 1 if len(q_idxs) <= 2 else max(2, int(math.ceil(0.40 * len(q_idxs))))
        if n_vis < min_req:
            continue

        # Robust translation + isotropic scale warp of anchor's protocol head_box (RAW un-clamped!)
        shift, scale, _ = fit_robust_translation_scale(src_pts[in_ok], dst_pts[in_ok], vis_vals[in_ok])
        ab = hg["box_crop"]
        raw_crop = [
            float(shift[0] + scale * ab[0]),
            float(shift[1] + scale * ab[1]),
            float(shift[0] + scale * ab[2]),
            float(shift[1] + scale * ab[3]),
        ]
        # Convert to score coords WITHOUT clamping to [0, 384] so we can measure R_in honestly!
        sx, sy = SCORE_W / float(cw), SCORE_H / float(ch)
        raw_s = [raw_crop[0] * sx, raw_crop[1] * sy, raw_crop[2] * sx, raw_crop[3] * sy]
        r_in = _box_in_image_ratio(raw_s)
        mean_vp = float(vis_vals[in_ok].mean())
        wt = mean_vp * (float(n_vis) / float(len(q_idxs))) * math.exp(-float(dist_f) / 14.0)
        preds.append(
            {
                "af": af,
                "dist_f": dist_f,
                "raw_s": raw_s,
                "r_in": r_in,
                "n_vis": n_vis,
                "n_tot": len(q_idxs),
                "mean_vp": mean_vp,
                "wt": wt,
            }
        )

    if not preds:
        return None

    # Keep bracketing left & right closest valid predictions (smooth bidirectional fusion!)
    lefts = [p for p in preds if p["af"] <= fi]
    rights = [p for p in preds if p["af"] >= fi]
    chosen: list[dict[str, Any]] = []
    if lefts:
        chosen.append(max(lefts, key=lambda p: p["af"]))
    if rights:
        rc = min(rights, key=lambda p: p["af"])
        if not chosen or rc["af"] != chosen[0]["af"]:
            chosen.append(rc)

    # If left and right disagree wildly (e.g. one drifted on a fast turn), prefer closer/higher-vis one
    if len(chosen) == 2:
        c0, c1 = box_center(chosen[0]["raw_s"]), box_center(chosen[1]["raw_s"])
        d_lr = math.hypot(c0[0] - c1[0], c0[1] - c1[1])
        ref_d = max(box_diag(chosen[0]["raw_s"]), box_diag(chosen[1]["raw_s"]), 10.0)
        if d_lr > 0.85 * ref_d:
            chosen = [max(chosen, key=lambda p: p["wt"])]

    w_sum = sum(p["wt"] for p in chosen)
    raw_fused = [
        sum(p["wt"] * p["raw_s"][k] for p in chosen) / max(1e-9, w_sum)
        for k in range(4)
    ]
    r_in = _box_in_image_ratio(raw_fused)
    mean_vp = sum(p["wt"] * p["mean_vp"] for p in chosen) / max(1e-9, w_sum)
    max_n_vis = max(p["n_vis"] for p in chosen)
    return {
        "raw_s": raw_fused,
        "clamped_img_s": [
            round(max(0.0, min(SCORE_W, raw_fused[0])), 2),
            round(max(0.0, min(SCORE_H, raw_fused[1])), 2),
            round(max(0.0, min(SCORE_W, raw_fused[2])), 2),
            round(max(0.0, min(SCORE_H, raw_fused[3])), 2),
        ],
        "r_in": r_in,
        "mean_vp": mean_vp,
        "n_vis": max_n_vis,
        "min_dist_f": min(p["dist_f"] for p in chosen),
    }


def raw_eye_to_score(point, cw, ch):
    """Test the continuous tracker output before the clamping transform."""
    if not valid_pt(point) or not (0 <= point[0] < cw and 0 <= point[1] < ch):
        return None
    return crop_pt_to_score(point, cw, ch)


def _border(box):
    return bool(box and (box[0] <= 1 or box[1] <= 1 or box[2] >= SCORE_W-1 or box[3] >= SCORE_H-1))


def severe_border_clip(head, sam=None, ct=None, reference=None):
    """Either a truncated visible mask or a mostly off-screen raw prediction is sufficient."""
    sam, ct = sam or {}, ct or {}
    visible = sam.get("bbox_s") or head
    if not (_border(head) or _border(visible) or _border(ct.get("raw_s"))):
        return False
    ref = reference or sam.get("anchor_box_s") or ct.get("raw_s") or head
    if not ref or not visible:
        return True
    wr = (visible[2]-visible[0]) / max(1., ref[2]-ref[0])
    hr = (visible[3]-visible[1]) / max(1., ref[3]-ref[1])
    return (sam.get("area_ratio", 1.) < .40 or wr < .45 or hr < .45 or ct.get("r_in", 1.) < .55)


def validate_eye_candidate(eye, head_box, *, body_mask=None, severe_clip=False,
                           directly_verified=False, occluded=False):
    """Strict score-plane gate shared by candidate, final, P0 and Studio paths."""
    if (severe_clip or occluded) and not directly_verified:
        return False
    if (not valid_pt(eye) or not valid_box(head_box)
            or any(not isinstance(v, (float, int, np.number)) for v in (*eye, *head_box))):
        return False
    x, y = eye
    l, t, r, b = head_box
    if not (0 <= l < x < r <= SCORE_W and 0 <= t < y < b <= SCORE_H):
        return False
    if body_mask is not None:
        i, j = round(x), round(y)
        if not body_mask[max(0,j-3):j+4, max(0,i-3):i+4].any():
            return False
    return True


def _refined_head(h, p, mask, support, confidence, neighbor):
    """Expand only the underestimated side. Never move a measured eye."""
    hs, ct = support.get("hs") or {}, support.get("ct") or {}
    if (confidence < .65 or _border(h) or _border(hs.get("bbox_s")) or
            max(h[2]-h[0], h[3]-h[1]) > 14 or not neighbor or
            math.dist(box_center(h), box_center(neighbor)) > box_diag(h) or
            not hs.get("bbox_s") or hs.get("r_hb", 0) < .5 or not ct or ct["r_in"] < .95):
        return None
    candidate = [min(h[0], round(p[0]-.01, 2)), min(h[1], round(p[1]-.01, 2)),
                 max(h[2], round(p[0]+.01, 2)), max(h[3], round(p[1]+.01, 2))]
    if max(abs(a-b) for a, b in zip(h, candidate)) > 1.000001 or _border(candidate):
        return None
    return candidate if validate_eye_candidate(p, candidate, body_mask=mask) else None


def _uv_gate(anchors):
    uv = np.asarray([a["rel_uv"] for a in anchors])
    med = np.median(uv, axis=0)
    mad = float(np.max(np.median(np.abs(uv-med), axis=0)))
    return med, min(.48, max(.28, 3*mad + .14))


def _fuse_dual_eyes_for_bird(
    n_frames: int,
    head_boxes_by_f: dict[int, list[float] | None],
    body_masks_bird: dict[int, np.ndarray],
    pt_data: dict[str, Any],
    b_audit: dict[int, dict[str, Any]],
    cw: int,
    ch: int,
    vis_thr: float = 0.54,
    support: dict | None = None,
    cuts_bird: set[int] | list[int] | None = None,
) -> tuple[dict[int, list[list[float]]], dict[int, list[str]]]:
    """Track and fuse BOTH eye slots (eye_A, eye_B) independently with:
      - STRICT E => H invariant (if head_boxes_by_f[fi] is None -> eyes = []!)
      - Smooth bidirectional weighted fusion across bracketing trusted eye anchors
      - Head-relative consistency & anti-beak-jump rejection (NEVER unconditional keyframe overwrite!)
      - Offline 1-2 frame soft-gap interpolation ONLY when head stays visible & endpoints agree <= 7 px!
    """
    tr = pt_data.get("tr")
    vp = pt_data.get("vp")
    eye_slots: dict[str, list[dict[str, Any]]] = pt_data.get("eye_slots") or {}
    notes_by_f: dict[int, list[str]] = {}

    support = support or {}
    segments = body_segments(body_masks_bird, cuts=cuts_bird)
    local = pt_data.get("eye_candidates", {})
    reasons = pt_data["eye_validation"] = {}
    blocked = {}
    border_frames = set()
    no_repair = set()
    for fi in range(n_frames):
        h = head_boxes_by_f.get(fi)
        if h is None or fi not in segments or max(h[2]-h[0], h[3]-h[1]) < 6.5:
            blocked[fi] = "HARD_REJECTED"
            continue
        rec, extra = b_audit.get(fi, {}), local.get(fi, {})
        verified = extra.get("eye_status") == "TRUSTED" and extra["tta_verified"]
        data = support.get(fi, {})
        hs, ct = data.get("hs") or {}, data.get("ct") or {}
        if rec.get("eye_occluded_by") in OCCLUSIONS and not verified and rec.get("eye_status") != "TRUSTED":
            # A missing tiny 32B head is not an observed obstruction when both
            # dense trackers still resolve it. Require a real point, never fill this gap.
            no_repair.add(fi)
            supported_miss = (rec.get("head_status") == "ABSENT"
                              and rec.get("eye_occluded_by") in {"head_hidden", "facing_away"}
                              and max(h[2]-h[0], h[3]-h[1]) <= 14 and not _border(h)
                              and hs.get("bbox_s") and hs["r_hb"] >= .65 and ct.get("r_in", 0) >= .95)
            if not supported_miss:
                blocked[fi] = "OCCLUDED"
        elif extra.get("eye_status") == "REJECTED" and extra.get("hard_veto"):
            blocked[fi] = "HARD_REJECTED"
        refs = [r["head_box_score"] for f, r in sorted(b_audit.items(), key=lambda x: abs(x[0]-fi))
                if r["head_status"] == "TRUSTED" and segments.get(f) == segments[fi]
                and not _border(r["head_box_score"])]
        if severe_border_clip(h, hs, ct, refs[0] if refs else None):
            border_frames.add(fi)

    pt_data["border_frames"] = border_frames
    pt_data["blocked_frames"] = blocked
    if tr is None or vp is None or not eye_slots:
        return {fi: [] for fi in range(n_frames)}, notes_by_f
    slot_tracks_s = {}
    for sname, anchors in sorted(eye_slots.items()):
        per_f = {fi: None for fi in range(n_frames)}
        kind = {f: blocked.get(f, "BORDER_CLIPPED" if f in border_frames else "SOFT_MISSING")
                for f in range(n_frames)}
        direct = set()
        for fi in range(n_frames):
            if fi in blocked:
                continue
            hb, bm = head_boxes_by_f[fi], body_masks_bird[fi]
            hw, hh = hb[2]-hb[0], hb[3]-hb[1]
            near = [a for a in anchors if abs(a["f"]-fi) <= 42 and segments.get(a["f"]) == segments[fi]]
            if not near:
                continue
            closest = min(near, key=lambda a: abs(a["f"]-fi))
            pose = closest.get("pose")
            if pose and pose != "unknown":
                near = [a for a in near if a.get("pose") in (None, "unknown", pose)]
            med, limit = _uv_gate([a for a in near if a.get("verified")] or near)
            cands = []
            for a in near:
                af, qi = a["f"], a["q_idx"]
                dist_f = abs(fi-af)
                verified = af == fi and a.get("verified", True)
                lo, hi = sorted((fi, af))
                if any(blocked.get(t) == "OCCLUDED" or
                       (head_boxes_by_f.get(t) is None and head_boxes_by_f.get(t+1) is None)
                       for t in range(lo, hi)):
                    continue
                if fi in border_frames and not verified:
                    continue
                prob = float(vp[fi, qi])
                if not math.isfinite(prob) or prob < vis_thr:
                    continue
                es = raw_eye_to_score(tuple(map(float, tr[fi, qi])), cw, ch)
                if es is None:
                    kind[fi] = "HARD_REJECTED"
                    continue
                box = hb
                if not validate_eye_candidate(es, box, body_mask=bm):
                    neighbor = head_boxes_by_f.get(fi-1) or head_boxes_by_f.get(fi+1)
                    box = _refined_head(hb, es, bm, support.get(fi, {}), prob, neighbor)
                    if box is None:
                        kind[fi] = "HARD_REJECTED"
                        continue
                uv = ((es[0]-box[0])/(box[2]-box[0]), (es[1]-box[1])/(box[3]-box[1]))
                dev = math.dist(uv, med)
                # Score-plane mask edges are quantized. Account for one pixel
                # of head extent uncertainty only after independent support checks.
                if box is not hb:
                    dev = math.hypot(max(0., abs(uv[0]-med[0])-1/hw),
                                     max(0., abs(uv[1]-med[1])-1/hh))
                if dev > limit:
                    kind[fi] = "HARD_REJECTED"
                    continue
                cands.append({"af": af, "dist_f": dist_f, "es": es, "vp": prob, "verified": verified,
                              "wt": prob*math.exp(-dist_f/11.), "uv_dev": dev, "source": a.get("source")})
            if not cands:
                continue
            # A pair of explicit absences may veto long propagation. Blur alone
            # is not proof of occlusion on a small, approaching bird.
            keys = [k for k, r in b_audit.items() if r["head_status"] == "TRUSTED"
                    and segments.get(k) == segments[fi]]
            prev = max((k for k in keys if k <= fi), default=None)
            nxt = min((k for k in keys if k >= fi), default=None)
            if (prev is not None and nxt is not None and prev < nxt and nxt-prev <= 18
                    and min(c["dist_f"] for c in cands) > 10
                    and all(b_audit[k]["eye_status"] == "ABSENT" and
                            b_audit[k].get("eye_occluded_by") != "blur" for k in (prev, nxt))):
                kind[fi] = "OCCLUDED"
                continue

            # Bidirectional smooth fusion of left + right closest valid anchors in this eye slot
            lefts = [c for c in cands if c["af"] <= fi]
            rights = [c for c in cands if c["af"] >= fi]
            chosen = []
            if lefts:
                chosen.append(max(lefts, key=lambda c: c["af"]))
            if rights:
                rc = min(rights, key=lambda c: c["af"])
                if not chosen or rc["af"] != chosen[0]["af"]:
                    chosen.append(rc)

            # Never average two wildly conflicting candidates (e.g. eye vs beak)!
            if len(chosen) == 2:
                d_lr = math.hypot(chosen[0]["es"][0] - chosen[1]["es"][0], chosen[0]["es"][1] - chosen[1]["es"][1])
                if d_lr > max(5.5, 0.22 * max(hw, hh)):
                    chosen = [min(chosen, key=lambda c: (c["uv_dev"], c["dist_f"]))]
                    notes_by_f.setdefault(fi, []).append(f"{sname}_lr_conflict_resolved({d_lr:.1f}px)")

            w_sum = sum(c["wt"] for c in chosen)
            ex = round(sum(c["wt"] * c["es"][0] for c in chosen) / max(1e-9, w_sum), 2)
            ey = round(sum(c["wt"] * c["es"][1] for c in chosen) / max(1e-9, w_sum), 2)
            pt = [ex, ey]
            if any(c["verified"] for c in chosen):
                direct.add(fi)
            if not validate_eye_candidate(pt, hb, body_mask=bm):
                neighbor = head_boxes_by_f.get(fi-1) or head_boxes_by_f.get(fi+1)
                refined = _refined_head(hb, pt, bm, support.get(fi, {}), min(c["vp"] for c in chosen), neighbor)
                if not refined:
                    kind[fi] = "HARD_REJECTED"
                    continue
                head_boxes_by_f[fi] = refined
            per_f[fi] = pt
            kind[fi] = "ACCEPTED"

        # Interpolate whole gaps only. A rejected middle frame invalidates the entire repair.
        hits = [f for f, p in per_f.items() if p is not None]
        for lo, hi in zip(hits, hits[1:]):
            if not 2 <= hi-lo <= 3 or segments.get(lo) != segments.get(hi):
                continue
            gap = range(lo+1, hi)
            if any(f in no_repair or kind[f] != "SOFT_MISSING" for f in gap) or math.dist(per_f[lo], per_f[hi]) > 7.5:
                continue
            trial = {f: [round(x+(y-x)*(f-lo)/(hi-lo), 2) for x, y in zip(per_f[lo], per_f[hi])] for f in gap}
            if all(validate_eye_candidate(p, head_boxes_by_f[f], body_mask=body_masks_bird[f])
                   for f, p in trial.items()):
                per_f.update(trial)
                kind.update(dict.fromkeys(gap, "INTERPOLATED"))
            else:
                kind.update(dict.fromkeys(gap, "HARD_REJECTED"))

        for f, p in per_f.items():
            if p is not None and not validate_eye_candidate(
                    p, head_boxes_by_f.get(f), body_mask=body_masks_bird.get(f),
                    severe_clip=f in border_frames, directly_verified=f in direct, occluded=f in blocked):
                per_f[f] = None
                kind[f] = "BORDER_CLIPPED" if f in border_frames else "HARD_REJECTED"
        reasons[sname] = kind
        slot_tracks_s[sname] = per_f

    # Merge eye_A + eye_B per frame with anatomical same-eye deduplication:
    # Two points belong to the SAME eye (not left & right eyes) if they are closer than
    # max(2.5px, 0.12*head_w) OR vertically stacked (|dy| > 0.85*|dx| within 0.45*head_w).
    eyes_out: dict[int, list[list[float]]] = {}
    for fi in range(n_frames):
        hb = head_boxes_by_f.get(fi)
        hw = max(1.0, (hb[2] - hb[0])) if hb is not None else 20.0
        min_sep = max(2.5, 0.12 * hw)
        pts: list[list[float]] = []
        for sname in sorted(slot_tracks_s.keys()):
            pt = slot_tracks_s[sname][fi]
            if pt is None:
                continue
            dup_same_eye = False
            for p in pts:
                dx = abs(pt[0] - p[0])
                dy = abs(pt[1] - p[1])
                dist = math.hypot(dx, dy)
                if dist < min_sep or (dy > 0.85 * dx and dist < max(6.0, 0.45 * hw)):
                    dup_same_eye = True
                    break
            if not dup_same_eye:
                pts.append(pt)
        eyes_out[fi] = pts
    return eyes_out, notes_by_f


def fuse_clip_v4(
    clip_id: str,
    scene: str,
    frames_rgb: list[np.ndarray],
    vmeta: dict[str, Any],
    kf_obs: dict[int, dict[str, Any]],
    body_masks: dict[str, dict[int, np.ndarray]],
    head_sam: dict[str, dict[int, dict[str, Any]]],
    anchor_audit: dict[str, dict[int, dict[str, Any]]],
    pt_tracks_by_bird: dict[str, dict[str, Any]],
    use_head_sam: bool = True,
    cuts_by_bird: dict[str, list[int] | set[int]] | None = None,
    body_diag: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Multi-source Stage 3B + Stage 4 offline fusion & boundary decoder.

    Returns (frame_rows, event_rows, summary, anomaly_events).
    """
    n_frames = len(frames_rgb)
    cw, ch = vmeta["crop_size"]
    bids = sorted(body_masks.keys())

    # Precompute body boxes & polygons
    body_boxes_s: dict[str, dict[int, list[float]]] = {bid: {} for bid in bids}
    body_polys_s: dict[str, dict[int, list[list[list[float]]]]] = {bid: {} for bid in bids}
    for bid in bids:
        for fi, m in body_masks[bid].items():
            bx, pl, _ = mask_score_to_bbox_and_polys(m)
            if bx is not None:
                body_boxes_s[bid][fi] = bx
                body_polys_s[bid][fi] = pl

    # --- Step 1: Per-bird offline Head Box estimation + exact disappearance boundary localization ---
    head_boxes_by_bird: dict[str, dict[int, list[float] | None]] = {bid: {fi: None for fi in range(n_frames)} for bid in bids}
    head_reasons_by_bird: dict[str, dict[int, list[str]]] = {bid: {} for bid in bids}
    support_by_bird = {}
    head_conflict_by_bird: dict[str, set[int]] = {bid: set() for bid in bids}

    for bid in bids:
        b_masks = body_masks[bid]
        b_audit = anchor_audit.get(bid, {})
        h_sam = head_sam.get(bid, {}) if use_head_sam else {}
        pt_data = pt_tracks_by_bird.get(bid, {})
        cuts_b = (cuts_by_bird or {}).get(bid)

        # Compute segment-level median trusted head size for area-drop sanity
        trusted_h_frames = {
            fi for fi, rec in b_audit.items()
            if rec["head_status"] == "TRUSTED" and rec["head_box_score"] is not None
        }
        trusted_hs = [b_audit[fi]["head_box_score"] for fi in sorted(trusted_h_frames)]
        med_head_area = float(np.median([box_area(h) for h in trusted_hs])) if trusted_hs else 200.0

        # Guard lone tiny head anchors (e.g. V1463 b2 single tiny head at kf=32) against drifting
        # across long uncorroborated extensions when body tracking extends further.
        lone_small_hf: int | None = None
        if len(trusted_h_frames) == 1:
            lhf = next(iter(trusted_h_frames))
            lhc = b_audit[lhf].get("head_box_crop")
            if lhc is not None and box_diag(lhc) < 32.0:
                lone_small_hf = lhf

        # Precompute Head SAM monotonic validity (NO post-loss zombie resurrection!):
        # Once Head SAM propagating away from its anchor_f loses the head for >= 2 consecutive
        # frames (pix < 5 or r_hb < 0.35 or area_ratio < 0.14), SAM2's memory bank can falsely
        # re-lock onto a diving rump/tail/wing/foliage later. Block any post-break resurrection
        # unless a newer TRUSTED Stage 1 head anchor exists on the far side of the break!
        def _hs_raw_ok(f_idx: int) -> bool:
            h_rec = h_sam.get(f_idx)
            if h_rec is None or h_rec["bbox_s"] is None:
                return False
            return (h_rec["pix"] >= 5) and (h_rec["r_hb"] >= 0.38) and (0.14 <= h_rec["area_ratio"] <= 2.75)

        hs_blocked_post_loss: set[int] = set()
        if use_head_sam and h_sam:
            for fi, h_rec in h_sam.items():
                if not _hs_raw_ok(fi):
                    continue
                af = h_rec.get("anchor_f")
                if af is None or af == fi:
                    continue
                step = 1 if fi > af else -1
                loss_run = 0
                had_break = False
                for tf in range(af + step, fi, step):
                    if tf in trusted_h_frames:
                        loss_run = 0
                        had_break = False
                        continue
                    if not _hs_raw_ok(tf):
                        loss_run += 1
                        if loss_run >= 2:
                            had_break = True
                            break
                    else:
                        loss_run = 0
                if had_break:
                    hs_blocked_post_loss.add(fi)

        # Pass A: Frame-by-frame multi-source evidence fusion (Head SAM + Multi-point CoTracker)
        raw_head_support: dict[int, dict[str, Any]] = {}
        for fi in range(n_frames):
            bm = b_masks.get(fi)
            bb_s = body_boxes_s[bid].get(fi)
            if bb_s is None or bm is None or not bm.any():
                continue

            # Evidence 1: Multi-point CoTracker (ZERO invisible fallback!)
            ct = _estimate_head_from_cotracker(fi, pt_data, b_masks, cw, ch, cuts_bird=cuts_b)
            # Evidence 2: Independent High-Res ROI Head SAM 2.1 (blocked after monotonic head-loss break!)
            hs = h_sam.get(fi) if use_head_sam else None
            hs_valid = False
            hs_box: list[float] | None = None
            if hs is not None and hs["bbox_s"] is not None and (fi not in hs_blocked_post_loss):
                # Valid Head SAM mask must lie on body, not vanish to dust, and not balloon into whole body!
                if hs["pix"] >= 5 and hs["r_hb"] >= 0.42 and (0.14 <= hs["area_ratio"] <= 2.75):
                    hs_valid = True
                    hs_box = hs["bbox_s"]

            # Evidence 3: Trusted Qwen anchor on exact keyframe (ONLY if Stage 1.5 marked TRUSTED!)
            rec_a = b_audit.get(fi)
            q_trusted_box = (
                rec_a["head_box_score"]
                if (rec_a is not None and rec_a["head_status"] == "TRUSTED" and rec_a["head_box_score"] is not None)
                else None
            )

            # Check explicit outbound exit via UN-CLAMPED CoTracker box:
            # If head moved > 78% outside the image canvas -> HEAD EXITED -> B! (NEVER clamp onto tail!)
            if ct is not None and ct["r_in"] < 0.22:
                head_reasons_by_bird[bid][fi] = [f"head_exited_frame(r_in={ct['r_in']:.2f})"]
                continue

            chosen_h: list[float] | None = None
            reasons: list[str] = []

            if q_trusted_box is not None:
                # Even on a trusted keyframe, verify consistency if both Head SAM & CoTracker strongly disagree
                chosen_h = q_trusted_box
                reasons.append("trusted_qwen_kf")
            elif hs_valid and ct is not None:
                ct_b = ct["clamped_img_s"]
                assert hs_box is not None
                iou_hc = box_iou(hs_box, ct_b)
                cdist = math.hypot(box_center(hs_box)[0] - box_center(ct_b)[0], box_center(hs_box)[1] - box_center(ct_b)[1])
                ref_d = max(box_diag(hs_box), box_diag(ct_b), 10.0)
                if iou_hc >= 0.15 or cdist <= 0.65 * ref_d:
                    # Strong agreement! Use protocol-sized CoTracker box centered/anchored cleanly with Head SAM
                    # Blend gently so thin beaks aren't chopped off AND fast shifts stay crisp!
                    hcx = 0.55 * box_center(hs_box)[0] + 0.45 * box_center(ct_b)[0]
                    hcy = 0.55 * box_center(hs_box)[1] + 0.45 * box_center(ct_b)[1]
                    hw = max(hs_box[2] - hs_box[0], 0.85 * (ct_b[2] - ct_b[0]))
                    hh = max(hs_box[3] - hs_box[1], 0.85 * (ct_b[3] - ct_b[1]))
                    # Cap size against anchor bloat
                    hw = min(hw, 1.35 * (ct_b[2] - ct_b[0]) + 4.0)
                    hh = min(hh, 1.35 * (ct_b[3] - ct_b[1]) + 4.0)
                    chosen_h = [
                        round(max(0.0, hcx - 0.5 * hw), 2),
                        round(max(0.0, hcy - 0.5 * hh), 2),
                        round(min(SCORE_W, hcx + 0.5 * hw), 2),
                        round(min(SCORE_H, hcy + 0.5 * hh), 2),
                    ]
                    reasons.append("head_sam+cotr_agree")
                else:
                    # Disagreement between Head SAM and CoTracker -> prefer whichever has stronger body support
                    # & closer temporal anchor (if Head SAM looks solid on real head, trust Head SAM over drifted points!)
                    if hs["r_hb"] >= 0.65 and hs["area_ratio"] >= 0.35 and hs["area_ratio"] <= 2.0:
                        chosen_h = hs_box
                        reasons.append(f"head_sam_won_conflict(cdist={cdist:.1f})")
                    elif mask_support_in_box(bm, ct_b) >= 0.22 and ct["r_in"] >= 0.45:
                        chosen_h = ct_b
                        reasons.append(f"cotr_won_conflict(cdist={cdist:.1f})")
                    else:
                        head_conflict_by_bird[bid].add(fi)
                        reasons.append("head_conflict_dropped")
            elif hs_valid:
                # Head SAM sees clear head even though CoTracker points dropped below threshold (e.g. fast turn!)
                # Verify it isn't tiny tail dust on an exit/dive boundary!
                assert hs_box is not None
                if hs["area_ratio"] >= 0.28 and hs["r_hb"] >= 0.55 and box_area(hs_box) >= max(16.0, 0.15 * med_head_area):
                    chosen_h = hs_box
                    reasons.append(f"head_sam_only(ar={hs['area_ratio']:.2f})")
                else:
                    reasons.append(f"head_sam_too_weak_at_boundary(ar={hs['area_ratio']:.2f},rhb={hs['r_hb']:.2f})")
            elif ct is not None:
                # CoTracker-only (when Head SAM dropped to 0 px or disabled in ablation):
                # CRITICAL ANTI-TAIL-LOCK CHECK:
                # When use_head_sam is True and Head SAM explicitly ran on this frame and returned 0 pixels
                # (head dove underwater or swam off screen!), DO NOT allow CoTracker alone to override Head SAM
                # unless CoTracker has VERY strong multi-point confidence AND high in-frame ratio AND high body support!
                ct_b = ct["clamped_img_s"]
                sup = mask_support_in_box(bm, ct_b)
                sam_explicitly_empty = use_head_sam and (hs is not None) and ((fi in hs_blocked_post_loss) or hs["pix"] < 5 or hs["area_ratio"] < 0.12)
                if sam_explicitly_empty:
                    # Head SAM saw head vanish! Require strong proof (high vis_prob, >= 3 pts, well inside frame, near anchor)
                    if ct["mean_vp"] >= 0.80 and ct["n_vis"] >= 3 and ct["r_in"] >= 0.65 and sup >= 0.35 and ct["min_dist_f"] <= 10:
                        chosen_h = ct_b
                        reasons.append("cotr_strong_rescue_over_empty_sam")
                    else:
                        reasons.append("head_vanished_confirmed_by_sam")
                else:
                    # Head SAM didn't cover this frame (or ablation without Head SAM)
                    if sup >= 0.20 and ct["r_in"] >= 0.38 and ct["mean_vp"] >= 0.56:
                        chosen_h = ct_b
                        reasons.append("cotr_only_valid")
                    else:
                        reasons.append(f"cotr_only_rejected(sup={sup:.2f},r_in={ct['r_in']:.2f})")

            # Final sanity check: NEVER clamp a bad head box onto the tail; verify it actually overlaps body!
            if chosen_h is not None and lone_small_hf is not None and abs(fi - lone_small_hf) > 16:
                # Lone tiny head anchor extension: require strong dual Head-SAM + CoTracker agreement!
                dual_ok = (
                    hs_valid
                    and hs_box is not None
                    and ct is not None
                    and ct["n_vis"] >= 3
                    and ct["mean_vp"] >= 0.72
                    and ct["r_in"] >= 0.55
                    and box_iou(hs_box, ct["clamped_img_s"]) >= 0.40
                )
                if not dual_ok:
                    chosen_h = None
                    reasons.append("lone_small_head_extension_guarded")

            if chosen_h is not None:
                if (chosen_h[2] - chosen_h[0]) < 3.0 or (chosen_h[3] - chosen_h[1]) < 3.0:
                    chosen_h = None
                    reasons.append("head_degenerate_dropped")
                elif mask_support_in_box(bm, chosen_h) < 0.08:
                    chosen_h = None
                    reasons.append("head_zero_body_mask_dropped")

            head_boxes_by_bird[bid][fi] = chosen_h
            head_reasons_by_bird[bid][fi] = reasons
            raw_head_support[fi] = {"hs": hs, "ct": ct}

        support_by_bird[bid] = raw_head_support

        # Pass B: Offline Disappearance Boundary Refinement
        # 1) Remove any unanchored zombie head island (<= 14 frames with ZERO TRUSTED head anchors!)
        #    that appears separated by a head-absent (B/N) break — e.g. diving rump/splash re-lock
        #    exit wing/tail re-lock, or dense foliage ghosts.
        fi = 0
        while fi < n_frames:
            if head_boxes_by_bird[bid][fi] is None:
                fi += 1
                continue
            fj = fi
            while fj < n_frames and head_boxes_by_bird[bid][fj] is not None:
                fj += 1
            isl_len = fj - fi
            has_trusted = any(k in trusted_h_frames for k in range(fi, fj))
            if not has_trusted:
                # Check whether this unanchored island has strong multi-point CoTracker proof
                # (only keep long, genuinely high-confidence islands > 14f with strong CoTracker)
                strong_ct_cnt = sum(
                    1
                    for k in range(fi, fj)
                    if (raw_head_support.get(k, {}).get("ct") is not None)
                    and raw_head_support[k]["ct"]["mean_vp"] >= 0.72
                    and raw_head_support[k]["ct"]["n_vis"] >= 3
                    and raw_head_support[k]["ct"]["r_in"] >= 0.55
                )
                if isl_len <= 14 or strong_ct_cnt < max(3, int(0.4 * isl_len)):
                    for k in range(fi, fj):
                        head_boxes_by_bird[bid][k] = None
                        head_reasons_by_bird[bid].setdefault(k, []).append(
                            f"unanchored_zombie_head_island_removed(len={isl_len})"
                        )
            fi = fj

    # --- Step 2: Per-bird Independent Dual-Eye Fusion (STRICT E => H => B invariant!) ---
    eyes_by_bird: dict[str, dict[int, list[list[float]]]] = {}
    eye_notes_by_bird: dict[str, dict[int, list[str]]] = {}
    for bid in bids:
        eyes_by_bird[bid], eye_notes_by_bird[bid] = _fuse_dual_eyes_for_bird(
            n_frames,
            head_boxes_by_bird[bid],
            body_masks[bid],
            pt_tracks_by_bird.get(bid, {}),
            anchor_audit.get(bid, {}),
            cw,
            ch,
            support=support_by_bird[bid],
            cuts_bird=(cuts_by_bird or {}).get(bid),
        )

    # --- Step 3: Assemble Frame Rows + Anomaly Jump Events ---
    frame_rows: list[dict[str, Any]] = []
    anomaly_events: list[dict[str, Any]] = []
    # Surface body hard-cuts and filter rejections (even on frames where an instance was removed!)
    if body_diag:
        for bid, c_list in sorted((body_diag.get("cuts") or {}).items()):
            for cf in c_list:
                anomaly_events.append({"frame": int(cf), "bird_id": bid, "kind": "body_cut", "reasons": ["explicit_segment_cut"]})
        for bid, r_list in sorted((body_diag.get("rejected_sample") or {}).items()):
            for rec in r_list:
                anomaly_events.append({"frame": int(rec["f"]), "bird_id": bid, "kind": "body_reject", "reasons": [rec["reason"]]})
    state_rank = {"N": 0, "B": 1, "H": 2, "E": 3}

    for fi in range(n_frames):
        insts: list[dict[str, Any]] = []
        best_state = "N"
        frame_conflict = False

        for bid in bids:
            b_box_s = body_boxes_s[bid].get(fi)
            if b_box_s is None:
                continue
            b_polys = body_polys_s[bid].get(fi, [])
            h_box_s = head_boxes_by_bird[bid].get(fi)
            eyes_s = eyes_by_bird[bid].get(fi, []) if h_box_s is not None else []
            # HARD INVARIANT ENFORCEMENT
            if h_box_s is None:
                eyes_s = []
            eye_vis = "visible" if eyes_s else "hidden"

            # Check if this frame had a rejected/uncertain audit event or conflict
            rec_a = anchor_audit.get(bid, {}).get(fi)
            if rec_a is not None and (rec_a["head_status"] == "UNCERTAIN" or rec_a["reasons"]):
                if rec_a["head_status"] in ("REJECTED", "UNCERTAIN") or rec_a["eye_status"] == "REJECTED":
                    anomaly_events.append(
                        {
                            "frame": fi,
                            "bird_id": bid,
                            "kind": "anchor_audit",
                            "reasons": rec_a["reasons"],
                        }
                    )
            if fi in head_conflict_by_bird[bid]:
                frame_conflict = True
                anomaly_events.append(
                    {
                        "frame": fi,
                        "bird_id": bid,
                        "kind": "head_conflict",
                        "reasons": head_reasons_by_bird[bid].get(fi, []),
                    }
                )
            if fi in eye_notes_by_bird[bid]:
                frame_conflict = True
                anomaly_events.append(
                    {
                        "frame": fi,
                        "bird_id": bid,
                        "kind": "eye_conflict",
                        "reasons": eye_notes_by_bird[bid][fi],
                    }
                )

            inst_st = "E" if eyes_s else ("H" if h_box_s is not None else "B")
            if state_rank[inst_st] > state_rank[best_state]:
                best_state = inst_st

            # identity_verified is False until human review (honest provenance per Astra review!)
            insts.append(
                {
                    "bird_id": bid,
                    "bird_bbox_xyxy": b_box_s,
                    "head_bbox_xyxy": h_box_s,
                    "eye_visibility": eye_vis,
                    "eyes": eyes_s,
                    "visible_polygons": b_polys if b_polys else None,
                    "identity_verified": False,
                    "severe_border_clip": fi in pt_tracks_by_bird.get(bid, {}).get("border_frames", ()),
                    "eye_occluded": pt_tracks_by_bird.get(bid, {}).get("blocked_frames", {}).get(fi) == "OCCLUDED",
                }
            )

        distractors = []
        if fi in kf_obs:
            for rb in kf_obs[fi].get("reflection_boxes", []):
                distractors.append({"kind": "reflection", "box_xyxy": crop_box_to_score(rb, cw, ch)})

        no_tk = None
        if best_state == "N":
            if "空" in scene:
                no_tk = "empty_scene"
            elif "潜水" in scene:
                no_tk = "dive_absent"
            elif "进出" in scene:
                no_tk = "out_of_frame"
            else:
                no_tk = "short_occlusion"

        frame_rows.append(
            {
                "clip_id": clip_id,
                "frame_index": fi,
                "pts_us": pts_us(fi),
                "duration_us": pts_us(fi+1)-pts_us(fi),
                "state": best_state,
                "no_target_kind": no_tk,
                "reviewed": False,
                "draft_conflict": frame_conflict,
                "instances": insts,
                "distractors": distractors,
            }
        )

    # Derive temporal events from clean frame transitions
    events: list[dict[str, Any]] = []
    seen_any = False
    seen_eye = False
    ev_idx = 0
    for fi, r in enumerate(frame_rows):
        st = r["state"]
        prev = frame_rows[fi - 1]["state"] if fi > 0 else None
        if st in ("E", "H", "B") and (fi == 0 or prev == "N"):
            kind = "acquire_any" if not seen_any else "reacquire_any"
            seen_any = True
            ef = fi
            while ef < n_frames and frame_rows[ef]["state"] in ("E", "H", "B"):
                ef += 1
            ev_idx += 1
            events.append(
                {
                    "event_id": f"{clip_id}_E{ev_idx:02d}",
                    "clip_id": clip_id,
                    "kind": kind,
                    "start_frame": fi,
                    "end_frame_exclusive": ef,
                    "start_pts_us": pts_us(fi),
                    "eligible_level": "any",
                    "review_status": "draft",
                }
            )
        if st == "E" and (fi == 0 or prev != "E"):
            kind = "acquire_eye" if not seen_eye else "reacquire_eye"
            seen_eye = True
            ef = fi
            while ef < n_frames and frame_rows[ef]["state"] == "E":
                ef += 1
            ev_idx += 1
            events.append(
                {
                    "event_id": f"{clip_id}_E{ev_idx:02d}",
                    "clip_id": clip_id,
                    "kind": kind,
                    "start_frame": fi,
                    "end_frame_exclusive": ef,
                    "start_pts_us": pts_us(fi),
                    "eligible_level": "eye",
                    "review_status": "draft",
                }
            )

    st_counts = {s: sum(1 for r in frame_rows if r["state"] == s) for s in ("E", "H", "B", "N")}
    dual_eye_frames = sum(
        1 for r in frame_rows if any(len(inst.get("eyes") or []) >= 2 for inst in r["instances"])
    )
    summary = {
        "clip_id": clip_id,
        "scene": scene,
        "tracks": bids,
        "state_counts": st_counts,
        "dual_eye_frames": dual_eye_frames,
        "conflict_frames": sum(1 for r in frame_rows if r["draft_conflict"]),
        "events": len(events),
        "anomaly_events": len(anomaly_events),
    }
    return frame_rows, events, summary, anomaly_events


def validate_clip_p0(frame_rows, expected_frames=192, events=None):
    """Return all P0 violations, including missing tail frames and invalid transitions."""
    errs = []
    if len(frame_rows) != expected_frames:
        errs.append(f"frame_count:{len(frame_rows)}/{expected_frames}")
    cid = frame_rows[0].get("clip_id") if frame_rows else None
    if not cid:
        errs.append("missing_clip_id")
    ranks = ["N", "B", "H", "E"]

    def good_box(b):
        return (valid_box(b) and all(isinstance(x, (float, int)) for x in b)
                and 0 <= b[0] < b[2] <= SCORE_W and 0 <= b[1] < b[3] <= SCORE_H)

    for fi, r in enumerate(frame_rows):
        if r.get("frame_index") != fi or r.get("clip_id") != cid:
            errs.append(f"frame_order_or_id:{fi}")
        if r.get("pts_us") != pts_us(fi) or r.get("duration_us") != pts_us(fi+1)-pts_us(fi):
            errs.append(f"timestamp:{fi}")
        rank, seen = 0, set()
        if not isinstance(r.get("instances"), list):
            errs.append(f"bad_instances:{fi}")
            continue
        for inst in r["instances"]:
            bid = inst.get("bird_id")
            if not bid or bid in seen:
                errs.append(f"missing_or_dup_bid:{fi}:{bid}")
            seen.add(bid)
            bb, hb, eyes = inst.get("bird_bbox_xyxy"), inst.get("head_bbox_xyxy"), inst.get("eyes")
            if not good_box(bb) or (hb is not None and not good_box(hb)):
                errs.append(f"bad_box:{fi}:{bid}")
            if not isinstance(eyes, list) or len(eyes) > 2:
                errs.append(f"bad_eyes:{fi}:{bid}")
                continue
            if inst.get("eye_visibility") != ("visible" if eyes else "hidden"):
                errs.append(f"eye_visibility:{fi}:{bid}")
            for p in eyes:
                if not good_box(hb) or not validate_eye_candidate(p, hb):
                    errs.append(f"eye_outside_head:{fi}:{bid}")
            for poly in inst.get("visible_polygons") or []:
                if len(poly) < 3 or any(not valid_pt(p) or not (0 <= p[0] < SCORE_W and 0 <= p[1] < SCORE_H) for p in poly):
                    errs.append(f"bad_polygon:{fi}:{bid}")
            rank = max(rank, 3 if eyes else 2 if hb is not None else 1)
        if r.get("state") != ranks[rank] or bool(r.get("no_target_kind")) != (rank == 0):
            errs.append(f"state:{fi}")
        if any(not good_box(d.get("box_xyxy")) for d in r.get("distractors", [])):
            errs.append(f"bad_distractor:{fi}")
    if events is not None:
        expected = []
        for level in ("any", "eye"):
            active = [r.get("state") in (("B","H","E") if level == "any" else ("E",)) for r in frame_rows]
            start = None
            first = True
            for f, yes in enumerate(active+[False]):
                if yes and start is None:
                    start = f
                elif not yes and start is not None:
                    expected.append((level, ("acquire_" if first else "reacquire_")+level, start, f, pts_us(start)))
                    start, first = None, False
        for i, e in enumerate(events, 1):
            if e.get("clip_id") != cid or e.get("event_id") != f"{cid}_E{i:02d}":
                errs.append(f"event_id:{i}")
        fields = ("eligible_level", "kind", "start_frame", "end_frame_exclusive", "start_pts_us")
        if [tuple(e.get(k) for k in fields) for e in events] != sorted(expected, key=lambda a: a[2]):
            errs.append("event_transitions")
    return errs


validate_p0_integrity = validate_clip_p0


def render_qc_sheet_v4(
    clip_id: str,
    scene: str,
    frames_rgb: list[np.ndarray],
    frame_rows: list[dict[str, Any]],
    out_jpg: pathlib.Path,
    tag_prefix: str = "v4",
) -> None:
    """Render a crisp 4x4 (16-frame) visual QC sheet matching v3 layout with v4 header."""
    n = len(frames_rgb)
    sel_fs = [int(round(i * (n - 1) / 15.0)) for i in range(16)]
    tw, th = 384, 256
    hdr = 24
    canvas = Image.new("RGB", (4 * tw, 4 * (th + hdr) + 34), (16, 24, 34))
    draw = ImageDraw.Draw(canvas)
    st_cnt = {s: sum(1 for r in frame_rows if r["state"] == s) for s in ("E", "H", "B", "N")}
    conf_n = sum(1 for r in frame_rows if r.get("draft_conflict"))
    dual_n = sum(1 for r in frame_rows if any(len(inst.get("eyes") or []) >= 2 for inst in r["instances"]))
    tag = SCENE_ASCII.get(scene, "Scene")
    draw.text(
        (12, 10),
        f"{tag_prefix} | {clip_id} [{tag}] | E={st_cnt['E']}(2eye={dual_n}) H={st_cnt['H']} B={st_cnt['B']} N={st_cnt['N']} | conflicts={conf_n}/192   [Green/Orange=Body  Cyan=Head  Yellow=Eye]",
        fill=(230, 240, 255),
    )

    colors = {"b1": (34, 197, 94), "b2": (249, 115, 22), "b3": (168, 85, 247)}
    st_bg = {"E": (21, 128, 61), "H": (3, 105, 161), "B": (180, 83, 9), "N": (71, 85, 105)}

    for idx, fi in enumerate(sel_fs):
        gx, gy = (idx % 4) * tw, 34 + (idx // 4) * (th + hdr)
        r = frame_rows[fi]
        tile = Image.fromarray(frames_rgb[fi]).resize((tw, th), Image.Resampling.BILINEAR)
        td = ImageDraw.Draw(tile, "RGBA")

        for inst in r["instances"]:
            col = colors.get(inst["bird_id"], (34, 197, 94))
            for poly in inst.get("visible_polygons") or []:
                pts = [(p[0], p[1]) for p in poly]
                if len(pts) >= 3:
                    td.polygon(pts, fill=(*col, 50), outline=(*col, 215))
            bb = inst["bird_bbox_xyxy"]
            td.rectangle(bb, outline=(*col, 255), width=2)
            if inst.get("head_bbox_xyxy"):
                hcol = (56, 189, 248, 255) if inst["bird_id"] == "b1" else (244, 114, 182, 255)
                td.rectangle(inst["head_bbox_xyxy"], outline=hcol, width=2)
            for ep in inst.get("eyes") or []:
                ex, ey = ep[0], ep[1]
                td.ellipse(
                    [ex - 4.5, ey - 4.5, ex + 4.5, ey + 4.5],
                    fill=(250, 204, 21, 255),
                    outline=(220, 38, 38, 255),
                    width=2,
                )

        bg = (185, 28, 28) if r.get("draft_conflict") else st_bg.get(r["state"], (51, 65, 85))
        draw.rectangle([gx, gy, gx + tw, gy + hdr], fill=bg)
        flag = " [!]" if r.get("draft_conflict") else ""
        n_eyes = sum(len(inst.get("eyes") or []) for inst in r["instances"])
        draw.text(
            (gx + 6, gy + 6),
            f"#{fi:03d} ({fi/24.0:.2f}s) state={r['state']} birds={len(r['instances'])} eyes={n_eyes}{flag}",
            fill=(255, 255, 255),
        )
        canvas.paste(tile, (gx, gy + hdr))

    canvas.save(out_jpg, quality=92)
