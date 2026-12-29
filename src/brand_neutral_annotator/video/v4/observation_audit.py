"""Stage 1.5. Reject ownership, motion, geometry and eye outliers before propagation."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import SCORE_H, SCORE_W
from .geometry import (
    body_segments,
    box_area,
    box_center,
    box_contain_ratio,
    box_diag,
    box_iou,
    crop_box_to_score,
    crop_pt_to_score,
    mask_support_in_box,
)


def _norm_head_rel_pos(head_box: list[float], body_box: list[float]) -> tuple[float, float]:
    """Normalized head center position (u, v) inside body box in [0, 1]^2."""
    bw = max(1.0, body_box[2] - body_box[0])
    bh = max(1.0, body_box[3] - body_box[1])
    hcx, hcy = box_center(head_box)
    return (hcx - body_box[0]) / bw, (hcy - body_box[1]) / bh


def _touches_border_side(box_s: list[float], tol: float = 4.0) -> set[str]:
    sides: set[str] = set()
    if box_s[0] <= tol:
        sides.add("left")
    if box_s[2] >= SCORE_W - tol:
        sides.add("right")
    if box_s[1] <= tol:
        sides.add("top")
    if box_s[3] >= SCORE_H - tol:
        sides.add("bottom")
    return sides


def audit_head_excursions(records: dict[int, dict[str, Any]]) -> None:
    """Layer 5B. Test L [X] R and L [X Y] R independently of eye visibility."""
    groups = {}
    for fi, r in sorted(records.items()):
        if r["head_status"] != "TRUSTED":
            continue
        h, b = r["head_box_score"], r["body_box_score"]
        groups.setdefault(r["segment_id"], []).append(
            (fi, _norm_head_rel_pos(h, b)[0], np.array(box_center(h)), box_diag(h), tuple(b))
        )

    decisions = {}
    for seq in groups.values():
        for count in (1, 2):
            for start in range(1, len(seq) - count):
                left, right = seq[start-1], seq[start+count]
                mid = seq[start:start+count]
                if abs(left[1] - right[1]) >= 0.28 or right[0] - left[0] > 16 * (count + 2):
                    continue
                scale = max(10., (left[3] + right[3]) * 0.5)
                offsets, distances = [], []
                for f, u, center, _, _ in mid:
                    t = (f-left[0]) / (right[0]-left[0])
                    offsets.append(u - ((1-t)*left[1] + t*right[1]))
                    distances.append(float(np.linalg.norm(center - ((1-t)*left[2] + t*right[2]))) / scale)
                if min(map(abs, offsets)) <= 0.35 or offsets[0]*offsets[-1] <= 0:
                    continue
                # A new side sustained beyond the window, or a bird turning back
                # inward at the edge, is independent evidence for a real turn.
                after = seq[start+count+1:start+count+3]
                if len(after) == 2 and all(abs(a[1]-mid[-1][1]) < 0.23 for a in after):
                    continue
                turn = any(records[x[0]].get("border_uturn") for x in mid)
                for a, b in zip([left]+mid, mid+[right]):
                    sides = _touches_border_side(a[4], 5)
                    turn |= ("left" in sides and b[4][2] > a[4][2]+6 or
                             "right" in sides and b[4][0] < a[4][0]-6 or
                             "top" in sides and b[4][3] > a[4][3]+6 or
                             "bottom" in sides and b[4][1] < a[4][1]-6)
                if turn:
                    continue
                hard = min(distances) > 1.2 and np.median(distances) > 1.5
                for (f, *_), du, d in zip(mid, offsets, distances):
                    status = "REJECTED" if hard else "UNCERTAIN"
                    reason = f"layer5b_{count}kf_head_excursion(du={du:.3f},d={d:.3f})"
                    if hard or f not in decisions:
                        decisions[f] = status, reason
    for f, (status, reason) in decisions.items():
        records[f]["head_status"] = status
        records[f]["reasons"].append(reason)


def audit_track_anchors(
    tracks_kf: dict[str, dict[int, dict[str, Any]]],
    body_masks: dict[str, dict[int, np.ndarray]],
    kf_sorted: list[int],
    cw: int,
    ch: int,
    cuts_by_bird: dict[str, list[int] | set[int]] | None = None,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Audit every bird's keyframe head/eye observations.

    Returns audit[bid][fi] = {
      "head_status": "TRUSTED" | "UNCERTAIN" | "REJECTED" | "ABSENT",
      "head_box_crop": list[float] | None,
      "head_box_score": list[float] | None,
      "eye_status": "TRUSTED" | "UNCERTAIN" | "REJECTED" | "ABSENT",
      "eye_points_crop": list[list[float]],
      "eye_points_score": list[list[float]],
      "reasons": list[str],
      "raw_head_box_score": list[float] | None,
    }
    """
    bids = sorted(tracks_kf.keys())
    audit: dict[str, dict[int, dict[str, Any]]] = {bid: {} for bid in bids}

    # Precompute score-plane boxes for all observations
    for bid in bids:
        kmap = tracks_kf[bid]
        cuts = cuts_by_bird.get(bid) if cuts_by_bird else None
        segments = body_segments(body_masks.get(bid, {}), cuts=cuts)
        for fi in sorted(kmap.keys()):
            d = kmap[fi]
            bb_s = crop_box_to_score(d["bird_box"], cw, ch)
            hb_c = d.get("head_box")
            hb_s = crop_box_to_score(hb_c, cw, ch) if hb_c is not None else None
            eps_c = d.get("eye_points") or []
            eps_s = [crop_pt_to_score(p, cw, ch) for p in eps_c]
            audit[bid][fi] = {
                "segment_id": segments.get(fi, -1-fi),
                "eye_occluded_by": d.get("eye_occluded_by") or d.get("eye_reason") or "",
                "pose": d.get("pose") or "",
                "head_status": "TRUSTED" if hb_c is not None else "ABSENT",
                "head_box_crop": hb_c,
                "head_box_score": hb_s,
                "raw_head_box_score": hb_s,
                "body_box_score": bb_s,
                "eye_status": "TRUSTED" if (d.get("eye_visible") and eps_c) else "ABSENT",
                "eye_points_crop": eps_c,
                "eye_points_score": eps_s,
                "reasons": [],
            }

    # --- Layer 1 & 2: Basic geometry, bloat check, and Body-Mask support ---
    for bid in bids:
        kmap = tracks_kf[bid]
        # Compute robust per-bird median head/body area ratio on full-body frames
        ratios = []
        for fi, rec in audit[bid].items():
            hb_s = rec["head_box_score"]
            bb_s = rec["body_box_score"]
            if hb_s is None:
                continue
            bmax = max(bb_s[2] - bb_s[0], bb_s[3] - bb_s[1])
            if bmax >= 45.0:
                ratios.append(box_area(hb_s) / max(1.0, box_area(bb_s)))
        med_ratio = float(np.median(ratios)) if ratios else 0.30

        for fi, rec in audit[bid].items():
            hb_s = rec["head_box_score"]
            bb_s = rec["body_box_score"]
            if hb_s is None:
                continue
            hw, hh = hb_s[2] - hb_s[0], hb_s[3] - hb_s[1]
            if hw < 2.5 or hh < 2.5:
                rec["head_status"] = "REJECTED"
                rec["reasons"].append("tiny_degenerate_head")
                continue
            # Head must largely overlap the bird's body box (allow slight beak protrusion)
            if box_contain_ratio(hb_s, [bb_s[0] - 8, bb_s[1] - 8, bb_s[2] + 8, bb_s[3] + 8]) < 0.35:
                rec["head_status"] = "REJECTED"
                rec["reasons"].append("head_outside_body")
                continue
            # Bloat rejection (e.g., head encompasses whole truncated tail or body)
            ratio = box_area(hb_s) / max(1.0, box_area(bb_s))
            bmax = max(bb_s[2] - bb_s[0], bb_s[3] - bb_s[1])
            if bmax > 55.0 and ratio > 0.68 and med_ratio < 0.45:
                rec["head_status"] = "REJECTED"
                rec["reasons"].append(f"head_bloat_ratio={ratio:.2f}_vs_med={med_ratio:.2f}")
                continue
            # Body mask pixel support inside head box
            bm = body_masks.get(bid, {}).get(fi)
            if bm is not None and bm.any():
                sup = mask_support_in_box(bm, hb_s)
                if sup < 0.08:
                    rec["head_status"] = "REJECTED"
                    rec["reasons"].append(f"low_body_mask_support={sup:.2f}")
                    continue

    # Layer 4: cross-bird ownership.
    if len(bids) >= 2:
        for fi in kf_sorted:
            active = [
                bid for bid in bids
                if fi in audit[bid] and audit[bid][fi]["head_status"] == "TRUSTED" and audit[bid][fi]["head_box_score"] is not None
            ]
            if len(active) < 2:
                continue
            for i in range(len(active)):
                for j in range(i + 1, len(active)):
                    b1, b2 = active[i], active[j]
                    r1, r2 = audit[b1][fi], audit[b2][fi]
                    h1, h2 = r1["head_box_score"], r2["head_box_score"]
                    if h1 is None or h2 is None:
                        continue
                    hiou = box_iou(h1, h2)
                    eye_dup = False
                    if r1["eye_points_score"] and r2["eye_points_score"]:
                        e1, e2 = r1["eye_points_score"][0], r2["eye_points_score"][0]
                        ed = math.hypot(e1[0] - e2[0], e1[1] - e2[1])
                        min_hd = min(box_diag(h1), box_diag(h2))
                        if ed < max(3.5, 0.20 * min_hd):
                            eye_dup = True
                    if hiou > 0.60 or eye_dup:
                        # Decide owner via temporal motion prediction from non-overlapping neighbor keyframes!
                        err1 = _neighbor_motion_error(audit[b1], fi, h1)
                        err2 = _neighbor_motion_error(audit[b2], fi, h2)
                        if err1 + 4.0 < err2:
                            r2["head_status"] = "REJECTED"
                            r2["eye_status"] = "REJECTED"
                            r2["reasons"].append(f"duplicate_head_belongs_to_{b1}(hiou={hiou:.2f})")
                        elif err2 + 4.0 < err1:
                            r1["head_status"] = "REJECTED"
                            r1["eye_status"] = "REJECTED"
                            r1["reasons"].append(f"duplicate_head_belongs_to_{b2}(hiou={hiou:.2f})")
                        else:
                            # Truly ambiguous overlap -> neither initializes Head SAM at this frame!
                            r1["head_status"] = "UNCERTAIN"
                            r2["head_status"] = "UNCERTAIN"
                            r1["reasons"].append(f"ambiguous_crossing_head_overlap_{b2}")
                            r2["reasons"].append(f"ambiguous_crossing_head_overlap_{b1}")

    # --- Layer 3 & 5: Outbound Exit / Pre-Dive Tail-Hallucination & Relative-Position Flip Check ---
    for bid in bids:
        f_list = sorted(audit[bid].keys())
        # Build list of clean interior keyframes (not touching border and followed/preceded by bird)
        trusted_fs = [f for f in f_list if audit[bid][f]["head_status"] == "TRUSTED"]
        if len(trusted_fs) < 3:
            continue

        # Check each frame against its trusted history (lookback up to 4 trusted kfs)
        for idx_f, fi in enumerate(f_list):
            rec = audit[bid][fi]
            if rec["head_status"] != "TRUSTED":
                continue
            hb_s = rec["head_box_score"]
            bb_s = rec["body_box_score"]
            assert hb_s is not None
            u_cur, v_cur = _norm_head_rel_pos(hb_s, bb_s)
            hcx, hcy = box_center(hb_s)

            # Gather up to 3 recent trusted anchors strictly before fi (in same contiguous segment!)
            prev_ts = [
                pf for pf in f_list[:idx_f]
                if audit[bid][pf]["head_status"] == "TRUSTED" and (fi - pf) <= 48
                and audit[bid][pf]["segment_id"] == rec["segment_id"]
            ][-3:]
            # Gather next trusted anchor after fi
            next_ts = [
                nf for nf in f_list[idx_f + 1 :]
                if audit[bid][nf]["head_status"] == "TRUSTED" and (nf - fi) <= 48
                and audit[bid][nf]["segment_id"] == rec["segment_id"]
            ][:2]

            # Is next keyframe empty (e.g. dive/occlusion right after fi)?
            next_kf = min((k for k in kf_sorted if k > fi), default=None)
            next_kf_empty = (next_kf is not None) and (next_kf not in audit[bid])
            prev_kf = max((k for k in kf_sorted if k < fi), default=None)
            if next_kf in audit[bid] and audit[bid][next_kf]["segment_id"] != rec["segment_id"]:
                next_kf = None
            if prev_kf in audit[bid] and audit[bid][prev_kf]["segment_id"] != rec["segment_id"]:
                prev_kf = None

            if len(prev_ts) >= 2:
                prev_us = [_norm_head_rel_pos(audit[bid][pf]["head_box_score"], audit[bid][pf]["body_box_score"])[0] for pf in prev_ts]
                prev_hxs = [box_center(audit[bid][pf]["head_box_score"])[0] for pf in prev_ts]
                prev_hys = [box_center(audit[bid][pf]["head_box_score"])[1] for pf in prev_ts]
                med_u = float(np.median(prev_us))
                vx = (prev_hxs[-1] - prev_hxs[0]) / max(1.0, float(prev_ts[-1] - prev_ts[0]))
                pred_hx = prev_hxs[-1] + vx * float(fi - prev_ts[-1])
                pred_hy = prev_hys[-1] + ((prev_hys[-1] - prev_hys[0]) / max(1.0, float(prev_ts[-1] - prev_ts[0]))) * float(fi - prev_ts[-1])

                # Check A: Outbound border exit -> predicted head is ALREADY outside frame,
                # while body touches that border AND Qwen flipped head to opposite end of body!
                # Guard: if body expands back inward at this/next keyframe, the bird did a border U-turn!
                b_sides = _touches_border_side(bb_s, tol=5.0)
                exiting_right = (pred_hx > SCORE_W - 6.0) and ("right" in b_sides) and (vx > 0.6)
                exiting_left = (pred_hx < 6.0) and ("left" in b_sides) and (vx < -0.6)
                is_border_uturn = False
                if exiting_left:
                    if (next_kf is not None and next_kf in audit[bid] and audit[bid][next_kf]["body_box_score"][2] > bb_s[2] + 6.0):
                        is_border_uturn = True
                    elif prev_ts and bb_s[2] > audit[bid][prev_ts[-1]]["body_box_score"][2] + 6.0:
                        is_border_uturn = True
                elif exiting_right:
                    if (next_kf is not None and next_kf in audit[bid] and audit[bid][next_kf]["body_box_score"][0] < bb_s[0] - 6.0):
                        is_border_uturn = True
                    elif prev_ts and bb_s[0] < audit[bid][prev_ts[-1]]["body_box_score"][0] - 6.0:
                        is_border_uturn = True
                rec["border_uturn"] = is_border_uturn
                flipped_lr = abs(u_cur - med_u) > 0.42
                if (exiting_right or exiting_left) and (not is_border_uturn) and (flipped_lr or rec["eye_status"] == "ABSENT"):
                    # If predicted head center is well outside image (> 4px past edge), reject tail head!
                    if (exiting_right and (pred_hx > SCORE_W + 4.0 or u_cur < 0.55)) or (
                        exiting_left and (pred_hx < -4.0 or u_cur > 0.45)
                    ):
                        rec["head_status"] = "REJECTED"
                        rec["eye_status"] = "REJECTED"
                        rec["reasons"].append(f"outbound_exit_tail_hallucination(pred_hx={pred_hx:.1f},u={u_cur:.2f},med_u={med_u:.2f})")
                        continue

                # Check B: Pre-dive / pre-occlusion tail-flip hallucination
                # Right before an empty gap (dive/occlusion), head flips to opposite side of body & loses eye!
                if next_kf_empty and flipped_lr and rec["eye_status"] == "ABSENT":
                    rec["head_status"] = "REJECTED"
                    rec["reasons"].append(f"pre_gap_tail_flip_hallucination(u={u_cur:.2f},med_u={med_u:.2f})")
                    continue

                # Check C: Isolated late/terminal keyframe after an H=None keyframe that jumps/flips
                if not next_ts and prev_kf is not None and prev_kf in audit[bid]:
                    if audit[bid][prev_kf]["head_status"] in ("ABSENT", "REJECTED"):
                        prev_diag = box_diag(audit[bid][prev_ts[-1]]["head_box_score"])
                        jump_d = math.hypot(hcx - pred_hx, hcy - pred_hy)
                        if (flipped_lr or jump_d > max(28.0, 1.4 * prev_diag)) and rec["eye_status"] == "ABSENT":
                            rec["head_status"] = "REJECTED"
                            rec["reasons"].append(f"post_absent_tail_hallucination(jump={jump_d:.1f},u={u_cur:.2f})")
                            continue

    # Layer 5B reads frozen snapshots and commits all overlapping decisions together.
    for records in audit.values():
        audit_head_excursions(records)

    # Independent cleanup, including early exits in geometry, ownership and exit checks.
    for records in audit.values():
        for rec in records.values():
            if rec["head_status"] != "TRUSTED":
                if rec["eye_status"] == "TRUSTED":
                    rec["reasons"].append("eye_dropped_because_head_untrusted")
                rec["eye_status"] = "REJECTED"

    # --- Layer 6: Eye Consistency Audit ---
    for bid in bids:
        eye_fs = [
            fi for fi in sorted(audit[bid].keys())
            if audit[bid][fi]["head_status"] == "TRUSTED"
            and audit[bid][fi]["eye_status"] == "TRUSTED"
            and audit[bid][fi]["eye_points_score"]
        ]
        if len(eye_fs) < 3:
            continue
        # Compute normalized eye position (eu, ev) inside each trusted head box
        rel_uvs: dict[int, list[tuple[float, float]]] = {}
        for fi in eye_fs:
            hb = audit[bid][fi]["head_box_score"]
            hw, hh = max(1.0, hb[2] - hb[0]), max(1.0, hb[3] - hb[1])
            rel_uvs[fi] = [((ep[0] - hb[0]) / hw, (ep[1] - hb[1]) / hh) for ep in audit[bid][fi]["eye_points_score"]]

        # For single-eye frames (dominant case), check consistency against neighboring 2-4 frames!
        for idx_e, fi in enumerate(eye_fs):
            if len(rel_uvs[fi]) != 1:
                continue
            eu, ev = rel_uvs[fi][0]
            neighbors = [
                eye_fs[j] for j in range(max(0, idx_e - 2), min(len(eye_fs), idx_e + 3))
                if audit[bid][eye_fs[j]]["segment_id"] == audit[bid][fi]["segment_id"]
                and j != idx_e and abs(eye_fs[j] - fi) <= 48 and len(rel_uvs[eye_fs[j]]) == 1
            ]
            if len(neighbors) < 2:
                continue
            nu = [rel_uvs[nf][0][0] for nf in neighbors]
            nv = [rel_uvs[nf][0][1] for nf in neighbors]
            med_u, med_v = float(np.median(nu)), float(np.median(nv))
            # Check that neighbors themselves are tight (same head pose, NOT a head turn!)
            spread = max(float(np.ptp(nu)), float(np.ptp(nv)))
            dev = math.hypot(eu - med_u, ev - med_v)
            if spread < 0.18 and dev > 0.26:
                audit[bid][fi]["eye_status"] = "REJECTED"
                audit[bid][fi]["reasons"].append(f"eye_rel_pos_outlier_beak_jump(uv=({eu:.2f},{ev:.2f}),med=({med_u:.2f},{med_v:.2f}))")

    return audit


def _neighbor_motion_error(bid_audit: dict[int, dict[str, Any]], fi: int, cand_h: list[float]) -> float:
    """Predict head center at fi from closest trusted before/after keyframes and return L2 error."""
    segment = bid_audit[fi]["segment_id"]
    bid_audit = {f: r for f, r in bid_audit.items() if r["segment_id"] == segment}
    cx, cy = box_center(cand_h)
    prevs = [f for f in sorted(bid_audit.keys()) if f < fi and bid_audit[f]["head_status"] == "TRUSTED" and bid_audit[f]["head_box_score"] is not None]
    nexts = [f for f in sorted(bid_audit.keys()) if f > fi and bid_audit[f]["head_status"] == "TRUSTED" and bid_audit[f]["head_box_score"] is not None]
    if prevs and nexts:
        fp, fn = prevs[-1], nexts[0]
        p1 = box_center(bid_audit[fp]["head_box_score"])
        p2 = box_center(bid_audit[fn]["head_box_score"])
        alpha = float(fi - fp) / max(1.0, float(fn - fp))
        px = p1[0] + alpha * (p2[0] - p1[0])
        py = p1[1] + alpha * (p2[1] - p1[1])
        return math.hypot(cx - px, cy - py)
    if len(prevs) >= 2:
        f1, f2 = prevs[-2], prevs[-1]
        p1, p2 = box_center(bid_audit[f1]["head_box_score"]), box_center(bid_audit[f2]["head_box_score"])
        dt = max(1.0, float(f2 - f1))
        px = p2[0] + (p2[0] - p1[0]) / dt * float(fi - f2)
        py = p2[1] + (p2[1] - p1[1]) / dt * float(fi - f2)
        return math.hypot(cx - px, cy - py)
    if prevs:
        p = box_center(bid_audit[prevs[-1]]["head_box_score"])
        return math.hypot(cx - p[0], cy - p[1])
    if nexts:
        p = box_center(bid_audit[nexts[0]]["head_box_score"])
        return math.hypot(cx - p[0], cy - p[1])
    return 999.0
