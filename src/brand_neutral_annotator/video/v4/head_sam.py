"""Stage 2B: Independent High-Resolution ROI SAM 2.1 Large Head Tracker.

Directly fixes head exit-delay, dive-submergence delay, tail-lock, and crossing head-steal:
  - Seeded EXCLUSIVELY from TRUSTED head anchors passed by Stage 1.5 (never poisoned by tail hallucinations!).
  - Runs in an independent SAM 2.1 Video session on a cropped high-resolution ROI around the bird's
    body/head trajectory inside each contiguous visible segment, preserving fine pixel resolution for
    small/fast heads without downscaling the whole frame to 576x384!
  - Tracks head pixel mask cleanly into exit/dive/occlusion boundaries so head_mask naturally drops to 0 px
    the EXACT frame the head disappears while Body SAM keeps tracking the remaining rump/tail -> exact B!
  - Computes per-frame head mask support metrics (R_HB, pix, ratio_vs_anchor, bbox_s) for Stage 3B fusion.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from .body_sam import Sam2ModelHost
from .config import AUDIT_VERSION, HEAD_CACHE_VERSION, HEAD_SAM_CONFIG, SCORE_H, SCORE_W
from .cache_io import digest, mask_metadata, save_masks
from .geometry import (
    box_area,
    box_center,
    box_diag,
    crop_box_to_score,
    head_mask_body_support,
    load_masks_npz,
    mask_score_to_bbox_and_polys,
    score_box_to_crop,
)


def head_cache_key(body_meta, audit, cuts_by_bird=None):
    anchors = {bid: [(fi, r["head_box_crop"]) for fi, r in sorted(records.items())
                     if r["head_status"] == "TRUSTED" and r["head_box_crop"] is not None]
               for bid, records in audit.items()}
    cuts_norm = {b: sorted(int(c) for c in cs) for b, cs in sorted((cuts_by_bird or {}).items()) if cs}
    return {"head_cache_version": HEAD_CACHE_VERSION, "audit_version": AUDIT_VERSION,
            "body_hash": digest(body_meta), "cuts_hash": digest(cuts_norm),
            "trusted_head_anchors_hash": digest(anchors),
            "sam_config": dict(HEAD_SAM_CONFIG)}


def save_head_cache(path, data, key):
    masks = {bid: {f: r["mask_s"] for f, r in rows.items()} for bid, rows in data.items()}
    rows = {bid: {str(f): {k: v for k, v in r.items() if k != "mask_s"}
                  for f, r in frames.items()} for bid, frames in data.items()}
    return save_masks(path, masks, key, frames=rows)


def load_head_cache(path, key, *, with_masks=True):
    meta = mask_metadata(path, key)
    if meta is None or "frames" not in meta:
        return None
    masks = load_masks_npz(path) if with_masks else {}
    rows = {}
    for bid, entries in meta["frames"].items():
        rows[bid] = {}
        for k, rec in entries.items():
            f = int(k)
            if with_masks:
                m = masks.get(bid, {}).get(f)
                if m is None and rec["pix"] > 0:
                    return None
                rec["mask_s"] = m if m is not None else np.zeros((int(SCORE_H), int(SCORE_W)), bool)
            rows[bid][f] = rec
    return rows


def _split_head_segments(
    trusted_head_anchors: list[tuple[int, list[float]]],
    body_masks_bird: dict[int, np.ndarray],
    all_kfs: list[int],
    n_frames: int,
    cuts: set[int] | list[int] | None = None,
) -> list[tuple[int, int, list[tuple[int, list[float]]]]]:
    """Group TRUSTED head anchors into contiguous body-visible segments.

    Breaks whenever body_masks_bird has >= 2 consecutive missing frames OR crosses an explicit cut.
    """
    if not trusted_head_anchors:
        return []
    cut_set = {int(c) for c in cuts} if cuts else set()
    groups: list[list[tuple[int, list[float]]]] = [[trusted_head_anchors[0]]]
    for prev, cur in zip(trusted_head_anchors, trusted_head_anchors[1:]):
        f1, _ = prev
        f2, _ = cur
        max_gap = run = 0
        crossed_cut = any(f1 < c <= f2 for c in cut_set)
        for f in range(f1, f2 + 1):
            m = body_masks_bird.get(f)
            if m is None or not m.any():
                run += 1
                max_gap = max(max_gap, run)
            else:
                run = 0
        if max_gap >= 2 or crossed_cut:
            groups.append([cur])
        else:
            groups[-1].append(cur)

    # Compute exact contiguous body-visible span [s_start, s_end] containing each anchor group
    segs: list[tuple[int, int, list[tuple[int, list[float]]]]] = []
    for grp in groups:
        f_first, f_last = grp[0][0], grp[-1][0]
        s_start = f_first
        while s_start > 0:
            if s_start in cut_set:
                break
            m_prev = body_masks_bird.get(s_start - 1)
            if m_prev is not None and m_prev.any():
                s_start -= 1
            else:
                break
        s_end = f_last
        while s_end < n_frames - 1:
            if (s_end + 1) in cut_set:
                break
            m_next = body_masks_bird.get(s_end + 1)
            if m_next is not None and m_next.any():
                s_end += 1
            else:
                break
        segs.append((s_start, s_end, grp))
    return segs


def _compute_window_roi_crop(
    body_masks_bird: dict[int, np.ndarray],
    anchor_box_crop: list[float],
    w_start: int,
    w_end: int,
    cw: int,
    ch: int,
) -> tuple[int, int, int, int]:
    """Compute a fixed high-resolution square-ish ROI covering the bird's motion across [w_start, w_end]."""
    xs1, ys1, xs2, ys2 = [anchor_box_crop[0]], [anchor_box_crop[1]], [anchor_box_crop[2]], [anchor_box_crop[3]]
    for f in range(w_start, w_end + 1):
        bm = body_masks_bird.get(f)
        if bm is None or not bm.any():
            continue
        bb_s, _, _ = mask_score_to_bbox_and_polys(bm)
        if bb_s is not None:
            bc = score_box_to_crop(bb_s, cw, ch)
            xs1.append(bc[0])
            ys1.append(bc[1])
            xs2.append(bc[2])
            ys2.append(bc[3])

    x1, y1, x2, y2 = min(xs1), min(ys1), max(xs2), max(ys2)
    h_diag = max(60.0, box_diag(anchor_box_crop))
    pad = max(48.0, 0.45 * h_diag)
    rx1 = max(0, int(math.floor(x1 - pad)))
    ry1 = max(0, int(math.floor(y1 - pad)))
    rx2 = min(cw, int(math.ceil(x2 + pad)))
    ry2 = min(ch, int(math.ceil(y2 + pad)))

    # Enforce minimum ROI size >= 240 px so SAM has clean local context
    min_side = 240
    if (rx2 - rx1) < min_side:
        cx = 0.5 * (rx1 + rx2)
        rx1 = max(0, int(round(cx - min_side / 2)))
        rx2 = min(cw, rx1 + min_side)
        rx1 = max(0, rx2 - min_side)
    if (ry2 - ry1) < min_side:
        cy = 0.5 * (ry1 + ry2)
        ry1 = max(0, int(round(cy - min_side / 2)))
        ry2 = min(ch, ry1 + min_side)
        ry1 = max(0, ry2 - min_side)
    return rx1, ry1, rx2, ry2


@torch.inference_mode()
def track_head_roi_sam2(
    host: Sam2ModelHost,
    frames_rgb: list[np.ndarray],
    body_masks: dict[str, dict[int, np.ndarray]],
    anchor_audit: dict[str, dict[int, dict[str, Any]]],
    all_kfs: list[int],
    roi_net_size: int = HEAD_SAM_CONFIG["roi_net_size"],
    cuts_by_bird: dict[str, list[int] | set[int]] | None = None,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Run independent Head SAM 2.1 Large on cropped ROIs for every bird using ONLY TRUSTED head anchors.

    Returns head_sam[bid][fi] = {
      "mask_s": np.ndarray (256, 384) bool,
      "bbox_s": list[float] | None,
      "pix": int,
      "r_hb": float,        # fraction of head mask inside dilated body mask
      "area_ratio": float,  # ratio of current head mask pixels vs anchor head mask pixels
      "anchor_f": int,      # which trusted anchor produced this estimate
      "anchor_dist": int,
    }
    """
    n_frames = len(frames_rgb)
    ch, cw = frames_rgb[0].shape[:2]
    out_h, out_w = int(SCORE_H), int(SCORE_W)
    results: dict[str, dict[int, dict[str, Any]]] = {bid: {} for bid in sorted(body_masks.keys())}

    for bid in sorted(body_masks.keys()):
        b_masks = body_masks[bid]
        b_audit = anchor_audit.get(bid, {})
        trusted = [
            (fi, rec["head_box_crop"])
            for fi, rec in sorted(b_audit.items())
            if rec["head_status"] == "TRUSTED" and rec["head_box_crop"] is not None
        ]
        if not trusted:
            continue

        cuts = cuts_by_bird.get(bid) if cuts_by_bird else None
        segs = _split_head_segments(trusted, b_masks, all_kfs, n_frames, cuts=cuts)
        for s_start, s_end, grp in segs:
            # Select head anchors: every 16-32 frames (always keep first, last, and any scale/pose jump)
            # Keep every anchor when segment is short or head is small/fast (< 30 px score diag)
            med_h_diag = float(np.median([box_diag(crop_box_to_score(b, cw, ch)) for _, b in grp]))
            stride_gap = 16 if med_h_diag < 28.0 else 32
            selected: list[tuple[int, list[float]]] = [grp[0]]
            for a in grp[1:-1]:
                pf, pb = selected[-1]
                cf, cb = a
                ar = max(box_area(cb) / max(1.0, box_area(pb)), box_area(pb) / max(1.0, box_area(cb)))
                if (cf - pf) >= stride_gap or ar >= 1.45:
                    selected.append(a)
            if grp[-1][0] != selected[-1][0]:
                selected.append(grp[-1])

            # Run overlapping windows (each anchor propagates slightly past midpoint to allow consistency check!)
            per_frame_cands: dict[int, list[dict[str, Any]]] = {}

            for ai, (af, abox) in enumerate(selected):
                # Ownership window with +4f overlap on interior boundaries for smooth agreement checking
                mid_l = s_start if ai == 0 else (selected[ai - 1][0] + af) // 2
                mid_r = s_end if ai == len(selected) - 1 else (af + selected[ai + 1][0]) // 2
                w_start = max(s_start, mid_l - (4 if ai > 0 else 0))
                w_end = min(s_end, mid_r + (4 if ai < len(selected) - 1 else 0))
                w_start = max(s_start, min(w_start, af))
                w_end = min(s_end, max(w_end, af))
                if w_end < w_start:
                    continue

                rx1, ry1, rx2, ry2 = _compute_window_roi_crop(b_masks, abox, w_start, w_end, cw, ch)
                rw, rh = rx2 - rx1, ry2 - ry1
                # Keep aspect ratio <= 384/448 max side for fast, sharp SAM 2.1 ROI inference
                scale_roi = float(roi_net_size) / float(max(rw, rh))
                net_w = max(64, int(round(rw * scale_roi / 16.0)) * 16)
                net_h = max(64, int(round(rh * scale_roi / 16.0)) * 16)
                sx_r = net_w / float(rw)
                sy_r = net_h / float(rh)

                sub_pil = [
                    Image.fromarray(frames_rgb[f][ry1:ry2, rx1:rx2]).resize((net_w, net_h), Image.Resampling.BILINEAR)
                    for f in range(w_start, w_end + 1)
                ]
                local_af = af - w_start
                sbox = [
                    max(0.0, (abox[0] - rx1) * sx_r),
                    max(0.0, (abox[1] - ry1) * sy_r),
                    min(float(net_w), (abox[2] - rx1) * sx_r),
                    min(float(net_h), (abox[3] - ry1) * sy_r),
                ]

                session = host.processor.init_video_session(
                    video=sub_pil,
                    inference_device=host.device,
                    inference_state_device="cpu",
                    video_storage_device="cpu",
                    max_vision_features_cache_size=len(sub_pil),
                    dtype=host.dtype,
                )
                host.processor.add_inputs_to_inference_session(
                    inference_session=session,
                    frame_idx=local_af,
                    obj_ids=1,
                    input_boxes=[[sbox]],
                )

                # Collect raw masks in score plane for this window
                win_masks: dict[int, np.ndarray] = {}
                for reverse in (False, True):
                    if reverse and local_af == 0:
                        continue
                    for out in host.model.propagate_in_video_iterator(
                        inference_session=session, start_frame_idx=local_af, reverse=reverse
                    ):
                        gf = w_start + int(out.frame_idx)
                        if gf in win_masks:
                            continue
                        # Map ROI mask -> exact score-plane (256, 384) coordinates!
                        roi_m = host.processor.post_process_masks(
                            [out.pred_masks.float()], original_sizes=[(rh, rw)], binarize=True
                        )[0][0, 0].float().cpu().numpy() > 0
                        full_score_m = np.zeros((out_h, out_w), dtype=bool)
                        if roi_m.any():
                            # Map ROI box [rx1..rx2, ry1..ry2] into score plane [sx1..sx2, sy1..sy2]
                            sx1 = max(0, int(math.floor(rx1 * SCORE_W / cw)))
                            sy1 = max(0, int(math.floor(ry1 * SCORE_H / ch)))
                            sx2 = min(out_w, int(math.ceil(rx2 * SCORE_W / cw)))
                            sy2 = min(out_h, int(math.ceil(ry2 * SCORE_H / ch)))
                            if sx2 > sx1 and sy2 > sy1:
                                resized = cv2.resize(
                                    roi_m.astype(np.uint8),
                                    (sx2 - sx1, sy2 - sy1),
                                    interpolation=cv2.INTER_NEAREST,
                                ) > 0
                                full_score_m[sy1:sy2, sx1:sx2] = resized
                        win_masks[gf] = full_score_m

                del session, sub_pil
                torch.cuda.empty_cache()

                # Anchor reference pixel count on frame af
                anc_m = win_masks.get(af)
                anc_pix = max(8, int(anc_m.sum()) if anc_m is not None else int(box_area(crop_box_to_score(abox, cw, ch)) * 0.6))

                for gf, hm in win_masks.items():
                    pix = int(hm.sum())
                    bm = b_masks.get(gf)
                    r_hb = head_mask_body_support(hm, bm, dilate_px=3) if (pix > 0 and bm is not None) else 0.0
                    hb_s, _, _ = mask_score_to_bbox_and_polys(hm) if pix >= 4 else (None, [], pix)
                    per_frame_cands.setdefault(gf, []).append(
                        {
                            "mask_s": hm,
                            "bbox_s": hb_s,
                            "pix": pix,
                            "r_hb": r_hb,
                            "area_ratio": float(pix) / float(anc_pix),
                            "anchor_f": af,
                            "anchor_dist": abs(gf - af),
                            "anchor_box_s": crop_box_to_score(abox, cw, ch),
                        }
                    )

            # Resolve overlapping window candidates cleanly (prefer closer valid candidate with high R_HB & non-bloated area!)
            for gf, clist in per_frame_cands.items():
                if len(clist) == 1:
                    results[bid][gf] = clist[0]
                else:
                    def _cand_score(c: dict[str, Any]) -> tuple[int, float]:
                        ok = (c["pix"] >= 4) and (c["r_hb"] >= 0.45) and (c["area_ratio"] <= 2.8)
                        return (1 if ok else 0, -float(c["anchor_dist"]))
                    results[bid][gf] = max(clist, key=_cand_score)

    return results
