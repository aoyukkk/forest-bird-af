"""Local GPU-accelerated atomic segment operations for Video-AF Studio (R / P / B / X / I).

Provides fast, isolated, non-destructive segment retracking that NEVER overwrites other birds,
NEVER touches untouched segments, and returns clean frame-override dicts ready for interval Undo/Redo!
"""
from __future__ import annotations

import math
import threading
from typing import Any

import numpy as np

from .fusion import raw_eye_to_score, severe_border_clip, validate_eye_candidate
from .config import OPEN_ROOT, SCORE_H, SCORE_W
from .geometry import (
    box_area,
    crop_box_to_score,
    fit_robust_translation_scale,
    load_clip_center_3_2,
    load_masks_npz,
    mask_score_to_bbox_and_polys,
    score_box_to_crop,
    score_pt_to_crop,
)
from .head_sam import track_head_roi_sam2
from .point_tracker import CoTracker3ContinuousTracker, sample_interior_head_points

_GPU_LOCK = threading.Lock()


def infer_state_from_inst(inst: list[dict[str, Any]]) -> str:
    if any((b.get("e") or []) for b in inst):
        return "E"
    if any(b.get("h") is not None for b in inst):
        return "H"
    if any(b.get("b") is not None for b in inst):
        return "B"
    return "N"


def retrack_head_segment_local(
    video_path,
    bird_id: str,
    anchor_f: int,
    anchor_head_score: list[float],
    seg_start: int,
    seg_end: int,
    base_frames: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Re-track ONE bird's head box over [seg_start..seg_end] from a single human-locked head box at anchor_f.

    Uses local RTX-4080 CoTracker3 continuous multi-point interior tracking (fast ~2-3s, low VRAM)
    guided by the existing body box boundaries (without ever clamping onto a headless tail!).
    Returns {str(fi): {"s": state, "inst": [...], "c": False, "overridden": True}} for fi in [seg_start..seg_end].
    """
    with _GPU_LOCK:
        frames_rgb, vmeta = load_clip_center_3_2(video_path)
        cw, ch = vmeta["crop_size"]
        sub_frames = frames_rgb[seg_start : seg_end + 1]
        local_af = anchor_f - seg_start
        anchor_crop = score_box_to_crop(anchor_head_score, cw, ch)
        src_pts = sample_interior_head_points(anchor_crop, None, None, cw, ch)
        queries = [(local_af, px, py) for px, py in src_pts]

        cotr = CoTracker3ContinuousTracker("cuda")
        try:
            tr, vp = cotr.track_points_continuous(sub_frames, queries, add_support_grid=True)
        finally:
            cotr.close()

    src_arr = np.asarray(src_pts, dtype=np.float64)
    sx, sy = SCORE_W / float(cw), SCORE_H / float(ch)
    overrides: dict[str, dict[str, Any]] = {}

    for li, fi in enumerate(range(seg_start, seg_end + 1)):
        f_orig = base_frames[fi]
        new_inst = []
        for b in f_orig["inst"]:
            b_copy = {
                "id": b["id"],
                "severe_border_clip": bool(b.get("severe_border_clip")),
                "eye_occluded": bool(b.get("eye_occluded")),
                "b": list(b["b"]) if b.get("b") else None,
                "h": list(b["h"]) if b.get("h") else None,
                "e": [list(p) for p in (b.get("e") or [])],
                "p": b.get("p") or [],
            }
            if b_copy["id"] == bird_id:
                r_in = 1.0
                if fi == anchor_f:
                    b_copy["h"] = [round(float(v), 2) for v in anchor_head_score]
                else:
                    vis_vals = vp[li]
                    dst_arr = tr[li].astype(np.float64)
                    ok = (vis_vals >= 0.48) & np.isfinite(dst_arr).all(axis=1)
                    if int(ok.sum()) >= max(1, int(math.ceil(0.4 * len(src_pts)))):
                        shift, scale, _ = fit_robust_translation_scale(src_arr[ok], dst_arr[ok], vis_vals[ok])
                        raw_c = [
                            float(shift[0] + scale * anchor_crop[0]),
                            float(shift[1] + scale * anchor_crop[1]),
                            float(shift[0] + scale * anchor_crop[2]),
                            float(shift[1] + scale * anchor_crop[3]),
                        ]
                        raw_s = [raw_c[0] * sx, raw_c[1] * sy, raw_c[2] * sx, raw_c[3] * sy]
                        # Measure in-frame fraction BEFORE clamping (auto-vanish on exit!)
                        ix1, iy1 = max(0.0, raw_s[0]), max(0.0, raw_s[1])
                        ix2, iy2 = min(SCORE_W, raw_s[2]), min(SCORE_H, raw_s[3])
                        r_in = (max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)) / max(1e-6, box_area(raw_s))
                        if r_in >= 0.22 and (ix2 - ix1) >= 3.0 and (iy2 - iy1) >= 3.0:
                            b_copy["h"] = [round(ix1, 2), round(iy1, 2), round(ix2, 2), round(iy2, 2)]
                        else:
                            b_copy["h"] = None
                            b_copy["e"] = []
                    else:
                        b_copy["h"] = None
                        b_copy["e"] = []
                # Filter any existing eyes to stay strictly inside updated head box (E => H invariant!)
                if b_copy["h"] is None:
                    b_copy["e"] = []
                elif b_copy["e"]:
                    hb = b_copy["h"]
                    severe = b_copy["severe_border_clip"] or severe_border_clip(hb, ct={"r_in": r_in}, reference=anchor_head_score)
                    b_copy["e"] = [ep for ep in b_copy["e"]
                                   if validate_eye_candidate(ep, hb, severe_clip=severe, occluded=b_copy["eye_occluded"])]
            new_inst.append(b_copy)

        overrides[str(fi)] = {
            "s": infer_state_from_inst(new_inst),
            "inst": new_inst,
            "c": False,
            "overridden": True,
        }
    return overrides


def retrack_eye_segment_local(
    video_path,
    bird_id: str,
    anchor_f: int,
    anchor_eyes_score: list[list[float]],
    seg_start: int,
    seg_end: int,
    base_frames: list[dict[str, Any]],
    replace_all_eyes: bool = True,
) -> dict[str, dict[str, Any]]:
    """Bidirectionally track 1 or 2 human-clicked eye pupils over [seg_start..seg_end] via continuous CoTracker3.

    Strictly enforces E => H (stops automatically when head is None or vis_prob < 0.52).
    """
    with _GPU_LOCK:
        frames_rgb, vmeta = load_clip_center_3_2(video_path)
        cw, ch = vmeta["crop_size"]
        sub_frames = frames_rgb[seg_start : seg_end + 1]
        local_af = anchor_f - seg_start
        queries = []
        for ep_s in anchor_eyes_score[:2]:
            ec = score_pt_to_crop(ep_s, cw, ch)
            queries.append((local_af, ec[0], ec[1]))

        cotr = CoTracker3ContinuousTracker("cuda")
        try:
            tr, vp = cotr.track_points_continuous(sub_frames, queries, add_support_grid=True)
        finally:
            cotr.close()

    overrides: dict[str, dict[str, Any]] = {}
    heads = {f: next((b.get("h") for b in base_frames[f]["inst"] if b["id"] == bird_id and b.get("b")), None)
             for f in range(seg_start, seg_end+1)}
    for li, fi in enumerate(range(seg_start, seg_end + 1)):
        f_orig = base_frames[fi]
        new_inst = []
        for b in f_orig["inst"]:
            b_copy = {
                "id": b["id"],
                "severe_border_clip": bool(b.get("severe_border_clip")),
                "eye_occluded": bool(b.get("eye_occluded")),
                "b": list(b["b"]) if b.get("b") else None,
                "h": list(b["h"]) if b.get("h") else None,
                "e": [list(p) for p in (b.get("e") or [])],
                "p": b.get("p") or [],
            }
            if b_copy["id"] == bird_id:
                hb = b_copy.get("h")
                lo, hi = sorted((fi, anchor_f))
                if hb is None or any(heads[k] is None for k in range(lo, hi+1)):
                    b_copy["e"] = []
                else:
                    severe = b_copy["severe_border_clip"] or severe_border_clip(hb, reference=heads[anchor_f])
                    tracked_pts = []
                    for qi in range(len(queries)):
                        if not float(vp[li, qi]) >= 0.52:
                            continue
                        es = raw_eye_to_score(tuple(map(float, tr[li, qi])), cw, ch)
                        if validate_eye_candidate(es, hb, severe_clip=severe, occluded=b_copy["eye_occluded"],
                                                  directly_verified=fi == anchor_f):
                            tracked_pts.append(es)
                    if replace_all_eyes:
                        b_copy["e"] = tracked_pts
                    else:
                        # Append non-duplicate eye (e.g. adding 2nd eye without erasing 1st eye!)
                        merged = [p for p in b_copy["e"] if validate_eye_candidate(p, hb, severe_clip=severe, occluded=b_copy["eye_occluded"])]
                        for tp in tracked_pts:
                            if all(math.hypot(tp[0] - p[0], tp[1] - p[1]) >= 3.0 for p in merged):
                                merged.append(tp)
                        b_copy["e"] = merged[:2]
            new_inst.append(b_copy)

        overrides[str(fi)] = {
            "s": infer_state_from_inst(new_inst),
            "inst": new_inst,
            "c": False,
            "overridden": True,
        }
    return overrides
