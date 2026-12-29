"""Stage 2A (v4.2): Multi-bird Hungarian tracklets, seamless SAM 2.1 Large Body propagation,
and physics-grounded strictly-idempotent ghost filtering with raw/clean cache separation.

Zero video-ID hardcoding! Key v4.2 upgrades over v4.1:
  - Separates raw multi-source SAM candidates (body_masks_raw/) from filtered clean masks (body_masks/),
    enabling 0-GPU-second filter iteration and strict idempotency.
  - Eliminates artificial dead zones & tail cutoffs from missed Stage 1 keyframes:
      * Continuous small/distant birds without crossing/jumps use multi-anchor single-session SAM 2.1.
      * Large/crossing/diving/occluding birds use seamless overlapping windows (with jump-aware anchor
        retention fixing V1095 #112 and early-stop after >= 8 empty frames saving GPU time on dives).
      * Verified n_multi == 1 secondary tracks (e.g. V1143 b2) expand past probe_radius=8 with
        probe-overlap verification + Lab foreground-contrast auditing.
  - Replaces brittle filter_body_ripple_ghosts heuristics (fixed ar>3.8, fixed dist>34, kf_prev==kf_next
    single-frame pinhole) with root-reachable monotonic tracing, adaptive aspect ratio, Lab appearance
    vs local ring contrast, static-background lock rejection, smooth border-exit tail handling,
    cross-bird dominance suppression, and explicit downstream segment cuts.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .cache_io import digest, mask_metadata, save_masks
from .config import (
    BODY_CACHE_VERSION,
    BODY_FILTER_CONFIG,
    BODY_RAW_CACHE_VERSION,
    BODY_SAM_CONFIG,
    SAM_MODEL,
    SCORE_H,
    SCORE_W,
)
from .geometry import (
    body_segments,
    box_area,
    box_center,
    box_diag,
    box_iou,
    crop_box_to_score,
    load_masks_npz,
    mask_box_overlap,
)


def body_raw_cache_key(source_sha256: str, stage1: dict[str, Any]) -> dict[str, Any]:
    return {
        "body_raw_cache_version": BODY_RAW_CACHE_VERSION,
        "source_sha256": source_sha256,
        "stage1_hash": digest(stage1),
        "sam_config": dict(BODY_SAM_CONFIG),
    }


def body_clean_cache_key(raw_meta: dict[str, Any], stage1: dict[str, Any]) -> dict[str, Any]:
    return {
        "body_cache_version": BODY_CACHE_VERSION,
        "raw_hash": digest(raw_meta),
        "stage1_hash": digest(stage1),
        "filter_config": dict(BODY_FILTER_CONFIG),
    }


# Backward-compatible alias
def body_cache_key(source_sha256: str, stage1: dict[str, Any]) -> dict[str, Any]:
    return body_raw_cache_key(source_sha256, stage1)


def save_raw_body_cache(path: Path, raw_data: dict[str, Any], key: dict[str, Any]) -> dict[str, Any]:
    flat_masks: dict[str, dict[int, np.ndarray]] = {}
    bird_meta: dict[str, Any] = {}
    for bid, binfo in sorted(raw_data.get("birds", {}).items()):
        src_meta: dict[str, Any] = {}
        for sid, sinfo in sorted(binfo.get("sources", {}).items()):
            fkey = f"{bid}__{sid}"
            flat_masks[fkey] = sinfo.get("masks", {})
            src_meta[sid] = {
                "anchor_frames": list(sinfo.get("anchor_frames", [])),
                "anchor_boxes_crop": list(sinfo.get("anchor_boxes_crop", [])),
                "w_start": int(sinfo.get("w_start", 0)),
                "w_end": int(sinfo.get("w_end", 0)),
            }
        bird_meta[bid] = {
            "mode": binfo.get("mode", "seamless_windows"),
            "single_anchor_verified": bool(binfo.get("single_anchor_verified", False)),
            "sources": src_meta,
        }
    return save_masks(
        path,
        flat_masks,
        key,
        birds=bird_meta,
        tangled_kfs=sorted(int(f) for f in raw_data.get("tangled_kfs", [])),
    )


def load_raw_body_cache(path: Path, key: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    meta = mask_metadata(path, key)
    if meta is None or "birds" not in meta:
        return None, None
    flat_masks = load_masks_npz(path)
    birds_out: dict[str, Any] = {}
    for bid, binfo in meta["birds"].items():
        sources_out: dict[str, Any] = {}
        for sid, sinfo in binfo.get("sources", {}).items():
            fkey = f"{bid}__{sid}"
            sources_out[sid] = {
                "anchor_frames": [int(f) for f in sinfo.get("anchor_frames", [])],
                "anchor_boxes_crop": sinfo.get("anchor_boxes_crop", []),
                "w_start": int(sinfo.get("w_start", 0)),
                "w_end": int(sinfo.get("w_end", 0)),
                "masks": flat_masks.get(fkey, {}),
            }
        birds_out[bid] = {
            "mode": binfo.get("mode", "seamless_windows"),
            "single_anchor_verified": bool(binfo.get("single_anchor_verified", False)),
            "sources": sources_out,
        }
    raw_data = {
        "birds": birds_out,
        "tangled_kfs": [int(f) for f in meta.get("tangled_kfs", [])],
    }
    return raw_data, meta


def best_gpu_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    return torch.float16


class Sam2ModelHost:
    """Shared SAM 2.1 Hiera Large model/processor host used sequentially by Body SAM and Head SAM."""

    def __init__(self, device: str = "cuda", model_id: str = SAM_MODEL) -> None:
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        self.model_id = model_id
        self.device = device
        self.dtype = best_gpu_dtype()
        print(f"[SAM2] Loading {self.model_id} ({self.dtype})...", flush=True)
        self.processor = Sam2VideoProcessor.from_pretrained(self.model_id)
        self.model = Sam2VideoModel.from_pretrained(self.model_id, dtype=self.dtype).to(device).eval()
        print(f"[SAM2] Loaded {self.model_id} OK!", flush=True)

    def close(self) -> None:
        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _is_vertical_scale_pair(dets: list[dict[str, Any]]) -> bool:
    if len(dets) < 2:
        return False
    a0, a1 = box_area(dets[0]["bird_box"]), box_area(dets[1]["bird_box"])
    return max(a0, a1) >= 3.5 * max(1.0, min(a0, a1))


def build_keyframe_bird_tracklets(
    kf_obs: dict[int, dict[str, Any]],
    cw: int,
    ch: int,
) -> tuple[dict[str, list[tuple[int, list[float]]]], int]:
    """Associate per-keyframe bird boxes into deterministic tracklets (b1, b2, ...) via Hungarian matching."""
    kfs = sorted(kf_obs.keys())
    counts = [len(kf_obs[fi]["birds"]) for fi in kfs]
    if not counts or max(counts) == 0:
        return {}, 0

    n_multi = sum(1 for c in counts if c >= 2)
    max_k = min(3, max(counts))
    if n_multi == 1:
        max_k = 2

    if max_k == 1:
        anchors: list[tuple[int, list[float]]] = []
        for fi in kfs:
            dets = kf_obs[fi]["birds"]
            if dets:
                anchors.append((fi, dets[0]["bird_box"]))
        return ({"b1": anchors}, 1) if anchors else ({}, 0)

    active_tracks: list[dict[str, Any]] = []
    for fi in kfs:
        dets = kf_obs[fi]["birds"][:max_k]
        if not dets:
            continue
        if not active_tracks:
            dets_ord = sorted(
                dets,
                key=lambda d: (
                    -box_area(d["bird_box"]) if _is_vertical_scale_pair(dets) else box_center(d["bird_box"])[0]
                ),
            )
            for d in dets_ord:
                active_tracks.append({"anchors": [(fi, d["bird_box"])]})
            continue

        n_t, n_d = len(active_tracks), len(dets)
        cost = np.full((n_t, n_d), 1e4, dtype=np.float64)
        for ti, tr in enumerate(active_tracks):
            ancs = tr["anchors"]
            f_last, b_last = ancs[-1]
            dt = float(fi - f_last)
            cx, cy = box_center(b_last)
            if len(ancs) >= 2:
                f_prev, b_prev = ancs[-2]
                dt_p = max(1.0, float(f_last - f_prev))
                if dt_p <= 48.0 and dt <= 48.0:
                    px, py = box_center(b_prev)
                    cx = cx + ((cx - px) / dt_p) * dt
                    cy = cy + ((cy - py) / dt_p) * dt
            a_last = max(100.0, box_area(b_last))
            d_last = max(40.0, box_diag(b_last))
            for di, d in enumerate(dets):
                db = d["bird_box"]
                dcx, dcy = box_center(db)
                dist = math.hypot(dcx - cx, dcy - cy)
                norm_d = dist / max(d_last * 1.4, 80.0 + 6.0 * dt)
                da = max(100.0, box_area(db))
                log_area = abs(math.log(da / a_last))
                iou = box_iou(b_last, db)
                c_val = norm_d + 0.55 * log_area - 0.50 * iou
                if norm_d < 3.5 and log_area < 2.2:
                    cost[ti, di] = c_val

        r_ind, c_ind = linear_sum_assignment(cost)
        used_d: set[int] = set()
        for r, c in zip(r_ind, c_ind):
            if cost[r, c] < 4.5:
                active_tracks[r]["anchors"].append((fi, dets[c]["bird_box"]))
                used_d.add(c)
        for di, d in enumerate(dets):
            if di not in used_d and len(active_tracks) < max_k:
                active_tracks.append({"anchors": [(fi, d["bird_box"])]})

    valid_tracks = [t for t in active_tracks if len(t["anchors"]) >= 2]
    if n_multi == 1:
        pair_f = next(f for f in kfs if len(kf_obs[f]["birds"]) >= 2)
        valid_tracks = [t for t in active_tracks if any(f == pair_f for f, _ in t["anchors"])]

        def pair_rank(track):
            anchors = track["anchors"]
            adjacent = sum(0 < abs(f - pair_f) <= 16 for f, _ in anchors)
            return -adjacent, -len(anchors), -box_area(anchors[0][1])

        valid_tracks.sort(key=pair_rank)
        if len(valid_tracks) == 2 and pair_rank(valid_tracks[1])[0] == 0:
            extra = dict(valid_tracks[1]["anchors"])[pair_f]
            valid_tracks = [
                {
                    "anchors": sorted(
                        valid_tracks[0]["anchors"]
                        + [(f, b) for f, b in valid_tracks[1]["anchors"] if f != pair_f]
                    )
                },
                {"anchors": [(pair_f, extra)]},
            ]
            det = next(d for d in kf_obs[pair_f]["birds"] if d["bird_box"] == extra)
            edge = min(extra[0], extra[1], cw - extra[2], ch - extra[3]) <= 2
            if edge and not det.get("head_box") and box_diag(extra) >= 0.15 * min(cw, ch):
                valid_tracks.pop()
    if not valid_tracks:
        valid_tracks = active_tracks[:1]

    med_areas = [float(np.median([box_area(b) for _, b in t["anchors"]])) for t in valid_tracks]
    if n_multi == 1:
        order = list(range(len(valid_tracks)))
    elif len(valid_tracks) >= 2 and max(med_areas) >= 4.0 * min(med_areas):
        order = sorted(range(len(valid_tracks)), key=lambda i: -med_areas[i])
    else:
        order = sorted(
            range(len(valid_tracks)),
            key=lambda i: (valid_tracks[i]["anchors"][0][0], box_center(valid_tracks[i]["anchors"][0][1])[0]),
        )

    out: dict[str, list[tuple[int, list[float]]]] = {}
    for idx, oi in enumerate(order, 1):
        out[f"b{idx}"] = valid_tracks[oi]["anchors"]
    return out, len(out)


def _pair_overlap_ratio(a: list[float], b: list[float]) -> tuple[float, float]:
    """Return (iou, inter / min(area_a, area_b))."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    aa, ab = max(1e-6, box_area(a)), max(1e-6, box_area(b))
    return inter / max(1e-6, aa + ab - inter), inter / min(aa, ab)


def find_tangled_keyframes(
    bird_anchors: dict[str, list[tuple[int, list[float]]]],
) -> tuple[set[int], dict[str, set[int]]]:
    """Identify keyframes where any two birds overlap significantly (IoU > 0.10 or contain >= 0.45)."""
    bids = sorted(bird_anchors.keys())
    per_bird: dict[str, set[int]] = {bid: set() for bid in bids}
    global_tangled: set[int] = set()
    if len(bids) < 2:
        return global_tangled, per_bird
    by_f: dict[int, list[tuple[str, list[float]]]] = {}
    for bid in bids:
        for fi, bx in bird_anchors[bid]:
            by_f.setdefault(fi, []).append((bid, bx))
    for fi, items in by_f.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                iou, contain = _pair_overlap_ratio(items[i][1], items[j][1])
                if iou > 0.10 or contain >= 0.45:
                    global_tangled.add(fi)
                    per_bird[items[i][0]].add(fi)
                    per_bird[items[j][0]].add(fi)
    return global_tangled, per_bird


def _select_clean_anchors_for_windows(
    clean_anchors: list[tuple[int, list[float]]],
    all_kfs: list[int],
    cw: int,
    ch: int,
) -> list[tuple[int, list[float]]]:
    """Select window anchors keeping first, last, scale/shape jumps, small-bird KFs, >=32f steps, gap brackets, and big jumps."""
    if len(clean_anchors) <= 2:
        return list(clean_anchors)
    vis_set = {f for f, _ in clean_anchors}
    diag_mult = float(BODY_SAM_CONFIG.get("jump_anchor_diag_mult", 1.2))
    cw_frac = float(BODY_SAM_CONFIG.get("jump_anchor_cw_frac", 0.16))

    selected: list[tuple[int, list[float]]] = [clean_anchors[0]]
    for idx in range(1, len(clean_anchors) - 1):
        cur_f, cur_b = clean_anchors[idx]
        prev_f, prev_b = selected[-1]
        next_f, next_b = clean_anchors[idx + 1]

        ar = max(
            box_area(cur_b) / max(1.0, box_area(prev_b)),
            box_area(prev_b) / max(1.0, box_area(cur_b)),
        )
        # Keep every 16f keyframe when bird is still small (<1500 score px^2) or aspect ratio flips
        # (prevents single-window wing-flip drops like V1079 b1 #29..35!).
        cur_area_s = box_area(crop_box_to_score(cur_b, cw, ch))
        prev_w = max(1.0, prev_b[2] - prev_b[0])
        prev_h = max(1.0, prev_b[3] - prev_b[1])
        cur_w = max(1.0, cur_b[2] - cur_b[0])
        cur_h = max(1.0, cur_b[3] - cur_b[1])
        shape_ratio = max((cur_w / cur_h) / (prev_w / prev_h), (prev_w / prev_h) / (cur_w / cur_h))

        # Keep immediately before or after any missed keyframe so occlusion edges always get fresh anchors!
        gap_before = any(prev_f < k < cur_f and k not in vis_set for k in all_kfs)
        gap_after = any(cur_f < k < next_f and k not in vis_set for k in all_kfs)
        # Keep whenever bird jumped significantly in space (e.g. V1095 #112 left->right trunk jump!)
        c_prev, c_cur = box_center(prev_b), box_center(cur_b)
        jump_prev = math.hypot(c_cur[0] - c_prev[0], c_cur[1] - c_prev[1])
        thr_prev = max(diag_mult * max(box_diag(prev_b), box_diag(cur_b)), cw_frac * float(cw))
        disjoint_prev = box_iou(prev_b, cur_b) < 0.02
        c_next = box_center(next_b)
        jump_next = math.hypot(c_next[0] - c_cur[0], c_next[1] - c_cur[1])
        thr_next = max(diag_mult * max(box_diag(cur_b), box_diag(next_b)), cw_frac * float(cw))
        disjoint_next = box_iou(cur_b, next_b) < 0.02

        if (
            ar >= 1.55
            or cur_area_s < 1500.0
            or shape_ratio >= 1.45
            or (cur_f - prev_f) >= 32
            or gap_before
            or gap_after
            or (disjoint_prev and jump_prev > thr_prev)
            or (disjoint_next and jump_next > thr_next)
        ):
            selected.append((cur_f, cur_b))

    if clean_anchors[-1][0] != selected[-1][0]:
        selected.append(clean_anchors[-1])
    return selected


def plan_body_propagation(
    bird_anchors: dict[str, list[tuple[int, list[float]]]],
    all_kfs: list[int],
    n_frames: int,
    cw: int,
    ch: int,
) -> tuple[dict[str, dict[str, Any]], set[int]]:
    """Build zero-dead-zone SAM 2.1 propagation plan for every bird.

    - Small/distant non-crossing birds without big spatial jumps -> Mode "multi_anchor" (one session
      with all clean anchors injected, building cross-wingbeat appearance memory across 0..n_frames-1).
    - Large, crossing, diving, or jumping birds -> Mode "seamless_windows" with +/-seam_overlap frames
      at normal seams, and full opposing reach across multi-KF gaps / big jumps (early-stopping cleanly
      when SAM outputs empty masks for >= early_stop_empty_frames consecutive frames).
    """
    global_tangled, tangled_by_bird = find_tangled_keyframes(bird_anchors)
    seam_ov = int(BODY_SAM_CONFIG.get("seam_overlap", 4))
    small_thr = float(BODY_SAM_CONFIG.get("multi_anchor_small_area", 600.0))
    diag_mult = float(BODY_SAM_CONFIG.get("jump_anchor_diag_mult", 1.2))
    cw_frac = float(BODY_SAM_CONFIG.get("jump_anchor_cw_frac", 0.16))

    plans: dict[str, dict[str, Any]] = {}
    for bid, anchors in sorted(bird_anchors.items()):
        if not anchors:
            continue
        tb = tangled_by_bird.get(bid, set())
        clean = [a for a in anchors if a[0] not in tb]
        if not clean:
            # Never blindly seed on all tangled frames; pick the single anchor with lowest max overlap
            other_by_f: dict[int, list[list[float]]] = {}
            for obid, oancs in bird_anchors.items():
                if obid == bid:
                    continue
                for of, ob in oancs:
                    other_by_f.setdefault(of, []).append(ob)
            best_a = min(
                anchors,
                key=lambda a: max((box_iou(a[1], ob) for ob in other_by_f.get(a[0], [])), default=0.0),
            )
            clean = [best_a]

        areas_s = [box_area(crop_box_to_score(b, cw, ch)) for _, b in clean]
        med_area_s = float(np.median(areas_s))
        scale_span = max(areas_s) / max(1.0, min(areas_s)) if areas_s else 1.0
        has_big_jump = False
        for (f1, b1), (f2, b2) in zip(clean, clean[1:]):
            if (f2 - f1) <= 32:
                c1, c2 = box_center(b1), box_center(b2)
                if (box_iou(b1, b2) < 0.02) and math.hypot(c2[0] - c1[0], c2[1] - c1[1]) > max(
                    diag_mult * max(box_diag(b1), box_diag(b2)), cw_frac * float(cw)
                ):
                    has_big_jump = True
                    break

        # Use single-session multi_anchor ONLY for small/distant near-constant-scale birds (<=6 anchors):
        # SAM 2.1's 7-slot memory buffer collapses past ~8 conditioning frames when an approaching bird
        # changes scale by 10x-20x (observed on V1079/V1015 past frame 112!).
        if (not tb) and (not has_big_jump) and (med_area_s < small_thr) and (len(clean) <= 6) and (scale_span <= 5.0):
            plans[bid] = {
                "mode": "multi_anchor",
                "windows": [
                    {
                        "source_id": f"multi_af{clean[0][0]}_{clean[-1][0]}",
                        "anchors": clean,
                        "w_start": 0,
                        "w_end": n_frames - 1,
                        "early_stop": True,
                    }
                ],
            }
            continue

        selected = _select_clean_anchors_for_windows(clean, all_kfs, cw, ch)
        vis_set = {f for f, _ in clean}
        windows: list[dict[str, Any]] = []
        for ai, (af, abox) in enumerate(selected):
            # Left coverage boundary
            if ai == 0:
                w_start = 0
                es_left = True
            else:
                pf, pb = selected[ai - 1]
                has_gap = any(pf < k < af and k not in vis_set for k in all_kfs)
                c1, c2 = box_center(pb), box_center(abox)
                big_jump = (box_iou(pb, abox) < 0.02) and math.hypot(c2[0] - c1[0], c2[1] - c1[1]) > max(
                    diag_mult * max(box_diag(pb), box_diag(abox)), cw_frac * float(cw)
                )
                if has_gap or big_jump:
                    w_start = pf + 1
                    es_left = True
                else:
                    mid_l = (pf + af) // 2
                    w_start = max(pf, mid_l - seam_ov)
                    es_left = False

            # Right coverage boundary
            if ai == len(selected) - 1:
                w_end = n_frames - 1
                es_right = True
            else:
                nf, nb = selected[ai + 1]
                has_gap = any(af < k < nf and k not in vis_set for k in all_kfs)
                c1, c2 = box_center(abox), box_center(nb)
                big_jump = (box_iou(abox, nb) < 0.02) and math.hypot(c2[0] - c1[0], c2[1] - c1[1]) > max(
                    diag_mult * max(box_diag(abox), box_diag(nb)), cw_frac * float(cw)
                )
                if has_gap or big_jump:
                    w_end = nf - 1
                    es_right = True
                else:
                    mid_r = (af + nf) // 2
                    w_end = min(nf, mid_r + seam_ov)
                    es_right = False

            w_start = max(0, min(w_start, af))
            w_end = min(n_frames - 1, max(w_end, af))
            windows.append(
                {
                    "source_id": f"win_{ai}_af{af}",
                    "anchors": [(af, abox)],
                    "w_start": w_start,
                    "w_end": w_end,
                    "early_stop_left": es_left,
                    "early_stop_right": es_right,
                }
            )
        plans[bid] = {"mode": "seamless_windows", "windows": windows}

    return plans, global_tangled


def split_anchors_into_segments(
    anchors: list[tuple[int, list[float]]],
    all_kfs: list[int],
    n_frames: int,
    cw: int,
    ch: int,
) -> list[tuple[int, int, list[tuple[int, list[float]]]]]:
    """Compatibility wrapper returning seamless full-coverage anchor windows (zero dead zones)."""
    if not anchors:
        return []
    plans, _ = plan_body_propagation({"b1": anchors}, all_kfs, n_frames, cw, ch)
    return [(w["w_start"], w["w_end"], w["anchors"]) for w in plans["b1"]["windows"]]


def verify_secondary_probe(
    masks: dict[int, np.ndarray],
    primary: dict[int, np.ndarray],
    af: int,
    seed: list[float],
) -> tuple[bool, dict[int, np.ndarray]]:
    """Require a distinct, stable connected run at the seed. Pure (never mutates inputs)."""
    start = masks.get(af)
    if start is None or mask_box_overlap(start, seed) < 0.12:
        return False, {}
    area = int(start.sum())

    def supported(f: int) -> bool:
        m, other = masks.get(f), primary.get(f)
        if m is None or not (max(6, 0.25 * area) <= int(m.sum()) <= 3.5 * area):
            return False
        if other is not None and other.any():
            if int((m & other).sum()) >= 0.45 * min(int(m.sum()), int(other.sum())):
                return False
        return True

    if not supported(af) or primary.get(af) is None or not primary[af].any():
        return False, {}
    confirmed: dict[int, np.ndarray] = {af: start}
    for step in (-1, 1):
        prev = start
        f = af + step
        while supported(f):
            m = masks[f]
            delta = np.mean(np.argwhere(m), axis=0) - np.mean(np.argwhere(prev), axis=0)
            if float(np.linalg.norm(delta)) > max(6.0, 0.8 * box_diag(seed)):
                break
            confirmed[f] = prev = m
            f += step
    if len(confirmed) < 4:
        return False, {}
    return True, confirmed


@torch.inference_mode()
def _run_sam_window(
    host: Sam2ModelHost,
    pil_all: list[Image.Image],
    w_start: int,
    w_end: int,
    anchors: list[tuple[int, list[float]]],
    sx: float,
    sy: float,
    early_stop_left: bool = False,
    early_stop_right: bool = False,
    early_stop_patience: int = 8,
    clip_session: Any | None = None,
) -> dict[int, np.ndarray]:
    """Run one SAM 2.1 video window over [w_start..w_end], reusing clip-level vision cache if provided."""
    out_h, out_w = int(SCORE_H), int(SCORE_W)
    shared = clip_session is not None
    if shared:
        session = clip_session
        session.reset_tracking_data()
        offset = 0
    else:
        sub_pil = pil_all[w_start : w_end + 1]
        session = host.processor.init_video_session(
            video=sub_pil,
            inference_device=host.device,
            inference_state_device="cpu",
            video_storage_device="cpu",
            max_vision_features_cache_size=len(sub_pil),
            dtype=host.dtype,
        )
        offset = w_start

    ordered = sorted(anchors, key=lambda x: x[0])
    for af, abox in ordered:
        local_af = af - offset
        sbox = [abox[0] * sx, abox[1] * sy, abox[2] * sx, abox[3] * sy]
        host.processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=local_af,
            obj_ids=1,
            input_boxes=[[sbox]],
        )

    first_anchor_gf = ordered[0][0]
    last_anchor_gf = ordered[-1][0]
    first_local = first_anchor_gf - offset
    fwd_max = w_end - first_anchor_gf
    rev_max = first_anchor_gf - w_start
    masks: dict[int, np.ndarray] = {}

    # Forward pass from earliest anchor to w_end
    empty_run = 0
    for out in host.model.propagate_in_video_iterator(
        inference_session=session,
        start_frame_idx=first_local,
        max_frame_num_to_track=fwd_max,
        reverse=False,
    ):
        gf = offset + int(out.frame_idx)
        post = host.processor.post_process_masks(
            [out.pred_masks.float()], original_sizes=[(out_h, out_w)], binarize=True
        )[0]
        m = post[0, 0].float().cpu().numpy() > 0
        if m.any():
            masks[gf] = m
            empty_run = 0
        elif early_stop_right and gf > last_anchor_gf:
            empty_run += 1
            if empty_run >= early_stop_patience:
                break

    # Reverse pass ONLY for frames strictly before earliest anchor down to w_start
    if rev_max > 0:
        empty_run = 0
        for out in host.model.propagate_in_video_iterator(
            inference_session=session,
            start_frame_idx=first_local,
            max_frame_num_to_track=rev_max,
            reverse=True,
        ):
            gf = offset + int(out.frame_idx)
            if gf in masks:
                continue
            post = host.processor.post_process_masks(
                [out.pred_masks.float()], original_sizes=[(out_h, out_w)], binarize=True
            )[0]
            m = post[0, 0].float().cpu().numpy() > 0
            if m.any():
                masks[gf] = m
                empty_run = 0
            elif early_stop_left and gf < first_anchor_gf:
                empty_run += 1
                if empty_run >= early_stop_patience:
                    break

    if not shared:
        del session
        torch.cuda.empty_cache()
    return masks


@torch.inference_mode()
def track_body_raw_sam2(
    host: Sam2ModelHost,
    frames_rgb: list[np.ndarray],
    bird_anchors: dict[str, list[tuple[int, list[float]]]],
    all_kfs: list[int],
) -> dict[str, Any]:
    """Run v4.2 zero-dead-zone SAM 2.1 Large Body tracking and return raw multi-source candidates."""
    if not bird_anchors:
        return {"birds": {}, "tangled_kfs": []}

    n_frames = len(frames_rgb)
    ch, cw = frames_rgb[0].shape[:2]
    sw, sh = BODY_SAM_CONFIG["size"]
    sx, sy = sw / float(cw), sh / float(ch)
    patience = int(BODY_SAM_CONFIG.get("early_stop_empty_frames", 8))
    pil_all = [Image.fromarray(f).resize((sw, sh), Image.Resampling.BILINEAR) for f in frames_rgb]
    clip_session = host.processor.init_video_session(
        video=pil_all,
        inference_device=host.device,
        inference_state_device="cpu",
        video_storage_device="cpu",
        max_vision_features_cache_size=n_frames,
        dtype=host.dtype,
    )

    try:
        # Single shared KF verification (e.g. V1143 b2 or handoff V1415): verify locally first.
        # On PASS: authorize full bidirectional propagation (do NOT truncate to af +/- 8!),
        # keeping probe_confirmed to sanity-check full-run overlap.
        probe_confirmed: dict[str, dict[int, np.ndarray]] = {}
        single_anchor_verified: set[str] = set()
        if len(bird_anchors) == 2:
            b1_ancs, b2_ancs = bird_anchors["b1"], bird_anchors["b2"]
            common = set(dict(b1_ancs)) & set(dict(b2_ancs))
            if len(common) == 1:
                af = common.pop()
                radius = int(BODY_SAM_CONFIG["probe_radius"])
                lo, hi = max(0, af - radius), min(n_frames - 1, af + radius)
                p_b1 = _run_sam_window(host, pil_all, lo, hi, [(af, dict(b1_ancs)[af])], sx, sy, clip_session=clip_session)
                p_b2 = _run_sam_window(host, pil_all, lo, hi, [(af, dict(b2_ancs)[af])], sx, sy, clip_session=clip_session)
                seed = crop_box_to_score(dict(b2_ancs)[af], cw, ch)
                ok, confirmed = verify_secondary_probe(p_b2, p_b1, af, seed)
                if not ok:
                    rest = [(f, box) for f, box in b2_ancs if f != af]
                    bird_anchors = {"b1": sorted(b1_ancs + rest)}
                elif len(b2_ancs) == 1:
                    probe_confirmed["b2"] = confirmed
                    single_anchor_verified.add("b2")

        plans, global_tangled = plan_body_propagation(bird_anchors, all_kfs, n_frames, cw, ch)
        birds_out: dict[str, Any] = {}

        for bid, plan in sorted(plans.items()):
            mode = plan["mode"]
            sources_out: dict[str, Any] = {}
            for w in plan["windows"]:
                es_l = bool(w.get("early_stop_left", w.get("early_stop", False)))
                es_r = bool(w.get("early_stop_right", w.get("early_stop", False)))
                win_patience = max(patience, 12) if (mode == "multi_anchor" and len(plan["windows"]) == 1) else patience
                win_masks = _run_sam_window(
                    host,
                    pil_all,
                    w["w_start"],
                    w["w_end"],
                    w["anchors"],
                    sx,
                    sy,
                    early_stop_left=es_l,
                    early_stop_right=es_r,
                    early_stop_patience=win_patience,
                    clip_session=clip_session,
                )
                # For single-anchor verified b2, confirm >=75% overlap with local probe run; else fall back to probe!
                if bid in probe_confirmed:
                    conf = probe_confirmed[bid]
                    agree = 0
                    for pf, pm in conf.items():
                        fm = win_masks.get(pf)
                        if fm is not None and fm.any():
                            inter = int((pm & fm).sum())
                            union = int((pm | fm).sum())
                            if union > 0 and (inter / union) >= 0.50:
                                agree += 1
                    if agree < math.ceil(0.75 * len(conf)):
                        win_masks = dict(conf)

                sources_out[w["source_id"]] = {
                    "anchor_frames": [int(f) for f, _ in w["anchors"]],
                    "anchor_boxes_crop": [list(b) for _, b in w["anchors"]],
                    "w_start": int(w["w_start"]),
                    "w_end": int(w["w_end"]),
                    "masks": win_masks,
                }
            birds_out[bid] = {
                "mode": mode,
                "single_anchor_verified": bid in single_anchor_verified,
                "sources": sources_out,
            }
    finally:
        del clip_session, pil_all
        torch.cuda.empty_cache()

    return {"birds": birds_out, "tangled_kfs": sorted(global_tangled)}


def _mask_geom(m: np.ndarray) -> tuple[int, list[float], float, float, float, float, tuple[float, float], float]:
    """Return (pix, bbox_s, w, h, ar, diag, centroid, min_edge_dist)."""
    ys, xs = np.where(m)
    pix = int(len(xs))
    x1, y1 = float(xs.min()), float(ys.min())
    x2, y2 = float(xs.max() + 1), float(ys.max() + 1)
    w, h = x2 - x1, y2 - y1
    ar = max(w / max(1.0, h), h / max(1.0, w))
    diag = math.hypot(w, h)
    c = (float(xs.mean()), float(ys.mean()))
    e = min(x1, y1, SCORE_W - x2, SCORE_H - y2)
    return pix, [x1, y1, x2, y2], w, h, ar, diag, c, e


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    if inter <= 0:
        return 0.0
    union = int((a | b).sum())
    return float(inter) / float(max(1, union))


def _bhattacharyya(p: np.ndarray, q: np.ndarray) -> float:
    bc = float(np.sum(np.sqrt(np.maximum(0.0, p * q))))
    return math.sqrt(max(0.0, 1.0 - min(1.0, bc)))


def _lab_hist_from_pixels(lab_px: np.ndarray) -> np.ndarray | None:
    if len(lab_px) < 16:
        return None
    # 8 bins per channel -> 512-bin joint histogram
    bins = np.clip((lab_px.astype(np.int32) * 8) // 256, 0, 7)
    idx = (bins[:, 0] << 6) | (bins[:, 1] << 3) | bins[:, 2]
    h = np.bincount(idx, minlength=512).astype(np.float64)
    s = float(h.sum())
    return (h / s) if s > 0 else None


def _compute_lab_features(
    frame_rgb: np.ndarray,
    mask_s: np.ndarray,
    other_masks_s: list[np.ndarray],
    cw: int,
    ch: int,
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    """Compute normalized joint Lab hist of mask, outer 5-score-px ring hist, and mean Lab L2 contrast."""
    ys, xs = np.where(mask_s)
    if len(xs) == 0:
        return None, None, 0.0
    pad_s = 7
    sx1 = max(0, int(xs.min()) - pad_s)
    sy1 = max(0, int(ys.min()) - pad_s)
    sx2 = min(int(SCORE_W), int(xs.max()) + 1 + pad_s)
    sy2 = min(int(SCORE_H), int(ys.max()) + 1 + pad_s)

    cx1 = max(0, int(math.floor(sx1 * cw / SCORE_W)))
    cy1 = max(0, int(math.floor(sy1 * ch / SCORE_H)))
    cx2 = min(cw, int(math.ceil(sx2 * cw / SCORE_W)))
    cy2 = min(ch, int(math.ceil(sy2 * ch / SCORE_H)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None, None, 0.0

    sub_m = mask_s[sy1:sy2, sx1:sx2].astype(np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ring_s = (cv2.dilate(sub_m, k5) > 0) & ~(cv2.dilate(sub_m, k1) > 0)
    for om in other_masks_s:
        if om is not None:
            ring_s &= ~om[sy1:sy2, sx1:sx2]

    rw, rh = cx2 - cx1, cy2 - cy1
    m_crop = cv2.resize(sub_m, (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    r_crop = cv2.resize(ring_s.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0

    lab = cv2.cvtColor(frame_rgb[cy1:cy2, cx1:cx2], cv2.COLOR_RGB2LAB)
    fg_px = lab[m_crop]
    bg_px = lab[r_crop]
    mean_diff = 0.0
    if len(fg_px) >= 4 and len(bg_px) >= 16:
        mean_diff = float(np.linalg.norm(fg_px.astype(np.float64).mean(axis=0) - bg_px.astype(np.float64).mean(axis=0)))
    return _lab_hist_from_pixels(fg_px), _lab_hist_from_pixels(bg_px), mean_diff


def _mask_box_match_score(m: np.ndarray, box_s: list[float]) -> float:
    """Match score handling both solid masks and skinny V-wing/gliding birds (high containment + bbox IoU)."""
    ov = mask_box_overlap(m, box_s)
    ys, xs = np.where(m)
    if len(xs) == 0:
        return ov
    x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
    bx1, by1, bx2, by2 = box_s
    contain = float(np.count_nonzero((xs >= bx1) & (xs < bx2) & (ys >= by1) & (ys < by2))) / float(len(xs))
    if contain >= 0.65:
        biou = box_iou([x1, y1, x2, y2], box_s)
        if biou >= 0.30:
            return max(ov, 0.5 * biou)
    return ov


def _match_roots(
    raw_data: dict[str, Any],
    kf_obs: dict[int, dict[str, Any]],
    cw: int,
    ch: int,
) -> dict[str, dict[str, set[int]]]:
    """Deterministically confirm root keyframes per (bid, source_id) via 1-to-1 Hungarian matching."""
    cfg = BODY_FILTER_CONFIG
    min_iou = float(cfg["min_root_iou"])
    min_pix = int(cfg["min_pix"])
    tangled_set = set(raw_data.get("tangled_kfs", []))
    birds = raw_data.get("birds", {})
    bids = sorted(birds.keys())
    roots: dict[str, dict[str, set[int]]] = {
        bid: {sid: set() for sid in birds[bid].get("sources", {})} for bid in bids
    }
    if not bids:
        return roots

    # 1) Explicit prompt anchors (non-tangled OR verified single-anchor OR sole anchor of source)
    for bid in bids:
        binfo = birds[bid]
        for sid, sinfo in sorted(binfo.get("sources", {}).items()):
            masks = sinfo.get("masks", {})
            aframes = sinfo.get("anchor_frames", [])
            all_tangled = bool(aframes) and all(af in tangled_set for af in aframes)
            for af, abox in zip(aframes, sinfo.get("anchor_boxes_crop", [])):
                m = masks.get(af)
                if m is None or int(m.sum()) < min_pix:
                    continue
                if af in tangled_set and not (binfo.get("single_anchor_verified") or all_tangled):
                    continue
                if _mask_box_match_score(m, crop_box_to_score(abox, cw, ch)) >= min_iou:
                    roots[bid][sid].add(int(af))

    # 2) Global 1-to-1 Hungarian matching on non-tangled keyframes across all birds
    for fi in sorted(kf_obs.keys()):
        if fi in tangled_set:
            continue
        dets = kf_obs[fi].get("birds", [])
        if not dets:
            continue
        # Representative mask per bird at frame fi (highest-match source for that bird)
        bird_best_src: dict[str, tuple[str, np.ndarray]] = {}
        for bid in bids:
            best_s, best_m, best_sc = None, None, -1.0
            for sid, sinfo in sorted(birds[bid].get("sources", {}).items()):
                m = sinfo.get("masks", {}).get(fi)
                if m is None or int(m.sum()) < min_pix:
                    continue
                sc = max((_mask_box_match_score(m, crop_box_to_score(d["bird_box"], cw, ch)) for d in dets), default=0.0)
                if sc > best_sc:
                    best_sc, best_s, best_m = sc, sid, m
            if best_s is not None and best_m is not None:
                bird_best_src[bid] = (best_s, best_m)
        if not bird_best_src:
            continue
        active_bids = sorted(bird_best_src.keys())
        cost = np.full((len(active_bids), len(dets)), 1.0, dtype=np.float64)
        for bi, bid in enumerate(active_bids):
            _, bm = bird_best_src[bid]
            for di, d in enumerate(dets):
                ov = _mask_box_match_score(bm, crop_box_to_score(d["bird_box"], cw, ch))
                if ov >= min_iou:
                    cost[bi, di] = 1.0 - ov
        r_ind, c_ind = linear_sum_assignment(cost)
        for r, c in zip(r_ind, c_ind):
            if cost[r, c] <= 1.0 - min_iou:
                bid = active_bids[r]
                box_s = crop_box_to_score(dets[c]["bird_box"], cw, ch)
                for sid, sinfo in sorted(birds[bid].get("sources", {}).items()):
                    m = sinfo.get("masks", {}).get(fi)
                    if m is not None and int(m.sum()) >= min_pix and _mask_box_match_score(m, box_s) >= min_iou:
                        roots[bid][sid].add(int(fi))
    return roots


def _shift_mask_overlap(prev_m: np.ndarray, cur_m: np.ndarray, dx: float, dy: float) -> bool:
    """True if cur_m overlaps prev_m shifted by (dx, dy) (with 2px tolerance) clipped to image."""
    ys, xs = np.where(prev_m)
    if len(xs) == 0:
        return False
    sx = np.clip(np.round(xs + dx).astype(np.int32), 0, int(SCORE_W) - 1)
    sy = np.clip(np.round(ys + dy).astype(np.int32), 0, int(SCORE_H) - 1)
    if cur_m[sy, sx].any():
        return True
    # 2px tolerance for fast flapping edge wing
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cur_dil = cv2.dilate(cur_m.astype(np.uint8), k) > 0
    return bool(cur_dil[sy, sx].any())


def filter_body_ripple_ghosts_v42(
    raw_data: dict[str, Any],
    kf_obs: dict[int, dict[str, Any]],
    frames_rgb: list[np.ndarray],
    cw: int,
    ch: int,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, list[int]], dict[str, Any]]:
    """Physics-grounded, strictly idempotent body candidate filter & seam resolver.

    Returns:
      clean_masks[bid][fi] = np.ndarray(256, 384) bool
      cuts_by_bird[bid]    = sorted list of explicit hard-cut frame indices
      diag                 = compact audit summary (root frames, rejected counts, cut reasons)
    """
    cfg = BODY_FILTER_CONFIG
    n_frames = len(frames_rgb)
    birds = raw_data.get("birds", {})
    bids = sorted(birds.keys())
    if not bids:
        return {}, {}, {}

    roots = _match_roots(raw_data, kf_obs, cw, ch)
    # Collect Stage 1 reflection boxes per keyframe (score plane)
    refl_boxes_all: list[list[float]] = []
    for obs in kf_obs.values():
        for rb in obs.get("reflection_boxes", []):
            refl_boxes_all.append(crop_box_to_score(rb, cw, ch))

    # Precompute per-bird root stats & Lab histograms (frozen!)
    med_root_area: dict[str, float] = {}
    med_root_ar: dict[str, float] = {}
    root_hists: dict[str, dict[int, np.ndarray]] = {bid: {} for bid in bids}

    for bid in bids:
        r_areas: list[int] = []
        r_ars: list[float] = []
        for sid, rfs in sorted(roots[bid].items()):
            masks = birds[bid]["sources"][sid]["masks"]
            for rf in sorted(rfs):
                m = masks.get(rf)
                if m is None or not m.any():
                    continue
                pix, _, _, _, ar, _, _, _ = _mask_geom(m)
                r_areas.append(pix)
                r_ars.append(ar)
                if rf not in root_hists[bid]:
                    fg_h, _, _ = _compute_lab_features(frames_rgb[rf], m, [], cw, ch)
                    if fg_h is not None:
                        root_hists[bid][rf] = fg_h
        med_root_area[bid] = float(np.median(r_areas)) if r_areas else 0.0
        med_root_ar[bid] = float(np.median(r_ars)) if r_ars else 2.0

    # Fast lookup of all other birds' raw masks at frame fi (for excluding other birds from background ring)
    def _other_masks_at(cur_bid: str, fi: int) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for obid in bids:
            if obid == cur_bid:
                continue
            for sinfo in birds[obid].get("sources", {}).values():
                om = sinfo.get("masks", {}).get(fi)
                if om is not None and om.any():
                    out.append(om)
                    break
        return out

    # Step 1: Independent monotonic outward tracing per (bid, source_id, root, direction)
    # accepted[bid][fi] -> list of candidate dicts
    accepted: dict[str, dict[int, list[dict[str, Any]]]] = {bid: {} for bid in bids}
    rejected_log: dict[str, list[dict[str, Any]]] = {bid: [] for bid in bids}
    min_pix = int(cfg["min_pix"])
    ar_floor = float(cfg["ar_floor"])
    ar_mult = float(cfg["ar_mult"])
    area_lo = float(cfg["area_lo"])
    area_hi = float(cfg["area_hi"])
    max_q_weak = float(cfg["max_q_weak"])
    border_edge = float(cfg["border_edge_px"])
    static_frames = int(cfg["static_frames"])
    static_disp = float(cfg["static_disp"])
    static_iou = float(cfg["static_iou"])
    static_prior_speed = float(cfg["static_prior_speed"])
    lab_reject_dist = float(cfg["lab_reject_dist"])
    lab_max_root = float(cfg["lab_max_dist_root"])
    lab_margin = float(cfg["lab_ring_margin"])
    sa_block = int(cfg["single_anchor_block"])

    lab_cache: dict[tuple[str, str, int], tuple[np.ndarray | None, np.ndarray | None, float]] = {}

    def _get_lab(bid: str, sid: str, fi: int, m: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        ck = (bid, sid, fi)
        if ck not in lab_cache:
            lab_cache[ck] = _compute_lab_features(frames_rgb[fi], m, _other_masks_at(bid, fi), cw, ch)
        return lab_cache[ck]

    def _nearest_root_hist(bid: str, rf: int) -> np.ndarray | None:
        hmap = root_hists.get(bid, {})
        if rf in hmap:
            return hmap[rf]
        if not hmap:
            return None
        nf = min(hmap.keys(), key=lambda k: abs(k - rf))
        return hmap[nf]

    all_kfs_sorted = sorted(kf_obs.keys())
    for bid in bids:
        binfo = birds[bid]
        is_single_anc = bool(binfo.get("single_anchor_verified", False))
        r0 = med_root_ar[bid]
        r_max = max(ar_floor, ar_mult * r0)
        all_roots_bid = set().union(*roots[bid].values()) if roots[bid] else set()

        for sid, sinfo in sorted(binfo.get("sources", {}).items()):
            masks = sinfo.get("masks", {})
            rfs = sorted(roots[bid].get(sid, set()))
            if not rfs:
                continue
            w_start, w_end = int(sinfo.get("w_start", 0)), int(sinfo.get("w_end", n_frames - 1))

            # Always accept confirmed root frames themselves
            for rf in rfs:
                m = masks.get(rf)
                if m is not None and int(m.sum()) >= min_pix:
                    accepted[bid].setdefault(rf, []).append(
                        {"sid": sid, "mask": m, "root_f": rf, "dist": 0, "q": 0.0, "exact_root": True}
                    )

            for rf in rfs:
                rm = masks.get(rf)
                if rm is None or int(rm.sum()) < min_pix:
                    continue
                r_pix, _, _, _, _, r_diag, r_c, _ = _mask_geom(rm)
                r_hist = _nearest_root_hist(bid, rf)

                for direction in (1, -1):
                    end_f = w_end if direction == 1 else w_start
                    into_unconfirmed_gap = any(
                        ((rf < k <= end_f) if direction == 1 else (end_f <= k < rf))
                        and (k not in all_roots_bid)
                        for k in all_kfs_sorted
                    )
                    # Rolling reference state on this branch (frozen root + up to 7 accepted non-border frames)
                    ref_areas: list[float] = [float(r_pix)]
                    ref_diags: list[float] = [float(r_diag)]
                    vel_hist: list[tuple[float, float]] = []
                    speed_hist: list[float] = []

                    last_f = rf
                    last_m = rm
                    last_c = r_c
                    empty_run = 0
                    weak_area_run = 0
                    bad_lab_run = 0
                    static_run = 0
                    branch_entries: list[dict[str, Any]] = []  # accepted along this direction (for backtracking!)

                    fi = rf + direction
                    while (fi <= end_f) if direction == 1 else (fi >= end_f):
                        # Stop if we hit another confirmed root of this same source (that root owns beyond it)
                        if fi in roots[bid][sid] and fi != rf:
                            break
                        m = masks.get(fi)
                        if m is None or not m.any():
                            empty_run += 1
                            if empty_run >= 2:
                                break
                            fi += direction
                            continue

                        pix, bbox_s, bw, bh, ar, diag, c, edge_d = _mask_geom(m)
                        h_step = abs(fi - last_f)
                        L = float(np.median(ref_areas[-7:]))
                        d0 = float(np.median(ref_diags[-7:]))
                        if vel_hist:
                            vx = float(np.median([v[0] for v in vel_hist[-3:]]))
                            vy = float(np.median([v[1] for v in vel_hist[-3:]]))
                        else:
                            vx = vy = 0.0
                        pred_c = (last_c[0] + h_step * vx, last_c[1] + h_step * vy)
                        disp_raw = math.hypot(c[0] - last_c[0], c[1] - last_c[1])
                        q = math.hypot(c[0] - pred_c[0], c[1] - pred_c[1]) / max(6.0, 0.65 * d0)
                        u = float(pix) / max(1.0, L)
                        step_iou = _mask_iou(last_m, m)

                        # Check smooth border-exit tail exception (shrinking/small near border, coherent motion)
                        is_border_tail = (
                            edge_d <= border_edge
                            and pix >= 4
                            and u < 0.85
                            and q <= 1.25
                            and _shift_mask_overlap(last_m, m, h_step * vx, h_step * vy)
                        )
                        if pix < min_pix and not is_border_tail:
                            empty_run += 1
                            if empty_run >= 2:
                                break
                            fi += direction
                            continue

                        # After a 1-frame empty dip, guard tightly against splash/ripple resurrection (e.g. V1003 #64->#65)
                        if empty_run == 1:
                            if q > 1.05 or ((not is_border_tail) and u < 0.35):
                                rejected_log[bid].append({"f": fi, "sid": sid, "reason": f"post_1f_gap_drop(q={q:.2f},u={u:.2f})"})
                                break
                            if r_hist is not None:
                                fg_h, bg_h, _ = _get_lab(bid, sid, fi, m)
                                d_rt = _bhattacharyya(fg_h, r_hist) if fg_h is not None else None
                                d_bg = _bhattacharyya(fg_h, bg_h) if (fg_h is not None and bg_h is not None) else None
                                if d_rt is not None and d_rt > 0.60 and (d_bg is None or d_rt >= d_bg):
                                    rejected_log[bid].append({"f": fi, "sid": sid, "reason": f"post_1f_gap_lab(d={d_rt:.2f})"})
                                    break

                        # Hard geometry rejections
                        if q > max_q_weak:
                            rejected_log[bid].append({"f": fi, "sid": sid, "reason": f"jump(q={q:.2f})"})
                            break
                        if u > area_hi:
                            rejected_log[bid].append({"f": fi, "sid": sid, "reason": f"bloat(u={u:.2f})"})
                            break
                        if into_unconfirmed_gap and (not is_border_tail) and r_pix >= 600 and (pix / float(r_pix)) < 0.04:
                            rejected_log[bid].append({"f": fi, "sid": sid, "reason": f"root_area_collapse(r={pix/float(r_pix):.3f})"})
                            break

                        # Extreme aspect ratio relative to this bird's OWN anchor shape r0
                        if (not is_border_tail) and ar > r_max:
                            fg_h, _, _ = _get_lab(bid, sid, fi, m)
                            d_rt = _bhattacharyya(fg_h, r_hist) if (fg_h is not None and r_hist is not None) else 1.0
                            if ar > max(8.5, 2.8 * r0) or d_rt > 0.55 or step_iou < 0.35:
                                rejected_log[bid].append(
                                    {"f": fi, "sid": sid, "reason": f"extreme_ar(ar={ar:.2f}>rmax={r_max:.2f},d={d_rt:.2f})"}
                                )
                                break

                        # Tiny non-border collapse (dust/ripple)
                        if (not is_border_tail) and u < area_lo:
                            weak_area_run += 1
                            if weak_area_run >= 2 or pix < min_pix:
                                # Backtrack previous weak frame too
                                if weak_area_run >= 2 and branch_entries:
                                    branch_entries.pop()
                                rejected_log[bid].append({"f": fi, "sid": sid, "reason": f"collapsed_area(u={u:.2f})"})
                                break
                        else:
                            weak_area_run = 0

                        # Reflection overlap check (when Stage 1 marked reflection boxes in this clip)
                        refl_ov = max((mask_box_overlap(m, rb) for rb in refl_boxes_all), default=0.0)
                        dist_root = abs(fi - rf)

                        # Static-lock tracker (moving bird suddenly freezes onto static water/trunk/foliage)
                        prior_spd = float(np.median(speed_hist[-3:])) if len(speed_hist) >= 3 else 0.0
                        if dist_root > 8 and disp_raw <= static_disp and step_iou >= static_iou and (
                            prior_spd >= static_prior_speed or static_run > 0
                        ):
                            static_run += 1
                        else:
                            static_run = 0

                        # Trigger Lab appearance check ONLY on risk frames (fast & targeted!)
                        need_lab = (
                            refl_ov >= 0.45
                            or static_run >= static_frames
                            or (dist_root > 12 and (u < 0.38 or u > 2.2 or ar > max(4.2, 1.6 * r0)))
                            or (into_unconfirmed_gap and dist_root > 10)
                            or (into_unconfirmed_gap and (not is_border_tail) and r_pix >= 400 and u < 0.30 and dist_root >= 3)
                            or (is_single_anc and dist_root > 8 and (dist_root % sa_block == 0))
                        )
                        if need_lab and r_hist is not None:
                            fg_h, bg_h, mean_diff = _get_lab(bid, sid, fi, m)
                            d_rt = _bhattacharyya(fg_h, r_hist) if fg_h is not None else None
                            d_bg = _bhattacharyya(fg_h, bg_h) if (fg_h is not None and bg_h is not None) else None

                            if refl_ov >= 0.45 and d_rt is not None and d_rt > 0.45:
                                rejected_log[bid].append({"f": fi, "sid": sid, "reason": f"reflection_ghost(ov={refl_ov:.2f})"})
                                break

                            if static_run >= static_frames:
                                looks_bg = (d_rt is not None and d_rt > 0.52) or (
                                    d_rt is not None and d_bg is not None and d_rt >= d_bg - 0.03
                                )
                                if looks_bg:
                                    # Backtrack static_run - 1 already-pushed frames
                                    for _ in range(min(static_run - 1, len(branch_entries))):
                                        branch_entries.pop()
                                    rejected_log[bid].append({"f": fi, "sid": sid, "reason": "static_bg_lock"})
                                    break

                            if is_single_anc and dist_root > 8 and (dist_root % sa_block == 0):
                                # Single-anchor verified extension: require real foreground vs sky/bg contrast!
                                ok_fg = (
                                    (d_rt is not None and d_rt <= lab_max_root and (d_bg is None or d_bg - d_rt >= lab_margin))
                                    or (mean_diff >= 5.0 and (d_rt is None or d_rt <= lab_reject_dist))
                                )
                                if not ok_fg:
                                    rejected_log[bid].append({"f": fi, "sid": sid, "reason": f"single_anchor_fg_lost(md={mean_diff:.1f})"})
                                    break

                            if into_unconfirmed_gap and (not is_border_tail) and r_pix >= 400 and u < 0.30 and dist_root >= 3:
                                if d_rt is not None and d_rt >= 0.78 and (d_bg is None or d_rt >= d_bg + 0.12):
                                    rejected_log[bid].append({"f": fi, "sid": sid, "reason": f"unconfirmed_tail_drift(d={d_rt:.2f},bg={d_bg})"})
                                    break

                            is_water_blend = (
                                into_unconfirmed_gap
                                and dist_root > 10
                                and d_rt is not None
                                and d_bg is not None
                                and d_rt >= 0.72
                                and d_bg <= 0.45
                                and mean_diff <= 12.0
                            )
                            is_geom_risk = dist_root > 12 and (u < 0.38 or u > 2.2 or ar > max(4.2, 1.6 * r0))
                            is_distorted_drift = (
                                is_geom_risk
                                and d_rt is not None
                                and d_rt > lab_reject_dist
                                and (d_bg is None or d_rt >= d_bg)
                            )
                            if is_distorted_drift or is_water_blend:
                                bad_lab_run += 1
                                if bad_lab_run >= 2:
                                    if branch_entries:
                                        branch_entries.pop()
                                    reason = f"water_bg_blend(d={d_rt:.2f},bg={d_bg:.2f},md={mean_diff:.1f})" if is_water_blend else f"lab_bg_drift(d={d_rt:.2f})"
                                    rejected_log[bid].append({"f": fi, "sid": sid, "reason": reason})
                                    break
                            else:
                                bad_lab_run = 0
                        else:
                            bad_lab_run = 0

                        # Accept this frame on this branch!
                        empty_run = 0
                        branch_entries.append(
                            {
                                "f": fi,
                                "sid": sid,
                                "mask": m,
                                "root_f": rf,
                                "dist": dist_root,
                                "q": q,
                                "exact_root": False,
                            }
                        )
                        # Update rolling stats ONLY on strong non-border steps (prevents template drift!)
                        if (not is_border_tail) and (area_lo <= u <= 2.5) and q <= float(cfg["max_q_strong"]):
                            ref_areas.append(float(pix))
                            ref_diags.append(float(diag))
                        if h_step == 1:
                            vel_hist.append((c[0] - last_c[0], c[1] - last_c[1]))
                            speed_hist.append(disp_raw)
                        last_f, last_m, last_c = fi, m, c
                        fi += direction

                    for ent in branch_entries:
                        accepted[bid].setdefault(ent["f"], []).append(ent)

    # Step 2: Deterministic seam resolution + explicit hard-cut detection
    clean_masks: dict[str, dict[int, np.ndarray]] = {bid: {} for bid in bids}
    cuts_set: dict[str, set[int]] = {bid: set() for bid in bids}
    cut_disagree = float(cfg["cut_disagree_iou"])

    for bid in bids:
        prev_f: int | None = None
        prev_m: np.ndarray | None = None
        prev_sid: str | None = None
        for fi in sorted(accepted[bid].keys()):
            cands = accepted[bid][fi]
            # Prefer exact root -> closest root -> lowest q -> deterministic source_id
            winner = min(
                cands,
                key=lambda e: (0 if e["exact_root"] else 1, e["dist"], round(e["q"], 4), e["sid"]),
            )
            # Emit a hard cut ONLY at an actual source-switch transition frame where the chosen
            # trajectory jumps discontinuously (e.g. V1095 #111->#112 or crossing-seam handoff).
            # Never emit cuts on every frame of a long multi-window overlap, which would shatter
            # continuous frames into 1-frame islands.
            if prev_f is not None and prev_m is not None and fi == prev_f + 1:
                if winner["sid"] != prev_sid and _mask_iou(prev_m, winner["mask"]) < cut_disagree:
                    _, _, _, _, _, d1, c1, _ = _mask_geom(prev_m)
                    _, _, _, _, _, d2, c2, _ = _mask_geom(winner["mask"])
                    if math.hypot(c2[0] - c1[0], c2[1] - c1[1]) > max(12.0, 0.90 * max(d1, d2)):
                        cuts_set[bid].add(fi)
            clean_masks[bid][fi] = winner["mask"]
            prev_f, prev_m, prev_sid = fi, winner["mask"], winner["sid"]

    # Step 3: Cross-bird dominance suppression (large bird >= 4x tiny bird eats tiny bird)
    dom_ratio = float(cfg["dominant_area_ratio"])
    dom_ov = float(cfg["dominant_overlap"])
    all_roots_by_bird: dict[str, set[int]] = {
        bid: set().union(*roots[bid].values()) if roots[bid] else set() for bid in bids
    }
    if len(bids) >= 2:
        for i in range(len(bids)):
            for j in range(len(bids)):
                if i == j:
                    continue
                big, small = bids[i], bids[j]
                if med_root_area[small] <= 0 or med_root_area[big] < dom_ratio * med_root_area[small]:
                    continue
                for fi in sorted(list(clean_masks[small].keys())):
                    if fi in all_roots_by_bird[small]:
                        continue
                    mb = clean_masks[big].get(fi)
                    ms = clean_masks[small].get(fi)
                    if mb is None or ms is None:
                        continue
                    inter = int((ms & mb).sum())
                    sm_pix = max(1, int(ms.sum()))
                    if (inter / sm_pix) >= dom_ov or _mask_iou(ms, mb) >= 0.50:
                        del clean_masks[small][fi]
                        cuts_set[small].add(fi)
                        rejected_log[small].append({"f": fi, "sid": "cross_bird", "reason": f"absorbed_by_{big}"})

    # Step 4: Final root-reachability cleanup (ensures strict idempotency — no orphan islands!)
    final_masks: dict[str, dict[int, np.ndarray]] = {}
    cuts_out: dict[str, list[int]] = {}
    for bid in bids:
        cm = clean_masks[bid]
        if not cm:
            continue
        segs = body_segments(cm, cuts=cuts_set[bid])
        surviving_roots = {rf for rf in all_roots_by_bird[bid] if rf in segs}
        valid_sids = {segs[rf] for rf in surviving_roots}
        kept = {fi: m for fi, m in cm.items() if segs.get(fi) in valid_sids}
        if kept:
            final_masks[bid] = kept
            cuts_out[bid] = sorted(c for c in cuts_set[bid] if min(kept) <= c <= max(kept))

    diag = {
        "roots": {bid: sorted(all_roots_by_bird[bid]) for bid in bids},
        "cuts": cuts_out,
        "rejected_count": {bid: len(rejected_log[bid]) for bid in bids},
        "rejected_sample": {bid: rejected_log[bid][:12] for bid in bids},
    }
    return final_masks, cuts_out, diag


def associate_keyframes_by_sam_masks(
    kf_obs: dict[int, dict[str, Any]],
    body_masks: dict[str, dict[int, np.ndarray]],
    cw: int,
    ch: int,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Assign raw Qwen3-VL detections to SAM 2.1 bird IDs by global Hungarian mask overlap."""
    bids = sorted(body_masks.keys())
    tracks: dict[str, dict[int, dict[str, Any]]] = {bid: {} for bid in bids}
    if not bids:
        return {}

    for fi in sorted(kf_obs.keys()):
        dets = kf_obs[fi]["birds"]
        if not dets:
            continue
        cost = np.full((len(bids), len(dets)), 1.0, dtype=np.float64)
        for bi, bid in enumerate(bids):
            m = body_masks[bid].get(fi)
            if m is None or not m.any():
                continue
            for di, d in enumerate(dets):
                b_s = crop_box_to_score(d["bird_box"], cw, ch)
                ov = _mask_box_match_score(m, b_s)
                if ov >= 0.08:
                    cost[bi, di] = 1.0 - ov
        r_ind, c_ind = linear_sum_assignment(cost)
        for r, c in zip(r_ind, c_ind):
            if cost[r, c] <= 0.92:
                tracks[bids[r]][fi] = dets[c]
    return tracks


# Legacy compatibility entrypoints (used by older unit tests or external scripts)
def track_body_segmented_sam2(
    host: Sam2ModelHost,
    frames_rgb: list[np.ndarray],
    bird_anchors: dict[str, list[tuple[int, list[float]]]],
    all_kfs: list[int],
) -> dict[str, dict[int, np.ndarray]]:
    raw = track_body_raw_sam2(host, frames_rgb, bird_anchors, all_kfs)
    out: dict[str, dict[int, np.ndarray]] = {}
    for bid, binfo in raw["birds"].items():
        merged: dict[int, np.ndarray] = {}
        for _, sinfo in sorted(binfo["sources"].items()):
            merged.update(sinfo["masks"])
        out[bid] = merged
    return out


def filter_body_ripple_ghosts(
    body_masks: dict[str, dict[int, np.ndarray]],
    tracks_kf: dict[str, dict[int, dict[str, Any]]],
    kf_sorted: list[int],
    n_frames: int,
) -> dict[str, dict[int, np.ndarray]]:
    """Pure idempotent compatibility wrapper when called without raw multi-source cache."""
    cleaned: dict[str, dict[int, np.ndarray]] = {}
    for bid, mdict in body_masks.items():
        kf_hit = {f for f in tracks_kf.get(bid, {}).keys() if f in mdict and mdict[f].any()}
        if not kf_hit:
            continue
        segs = body_segments(mdict)
        valid_sids = {segs[f] for f in kf_hit if f in segs}
        out_m = {f: m for f, m in mdict.items() if segs.get(f) in valid_sids and int(m.sum()) >= 4}
        if out_m:
            cleaned[bid] = out_m
    return cleaned
