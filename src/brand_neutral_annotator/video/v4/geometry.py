"""Coordinate transforms, geometry helpers, and mask utilities for Video-AF v4."""
from __future__ import annotations

import math
import pathlib
from typing import Any

import cv2
import numpy as np

from .config import SCORE_H, SCORE_W


def body_segments(
    masks: dict[int, np.ndarray],
    cuts: set[int] | list[int] | None = None,
) -> dict[int, int]:
    """Assign visible frames to contiguous segments.

    Breaks a segment whenever:
      - >= 2 consecutive frames are missing (`f - prev > 2`), OR
      - an explicit hard cut `c` lies in `(prev, f]` (e.g. jump/handoff without empty frames).
    """
    cut_set = sorted(int(c) for c in cuts) if cuts else []
    segments: dict[int, int] = {}
    prev, sid = -4, -1
    for f, mask in sorted(masks.items()):
        if mask is not None and mask.any():
            crossed_cut = bool(cut_set) and any(prev < c <= f for c in cut_set)
            if (f - prev > 2) or crossed_cut:
                sid += 1
            segments[f] = sid
            prev = f
    return segments


def box_area(b: list[float] | tuple[float, ...]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def box_diag(b: list[float] | tuple[float, ...]) -> float:
    return math.hypot(max(0.0, float(b[2]) - float(b[0])), max(0.0, float(b[3]) - float(b[1])))


def box_center(b: list[float] | tuple[float, ...]) -> tuple[float, float]:
    return 0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3]))


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    return inter / max(1e-6, box_area(a) + box_area(b) - inter)


def box_contain_ratio(inner: list[float], outer: list[float]) -> float:
    ia = box_area(inner)
    if ia <= 1e-6:
        return 0.0
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / ia


def crop_box_to_score(b: list[float], cw: int, ch: int) -> list[float]:
    sx, sy = SCORE_W / float(cw), SCORE_H / float(ch)
    return [
        round(max(0.0, min(SCORE_W, float(b[0]) * sx)), 2),
        round(max(0.0, min(SCORE_H, float(b[1]) * sy)), 2),
        round(max(0.0, min(SCORE_W, float(b[2]) * sx)), 2),
        round(max(0.0, min(SCORE_H, float(b[3]) * sy)), 2),
    ]


def score_box_to_crop(b: list[float], cw: int, ch: int) -> list[float]:
    sx, sy = float(cw) / SCORE_W, float(ch) / SCORE_H
    return [float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy]


def crop_pt_to_score(pt: tuple[float, float] | list[float], cw: int, ch: int) -> list[float]:
    sx, sy = SCORE_W / float(cw), SCORE_H / float(ch)
    return [
        round(max(0.0, min(SCORE_W, float(pt[0]) * sx)), 2),
        round(max(0.0, min(SCORE_H, float(pt[1]) * sy)), 2),
    ]


def score_pt_to_crop(pt: tuple[float, float] | list[float], cw: int, ch: int) -> list[float]:
    sx, sy = float(cw) / SCORE_W, float(ch) / SCORE_H
    return [float(pt[0]) * sx, float(pt[1]) * sy]


def valid_box(b: Any) -> bool:
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return False
    try:
        x1, y1, x2, y2 = [float(v) for v in b]
    except Exception:
        return False
    return all(math.isfinite(v) for v in (x1, y1, x2, y2)) and (x2 - x1) >= 1.0 and (y2 - y1) >= 1.0


def valid_pt(p: Any) -> bool:
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        return False
    try:
        x, y = float(p[0]), float(p[1])
    except Exception:
        return False
    return math.isfinite(x) and math.isfinite(y)


def load_clip_center_3_2(video_path: pathlib.Path) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Decode MP4 into exact center 3:2 cropped RGB frames (matches colab_autolabel_v3)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames: list[np.ndarray] = []
    sw = sh = cw = ch = x0 = y0 = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if not frames:
                sh, sw = bgr.shape[:2]
                tw = int(round(sh * 1.5))
                if tw <= sw:
                    cw, ch = tw, sh
                    x0, y0 = (sw - cw) // 2, 0
                else:
                    th = int(round(sw / 1.5))
                    cw, ch = sw, th
                    x0, y0 = 0, (sh - ch) // 2
            crop = bgr[y0 : y0 + ch, x0 : x0 + cw]
            frames.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    vmeta = {
        "source_size": [sw, sh],
        "crop_size": [cw, ch],
        "crop_xyxy_source": [x0, y0, x0 + cw, y0 + ch],
        "frame_count": len(frames),
    }
    return frames, vmeta


def mask_score_to_bbox_and_polys(mask: np.ndarray) -> tuple[list[float] | None, list[list[list[float]]], int]:
    """Extract score-plane bbox, simplified polygons, and pixel count from a (256, 384) bool mask."""
    if mask is None or not mask.any():
        return None, [], 0
    pix = int(mask.sum())
    if pix < 4:
        return None, [], pix
    ys, xs = np.where(mask)
    bbox = [
        round(float(xs.min()), 2),
        round(float(ys.min()), 2),
        round(float(xs.max() + 1), 2),
        round(float(ys.max() + 1), 2),
    ]
    u8 = (mask.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[list[list[float]]] = []
    for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:4]:
        if cv2.contourArea(cnt) < 4.0:
            continue
        eps = max(0.8, 0.012 * cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) >= 3:
            polys.append([[round(float(p[0][0]), 1), round(float(p[0][1]), 1)] for p in approx])
    return bbox, polys, pix


def mask_box_overlap(mask_s: np.ndarray, box_s: list[float]) -> float:
    """IoU between a (256, 384) bool mask and a score-plane xyxy box."""
    if mask_s is None or not mask_s.any():
        return 0.0
    x1 = max(0, int(math.floor(box_s[0])))
    y1 = max(0, int(math.floor(box_s[1])))
    x2 = min(int(SCORE_W), int(math.ceil(box_s[2])))
    y2 = min(int(SCORE_H), int(math.ceil(box_s[3])))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = int(mask_s[y1:y2, x1:x2].sum())
    if inter <= 0:
        return 0.0
    m_area = int(mask_s.sum())
    b_area = (x2 - x1) * (y2 - y1)
    return float(inter) / float(max(1, m_area + b_area - inter))


def mask_support_in_box(mask_s: np.ndarray, box_s: list[float]) -> float:
    """Fraction of box_s pixels covered by mask_s."""
    if mask_s is None or not mask_s.any():
        return 0.0
    x1 = max(0, int(math.floor(box_s[0])))
    y1 = max(0, int(math.floor(box_s[1])))
    x2 = min(int(SCORE_W), int(math.ceil(box_s[2])))
    y2 = min(int(SCORE_H), int(math.ceil(box_s[3])))
    area = max(1, (x2 - x1) * (y2 - y1))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(mask_s[y1:y2, x1:x2].sum()) / float(area)


def head_mask_body_support(head_mask_s: np.ndarray, body_mask_s: np.ndarray, dilate_px: int = 3) -> float:
    """R_HB = |M_H ∩ dilate(M_B)| / |M_H|."""
    if head_mask_s is None or not head_mask_s.any():
        return 0.0
    if body_mask_s is None or not body_mask_s.any():
        return 0.0
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        b_dil = cv2.dilate(body_mask_s.astype(np.uint8), k) > 0
    else:
        b_dil = body_mask_s
    return float((head_mask_s & b_dil).sum()) / float(max(1, int(head_mask_s.sum())))


def fit_robust_translation_scale(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit robust 2D similarity (translation + isotropic scale, no wild rotation) from src_pts -> dst_pts.
    Returns (shift_xy, scale, residuals) where dst_hat = dst_mean + scale * (src - src_mean).
    """
    n = len(src_pts)
    if n == 0:
        return np.zeros(2, dtype=np.float64), 1.0, np.zeros(0, dtype=np.float64)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / max(1e-9, w.sum())
    if n == 1:
        return (dst_pts[0] - src_pts[0]).astype(np.float64), 1.0, np.zeros(1, dtype=np.float64)

    # Iterative Huber reweighting for robustness against 1-2 drifting points
    for _ in range(3):
        sm = (w[:, None] * src_pts).sum(axis=0)
        dm = (w[:, None] * dst_pts).sum(axis=0)
        sc = src_pts - sm
        dc = dst_pts - dm
        denom = float((w * (sc * sc).sum(axis=1)).sum())
        if denom > 1.0:
            num = float((w * (sc * dc).sum(axis=1)).sum())
            scale = max(0.55, min(1.85, num / denom))
        else:
            scale = 1.0
        pred = dm + scale * sc
        res = np.linalg.norm(dst_pts - pred, axis=1)
        med = float(np.median(res)) + 1.5
        w_new = w * np.clip(med / np.maximum(res, med), 0.15, 1.0)
        w = w_new / max(1e-9, w_new.sum())

    sm = (w[:, None] * src_pts).sum(axis=0)
    dm = (w[:, None] * dst_pts).sum(axis=0)
    shift = dm - scale * sm
    pred = shift + scale * src_pts
    res = np.linalg.norm(dst_pts - pred, axis=1)
    return shift, float(scale), res


def pack_masks_npz(out_path: pathlib.Path, masks_by_bird: dict[str, dict[int, np.ndarray]]) -> None:
    npz_dict: dict[str, np.ndarray] = {}
    for bid, mdict in sorted(masks_by_bird.items()):
        valid_fs = sorted(f for f, m in mdict.items() if m is not None and m.any())
        if not valid_fs:
            continue
        fs = np.array(valid_fs, dtype=np.int32)
        packed = np.stack([np.packbits(mdict[f].reshape(-1)) for f in valid_fs], axis=0)
        npz_dict[f"{bid}_f"] = fs
        npz_dict[f"{bid}_m"] = packed
    np.savez_compressed(out_path, **npz_dict)


def load_masks_npz(npz_path: pathlib.Path) -> dict[str, dict[int, np.ndarray]]:
    out_h, out_w = int(SCORE_H), int(SCORE_W)
    out: dict[str, dict[int, np.ndarray]] = {}
    if not npz_path.exists():
        return out
    z = np.load(npz_path)
    try:
        bids = sorted({k[:-2] for k in z.files if k.endswith("_f")})
        for bid in bids:
            fs = z[f"{bid}_f"]
            packed = z[f"{bid}_m"]
            out[bid] = {
                int(f): np.unpackbits(packed[i])[: out_h * out_w].reshape(out_h, out_w).astype(bool)
                for i, f in enumerate(fs)
            }
    finally:
        z.close()
    return out
