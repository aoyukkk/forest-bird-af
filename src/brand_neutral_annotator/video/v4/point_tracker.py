"""Stage 3A: Continuous-Probability CoTracker3 Multi-Point Head + Independent Dual-Eye Tracker.

Key upgrades over v3 (directly addressing Astra + user findings):
  1) Extracts CONTINUOUS visibility probabilities [0, 1] directly from CoTracker3's underlying model
     (bypassing CoTrackerPredictor's harsh hard-coded thr=0.9 boolean crunch!).
  2) Selects up to 5 eroded interior head points per TRUSTED head anchor (avoiding background corners
     and bill tips) so head motion & disappearance use multi-point robust consensus, never a single fragile dot.
  3) Preserves and independently tracks BOTH eyes (eye_A, eye_B) associated across keyframes via Hungarian
     matching in head-relative coordinates.
  4) ZERO invisible-point fallback! When points disappear (exiting frame / diving underwater), returns
     honest empty/low visibility instead of resurrecting stale points onto the tail.
"""
from __future__ import annotations

import gc
import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .body_sam import best_gpu_dtype
from .config import COTRACKER_LOCAL_REPO, SCORE_H, SCORE_W
from .geometry import body_segments, crop_box_to_score, crop_pt_to_score, score_pt_to_crop


class CoTracker3ContinuousTracker:
    """CoTracker3 offline tracker returning continuous visibility probabilities [0, 1]."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.dtype = best_gpu_dtype()
        if COTRACKER_LOCAL_REPO.exists():
            print(f"[CoTracker3] Loading cotracker3_offline from {COTRACKER_LOCAL_REPO}...", flush=True)
            self.predictor = torch.hub.load(str(COTRACKER_LOCAL_REPO), "cotracker3_offline", source="local").to(device).eval()
        else:
            print("[CoTracker3] Loading cotracker3_offline from torch.hub (facebookresearch/co-tracker)...", flush=True)
            self.predictor = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device).eval()
        orig_fwd = self.predictor.model.forward

        def _chunked_fwd(*args, **kwargs):
            kwargs.setdefault("fmaps_chunk_size", 32)
            return orig_fwd(*args, **kwargs)

        self.predictor.model.forward = _chunked_fwd
        print("[CoTracker3] Loaded OK (continuous vis_prob enabled)!", flush=True)

    def close(self) -> None:
        del self.predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def track_points_continuous(
        self,
        frames_rgb: list[np.ndarray],
        queries_crop: list[tuple[int, float, float]],
        add_support_grid: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Track (t, x_crop, y_crop) queries bidirectionally.
        Returns:
          tracks: (T, N, 2) float32 in crop coordinates
          vis_prob: (T, N) float32 continuous visibility probability in [0, 1]
        """
        n_f = len(frames_rgb)
        if not queries_crop:
            return np.zeros((n_f, 0, 2), dtype=np.float32), np.zeros((n_f, 0), dtype=np.float32)

        ch, cw = frames_rgb[0].shape[:2]
        ih, iw = self.predictor.interp_shape  # (384, 512)
        arr = np.stack([cv2.resize(f, (iw, ih), interpolation=cv2.INTER_LINEAR) for f in frames_rgb], axis=0)
        video = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).float().to(self.device)

        sx = (iw - 1) / float(max(1, cw - 1))
        sy = (ih - 1) / float(max(1, ch - 1))
        n_q = len(queries_crop)
        q = torch.tensor(
            [[[float(t), x * sx, y * sy] for t, x, y in queries_crop]],
            dtype=torch.float32,
            device=self.device,
        )

        # Optionally append a coarse 5x5 support grid for stronger global motion context
        if add_support_grid:
            gx = torch.linspace(iw * 0.1, iw * 0.9, 5, device=self.device)
            gy = torch.linspace(ih * 0.1, ih * 0.9, 5, device=self.device)
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            grid = torch.stack([torch.zeros_like(xx), xx, yy], dim=-1).reshape(1, -1, 3)
            q_full = torch.cat([q, grid], dim=1)
        else:
            q_full = q

        with torch.amp.autocast("cuda", dtype=self.dtype):
            tracks, visibilities, *_ = self.predictor.model.forward(video=video, queries=q_full, iters=6)
            tracks, visibilities = self.predictor._compute_backward_tracks(video, q_full, tracks, visibilities)

        # Slice out only our N user queries (drop support grid)
        tracks = tracks[:, :, :n_q]
        visibilities = visibilities[:, :, :n_q]

        # Enforce exact anchor position & prob=1.0 on each query's exact origin frame
        for qi, (qt, qx, qy) in enumerate(queries_crop):
            if 0 <= qt < n_f:
                tracks[0, qt, qi, 0] = qx * sx
                tracks[0, qt, qi, 1] = qy * sy
                visibilities[0, qt, qi] = 1.0

        tr = tracks[0].float().cpu().numpy()
        vp = visibilities[0].float().cpu().numpy()
        if vp.ndim == 3:
            vp = vp[..., 0]
        # Convert logits to [0, 1] only if outside [0, 1]
        if vp.min() < -0.05 or vp.max() > 1.05:
            vp = 1.0 / (1.0 + np.exp(-np.clip(vp, -20.0, 20.0)))
        vp = np.clip(vp, 0.0, 1.0).astype(np.float32)

        tr[..., 0] /= sx
        tr[..., 1] /= sy

        del video, q, q_full, tracks, visibilities
        torch.cuda.empty_cache()
        return tr.astype(np.float32), vp


def sample_interior_head_points(
    head_box_crop: list[float],
    head_mask_s: np.ndarray | None,
    body_mask_s: np.ndarray | None,
    cw: int,
    ch: int,
) -> list[tuple[float, float]]:
    """Sample 2 to 5 stable interior head points in crop coords (avoiding corners & background!)."""
    x1, y1, x2, y2 = head_box_crop
    hw, hh = x2 - x1, y2 - y1
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    # Very tiny head (< 36 crop px -> ~12 score px): 2-3 tight interior points to avoid correlated noise
    if max(hw, hh) < 36.0:
        cand_crop = [(cx, cy), (cx - 0.16 * hw, cy), (cx + 0.16 * hw, cy)]
    else:
        cand_crop = [
            (cx, cy),
            (cx - 0.22 * hw, cy - 0.12 * hh),
            (cx + 0.22 * hw, cy - 0.12 * hh),
            (cx - 0.18 * hw, cy + 0.16 * hh),
            (cx + 0.18 * hw, cy + 0.16 * hh),
        ]

    # Prefer points strictly inside eroded head_mask (or body_mask if head_mask missing)
    ref_mask = head_mask_s if (head_mask_s is not None and head_mask_s.sum() >= 12) else body_mask_s
    if ref_mask is None and head_mask_s is not None:
        ref_mask = head_mask_s
    if ref_mask is not None and ref_mask.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        eroded = cv2.erode(ref_mask.astype(np.uint8), k) > 0
        use_m = eroded if eroded.sum() >= 6 else ref_mask
        kept: list[tuple[float, float]] = []
        for px, py in cand_crop:
            ps = crop_pt_to_score((px, py), cw, ch)
            ix = max(0, min(int(SCORE_W) - 1, int(round(ps[0]))))
            iy = max(0, min(int(SCORE_H) - 1, int(round(ps[1]))))
            if use_m[iy, ix]:
                kept.append((px, py))
        if len(kept) >= 2:
            return kept
        # Fall back to centroid + 4 quantile interior mask pixels inside head box
        hb_s = crop_box_to_score(head_box_crop, cw, ch)
        bx1, by1 = max(0, int(math.floor(hb_s[0]))), max(0, int(math.floor(hb_s[1])))
        bx2, by2 = min(int(SCORE_W), int(math.ceil(hb_s[2]))), min(int(SCORE_H), int(math.ceil(hb_s[3])))
        sub = use_m[by1:by2, bx1:bx2]
        ys, xs = np.where(sub)
        if len(xs) >= 5:
            gx, gy = xs + bx1, ys + by1
            mcx, mcy = float(gx.mean()), float(gy.mean())
            nearest = int(np.argmin((gx-mcx)**2 + (gy-mcy)**2))
            pts_s = [(float(gx[nearest]), float(gy[nearest]))]
            for qx, qy in ((0.30, 0.35), (0.70, 0.35), (0.35, 0.68), (0.65, 0.68)):
                tx = float(np.quantile(gx, qx))
                ty = float(np.quantile(gy, qy))
                # Snap to nearest actual mask pixel
                di = int(np.argmin((gx - tx) ** 2 + (gy - ty) ** 2))
                pt = (float(gx[di]), float(gy[di]))
                if all(math.hypot(pt[0] - p[0], pt[1] - p[1]) >= 1.8 for p in pts_s):
                    pts_s.append(pt)
            return [tuple(score_pt_to_crop(p, cw, ch)) for p in pts_s[:5]]

        return kept
    # A supplied but empty mask gives no reliable interior points. Only
    # mask-free Studio queries may use the geometric pattern.
    return cand_crop if ref_mask is None else []


def associate_dual_eye_slots(trusted_eye_kfs, segments=None, poses=None, unmatched_cost=0.48):
    """Reset assignment history at each segment or known pose transition."""
    out, history = {}, {}
    previous_segment, previous_pose = None, None
    for f, h, points in sorted(trusted_eye_kfs):
        segment = (segments or {}).get(f, 0)
        pose = (poses or {}).get(f)
        if pose == "unknown":
            pose = None
        if segment != previous_segment or (pose and previous_pose and pose != previous_pose):
            history.clear()
            previous_pose = None
        previous_segment, previous_pose = segment, pose or previous_pose
        points = sorted(points[:2])
        uv = [((x-h[0])/max(1., h[2]-h[0]), (y-h[1])/max(1., h[3]-h[1])) for x, y in points]
        names = ["eye_A", "eye_B"]
        if not history:
            matches = list(enumerate(range(len(points))))
        else:
            # One private dummy per observation allows rejection without forcing a slot swap.
            cost = np.full((len(points), 2+len(points)), unmatched_cost)
            for j, name in enumerate(names):
                if name in history:
                    center = np.median(history[name][-3:], axis=0)
                    cost[:, j] = [math.dist(x, center) for x in uv]
                else:
                    cost[:, j] = unmatched_cost if len(points) < 2 else unmatched_cost-1e-6
            ii, jj = linear_sum_assignment(cost)
            matches = [(i, j) for i, j in zip(ii, jj) if j < 2 and cost[i, j] < unmatched_cost]
        for i, j in matches:
            name = names[j]
            history.setdefault(name, []).append(uv[i])
            out.setdefault(name, []).append((f, points[i]))
    return out


def track_bird_head_and_eyes(
    cotr: CoTracker3ContinuousTracker,
    frames_rgb: list[np.ndarray],
    bid: str,
    b_audit: dict[int, dict[str, Any]],
    head_sam_bird: dict[int, dict[str, Any]],
    body_masks_bird: dict[int, np.ndarray],
    cw: int,
    ch: int,
    eye_candidates: dict[int, dict[str, Any]] | None = None,
    cuts_bird: list[int] | set[int] | None = None,
) -> dict[str, Any]:
    """Run one batched continuous CoTracker3 call per bird tracking BOTH:
      - Eroded interior 2-5 head points per TRUSTED head keyframe, AND
      - Independent Dual-Eye slots (eye_A, eye_B) across all TRUSTED eye keyframes!
    """
    queries: list[tuple[int, float, float]] = []
    head_groups: list[dict[str, Any]] = []  # [{"f": fi, "q_idxs": [...], "src_pts_crop": [...], "box_crop": [...]}]

    for fi, rec in sorted(b_audit.items()):
        if rec["head_status"] != "TRUSTED" or rec["head_box_crop"] is None:
            continue
        hm = head_sam_bird.get(fi, {}).get("mask_s")
        bm = body_masks_bird.get(fi)
        pts = sample_interior_head_points(rec["head_box_crop"], hm, bm, cw, ch)
        if not pts:
            continue
        q_idxs = []
        for px, py in pts:
            q_idxs.append(len(queries))
            queries.append((fi, px, py))
        head_groups.append(
            {
                "f": fi,
                "q_idxs": q_idxs,
                "src_pts_crop": pts,
                "box_crop": rec["head_box_crop"],
                "box_score": rec["head_box_score"],
            }
        )

    segments = body_segments(body_masks_bird, cuts=cuts_bird)
    eyes = {f: r for f, r in (eye_candidates or {}).items() if r["eye_status"] == "TRUSTED"}
    eyes.update({f: r for f, r in b_audit.items()
                 if r["head_status"] == "TRUSTED" and r["eye_status"] == "TRUSTED"})
    trusted_eye_kfs = []
    for f, r in eyes.items():
        hb = r["head_box_crop"]
        if f not in segments or not hb:
            continue
        points = [p for p in r["eye_points_crop"] if 0 <= p[0] < cw and 0 <= p[1] < ch]
        if points:
            trusted_eye_kfs.append((f, hb, points))
    poses = {f: r.get("pose") or ("frontal" if len(r["eye_points_crop"]) == 2 else None)
             for f, r in eyes.items()}
    eye_slots_raw = associate_dual_eye_slots(trusted_eye_kfs, segments, poses)
    eye_slots: dict[str, list[dict[str, Any]]] = {}
    for sname, alist in eye_slots_raw.items():
        slot_entries = []
        for fi, ep in alist:
            qi = len(queries)
            queries.append((fi, ep[0], ep[1]))
            hb = eyes[fi]["head_box_crop"]
            hw, hh = max(1.0, hb[2] - hb[0]), max(1.0, hb[3] - hb[1])
            slot_entries.append(
                {
                    "f": fi,
                    "q_idx": qi,
                    "pt_crop": ep,
                    "source": eyes[fi].get("source", "stage1"),
                    "segment_id": segments[fi],
                    "pose": poses[fi],
                    "verified": not eyes[fi].get("source") or eyes[fi].get("tta_verified", False),
                    "rel_uv": ((ep[0] - hb[0]) / hw, (ep[1] - hb[1]) / hh),
                }
            )
        eye_slots[sname] = slot_entries

    if not queries:
        return {"tr": None, "vp": None, "head_groups": [], "eye_slots": {}, "eye_candidates": eye_candidates or {}}

    tr, vp = cotr.track_points_continuous(frames_rgb, queries, add_support_grid=True)
    return {
        "tr": tr,
        "vp": vp,
        "head_groups": head_groups,
        "eye_slots": eye_slots,
        "eye_candidates": eye_candidates or {},
    }
