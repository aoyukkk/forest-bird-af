"""Unified Stage 1 cache loader preserving dual eyes (eye_points) and source provenance."""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

from .config import MANIFEST_PATH, PILOT6_OUT, SHARD_RESULTS, SCORE_W, SCORE_H
from .geometry import box_area, box_iou, valid_box, valid_pt


def _clean_bird_obs(b: dict[str, Any]) -> dict[str, Any] | None:
    bb = b.get("bird_box")
    if not valid_box(bb):
        return None
    hb = b.get("head_box")
    hb_clean = [float(v) for v in hb] if valid_box(hb) else None

    # Preserve ALL valid eyes (up to 2), never collapsing to singular eye_point!
    raw_eps: list[list[float]] = []
    if isinstance(b.get("eye_points"), list) and b["eye_points"]:
        for ep in b["eye_points"]:
            if valid_pt(ep):
                raw_eps.append([float(ep[0]), float(ep[1])])
    elif valid_pt(b.get("eye_point")):
        ep = b["eye_point"]
        raw_eps.append([float(ep[0]), float(ep[1])])

    # Deduplicate near-identical eye points (< 4 px in crop space)
    dedup_eps: list[list[float]] = []
    for ep in raw_eps:
        if all((ep[0] - k[0]) ** 2 + (ep[1] - k[1]) ** 2 >= 16.0 for k in dedup_eps):
            dedup_eps.append(ep)
    dedup_eps = dedup_eps[:2]

    eye_vis = bool(b.get("eye_visible") and len(dedup_eps) > 0)
    return {
        "bird_box": [float(v) for v in bb],
        "head_box": hb_clean,
        "eye_visible": eye_vis,
        "eye_points": dedup_eps if eye_vis else [],
        "eye_point": dedup_eps[0] if eye_vis else None,
        "eye_occluded_by": b.get("eye_occluded_by") or b.get("eye_reason") or "",
        "pose": b.get("pose") or "",
        "eye_reason": b.get("eye_reason", ""),
        "head_status": b.get("head_status", "visible" if hb_clean else "absent"),
    }


def dedup_frame_birds(birds: list[dict[str, Any]], iou_thr: float = 0.50, *,
                      cw: int = 1080, ch: int = 720) -> list[dict[str, Any]]:
    cleaned = [c for c in (_clean_bird_obs(b) for b in birds) if c is not None]
    cleaned.sort(key=lambda d: box_area(d["bird_box"]), reverse=True)
    kept: list[dict[str, Any]] = []
    def duplicate(a, b):
        iou = box_iou(a["bird_box"], b["bird_box"])
        if iou < iou_thr:
            return False
        if iou <= 0.85:
            if a["head_box"] and b["head_box"] and box_iou(a["head_box"], b["head_box"]) < 0.35:
                return False
            # Nearest pair prevents reversed dual-eye ordering from creating a second bird.
            if a["eye_points"] and b["eye_points"] and min(
                math.hypot((x-u)*SCORE_W/cw, (y-v)*SCORE_H/ch)
                for x, y in a["eye_points"] for u, v in b["eye_points"]
            ) >= 6.0:
                return False
        return True

    for d in cleaned:
        if not any(duplicate(d, k) for k in kept):
            kept.append(d)
    return kept


def load_all_stage1_caches() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return (manifest_by_id, stage1_by_id) across all 248 Open clips with provenance."""
    manifest = {r["id"]: r for r in json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))}
    s1: dict[str, dict[str, Any]] = {}

    # Load pilot6 first (lower precedence if a clip also appears in a newer shard)
    p6_cache = PILOT6_OUT / "stage1_cache_v2.json"
    if p6_cache.exists():
        raw = json.loads(p6_cache.read_text(encoding="utf-8"))
        for cid, entry in raw.items():
            s1[cid] = _normalize_entry(cid, entry, source_tag="pilot6_v2_4b_or_v2")

    # Load shard_0..3 (Qwen3-VL-32B-Instruct)
    for p in sorted(SHARD_RESULTS.glob("shard_*/stage1_cache_v2.json")):
        raw = json.loads(p.read_text(encoding="utf-8"))
        tag = f"{p.parent.name}_qwen32b"
        for cid, entry in raw.items():
            s1[cid] = _normalize_entry(cid, entry, source_tag=tag)

    return manifest, s1


def _normalize_entry(cid: str, entry: dict[str, Any], source_tag: str) -> dict[str, Any]:
    kf_obs: dict[int, dict[str, Any]] = {}
    cw, ch = entry["vmeta"]["crop_size"]
    for fk_str, obs in entry["kf_obs"].items():
        fk = int(fk_str)
        kf_obs[fk] = {
            "birds": dedup_frame_birds(obs.get("birds", []), cw=cw, ch=ch),
            "reflection_boxes": [
                [float(v) for v in rb] for rb in obs.get("reflection_boxes", []) if valid_box(rb)
            ],
        }
    return {
        "clip_id": cid,
        "source_tag": source_tag,
        "vmeta": entry["vmeta"],
        "kf_obs": kf_obs,
    }
