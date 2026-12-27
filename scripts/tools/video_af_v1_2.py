"""Video-AF v1.2 Reference Scoring Engine.

Upgrades video-af-v1.1 while preserving 100% backward-comparable VGU-Standard math:
  - Preserves frozen video_af_v1_1.py untouched; this module implements video-af-v1.2.
  - Fixes 4 verified v1.1 scorer bugs:
      1. Per-instance eye_visibility=='unknown' handled cleanly (no longer forced to -0.80 by eff_state!='E')
      2. Decouples spatially_on_target / wrong_scene_target / eye_claim_correct so on-head false eyes
         never contaminate Spatial Hijacks/min; splits loss causes into 4 orthogonal categories
         (dropout, spatial_hijack, semantic_failure, identity_switch)
      3. Designated-target GT-only evaluable mask (identity_verified checked BEFORE abstain/hold/distractor)
      4. reflection_lock_duration_ms reports None (N/A) when GT contains zero reflection distractors;
         hit_eye respects visible_polygons when the GT eye itself is inside visible_polygons
  - Dual headline metrics: VGU-Standard (H=0.80, B=0.55) + VGU-Precision (H=0.70, B=0.40) + Eye-VGU
    + VGU-Spatial-Candidate (continuous near-eye + on-head partial credit)
  - Exact additive VGU decomposition: VGU = G_visible - C_empty - C_out_of_frame - C_dive_absent - C_short_occlusion
  - Temporal continuity card: Free-Selection Switch/s (raw, 125ms-bridged, 100ms-confirmed),
    Flicker/s on stable-GT windows, Motion-Compensated Jitter (px, /head_diag, /r),
    both R_onset and R_confirm @250/500/1000ms + explicit short-window censoring
  - Geometric guidance, normalized eye error (d/D_H), soft near-eye quality (1r..2r),
    scale-stratified buckets (bird area% & head_diag px), full 3x3x3 utility sensitivity,
    radius sensitivity (m in {4,6,8,10}), and 3x3 empty/transient-N cost multiplier matrix
  - Strict run integrity (requires pts_us, refuses missing leakage_group_id in formal bootstrap)

Pure Python standard library only (zero external runtime dependencies).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import pathlib
import random
from typing import Any

PROTOCOL_ID = "video-af-v1.2"
SCORE_W = 384.0
SCORE_H = 256.0
SCORE_AREA = SCORE_W * SCORE_H
VALID_GT_STATES = ("E", "H", "B", "N", "U")
VALID_KINDS = ("eye", "head", "bird")
VALID_ACTIONS = ("guide", "hold")
VALID_NO_TARGET_KINDS = ("empty_scene", "out_of_frame", "short_occlusion", "dive_absent")
VALID_EYE_VIS = ("visible", "hidden", "unknown")

UTILITY_STANDARD: dict[str, Any] = {
    "name": "vgu_standard",
    "best_visible_hit": 1.0,
    "head_when_eye_visible": 0.80,
    "body_when_eye_visible": 0.55,
    "body_when_head_visible": 0.55,
    "abstain": 0.0,
    "overclaimed_eye_in_head": 0.0,
    "overclaimed_eye_in_body": 0.0,
    "overclaimed_head_on_body": 0.0,
    "eye_on_unknown_head": 0.0,
    "eye_on_unknown_body": 0.0,
    "false_eye_on_hidden_head": -0.80,
    "false_eye_on_hidden_body": -0.80,
    "wrong_target_or_distractor": -0.80,
    "no_target_selected": {"bird": -0.70, "head": -0.85, "eye": -1.00},
    "smooth_near_eye": False,
}

UTILITY_PRECISION: dict[str, Any] = dict(
    UTILITY_STANDARD,
    name="vgu_precision",
    head_when_eye_visible=0.70,
    body_when_eye_visible=0.40,
    body_when_head_visible=0.40,
)

UTILITY_SPATIAL_CANDIDATE: dict[str, Any] = dict(
    UTILITY_STANDARD,
    name="vgu_spatial_candidate",
    head_when_eye_visible=0.65,
    body_when_eye_visible=0.35,
    body_when_head_visible=0.45,
    overclaimed_eye_in_head=0.20,
    overclaimed_eye_in_body=0.0,
    false_eye_on_hidden_head=0.0,
    false_eye_on_hidden_body=-0.20,
    smooth_near_eye=True,
)

DEFAULT_EYE_RADIUS: dict[str, float] = {
    "head_diag_ratio": 0.15,
    "min_px": 2.5,
    "max_px": 6.0,
    "fallback_px": 4.0,
}


class ValidationError(ValueError):
    """Raised when GT or predictions violate strict Video-AF v1.2 run integrity."""


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _check_point(pt: Any, label: str) -> tuple[float, float]:
    if not isinstance(pt, (list, tuple)) or len(pt) != 2:
        raise ValidationError(f"{label}: point_xy must be length-2 list")
    x, y = pt[0], pt[1]
    if not (_is_finite_num(x) and _is_finite_num(y)):
        raise ValidationError(f"{label}: non-finite coordinate {pt!r}")
    xf, yf = float(x), float(y)
    if not (0.0 <= xf <= SCORE_W and 0.0 <= yf <= SCORE_H):
        raise ValidationError(f"{label}: point_xy out of [0,{SCORE_W}]x[0,{SCORE_H}]: {pt!r}")
    return xf, yf


def point_in_box(pt: tuple[float, float], box: list[float] | tuple[float, ...]) -> bool:
    x, y = pt
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    return x1 <= x <= x2 and y1 <= y <= y2


def point_in_polygon(pt: tuple[float, float], poly: list[list[float]]) -> bool:
    if len(poly) < 3:
        return False
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = float(poly[i][0]), float(poly[i][1])
        x2, y2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        dx, dy = x2 - x1, y2 - y1
        seg_len2 = dx * dx + dy * dy
        if seg_len2 > 0.0:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / seg_len2))
            px, py = x1 + t * dx, y1 + t * dy
            if math.hypot(x - px, y - py) <= 1e-6:
                return True
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside


def point_in_region(pt: tuple[float, float], reg: dict[str, Any]) -> bool:
    if reg.get("polygon_xy"):
        return point_in_polygon(pt, reg["polygon_xy"])
    if reg.get("polygons_xy"):
        return any(point_in_polygon(pt, p) for p in reg["polygons_xy"])
    if reg.get("box_xyxy"):
        return point_in_box(pt, reg["box_xyxy"])
    return False


def box_diag(box: list[float] | None) -> float | None:
    if not box or len(box) != 4:
        return None
    w = max(0.0, float(box[2]) - float(box[0]))
    h = max(0.0, float(box[3]) - float(box[1]))
    d = math.hypot(w, h)
    return d if d > 0.0 else None


def box_area_pct(box: list[float] | None) -> float | None:
    if not box or len(box) != 4:
        return None
    w = max(0.0, float(box[2]) - float(box[0]))
    h = max(0.0, float(box[3]) - float(box[1]))
    return 100.0 * w * h / SCORE_AREA


def adaptive_eye_radius(head_box: list[float] | None, cfg: dict[str, float] | None = None) -> float:
    c = cfg or DEFAULT_EYE_RADIUS
    diag = box_diag(head_box)
    if diag is None:
        return float(c["fallback_px"])
    return max(float(c["min_px"]), min(float(c["max_px"]), float(c["head_diag_ratio"]) * diag))


def smooth_near_eye_q(z: float) -> float:
    """Hermite smoothstep quality in [0, 1] over normalized distance z = d / r."""
    if z <= 1.0:
        return 1.0
    if z >= 2.0:
        return 0.0
    t = z - 1.0
    return 1.0 - 3.0 * t * t + 2.0 * t * t * t


def resolve_eye_visibility(inst: dict[str, Any]) -> str:
    ev = inst.get("eye_visibility")
    if ev in VALID_EYE_VIS:
        return str(ev)
    return "visible" if inst.get("eyes") else "hidden"


# ---------------------------------------------------------------------------
# Strict Validation & Canonical Indexing
# ---------------------------------------------------------------------------
def validate_and_index(
    clips: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    require_reviewed: bool = True,
    require_pts: bool = True,
    allow_hold: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, dict[int, dict[str, Any]]]]:
    clip_map: dict[str, dict[str, Any]] = {}
    for cl in clips:
        cid = cl.get("clip_id")
        if not cid or cid in clip_map:
            raise ValidationError(f"Invalid or duplicate clip_id: {cid!r}")
        if not cl.get("scenario"):
            raise ValidationError(f"Clip {cid} missing scenario")
        fc = int(cl.get("frame_count", 0))
        if fc <= 0:
            raise ValidationError(f"Clip {cid} invalid frame_count={fc}")
        clip_map[cid] = cl

    gt_by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_gt: set[tuple[str, int]] = set()
    for fr in frames:
        cid = fr.get("clip_id")
        if cid not in clip_map:
            raise ValidationError(f"GT frame references unknown clip_id={cid!r}")
        fi = fr.get("frame_index")
        if not isinstance(fi, int) or fi < 0:
            raise ValidationError(f"GT frame invalid frame_index={fi!r} in {cid}")
        if (cid, fi) in seen_gt:
            raise ValidationError(f"Duplicate GT frame ({cid}, {fi})")
        seen_gt.add((cid, fi))
        st = fr.get("state")
        if st not in VALID_GT_STATES:
            raise ValidationError(f"Invalid GT state={st!r} at ({cid}, {fi})")
        if require_reviewed and not fr.get("reviewed", False):
            raise ValidationError(f"Unreviewed GT frame ({cid}, {fi}) rejected in formal mode")
        if not _is_finite_num(fr.get("pts_us")) or not _is_finite_num(fr.get("duration_us")) or float(fr["duration_us"]) <= 0:
            raise ValidationError(f"Invalid pts_us/duration_us at ({cid}, {fi})")
        gt_by_clip[cid].append(fr)

    for cid, cl in clip_map.items():
        flist = gt_by_clip.get(cid, [])
        if len(flist) != int(cl["frame_count"]):
            raise ValidationError(f"Clip {cid}: GT frame count {len(flist)} != declared {cl['frame_count']}")
        flist.sort(key=lambda r: (float(r["pts_us"]), int(r["frame_index"])))
        for k, fr in enumerate(flist):
            if fr["frame_index"] != k:
                raise ValidationError(f"Clip {cid}: GT frame_index mismatch at pos {k}: got {fr['frame_index']}")
            if k > 0 and float(fr["pts_us"]) <= float(flist[k - 1]["pts_us"]):
                raise ValidationError(f"Clip {cid}: non-monotonic GT pts_us at frame {k}")

    pred_by_clip: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for pr in predictions:
        cid = pr.get("clip_id")
        if cid not in clip_map:
            raise ValidationError(f"Prediction references unknown clip_id={cid!r}")
        fi = pr.get("frame_index")
        if not isinstance(fi, int) or fi < 0:
            raise ValidationError(f"Prediction invalid frame_index={fi!r} in {cid}")
        if fi in pred_by_clip[cid]:
            raise ValidationError(f"Duplicate prediction for ({cid}, {fi})")
        if require_pts and "pts_us" not in pr:
            raise ValidationError(f"Prediction missing required pts_us at ({cid}, {fi})")
        if "pts_us" in pr and not _is_finite_num(pr["pts_us"]):
            raise ValidationError(f"Non-finite prediction pts_us at ({cid}, {fi})")
        sel = pr.get("selected")
        if sel is not None:
            if not isinstance(sel, dict):
                raise ValidationError(f"selected must be dict or null at ({cid}, {fi})")
            if sel.get("kind") not in VALID_KINDS:
                raise ValidationError(f"Invalid selected.kind={sel.get('kind')!r} at ({cid}, {fi})")
            _check_point(sel.get("point_xy"), f"selected({cid},{fi})")
            if not _is_finite_num(sel.get("score")):
                raise ValidationError(f"Invalid selected.score at ({cid}, {fi})")
            act = sel.get("action", "guide")
            if act not in VALID_ACTIONS:
                raise ValidationError(f"Invalid selected.action={act!r} at ({cid}, {fi})")
            if act == "hold" and not allow_hold:
                raise ValidationError(f"Unproven action='hold' rejected at ({cid}, {fi})")
        cands = pr.get("candidates", [])
        if not isinstance(cands, list):
            raise ValidationError(f"candidates must be list at ({cid}, {fi})")
        for ci, c in enumerate(cands):
            if c.get("kind") not in VALID_KINDS:
                raise ValidationError(f"Invalid candidate.kind at ({cid}, {fi})[{ci}]")
            _check_point(c.get("point_xy"), f"cand({cid},{fi})[{ci}]")
            if not _is_finite_num(c.get("score")):
                raise ValidationError(f"Invalid candidate.score at ({cid}, {fi})[{ci}]")
        pred_by_clip[cid][fi] = pr

    for cid, flist in gt_by_clip.items():
        pmap = pred_by_clip.get(cid, {})
        if len(pmap) != len(flist):
            missing = sorted(set(range(len(flist))) - set(pmap.keys()))
            raise ValidationError(f"Clip {cid}: missing prediction frames {missing[:10]}")
        for fr in flist:
            fi = fr["frame_index"]
            pr = pmap[fi]
            if "pts_us" in pr and abs(float(pr["pts_us"]) - float(fr["pts_us"])) > 2000.0:
                raise ValidationError(f"Clip {cid} frame {fi}: pred pts_us {pr['pts_us']} != GT {fr['pts_us']}")

    return clip_map, gt_by_clip, pred_by_clip


# ---------------------------------------------------------------------------
# Single-Frame Evaluator (Fixed unknown, decoupled flags, GT-locked identity)
# ---------------------------------------------------------------------------
def _instance_spatial_match(
    pt: tuple[float, float],
    inst: dict[str, Any],
    eye_cfg: dict[str, float],
) -> tuple[bool, bool, bool, float | None, float, tuple[float, float] | None]:
    """Return (hit_eye, hit_head, hit_body, nearest_eye_dist, eye_radius, matched_eye_gt_pt)."""
    head_box = inst.get("head_bbox_xyxy")
    body_box = inst.get("bird_bbox_xyxy")
    vis_polys = inst.get("visible_polygons")
    rad = adaptive_eye_radius(head_box, eye_cfg)

    in_vis = True
    if vis_polys:
        in_vis = any(point_in_polygon(pt, poly) for poly in vis_polys)

    hit_eye = False
    nearest_d: float | None = None
    nearest_ep: tuple[float, float] | None = None
    eye_vis = resolve_eye_visibility(inst)
    if eye_vis == "visible" and inst.get("eyes"):
        for ep in inst.get("eyes", []):
            ex, ey = float(ep[0]), float(ep[1])
            d = math.hypot(pt[0] - ex, pt[1] - ey)
            if nearest_d is None or d < nearest_d:
                nearest_d = d
                nearest_ep = (ex, ey)
            if d <= rad:
                # If GT eye itself lies inside visible_polygons, require pt to be inside visible_polygons
                # (prevents a branch hole inside the polygon from scoring eye_hit, while never penalizing
                # silhouette eyes whose GT dot sits on the polygon boundary).
                if vis_polys:
                    gt_in_vis = any(point_in_polygon((ex, ey), poly) for poly in vis_polys)
                    if gt_in_vis and not in_vis:
                        continue
                hit_eye = True

    hit_head = bool(hit_eye or (head_box is not None and point_in_box(pt, head_box) and in_vis))
    hit_body = bool(hit_head or (body_box is not None and point_in_box(pt, body_box) and in_vis))
    return hit_eye, hit_head, hit_body, nearest_d, rad, nearest_ep


def _frame_primary_scale(gt: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return (max_bird_area_pct, max_head_diag_px) from GT instances on this frame."""
    areas = [a for ins in gt.get("instances", []) if (a := box_area_pct(ins.get("bird_bbox_xyxy"))) is not None]
    hds = [d for ins in gt.get("instances", []) if (d := box_diag(ins.get("head_bbox_xyxy"))) is not None]
    return (max(areas) if areas else None), (max(hds) if hds else None)


def evaluate_frame(
    gt: dict[str, Any],
    pred: dict[str, Any],
    *,
    utility: dict[str, Any] | None = None,
    eye_cfg: dict[str, float] | None = None,
    designated_bird_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate one frame under frozen Video-AF v1.2 6-step matching with decoupled semantic flags."""
    U = utility or UTILITY_STANDARD
    EC = eye_cfg or DEFAULT_EYE_RADIUS
    st = gt["state"]
    sel = pred.get("selected")
    frame_area_pct, frame_head_diag = _frame_primary_scale(gt)

    out: dict[str, Any] = dict(
        clip_id=gt["clip_id"],
        frame_index=gt["frame_index"],
        pts_us=int(gt["pts_us"]),
        duration_us=int(gt["duration_us"]),
        gt_state=st,
        no_target_kind=gt.get("no_target_kind"),
        declared_kind=sel["kind"] if sel else None,
        action=(sel.get("action", "guide") if sel else None),
        point_xy=(list(sel["point_xy"]) if sel else None),
        u_i=0.0,
        outcome="excluded",
        # Decoupled semantic & spatial flags (v1.2 fix!)
        valid_guidance=False,
        best_level_hit=False,
        eye_guidance=False,
        eye_claim_correct=False,
        spatially_on_target=False,
        spatially_in_head=False,
        correct_identity=False,
        false_eye=False,
        reflection_lock=False,
        wrong_scene_target=False,
        wrong_identity=False,
        identity_evaluable=True,
        matched_bird_id=None,
        matched_eye_gt_pt=None,
        matched_eye_visibility=None,
        nearest_eye_dist_px=None,
        eye_radius_px=None,
        eye_norm_err=None,
        soft_eye_q=0.0,
        frame_bird_area_pct=frame_area_pct,
        frame_head_diag_px=frame_head_diag,
        n_gt_instances=len(gt.get("instances", [])),
    )

    # Step 1: Unscorable frame U
    if st == "U":
        out["identity_evaluable"] = False
        return out

    instances = gt.get("instances", [])

    # Step 1.5 (FIXED in v1.2): Designated-target GT-only evaluable mask checked BEFORE model actions!
    target_inst = None
    if designated_bird_id is not None:
        t_list = [ins for ins in instances if ins.get("bird_id") == designated_bird_id]
        if t_list:
            target_inst = t_list[0]
            if not target_inst.get("identity_verified", True):
                out["outcome"] = "identity_unknown"
                out["identity_evaluable"] = False
                return out

    # Step 2: Abstain or proven hold (non-active guidance)
    if sel is None or sel.get("action", "guide") == "hold":
        out["outcome"] = "hold" if sel is not None else ("quiet" if st == "N" else "abstain")
        out["u_i"] = float(U["abstain"])
        return out

    kind = sel["kind"]
    pt = (float(sel["point_xy"][0]), float(sel["point_xy"][1]))

    # Step 3: Confirmed no-target frame N
    if st == "N":
        out["outcome"] = f"no_target_false_{kind}"
        out["u_i"] = float(U["no_target_selected"][kind])
        out["wrong_scene_target"] = True
        if kind == "eye":
            out["false_eye"] = True
        return out

    # Step 4: Distractor / foreground occlusion / reflection spatial exclusion
    for dist in gt.get("distractors", []):
        if point_in_region(pt, dist):
            dkind = str(dist.get("kind", "distractor"))
            is_refl = "reflection" in dkind.lower()
            out["outcome"] = "reflection_lock" if is_refl else f"distractor_{dkind}"
            out["u_i"] = float(U["wrong_target_or_distractor"])
            out["wrong_scene_target"] = True
            out["reflection_lock"] = is_refl
            if kind == "eye" and st != "E":
                out["false_eye"] = True
            return out

    # Step 5: Resolve target instances (designated vs free)
    if designated_bird_id is not None:
        other_insts = [ins for ins in instances if ins.get("bird_id") != designated_bird_id]
        if target_inst is None:
            for oin in other_insts:
                he, hh, hb, _, _, _ = _instance_spatial_match(pt, oin, EC)
                if he or hh or hb:
                    out["outcome"] = "wrong_identity"
                    out["u_i"] = float(U["wrong_target_or_distractor"])
                    out["wrong_scene_target"] = True
                    out["wrong_identity"] = True
                    out["matched_bird_id"] = oin.get("bird_id")
                    return out
            out["outcome"] = f"no_target_false_{kind}"
            out["u_i"] = float(U["no_target_selected"][kind])
            out["wrong_scene_target"] = True
            if kind == "eye":
                out["false_eye"] = True
            return out
        t_evis = resolve_eye_visibility(target_inst)
        if t_evis == "visible" and target_inst.get("eyes"):
            eff_state = "E"
        elif target_inst.get("head_bbox_xyxy") is not None:
            eff_state = "H"
        else:
            eff_state = "B"
        eval_list = [target_inst]
    else:
        eff_state = st
        eval_list = instances

    # Step 6: Evaluate matches across allowed instances (strict per-instance eye_visibility!)
    best_eval = None
    best_rank = (-999.0, -999, -999.0)
    # Track unambiguous multi-bird spatial overlap for free-selection identity tracking
    spatially_matched_ids: list[str] = []

    for inst in eval_list:
        hit_eye, hit_head, hit_body, near_d, rad, near_ep = _instance_spatial_match(pt, inst, EC)
        if not (hit_eye or hit_head or hit_body):
            continue
        bid = inst.get("bird_id")
        if bid is not None:
            spatially_matched_ids.append(bid)
        eye_vis = resolve_eye_visibility(inst)
        hd = box_diag(inst.get("head_bbox_xyxy"))
        e_norm = (near_d / hd) if (near_d is not None and hd is not None and hd > 0.0) else None
        sq = smooth_near_eye_q(near_d / rad) if (near_d is not None and hit_head and eye_vis == "visible") else 0.0

        # Instance-level best state (in multi-bird Free mode, compare against frame eff_state for fallback)
        if kind == "eye":
            if hit_eye:
                u_val = float(U["best_visible_hit"])
                out_lbl = "eye_hit"
                vg, bl, eg, ec, fe = True, True, True, True, False
            elif eye_vis == "visible":
                # Visible eye exists on this instance, missed strict radius but landed on head/body
                if hit_head:
                    if U.get("smooth_near_eye", False):
                        u_val = float(U["overclaimed_eye_in_head"]) + (1.0 - float(U["overclaimed_eye_in_head"])) * sq
                    else:
                        u_val = float(U["overclaimed_eye_in_head"])
                    out_lbl = "overclaimed_eye_on_head"
                else:
                    u_val = float(U["overclaimed_eye_in_body"])
                    out_lbl = "overclaimed_eye_on_body"
                vg, bl, eg, ec, fe = False, False, False, False, False
            elif eye_vis == "unknown":
                # FIXED v1.2: unknown eye visibility NEVER triggers hidden-eye -0.80 penalty!
                u_val = float(U["eye_on_unknown_head"] if hit_head else U["eye_on_unknown_body"])
                out_lbl = "eye_on_unknown_head" if hit_head else "eye_on_unknown_body"
                vg, bl, eg, ec, fe = False, False, False, False, False
            else:
                # Explicitly hidden eye yet declared eye
                u_val = float(U["false_eye_on_hidden_head"] if hit_head else U["false_eye_on_hidden_body"])
                out_lbl = "false_eye_on_hidden_head" if hit_head else "false_eye_on_hidden_body"
                vg, bl, eg, ec, fe = False, False, False, False, True
        elif kind == "head":
            if hit_head:
                if eff_state == "H":
                    u_val, out_lbl, vg, bl, eg, ec, fe = float(U["best_visible_hit"]), "head_best_hit", True, True, False, False, False
                else:
                    u_val, out_lbl, vg, bl, eg, ec, fe = float(U["head_when_eye_visible"]), "head_fallback_hit", True, False, False, False, False
            else:
                u_val, out_lbl, vg, bl, eg, ec, fe = float(U["overclaimed_head_on_body"]), "overclaimed_head_on_body", False, False, False, False, False
        else:  # kind == "bird"
            if eff_state == "B":
                u_val, out_lbl, vg, bl, eg, ec, fe = float(U["best_visible_hit"]), "body_best_hit", True, True, False, False, False
            elif eff_state == "H":
                u_val, out_lbl, vg, bl, eg, ec, fe = float(U["body_when_head_visible"]), "body_fallback_hit", True, False, False, False, False
            else:
                u_val, out_lbl, vg, bl, eg, ec, fe = float(U["body_when_eye_visible"]), "body_fallback_hit", True, False, False, False, False

        rank = (u_val, 1 if bl else 0, sq)
        if rank > best_rank:
            best_rank = rank
            best_eval = (u_val, out_lbl, vg, bl, eg, ec, fe, bid, hit_head, eye_vis, near_d, rad, e_norm, sq, near_ep)

    if best_eval is not None:
        (u_val, out_lbl, vg, bl, eg, ec, fe, bid, hit_head, eye_vis, near_d, rad, e_norm, sq, near_ep) = best_eval
        out.update(
            u_i=u_val,
            outcome=out_lbl,
            valid_guidance=vg,
            best_level_hit=bl,
            eye_guidance=eg,
            eye_claim_correct=ec,
            spatially_on_target=True,
            spatially_in_head=hit_head,
            correct_identity=True,
            false_eye=fe,
            wrong_scene_target=False,  # FIXED v1.2: on-target semantic errors are NOT scene hijacks!
            matched_bird_id=bid if len(set(spatially_matched_ids)) <= 1 or designated_bird_id is not None else bid,
            ambiguous_bird_overlap=(len(set(spatially_matched_ids)) > 1 and designated_bird_id is None),
            matched_eye_gt_pt=(list(near_ep) if near_ep is not None else None),
            matched_eye_visibility=eye_vis,
            nearest_eye_dist_px=(round(near_d, 4) if near_d is not None else None),
            eye_radius_px=round(rad, 4),
            eye_norm_err=(round(e_norm, 5) if e_norm is not None else None),
            soft_eye_q=round(sq, 5),
        )
        return out

    # Designated mode: check if hit OTHER bird
    if designated_bird_id is not None:
        for oin in instances:
            if oin.get("bird_id") == designated_bird_id:
                continue
            he, hh, hb, _, _, _ = _instance_spatial_match(pt, oin, EC)
            if he or hh or hb:
                out["outcome"] = "wrong_identity"
                out["u_i"] = float(U["wrong_target_or_distractor"])
                out["wrong_scene_target"] = True
                out["wrong_identity"] = True
                out["matched_bird_id"] = oin.get("bird_id")
                return out

    # Background miss on visible frame
    out["outcome"] = "background_miss"
    out["u_i"] = float(U["wrong_target_or_distractor"])
    out["wrong_scene_target"] = True
    if kind == "eye" and eff_state != "E":
        out["false_eye"] = True
    return out


# ---------------------------------------------------------------------------
# VGU Main Score + Exact Additive Decomposition + Eye-VGU
# ---------------------------------------------------------------------------
def compute_vgu(
    clip_map: dict[str, dict[str, Any]],
    audits_by_clip: dict[str, list[dict[str, Any]]],
    *,
    lambda_empty: float = 1.0,
    lambda_transient_n: float = 1.0,
) -> dict[str, Any]:
    """Compute scenario-balanced VGU and exact additive decomposition:
       VGU = G_visible - C_empty - C_out_of_frame - C_dive_absent - C_short_occlusion
    """
    per_clip: dict[str, dict[str, Any]] = {}
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for cid, cl in sorted(clip_map.items()):
        rows = audits_by_clip[cid]
        t_valid = sum(r["duration_us"] for r in rows if r["gt_state"] != "U")
        t_excl = sum(r["duration_us"] for r in rows if r["gt_state"] == "U")
        if t_valid <= 0:
            rec = dict(
                scenario=cl["scenario"],
                leakage_group_id=cl.get("leakage_group_id"),
                A_v=0.0, D_v=0.0, A_vis=0.0,
                A_nt={k: 0.0 for k in VALID_NO_TARGET_KINDS},
                clip_vgu=None, valid_ms=0.0, excluded_ms=t_excl / 1000.0,
            )
            per_clip[cid] = rec
            continue

        sum_vis = 0.0
        sum_nt = {k: 0.0 for k in VALID_NO_TARGET_KINDS}
        sum_p = 0.0
        for r in rows:
            gs = r["gt_state"]
            if gs == "U":
                continue
            dur = float(r["duration_us"])
            if gs in ("E", "H", "B"):
                sum_vis += dur * r["u_i"]
                sum_p += dur
            else:
                ntk = r.get("no_target_kind") or "empty_scene"
                if ntk not in sum_nt:
                    ntk = "empty_scene"
                mult = lambda_empty if ntk == "empty_scene" else lambda_transient_n
                sum_nt[ntk] += dur * r["u_i"] * mult

        a_vis = sum_vis / t_valid
        a_nt = {k: sum_nt[k] / t_valid for k in VALID_NO_TARGET_KINDS}
        a_v = a_vis + sum(a_nt.values())
        d_v = sum_p / t_valid
        clip_norm = (100.0 * a_v / d_v) if d_v > 0.0 else None
        rec = dict(
            scenario=cl["scenario"],
            leakage_group_id=cl.get("leakage_group_id"),
            A_v=a_v,
            D_v=d_v,
            A_vis=a_vis,
            A_nt=a_nt,
            clip_vgu=round(clip_norm, 4) if clip_norm is not None else None,
            valid_ms=t_valid / 1000.0,
            excluded_ms=t_excl / 1000.0,
        )
        per_clip[cid] = rec
        by_scenario[cl["scenario"]].append(rec)

    scen_stats = {}
    sum_mean_a = 0.0
    sum_mean_d = 0.0
    sum_mean_vis = 0.0
    sum_mean_nt = {k: 0.0 for k in VALID_NO_TARGET_KINDS}

    for sc, items in sorted(by_scenario.items()):
        n = len(items)
        ma = sum(x["A_v"] for x in items) / n
        md = sum(x["D_v"] for x in items) / n
        mvis = sum(x["A_vis"] for x in items) / n
        mnt = {k: sum(x["A_nt"][k] for x in items) / n for k in VALID_NO_TARGET_KINDS}
        sum_mean_a += ma
        sum_mean_d += md
        sum_mean_vis += mvis
        for k in VALID_NO_TARGET_KINDS:
            sum_mean_nt[k] += mnt[k]
        scen_stats[sc] = dict(
            clips=n,
            mean_A_v=round(ma, 6),
            mean_D_v=round(md, 6),
            scenario_vgu=round(100.0 * ma / md, 4) if md > 0.0 else None,
            empty_net_cost_per_clip=round(ma, 6) if md == 0.0 else None,
        )

    vgu = (100.0 * sum_mean_a / sum_mean_d) if sum_mean_d > 0.0 else 0.0
    g_vis = (100.0 * sum_mean_vis / sum_mean_d) if sum_mean_d > 0.0 else 0.0
    costs = {k: (-100.0 * sum_mean_nt[k] / sum_mean_d) if sum_mean_d > 0.0 else 0.0 for k in VALID_NO_TARGET_KINDS}
    recon = g_vis - sum(costs.values())

    return dict(
        vgu=round(vgu, 4),
        vgu_exact=vgu,
        sum_mean_D=round(sum_mean_d, 6),
        decomposition=dict(
            G_visible=round(g_vis, 4),
            C_empty=round(costs["empty_scene"], 4),
            C_out_of_frame=round(costs["out_of_frame"], 4),
            C_dive_absent=round(costs["dive_absent"], 4),
            C_short_occlusion=round(costs["short_occlusion"], 4),
            C_no_target_total=round(sum(costs.values()), 4),
            check_diff=round(abs(recon - vgu), 10),
        ),
        scenarios=scen_stats,
        per_clip=per_clip,
    )


def compute_eye_vgu(
    clip_map: dict[str, dict[str, Any]],
    audits_by_clip: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute Eye-VGU: strict eye-guidance net utility normalized by eye-visible duration D_E.

    Rules (no head/body fallback credit):
      - E frame + eye_hit -> +1.00
      - E frame + non-eye / abstain / overclaimed eye -> 0.00 (background/distractor eye -> -0.80)
      - Verified hidden eye + false eye -> -0.80
      - N frame + false eye -> -1.00
      - Unknown eye + on-head eye -> 0.00
    """
    by_sc: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for cid, cl in sorted(clip_map.items()):
        rows = audits_by_clip[cid]
        t_valid = sum(r["duration_us"] for r in rows if r["gt_state"] != "U")
        if t_valid <= 0:
            continue
        sum_ue = 0.0
        sum_de = 0.0
        for r in rows:
            gs = r["gt_state"]
            if gs == "U":
                continue
            dur = float(r["duration_us"])
            if gs == "E":
                sum_de += dur
            dk = r["declared_kind"]
            if dk != "eye" or r["action"] == "hold":
                ue = 0.0
            elif r["eye_guidance"]:
                ue = 1.0
            elif gs == "N":
                ue = -1.0
            elif r["wrong_scene_target"]:
                ue = -0.80
            elif r["false_eye"]:
                ue = -0.80
            else:
                ue = 0.0
            sum_ue += dur * ue
        by_sc[cl["scenario"]].append((sum_ue / t_valid, sum_de / t_valid))

    sum_a = sum(sum(x[0] for x in v) / len(v) for v in by_sc.values())
    sum_d = sum(sum(x[1] for x in v) / len(v) for v in by_sc.values())
    val = (100.0 * sum_a / sum_d) if sum_d > 0.0 else 0.0
    return dict(eye_vgu=round(val, 4), eye_vgu_exact=val, sum_mean_D_E=round(sum_d, 6))


# ---------------------------------------------------------------------------
# Temporal Event Evaluator (Both R_onset and R_confirm + short-window censoring)
# ---------------------------------------------------------------------------
def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def evaluate_events(
    events: list[dict[str, Any]],
    audits_by_clip: dict[str, list[dict[str, Any]]],
    *,
    stable_min_ms: float = 100.0,
    thresholds_ms: tuple[float, ...] = (250.0, 500.0, 1000.0),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    per_event: list[dict[str, Any]] = []
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ev in events:
        cid = ev["clip_id"]
        if cid not in audits_by_clip:
            continue
        rows = audits_by_clip[cid]
        sf = int(ev["start_frame"])
        ef = min(int(ev.get("end_frame_exclusive", len(rows))), len(rows))
        if sf >= ef:
            continue
        elig = ev.get("eligible_level", "eye" if str(ev["kind"]).endswith("_eye") else "any")
        kind = ev["kind"]
        start_pts = int(ev.get("start_pts_us", rows[sf]["pts_us"]))
        window_ms = sum(r["duration_us"] for r in rows[sf:ef]) / 1000.0
        too_short = window_ms < stable_min_ms - 1e-6

        def _hit(r: dict[str, Any]) -> bool:
            return bool(r["eye_guidance"]) if elig == "eye" else bool(r["valid_guidance"])

        run_start_idx = None
        run_dur_us = 0
        onset_ms = None
        confirm_ms = None
        if not too_short:
            for idx in range(sf, ef):
                r = rows[idx]
                if _hit(r):
                    if run_start_idx is None:
                        run_start_idx = idx
                        run_dur_us = 0
                    run_dur_us += r["duration_us"]
                    if run_dur_us >= stable_min_ms * 1000.0 - 1e-6:
                        onset_ms = (rows[run_start_idx]["pts_us"] - start_pts) / 1000.0
                        confirm_ms = (r["pts_us"] - start_pts) / 1000.0
                        break
                else:
                    run_start_idx = None
                    run_dur_us = 0

        rec = dict(
            event_id=ev.get("event_id", f"{cid}_{kind}_{sf}"),
            clip_id=cid,
            kind=kind,
            eligible_level=elig,
            start_frame=sf,
            end_frame_exclusive=ef,
            window_ms=round(window_ms, 2),
            too_short_censored=too_short,
            success=onset_ms is not None,
            L_onset_ms=round(onset_ms, 2) if onset_ms is not None else None,
            L_confirm_ms=round(confirm_ms, 2) if confirm_ms is not None else None,
        )
        per_event.append(rec)
        by_kind[kind].append(rec)

    summary = {}
    for kind, recs in sorted(by_kind.items()):
        evaluable = [r for r in recs if not r["too_short_censored"]]
        too_short_n = len(recs) - len(evaluable)
        succ = [r for r in evaluable if r["success"]]
        fail = [r for r in evaluable if not r["success"]]
        onsets = [r["L_onset_ms"] for r in succ]
        confirms = [r["L_confirm_ms"] for r in succ]
        rates_onset = {}
        rates_confirm = {}
        for thr in thresholds_ms:
            elig_o = [r for r in evaluable if r["window_ms"] >= thr + stable_min_ms - 1e-6]
            hit_o = sum(1 for r in elig_o if r["success"] and r["L_onset_ms"] <= thr + 1e-6)
            rates_onset[f"R_onset@{int(thr)}ms"] = dict(
                rate=round(hit_o / len(elig_o), 4) if elig_o else None,
                hits=hit_o, eligible=len(elig_o), censored=len(recs) - len(elig_o),
            )
            elig_c = [r for r in evaluable if r["window_ms"] >= thr - 1e-6]
            hit_c = sum(1 for r in elig_c if r["success"] and r["L_confirm_ms"] <= thr + 1e-6)
            rates_confirm[f"R_confirm@{int(thr)}ms"] = dict(
                rate=round(hit_c / len(elig_c), 4) if elig_c else None,
                hits=hit_c, eligible=len(elig_c), censored=len(recs) - len(elig_c),
            )
        summary[kind] = dict(
            total=len(recs),
            evaluable=len(evaluable),
            too_short_censored=too_short_n,
            success=len(succ),
            failed=len(fail),
            in_window_success_rate=round(len(succ) / len(evaluable), 4) if evaluable else None,
            L_onset_p50_ms=round(_percentile(onsets, 0.50), 2) if onsets else None,
            L_onset_p90_ms=round(_percentile(onsets, 0.90), 2) if onsets else None,
            L_confirm_p50_ms=round(_percentile(confirms, 0.50), 2) if confirms else None,
            L_confirm_p90_ms=round(_percentile(confirms, 0.90), 2) if confirms else None,
            recall_onset=rates_onset,
            recall_confirm=rates_confirm,
        )
    return per_event, summary


# ---------------------------------------------------------------------------
# Stability, Continuity, Flicker, Motion-Compensated Jitter & Geometry
# ---------------------------------------------------------------------------
def evaluate_stability_and_continuity(
    gt_by_clip: dict[str, list[dict[str, Any]]],
    audits_by_clip: dict[str, list[dict[str, Any]]],
    *,
    stable_min_ms: float = 100.0,
    false_lock_diag_ms: float = 500.0,
    switch_bridge_ms: float = 125.0,
) -> dict[str, Any]:
    t_vis_us = t_valid_us = t_best_us = 0
    t_eye_gt_us = t_eye_hit_us = 0
    t_false_eye_us = t_refl_us = 0
    gt_has_reflection_distractors = any(
        "reflection" in str(d.get("kind", "")).lower()
        for fl in gt_by_clip.values()
        for fr in fl
        for d in fr.get("distractors", [])
    )

    # 4 orthogonal loss event counters
    dropouts = 0
    spatial_hijacks = 0
    semantic_failures = 0
    id_switch_losses = 0
    longest_loss_us = 0
    loss_recoveries_ms: list[float] = []

    # 4-way no-target accumulators
    nt_stats: dict[str, dict[str, Any]] = defaultdict(lambda: dict(
        total_us=0, false_us=0, false_eye_us=0, hold_us=0,
        false_events=0, ge_500ms_events=0, longest_false_us=0,
        clips_total=0, clips_zero_fp=0, residual_ms_list=[],
    ))

    # Free-selection continuity (multi-bird frames where >=2 distinct birds exist)
    multi_bird_comp_us = 0
    multi_bird_raw_switches = 0
    multi_bird_bridged_switches = 0
    multi_bird_confirmed_switches = 0
    multi_bird_dwells_ms: list[float] = []

    # Flicker on stable-GT windows
    stable_gt_us = 0
    flicker_total = 0
    flicker_presence = 0
    flicker_eye_head = 0
    flicker_head_body = 0

    # Motion-compensated eye jitter
    mc_jitter_px: list[float] = []
    mc_jitter_norm_head: list[float] = []
    mc_jitter_r: list[float] = []
    radial_bias_px: list[float] = []
    consec_eye_gt_pairs = 0
    consec_eye_hit_pairs = 0

    # Geometric guidance breakdown
    geom_counts: Counter[str] = Counter()
    norm_eye_errs: list[float] = []
    soft_eye_qs: list[float] = []

    for cid, rows in sorted(audits_by_clip.items()):
        gt_frames = gt_by_clip[cid]
        locked = False
        run_valid_us = 0
        in_loss = False
        loss_start_pts = None
        cur_loss_us = 0
        was_visible_prev = False

        clip_nt_seen: set[str] = set()
        clip_nt_fp: set[str] = set()
        cur_nt_kind: str | None = None
        cur_nt_false_us = 0
        in_false_event = False
        in_residual = False
        residual_us = 0
        residual_kind: str | None = None

        # Multi-bird continuity trackers
        prev_mb_bid: str | None = None
        last_mb_bid: str | None = None
        mb_gap_us = 0
        cur_dwell_bid: str | None = None
        cur_dwell_us = 0
        last_confirmed_bid: str | None = None
        cand_confirm_bid: str | None = None
        cand_confirm_us = 0

        # Flicker & jitter trackers
        prev_gt_sig = None
        prev_z = None
        prev_eye_gt_map: dict[str, tuple[float, float]] = {}
        prev_eye_hit_rec: tuple[str, tuple[float, float], tuple[float, float]] | None = None

        def _flush_false_run(ntk: str | None):
            nonlocal cur_nt_false_us, in_false_event
            if in_false_event and ntk is not None:
                sb = nt_stats[ntk]
                sb["longest_false_us"] = max(sb["longest_false_us"], cur_nt_false_us)
                if cur_nt_false_us >= false_lock_diag_ms * 1000.0 - 1e-6:
                    sb["ge_500ms_events"] += 1
            cur_nt_false_us = 0
            in_false_event = False

        def _flush_residual():
            nonlocal in_residual, residual_us, residual_kind
            if in_residual and residual_kind is not None:
                nt_stats[residual_kind]["residual_ms_list"].append(residual_us / 1000.0)
            in_residual = False
            residual_us = 0
            residual_kind = None

        def _flush_dwell():
            nonlocal cur_dwell_bid, cur_dwell_us
            if cur_dwell_bid is not None and cur_dwell_us > 0:
                multi_bird_dwells_ms.append(cur_dwell_us / 1000.0)
            cur_dwell_bid = None
            cur_dwell_us = 0

        for r, fr in zip(rows, gt_frames):
            dur = r["duration_us"]
            gs = r["gt_state"]

            # Geometry accounting on visible frames
            if gs in ("E", "H", "B"):
                oc = r["outcome"]
                geom_counts[oc] += 1
                if oc == "overclaimed_eye_on_head" and r["nearest_eye_dist_px"] is not None and r["eye_radius_px"]:
                    ratio = r["nearest_eye_dist_px"] / r["eye_radius_px"]
                    if ratio <= 1.5:
                        geom_counts["overclaimed_eye_1.0_1.5r"] += 1
                    elif ratio <= 2.0:
                        geom_counts["overclaimed_eye_1.5_2.0r"] += 1
                    else:
                        geom_counts["overclaimed_eye_gt_2.0r"] += 1
                if r["eye_norm_err"] is not None and r["declared_kind"] == "eye" and r["matched_eye_visibility"] == "visible":
                    norm_eye_errs.append(r["eye_norm_err"])
                if gs == "E":
                    soft_eye_qs.append(r["soft_eye_q"] if (r["declared_kind"] == "eye" and r["spatially_in_head"]) else 0.0)

            if r["false_eye"]:
                t_false_eye_us += dur
            if r["reflection_lock"]:
                t_refl_us += dur

            # Flicker on stable GT windows
            gt_bids = tuple(sorted(str(ins.get("bird_id", i)) for i, ins in enumerate(fr.get("instances", []))))
            cur_gt_sig = (gs, gt_bids)
            cur_z = "none" if (r["declared_kind"] is None or r["action"] == "hold") else r["declared_kind"]
            if gs in ("E", "H", "B") and prev_gt_sig == cur_gt_sig and prev_z is not None:
                stable_gt_us += dur
                if cur_z != prev_z:
                    flicker_total += 1
                    pair = {cur_z, prev_z}
                    if "none" in pair:
                        flicker_presence += 1
                    elif pair == {"eye", "head"}:
                        flicker_eye_head += 1
                    elif pair == {"head", "body"} or pair == {"head", "bird"}:
                        flicker_head_body += 1
            prev_gt_sig = cur_gt_sig if gs in ("E", "H", "B") else None
            prev_z = cur_z if gs in ("E", "H", "B") else None

            # Motion-compensated eye jitter (same bird_id with visible eye on t-1 and t)
            cur_eye_gt_map: dict[str, tuple[float, float]] = {}
            for idx_i, ins in enumerate(fr.get("instances", [])):
                if resolve_eye_visibility(ins) == "visible" and ins.get("eyes"):
                    bkey = str(ins.get("bird_id", idx_i))
                    cur_eye_gt_map[bkey] = (float(ins["eyes"][0][0]), float(ins["eyes"][0][1]))
            if any(k in prev_eye_gt_map for k in cur_eye_gt_map):
                consec_eye_gt_pairs += 1
            if r["eye_guidance"] and r["point_xy"] is not None and r["matched_eye_gt_pt"] is not None and r["matched_bird_id"] is not None:
                bkey = str(r["matched_bird_id"])
                p_cur = (float(r["point_xy"][0]), float(r["point_xy"][1]))
                g_cur = (float(r["matched_eye_gt_pt"][0]), float(r["matched_eye_gt_pt"][1]))
                radial_bias_px.append(math.hypot(p_cur[0] - g_cur[0], p_cur[1] - g_cur[1]))
                if prev_eye_hit_rec is not None and prev_eye_hit_rec[0] == bkey:
                    consec_eye_hit_pairs += 1
                    _, p_prev, g_prev = prev_eye_hit_rec
                    dp = (p_cur[0] - p_prev[0], p_cur[1] - p_prev[1])
                    dg = (g_cur[0] - g_prev[0], g_cur[1] - g_prev[1])
                    j_px = math.hypot(dp[0] - dg[0], dp[1] - dg[1])
                    mc_jitter_px.append(j_px)
                    if r["frame_head_diag_px"]:
                        mc_jitter_norm_head.append(j_px / r["frame_head_diag_px"])
                    if r["eye_radius_px"]:
                        mc_jitter_r.append(j_px / r["eye_radius_px"])
                prev_eye_hit_rec = (bkey, p_cur, g_cur)
            else:
                prev_eye_hit_rec = None
            prev_eye_gt_map = cur_eye_gt_map

            # Multi-bird Free-Selection continuity
            if gs in ("E", "H", "B") and r["n_gt_instances"] >= 2:
                multi_bird_comp_us += dur
                unambig = r["valid_guidance"] and r["matched_bird_id"] is not None and not r.get("ambiguous_bird_overlap", False)
                if unambig:
                    bid = str(r["matched_bird_id"])
                    if prev_mb_bid is not None and bid != prev_mb_bid:
                        multi_bird_raw_switches += 1
                    if last_mb_bid is not None and bid != last_mb_bid and mb_gap_us <= switch_bridge_ms * 1000.0 + 1e-6:
                        multi_bird_bridged_switches += 1
                    prev_mb_bid = bid
                    last_mb_bid = bid
                    mb_gap_us = 0
                    if cur_dwell_bid == bid:
                        cur_dwell_us += dur
                    else:
                        _flush_dwell()
                        cur_dwell_bid = bid
                        cur_dwell_us = dur
                    # 100ms confirmed switch tracking
                    if cand_confirm_bid == bid:
                        cand_confirm_us += dur
                    else:
                        cand_confirm_bid = bid
                        cand_confirm_us = dur
                    if cand_confirm_us >= stable_min_ms * 1000.0 - 1e-6:
                        if last_confirmed_bid is not None and last_confirmed_bid != bid:
                            multi_bird_confirmed_switches += 1
                        last_confirmed_bid = bid
                else:
                    prev_mb_bid = None
                    mb_gap_us += dur
                    _flush_dwell()
                    cand_confirm_bid = None
                    cand_confirm_us = 0
            else:
                prev_mb_bid = last_mb_bid = last_confirmed_bid = cand_confirm_bid = None
                mb_gap_us = cand_confirm_us = 0
                _flush_dwell()

            # Core stability & no-target state machine
            if gs in ("E", "H", "B"):
                _flush_false_run(cur_nt_kind)
                _flush_residual()
                cur_nt_kind = None
                was_visible_prev = True

                t_vis_us += dur
                if r["valid_guidance"]:
                    t_valid_us += dur
                if r["best_level_hit"]:
                    t_best_us += dur
                if gs == "E":
                    t_eye_gt_us += dur
                    if r["eye_guidance"]:
                        t_eye_hit_us += dur

                if r["valid_guidance"]:
                    run_valid_us += dur
                    if not locked and run_valid_us >= stable_min_ms * 1000.0 - 1e-6:
                        locked = True
                        if in_loss and loss_start_pts is not None:
                            loss_recoveries_ms.append((r["pts_us"] - loss_start_pts) / 1000.0)
                            in_loss = False
                            loss_start_pts = None
                    cur_loss_us = 0
                else:
                    run_valid_us = 0
                    cur_loss_us += dur
                    longest_loss_us = max(longest_loss_us, cur_loss_us)
                    if locked:
                        locked = False
                        in_loss = True
                        loss_start_pts = r["pts_us"]
                        # FIXED v1.2: 4 orthogonal failure causes!
                        if r["outcome"] in ("abstain", "hold"):
                            dropouts += 1
                        elif r["wrong_identity"]:
                            id_switch_losses += 1
                        elif r["wrong_scene_target"]:
                            spatial_hijacks += 1
                        else:
                            semantic_failures += 1
            elif gs == "N":
                locked = False
                run_valid_us = 0
                in_loss = False
                loss_start_pts = None
                cur_loss_us = 0

                ntk = r.get("no_target_kind") or "empty_scene"
                if cur_nt_kind is not None and cur_nt_kind != ntk:
                    _flush_false_run(cur_nt_kind)
                    _flush_residual()
                cur_nt_kind = ntk
                clip_nt_seen.add(ntk)
                sb = nt_stats[ntk]
                sb["total_us"] += dur
                is_active_false = bool(r["wrong_scene_target"])
                if r["outcome"] == "hold":
                    sb["hold_us"] += dur

                if was_visible_prev:
                    in_residual = True
                    residual_us = 0
                    residual_kind = ntk
                    was_visible_prev = False

                if is_active_false:
                    clip_nt_fp.add(ntk)
                    sb["false_us"] += dur
                    if r["false_eye"]:
                        sb["false_eye_us"] += dur
                    if not in_false_event:
                        sb["false_events"] += 1
                        in_false_event = True
                    cur_nt_false_us += dur
                    if in_residual:
                        residual_us += dur
                else:
                    _flush_false_run(ntk)
                    _flush_residual()
            else:  # U
                _flush_false_run(cur_nt_kind)
                _flush_residual()
                cur_nt_kind = None
                locked = False
                run_valid_us = 0
                in_loss = False
                loss_start_pts = None
                cur_loss_us = 0
                was_visible_prev = False

        _flush_false_run(cur_nt_kind)
        _flush_residual()
        _flush_dwell()
        for ntk in clip_nt_seen:
            nt_stats[ntk]["clips_total"] += 1
            if ntk not in clip_nt_fp:
                nt_stats[ntk]["clips_zero_fp"] += 1

    vis_min = t_vis_us / 60_000_000.0
    total_losses = dropouts + spatial_hijacks + semantic_failures + id_switch_losses
    nt_out = {}
    for ntk, sb in sorted(nt_stats.items()):
        nt_min = sb["total_us"] / 60_000_000.0
        res_list = sb["residual_ms_list"]
        nt_out[ntk] = dict(
            total_s=round(sb["total_us"] / 1e6, 3),
            FAR_time=round(sb["false_us"] / sb["total_us"], 5) if sb["total_us"] else None,
            false_ms=round(sb["false_us"] / 1000.0, 2),
            false_eye_ms=round(sb["false_eye_us"] / 1000.0, 2),
            prediction_hold_ms=round(sb["hold_us"] / 1000.0, 2),
            zero_fp_clip_rate=round(sb["clips_zero_fp"] / sb["clips_total"], 4) if sb["clips_total"] else None,
            clips_zero_fp=sb["clips_zero_fp"],
            clips_total=sb["clips_total"],
            false_locks_per_min=round(sb["false_events"] / nt_min, 3) if nt_min > 0 else 0.0,
            false_lock_events=sb["false_events"],
            ge_500ms_false_locks=sb["ge_500ms_events"],
            longest_false_lock_ms=round(sb["longest_false_us"] / 1000.0, 2),
            residual_p50_ms=round(_percentile(res_list, 0.50), 2) if res_list else None,
            residual_p90_ms=round(_percentile(res_list, 0.90), 2) if res_list else None,
            residual_max_ms=round(max(res_list), 2) if res_list else None,
            residual_le_125ms_cnt=sum(1 for x in res_list if 0 < x <= 125.0),
            residual_le_250ms_cnt=sum(1 for x in res_list if 0 < x <= 250.0),
        )

    mb_s = multi_bird_comp_us / 1e6
    sg_s = stable_gt_us / 1e6
    return dict(
        valid_guidance_ratio=round(t_valid_us / t_vis_us, 5) if t_vis_us else None,
        best_level_ratio=round(t_best_us / t_vis_us, 5) if t_vis_us else None,
        fallback_only_ratio=round((t_valid_us - t_best_us) / t_vis_us, 5) if t_vis_us else None,
        eye_guidance_ratio=round(t_eye_hit_us / t_eye_gt_us, 5) if t_eye_gt_us else None,
        # 4 orthogonal loss categories (v1.2)
        dropouts=dropouts,
        dropouts_per_min=round(dropouts / vis_min, 3) if vis_min > 0 else 0.0,
        spatial_hijacks=spatial_hijacks,
        spatial_hijacks_per_min=round(spatial_hijacks / vis_min, 3) if vis_min > 0 else 0.0,
        semantic_failures=semantic_failures,
        semantic_failures_per_min=round(semantic_failures / vis_min, 3) if vis_min > 0 else 0.0,
        id_switch_losses=id_switch_losses,
        id_switch_losses_per_min=round(id_switch_losses / vis_min, 3) if vis_min > 0 else 0.0,
        total_loss_events_per_min=round(total_losses / vis_min, 3) if vis_min > 0 else 0.0,
        longest_loss_ms=round(longest_loss_us / 1000.0, 2),
        loss_recovery_count=len(loss_recoveries_ms),
        loss_recovery_p50_ms=round(_percentile(loss_recoveries_ms, 0.50), 2) if loss_recoveries_ms else None,
        false_eye_duration_ms=round(t_false_eye_us / 1000.0, 2),
        reflection_lock_duration_ms=(round(t_refl_us / 1000.0, 2) if gt_has_reflection_distractors else None),
        no_target_by_kind=nt_out,
        free_continuity=dict(
            comparable_multi_bird_s=round(mb_s, 2),
            raw_switches=multi_bird_raw_switches,
            raw_switches_per_s=round(multi_bird_raw_switches / mb_s, 3) if mb_s > 0 else None,
            bridged_125ms_switches=multi_bird_bridged_switches,
            bridged_125ms_switches_per_s=round(multi_bird_bridged_switches / mb_s, 3) if mb_s > 0 else None,
            confirmed_100ms_switches=multi_bird_confirmed_switches,
            confirmed_100ms_switches_per_s=round(multi_bird_confirmed_switches / mb_s, 3) if mb_s > 0 else None,
            median_dwell_ms=round(_percentile(multi_bird_dwells_ms, 0.50), 2) if multi_bird_dwells_ms else None,
        ),
        flicker=dict(
            stable_gt_s=round(sg_s, 2),
            flicker_per_s=round(flicker_total / sg_s, 3) if sg_s > 0 else None,
            presence_flicker_per_s=round(flicker_presence / sg_s, 3) if sg_s > 0 else None,
            eye_head_flicker_per_s=round(flicker_eye_head / sg_s, 3) if sg_s > 0 else None,
            head_body_flicker_per_s=round(flicker_head_body / sg_s, 3) if sg_s > 0 else None,
        ),
        motion_compensated_jitter=dict(
            pairs=len(mc_jitter_px),
            coverage_ratio=round(consec_eye_hit_pairs / consec_eye_gt_pairs, 4) if consec_eye_gt_pairs else None,
            p50_px=round(_percentile(mc_jitter_px, 0.50), 3) if mc_jitter_px else None,
            p95_px=round(_percentile(mc_jitter_px, 0.95), 3) if mc_jitter_px else None,
            p50_norm_head=round(_percentile(mc_jitter_norm_head, 0.50), 5) if mc_jitter_norm_head else None,
            p95_norm_head=round(_percentile(mc_jitter_norm_head, 0.95), 5) if mc_jitter_norm_head else None,
            p50_r=round(_percentile(mc_jitter_r, 0.50), 4) if mc_jitter_r else None,
            p95_r=round(_percentile(mc_jitter_r, 0.95), 4) if mc_jitter_r else None,
            mean_radial_bias_px=round(sum(radial_bias_px) / len(radial_bias_px), 3) if radial_bias_px else None,
        ),
        geometric_guidance=dict(
            outcome_counts=dict(sorted(geom_counts.items())),
            mean_soft_eye_q_on_E=round(sum(soft_eye_qs) / len(soft_eye_qs), 5) if soft_eye_qs else None,
            norm_eye_err_p50=round(_percentile(norm_eye_errs, 0.50), 5) if norm_eye_errs else None,
            norm_eye_err_p90=round(_percentile(norm_eye_errs, 0.90), 5) if norm_eye_errs else None,
        ),
    )


# ---------------------------------------------------------------------------
# Scale-Stratified Evaluator (Bird Area% & Head Diag px)
# ---------------------------------------------------------------------------
def evaluate_scale_stratified(
    audits_by_clip: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    area_bins = [("<1%", 0.0, 1.0), ("1-3%", 1.0, 3.0), ("3-10%", 3.0, 10.0), ("10-25%", 10.0, 25.0), (">=25%", 25.0, 1e9)]
    head_bins = [("<16px", 0.0, 16.0), ("16-28px", 16.0, 28.0), ("28-40px", 28.0, 40.0), ("40-64px", 40.0, 64.0), (">=64px", 64.0, 1e9)]

    def _agg(bins, field_name):
        acc = {lbl: dict(frames=0, clips=set(), us=0, u_us=0.0, valid_us=0, e_us=0, e_hit_us=0) for lbl, _, _ in bins}
        for cid, rows in audits_by_clip.items():
            for r in rows:
                if r["gt_state"] not in ("E", "H", "B"):
                    continue
                val = r.get(field_name)
                if val is None:
                    continue
                for lbl, lo, hi in bins:
                    if lo <= val < hi:
                        b = acc[lbl]
                        dur = r["duration_us"]
                        b["frames"] += 1
                        b["clips"].add(cid)
                        b["us"] += dur
                        b["u_us"] += dur * r["u_i"]
                        if r["valid_guidance"]:
                            b["valid_us"] += dur
                        if r["gt_state"] == "E":
                            b["e_us"] += dur
                            if r["eye_guidance"]:
                                b["e_hit_us"] += dur
                        break
        out = {}
        for lbl, _, _ in bins:
            b = acc[lbl]
            e_s = b["e_us"] / 1e6
            out[lbl] = dict(
                frames=b["frames"],
                clips=len(b["clips"]),
                total_s=round(b["us"] / 1e6, 2),
                e_seconds=round(e_s, 2),
                low_support=(e_s < 10.0 or len(b["clips"]) < 5),
                mean_u_x100=round(100.0 * b["u_us"] / b["us"], 2) if b["us"] else None,
                valid_pct=round(100.0 * b["valid_us"] / b["us"], 2) if b["us"] else None,
                eye_hit_pct=round(100.0 * b["e_hit_us"] / b["e_us"], 2) if b["e_us"] else None,
            )
        return out

    return dict(
        by_bird_area_pct=_agg(area_bins, "frame_bird_area_pct"),
        by_head_diag_px=_agg(head_bins, "frame_head_diag_px"),
    )


# ---------------------------------------------------------------------------
# Tie-Group Invariant video-eye-ap-v1
# ---------------------------------------------------------------------------
def _coco_ap_101_from_points(recalls: list[float], precisions: list[float]) -> float:
    if not recalls:
        return 0.0
    total = 0.0
    for k in range(101):
        r_thr = k / 100.0
        best_p = 0.0
        for r, p in zip(recalls, precisions):
            if r >= r_thr - 1e-12 and p > best_p:
                best_p = p
        total += best_p
    return total / 101.0


def evaluate_video_eye_ap(
    gt_by_clip: dict[str, list[dict[str, Any]]],
    pred_by_clip: dict[str, dict[int, dict[str, Any]]],
    *,
    eye_threshold: float = 0.5,
    mode: str = "all-candidates",
    eye_cfg: dict[str, float] | None = None,
) -> dict[str, Any]:
    EC = eye_cfg or DEFAULT_EYE_RADIUS
    gt_eyes: dict[tuple[str, int], list[tuple[tuple[float, float], float]]] = {}
    total_gt = 0
    total_frames = 0
    total_duration_us = 0

    for cid, flist in gt_by_clip.items():
        for fr in flist:
            if fr["state"] == "U":
                continue
            key = (cid, fr["frame_index"])
            total_frames += 1
            total_duration_us += int(fr["duration_us"])
            elist = []
            if fr["state"] in ("E", "H", "B"):
                for inst in fr.get("instances", []):
                    if resolve_eye_visibility(inst) == "visible":
                        rad = adaptive_eye_radius(inst.get("head_bbox_xyxy"), EC)
                        for ep in inst.get("eyes", []):
                            elist.append(((float(ep[0]), float(ep[1])), rad))
            gt_eyes[key] = elist
            total_gt += len(elist)

    by_score: dict[float, list[tuple[tuple[str, int], float, float, int]]] = defaultdict(list)
    total_preds = 0
    for cid, flist in gt_by_clip.items():
        pmap = pred_by_clip[cid]
        for fr in flist:
            if fr["state"] == "U":
                continue
            fi = fr["frame_index"]
            pr = pmap[fi]
            if mode == "selected-only":
                sel = pr.get("selected")
                items = [sel] if (sel is not None and sel["kind"] == "eye" and sel.get("action", "guide") == "guide") else []
            else:
                items = [c for c in pr.get("candidates", []) if c["kind"] == "eye"]
            for oi, c in enumerate(items):
                sc = round(float(c["score"]), 9)
                px, py = float(c["point_xy"][0]), float(c["point_xy"][1])
                by_score[sc].append(((cid, fi), px, py, oi))
                total_preds += 1

    matched = {k: [False] * len(v) for k, v in gt_eyes.items()}
    cum_tp = cum_pred = op_tp = op_pred = 0
    recalls: list[float] = []
    precisions: list[float] = []

    for sc in sorted(by_score.keys(), reverse=True):
        per_frame: dict[tuple[str, int], list[tuple[float, float, int]]] = defaultdict(list)
        for key, px, py, oi in by_score[sc]:
            per_frame[key].append((px, py, oi))

        group_tp = group_n = 0
        for key, plist in per_frame.items():
            plist.sort(key=lambda t: (round(t[0], 6), round(t[1], 6), t[2]))
            gts = gt_eyes[key]
            flags = matched[key]
            for px, py, _ in plist:
                group_n += 1
                best_j, best_d = -1, float("inf")
                for j, (gpt, rad) in enumerate(gts):
                    if flags[j]:
                        continue
                    d = math.hypot(px - gpt[0], py - gpt[1])
                    if d <= rad and d < best_d:
                        best_d, best_j = d, j
                if best_j >= 0:
                    flags[best_j] = True
                    group_tp += 1

        cum_tp += group_tp
        cum_pred += group_n
        if total_gt > 0 and cum_pred > 0:
            recalls.append(cum_tp / total_gt)
            precisions.append(cum_tp / cum_pred)
        if sc >= eye_threshold - 1e-12:
            op_tp = cum_tp
            op_pred = cum_pred

    ap = _coco_ap_101_from_points(recalls, precisions) if total_gt > 0 else None
    op_fp = op_pred - op_tp
    op_fn = total_gt - op_tp
    op_p = op_tp / op_pred if op_pred > 0 else (1.0 if total_gt == 0 else 0.0)
    op_r = op_tp / total_gt if total_gt > 0 else None
    op_f1 = (2 * op_p * op_r / (op_p + op_r)) if (op_r is not None and (op_p + op_r) > 0) else 0.0
    total_min = total_duration_us / 60_000_000.0

    return dict(
        protocol="video-eye-ap-v1",
        mode=mode,
        eye_ap=round(ap * 100.0, 4) if ap is not None else None,
        eye_ap_exact=ap,
        gt_eyes=total_gt,
        pred_eyes=total_preds,
        candidates_per_frame=round(total_preds / total_frames, 4) if total_frames else 0.0,
        operating_point=dict(
            threshold=eye_threshold,
            tp=op_tp, fp=op_fp, fn=op_fn,
            precision=round(op_p, 5),
            recall=round(op_r, 5) if op_r is not None else None,
            f1=round(op_f1, 5),
            fp_per_frame=round(op_fp / total_frames, 5) if total_frames else 0.0,
            fp_per_min=round(op_fp / total_min, 3) if total_min > 0 else 0.0,
        ),
    )


# ---------------------------------------------------------------------------
# Designated Target Identity Evaluator (GT-Only Pre-Determined Denominator)
# ---------------------------------------------------------------------------
def evaluate_designated_target(
    gt_frames: list[dict[str, Any]],
    pred_map: dict[int, dict[str, Any]],
    designated_bird_id: str,
    *,
    crossing_end_frame: int | None = None,
    utility: dict[str, Any] | None = None,
    eye_cfg: dict[str, float] | None = None,
) -> dict[str, Any]:
    audits = [
        evaluate_frame(fr, pred_map[fr["frame_index"]], utility=utility, eye_cfg=eye_cfg, designated_bird_id=designated_bird_id)
        for fr in gt_frames
    ]
    eval_us = correct_us = wrong_id_us = abstain_us = unknown_us = 0
    id_switches = 0
    prev_bird = None
    post_eval_us = post_correct_us = 0

    for r in audits:
        dur = r["duration_us"]
        if r["gt_state"] in ("U", "N"):
            continue
        if not r["identity_evaluable"]:
            unknown_us += dur
            continue
        eval_us += dur
        if r["valid_guidance"] and r["matched_bird_id"] == designated_bird_id:
            correct_us += dur
            if prev_bird is not None and prev_bird != designated_bird_id:
                id_switches += 1
            prev_bird = designated_bird_id
        elif r["wrong_identity"]:
            wrong_id_us += dur
            if prev_bird is None or prev_bird != r["matched_bird_id"]:
                id_switches += 1
            prev_bird = r["matched_bird_id"]
        elif r["outcome"] in ("abstain", "hold"):
            abstain_us += dur

        if crossing_end_frame is not None and r["frame_index"] >= crossing_end_frame:
            post_eval_us += dur
            if r["valid_guidance"] and r["matched_bird_id"] == designated_bird_id:
                post_correct_us += dur

    return dict(
        designated_bird_id=designated_bird_id,
        id_correct_time_ratio=round(correct_us / eval_us, 5) if eval_us else None,
        evaluable_ms=round(eval_us / 1000.0, 2),
        correct_ms=round(correct_us / 1000.0, 2),
        wrong_id_ms=round(wrong_id_us / 1000.0, 2),
        abstain_ms=round(abstain_us / 1000.0, 2),
        identity_unknown_ms=round(unknown_us / 1000.0, 2),
        id_switches=id_switches,
        post_crossing_retention=round(post_correct_us / post_eval_us, 5) if post_eval_us else None,
    )


# ---------------------------------------------------------------------------
# Stratified Paired Bootstrap (Strict leakage_group_id)
# ---------------------------------------------------------------------------
def paired_bootstrap_vgu(
    vgu_a: dict[str, Any],
    vgu_b: dict[str, Any],
    *,
    resamples: int = 10000,
    seed: int = 20261222,
    strict_leakage_group: bool = True,
) -> dict[str, Any]:
    rng = random.Random(seed)
    pc_a = vgu_a["per_clip"]
    pc_b = vgu_b["per_clip"]
    if set(pc_a.keys()) != set(pc_b.keys()):
        raise ValidationError("paired_bootstrap_vgu requires identical clip_id sets in A and B")

    by_sc_grp: dict[str, dict[str, list[tuple[float, float, float, float]]]] = defaultdict(lambda: defaultdict(list))
    wins_a = wins_b = ties = 0
    for cid in sorted(pc_a.keys()):
        ra = pc_a[cid]
        rb = pc_b[cid]
        sc_a = ra.get("scenario")
        sc_b = rb.get("scenario")
        if not sc_a or not sc_b or sc_a != sc_b:
            raise ValidationError(f"Clip {cid} scenario mismatch in paired bootstrap: A={sc_a!r}, B={sc_b!r}")
        gid_a = ra.get("leakage_group_id")
        gid_b = rb.get("leakage_group_id")
        if strict_leakage_group:
            if not gid_a or not gid_b:
                raise ValidationError(
                    f"Clip {cid} missing required leakage_group_id in formal bootstrap: A={gid_a!r}, B={gid_b!r}"
                )
            if gid_a != gid_b:
                raise ValidationError(
                    f"Clip {cid} leakage_group_id mismatch in formal bootstrap: A={gid_a!r}, B={gid_b!r}"
                )
            gid = str(gid_a)
        else:
            if gid_a and gid_b and gid_a != gid_b:
                raise ValidationError(
                    f"Clip {cid} leakage_group_id mismatch in paired bootstrap: A={gid_a!r}, B={gid_b!r}"
                )
            gid = str(gid_a or gid_b or cid)
        by_sc_grp[sc_a][gid].append((ra["A_v"], ra["D_v"], rb["A_v"], rb["D_v"]))
        if ra["A_v"] > rb["A_v"] + 1e-9:
            wins_a += 1
        elif rb["A_v"] > ra["A_v"] + 1e-9:
            wins_b += 1
        else:
            ties += 1

    sc_lists = {sc: list(gmap.values()) for sc, gmap in sorted(by_sc_grp.items())}
    total_groups = sum(len(v) for v in sc_lists.values())
    diffs: list[float] = []
    for _ in range(resamples):
        sa_a = sd_a = sa_b = sd_b = 0.0
        for groups in sc_lists.values():
            k = len(groups)
            sampled = [groups[rng.randrange(k)] for _ in range(k)]
            clips_flat = [item for g in sampled for item in g]
            n = len(clips_flat)
            sa_a += sum(x[0] for x in clips_flat) / n
            sd_a += sum(x[1] for x in clips_flat) / n
            sa_b += sum(x[2] for x in clips_flat) / n
            sd_b += sum(x[3] for x in clips_flat) / n
        va = 100.0 * sa_a / sd_a if sd_a > 0 else 0.0
        vb = 100.0 * sa_b / sd_b if sd_b > 0 else 0.0
        diffs.append(va - vb)

    diffs.sort()
    obs = vgu_a["vgu_exact"] - vgu_b["vgu_exact"]
    return dict(
        delta_vgu=round(obs, 4),
        ci95_low=round(diffs[int(0.025 * resamples)], 4),
        ci95_high=round(diffs[int(0.975 * resamples)], 4),
        boot_prop_a_gt_b=round(sum(1 for d in diffs if d > 0) / resamples, 4),
        clips=len(pc_a),
        leakage_groups=total_groups,
        clip_wins_a=wins_a,
        clip_wins_b=wins_b,
        clip_ties=ties,
        resamples=resamples,
    )


# ---------------------------------------------------------------------------
# Full End-to-End Evaluator + Comprehensive Sensitivity Matrices
# ---------------------------------------------------------------------------
def evaluate_run(
    clips: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    events: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    eye_threshold: float = 0.5,
    require_reviewed: bool = True,
    require_pts: bool = True,
    allow_hold: bool = True,
    eye_cfg: dict[str, float] | None = None,
    stable_min_ms: float = 100.0,
    include_sensitivities: bool = True,
) -> dict[str, Any]:
    clip_map, gt_by_clip, pred_by_clip = validate_and_index(
        clips, frames, predictions,
        require_reviewed=require_reviewed,
        require_pts=require_pts,
        allow_hold=allow_hold,
    )

    def _audit_all(util_cfg: dict[str, Any], ec_cfg: dict[str, float] | None = None) -> dict[str, list[dict[str, Any]]]:
        return {
            cid: [evaluate_frame(fr, pred_by_clip[cid][fr["frame_index"]], utility=util_cfg, eye_cfg=ec_cfg or eye_cfg) for fr in flist]
            for cid, flist in gt_by_clip.items()
        }

    audits_std = _audit_all(UTILITY_STANDARD)
    audits_prec = _audit_all(UTILITY_PRECISION)
    audits_spat = _audit_all(UTILITY_SPATIAL_CANDIDATE)

    vgu_std = compute_vgu(clip_map, audits_std)
    vgu_prec = compute_vgu(clip_map, audits_prec)
    vgu_spat = compute_vgu(clip_map, audits_spat)
    eye_vgu = compute_eye_vgu(clip_map, audits_std)

    ev_list, ev_sum = evaluate_events(events, audits_std, stable_min_ms=stable_min_ms)
    stab = evaluate_stability_and_continuity(gt_by_clip, audits_std, stable_min_ms=stable_min_ms)
    scale_strat = evaluate_scale_stratified(audits_std)
    eye_ap_all = evaluate_video_eye_ap(gt_by_clip, pred_by_clip, eye_threshold=eye_threshold, mode="all-candidates", eye_cfg=eye_cfg)
    eye_ap_sel = evaluate_video_eye_ap(gt_by_clip, pred_by_clip, eye_threshold=eye_threshold, mode="selected-only", eye_cfg=eye_cfg)

    sens = None
    if include_sensitivities:
        # 1) Full 3x3x3 utility sensitivity (H x B x Wrong, keeping false_eye separable)
        u_grid = []
        for h_val in (0.70, 0.80, 0.90):
            for b_val in (0.40, 0.55, 0.70):
                for w_val in (-0.60, -0.80, -1.00):
                    u_c = dict(
                        UTILITY_STANDARD,
                        head_when_eye_visible=h_val,
                        body_when_eye_visible=b_val,
                        body_when_head_visible=b_val,
                        wrong_target_or_distractor=w_val,
                    )
                    # Fast re-map directly from audits_std outcomes without redoing geometry!
                    aud_m = _remap_utility_fast(audits_std, u_c)
                    vr = compute_vgu(clip_map, aud_m)
                    u_grid.append(dict(H=h_val, B=b_val, W=w_val, vgu=vr["vgu"]))

        # 2) Separate false_eye_on_hidden sweep
        fe_grid = []
        for fe_val in (0.0, -0.40, -0.80, -1.00):
            u_c = dict(UTILITY_STANDARD, false_eye_on_hidden_head=fe_val, false_eye_on_hidden_body=fe_val)
            vr = compute_vgu(clip_map, _remap_utility_fast(audits_std, u_c))
            fe_grid.append(dict(false_eye_u=fe_val, vgu=vr["vgu"]))

        # 3) 3x3 Empty x Transient-N multiplier matrix
        nt_grid = []
        for le in (0.5, 1.0, 2.0):
            for lt in (0.5, 1.0, 2.0):
                vr = compute_vgu(clip_map, audits_std, lambda_empty=le, lambda_transient_n=lt)
                nt_grid.append(dict(lambda_empty=le, lambda_transient_n=lt, vgu=vr["vgu"]))

        # 4) Radius max_px sensitivity m in {4, 6, 8, 10}
        rad_grid = []
        base_ec = dict(eye_cfg or DEFAULT_EYE_RADIUS)
        for m_px in (4.0, 6.0, 8.0, 10.0):
            ec_m = dict(base_ec, max_px=m_px)
            if abs(m_px - base_ec["max_px"]) < 1e-9:
                vr_m = vgu_std
                eye_r_m = stab["eye_guidance_ratio"]
                ap_m = eye_ap_all["eye_ap"]
            else:
                aud_r = _audit_all(UTILITY_STANDARD, ec_m)
                vr_m = compute_vgu(clip_map, aud_r)
                t_e = sum(r["duration_us"] for fl in aud_r.values() for r in fl if r["gt_state"] == "E")
                t_eh = sum(r["duration_us"] for fl in aud_r.values() for r in fl if r["gt_state"] == "E" and r["eye_guidance"])
                eye_r_m = round(t_eh / t_e, 5) if t_e else None
                ap_m = evaluate_video_eye_ap(gt_by_clip, pred_by_clip, eye_threshold=eye_threshold, mode="all-candidates", eye_cfg=ec_m)["eye_ap"]
            rad_grid.append(dict(max_px=m_px, vgu=vr_m["vgu"], eye_guidance_ratio=eye_r_m, eye_ap_all=ap_m))

        sens = dict(
            utility_3x3x3=u_grid,
            utility_min_vgu=min(x["vgu"] for x in u_grid),
            utility_max_vgu=max(x["vgu"] for x in u_grid),
            false_eye_sweep=fe_grid,
            no_target_cost_3x3=nt_grid,
            eye_radius_sweep=rad_grid,
        )

    return dict(
        protocol=PROTOCOL_ID,
        vgu_standard=vgu_std["vgu"],
        vgu_precision=vgu_prec["vgu"],
        vgu_spatial_candidate=vgu_spat["vgu"],
        eye_vgu=eye_vgu["eye_vgu"],
        vgu_standard_detail=vgu_std,
        vgu_precision_detail=vgu_prec,
        vgu_spatial_candidate_detail=vgu_spat,
        eye_vgu_detail=eye_vgu,
        temporal_events=ev_sum,
        stability_and_continuity=stab,
        scale_stratified=scale_strat,
        video_eye_ap_all=eye_ap_all,
        video_eye_ap_selected=eye_ap_sel,
        sensitivities=sens,
        frame_audits=audits_std,
        event_records=ev_list,
    )


def _remap_utility_fast(
    audits_by_clip: dict[str, list[dict[str, Any]]],
    u_cfg: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Remap u_i from already-computed outcome labels (0 geometry recomputation)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for cid, rows in audits_by_clip.items():
        nlist = []
        for r in rows:
            oc = r["outcome"]
            gs = r["gt_state"]
            if oc in ("excluded", "abstain", "quiet", "hold", "identity_unknown"):
                u = float(u_cfg["abstain"]) if oc != "excluded" else 0.0
            elif oc in ("eye_hit", "head_best_hit", "body_best_hit"):
                u = float(u_cfg["best_visible_hit"])
            elif oc == "head_fallback_hit":
                u = float(u_cfg["head_when_eye_visible"])
            elif oc == "body_fallback_hit":
                u = float(u_cfg["body_when_head_visible"] if gs == "H" else u_cfg["body_when_eye_visible"])
            elif oc == "overclaimed_eye_on_head":
                u = float(u_cfg["overclaimed_eye_in_head"])
            elif oc == "overclaimed_eye_on_body":
                u = float(u_cfg["overclaimed_eye_in_body"])
            elif oc == "overclaimed_head_on_body":
                u = float(u_cfg["overclaimed_head_on_body"])
            elif oc == "eye_on_unknown_head":
                u = float(u_cfg["eye_on_unknown_head"])
            elif oc == "eye_on_unknown_body":
                u = float(u_cfg["eye_on_unknown_body"])
            elif oc == "false_eye_on_hidden_head":
                u = float(u_cfg["false_eye_on_hidden_head"])
            elif oc == "false_eye_on_hidden_body":
                u = float(u_cfg["false_eye_on_hidden_body"])
            elif oc.startswith("no_target_false_"):
                k = oc.replace("no_target_false_", "")
                u = float(u_cfg["no_target_selected"][k])
            else:
                u = float(u_cfg["wrong_target_or_distractor"])
            if u == r["u_i"]:
                nlist.append(r)
            else:
                nr = dict(r)
                nr["u_i"] = u
                nlist.append(nr)
        out[cid] = nlist
    return out


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
