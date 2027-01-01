#!/usr/bin/env python3
"""Video-AF v1.3 (STGU-125) Reference Scoring Engine — Pure Python 3.11+ Standard Library.

STGU-125 (Sustained Temporal Guidance Utility, 125 ms window = 3 consecutive frames @ 24 fps)
is a 100% label-invariant spatial-temporal scoring protocol for continuous flying-bird AF
(FlowBIF-v5 Open 40):

  - Frame-level spatial reward r_{t,b} depends strictly on where the active guidance point lands
    relative to each ground-truth bird's pixel-exact body/head/eye geometry (independent of
    whether a camera labels the box "bird", "head", or "eye"):
      * State E (eye visible):
          hit_eye (d <= r)                  -> 1.00
          hit_head & near-eye (r < d < 2r)  -> 0.50 + 0.50 * smooth_near_eye_q(d / r)
          hit_head (d >= 2r)                -> 0.50
          hit_body                          -> 0.25
      * State H (only head reliable):
          hit_head                          -> 1.00
          hit_body                          -> 0.50
      * State B (only body reliable):
          hit_body                          -> 1.00
      * Background / distractor / no-target N:
          e_t = 1.0 (utility -1.00)
      * Abstain / hold / state U:
          r_{t,b} = 0.0, e_t = 0.0
  - Sustained same-bird window W_t (trailing up to K=3 frames -> 125 ms @ 24 fps):
      * Truncated at clip start or whenever (gt_state, visible_bird_id_set) changes.
      * u_t = max_b( min_{j in W_t} r_{j,b} ) - e_t
  - Scenario-balanced ratio aggregation across all scenarios (with exact identity
    STGU_125 == G_vis - C_N):
      * A_c = sum_t(dur_t * u_t) / T_c,  D_c = sum_t(dur_t * 1[state in E,H,B]) / T_c
      * STGU_125 = 100 * sum_s(mean_{c in s} A_c) / sum_s(mean_{c in s} D_c)
"""
from __future__ import annotations

import collections
from pathlib import Path
import sys
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import video_af_v1_2 as v12  # noqa: E402

PROTOCOL_ID = "video-af-v1.3-stgu125"
DEFAULT_WINDOW_FRAMES = 3
EYE_CFG = v12.DEFAULT_EYE_RADIUS

read_jsonl = v12.read_jsonl
write_jsonl = v12.write_jsonl
ValidationError = v12.ValidationError


def frame_spatial_rewards(
    gt: dict[str, Any],
    pred: dict[str, Any],
    eye_cfg: dict[str, float] = EYE_CFG,
) -> tuple[dict[str, float], float, bool, bool, bool]:
    """Compute label-invariant spatial rewards on one frame.

    Returns (r_by_bird, e_t, spatial_eye_hit, strict_eye_hit, strict_eye_false).
    """
    st = gt["state"]
    if st == "U":
        return {}, 0.0, False, False, False

    sel = pred.get("selected")
    if sel is None or sel.get("action", "guide") == "hold":
        return {}, 0.0, False, False, False

    pt = (float(sel["point_xy"][0]), float(sel["point_xy"][1]))
    kind = sel.get("kind")

    if st == "N":
        return {}, 1.0, False, False, (kind == "eye")

    for dist in gt.get("distractors", []):
        if v12.point_in_region(pt, dist):
            return {}, 1.0, False, False, (kind == "eye" and st != "E")

    r_map: dict[str, float] = {}
    any_hit = False
    spatial_eye = False
    strict_eye_hit = False
    strict_eye_false = False

    for idx, inst in enumerate(gt.get("instances", [])):
        hit_eye, hit_head, hit_body, near_d, rad, _ = v12._instance_spatial_match(pt, inst, eye_cfg)
        if not (hit_eye or hit_head or hit_body):
            continue
        any_hit = True
        bid = str(inst.get("bird_id") or f"__idx_{idx}")
        eye_vis = v12.resolve_eye_visibility(inst)

        if st == "E":
            if hit_eye:
                rew = 1.0
                spatial_eye = True
            elif hit_head:
                if eye_vis == "visible" and near_d is not None:
                    sq = v12.smooth_near_eye_q(near_d / rad)
                    rew = 0.50 + 0.50 * sq
                else:
                    rew = 0.50
            else:
                rew = 0.25
        elif st == "H":
            rew = 1.0 if hit_head else 0.50
        else:  # st == "B"
            rew = 1.0

        if bid not in r_map or rew > r_map[bid]:
            r_map[bid] = rew

        if kind == "eye":
            if hit_eye:
                strict_eye_hit = True
            elif eye_vis == "hidden":
                strict_eye_false = True

    if not any_hit:
        return {}, 1.0, False, False, (kind == "eye" and st != "E")

    return r_map, 0.0, spatial_eye, strict_eye_hit, strict_eye_false


def eval_clips_stgu(
    clip_map: dict[str, dict[str, Any]],
    gt_by_clip: dict[str, list[dict[str, Any]]],
    pred_by_clip: dict[str, dict[int, dict[str, Any]]],
    *,
    window_frames: int = DEFAULT_WINDOW_FRAMES,
    eye_cfg: dict[str, float] = EYE_CFG,
) -> dict[str, dict[str, Any]]:
    """Compute per-clip STGU-1, STGU-125 (window_frames=3), G_vis, C_N, and eye hits."""
    if window_frames < 1:
        raise ValidationError(f"window_frames must be >= 1, got {window_frames}")

    per_clip: dict[str, dict[str, Any]] = {}
    for cid, cl in sorted(clip_map.items()):
        gt_list = gt_by_clip[cid]
        pmap = pred_by_clip[cid]

        t_valid = 0.0
        v_dur = 0.0
        e_dur = 0.0

        a1 = 0.0
        a3 = 0.0
        g3_vis = 0.0
        c3_n = 0.0
        c3_vis_err = 0.0
        sp_eye_dur = 0.0
        st_eye_dur = 0.0

        win: list[dict[str, float]] = []
        prev_sig = None

        for g in gt_list:
            fi = int(g["frame_index"])
            p = pmap[fi]
            st = g["state"]
            if st == "U":
                win = []
                prev_sig = None
                continue

            dur = float(g["duration_us"])
            t_valid += dur
            is_vis = st in ("E", "H", "B")
            if is_vis:
                v_dur += dur
            if st == "E":
                e_dur += dur

            vis_ids = tuple(
                sorted(str(ins.get("bird_id") or f"__idx_{i}") for i, ins in enumerate(g.get("instances", [])))
            )
            sig = (st, vis_ids)
            if sig != prev_sig:
                win = []
                prev_sig = sig

            r_map, e_t, sp_eye, eye_hit, _ = frame_spatial_rewards(g, p, eye_cfg=eye_cfg)
            win.append(r_map)
            if len(win) > window_frames:
                win.pop(0)

            r1 = max(r_map.values()) if r_map else 0.0
            a1 += dur * (r1 - e_t)

            if win and win[-1]:
                common_bids = set(win[0].keys())
                for rm in win[1:]:
                    common_bids &= set(rm.keys())
                if common_bids:
                    r_w = max(min(rm[b] for rm in win) for b in common_bids)
                else:
                    r_w = 0.0
            else:
                r_w = 0.0

            u_w = r_w - e_t
            a3 += dur * u_w
            if is_vis:
                g3_vis += dur * u_w
                if e_t > 0.0:
                    c3_vis_err += dur * e_t
            else:
                c3_n += dur * e_t

            if st == "E" and sp_eye:
                sp_eye_dur += dur
            if st == "E" and eye_hit:
                st_eye_dur += dur

        per_clip[cid] = {
            "scenario": cl["scenario"],
            "A1": a1 / t_valid if t_valid > 0 else 0.0,
            "A3": a3 / t_valid if t_valid > 0 else 0.0,
            "G3_vis": g3_vis / t_valid if t_valid > 0 else 0.0,
            "C3_n": c3_n / t_valid if t_valid > 0 else 0.0,
            "C3_vis_err": c3_vis_err / t_valid if t_valid > 0 else 0.0,
            "D": v_dur / t_valid if t_valid > 0 else 0.0,
            "E_frac": e_dur / t_valid if t_valid > 0 else 0.0,
            "sp_eye_frac": sp_eye_dur / t_valid if t_valid > 0 else 0.0,
            "strict_eye_frac": st_eye_dur / t_valid if t_valid > 0 else 0.0,
        }
    return per_clip


def aggregate_subset(
    per_clip: dict[str, dict[str, Any]],
    scenarios: set[str] | None = None,
) -> dict[str, Any]:
    """Scenario-balanced ratio aggregation across selected (or all) scenarios."""
    by_sc: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in per_clip.values():
        if scenarios is None or row["scenario"] in scenarios:
            by_sc[row["scenario"]].append(row)

    sum_a1 = sum_a3 = sum_g3 = sum_cn = sum_d = sum_ef = sum_spe = sum_ste = 0.0
    for rows in by_sc.values():
        n = len(rows)
        sum_a1 += sum(r["A1"] for r in rows) / n
        sum_a3 += sum(r["A3"] for r in rows) / n
        sum_g3 += sum(r["G3_vis"] for r in rows) / n
        sum_cn += sum(r["C3_n"] for r in rows) / n
        sum_d += sum(r["D"] for r in rows) / n
        sum_ef += sum(r["E_frac"] for r in rows) / n
        sum_spe += sum(r["sp_eye_frac"] for r in rows) / n
        sum_ste += sum(r["strict_eye_frac"] for r in rows) / n

    stgu_1 = (100.0 * sum_a1 / sum_d) if sum_d > 0 else 0.0
    stgu_125 = (100.0 * sum_a3 / sum_d) if sum_d > 0 else 0.0
    g_vis = (100.0 * sum_g3 / sum_d) if sum_d > 0 else 0.0
    c_n = (100.0 * sum_cn / sum_d) if sum_d > 0 else 0.0

    return {
        "n_scenarios": len(by_sc),
        "n_clips": sum(len(v) for v in by_sc.values()),
        "STGU_1": stgu_1,
        "STGU_125": stgu_125,
        "G_vis": g_vis,
        "C_N": c_n,
        "check_diff": abs(stgu_125 - (g_vis - c_n)),
        "Spatial_Eye_Hit": (100.0 * sum_spe / sum_ef) if sum_ef > 0 else 0.0,
        "Strict_Eye_Hit": (100.0 * sum_ste / sum_ef) if sum_ef > 0 else 0.0,
    }


def evaluate_stgu125_run(
    clips: list[dict[str, Any]],
    gt_frames: list[dict[str, Any]],
    events: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    *,
    window_frames: int = DEFAULT_WINDOW_FRAMES,
    require_reviewed: bool = False,
    require_pts: bool = True,
    allow_hold: bool = True,
    include_v12_aux: bool = True,
    eye_threshold: float = 0.25,
) -> dict[str, Any]:
    """Validate inputs and compute complete STGU-125 + per-scenario + optional v1.2 diagnostics."""
    clip_map, gt_by_clip, pred_by_clip = v12.validate_and_index(
        clips,
        gt_frames,
        preds,
        require_reviewed=require_reviewed,
        require_pts=require_pts,
        allow_hold=allow_hold,
    )
    per_clip = eval_clips_stgu(clip_map, gt_by_clip, pred_by_clip, window_frames=window_frames)
    agg_all = aggregate_subset(per_clip, None)

    by_sc: dict[str, Any] = {}
    all_scenarios = sorted({c["scenario"] for c in clips})
    n_vis_sc = sum(
        1 for sc in all_scenarios
        if any(r["D"] > 0 for r in per_clip.values() if r["scenario"] == sc)
    )
    for sc in all_scenarios:
        sc_rows = [r for r in per_clip.values() if r["scenario"] == sc]
        if all(r["D"] == 0.0 for r in sc_rows):
            far_pct = 100.0 * sum(r["C3_n"] for r in sc_rows) / max(1, len(sc_rows))
            by_sc[sc] = {
                "n_clips": len(sc_rows),
                "is_empty_scenario": True,
                "EmptyFAR_pct": round(far_pct, 2),
                "C_N_in_total": round(far_pct / max(1, n_vis_sc), 2),
            }
        else:
            sub = aggregate_subset(per_clip, {sc})
            sub["is_empty_scenario"] = False
            by_sc[sc] = sub

    out: dict[str, Any] = {
        "protocol": PROTOCOL_ID,
        "window_frames": window_frames,
        "stgu_125": round(float(agg_all["STGU_125"]), 2),
        "stgu_125_exact": float(agg_all["STGU_125"]),
        "stgu_1": round(float(agg_all["STGU_1"]), 2),
        "g_vis": round(float(agg_all["G_vis"]), 2),
        "c_n": round(float(agg_all["C_N"]), 2),
        "spatial_eye_hit": round(float(agg_all["Spatial_Eye_Hit"]), 2),
        "strict_eye_hit": round(float(agg_all["Strict_Eye_Hit"]), 2),
        "stgu_all": agg_all,
        "stgu_by_scenario": by_sc,
        "per_clip": per_clip,
    }

    if include_v12_aux:
        v12_res = v12.evaluate_run(
            clips,
            gt_frames,
            events,
            preds,
            eye_threshold=eye_threshold,
            require_reviewed=require_reviewed,
            require_pts=require_pts,
            allow_hold=allow_hold,
            include_sensitivities=False,
        )
        st_m = v12_res["stability_and_continuity"]
        emp = st_m["no_target_by_kind"]["empty_scene"]
        out["v12_diagnostics"] = {
            "vgu_std": round(float(v12_res["vgu_standard"]), 2),
            "vgu_prec": round(float(v12_res["vgu_precision"]), 2),
            "eye_vgu": round(float(v12_res["eye_vgu"]), 2),
            "switch_125ms": round(float(st_m["free_continuity"]["bridged_125ms_switches_per_s"]), 3)
            if st_m["free_continuity"]["bridged_125ms_switches_per_s"] is not None
            else None,
            "jitter_p95": round(float(st_m["motion_compensated_jitter"]["p95_px"]), 3)
            if st_m["motion_compensated_jitter"]["p95_px"] is not None
            else None,
            "empty_far_pct": round(float(emp["FAR_time"] or 0.0) * 100.0, 2),
            "empty_zero_fp": f"{emp['clips_zero_fp']}/{emp['clips_total']}",
        }

    return out
