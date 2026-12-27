#!/usr/bin/env python3
"""CLI for Video-AF v1.2 (Open 248) and 80/20 Static+Video Composite Scoring.

Pure Python 3.11+ standard library only (zero GPU, NumPy, or vendor assets required).

Commands:
    verify      Verify SHA-256 checksums of committed files (and optional downloaded Open 248 GT dir).
    leaderboard Print frozen Video-AF v1.2 split-track leaderboards and 80/20 Static+Video composite tables.
    score       Evaluate a prediction JSONL file against Open 248 (or custom) Video-AF v1.2 ground truth.
    composite   Compute the 80% Static (BM1500 v2-HQ) + 20% Video (Video-AF v1.2) composite score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmark" / "video-af-v1.2"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import video_af_v1_2 as v12

W_STATIC_DEFAULT = 0.80
W_VIDEO_DEFAULT = 0.20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_composite(
    static_v4: float,
    video_vgu_std: float,
    video_vgu_prec: float | None = None,
    w_static: float = W_STATIC_DEFAULT,
    w_video: float = W_VIDEO_DEFAULT,
) -> dict[str, Any]:
    if abs((w_static + w_video) - 1.0) > 1e-9 or w_static < 0.0 or w_video < 0.0:
        raise ValueError(f"Invalid weights: w_static={w_static}, w_video={w_video}")
    std_80_20 = w_static * static_v4 + w_video * video_vgu_std
    prec_80_20 = (w_static * static_v4 + w_video * video_vgu_prec) if video_vgu_prec is not None else None
    return {
        "weights": {"static": w_static, "video": w_video},
        "static_v4": round(static_v4, 2),
        "video_vgu_std": round(video_vgu_std, 2),
        "video_vgu_prec": round(video_vgu_prec, 2) if video_vgu_prec is not None else None,
        "contrib_static": round(w_static * static_v4, 2),
        "contrib_video": round(w_video * video_vgu_std, 2),
        "total_80_20_std_exact": std_80_20,
        "total_80_20_std": round(std_80_20, 2),
        "total_80_20_prec_exact": prec_80_20,
        "total_80_20_prec": round(prec_80_20, 2) if prec_80_20 is not None else None,
        "total_70_30_std": round(0.70 * static_v4 + 0.30 * video_vgu_std, 2),
        "total_50_50_std": round(0.50 * static_v4 + 0.50 * video_vgu_std, 2),
    }


def load_lock() -> dict[str, Any]:
    return json.loads((DATA / "lock.json").read_text(encoding="utf-8"))


def verify_repo_and_optional_gt(gt_dir: Path | None = None) -> dict[str, Any]:
    lock = load_lock()
    checked = 0
    errors: list[str] = []

    for rel, expected in lock.get("git_files_sha256", {}).items():
        fpath = ROOT / rel
        if not fpath.is_file():
            errors.append(f"Missing committed file: {rel}")
            continue
        actual = sha256_file(fpath)
        if actual != expected:
            errors.append(f"SHA-256 mismatch on {rel}: expected={expected} actual={actual}")
        checked += 1

    gt_checked = 0
    if gt_dir is not None:
        gt_hashes = lock.get("open248_gt_sha256", {})
        for key, fname in (("clips", "clips.jsonl"), ("frames", "frames.jsonl"), ("events", "events.jsonl")):
            fpath = gt_dir / fname
            if not fpath.is_file():
                errors.append(f"Missing GT file in {gt_dir}: {fname}")
                continue
            actual = sha256_file(fpath)
            if actual != gt_hashes[key]:
                errors.append(f"GT SHA-256 mismatch on {fname}: expected={gt_hashes[key]} actual={actual}")
            gt_checked += 1

    return {
        "ok": len(errors) == 0,
        "git_files_verified": checked,
        "gt_files_verified": gt_checked,
        "errors": errors,
    }


def _print_leaderboard() -> None:
    comp = json.loads((DATA / "static-video-composite-80-20.json").read_text(encoding="utf-8"))
    lb = json.loads((DATA / "open248-leaderboard-v1.2.json").read_text(encoding="utf-8"))

    print("=== Cross-Brand Static + Video Composite Total Score (80% BM1500 v2-HQ + 20% Video-AF v1.2) ===")
    print("NOTE: Video tracks (Frame-24 stateless vs Online-24 causal stateful) are explicitly tagged below.")
    print(f"{'#':>2}  {'System':<42} {'Track':<10} {'80/20 Std':>9} {'80/20 Prec':>10} {'Static':>7} {'VGU-Std':>8} {'Eye-VGU':>8} {'70/30':>7} {'50/50':>7}")
    for i, r in enumerate(comp["main_systems"], 1):
        print(
            f"{i:>2}  {r['name_en']:<42} {r['video_track']:<10} "
            f"{r['total_80_20_std']:>9.2f} {r['total_80_20_prec']:>10.2f} "
            f"{r['static_v4']:>7.2f} {r['video_vgu_std']:>8.2f} {r['video_eye_vgu']:>8.2f} "
            f"{r['total_70_30_std']:>7.2f} {r['total_50_50_std']:>7.2f}"
        )

    for track in ("Frame-24", "Online-24"):
        rows = lb["tracks"][track]
        print(f"\n=== Video-AF v1.2 Open 248 · Track: {track} (Strict Split-Track Reporting) ===")
        print(f"{'System':<48} {'VGU-Std':>8} {'VGU-Prec':>9} {'Eye-VGU':>8} {'G_vis':>7} {'-Empty':>7} {'Sw/s(125m)':>10} {'JitP95':>7}")
        for r in rows:
            dec = r["vgu_standard_detail"]["decomposition"]
            st = r["stability_and_continuity"]
            sw = st["free_continuity"]["bridged_125ms_switches_per_s"]
            jp = st["motion_compensated_jitter"]["p95_px"]
            sw_s = f"{sw:.2f}" if sw is not None else "N/A"
            jp_s = f"{jp:.2f}" if jp is not None else "N/A"
            print(
                f"{r['name_en']:<48} {r['vgu_standard']:>8.2f} {r['vgu_precision']:>9.2f} "
                f"{r['eye_vgu']:>8.2f} {dec['G_visible']:>7.2f} {-dec['C_empty']:>7.2f} {sw_s:>10} {jp_s:>7}"
            )


def _cmd_score(args: argparse.Namespace) -> int:
    gt_dir = Path(args.gt_dir)
    pred_path = Path(args.predictions)
    if not args.allow_custom_gt:
        res = verify_repo_and_optional_gt(gt_dir)
        if not res["ok"]:
            for err in res["errors"]:
                print(f"ERROR: {err}", file=sys.stderr)
            print("Pass --allow-custom-gt to score against a custom/unfrozen GT directory.", file=sys.stderr)
            return 2

    clips = v12.read_jsonl(gt_dir / "clips.jsonl")
    gt_frames = v12.read_jsonl(gt_dir / "frames.jsonl")
    events = v12.read_jsonl(gt_dir / "events.jsonl")
    preds = v12.read_jsonl(pred_path)

    result = v12.evaluate_run(
        clips,
        gt_frames,
        events,
        preds,
        require_reviewed=bool(args.require_reviewed),
        require_pts=True,
        include_sensitivities=not bool(args.no_sensitivities),
    )

    summary = {k: v for k, v in result.items() if k not in ("frame_audits", "event_records")}
    summary["pred_sha256"] = sha256_file(pred_path)

    if args.static_v4 is not None:
        summary["static_video_composite_80_20"] = compute_composite(
            static_v4=float(args.static_v4),
            video_vgu_std=float(result["vgu_standard_detail"]["vgu_exact"]),
            video_vgu_prec=float(result["vgu_precision_detail"]["vgu_exact"]),
        )

    dec = result["vgu_standard_detail"]["decomposition"]
    print(f"Protocol        : {result['protocol']}")
    print(f"Predictions SHA : {summary['pred_sha256']}")
    print(f"VGU-Standard    : {result['vgu_standard']:.2f}  (G_vis={dec['G_visible']:.2f}, -Empty={-dec['C_empty']:.2f}, -OOF={-dec['C_out_of_frame']:.2f}, -Dive={-dec['C_dive_absent']:.2f}, -Occ={-dec['C_short_occlusion']:.2f})")
    print(f"VGU-Precision   : {result['vgu_precision']:.2f}")
    print(f"Eye-VGU         : {result['eye_vgu']:.2f}")
    print(f"VGU-SpatialCand : {result['vgu_spatial_candidate']:.2f}")
    print(f"Video Eye AP    : all={result['video_eye_ap_all']['eye_ap']:.2f} / selected={result['video_eye_ap_selected']['eye_ap']:.2f}")
    if "static_video_composite_80_20" in summary:
        c = summary["static_video_composite_80_20"]
        print(f"80/20 Composite : {c['total_80_20_std']:.2f} (Prec {c['total_80_20_prec']:.2f} | 70/30={c['total_70_30_std']:.2f} | 50/50={c['total_50_50_std']:.2f})")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON      : {out_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forest Bird Video-AF v1.2 & 80/20 Composite CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Verify committed lock checksums and optional downloaded GT directory")
    p_ver.add_argument("--gt-dir", type=str, default=None, help="Optional extracted Open 248 GT directory containing clips.jsonl, frames.jsonl, events.jsonl")

    sub.add_parser("leaderboard", help="Display frozen Video-AF v1.2 split-track and 80/20 composite leaderboards")

    p_sc = sub.add_parser("score", help="Score a prediction JSONL file under Video-AF v1.2")
    p_sc.add_argument("--gt-dir", required=True, help="Directory containing clips.jsonl, frames.jsonl, events.jsonl")
    p_sc.add_argument("--predictions", required=True, help="Path to model prediction JSONL")
    p_sc.add_argument("--output", default=None, help="Optional JSON output path")
    p_sc.add_argument("--static-v4", type=float, default=None, help="Optional static BM1500 v2-HQ composite-af-v4 score to compute 80/20 total")
    p_sc.add_argument("--require-reviewed", action="store_true", help="Enforce reviewed==True on all GT frames")
    p_sc.add_argument("--no-sensitivities", action="store_true", help="Skip 3x3x3 utility and radius sensitivity sweeps")
    p_sc.add_argument("--allow-custom-gt", action="store_true", help="Skip Open 248 frozen GT SHA-256 verification")

    p_cp = sub.add_parser("composite", help="Compute 80/20 Static + Video composite score")
    p_cp.add_argument("--static-v4", type=float, required=True, help="Static Benchmark 1500 v2-HQ composite-af-v4 score")
    p_cp.add_argument("--video-vgu-std", type=float, required=True, help="Video-AF v1.2 VGU-Standard score")
    p_cp.add_argument("--video-vgu-prec", type=float, default=None, help="Optional Video-AF v1.2 VGU-Precision score")

    args = parser.parse_args(argv)
    if args.cmd == "verify":
        gt_dir = Path(args.gt_dir) if args.gt_dir else None
        res = verify_repo_and_optional_gt(gt_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 1
    if args.cmd == "leaderboard":
        _print_leaderboard()
        return 0
    if args.cmd == "score":
        return _cmd_score(args)
    if args.cmd == "composite":
        res = compute_composite(args.static_v4, args.video_vgu_std, args.video_vgu_prec)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
