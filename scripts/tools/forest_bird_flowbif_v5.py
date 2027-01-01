#!/usr/bin/env python3
"""CLI for FlowBIF-v5 (Open 40) STGU-125 Scoring & 80/20 Static+BIF Composite Benchmark.

Pure Python 3.11+ standard library only (zero GPU, NumPy, or vendor assets required).

Commands:
    verify      Verify SHA-256 checksums of committed files (and optional downloaded FlowBIF-v5 GT dir).
    leaderboard Print frozen FlowBIF-v5 STGU-125 & 80/20 Static+BIF cross-brand leaderboards.
    score       Evaluate a prediction JSONL file against FlowBIF-v5 (or custom) GT under STGU-125.
    composite   Compute the 80% Static (BM1500 v2-HQ) + 20% FlowBIF-v5 (STGU-125) composite score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmark" / "flowbif-v5"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import video_af_stgu125 as stgu

W_STATIC_DEFAULT = 0.80
W_BIF_DEFAULT = 0.20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_composite(
    static_v4: float,
    bif_stgu125: float,
    w_static: float = W_STATIC_DEFAULT,
    w_bif: float = W_BIF_DEFAULT,
) -> dict[str, Any]:
    if abs((w_static + w_bif) - 1.0) > 1e-9 or w_static < 0.0 or w_bif < 0.0:
        raise ValueError(f"Invalid weights: w_static={w_static}, w_bif={w_bif}")
    tot80 = w_static * static_v4 + w_bif * bif_stgu125
    return {
        "weights": {"static": w_static, "bif": w_bif},
        "static_v4": round(static_v4, 2),
        "bif_stgu125": round(bif_stgu125, 2),
        "contrib_static_80": round(w_static * static_v4, 2),
        "contrib_bif_20": round(w_bif * bif_stgu125, 2),
        "total_80_20_exact": tot80,
        "total_80_20": round(tot80, 2),
        "total_70_30": round(0.70 * static_v4 + 0.30 * bif_stgu125, 2),
        "total_50_50": round(0.50 * static_v4 + 0.50 * bif_stgu125, 2),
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
        gt_hashes = lock.get("flowbif_v5_gt_sha256", {})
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
    comp = json.loads((DATA / "static-bif-composite-80-20.json").read_text(encoding="utf-8"))
    print("=== Cross-Brand Static + FlowBIF-v5 Composite Total Score (80% BM1500 v2-HQ + 20% FlowBIF-v5 STGU-125) ===")
    print("NOTE: Video tracks (Frame-24 stateless vs Online-24 causal stateful) are explicitly tagged below.")
    print(f"{'#':>2}  {'System':<44} {'Track':<10} {'80/20':>7} {'Static':>7} {'STGU125':>8} {'Distant':>8} {'Panning':>8} {'SpEye%':>7} {'Empty%':>7} {'70/30':>7} {'50/50':>7}")
    for i, r in enumerate(comp["rows"], 1):
        st = r["static"]
        bf = r["bif"]
        cp = r["composite"]
        print(
            f"{i:>2}  {r['model_en']:<44} {r['video_track']:<10} "
            f"{cp['total_80_20']:>7.2f} {st['v4_1500']:>7.2f} {bf['stgu_125']:>8.2f} "
            f"{bf['distant']:>8.1f} {bf['panning']:>8.1f} {bf['sp_eye']:>6.1f}% "
            f"{bf['empty_far_pct']:>6.1f}% {cp['total_70_30']:>7.2f} {cp['total_50_50']:>7.2f}"
        )

    print("\n=== Strict Within-Track FlowBIF-v5 STGU-125 Breakdown ===")
    for track in ("Online-24", "Frame-24"):
        rows = [r for r in comp["rows"] if r["video_track"] == track]
        rows.sort(key=lambda x: -float(x["bif"]["stgu_125_exact"]))
        print(f"\n-- Track: {track} --")
        print(f"{'System':<44} {'STGU125':>8} {'G_vis':>7} {'-C_N':>7} {'SpEye%':>7} {'Distant':>8} {'Panning':>8} {'Takeoff':>8} {'Dive':>7} {'Cross':>7} {'Empty%':>7}")
        for r in rows:
            bf = r["bif"]
            print(
                f"{r['model_en']:<44} {bf['stgu_125']:>8.2f} {bf['g_vis']:>7.2f} {-bf['c_n']:>7.2f} "
                f"{bf['sp_eye']:>6.1f}% {bf['distant']:>8.1f} {bf['panning']:>8.1f} "
                f"{bf['takeoff']:>8.1f} {bf['dive']:>7.1f} {bf['cross']:>7.1f} {bf['empty_far_pct']:>6.1f}%"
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

    clips = stgu.read_jsonl(gt_dir / "clips.jsonl")
    gt_frames = stgu.read_jsonl(gt_dir / "frames.jsonl")
    events = stgu.read_jsonl(gt_dir / "events.jsonl") if (gt_dir / "events.jsonl").is_file() else []
    preds = stgu.read_jsonl(pred_path)

    result = stgu.evaluate_stgu125_run(
        clips,
        gt_frames,
        events,
        preds,
        window_frames=int(args.window_frames),
        require_reviewed=bool(args.require_reviewed),
        require_pts=True,
        allow_hold=True,
        include_v12_aux=not bool(args.no_v12_aux),
    )

    summary = {k: v for k, v in result.items() if k != "per_clip"}
    summary["pred_sha256"] = sha256_file(pred_path)

    if args.static_v4 is not None:
        summary["static_bif_composite_80_20"] = compute_composite(
            static_v4=float(args.static_v4),
            bif_stgu125=float(result["stgu_125_exact"]),
        )

    print(f"Protocol        : {result['protocol']} (K={result['window_frames']} frames)")
    print(f"Predictions SHA : {summary['pred_sha256']}")
    print(f"STGU-125        : {result['stgu_125']:.2f}  (G_vis={result['g_vis']:.2f}, -C_N={-result['c_n']:.2f}, STGU-1={result['stgu_1']:.2f})")
    print(f"Spatial Eye Hit : {result['spatial_eye_hit']:.2f}%  (Strict Eye Hit={result['strict_eye_hit']:.2f}%)")
    if "v12_diagnostics" in result:
        d = result["v12_diagnostics"]
        print(f"Aux v1.2 Diag   : VGU-Std={d['vgu_std']:.2f}, Eye-VGU={d['eye_vgu']:.2f}, Switch125={d['switch_125ms']}, JitterP95={d['jitter_p95']} px")
    if "static_bif_composite_80_20" in summary:
        c = summary["static_bif_composite_80_20"]
        print(f"80/20 Composite : {c['total_80_20']:.2f}  (70/30={c['total_70_30']:.2f} | 50/50={c['total_50_50']:.2f})")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON      : {out_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forest Bird FlowBIF-v5 (STGU-125) & 80/20 Composite CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Verify committed lock checksums and optional downloaded FlowBIF-v5 GT dir")
    p_ver.add_argument("--gt-dir", type=str, default=None, help="Optional extracted FlowBIF-v5 GT directory")

    sub.add_parser("leaderboard", help="Display frozen FlowBIF-v5 STGU-125 and 80/20 composite leaderboards")

    p_sc = sub.add_parser("score", help="Score a prediction JSONL file under Video-AF v1.3 (STGU-125)")
    p_sc.add_argument("--gt-dir", required=True, help="Directory containing clips.jsonl, frames.jsonl, events.jsonl")
    p_sc.add_argument("--predictions", required=True, help="Path to model prediction JSONL")
    p_sc.add_argument("--output", default=None, help="Optional JSON output path")
    p_sc.add_argument("--static-v4", type=float, default=None, help="Optional static BM1500 v2-HQ composite-af-v4 score to compute 80/20 total")
    p_sc.add_argument("--window-frames", type=int, default=3, help="Sustained temporal window K in frames (default 3 = 125ms @ 24fps)")
    p_sc.add_argument("--require-reviewed", action="store_true", help="Enforce reviewed==True on all GT frames")
    p_sc.add_argument("--no-v12-aux", action="store_true", help="Skip auxiliary Video-AF v1.2 continuity/jitter diagnostics")
    p_sc.add_argument("--allow-custom-gt", action="store_true", help="Skip FlowBIF-v5 frozen GT SHA-256 verification")

    p_cp = sub.add_parser("composite", help="Compute 80/20 Static + FlowBIF-v5 composite score")
    p_cp.add_argument("--static-v4", type=float, required=True, help="Static Benchmark 1500 v2-HQ composite-af-v4 score")
    p_cp.add_argument("--bif-stgu125", type=float, required=True, help="FlowBIF-v5 STGU-125 score")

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
        res = compute_composite(args.static_v4, args.bif_stgu125)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
