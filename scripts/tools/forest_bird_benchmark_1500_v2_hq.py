"""Forest Bird Benchmark 1500 v2-HQ: Brand-Neutral Re-Annotated Ground Truth & Dual-Protocol Evaluator.

Pure Python 3.11+ standard library. Uses the exact same frozen 1,500 inputs as
Benchmark 1500 v1 (500 Hard + 500 Ordinary + 500 Negative) while replacing Z8-biased
bird/head boxes with brand-neutral SAM 2.1 pixel masks + Qwen3-VL-32B tight heads +
Molmo3-8B eye cross-checks + 415 human verifications.

Evaluates every model under BOTH:
  1) composite-af-v4 (operating-point AF score with negative FP penalties)
  2) hierarchical-af-ap-v1 (zero-hyperparameter 3-Tier AF AP: Eye AP / Head+ AP / Mask Bird+ AP)
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import composite_af_v4 as v4
import forest_bird_benchmark as bm
import forest_bird_benchmark_1000 as base1000
import forest_bird_benchmark_1500 as bm1500
import hierarchical_af_ap_v1 as hap

DATA = bm.ROOT / "benchmark/1500-v2-hq"
ID = "forest-bird-af-1500-v2-hq"
LOCK_FILES = (
    "hard-labels-v2-hq.jsonl",
    "ordinary-labels-v2-hq.jsonl",
    "bird-masks-v2-hq.jsonl",
)


def load():
    """Verify SHA-256 locks and return (manifest, refs_v2_hq, masks_by_id, stock)."""
    lock = bm.read_json(DATA / "lock.json")
    if (
        lock["benchmark"] != ID
        or lock["base_1500_lock_sha256"] != base1000.digest(bm1500.DATA / "lock.json")
        or set(lock["sha256"]) != set(LOCK_FILES)
    ):
        raise ValueError("Benchmark 1500 v2-HQ lock identity mismatch")
    for name, expected in lock["sha256"].items():
        if base1000.digest(DATA / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")

    manifest, refs_v1, stock = bm1500.load()
    hard_lbl = bm.jsonl(DATA / "hard-labels-v2-hq.jsonl")
    ord_lbl = bm.jsonl(DATA / "ordinary-labels-v2-hq.jsonl")
    mask_rows = bm.jsonl(DATA / "bird-masks-v2-hq.jsonl")

    refs = dict(refs_v1)
    cohort_by_id = {im["image_id"]: im["cohort"] for im in manifest["images"]}
    sha_by_id = {im["image_id"]: im["input_sha256"] for im in manifest["images"]}
    expected_hard = {iid for iid, c in cohort_by_id.items() if c == "hard"}
    expected_ord = {iid for iid, c in cohort_by_id.items() if c == "ordinary"}
    if set(hard_lbl) != expected_hard or set(ord_lbl) != expected_ord:
        raise ValueError("v2-HQ label IDs do not match frozen Hard/Ordinary cohorts")
    if set(mask_rows) != (expected_hard | expected_ord):
        raise ValueError("v2-HQ mask IDs do not match frozen 1,000 positive-cohort images")

    for src in (hard_lbl, ord_lbl):
        for iid, row in src.items():
            if row["input_sha256"] != sha_by_id[iid]:
                raise ValueError(f"Input SHA-256 mismatch on {iid}")
            refs[iid] = row

    masks_by_id = {iid: row["birds"] for iid, row in mask_rows.items()}
    inv = _inventory(manifest, refs, masks_by_id)
    if inv != lock["inventory"]:
        raise ValueError(f"Inventory mismatch: {inv} != {lock['inventory']}")
    manifest_hq = dict(manifest, benchmark=ID)
    return manifest_hq, refs, masks_by_id, stock


def _inventory(manifest: dict, refs: dict, masks_by_id: dict) -> dict[str, int]:
    c = Counter()
    for im in manifest["images"]:
        coh = im["cohort"]
        if coh == "negative":
            continue
        r = refs[im["image_id"]]
        c["total_birds"] += sum(1 for it in r["items"] if it.get("kind") == "bird")
        c["total_heads"] += sum(1 for it in r["items"] if it.get("kind") == "head")
        c["total_eyes"] += sum(1 for it in r["items"] if it.get("kind") == "eye")
        c["present_frames"] += int(r.get("presence") == "present")
        c["birds_with_sam_mask"] += sum(1 for b in masks_by_id.get(im["image_id"], []) if b.get("rle") is not None)
    return dict(sorted(c.items()))


def measure(manifest, refs, masks_by_id, rows, *, thresholds=None):
    """Score one prediction map on Benchmark 1500 v2-HQ under composite-af-v4 + hierarchical-af-ap-v1."""
    bm.validate_predictions(rows, manifest)
    thr = thresholds or bm.FIRMWARE_THRESHOLDS
    groups = {g: [r for r in manifest["images"] if r["cohort"] == g] for g in ("hard", "ordinary", "negative")}
    hard = {r["image_id"]: refs[r["image_id"]] for r in groups["hard"]}
    ordinary = {r["image_id"]: refs[r["image_id"]] for r in groups["ordinary"]}
    original = hard | ordinary

    prev_v4 = v4.score(original, rows, thr)
    pooled_v4 = v4.score(refs, rows, thr)
    neg_stats = bm1500.negative_stats(groups["negative"], rows) if thr == bm.FIRMWARE_THRESHOLDS else _neg_stats_thr(groups["negative"], rows, thr)
    neg_stats["by_scene"] = {
        sc: _neg_stats_thr([r for r in groups["negative"] if r["scene"] == sc], rows, thr)
        for sc in bm1500.SCENES
    }
    hap_1500 = hap.score(refs, rows, masks_by_id=masks_by_id, thresholds=thr)
    hap_1000 = hap.score(original, rows, masks_by_id=masks_by_id, thresholds=thr)

    return {
        "score_v4_1500": round(pooled_v4["score_v4"], 2),
        "score_v4_1000": round(prev_v4["score_v4"], 2),
        "negative_penalty": round(prev_v4["score_v4"] - pooled_v4["score_v4"], 2),
        "hard": round(v4.score(hard, rows, thr)["score_v4"], 2),
        "ordinary": round(v4.score(ordinary, rows, thr)["score_v4"], 2),
        "tiny_lt40px": round(v4.score(base1000.tiny_bird_refs(original), rows, thr)["score_v4"], 2),
        "negative": neg_stats,
        "hierarchical_af_ap_1500": hap_1500,
        "hierarchical_af_ap_1000": hap_1000,
        "composite_af_v4": pooled_v4,
    }


def _neg_stats_thr(images, rows, thr):
    counts = Counter()
    for image in images:
        kinds = [c["kind"] for c in rows[image["image_id"]]["candidates"] if c["score"] >= thr[c["kind"]]]
        counts.update(images=1, fp_frames=int(bool(kinds)), eye_fp_frames=int("eye" in kinds), candidates=len(kinds))
    n = counts["images"]
    return dict(
        counts,
        fp_rate=counts["fp_frames"] / n,
        eye_fp_rate=counts["eye_fp_frames"] / n,
        candidates_per_100=100.0 * counts["candidates"] / n,
    )


def leaderboard(manifest, refs, masks_by_id, stock):
    scores = {}
    for name in bm1500.MODELS:
        rows = stock if name == "z8_stock" else bm.jsonl(bm1500.DATA / "predictions" / f"{name}.jsonl")
        scores[name] = measure(manifest, refs, masks_by_id, rows)
    return {
        "benchmark": ID,
        "protocols": [v4.PROTOCOL["id"], hap.PROTOCOL["id"]],
        "ranking_v4": sorted(scores, key=lambda k: -scores[k]["score_v4_1500"]),
        "ranking_tier3_ap": sorted(scores, key=lambda k: -scores[k]["hierarchical_af_ap_1500"]["tier3_mean"]),
        "scores": scores,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("verify", "score", "leaderboard", "manifest"))
    ap.add_argument("--inputs", type=Path, help="Root containing input-png/")
    ap.add_argument("--negative-inputs", type=Path, help="Separate root for Negative500 (optional)")
    ap.add_argument("--predictions", type=Path, help="All 1500 predictions, one JSONL record per image")
    ap.add_argument("--output", type=Path, help="Create a new file; never overwrite")
    args = ap.parse_args()

    if args.predictions and (args.action != "score" or not args.inputs):
        ap.error("--predictions requires score and --inputs")

    try:
        manifest, refs, masks_by_id, stock = load()
        verified = bm1500.verify_inputs(manifest, args.inputs, args.negative_inputs) if args.inputs else None
        if args.action == "verify":
            report = {"benchmark": ID, "status": "ok", "images": len(refs), "inventory": _inventory(manifest, refs, masks_by_id)}
        elif args.action == "manifest":
            report = manifest
        elif args.action == "leaderboard":
            report = leaderboard(manifest, refs, masks_by_id, stock)
        else:
            report = {
                "benchmark": ID,
                "images": len(refs),
                "verified_inputs": verified,
                "protocols": [v4.PROTOCOL["id"], hap.PROTOCOL["id"]],
                "firmware": measure(manifest, refs, masks_by_id, stock),
            }
            if args.predictions:
                report["candidate"] = measure(manifest, refs, masks_by_id, bm.jsonl(args.predictions))
                report["predictions_sha256"] = bm.sha_file(args.predictions)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
        else:
            print(text, end="")
    except (ValueError, KeyError, OSError, TypeError) as error:
        ap.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
