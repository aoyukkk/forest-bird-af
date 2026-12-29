"""Video-AF v4.2 End-to-End GPU Pipeline & Regression Runner (Local RTX-4080 or Colab A100/H100).

Runs staged GPU loading with isolated v4.2 caches and raw/clean Body mask separation:
  Phase A1: Raw multi-source Body SAM 2.1 Large (cached in V4_CACHE_ROOT/body_masks_raw/)
  Phase A2: Strictly idempotent physics-grounded Body filter (cached in V4_CACHE_ROOT/body_masks/ with cuts)
  Phase A3: Stage 1.5 Audit (cut-aware) -> Head SAM 2.1 Large ROI (cut-aware, cached in V4_CACHE_ROOT/head_masks/)
            (SAM 2.1 unloaded completely before Phase B!)
  Phase B:  Local/Colab 4-bit Qwen3-VL-8B-Instruct targeted ROI recheck (cached in V4_CACHE_ROOT/local_rechecks/)
            (VLM unloaded completely before Phase C!)
  Phase C:  Continuous-probability CoTracker3 (cut-aware multi-point head + dual eyes) -> Stage 3B+4 Fusion
            -> P0 hard integrity validation -> v4.2 JSONLs, QC sheets, and v3-vs-v4.2 comparison report!
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import re
import time
from contextlib import ExitStack, contextmanager

from .body_sam import (
    Sam2ModelHost,
    associate_keyframes_by_sam_masks,
    body_clean_cache_key,
    body_raw_cache_key,
    build_keyframe_bird_tracklets,
    filter_body_ripple_ghosts_v42,
    load_raw_body_cache,
    save_raw_body_cache,
    track_body_raw_sam2,
)
from .cache_adapter import load_all_stage1_caches
from .cache_io import atomic_path, digest, file_hash, mask_metadata, read_json, save_masks, write_json
from .config import (
    DEV34_IDS,
    DEV40_IDS,
    DEV_29_IDS,
    DEV_APPROVED_10,
    DEV_FLAGGED_19,
    OPEN_ROOT,
    SMOKE6_IDS,
    V3_DRAFTS_DIR,
    V4_CACHE_ROOT,
    V4_ROOT,
    V4_VERSION,
    pts_us,
)
from .fusion import fuse_clip_v4, render_qc_sheet_v4, validate_clip_p0
from .geometry import load_clip_center_3_2, load_masks_npz
from .head_sam import head_cache_key, load_head_cache, save_head_cache, track_head_roi_sam2
from .local_recheck import (
    LocalVLMRechecker,
    apply_recheck_to_audit,
    inspect_target,
    load_cached_recheck,
    recheck_key,
    save_cached_recheck,
    select_recheck_targets,
)
from .observation_audit import audit_track_anchors
from .point_tracker import CoTracker3ContinuousTracker, track_bird_head_and_eyes


def _load_v3_stats():
    stats = {}
    path = V3_DRAFTS_DIR / "frames.draft.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as fp:
            for line in fp:
                if not line.strip():
                    continue
                r = json.loads(line)
                s = stats.setdefault(
                    r["clip_id"],
                    {"state": dict.fromkeys("EHBN", 0), "dual_eye": 0, "headless_eye": 0},
                )
                s["state"][r["state"]] += 1
                s["dual_eye"] += any(len(i.get("eyes") or []) >= 2 for i in r["instances"])
                s["headless_eye"] += sum(
                    bool(i.get("eyes")) and i.get("head_bbox_xyxy") is None for i in r["instances"]
                )
    return stats


@contextmanager
def _lazy_model(factory):
    model = None

    def get():
        nonlocal model
        if model is None:
            model = factory()
        return model

    try:
        yield get
    finally:
        if model is not None:
            model.close()
        gc.collect()


def _decode(w):
    frames, actual = load_clip_center_3_2(OPEN_ROOT / w["m"]["file"])
    expected = w["s1"]["vmeta"]
    for field in ("frame_count", "crop_size", "crop_xyxy_source"):
        if actual[field] != expected[field]:
            raise ValueError(f"{w['m']['id']} decode mismatch: {field}")
    return frames


def _phase_a(w, get_sam, use_head, reuse):
    s1, cid = w["s1"], w["m"]["id"]
    cw, ch = s1["vmeta"]["crop_size"]
    kf = s1["kf_obs"]
    raw_path, body_path, head_path = w["body_raw_path"], w["body_path"], w["head_path"]

    raw_key = body_raw_cache_key(w["m"]["sha256"], s1)
    raw_data, raw_meta = load_raw_body_cache(raw_path, raw_key) if reuse else (None, None)
    frames = None
    timing = w["timings"]
    timing.update(body_sam_s=0.0, body_filter_s=0.0, head_sam_s=0.0)

    # Step A1: Raw multi-source Body SAM 2.1 Large
    if raw_meta is None:
        anchors, _ = build_keyframe_bird_tracklets(kf, cw, ch)
        t = time.perf_counter()
        if anchors:
            frames = _decode(w)
            raw_data = track_body_raw_sam2(get_sam(), frames, anchors, sorted(kf))
        else:
            raw_data = {"birds": {}, "tangled_kfs": []}
        raw_meta = save_raw_body_cache(raw_path, raw_data, raw_key)
        timing["body_sam_s"] = round(time.perf_counter() - t, 2)

    # Step A2: Strictly idempotent physics-grounded Body filter (0 GPU seconds if raw hits!)
    clean_key = body_clean_cache_key(raw_meta, s1)
    clean_meta = mask_metadata(body_path, clean_key) if reuse else None
    if clean_meta is None or "cuts" not in clean_meta:
        t = time.perf_counter()
        if raw_data and raw_data.get("birds"):
            if frames is None:
                frames = _decode(w)
            masks, cuts_by_bird, body_diag = filter_body_ripple_ghosts_v42(raw_data, kf, frames, cw, ch)
        else:
            masks, cuts_by_bird, body_diag = {}, {}, {}
        clean_meta = save_masks(body_path, masks, clean_key, cuts=cuts_by_bird, filter_diag=body_diag)
        timing["body_filter_s"] = round(time.perf_counter() - t, 2)
    else:
        masks = load_masks_npz(body_path)
        cuts_by_bird = {b: [int(c) for c in cs] for b, cs in (clean_meta.get("cuts") or {}).items()}
        body_diag = clean_meta.get("filter_diag") or {}

    # Always associate against the same clean filtered masks on cold and warm runs.
    tracks = associate_keyframes_by_sam_masks(kf, masks, cw, ch)
    audit = audit_track_anchors(tracks, masks, sorted(kf), cw, ch, cuts_by_bird=cuts_by_bird)
    write_json(V4_CACHE_ROOT / "anchor_audit" / f"{cid}.json", audit)
    w.update(
        body_meta=clean_meta,
        cuts=cuts_by_bird,
        body_diag=body_diag,
        audit=audit,
        head_key=None,
    )

    # Step A3: Independent High-Res ROI Head SAM 2.1 Large (cut-aware)
    if use_head:
        hkey = w["head_key"] = head_cache_key(clean_meta, audit, cuts_by_bird=cuts_by_bird)
        hmeta = mask_metadata(head_path, hkey) if reuse else None
        if hmeta is None or "frames" not in hmeta:
            t = time.perf_counter()
            if masks:
                if frames is None:
                    frames = _decode(w)
                data = track_head_roi_sam2(
                    get_sam(), frames, masks, audit, sorted(kf), cuts_by_bird=cuts_by_bird
                )
            else:
                data = {}
            hmeta = save_head_cache(head_path, data, hkey)
            timing["head_sam_s"] = round(time.perf_counter() - t, 2)
        w["head_hash"] = digest(hmeta)


def _load_current_body(w):
    if mask_metadata(w["body_path"], w["body_meta"]) is None:
        raise RuntimeError(f"Body cache changed during run: {w['body_path']}")
    return load_masks_npz(w["body_path"])


def _load_current_head(w, with_masks):
    if w["head_key"] is None:
        return {}
    data = load_head_cache(w["head_path"], w["head_key"], with_masks=with_masks)
    if data is None:
        raise RuntimeError(f"Head cache changed during run: {w['head_path']}")
    return data


def _phase_b(w, get_vlm, model_id, reuse, use_4bit=True):
    vmeta, cid = w["s1"]["vmeta"], w["m"]["id"]
    cw, ch = vmeta["crop_size"]
    audit = w["audit"]
    head = _load_current_head(w, with_masks=False)
    tasks = select_recheck_targets(cid, audit, head, cw, ch, vmeta["frame_count"])
    key = recheck_key(w["m"]["sha256"], model_id, tasks, audit, use_4bit=use_4bit)
    data = load_cached_recheck(cid, key) if reuse else None
    w["timings"]["recheck_s"] = 0.0
    if data is None:
        t = time.perf_counter()
        items = []
        if tasks:
            frames = _decode(w)
            items = [inspect_target(get_vlm(), frames[task[1]], task, audit, cw, ch) for task in tasks]
        data = {**key, "clip_id": cid, "items": items}
        save_cached_recheck(cid, data)
        w["timings"]["recheck_s"] = round(time.perf_counter() - t, 2)
    w["recheck_hash"] = digest([key, data["items"]])
    w["eyes"] = apply_recheck_to_audit(audit, data, cw, ch, _load_current_body(w), cuts_by_bird=w["cuts"])
    w["added"] = sum(r["eye_status"] == "TRUSTED" for rows in w["eyes"].values() for r in rows.values())


def _checkpoint(path, key, expected):
    d = read_json(path)
    if not d or d.get("key") != key:
        return None
    try:
        if d.pop("checksum", None) != digest(d):
            return None
        if validate_clip_p0(d["frames"], expected, d["events"]):
            return None
        return d
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def _phase_c(w, get_tracker, out, v3, key, reuse):
    m, s1 = w["m"], w["s1"]
    cid, vmeta = m["id"], s1["vmeta"]
    path = out / "per_clip" / f"{cid}.json"
    qc = out / "qc" / f"qc_{cid}.jpg"
    if reuse and qc.exists() and _checkpoint(path, key, vmeta["frame_count"]) is not None:
        return "resumed"
    cw, ch = vmeta["crop_size"]
    body, head = _load_current_body(w), _load_current_head(w, with_masks=True)
    frames = _decode(w)
    cuts = w["cuts"]
    t = time.perf_counter()
    tracks = {
        b: track_bird_head_and_eyes(
            get_tracker(),
            frames,
            b,
            w["audit"][b],
            head.get(b, {}),
            body[b],
            cw,
            ch,
            w["eyes"].get(b, {}),
            cuts_bird=cuts.get(b),
        )
        for b in sorted(body)
    }
    w["timings"]["cotracker_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    rows, events, summary, anomalies = fuse_clip_v4(
        cid,
        m["scene"],
        frames,
        vmeta,
        s1["kf_obs"],
        body,
        head,
        w["audit"],
        tracks,
        use_head_sam=w["head_key"] is not None,
        cuts_by_bird=cuts,
        body_diag=w["body_diag"],
    )
    w["timings"]["fusion_s"] = round(time.perf_counter() - t, 2)
    errs = validate_clip_p0(rows, vmeta["frame_count"], events)
    with atomic_path(qc) as tmp:
        render_qc_sheet_v4(cid, m["scene"], frames, rows, tmp, tag_prefix=V4_VERSION)
    clip = {
        "clip_id": cid,
        "split": "open",
        "scenario": m["scene"],
        "leakage_group_id": f"G_{cid}",
        "generator_family": "flow-omni-1.2-flash",
        "source_sha256": m["sha256"],
        "fps_num": 24,
        "fps_den": 1,
        "frame_count": len(frames),
        "duration_us": pts_us(len(frames)),
        "score_plane": [384, 256],
        "crop_xyxy_source": vmeta["crop_xyxy_source"],
        "review_status": "draft",
        "pipeline_version": V4_VERSION,
        "stage1_source": s1["source_tag"],
    }
    comparison = {
        "clip_id": cid,
        "scene": m["scene"],
        "group": "flagged19" if cid in DEV_FLAGGED_19 else ("approved10" if cid in DEV_APPROVED_10 else "other"),
        "v3_state": v3.get("state"),
        "v4_state": summary["state_counts"],
        "v3_dual_eye": v3.get("dual_eye", 0),
        "v4_dual_eye": summary["dual_eye_frames"],
        "v3_headless_eye": v3.get("headless_eye", 0),
        "v4_p0_errors": len(errs),
        "recheck_added": w.get("added", 0),
        "timings": w["timings"],
    }
    checkpoint = {
        "key": key,
        "clip": clip,
        "frames": rows,
        "events": events,
        "summary": summary,
        "anomalies": anomalies,
        "comparison": comparison,
        "errors": errs,
        "body_cuts": cuts,
        "eye_validation": {b: d.get("eye_validation", {}) for b, d in tracks.items()},
    }
    write_json(path, {**checkpoint, "checksum": digest(checkpoint)})
    return f"{summary['state_counts']} p0_err={len(errs)}"


def _assemble(out, work, report):
    failures, comparison = {}, []
    count = 0
    with ExitStack() as outputs:
        streams = {}
        for name in ("clips", "frames", "events", "anomalies"):
            filename = "anomalies.json" if name == "anomalies" else name + ".draft.jsonl"
            path = outputs.enter_context(atomic_path(out / filename))
            streams[name] = outputs.enter_context(path.open("w", encoding="utf-8"))
        streams["anomalies"].write("{")
        for idx, (cid, w) in enumerate(work.items()):
            d = read_json(out / "per_clip" / f"{cid}.json")
            if not d or d.get("key") != w["key"] or d.pop("checksum", None) != digest(d):
                raise RuntimeError(f"Incomplete checkpoint for {cid}")
            errors = validate_clip_p0(d["frames"], w["s1"]["vmeta"]["frame_count"], d["events"])
            if errors:
                failures[cid] = errors
            for name, rows in (("clips", [d["clip"]]), ("frames", d["frames"]), ("events", d["events"])):
                for row in rows:
                    streams[name].write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            streams["anomalies"].write(("," if idx else "") + json.dumps(cid) + ":" + json.dumps(d["anomalies"]))
            count += len(d["frames"])
            comparison.append(d["comparison"])
        streams["anomalies"].write("}")
    report.update(
        clips_count=len(work),
        frames_count=count,
        p0_integrity_pass=not failures,
        p0_failures=failures,
        comparison=comparison,
    )
    write_json(out / "v4_report.json", report)
    return report


def run_pipeline(
    clip_ids: list[str],
    out_tag: str | None = None,
    use_head_sam: bool = True,
    use_recheck: bool = True,
    recheck_model: str = "Qwen/Qwen3-VL-8B-Instruct",
    reuse_sam_cache: bool = True,
    use_4bit: bool = True,
):
    start = time.perf_counter()
    manifest, stage1 = load_all_stage1_caches()
    if (
        not clip_ids
        or len(set(clip_ids)) != len(clip_ids)
        or any(c not in manifest or c not in stage1 for c in clip_ids)
    ):
        raise ValueError("Expected unique, nonempty Open IDs with Stage 1 caches")
    if out_tag is None:
        out_tag = next(
            (n for n, ids in SUBSETS.items() if clip_ids == ids),
            "all248_v42" if set(clip_ids) == set(manifest) else "custom",
        )
    if (
        not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", out_tag)
        or out_tag.lower() in {"body_masks", "body_masks_raw", "head_masks", "anchor_audit", "local_rechecks", "v4_2_cache"}
    ):
        raise ValueError("Invalid output tag")
    out = V4_ROOT / out_tag
    if out.resolve().parent != V4_ROOT.resolve() or out.is_symlink():
        raise ValueError("Output directory must be inside v4")

    work = {
        c: {
            "m": manifest[c],
            "s1": stage1[c],
            "timings": {},
            "eyes": {},
            "cuts": {},
            "body_diag": {},
            "body_raw_path": V4_CACHE_ROOT / "body_masks_raw" / f"{c}.npz",
            "body_path": V4_CACHE_ROOT / "body_masks" / f"{c}.npz",
            "head_path": V4_CACHE_ROOT / "head_masks" / f"{c}.npz",
        }
        for c in clip_ids
    }

    with _lazy_model(lambda: Sam2ModelHost("cuda")) as get_sam:
        for i, (cid, w) in enumerate(work.items(), 1):
            _phase_a(w, get_sam, use_head_sam, reuse_sam_cache)
            print(f"[A {i}/{len(work)}] {cid} {w['timings']} cuts={w['cuts']}", flush=True)

    if use_recheck:
        with _lazy_model(lambda: LocalVLMRechecker(model_id=recheck_model, use_4bit=use_4bit)) as get_vlm:
            for i, (cid, w) in enumerate(work.items(), 1):
                _phase_b(w, get_vlm, recheck_model, reuse_sam_cache, use_4bit=use_4bit)
                print(f"[B {i}/{len(work)}] {cid} +{w['added']} eye anchors", flush=True)

    stats = _load_v3_stats()
    code = {p.name: file_hash(p) for p in pathlib.Path(__file__).parent.glob("*.py")}
    with _lazy_model(lambda: CoTracker3ContinuousTracker("cuda")) as get_tracker:
        for i, (cid, w) in enumerate(work.items(), 1):
            write_json(out / "final_audit" / f"{cid}.json", {"stage1": w["audit"], "eye_candidates": w["eyes"]})
            key = w["key"] = digest(
                [
                    V4_VERSION,
                    code,
                    w["m"],
                    w["body_meta"],
                    w.get("head_hash"),
                    w.get("recheck_hash"),
                    w["audit"],
                    w["eyes"],
                    stats.get(cid),
                ]
            )
            state = _phase_c(w, get_tracker, out, stats.get(cid, {}), key, reuse_sam_cache)
            print(f"[C {i}/{len(work)}] {cid} {state}", flush=True)

    report = _assemble(
        out,
        work,
        {
            "out_tag": out_tag,
            "pipeline_version": V4_VERSION,
            "use_head_sam": use_head_sam,
            "use_recheck": use_recheck,
            "recheck_model": recheck_model if use_recheck else None,
            "use_4bit": use_4bit,
            "elapsed_s": round(time.perf_counter() - start, 1),
        },
    )
    print(f"[{V4_VERSION}] P0_pass={report['p0_integrity_pass']} -> {out}", flush=True)
    return report


SUBSETS = {
    "smoke6": SMOKE6_IDS,
    "dev29": DEV_29_IDS,
    "dev34": DEV34_IDS,
    "dev40": DEV40_IDS,
    "flagged19": DEV_FLAGGED_19,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=[*SUBSETS, "all248", "custom"], default="dev40")
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--out-tag")
    ap.add_argument("--no-head-sam", action="store_true")
    ap.add_argument("--no-recheck", action="store_true")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--recheck-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    if args.subset in SUBSETS:
        cids = SUBSETS[args.subset]
    elif args.subset == "all248":
        manifest, _ = load_all_stage1_caches()
        cids = sorted(manifest.keys())
    else:
        cids = args.clips

    default_tag = "all248_v42" if args.subset == "all248" else args.subset
    rep = run_pipeline(
        cids,
        out_tag=args.out_tag or default_tag,
        use_head_sam=not args.no_head_sam,
        use_recheck=not args.no_recheck,
        recheck_model=args.recheck_model,
        reuse_sam_cache=not args.no_cache,
        use_4bit=not args.no_4bit,
    )
    return 0 if rep["p0_integrity_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
