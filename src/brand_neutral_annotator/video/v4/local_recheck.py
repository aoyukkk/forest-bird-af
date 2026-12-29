"""Targeted local eye rechecks, selective flip consistency and frozen Layer 6B audit."""
from __future__ import annotations

import gc
from itertools import groupby
import json
import math
import pathlib
import re
from typing import Any

import numpy as np
import torch
from PIL import Image

from .body_sam import best_gpu_dtype
from .config import TTA_CONFIG, VLM_CACHE_VERSION, V4_CACHE_ROOT
from .cache_io import digest, read_json, write_json
from .geometry import body_segments, box_center, box_iou, crop_pt_to_score
from .geometry import box_diag, crop_box_to_score, score_box_to_crop, valid_box, valid_pt

RECHECK_DIR = V4_CACHE_ROOT / "local_rechecks"

SMALL_BIRD_EYE_PROMPT = """You are inspecting a zoomed-in crop of a target bird in a wildlife video.
The crop may contain a full bird head, a tiny approaching bird head, only a wing/back/tail, water splash, foliage occlusion, or blur.

Determine:
1. head_status: one of "visible", "partial", "outside", "underwater", "occluded", "uncertain".
   - NEVER label a tail, wing tip, back, reflection, or another bird's head as the target head!
   - If the target bird's head is underwater, outside frame, or hidden, set head_status accordingly, head_box=null, eyes=[].
2. head_box: tight [x1, y1, x2, y2] in 0..1000 normalized crop coordinates around the target head + bill, or null.
3. eyes: list of 0, 1, or 2 [x, y] pupil centers in 0..1000 normalized crop coordinates.
   - An eye MUST be a visibly distinguishable dark pupil/eye socket on the head.
   - DO NOT label nostrils, dark bill bases (e.g. swan bill knob), bill tips, red ear patches, white cheeks, feather spots, or reflections as eyes!
   - Return BOTH visible pupils if both eyes are clearly distinguishable (frontal view).
4. bill_tip: optional [x, y] in 0..1000 if beak tip is visible, else null.

Reply ONLY with strict JSON:
{"head_status":"visible","head_box":[x1,y1,x2,y2],"eyes":[[x,y]],"bill_tip":[x,y]}"""

ANTI_BIAS_EYE_PROMPT = """You are inspecting a zoomed-in crop of a target bird in a wildlife video.
The crop may contain a full bird head, a tiny approaching bird head, only a wing/back/tail, water splash, foliage occlusion, or blur.

Determine:
1. head_status: one of "visible", "partial", "outside", "underwater", "occluded", "uncertain".
   - NEVER label a tail, wing tip, back, reflection, or another bird's head as the target head!
   - If the target bird's head is underwater, outside frame, or hidden, set head_status accordingly, head_box=null, eyes=[].
2. head_box: tight [x1, y1, x2, y2] in 0..1000 normalized crop coordinates around the target head + bill, or null.
3. eyes: list of 0, 1, or 2 [x, y] pupil centers in 0..1000 normalized crop coordinates.
   - Mark the actual visible dark eye/pupil on the bird's head (including on a small approaching bird when the dark eye dot on the face is visible).
   - DO NOT mark a red/colored ear patch (e.g. behind the cheek), white cheek, dark facial mask edge, bill base/knob, bill tip, nostril, crown, nape, feather spot, or reflection as an eye.
   - If the bird is facing away, head-occluded, or too motion-blurred to localize the eye, return eyes=[] and eye_evidence="invisible".
   - Return 2 points ONLY when both left and right eyes are clearly separated (frontal view).
4. Optional bill_tip and bill_base: [x, y] in 0..1000 if beak is visible, else null.
5. Optional eye_evidence: "resolved", "ambiguous", or "invisible". Optional pose: "left_profile", "right_profile", "frontal", "facing_away", or "unknown".

Reply ONLY with strict JSON (no extra text), using one of these two formats:
- Visible eye(s): {"head_status":"visible","head_box":[x1,y1,x2,y2],"eyes":[[x,y]],"bill_tip":[x,y],"bill_base":[x,y],"eye_evidence":"resolved","pose":"right_profile"}
- No visible eye: {"head_status":"visible","head_box":[x1,y1,x2,y2],"eyes":[],"bill_tip":null,"bill_base":null,"eye_evidence":"invisible","pose":"facing_away"}"""


def _extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _norm1000_box(b: Any, rw: int, rh: int, rx1: int, ry1: int) -> list[float] | None:
    if not isinstance(b, (list, tuple)) or len(b) != 4 or not valid_pt(b[:2]) or not valid_pt(b[2:]):
        return None
    vals = [float(v) for v in b]
    if max(vals) <= 1.05:
        vals = [v * 1000.0 for v in vals]
    if min(vals) < 0.0 or max(vals) > 1000.0:
        return None
    x1, y1 = rx1 + vals[0]*rw/1000, ry1 + vals[1]*rh/1000
    x2, y2 = rx1 + vals[2]*rw/1000, ry1 + vals[3]*rh/1000
    if (x2 - x1) < 3.0 or (y2 - y1) < 3.0:
        return None
    return [x1, y1, x2, y2]


def _norm1000_pt(p: Any, rw: int, rh: int, rx1: int, ry1: int) -> list[float] | None:
    if not valid_pt(p):
        return None
    x, y = float(p[0]), float(p[1])
    if max(abs(x), abs(y)) <= 1.05:
        x *= 1000.0
        y *= 1000.0
    if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
        return None
    return [rx1 + x / 1000.0 * rw, ry1 + y / 1000.0 * rh]


class LocalVLMRechecker:
    """Sequential RTX 4080 (12.9 GB) 4-bit Qwen3-VL-8B-Instruct (or 4B fallback) ROI rechecker."""

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-8B-Instruct", use_4bit: bool = True) -> None:
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        self.use_4bit = use_4bit
        self.model_id = model_id
        self.dtype = best_gpu_dtype()
        print(f"[LocalVLM] Loading {model_id} (4bit={use_4bit}, dtype={self.dtype})...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_id)
        kwargs: dict[str, Any] = {"device_map": {"": 0}}
        if use_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["dtype"] = self.dtype
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kwargs).eval()
        vram = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(f"[LocalVLM] Loaded {model_id} OK! (VRAM={vram:.2f} GB)", flush=True)

    def close(self) -> None:
        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def inspect_head_roi(
        self,
        frame_rgb: np.ndarray,
        head_box_crop: list[float],
        cw: int,
        ch: int,
        pad_scale: float = 2.8,
        min_side: int = 160,
        target_upscale: int = 384,
        flip: bool = False,
        prompt_text: str | None = None,
    ) -> dict[str, Any]:
        """Crop original-res region around head_box_crop and run anti-bias eye/head verification."""
        hx1, hy1, hx2, hy2 = head_box_crop
        hcx, hcy = 0.5 * (hx1 + hx2), 0.5 * (hy1 + hy2)
        side = max(float(min_side), max(hx2 - hx1, hy2 - hy1) * pad_scale)
        side = min(side, float(min(cw, ch)))
        rx1 = max(0, int(round(hcx - 0.5 * side)))
        ry1 = max(0, int(round(hcy - 0.5 * side)))
        rx2 = min(cw, int(round(rx1 + side)))
        ry2 = min(ch, int(round(ry1 + side)))
        rx1 = max(0, rx2 - int(round(side)))
        ry1 = max(0, ry2 - int(round(side)))
        rw, rh = max(1, rx2 - rx1), max(1, ry2 - ry1)

        crop_im = Image.fromarray(frame_rgb[ry1:ry2, rx1:rx2])
        if flip:
            crop_im = crop_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if max(rw, rh) < target_upscale:
            s = float(target_upscale) / float(max(rw, rh))
            crop_im = crop_im.resize((int(round(rw * s)), int(round(rh * s))), Image.Resampling.BICUBIC)
        elif max(rw, rh) > 640:
            s = 640.0 / float(max(rw, rh))
            crop_im = crop_im.resize((int(round(rw * s)), int(round(rh * s))), Image.Resampling.BILINEAR)

        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": crop_im},
                    {"type": "text", "text": prompt_text or ANTI_BIAS_EYE_PROMPT},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[crop_im], padding=True, return_tensors="pt").to("cuda")
        out_ids = self.model.generate(**inputs, max_new_tokens=240, do_sample=False)
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        raw_txt = self.processor.decode(gen, skip_special_tokens=True).strip()
        parsed = _extract_json(raw_txt) or {}

        h_status = str(parsed.get("head_status", "uncertain")).lower().strip()
        hb_crop = _norm1000_box(parsed.get("head_box"), rw, rh, rx1, ry1)
        eyes_crop: list[list[float]] = []
        raw_eyes = parsed.get("eyes") or []
        if isinstance(raw_eyes, list):
            for ep in raw_eyes[:2]:
                p = _norm1000_pt(ep, rw, rh, rx1, ry1)
                if p is not None:
                    eyes_crop.append(p)
        bill_crop = _norm1000_pt(parsed.get("bill_tip"), rw, rh, rx1, ry1)

        base = _norm1000_pt(parsed.get("bill_base"), rw, rh, rx1, ry1)
        pose = str(parsed.get("pose", "unknown")).lower().strip()
        if flip:
            # Normalized coordinates describe continuous ROI edges.
            for p in [*eyes_crop, bill_crop, base]:
                if p is not None:
                    p[0] = rx1 + rx2 - p[0]
            if hb_crop:
                hb_crop[0], hb_crop[2] = rx1+rx2-hb_crop[2], rx1+rx2-hb_crop[0]
            pose = {"left_profile": "right_profile", "right_profile": "left_profile"}.get(pose, pose)

        return {
            "head_status": h_status,
            "head_box_crop": hb_crop,
            "eyes_crop": eyes_crop,
            "bill_tip_crop": bill_crop,
            "bill_base_crop": base,
            "pose": pose,
            "eye_evidence": str(parsed.get("eye_evidence", "unknown")).lower().strip(),
            "flipped": flip,
            "roi_xyxy": [rx1, ry1, rx2, ry2],
            "model_id": self.model_id,
        }


def select_recheck_targets(
    clip_id: str,
    b_audit_by_bird: dict[str, dict[int, dict[str, Any]]],
    head_sam_by_bird: dict[str, dict[int, dict[str, Any]]],
    cw: int,
    ch: int,
    n_frames: int,
) -> list[tuple[str, int, list[float], str]]:
    """Scan zero-eye clips every 12 frames, onset ramps every 8, and high-risk KFs."""
    tasks: list[tuple[str, int, list[float], str]] = []
    seen: set[tuple[str, int]] = set()

    def _add(bid: str, fi: int, hb_crop: list[float], reason: str) -> None:
        rec = b_audit_by_bird[bid].get(fi)
        if rec and rec["head_status"] != "TRUSTED":
            return
        if rec and rec["eye_status"] == "REJECTED":
            reason = "rejected_eye_outlier_recheck"
        # Preserve the original ramp/zero-eye sampling priority on overlapping targets.
        if (bid, fi) not in seen:
            seen.add((bid, fi))
            tasks.append((bid, fi, hb_crop, reason))

    for bid, b_audit in sorted(b_audit_by_bird.items()):
        for fi, r in sorted(b_audit.items()):
            if r["head_status"] == "TRUSTED" and r["eye_status"] == "REJECTED" and r["head_box_crop"]:
                _add(bid, fi, r["head_box_crop"], "rejected_eye_outlier_recheck")
            elif r["head_status"] == "UNCERTAIN" and any("layer5b" in x for x in r["reasons"]):
                # Wide verification is diagnostic only. Never upgrade a suspect head to a SAM anchor.
                tasks.append((bid, fi, score_box_to_crop(r["body_box_score"], cw, ch), "wide_head_verification"))
        trusted_h_fs = sorted(
            f for f, r in b_audit.items() if r["head_status"] == "TRUSTED" and r["head_box_crop"] is not None
        )
        if len(trusted_h_fs) < 3:
            continue

        # Skip tiny distant background bird (e.g. b2 with median head diag < 26 crop px ~ 9 score px)
        med_h_crop_diag = float(np.median([box_diag(b_audit[f]["head_box_crop"]) for f in trusted_h_fs]))
        if bid != "b1" and med_h_crop_diag < 32.0:
            continue

        trusted_e_fs = sorted(
            f for f in trusted_h_fs if b_audit[f]["eye_status"] == "TRUSTED" and b_audit[f]["eye_points_crop"]
        )

        # Case 1A: zero-eye clip.
        if len(trusted_e_fs) == 0:
            hs = head_sam_by_bird.get(bid, {})
            for fi in range(0, n_frames, 12):
                if fi in b_audit and b_audit[fi]["head_status"] == "TRUSTED" and b_audit[fi]["head_box_crop"]:
                    hb = b_audit[fi]["head_box_crop"]
                elif fi in hs and hs[fi].get("bbox_s") and hs[fi]["pix"] >= 12 and hs[fi]["r_hb"] >= 0.5:
                    hb = score_box_to_crop(hs[fi]["bbox_s"], cw, ch)
                else:
                    continue
                if max(hb[2] - hb[0], hb[3] - hb[1]) >= 28.0:
                    _add(bid, fi, hb, "zero_eye_clip_scan")

        # Case 1B: delayed onset.
        elif trusted_e_fs[0] >= 48:
            first_e = trusted_e_fs[0]
            hs = head_sam_by_bird.get(bid, {})
            for fi in range(max(0, first_e - 80), first_e, 8):
                if fi in b_audit and b_audit[fi]["head_status"] == "TRUSTED" and b_audit[fi]["head_box_crop"]:
                    hb = b_audit[fi]["head_box_crop"]
                elif fi in hs and hs[fi].get("bbox_s") and hs[fi]["pix"] >= 10 and hs[fi]["r_hb"] >= 0.5:
                    hb = score_box_to_crop(hs[fi]["bbox_s"], cw, ch)
                else:
                    continue
                if max(hb[2] - hb[0], hb[3] - hb[1]) >= 26.0:
                    _add(bid, fi, hb, "pre_eye_onset_ramp")

        # Case 1C: long runs of trusted heads with no resolved eyes.
        if len(trusted_e_fs) > 0:
            def run_group(f):
                r = b_audit[f]
                return r["segment_id"], r["head_status"] == "TRUSTED" and r["eye_status"] == "ABSENT"

            for (_, absent), group in groupby(sorted(b_audit), key=run_group):
                run = list(group)
                if absent and len(run) >= 3:
                    for rf in run:
                        hb = b_audit[rf]["head_box_crop"]
                        if max(hb[2]-hb[0], hb[3]-hb[1]) >= 34:
                            _add(bid, rf, hb, "long_eye_absent_recheck")

    return tasks


def high_risk(reason, hb, rec):
    if reason in {"long_eye_absent_recheck", "rejected_eye_outlier_recheck"}:
        return True
    if rec.get("eye_occluded_by") in {"facing_away", "reed", "leaf_or_twig"}:
        return True
    # Zero-eye / onset scans on small/approaching silhouettes (e.g. V1079, V1431, V1495, V1059)
    # should NOT trigger strict refusal mode merely because the bird grows > 45px near camera.
    if reason in {"zero_eye_clip_scan", "pre_eye_onset_ramp"}:
        return False
    return (rec.get("eye_status") == "ABSENT" and
            max(hb[2]-hb[0], hb[3]-hb[1]) >= TTA_CONFIG["large_side"])


def recheck_key(source, model_id, tasks, audit, use_4bit=True):
    targets = [(b, f, hb, reason, high_risk(reason, hb, audit[b].get(f, {})))
               for b, f, hb, reason in tasks]
    return {"vlm_cache_version": VLM_CACHE_VERSION, "source_sha256": source,
            "model_id": model_id, "quantization": "nf4_double" if use_4bit else "native",
            "prompt_hash": digest([SMALL_BIRD_EYE_PROMPT, ANTI_BIAS_EYE_PROMPT]), "tta_config": dict(TTA_CONFIG),
            "roi_targets_hash": digest(targets)}


def load_cached_recheck(clip_id, key):
    data = read_json(RECHECK_DIR / f"{clip_id}.json")
    if not data or data.get("clip_id") != clip_id or any(data.get(k) != v for k, v in key.items()):
        return None
    try:
        if isinstance(data.get("items"), list) and data.get("items_hash") == digest(data["items"]):
            return data
    except ValueError:
        pass
    return None


def save_cached_recheck(clip_id, data):
    write_json(RECHECK_DIR / f"{clip_id}.json", {**data, "items_hash": digest(data["items"])})


def inspect_target(vlm, frame, task, audit, cw, ch):
    bid, fi, hb, reason = task
    is_hr = high_risk(reason, hb, audit[bid].get(fi, {}))
    ptxt = ANTI_BIAS_EYE_PROMPT if is_hr else SMALL_BIRD_EYE_PROMPT
    item = {"bird_id": bid, "frame": fi, "reason": reason, "seed_head_box_crop": hb}
    item["result"] = vlm.inspect_head_roi(frame, hb, cw, ch, pad_scale=TTA_CONFIG["original"],
                                          min_side=TTA_CONFIG["min_side"], prompt_text=ptxt)
    if is_hr:
        item["flip_result"] = vlm.inspect_head_roi(frame, hb, cw, ch, pad_scale=TTA_CONFIG["tight"],
                                                   min_side=TTA_CONFIG["tight_min"], flip=TTA_CONFIG["flip"],
                                                   prompt_text=ptxt)
    return item


def _points(res, seed, strict, cw, ch):
    hb = res.get("head_box_crop")
    if res.get("head_status") != "visible" and (strict or res.get("head_status") != "partial"):
        return []
    if res.get("eye_evidence") in {"ambiguous", "invisible"} or res.get("pose") == "facing_away":
        return []
    if not valid_box(hb):
        if strict:
            return []
        hb = seed
    if box_iou(hb, seed) < 0.10:
        return []
    tip = res.get("bill_tip_crop")
    return [p for p in (res.get("eyes_crop") or [])[:2] if valid_pt(p)
            and 0 <= p[0] < cw and 0 <= p[1] < ch
            and hb[0] < p[0] < hb[2] and hb[1] < p[1] < hb[3]
            and seed[0] < p[0] < seed[2] and seed[1] < p[1] < seed[3]
            and (not valid_pt(tip) or math.dist(p, tip) >= min(6., 0.15*box_diag(seed)))]


def _pose(rec):
    pose = rec.get("pose")
    if pose in {"frontal", "facing_away", "left_profile", "right_profile"}:
        return pose
    if len(rec.get("eye_points_crop", [])) == 2:
        return "frontal"
    h = rec["head_box_crop"]
    base, tip = rec.get("bill_base_crop"), rec.get("bill_tip_crop")
    if valid_pt(tip):
        dx = tip[0] - (base[0] if valid_pt(base) else box_center(h)[0])
        if abs(dx) > 0.08 * box_diag(h):
            return "right_profile" if dx > 0 else "left_profile"
    if rec.get("body_box_score"):
        b, hs = rec["body_box_score"], rec["head_box_score"]
        dx = box_center(hs)[0] - box_center(b)[0]
        if abs(dx) > 0.12 * (b[2]-b[0]):
            return "right_profile" if dx > 0 else "left_profile"
    return "unknown"


def _features(rec, ep):
    h = rec["head_box_crop"]
    u, v = (ep[0]-h[0])/(h[2]-h[0]), (ep[1]-h[1])/(h[3]-h[1])
    pose = _pose(rec)
    if pose == "left_profile":
        u = 1-u
    group = "profile" if pose.endswith("_profile") else pose
    base, tip = rec.get("bill_base_crop"), rec.get("bill_tip_crop")
    geom = None
    if valid_pt(base) and valid_pt(tip) and math.dist(base, tip) >= 2:
        axis = (np.array(tip)-base) / math.dist(base, tip)
        back = (np.array(base)-ep) / box_diag(h)
        geom = [float(back @ axis), abs(float(back[0]*axis[1]-back[1]*axis[0]))]
    return group, (u, v), geom


def _outlier(value, refs, floors):
    if not refs:
        return False
    a = np.asarray(refs)
    med = np.median(a, axis=0)
    mad = np.median(np.abs(a-med), axis=0)
    return bool(np.any(np.abs(np.asarray(value)-med) > np.maximum(floors, 3*mad)))


def audit_recheck_eye_candidates(audit, candidates):
    """Frozen leave-one-out references. Only Stage 1 and independent TTA can vote."""
    for bid, rows in candidates.items():
        refs = []
        for source, records in (("stage1", audit[bid]), ("tta", rows)):
            for f, rec in records.items():
                if source == "stage1":
                    if rec["head_status"] != "TRUSTED" or rec["eye_status"] != "TRUSTED":
                        continue
                elif not rec["tta_verified"] or rec["eye_status"] != "CANDIDATE":
                    continue
                for p in rec["eye_points_crop"]:
                    group, uv, geom = _features(rec, p)
                    if geom is not None and geom[0] < -0.04:
                        continue
                    if all(0 < v < 1 for v in uv):
                        refs.append((source, f, rec["segment_id"], group, uv, geom))
        for f, rec in rows.items():
            if rec["eye_status"] != "CANDIDATE":
                continue
            keep = []
            for i, ep in enumerate(rec["eye_points_crop"]):
                group, uv, geom = _features(rec, ep)
                local = [x for x in refs if x[2] == rec["segment_id"] and x[3] == group
                         and 0 < abs(f-x[1]) <= 48 and
                         (group != "frontal" or (uv[0] < .5) == (x[4][0] < .5))]
                clean = [x for x in local if x[0] == "stage1"] or local
                # SAM and protocol boxes have different extents on a tiny head.
                # A lone, larger TTA box does not establish a reliable MAD.
                h = rec["head_box_crop"]
                tiny = max(h[2]-h[0], h[3]-h[1]) < TTA_CONFIG["large_side"]
                if tiny and not any(x[0] == "stage1" for x in clean):
                    clean = [x for x in clean if .7 <= box_diag(rows[x[1]]["head_box_crop"])/box_diag(h) <= 1.4]
                    if len({x[1] for x in clean}) < 2:
                        clean = []
                if geom is not None and (geom[0] < -0.04 or
                        _outlier(geom, [x[5] for x in local if x[5] is not None], [.15, .12])):
                    rec["reasons"].append("bill_axis_outlier")
                elif _outlier(uv, [x[4] for x in clean], [.16, .12]):
                    rec["reasons"].append("pose_mad_outlier")
                else:
                    keep.append(i)
            for k in ("eye_points_crop", "eye_points_score"):
                rec[k] = [rec[k][i] for i in keep]
            rec["eye_status"] = "TRUSTED" if keep else "REJECTED"
    return candidates


def apply_recheck_to_audit(audit, recheck_data, cw, ch, body_masks, cuts_by_bird=None):
    """Return independent eye records. Never synthesize or modify Stage 1 keyframes."""
    candidates = {b: {} for b in audit}
    segments = {b: body_segments(body_masks[b], cuts=(cuts_by_bird or {}).get(b)) for b in audit}
    for item in (recheck_data or {}).get("items", []):
        b, f, reason = item["bird_id"], int(item["frame"]), item["reason"]
        if b not in audit or f not in segments[b]:
            continue
        cur, res = audit[b].get(f, {}), item["result"]
        if reason == "wide_head_verification":
            # Report independent evidence without relabelling the suspect Stage 1 head.
            candidates[b][f] = {"source": reason, "eye_status": "REJECTED", "hard_veto": True,
                                "reasons": ["head_motion_warning"], "tta_verified": False,
                                "returned_head_box_crop": res.get("head_box_crop"),
                                "returned_head_status": res.get("head_status")}
            continue
        if cur and (cur["head_status"] != "TRUSTED" or cur["eye_status"] == "TRUSTED"):
            continue
        strict = reason == "rejected_eye_outlier_recheck"
        if strict and cur.get("head_status") != "TRUSTED":
            continue
        hb = item["seed_head_box_crop"]
        eyes = _points(res, hb, strict, cw, ch)
        risk = high_risk(reason, hb, cur)
        errs = []
        if risk:
            flipped = _points(item.get("flip_result", {}), hb, strict, cw, ch)
            limit = max(TTA_CONFIG["floor"], TTA_CONFIG["fraction"]*box_diag(hb))
            # One-to-one matching even if the response reverses the order of pupils.
            pairs = sorted((math.dist(p, q), i, j) for i, p in enumerate(eyes) for j, q in enumerate(flipped))
            matched, used = set(), set()
            for dist, i, j in pairs:
                if dist <= limit and i not in matched and j not in used:
                    matched.add(i)
                    used.add(j)
                    errs.append(dist)
            eyes = [p for i, p in enumerate(eyes) if i in matched]
        rec = {"segment_id": segments[b][f], "head_box_crop": hb,
               "head_box_score": crop_box_to_score(hb, cw, ch),
               "eye_points_crop": eyes, "eye_points_score": [crop_pt_to_score(p, cw, ch) for p in eyes],
               "eye_status": "CANDIDATE" if eyes else "REJECTED",
               "tta_verified": risk and bool(eyes), "tta_error": max(errs, default=None),
               "pose": res.get("pose"), "bill_base_crop": res.get("bill_base_crop"),
               "bill_tip_crop": res.get("bill_tip_crop"), "source": reason,
               "reasons": [] if eyes else ["tta_failed" if risk else "no_resolved_eye"],
               "hard_veto": (res.get("head_status") in {"outside", "underwater", "occluded"}
                             or res.get("pose") == "facing_away")}
        if cur.get("body_box_score"):
            rec["body_box_score"] = cur["body_box_score"]
        rec["pose"] = _pose(rec)
        candidates[b][f] = rec
    return audit_recheck_eye_candidates(audit, candidates)
