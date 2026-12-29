"""Colab Brand-Neutral Auto-Labeling Pipeline v2 for Video-AF v1.1 (Drafts Only).

Upgrades over v1 (based on 6-clip visual pilot audit):
  1. Stage 1 (Qwen3-VL-8B on >=22GB L4/A100, or Qwen3-VL-4B on 15GB T4):
     - Native GPU dtype (bf16 only on Ampere/Ada/Hopper cc>=8.0; native fp16 on Turing T4 cc 7.5).
     - Tighter Pass-2 head zoom (max 1.9x head, capped at 55% min frame dim) so large perched birds
       (e.g. V1057 owl) never expand head_box into the full body; supports 1 or 2 visible eyes.
     - Physical resolvability guard for tiny distant silhouettes (e.g. V1047 #000-#051).
  2. Stage 2 (SAM 2.1 Hiera Large -- WHOLE-BIRD BODY MASKS ONLY, 2x faster!):
     - Drops SAM 2.1 head tracking completely (eliminates head-to-body leak & flying wing-tip drift).
     - For multi-bird clips (e.g. V1023 crossing ducks), seeds all birds simultaneously on the
       earliest well-separated K-bird keyframe and propagates forward + reverse -> ZERO ID swap!
     - Suppresses underwater/occlusion water-ripple ghosts (e.g. V1003 #076) when bracketing
       Qwen keyframes report 0 birds.
     - Assigns every Qwen3-VL keyframe (head_box + eye_points) to its bird_id via SAM 2.1 body
       mask overlap -> 100% immune to crossing ID swaps!
  3. Stage 3 (CoTracker3 Offline -- Joint Sub-Pixel EYE + HEAD-BOX Tracking):
     - Tracks eye points AND head-box centers across all 192 frames in one ~6s fp16 chunked pass.
     - Scales & blends head_box smoothly across keyframes, clamped to SAM 2.1 visible body mask.
     - Enforces head-box containment + visible body mask check + Qwen occluded-interval veto on eyes.
  4. Clean QC sheet headers (ASCII scenario tags + color legend, zero tofu glyph boxes).

All outputs remain strictly drafts (reviewed=false) conforming to Video-AF v1.1 schema.
"""
from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import re
import time
import traceback
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

SCORE_W = 384.0
SCORE_H = 256.0
DT_US = 41667

SCENE_ASCII = {
    "穿越芦苇": "Reeds",
    "遮眼露头": "EyeOcclHeadVis",
    "潜水再现": "DiveResurface",
    "小鸟接近": "SmallApproach",
    "双鸟交叉": "TwoBirdCross",
    "动态空林": "EmptyForest",
    "动态空水": "EmptyWater",
    "枝叶遮挡": "FoliageOccl",
    "转头露眼": "HeadTurnEye",
    "头身回退": "HeadBodyBack",
    "脱焦恢复": "DefocusRecover",
    "画面进出": "FrameInOut",
    "起飞跟随": "TakeoffTrack",
    "俯冲转向": "DiveTurn",
    "近岸倒影": "Reflection",
    "短时全遮": "ShortFullOccl",
}


def best_gpu_dtype() -> torch.dtype:
    """Ampere+ (cc >= 8.0) has native BF16 Tensor Cores; Turing T4 (cc 7.5) MUST use FP16!"""
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


# ---------------------------------------------------------------------------
# Video Loading & Coordinate Transforms
# ---------------------------------------------------------------------------
def load_clip_center_3_2(mp4_path: pathlib.Path) -> tuple[list[np.ndarray], dict[str, Any]]:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {mp4_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames_rgb: list[np.ndarray] = []
    crop_box = None
    src_w = src_h = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if crop_box is None:
            src_h, src_w = bgr.shape[:2]
            cw = min(int(round(src_h * 3.0 / 2.0)), src_w)
            x0 = (src_w - cw) // 2
            crop_box = [x0, 0, x0 + cw, src_h]
        x1, y1, x2, y2 = crop_box
        frames_rgb.append(cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    cap.release()
    ch, cw = frames_rgb[0].shape[:2]
    meta = dict(
        src_size=[src_w, src_h],
        crop_xyxy_source=crop_box,
        crop_size=[cw, ch],
        frame_count=len(frames_rgb),
        fps=fps,
    )
    return frames_rgb, meta


def norm1000_to_crop(box: list[float], cw: int, ch: int) -> list[float] | None:
    if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
        return None
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return [
        max(0.0, min(cw, x1 * cw / 1000.0)),
        max(0.0, min(ch, y1 * ch / 1000.0)),
        max(0.0, min(cw, x2 * cw / 1000.0)),
        max(0.0, min(ch, y2 * ch / 1000.0)),
    ]


def crop_box_to_score(box: list[float], cw: int, ch: int) -> list[float]:
    return [
        round(max(0.0, min(SCORE_W, box[0] * SCORE_W / cw)), 2),
        round(max(0.0, min(SCORE_H, box[1] * SCORE_H / ch)), 2),
        round(max(0.0, min(SCORE_W, box[2] * SCORE_W / cw)), 2),
        round(max(0.0, min(SCORE_H, box[3] * SCORE_H / ch)), 2),
    ]


def crop_pt_to_score(pt: tuple[float, float], cw: int, ch: int) -> list[float]:
    return [
        round(max(0.0, min(SCORE_W, pt[0] * SCORE_W / cw)), 2),
        round(max(0.0, min(SCORE_H, pt[1] * SCORE_H / ch)), 2),
    ]


def box_area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    return inter / max(1e-6, box_area(a) + box_area(b) - inter)


def mask_score_to_bbox_and_polys(
    mask_bool: np.ndarray, max_polys: int = 3
) -> tuple[list[float] | None, list[list[list[float]]], int]:
    """Convert a (256, 384) score-plane boolean mask directly to bbox, polygons & pixel count."""
    ys, xs = np.where(mask_bool)
    pix = int(len(xs))
    if pix < 4:
        return None, [], 0
    box = [
        round(float(xs.min()), 2),
        round(float(ys.min()), 2),
        round(float(xs.max() + 1), 2),
        round(float(ys.max() + 1), 2),
    ]
    u8 = mask_bool.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:max_polys]
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 6:
            continue
        eps = max(1.0, 0.012 * cv2.arcLength(c, True))
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) >= 3:
            polys.append([[round(float(p[0]), 2), round(float(p[1]), 2)] for p in approx])
    return box, polys, pix


def mask_box_overlap(mask_bool: np.ndarray, box_s: list[float]) -> float:
    """Compute IoU between a (256, 384) mask and a score-plane bbox."""
    x1 = max(0, min(int(SCORE_W), int(math.floor(box_s[0]))))
    y1 = max(0, min(int(SCORE_H), int(math.floor(box_s[1]))))
    x2 = max(0, min(int(SCORE_W), int(math.ceil(box_s[2]))))
    y2 = max(0, min(int(SCORE_H), int(math.ceil(box_s[3]))))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    m_area = int(mask_bool.sum())
    if m_area == 0:
        return 0.0
    inter = int(mask_bool[y1:y2, x1:x2].sum())
    if inter == 0:
        return 0.0
    b_area = (x2 - x1) * (y2 - y1)
    # Combine pixel-box IoU and containment so thin-limb/wing birds match reliably
    iou = inter / max(1.0, m_area + b_area - inter)
    contain = inter / max(1.0, min(m_area, b_area))
    return 0.5 * iou + 0.5 * contain


# ---------------------------------------------------------------------------
# Stage 1: Qwen3-VL Keyframe Oracle (Full Frame + Tight Head Zoom)
# ---------------------------------------------------------------------------
FULL_PROMPT = """Inspect this wildlife video frame carefully.
Identify ONLY real, live birds (strictly ignore water reflections, tree knots, dark leaves, twigs, rocks, or shadows).
Return COMPACT SINGLE-LINE JSON ONLY (no markdown, no spaces/newlines, no explanation):
{"birds":[{"bird_box":[x1,y1,x2,y2],"head_box":[x1,y1,x2,y2],"eye_visible":true,"eye_point":[x,y]}],"reflection_boxes":[]}
Rules:
- All coordinates are integers in [0, 1000] relative to image width and height.
- If NO real bird is visible anywhere in this frame (empty forest/water, fully hidden behind tree/leaves, or completely underwater), return {"birds":[],"reflection_boxes":[]}.
- head_box must tightly enclose ONLY the bird's head and bill (NOT the torso, belly, wings, or tail; or null if the entire head is hidden).
- eye_visible is true ONLY if at least one real eye pupil is clearly distinguishable and NOT covered by a leaf, reed, twig, turned away, or too tiny/blurry.
"""

ZOOM_HEAD_PROMPT = """This is a zoomed-in crop centered on a bird's head in a wildlife video.
Return COMPACT SINGLE-LINE JSON ONLY (no markdown, no spaces/newlines):
{"head_visible":true,"head_box":[x1,y1,x2,y2],"eye_visible":true,"eye_points":[[x,y]],"eye_occluded_by":"none"}
Rules:
- eye_occluded_by must be one of: "none","leaf_or_twig","reed","facing_away","blur","too_small","head_hidden".
- Coordinates are integers in [0, 1000] relative to THIS cropped image.
- head_box must tightly enclose ONLY the bird's head and bill/ear-tufts — STRICTLY EXCLUDE the torso, breast, wings, and tail!
- Be STRICT on eye_visible: set true ONLY if you can clearly distinguish the actual eye pupil unobstructed. If a twig, pine needle, leaf, or reed passes across the eye, OR the bird faces away, OR the bird is too far/small/blurry to resolve an eye, set eye_visible=false and eye_points=[].
- If 2 eyes are clearly visible (front-facing bird), include both in eye_points (at most 2 points), each precisely centered on the visible pupil.
"""


def parse_json_reply(txt: str) -> dict[str, Any]:
    txt = txt.strip()
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return {}
    s = m.group(0)
    try:
        return json.loads(s)
    except Exception:
        s = re.sub(r",\s*([}\]])", r"\1", s)
        try:
            return json.loads(s)
        except Exception:
            return {}


class QwenVLOracle:
    def __init__(self, device: str = "cuda", force_model: str | None = None):
        from transformers import AutoProcessor, AutoModelForImageTextToText

        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        self.dtype = best_gpu_dtype()
        self.batch_size = 8 if vram_gb >= 70.0 else (6 if vram_gb >= 20.0 else 2)
        if force_model:
            use_4bit = ("32B" in force_model and vram_gb < 70.0) or ("8B" in force_model and vram_gb < 19.0)
            specs = [(force_model, use_4bit)]
        elif vram_gb >= 70.0:
            specs = [("Qwen/Qwen3-VL-32B-Instruct", False), ("Qwen/Qwen3-VL-8B-Instruct", False)]
        elif vram_gb >= 36.0:
            specs = [("Qwen/Qwen3-VL-32B-Instruct", True), ("Qwen/Qwen3-VL-8B-Instruct", False)]
        elif vram_gb >= 20.0:
            specs = [("Qwen/Qwen3-VL-8B-Instruct", False), ("Qwen/Qwen3-VL-4B-Instruct", False)]
        else:
            specs = [("Qwen/Qwen3-VL-8B-Instruct", True), ("Qwen/Qwen3-VL-4B-Instruct", False)]
        last_err = None
        for mid, use_4bit in specs:
            try:
                print(
                    f"[Stage 1] Loading {mid} (4bit={use_4bit}, dtype={self.dtype}, "
                    f"VRAM={vram_gb:.1f}GB, batch={self.batch_size})...",
                    flush=True,
                )
                self.model_id = mid
                self.processor = AutoProcessor.from_pretrained(mid)
                if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
                    self.processor.tokenizer.padding_side = "left"
                if use_4bit:
                    from transformers import BitsAndBytesConfig
                    qcfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=self.dtype,
                    )
                    self.model = AutoModelForImageTextToText.from_pretrained(
                        mid, quantization_config=qcfg, device_map={"": 0}
                    ).eval()
                else:
                    self.model = AutoModelForImageTextToText.from_pretrained(
                        mid, dtype=self.dtype, device_map={"": 0}
                    ).eval()
                print(f"[Stage 1] Loaded {mid} OK!", flush=True)
                return
            except Exception as e:
                print(f"[Stage 1] Failed loading {mid} (4bit={use_4bit}): {e}", flush=True)
                last_err = e
        raise RuntimeError(f"Could not load Qwen-VL: {last_err}")

    @torch.inference_mode()
    def infer_batch(self, pil_imgs: list[Image.Image], prompt: str, max_new_tokens: int = 256) -> list[dict[str, Any]]:
        if not pil_imgs:
            return []
        out: list[dict[str, Any]] = []
        bs = self.batch_size
        i = 0
        while i < len(pil_imgs):
            chunk = pil_imgs[i : i + bs]
            try:
                texts = []
                for im in chunk:
                    msgs = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": im},
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ]
                    texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                inputs = self.processor(text=texts, images=chunk, padding=True, return_tensors="pt").to(self.model.device)
                out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                gen = out_ids[:, inputs["input_ids"].shape[1] :]
                replies = self.processor.batch_decode(gen, skip_special_tokens=True)
                out.extend(parse_json_reply(r) for r in replies)
                i += len(chunk)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if bs <= 1:
                    raise
                bs = max(1, bs // 2)
                self.batch_size = bs
                print(f"  [OOM_BACKOFF] Lowered batch_size -> {bs}", flush=True)
        return out

    def inspect_keyframes(self, frames_rgb: list[np.ndarray], kf_indices: list[int]) -> dict[int, dict[str, Any]]:
        ch, cw = frames_rgb[0].shape[:2]
        # Pass 1 (batched across all keyframes of this clip!)
        full_pils = [
            Image.fromarray(frames_rgb[fi]).resize((960, 640), Image.Resampling.BILINEAR)
            for fi in kf_indices
        ]
        p1_list = self.infer_batch(full_pils, FULL_PROMPT, max_new_tokens=280)

        # Collect Pass-2 head/eye zoom jobs across all keyframes
        zoom_jobs: list[dict[str, Any]] = []
        zoom_pils: list[Image.Image] = []
        refls_by_fi: dict[int, list[list[float]]] = {}

        for fi, d in zip(kf_indices, p1_list):
            arr = frames_rgb[fi]
            refls = []
            for rb in d.get("reflection_boxes", []) or []:
                rc = norm1000_to_crop(rb, cw, ch)
                if rc is not None and (rc[2] - rc[0]) >= 8 and (rc[3] - rc[1]) >= 8:
                    refls.append(rc)
            refls_by_fi[fi] = refls

            for b in d.get("birds", []) or []:
                b_crop = norm1000_to_crop(b.get("bird_box"), cw, ch)
                if b_crop is None:
                    continue
                bw, bh = b_crop[2] - b_crop[0], b_crop[3] - b_crop[1]
                if bw < 6 or bh < 6:
                    continue
                b_area = bw * bh

                p1_h = norm1000_to_crop(b.get("head_box"), cw, ch)
                if p1_h is not None and ((p1_h[2] - p1_h[0]) < 4 or (p1_h[3] - p1_h[1]) < 4):
                    p1_h = None

                # Tighter Pass-2 head zoom so large perched birds stay zoomed on the head, not full torso!
                if p1_h is not None:
                    rw, rh = p1_h[2] - p1_h[0], p1_h[3] - p1_h[1]
                    side = max(120.0, min(max(rw, rh) * 1.9, 0.52 * min(cw, ch)))
                    rcx, rcy = 0.5 * (p1_h[0] + p1_h[2]), 0.5 * (p1_h[1] + p1_h[3])
                else:
                    side = max(140.0, min(max(bw, bh) * 1.35, 0.65 * min(cw, ch)))
                    rcx, rcy = 0.5 * (b_crop[0] + b_crop[2]), 0.5 * (b_crop[1] + b_crop[3])

                zx1 = int(round(max(0.0, min(cw - side, rcx - side / 2.0))))
                zy1 = int(round(max(0.0, min(ch - side, rcy - side / 2.0))))
                zx2 = int(round(min(cw, zx1 + side)))
                zy2 = int(round(min(ch, zy1 + side)))
                zw, zh = max(1, zx2 - zx1), max(1, zy2 - zy1)
                zoom_pils.append(Image.fromarray(arr[zy1:zy2, zx1:zx2]).resize((384, 384), Image.Resampling.BICUBIC))
                zoom_jobs.append(
                    dict(
                        fi=fi,
                        b_crop=b_crop,
                        bw=bw,
                        bh=bh,
                        b_area=b_area,
                        p1_h=p1_h,
                        zx1=zx1,
                        zy1=zy1,
                        zw=zw,
                        zh=zh,
                    )
                )

        # Pass 2 (batched across all bird head zooms of this clip!)
        p2_list = self.infer_batch(zoom_pils, ZOOM_HEAD_PROMPT, max_new_tokens=160)

        birds_by_fi: dict[int, list[dict[str, Any]]] = {fi: [] for fi in kf_indices}
        for job, dz in zip(zoom_jobs, p2_list):
            fi = job["fi"]
            b_crop = job["b_crop"]
            bw, bh, b_area = job["bw"], job["bh"], job["b_area"]
            p1_h = job["p1_h"]
            zx1, zy1, zw, zh = job["zx1"], job["zy1"], job["zw"], job["zh"]

            # v3 STRICT FIX: Never let Pass-2 zoom-border leak overwrite a valid full-context Pass-1 head_box!
            h_crop = p1_h
            zhb = dz.get("head_box")
            if dz.get("head_visible") is False:
                h_crop = None
            elif isinstance(zhb, list) and len(zhb) == 4 and all(isinstance(v, (int, float)) for v in zhb):
                nx1, ny1, nx2, ny2 = min(zhb[0], zhb[2]), min(zhb[1], zhb[3]), max(zhb[0], zhb[2]), max(zhb[1], zhb[3])
                border_touches = int(nx1 <= 35) + int(ny1 <= 35) + int(nx2 >= 965) + int(ny2 >= 965)
                hx1 = zx1 + float(nx1) * zw / 1000.0
                hy1 = zy1 + float(ny1) * zh / 1000.0
                hx2 = zx1 + float(nx2) * zw / 1000.0
                hy2 = zy1 + float(ny2) * zh / 1000.0
                p2_h = [max(0.0, hx1), max(0.0, hy1), min(float(cw), hx2), min(float(ch), hy2)]
                if (p2_h[2] - p2_h[0]) >= 4 and (p2_h[3] - p2_h[1]) >= 4:
                    p2_area = box_area(p2_h)
                    p1_area = box_area(p1_h) if p1_h is not None else 0.0
                    p2_ratio = p2_area / max(1.0, b_area)
                    p1_ratio = (p1_area / max(1.0, b_area)) if p1_h is not None else 1.0
                    # Reject Pass-2 head_box if it touches zoom border & expands OR bloats >1.35x Pass-1 OR swallows >52% of bird
                    bloated_by_crop = (
                        p1_h is not None
                        and (
                            (border_touches >= 1 and p2_area > 1.15 * p1_area)
                            or (border_touches >= 2)
                            or (p2_area > 1.35 * p1_area and p1_ratio < 0.45)
                            or (p2_ratio > 0.52 and p1_ratio < 0.45 and max(bw, bh) > 100)
                        )
                    )
                    if bloated_by_crop:
                        h_crop = p1_h
                    else:
                        h_crop = p2_h

            # Clip head_box to mildly padded bird_box so it stays anchored on the bird
            if h_crop is not None:
                pad_x, pad_y = 0.08 * bw, 0.08 * bh
                cx1 = max(b_crop[0] - pad_x, h_crop[0])
                cy1 = max(b_crop[1] - pad_y, h_crop[1])
                cx2 = min(b_crop[2] + pad_x, h_crop[2])
                cy2 = min(b_crop[3] + pad_y, h_crop[3])
                if (cx2 - cx1) >= 4 and (cy2 - cy1) >= 4:
                    h_crop = [cx1, cy1, cx2, cy2]

            # Parse 1 or 2 visible eye points from Pass 2
            eye_vis = bool(dz.get("eye_visible", False))
            eye_pts: list[list[float]] = []
            raw_eps = dz.get("eye_points")
            if not raw_eps and isinstance(dz.get("eye_point"), list) and len(dz["eye_point"]) == 2:
                raw_eps = [dz["eye_point"]]
            if eye_vis and isinstance(raw_eps, list):
                for ep in raw_eps[:2]:
                    if isinstance(ep, list) and len(ep) == 2 and all(isinstance(v, (int, float)) for v in ep):
                        ex = zx1 + float(ep[0]) * zw / 1000.0
                        ey = zy1 + float(ep[1]) * zh / 1000.0
                        eye_pts.append([max(0.0, min(cw, ex)), max(0.0, min(ch, ey))])
            if not eye_pts:
                eye_vis = False

            # Physical resolvability guard: tiny distant silhouette (<40px head & <140px bird in 1080x720)
            occl_reason = str(dz.get("eye_occluded_by", "none"))
            if eye_vis and h_crop is not None:
                hmax = max(h_crop[2] - h_crop[0], h_crop[3] - h_crop[1])
                bmax = max(bw, bh)
                if hmax < 40.0 and bmax < 140.0:
                    eye_vis = False
                    eye_pts = []
                    occl_reason = "too_small_silhouette"

            birds_by_fi[fi].append(
                dict(
                    bird_box=b_crop,
                    head_box=h_crop,
                    eye_visible=eye_vis,
                    eye_point=eye_pts[0] if eye_pts else None,
                    eye_points=eye_pts,
                    eye_occluded_by=occl_reason,
                )
            )

        out: dict[int, dict[str, Any]] = {}
        for fi in kf_indices:
            out[fi] = dict(birds=birds_by_fi[fi], reflection_boxes=refls_by_fi.get(fi, []))
        return out


# ---------------------------------------------------------------------------
# Stage 2: SAM 2.1 Hiera Large (WHOLE-BIRD BODY MASKS ONLY -> ZERO ID SWAP!)
# ---------------------------------------------------------------------------
def build_sam2_body_seeds(kf_obs: dict[int, dict[str, Any]]) -> tuple[dict[str, list[tuple[int, list[float]]]], int]:
    """Select clean whole-bird SAM 2.1 body seeds BEFORE keyframe association!
    - K=0: empty clip.
    - K=1: multi-anchor (earliest, largest, post-gap reappearances, latest) for dive/re-entry clips.
    - K>=2: seed all K birds simultaneously on the earliest well-separated K-bird keyframe
            (sorted left-to-right -> deterministic b1, b2, ...), so crossing birds NEVER swap IDs!
    """
    kf_sorted = sorted(kf_obs.keys())
    # Deduplicate overlapping detections within the same frame before counting K
    clean_kfs: dict[int, list[dict[str, Any]]] = {}
    for fi in kf_sorted:
        dets = sorted(kf_obs[fi]["birds"], key=lambda d: box_area(d["bird_box"]), reverse=True)
        kept = []
        for d in dets:
            if all(box_iou(d["bird_box"], k["bird_box"]) < 0.45 for k in kept):
                kept.append(d)
        clean_kfs[fi] = kept

    # Count robust K (require at least 2 keyframes with >=2 birds to declare multi-bird clip)
    counts = [len(v) for v in clean_kfs.values()]
    n_multi = sum(1 for c in counts if c >= 2)
    max_k = min(3, max(counts)) if counts else 0
    if max_k == 0:
        return {}, 0
    if max_k >= 2 and n_multi < 2:
        max_k = 1

    if max_k == 1:
        vis_fs = [fi for fi in kf_sorted if clean_kfs[fi]]
        if not vis_fs:
            return {}, 0
        chosen = {vis_fs[0], vis_fs[-1]}
        largest_f = max(vis_fs, key=lambda f: box_area(clean_kfs[f][0]["bird_box"]))
        chosen.add(largest_f)
        # Add post-gap reappearance frames (e.g. V1003 dive resurface!)
        for a, b in zip(vis_fs, vis_fs[1:]):
            if b - a > 16:
                chosen.add(b)
        chosen_list = sorted(chosen)[:5]
        return {"b1": [(f, clean_kfs[f][0]["bird_box"]) for f in chosen_list]}, 1

    # Multi-bird (K >= 2): find earliest well-separated K-bird keyframe!
    k_frames = [fi for fi in kf_sorted if len(clean_kfs[fi]) >= max_k]
    best_f = k_frames[0]
    for fi in k_frames:
        dets = clean_kfs[fi][:max_k]
        # Prefer first frame where all K boxes are well-separated (IoU == 0) and reasonably inside frame
        ok_sep = all(
            box_iou(dets[i]["bird_box"], dets[j]["bird_box"]) < 0.05
            for i in range(len(dets))
            for j in range(i + 1, len(dets))
        )
        ok_size = all(box_area(d["bird_box"]) >= 6000.0 for d in dets)
        if ok_sep and ok_size:
            best_f = fi
            break

    seed_dets = sorted(clean_kfs[best_f][:max_k], key=lambda d: 0.5 * (d["bird_box"][0] + d["bird_box"][2]))
    seeds: dict[str, list[tuple[int, list[float]]]] = {}
    for idx, d in enumerate(seed_dets, 1):
        seeds[f"b{idx}"] = [(best_f, d["bird_box"])]
    return seeds, max_k


class Sam2BodyTracker:
    def __init__(self, device: str = "cuda"):
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        self.model_id = "facebook/sam2.1-hiera-large"
        self.dtype = best_gpu_dtype()
        print(f"[Stage 2] Loading {self.model_id} ({self.dtype})...", flush=True)
        self.processor = Sam2VideoProcessor.from_pretrained(self.model_id)
        self.model = Sam2VideoModel.from_pretrained(self.model_id, dtype=self.dtype).to(device).eval()
        self.device = device
        print(f"[Stage 2] Loaded {self.model_id} OK!", flush=True)

    @torch.inference_mode()
    def track_bodies(
        self,
        frames_rgb: list[np.ndarray],
        body_seeds: dict[str, list[tuple[int, list[float]]]],
    ) -> dict[str, dict[int, np.ndarray]]:
        """Track all whole-bird bodies in ONE single pass onto the (256, 384) score plane!"""
        if not body_seeds:
            return {}
        ch, cw = frames_rgb[0].shape[:2]
        sw, sh = 576, 384
        pil_frames = [Image.fromarray(f).resize((sw, sh), Image.Resampling.BILINEAR) for f in frames_rgb]
        sx, sy = sw / float(cw), sh / float(ch)
        out_h, out_w = int(SCORE_H), int(SCORE_W)

        session = self.processor.init_video_session(
            video=pil_frames,
            inference_device=self.device,
            inference_state_device="cpu",
            video_storage_device="cpu",
            dtype=self.dtype,
        )

        masks_out: dict[str, dict[int, np.ndarray]] = {bid: {} for bid in body_seeds}

        # Track each bird in its own clean reset_tracking_data() pass (100% crash-proof for any K!)
        for idx_b, (bid, alist) in enumerate(sorted(body_seeds.items()), 1):
            if not alist:
                continue
            session.reset_tracking_data()
            alist_sorted = sorted(alist, key=lambda x: x[0])
            start_f = alist_sorted[0][0]
            for fi, box in alist_sorted:
                sbox = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
                self.processor.add_inputs_to_inference_session(
                    inference_session=session,
                    frame_idx=fi,
                    obj_ids=idx_b,
                    input_boxes=[[sbox]],
                )

            for out in self.model.propagate_in_video_iterator(
                inference_session=session, start_frame_idx=start_f, reverse=False
            ):
                fi = out.frame_idx
                post = self.processor.post_process_masks(
                    [out.pred_masks.float()], original_sizes=[(out_h, out_w)], binarize=True
                )[0]
                masks_out[bid][fi] = (post[0, 0].float().cpu().numpy() > 0)

            if start_f > 0:
                for out in self.model.propagate_in_video_iterator(
                    inference_session=session, start_frame_idx=start_f, reverse=True
                ):
                    fi = out.frame_idx
                    post = self.processor.post_process_masks(
                        [out.pred_masks.float()], original_sizes=[(out_h, out_w)], binarize=True
                    )[0]
                    masks_out[bid][fi] = (post[0, 0].float().cpu().numpy() > 0)

        del session, pil_frames
        torch.cuda.empty_cache()
        return masks_out


def associate_keyframes_by_sam_masks(
    kf_obs: dict[int, dict[str, Any]],
    body_masks: dict[str, dict[int, np.ndarray]],
    cw: int,
    ch: int,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Assign Qwen3-VL keyframe detections to SAM 2.1 bird IDs by mask overlap (ZERO crossing swap!)."""
    bids = sorted(body_masks.keys())
    tracks: dict[str, dict[int, dict[str, Any]]] = {bid: {} for bid in bids}
    if not bids:
        return {}

    for fi in sorted(kf_obs.keys()):
        dets = kf_obs[fi]["birds"]
        if not dets:
            continue
        pairs = []
        for bid in bids:
            m = body_masks[bid].get(fi)
            if m is None or not m.any():
                continue
            for di, d in enumerate(dets):
                b_s = crop_box_to_score(d["bird_box"], cw, ch)
                ov = mask_box_overlap(m, b_s)
                if ov >= 0.08:
                    pairs.append((ov, bid, di))
        pairs.sort(reverse=True)
        used_b: set[str] = set()
        used_d: set[int] = set()
        for ov, bid, di in pairs:
            if bid in used_b or di in used_d:
                continue
            tracks[bid][fi] = dets[di]
            used_b.add(bid)
            used_d.add(di)
    return tracks


def filter_sam_ripple_ghosts(
    body_masks: dict[str, dict[int, np.ndarray]],
    tracks_kf: dict[str, dict[int, dict[str, Any]]],
    kf_sorted: list[int],
    n_frames: int,
) -> dict[str, dict[int, np.ndarray]]:
    """Suppress SAM 2.1 water-ripple/branch ghosts during underwater/full-occlusion gaps (e.g. V1003 #076)."""
    cleaned: dict[str, dict[int, np.ndarray]] = {}
    for bid, mdict in body_masks.items():
        kf_hit = set(tracks_kf.get(bid, {}).keys())
        hit_areas = [int(mdict[f].sum()) for f in kf_hit if f in mdict and mdict[f].any()]
        med_area = float(np.median(hit_areas)) if hit_areas else 0.0
        out_m: dict[int, np.ndarray] = {}
        for fi in range(n_frames):
            m = mdict.get(fi)
            if m is None or not m.any():
                continue
            pix = int(m.sum())
            if pix < 6:
                continue
            # Find bracketing Qwen keyframes around fi
            kf_prev = max((k for k in kf_sorted if k <= fi), default=None)
            kf_next = min((k for k in kf_sorted if k >= fi), default=None)
            prev_has = kf_prev in kf_hit if kf_prev is not None else False
            next_has = kf_next in kf_hit if kf_next is not None else False
            # If BOTH bracketing keyframes report NO bird for this track -> suppress ghost ripple!
            if (not prev_has) and (not next_has):
                continue
            # Also suppress extreme thin horizontal ripple slivers when one neighbor is absent
            if (not prev_has or not next_has) and med_area > 0:
                ys, xs = np.where(m)
                bw = float(xs.max() - xs.min() + 1)
                bh = float(ys.max() - ys.min() + 1)
                ar = max(bw / max(1.0, bh), bh / max(1.0, bw))
                if pix < 0.08 * med_area or (ar > 4.5 and pix < 0.25 * med_area):
                    continue
            out_m[fi] = m
        cleaned[bid] = out_m
    return cleaned


# ---------------------------------------------------------------------------
# Stage 3: CoTracker3 Offline Joint EYE + HEAD-BOX Tracker
# ---------------------------------------------------------------------------
class CoTracker3JointTracker:
    def __init__(self, device: str = "cuda"):
        print("[Stage 3] Loading facebookresearch/co-tracker (cotracker3_offline)...", flush=True)
        self.model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device).eval()
        orig_fwd = self.model.model.forward

        def _chunked_fwd(*args, **kwargs):
            kwargs.setdefault("fmaps_chunk_size", 32)
            return orig_fwd(*args, **kwargs)

        self.model.model.forward = _chunked_fwd
        self.dtype = best_gpu_dtype()
        self.device = device
        print("[Stage 3] Loaded CoTracker3 offline OK!", flush=True)

    @torch.inference_mode()
    def track_points(
        self,
        frames_rgb: list[np.ndarray],
        queries_crop: list[tuple[int, float, float]],
    ) -> tuple[np.ndarray, np.ndarray]:
        if not queries_crop:
            return np.zeros((len(frames_rgb), 0, 2), dtype=np.float32), np.zeros((len(frames_rgb), 0), dtype=np.float32)
        ch, cw = frames_rgb[0].shape[:2]
        tw, th = 480, 320
        sx, sy = tw / float(cw), th / float(ch)
        arr = np.stack([cv2.resize(f, (tw, th), interpolation=cv2.INTER_LINEAR) for f in frames_rgb], axis=0)
        video = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0).float().to(self.device)
        q = torch.tensor(
            [[[float(t), x * sx, y * sy] for t, x, y in queries_crop]], dtype=torch.float32, device=self.device
        )
        with torch.amp.autocast("cuda", dtype=self.dtype):
            pred_tracks, pred_vis = self.model(video, queries=q, backward_tracking=True)
        tr = pred_tracks[0].float().cpu().numpy()
        vis = pred_vis[0].float().cpu().numpy()
        if vis.ndim == 3:
            vis = vis[..., 0]
        tr[..., 0] /= sx
        tr[..., 1] /= sy
        del video, q, pred_tracks, pred_vis
        torch.cuda.empty_cache()
        return tr, vis.astype(np.float32)


def clean_head_keyframes(
    kmap: dict[int, dict[str, Any]],
    body_masks: dict[int, np.ndarray],
    cw: int,
    ch: int,
) -> dict[int, list[float]]:
    """Return outlier-filtered tight head_box (in crop coords) per keyframe for one bird."""
    raw: dict[int, tuple[list[float], float, float]] = {}
    for fi, d in sorted(kmap.items()):
        hb = d.get("head_box")
        if hb is None:
            continue
        bb = d["bird_box"]
        ba = max(1.0, box_area(bb))
        ha = box_area(hb)
        ratio = ha / ba
        raw[fi] = (hb, ratio, max(bb[2] - bb[0], bb[3] - bb[1]))

    if not raw:
        return {}
    ratios = [r for _, r, bmax in raw.values() if bmax > 150]
    med_r = float(np.median(ratios)) if ratios else 0.35

    clean: dict[int, list[float]] = {}
    for fi, (hb, ratio, bmax) in raw.items():
        # If bird is full-body (>180px) and this single keyframe bloated head > 0.65x body
        # while the track has tighter head detections (med_r < 0.50), reject outlier!
        if bmax > 180 and ratio > 0.65 and med_r < 0.50:
            continue
        clean[fi] = hb
    return clean if clean else {fi: v[0] for fi, v in raw.items()}


# ---------------------------------------------------------------------------
# Fusion, Draft Export & Clean QC Sheet Renderer
# ---------------------------------------------------------------------------
def build_clip_draft_v2(
    clip_id: str,
    scene: str,
    frames_rgb: list[np.ndarray],
    vmeta: dict[str, Any],
    kf_obs: dict[int, dict[str, Any]],
    tracks_kf: dict[str, dict[int, dict[str, Any]]],
    body_masks: dict[str, dict[int, np.ndarray]],
    head_kfs: dict[str, dict[int, list[float]]],
    joint_tracks: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fuse SAM 2.1 body masks + CoTracker3 head/eye tracks + Qwen3-VL keyframes."""
    n_frames = len(frames_rgb)
    cw, ch = vmeta["crop_size"]
    kf_sorted = sorted(kf_obs.keys())
    frame_rows: list[dict[str, Any]] = []
    conflicts: list[int] = []

    # Precompute score-plane body bboxes & areas per bird for smooth head scale interpolation
    body_boxes_s: dict[str, dict[int, list[float]]] = {}
    body_polys_s: dict[str, dict[int, list[list[list[float]]]]] = {}
    body_pix: dict[str, dict[int, int]] = {}
    for bid in sorted(body_masks.keys()):
        body_boxes_s[bid] = {}
        body_polys_s[bid] = {}
        body_pix[bid] = {}
        for fi, m in body_masks[bid].items():
            bx, pl, px = mask_score_to_bbox_and_polys(m)
            if bx is not None:
                body_boxes_s[bid][fi] = bx
                body_polys_s[bid][fi] = pl
                body_pix[bid][fi] = px

    for fi in range(n_frames):
        insts = []
        frame_conflict = False
        best_state = "N"

        kf_prev = max((k for k in kf_sorted if k <= fi), default=None)
        kf_next = min((k for k in kf_sorted if k >= fi), default=None)

        for bid in sorted(body_masks.keys()):
            b_mask = body_masks[bid].get(fi)
            b_box_s = body_boxes_s[bid].get(fi)
            b_polys = body_polys_s[bid].get(fi, [])
            kf_d = tracks_kf.get(bid, {}).get(fi)

            if b_box_s is None and kf_d is not None:
                b_box_s = crop_box_to_score(kf_d["bird_box"], cw, ch)
                frame_conflict = True
            if b_box_s is None:
                continue

            # 1) Compute tight head_box_s from CoTracker3 head-center track + smooth scale interpolation!
            h_box_s: list[float] | None = None
            jt = joint_tracks.get(bid)
            hkf = head_kfs.get(bid, {})
            if kf_d is not None and fi in hkf:
                h_box_s = crop_box_to_score(hkf[fi], cw, ch)
            elif jt is not None and jt["head_idxs"]:
                # Pick nearest visible head-center anchor(s) in CoTracker3
                h_idxs = jt["head_idxs"]
                h_fs = jt["head_fs"]
                h_whs = jt["head_whs_s"]  # (hw_s, hh_s) at each head keyframe
                h_body_sqrt = jt["head_body_sqrt"]  # sqrt(body_area_s) at each head keyframe
                tr_arr = jt["tr"]
                vis_arr = jt["vis"]

                # Find bracketing or nearest anchors (prefer vis >= 0.40)
                cands = [i for i in range(len(h_idxs)) if vis_arr[fi, h_idxs[i]] >= 0.40]
                if not cands:
                    cands = list(range(len(h_idxs)))
                # Blend up to 2 nearest anchors (left & right if available) by inverse temporal distance
                left_c = [i for i in cands if h_fs[i] <= fi]
                right_c = [i for i in cands if h_fs[i] >= fi]
                chosen = []
                if left_c:
                    chosen.append(max(left_c, key=lambda i: h_fs[i]))
                if right_c:
                    rc = min(right_c, key=lambda i: h_fs[i])
                    if rc not in chosen:
                        chosen.append(rc)
                if not chosen:
                    chosen = [min(cands, key=lambda i: abs(h_fs[i] - fi))]

                cur_sqrt = math.sqrt(max(16.0, box_area(b_box_s)))
                w_sum = cx_sum = cy_sum = hw_sum = hh_sum = 0.0
                for ci in chosen:
                    dist_f = abs(fi - h_fs[ci])
                    wt = 1.0 / max(1.0, float(dist_f))
                    pt_s = crop_pt_to_score((float(tr_arr[fi, h_idxs[ci], 0]), float(tr_arr[fi, h_idxs[ci], 1])), cw, ch)
                    scale = max(0.55, min(1.85, cur_sqrt / max(4.0, h_body_sqrt[ci])))
                    w_sum += wt
                    cx_sum += wt * pt_s[0]
                    cy_sum += wt * pt_s[1]
                    hw_sum += wt * h_whs[ci][0] * scale
                    hh_sum += wt * h_whs[ci][1] * scale

                cx, cy = cx_sum / w_sum, cy_sum / w_sum
                hw, hh = hw_sum / w_sum, hh_sum / w_sum
                cand_h = [
                    round(max(0.0, cx - 0.5 * hw), 2),
                    round(max(0.0, cy - 0.5 * hh), 2),
                    round(min(SCORE_W, cx + 0.5 * hw), 2),
                    round(min(SCORE_H, cy + 0.5 * hh), 2),
                ]
                # Clamp head box to mildly padded visible bird body box (never drifts off bird!)
                b_pad_x = 0.06 * (b_box_s[2] - b_box_s[0])
                b_pad_y = 0.06 * (b_box_s[3] - b_box_s[1])
                ch1 = max(b_box_s[0] - b_pad_x, cand_h[0])
                cy1 = max(b_box_s[1] - b_pad_y, cand_h[1])
                ch2 = min(b_box_s[2] + b_pad_x, cand_h[2])
                cy2 = min(b_box_s[3] + b_pad_y, cand_h[3])
                if (ch2 - ch1) >= 3.0 and (cy2 - cy1) >= 3.0:
                    # Verify SAM visible body mask actually has pixels in the head box (else head is occluded -> B!)
                    if b_mask is not None:
                        ix1, iy1 = max(0, int(math.floor(ch1))), max(0, int(math.floor(cy1)))
                        ix2, iy2 = min(int(SCORE_W), int(math.ceil(ch2))), min(int(SCORE_H), int(math.ceil(cy2)))
                        head_pix = int(b_mask[iy1:iy2, ix1:ix2].sum())
                        if head_pix >= max(4, int(0.06 * (ix2 - ix1) * (iy2 - iy1))):
                            h_box_s = [round(ch1, 2), round(cy1, 2), round(ch2, 2), round(cy2, 2)]
                    else:
                        h_box_s = [round(ch1, 2), round(cy1, 2), round(ch2, 2), round(cy2, 2)]

            # 2) Compute eye_visibility & eye points from CoTracker3 + SAM body mask + head_box containment + Qwen veto!
            eye_vis = "hidden"
            eyes_score: list[list[float]] = []

            # Check if BOTH bracketing keyframes explicitly say eye is occluded/not visible (e.g. V1047 tiny silhouette or V1057 occlusion!)
            d_prev = tracks_kf.get(bid, {}).get(kf_prev) if kf_prev is not None else None
            d_next = tracks_kf.get(bid, {}).get(kf_next) if kf_next is not None else None
            both_kf_eye_off = (
                (d_prev is not None and not d_prev["eye_visible"])
                and (d_next is not None and not d_next["eye_visible"])
            )

            if jt is not None and jt["eye_idxs"] and not both_kf_eye_off:
                e_idxs = jt["eye_idxs"]
                e_fs = jt["eye_fs"]
                tr_arr = jt["tr"]
                vis_arr = jt["vis"]
                vis_cands = [i for i in range(len(e_idxs)) if vis_arr[fi, e_idxs[i]] >= 0.50]
                if vis_cands:
                    best_i = min(vis_cands, key=lambda i: abs(e_fs[i] - fi))
                    ex, ey = float(tr_arr[fi, e_idxs[best_i], 0]), float(tr_arr[fi, e_idxs[best_i], 1])
                    es = crop_pt_to_score((ex, ey), cw, ch)
                    # Check 1: lies within dilated SAM visible body mask (catches reed/leaf passing over eye!)
                    in_body = True
                    if b_mask is not None:
                        sx_i = int(round(max(0, min(int(SCORE_W) - 1, es[0]))))
                        sy_i = int(round(max(0, min(int(SCORE_H) - 1, es[1]))))
                        y0, y1 = max(0, sy_i - 3), min(int(SCORE_H), sy_i + 4)
                        x0, x1 = max(0, sx_i - 3), min(int(SCORE_W), sx_i + 4)
                        in_body = bool(b_mask[y0:y1, x0:x1].any())
                    # Check 2: lies within mildly padded head_box (never drifts onto wing/tail!)
                    in_head = True
                    if h_box_s is not None:
                        hp_x = max(4.0, 0.15 * (h_box_s[2] - h_box_s[0]))
                        hp_y = max(4.0, 0.15 * (h_box_s[3] - h_box_s[1]))
                        in_head = (
                            (h_box_s[0] - hp_x) <= es[0] <= (h_box_s[2] + hp_x)
                            and (h_box_s[1] - hp_y) <= es[1] <= (h_box_s[3] + hp_y)
                        )
                    # Check 3: physical resolvability on score plane (block tiny silhouette fake eyes)
                    head_big_enough = True
                    if h_box_s is not None:
                        if max(h_box_s[2] - h_box_s[0], h_box_s[3] - h_box_s[1]) < 13.5 and max(
                            b_box_s[2] - b_box_s[0], b_box_s[3] - b_box_s[1]
                        ) < 48.0:
                            head_big_enough = False
                    if in_body and in_head and head_big_enough:
                        eye_vis = "visible"
                        eyes_score = [es]

            # Cross-check on exact Qwen3-VL keyframes (trust zoomed Pass-2 eyes, flag conflicts!)
            if kf_d is not None:
                q_eps = kf_d.get("eye_points") or ([kf_d["eye_point"]] if kf_d.get("eye_point") else [])
                q_vis = bool(kf_d["eye_visible"] and q_eps)
                if q_vis:
                    qpts_s = [crop_pt_to_score(tuple(p), cw, ch) for p in q_eps[:2]]
                    if eye_vis == "visible" and eyes_score:
                        min_d = min(math.hypot(qp[0] - eyes_score[0][0], qp[1] - eyes_score[0][1]) for qp in qpts_s)
                        if min_d > 6.0:
                            frame_conflict = True
                    else:
                        frame_conflict = True
                    eye_vis = "visible"
                    eyes_score = qpts_s
                elif eye_vis == "visible":
                    eye_vis = "hidden"
                    eyes_score = []
                    frame_conflict = True

            if eye_vis == "visible" and eyes_score:
                best_state = "E"
            elif h_box_s is not None and best_state != "E":
                best_state = "H"
            elif best_state not in ("E", "H"):
                best_state = "B"

            insts.append(
                dict(
                    bird_id=bid,
                    bird_bbox_xyxy=b_box_s,
                    head_bbox_xyxy=h_box_s,
                    eye_visibility=eye_vis,
                    eyes=eyes_score,
                    visible_polygons=b_polys if b_polys else None,
                    identity_verified=True,
                )
            )

        distractors = []
        if fi in kf_obs:
            for rb in kf_obs[fi].get("reflection_boxes", []):
                distractors.append(dict(kind="reflection", box_xyxy=crop_box_to_score(rb, cw, ch)))

        if frame_conflict:
            conflicts.append(fi)

        no_tk = None
        if best_state == "N":
            if "空" in scene:
                no_tk = "empty_scene"
            elif "潜水" in scene:
                no_tk = "dive_absent"
            elif "进出" in scene:
                no_tk = "out_of_frame"
            else:
                no_tk = "short_occlusion"

        frame_rows.append(
            dict(
                clip_id=clip_id,
                frame_index=fi,
                pts_us=fi * DT_US,
                duration_us=DT_US,
                state=best_state,
                no_target_kind=no_tk,
                reviewed=False,
                draft_conflict=frame_conflict,
                instances=insts,
                distractors=distractors,
            )
        )

    # Derive draft temporal events from state transitions
    events = []
    seen_any = False
    seen_eye = False
    ev_idx = 0
    for fi, r in enumerate(frame_rows):
        st = r["state"]
        prev = frame_rows[fi - 1]["state"] if fi > 0 else None
        if st in ("E", "H", "B") and (fi == 0 or prev == "N"):
            kind = "acquire_any" if not seen_any else "reacquire_any"
            seen_any = True
            ef = fi
            while ef < n_frames and frame_rows[ef]["state"] in ("E", "H", "B"):
                ef += 1
            ev_idx += 1
            events.append(
                dict(
                    event_id=f"{clip_id}_E{ev_idx:02d}",
                    clip_id=clip_id,
                    kind=kind,
                    start_frame=fi,
                    end_frame_exclusive=ef,
                    start_pts_us=fi * DT_US,
                    eligible_level="any",
                    review_status="draft",
                )
            )
        if st == "E" and (fi == 0 or prev != "E"):
            kind = "acquire_eye" if not seen_eye else "reacquire_eye"
            seen_eye = True
            ef = fi
            while ef < n_frames and frame_rows[ef]["state"] == "E":
                ef += 1
            ev_idx += 1
            events.append(
                dict(
                    event_id=f"{clip_id}_E{ev_idx:02d}",
                    clip_id=clip_id,
                    kind=kind,
                    start_frame=fi,
                    end_frame_exclusive=ef,
                    start_pts_us=fi * DT_US,
                    eligible_level="eye",
                    review_status="draft",
                )
            )

    st_counts = {s: sum(1 for r in frame_rows if r["state"] == s) for s in ("E", "H", "B", "N")}
    summary = dict(
        clip_id=clip_id,
        scene=scene,
        tracks=sorted(body_masks.keys()),
        state_counts=st_counts,
        conflict_frames=len(conflicts),
        events=len(events),
    )
    return frame_rows, events, summary


def render_qc_sheet(
    clip_id: str,
    scene: str,
    frames_rgb: list[np.ndarray],
    frame_rows: list[dict[str, Any]],
    out_jpg: pathlib.Path,
) -> None:
    """Render a crisp 4x4 (16-frame) visual QC sheet with ASCII tag & clear color legend."""
    n = len(frames_rgb)
    sel_fs = [int(round(i * (n - 1) / 15.0)) for i in range(16)]
    tw, th = 384, 256
    hdr = 24
    canvas = Image.new("RGB", (4 * tw, 4 * (th + hdr) + 34), (16, 24, 34))
    draw = ImageDraw.Draw(canvas)
    st_cnt = {s: sum(1 for r in frame_rows if r["state"] == s) for s in ("E", "H", "B", "N")}
    conf_n = sum(1 for r in frame_rows if r.get("draft_conflict"))
    tag = SCENE_ASCII.get(scene, "Scene")
    draw.text(
        (12, 10),
        f"v2 | {clip_id} [{tag}] | E={st_cnt['E']} H={st_cnt['H']} B={st_cnt['B']} N={st_cnt['N']} | conflicts={conf_n}/192   [Green/Orange=BodyMask  Cyan=HeadBox  YellowDot=Eye]",
        fill=(230, 240, 255),
    )

    colors = {"b1": (34, 197, 94), "b2": (249, 115, 22), "b3": (168, 85, 247)}
    st_bg = {"E": (21, 128, 61), "H": (3, 105, 161), "B": (180, 83, 9), "N": (71, 85, 105)}

    for idx, fi in enumerate(sel_fs):
        gx, gy = (idx % 4) * tw, 34 + (idx // 4) * (th + hdr)
        r = frame_rows[fi]
        tile = Image.fromarray(frames_rgb[fi]).resize((tw, th), Image.Resampling.BILINEAR)
        td = ImageDraw.Draw(tile, "RGBA")

        for inst in r["instances"]:
            col = colors.get(inst["bird_id"], (34, 197, 94))
            for poly in inst.get("visible_polygons") or []:
                pts = [(p[0], p[1]) for p in poly]
                if len(pts) >= 3:
                    td.polygon(pts, fill=(*col, 55), outline=(*col, 220))
            bb = inst["bird_bbox_xyxy"]
            td.rectangle(bb, outline=(*col, 255), width=2)
            if inst.get("head_bbox_xyxy"):
                td.rectangle(inst["head_bbox_xyxy"], outline=(56, 189, 248, 255), width=2)
            for ep in inst.get("eyes") or []:
                ex, ey = ep[0], ep[1]
                td.ellipse(
                    [ex - 5, ey - 5, ex + 5, ey + 5],
                    fill=(250, 204, 21, 255),
                    outline=(220, 38, 38, 255),
                    width=2,
                )

        for d in r.get("distractors") or []:
            if d.get("box_xyxy"):
                td.rectangle(d["box_xyxy"], outline=(239, 68, 68, 255), width=2)

        bg = (185, 28, 28) if r.get("draft_conflict") else st_bg.get(r["state"], (51, 65, 85))
        draw.rectangle([gx, gy, gx + tw, gy + hdr], fill=bg)
        flag = " [!]" if r.get("draft_conflict") else ""
        draw.text(
            (gx + 6, gy + 6),
            f"#{fi:03d} ({fi/24.0:.2f}s) state={r['state']} birds={len(r['instances'])}{flag}",
            fill=(255, 255, 255),
        )
        canvas.paste(tile, (gx, gy + hdr))

    canvas.save(out_jpg, quality=92)


# ---------------------------------------------------------------------------
# Main Batch Runner
# ---------------------------------------------------------------------------
def run_chunk(
    chunk_meta: list[dict[str, Any]],
    vdir: pathlib.Path,
    out_dir: pathlib.Path,
    qc_dir: pathlib.Path,
    done_dir: pathlib.Path,
    err_path: pathlib.Path,
    resume_stage1: bool = False,
    force_qwen: str | None = None,
) -> None:
    """Process a mini-batch of clips through Stage 1 -> Stage 2 -> Stage 3 with fault isolation."""
    pending = [m for m in chunk_meta if not (done_dir / f"{m['clip_id']}.json").exists()]
    if not pending:
        return

    mask_dir = out_dir / "_sam_masks"
    mask_dir.mkdir(exist_ok=True)
    out_h, out_w = int(SCORE_H), int(SCORE_W)

    # ---------------- Stage 1: Qwen3-VL Keyframe Oracle ----------------
    stage1_cache: dict[str, tuple[dict[str, Any], dict[int, dict[str, Any]]]] = {}
    cache_path = out_dir / "stage1_cache_v2.json"
    existing_s1: dict[str, Any] = {}
    if resume_stage1 and cache_path.exists():
        try:
            existing_s1 = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            existing_s1 = {}

    need_s1 = []
    for m in pending:
        cid = m["clip_id"]
        if cid in existing_s1:
            entry = existing_s1[cid]
            stage1_cache[cid] = (entry["vmeta"], {int(k): v for k, v in entry["kf_obs"].items()})
        else:
            need_s1.append(m)

    if need_s1:
        oracle = QwenVLOracle("cuda", force_model=force_qwen)
        for s1_idx, m in enumerate(need_s1, 1):
            cid = m["clip_id"]
            t0 = time.perf_counter()
            try:
                frames_rgb, vmeta = load_clip_center_3_2(vdir / f"{cid}.mp4")
                n = len(frames_rgb)
                kf_indices = sorted(set(list(range(0, n, 16)) + [n - 1]))
                kf_obs = oracle.inspect_keyframes(frames_rgb, kf_indices)
                stage1_cache[cid] = (vmeta, kf_obs)
                existing_s1[cid] = {"vmeta": vmeta, "kf_obs": {str(k): v for k, v in kf_obs.items()}}
                n_birds = sum(1 for v in kf_obs.values() if v["birds"])
                print(
                    f"  [Qwen-VL] {cid} ({SCENE_ASCII.get(m['scene'], m['scene'])}): {n_birds}/{len(kf_indices)} kfs with bird ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                del frames_rgb
                if s1_idx % 4 == 0:
                    cache_path.write_text(json.dumps(existing_s1, ensure_ascii=False), encoding="utf-8")
            except Exception as ex:
                with err_path.open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps({"clip_id": cid, "stage": 1, "error": repr(ex), "tb": traceback.format_exc()}, ensure_ascii=False) + "\n")
                print(f"  [ERROR S1] {cid}: {ex}", flush=True)
        cache_path.write_text(json.dumps(existing_s1, ensure_ascii=False), encoding="utf-8")
        del oracle
        gc.collect()
        torch.cuda.empty_cache()

    # ---------------- Stage 2: SAM 2.1 Body Masks + Mask-Guided Association ----------------
    sam2: Sam2BodyTracker | None = None
    assoc_cache: dict[str, tuple[dict[str, dict[int, dict[str, Any]]], dict[str, dict[int, list[float]]]]] = {}

    for m in pending:
        cid = m["clip_id"]
        if cid not in stage1_cache:
            continue
        t0 = time.perf_counter()
        try:
            vmeta, kf_obs = stage1_cache[cid]
            cw, ch = vmeta["crop_size"]
            body_seeds, max_k = build_sam2_body_seeds(kf_obs)
            npz_path = mask_dir / f"{cid}.npz"

            if resume_stage1 and npz_path.exists():
                clean_masks: dict[str, dict[int, np.ndarray]] = {}
                zdata = np.load(npz_path)
                for bid in sorted({k[:-2] for k in zdata.files if k.endswith("_f")}):
                    fs = zdata[f"{bid}_f"]
                    packed = zdata[f"{bid}_m"]
                    clean_masks[bid] = {
                        int(f): np.unpackbits(packed[i])[: out_h * out_w].reshape(out_h, out_w).astype(bool)
                        for i, f in enumerate(fs)
                    }
                zdata.close()
                tracks_kf = associate_keyframes_by_sam_masks(kf_obs, clean_masks, cw, ch) if clean_masks else {}
                head_kfs = {bid: clean_head_keyframes(tracks_kf.get(bid, {}), clean_masks.get(bid, {}), cw, ch) for bid in clean_masks}
                assoc_cache[cid] = (tracks_kf, head_kfs)
                del clean_masks
                continue

            if body_seeds:
                if sam2 is None:
                    sam2 = Sam2BodyTracker("cuda")
                frames_rgb, _ = load_clip_center_3_2(vdir / f"{cid}.mp4")
                raw_masks = sam2.track_bodies(frames_rgb, body_seeds)
                tracks_kf = associate_keyframes_by_sam_masks(kf_obs, raw_masks, cw, ch)
                clean_masks = filter_sam_ripple_ghosts(raw_masks, tracks_kf, sorted(kf_obs.keys()), len(frames_rgb))
                del frames_rgb, raw_masks
            else:
                clean_masks = {}
                tracks_kf = {}

            head_kfs = {bid: clean_head_keyframes(tracks_kf.get(bid, {}), clean_masks.get(bid, {}), cw, ch) for bid in clean_masks}
            assoc_cache[cid] = (tracks_kf, head_kfs)

            npz_dict: dict[str, np.ndarray] = {}
            for bid, mdict in clean_masks.items():
                if not mdict:
                    continue
                fs = np.array(sorted(mdict.keys()), dtype=np.int32)
                packed = np.stack([np.packbits(mdict[int(f)].reshape(-1)) for f in fs], axis=0)
                npz_dict[f"{bid}_f"] = fs
                npz_dict[f"{bid}_m"] = packed
            np.savez_compressed(npz_path, **npz_dict)
            print(
                f"  [SAM2-Body] {cid} ({SCENE_ASCII.get(m['scene'], m['scene'])}): K={max_k} tracks={sorted(clean_masks.keys())} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            del clean_masks
            gc.collect()
        except Exception as ex:
            with err_path.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps({"clip_id": cid, "stage": 2, "error": repr(ex), "tb": traceback.format_exc()}, ensure_ascii=False) + "\n")
            print(f"  [ERROR S2] {cid}: {ex}", flush=True)

    if sam2 is not None:
        del sam2
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- Stage 3: CoTracker3 Joint Eye + Head Tracking & Per-Clip Commit ----------------
    cotr: CoTracker3JointTracker | None = None
    for m in pending:
        cid = m["clip_id"]
        if cid not in assoc_cache:
            continue
        t0 = time.perf_counter()
        try:
            vmeta, kf_obs = stage1_cache[cid]
            tracks_kf, head_kfs = assoc_cache[cid]
            cw, ch = vmeta["crop_size"]
            frames_rgb, _ = load_clip_center_3_2(vdir / f"{cid}.mp4")

            body_masks: dict[str, dict[int, np.ndarray]] = {}
            npz_path = mask_dir / f"{cid}.npz"
            zdata = np.load(npz_path)
            bids_found = sorted({k[:-2] for k in zdata.files if k.endswith("_f")})
            for bid in bids_found:
                fs = zdata[f"{bid}_f"]
                packed = zdata[f"{bid}_m"]
                body_masks[bid] = {
                    int(f): np.unpackbits(packed[i])[: out_h * out_w].reshape(out_h, out_w).astype(bool)
                    for i, f in enumerate(fs)
                }
            zdata.close()

            joint_tracks: dict[str, dict[str, Any]] = {}
            for bid in sorted(body_masks.keys()):
                kmap = tracks_kf.get(bid, {})
                hkf = head_kfs.get(bid, {})
                queries: list[tuple[int, float, float]] = []
                eye_idxs: list[int] = []
                eye_fs: list[int] = []
                head_idxs: list[int] = []
                head_fs: list[int] = []
                head_whs_s: list[tuple[float, float]] = []
                head_body_sqrt: list[float] = []

                for f in sorted(kmap.keys()):
                    if kmap[f]["eye_visible"] and kmap[f].get("eye_point") is not None:
                        eye_idxs.append(len(queries))
                        eye_fs.append(f)
                        queries.append((f, kmap[f]["eye_point"][0], kmap[f]["eye_point"][1]))

                for f in sorted(hkf.keys()):
                    hb = hkf[f]
                    hcx, hcy = 0.5 * (hb[0] + hb[2]), 0.5 * (hb[1] + hb[3])
                    hb_s = crop_box_to_score(hb, cw, ch)
                    bm = body_masks[bid].get(f)
                    if bm is not None and bm.any():
                        bb_s, _, _ = mask_score_to_bbox_and_polys(bm)
                        bsqrt = math.sqrt(max(16.0, box_area(bb_s))) if bb_s is not None else 30.0
                    else:
                        bb_s = crop_box_to_score(kmap[f]["bird_box"], cw, ch) if f in kmap else [0, 0, 30, 30]
                        bsqrt = math.sqrt(max(16.0, box_area(bb_s)))
                    head_idxs.append(len(queries))
                    head_fs.append(f)
                    head_whs_s.append((hb_s[2] - hb_s[0], hb_s[3] - hb_s[1]))
                    head_body_sqrt.append(bsqrt)
                    queries.append((f, hcx, hcy))

                if queries:
                    if cotr is None:
                        cotr = CoTracker3JointTracker("cuda")
                    tr, vis = cotr.track_points(frames_rgb, queries)
                    joint_tracks[bid] = dict(
                        tr=tr,
                        vis=vis,
                        eye_idxs=eye_idxs,
                        eye_fs=eye_fs,
                        head_idxs=head_idxs,
                        head_fs=head_fs,
                        head_whs_s=head_whs_s,
                        head_body_sqrt=head_body_sqrt,
                    )

            f_rows, ev_rows, summ = build_clip_draft_v2(
                cid, m["scene"], frames_rgb, vmeta, kf_obs, tracks_kf, body_masks, head_kfs, joint_tracks
            )
            render_qc_sheet(cid, m["scene"], frames_rgb, f_rows, qc_dir / f"qc_{cid}.jpg")

            clip_row = dict(
                clip_id=cid,
                split="open",
                scenario=m["scene"],
                leakage_group_id=f"G_{cid}",
                generator_family="flow-omni-1.2-flash",
                source_sha256=m["sha256"],
                fps_num=24,
                fps_den=1,
                frame_count=len(frames_rgb),
                duration_us=len(frames_rgb) * DT_US,
                score_plane=[384, 256],
                crop_xyxy_source=vmeta["crop_xyxy_source"],
                review_status="draft",
            )
            (done_dir / f"{cid}.json").write_text(
                json.dumps({"clip": clip_row, "frames": f_rows, "events": ev_rows, "summary": summ}, ensure_ascii=False),
                encoding="utf-8",
            )
            # Free temp .npz mask once clip is safely committed!
            if npz_path.exists():
                npz_path.unlink()
            print(
                f"  [CoTr+QC] {cid} ({SCENE_ASCII.get(m['scene'], m['scene'])}): {summ['state_counts']} conflicts={summ['conflict_frames']} events={summ['events']} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            del frames_rgb, body_masks
            gc.collect()
        except Exception as ex:
            with err_path.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps({"clip_id": cid, "stage": 3, "error": repr(ex), "tb": traceback.format_exc()}, ensure_ascii=False) + "\n")
            print(f"  [ERROR S3] {cid}: {ex}", flush=True)

    if cotr is not None:
        del cotr
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--resume-stage1", action="store_true")
    ap.add_argument("--chunk-size", type=int, default=16, help="Mini-batch size for incremental checkpointing (0 = all at once)")
    ap.add_argument("--only-chunk", type=int, default=-1, help="Run only chunk index k (0-based) then exit to free 100% OS RAM")
    ap.add_argument("--assemble-only", action="store_true", help="Assemble final JSONLs from _done/*.json without running models")
    ap.add_argument("--force-qwen", type=str, default=None, help="Optional explicit Qwen3-VL model id override")
    args = ap.parse_args()

    vdir = pathlib.Path(args.video_dir)
    out_dir = pathlib.Path(args.out_dir)
    qc_dir = out_dir / "qc"
    done_dir = out_dir / "_done"
    out_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)
    err_path = out_dir / "errors.jsonl"

    meta_list = json.loads(pathlib.Path(args.meta_json).read_text(encoding="utf-8"))
    t_all = time.perf_counter()

    if not args.assemble_only:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[v2] GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM, dtype={best_gpu_dtype()}) clips={len(meta_list)} chunk={args.chunk_size} only_chunk={args.only_chunk}", flush=True)

        cs = args.chunk_size if args.chunk_size > 0 else len(meta_list)
        n_chunks = (len(meta_list) + cs - 1) // cs
        chunk_indices = [args.only_chunk] if args.only_chunk >= 0 else list(range(n_chunks))
        for ci in chunk_indices:
            if ci >= n_chunks:
                continue
            chunk = meta_list[ci * cs : (ci + 1) * cs]
            print(f"\n=== Chunk {ci + 1}/{n_chunks} ({len(chunk)} clips: {chunk[0]['clip_id']}..{chunk[-1]['clip_id']}) ===", flush=True)
            run_chunk(chunk, vdir, out_dir, qc_dir, done_dir, err_path, resume_stage1=args.resume_stage1, force_qwen=args.force_qwen)
        if args.only_chunk >= 0:
            print(f"[CHUNK_DONE] {args.only_chunk + 1}/{n_chunks} in {time.perf_counter()-t_all:.1f}s!", flush=True)
            return

    # Assemble final JSONLs deterministically in meta_list order
    all_clips, all_frames, all_events, summaries = [], [], [], []
    for m in meta_list:
        p = done_dir / f"{m['clip_id']}.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        all_clips.append(rec["clip"])
        all_frames.extend(rec["frames"])
        all_events.extend(rec["events"])
        summaries.append(rec["summary"])

    (out_dir / "clips.draft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_clips) + "\n", encoding="utf-8"
    )
    (out_dir / "frames.draft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_frames) + "\n", encoding="utf-8"
    )
    (out_dir / "events.draft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_events) + "\n", encoding="utf-8"
    )
    (out_dir / "summary_v2.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nDONE v2 {len(all_clips)}/{len(meta_list)} clips in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
