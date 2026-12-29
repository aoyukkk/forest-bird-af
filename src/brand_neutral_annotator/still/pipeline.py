#!/usr/bin/env python3
"""Brand-Neutral Tri-Model Static Image Auto-Annotation Pipeline.

Zero camera-vendor weights or framing priors. Designed for telephoto forest/water
bird photography including tiny, distant, partially occluded, backlit, softly
defocused, or motion-blurred birds alongside hard empty-bokeh decoys:

  Stage 1A      : Qwen/Qwen3-VL-32B-Instruct (or 8B on <=24 GB GPUs) full-frame
                  detection at 1536px long edge.
  Stage 1A-Tile : Blind 2x2 overlapping tile scan (58%x58% -> 1024px) triggered
                  whenever Stage 1A detects 0 birds, boosting tiny-bird recall.
  Stage 1B      : 1.65x full-bird context crop verification (`is_real_bird`
                  anti-decoy gate + tight full-bird box + `head_visible` occlusion
                  gate + tight non-bloated `head_box` + `blur_state`).
  Stage 1C      : Dedicated 384x384 head zoom strictly for unobstructed eye pupil
                  localization (skipped if `head_visible=false`).
  Stage 2       : facebook/sam2.1-hiera-large pixel-exact bird body masks
                  (bitpacked 384x256 .npz + flood-guarded bbox + contour polygons).
  Stage 3       : allenai/Molmo3-8B independent native-attention sub-pixel eye
                  cross-check on 384x384 head zooms.

All stages write resumable JSONL checkpoints and remain blind to split/category
metadata during inference. Coordinates are exported on the canonical 384x256
evaluation plane.
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import re
import time
from typing import Any

SCORE_W = 384.0
SCORE_H = 256.0
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

FULL_PROMPT = """Inspect this telephoto wildlife photograph VERY carefully.
There may be ZERO birds (empty forest/water/reeds/pebbles with dead leaves, oak galls, pinecones, tree knots, floating sticks, or driftwood) OR ONE (occasionally more) real bird perched, partially hidden behind foliage/twigs, or flying.
Identify ONLY real, live birds. STRICTLY IGNORE curled dead leaves, hanging oak galls/nuts, pinecones, mossy tree knots/stubs, stones, floating driftwood/sticks, water ripples, reflections, or shadows.
Return COMPACT SINGLE-LINE JSON ONLY (no markdown, no explanation):
{"birds":[{"bird_box":[x1,y1,x2,y2],"head_box":[x1,y1,x2,y2]}]}
Rules:
- Coordinates are integers in [0, 1000] relative to image width and height.
- bird_box must tightly enclose the ENTIRE visible bird from bill tip to tail tip and wingtips.
- head_box must tightly enclose ONLY the bird's skull/head and bill — STRICTLY EXCLUDE chest, breast, shoulders, wings, belly, and tail. If the bird's head is completely hidden behind leaves/trunk/branch, set head_box to null!
- Even if a real bird is small, distant, partially occluded by foliage, backlit, softly defocused, or motion-blurred, report it!
- If NO real bird is visible anywhere, return {"birds":[]}.
"""

TILE_PROMPT = """This is a zoomed-in quadrant of a telephoto wildlife photograph.
Search carefully for any VERY SMALL, distant, partially occluded, backlit, softly out-of-focus, or motion-blurred real bird perched or flying among twigs, foliage, reeds, or over water.
Be STRICT against decoys: ignore curled brown dead leaves, oak galls, pinecones, mossy tree knots/stubs, berries, stones, floating sticks/driftwood, ripples, and reflections. Report an object ONLY if it unmistakably has real bird anatomy (head/bill/body/feathers/tail or wings).
Return COMPACT SINGLE-LINE JSON ONLY (no markdown, no explanation):
{"birds":[{"bird_box":[x1,y1,x2,y2],"head_box":[x1,y1,x2,y2]}]}
Rules:
- Coordinates are integers in [0, 1000] relative to THIS tile image.
- If the bird's head is completely hidden behind foliage/trunk, set head_box to null.
- If NO real bird is visible in this tile, return {"birds":[]}.
"""

VERIFY_REFINE_PROMPT = """This zoomed crop centers on a candidate bird from a telephoto wildlife photograph.
First verify whether this is truly a REAL LIVE BIRD (not a curled dead leaf, oak gall, pinecone, mossy tree stub/knot, stone, driftwood, stick, shadow, or reflection).
If it IS a real bird, refine BOTH the tight full-bird box and whether the head is actually visible.
Return COMPACT SINGLE-LINE JSON ONLY (no markdown, no explanation):
{"is_real_bird":true,"reject_reason":"none","bird_box":[x1,y1,x2,y2],"head_visible":true,"head_box":[x1,y1,x2,y2],"blur_state":"sharp"}
Rules:
- reject_reason must be one of: "none","leaf","gall_or_nut","pinecone","tree_knot","stick_or_driftwood","reflection","shadow","other".
- blur_state must be one of: "sharp","mild_defocus","strong_defocus","motion_blur".
- Coordinates are integers in [0, 1000] relative to THIS cropped image.
- bird_box: tightly wrap the ENTIRE visible bird (bill, head, torso, wings, legs, tail).
- head_visible: set false and head_box=null if the bird's head is completely blocked behind a leaf/twig/trunk or tucked completely out of view (do NOT guess a hidden head!).
- head_box: if head_visible is true, tightly wrap ONLY the bird's head and bill (crown, face, cheek, chin, bill). STRICTLY DO NOT include chest, breast, shoulders, back, wings, or tail!
- If is_real_bird is false, set bird_box=null, head_visible=false, head_box=null.
"""

ZOOM_EYE_PROMPT = """This is a high-resolution zoomed crop around a bird's head from a telephoto wildlife photograph.
Locate ONLY clearly visible unobstructed bird eye pupils.
Return COMPACT SINGLE-LINE JSON ONLY (no markdown, no explanation):
{"eye_visible":true,"eye_points":[[x,y]],"eye_occluded_by":"none"}
Rules:
- Coordinates are integers in [0, 1000] relative to THIS cropped image.
- eye_occluded_by must be one of: "none","leaf_or_twig","reed","facing_away","blur","too_small","head_hidden".
- Set eye_visible=true ONLY if you can clearly distinguish the actual eye pupil/eye-ring unobstructed.
- IMPORTANT: if a leaf/twig/reed blocks the eye, OR the head is defocused/motion-blurred/backlit silhouette so no distinct eye pupil is resolvable, DO NOT guess — set eye_visible=false, eye_points=[], and set eye_occluded_by accurately.
- Place each point precisely at the center of the visible eye pupil (up to 2 points if front-facing and both eyes are clearly visible).
"""


def box_area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    return inter / max(1e-6, box_area(a) + box_area(b) - inter)


def in_box(pt: list[float], b: list[float], pad: float = 0.0) -> bool:
    return (b[0] - pad) <= pt[0] <= (b[2] + pad) and (b[1] - pad) <= pt[1] <= (b[3] + pad)


def bcenter(b: list[float]) -> list[float]:
    return [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])]


def norm1000_to_px(b: list[Any] | None, w: float, h: float) -> list[float] | None:
    if not (isinstance(b, list) and len(b) == 4):
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in b]
    except Exception:
        return None
    x1, x2 = min(x1, x2) * w / 1000.0, max(x1, x2) * w / 1000.0
    y1, y2 = min(y1, y2) * h / 1000.0, max(y1, y2) * h / 1000.0
    x1, x2 = max(0.0, min(w, x1)), max(0.0, min(w, x2))
    y1, y2 = max(0.0, min(h, y1)), max(0.0, min(h, y2))
    if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
        return None
    return [x1, y1, x2, y2]


def px_box_to_score(b: list[float], w: float, h: float) -> list[float]:
    return [
        round(b[0] * SCORE_W / w, 2),
        round(b[1] * SCORE_H / h, 2),
        round(b[2] * SCORE_W / w, 2),
        round(b[3] * SCORE_H / h, 2),
    ]


def px_pt_to_score(pt: tuple[float, float] | list[float], w: float, h: float) -> list[float]:
    return [round(float(pt[0]) * SCORE_W / w, 2), round(float(pt[1]) * SCORE_H / h, 2)]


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


def load_jsonl_map(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["image_id"]] = r
    return out


def append_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


def build_auto_manifest(img_dir: pathlib.Path) -> dict[str, Any]:
    """Discover images under ``img_dir`` when no explicit manifest file is provided."""
    images: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for p in sorted(img_dir.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
            continue
        rel = p.relative_to(img_dir).as_posix()
        iid = p.stem
        if iid in seen_ids:
            iid = rel.replace("/", "__").rsplit(".", 1)[0]
        seen_ids.add(iid)
        images.append(
            {
                "image_id": iid,
                "split": "custom",
                "scene": "unknown",
                "is_negative": False,
                "rel_file": rel,
            }
        )
    return {"images": images}


def load_manifest(img_dir: pathlib.Path, manifest_path: pathlib.Path | None) -> dict[str, Any]:
    if manifest_path is None:
        return build_auto_manifest(img_dir)
    if manifest_path.suffix == ".jsonl":
        raw_items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_items = raw["images"] if isinstance(raw, dict) and "images" in raw else raw
    norm_items: list[dict[str, Any]] = []
    for it in raw_items:
        iid = str(it.get("image_id") or it.get("id"))
        rel = str(it.get("rel_file") or it.get("file"))
        norm_items.append(
            {
                "image_id": iid,
                "split": str(it.get("split", "custom")),
                "scene": str(it.get("scene", it.get("cohort", "unknown"))),
                "size_bin": str(it.get("size_bin", "")),
                "is_negative": bool(it.get("is_negative", False)),
                "sha256": str(it.get("sha256", "")),
                "rel_file": rel,
            }
        )
    return {"images": norm_items}


def select_qwen_spec_for_vram(vram_gb: float, force_model: str | None = None) -> tuple[str, bool, int, int, int]:
    """Return ``(model_id, use_4bit, crop_bs, tile_bs, full_bs)`` from available GPU VRAM."""
    if force_model:
        use_4bit = ("32B" in force_model and vram_gb < 70.0) or ("8B" in force_model and vram_gb < 19.0)
        if "8B" in force_model and not use_4bit:
            if vram_gb >= 36.0:
                return force_model, False, 16, 8, 6
            return force_model, False, 8, 4, 2
        if "32B" in force_model:
            if vram_gb >= 70.0:
                return force_model, False, 8, 6, 4
            return force_model, True, 6, 4, 2
        return force_model, use_4bit, 4, 2, 1
    if vram_gb >= 70.0:
        return "Qwen/Qwen3-VL-32B-Instruct", False, 8, 6, 4
    if vram_gb >= 36.0:
        return "Qwen/Qwen3-VL-32B-Instruct", True, 6, 4, 2
    if vram_gb >= 20.0:
        return "Qwen/Qwen3-VL-8B-Instruct", False, 8, 4, 2
    return "Qwen/Qwen3-VL-8B-Instruct", True, 4, 2, 1


def _best_gpu_dtype():
    import torch

    cc = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if cc[0] >= 8 else torch.float16


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _open_rgb_exif(path: pathlib.Path):
    from PIL import Image, ImageOps

    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


class Qwen3VLStillRunner:
    """Runs Stages 1A (full), 1A-Tile (blind 2x2 fallback), 1B (verify+refine), and 1C (eye zoom)."""

    def __init__(self, force_model: str | None = None, enable_tile_fallback: bool = True):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        self.model_id, self.use_4bit, self.batch_size, self.tile_bs, self.full_bs = select_qwen_spec_for_vram(
            vram_gb, force_model
        )
        self.enable_tile_fallback = enable_tile_fallback
        self.dtype = _best_gpu_dtype()
        print(
            f"[Stage 1] Loading {self.model_id} (4bit={self.use_4bit}, dtype={self.dtype}, "
            f"VRAM={vram_gb:.1f}GB, full_bs={self.full_bs}, tile_bs={self.tile_bs}, crop_bs={self.batch_size})...",
            flush=True,
        )
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "left"

        kwargs: dict[str, Any] = {"device_map": {"": 0}}
        if self.use_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype,
            )
        else:
            kwargs["dtype"] = self.dtype

        self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kwargs).eval()
        print(f"[Stage 1] Loaded {self.model_id} OK", flush=True)

    def infer_batch(
        self,
        pil_imgs: list[Any],
        prompt: str,
        max_new_tokens: int = 240,
        max_bs: int | None = None,
    ) -> list[dict[str, Any]]:
        import torch

        if not pil_imgs:
            return []
        out: list[dict[str, Any]] = []
        bs = min(self.batch_size, max_bs) if max_bs is not None else self.batch_size
        i = 0
        with torch.inference_mode():
            while i < len(pil_imgs):
                chunk = pil_imgs[i : i + bs]
                try:
                    texts = []
                    for im in chunk:
                        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
                        texts.append(self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                    inputs = self.processor(text=texts, images=chunk, padding=True, return_tensors="pt").to(self.model.device)
                    gen_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                    trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
                    replies = self.processor.batch_decode(trimmed, skip_special_tokens=True)
                    out.extend(parse_json_reply(r) for r in replies)
                    i += len(chunk)
                except torch.cuda.OutOfMemoryError:
                    _free_cuda()
                    if bs <= 1:
                        raise
                    bs = max(1, bs // 2)
                    if max_bs is None:
                        self.batch_size = bs
                    print(f"  [OOM_BACKOFF] Lowered local bs -> {bs}", flush=True)
        return out

    def process_chunk(self, items: list[dict[str, Any]], img_dir: pathlib.Path) -> list[dict[str, Any]]:
        from PIL import Image

        t0 = time.perf_counter()
        loaded = []
        full_pils = []
        for it in items:
            im = _open_rgb_exif(img_dir / it["rel_file"])
            loaded.append((it, im))
            w, h = im.size
            s = min(1.0, 1536.0 / float(max(w, h)))
            full_pils.append(im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.BICUBIC))

        # Stage 1A: Full-frame detection at 1536px long edge
        p1_outs = self.infer_batch(full_pils, FULL_PROMPT, max_new_tokens=260, max_bs=self.full_bs)

        cands_by_idx: list[list[dict[str, Any]]] = [[] for _ in items]
        tile_jobs: list[dict[str, Any]] = []
        tile_pils = []

        for idx_i, ((it, im), d1) in enumerate(zip(loaded, p1_outs)):
            w, h = im.size
            for b in d1.get("birds", []) or []:
                bb = norm1000_to_px(b.get("bird_box"), w, h)
                if bb is None:
                    continue
                hb = norm1000_to_px(b.get("head_box"), w, h)
                if any(box_iou(bb, prev["bird_px"]) >= 0.45 for prev in cands_by_idx[idx_i]):
                    continue
                cands_by_idx[idx_i].append({"source": "full_1536", "bird_px": bb, "p1_head_px": hb})

            if self.enable_tile_fallback and not cands_by_idx[idx_i]:
                tw = int(round(w * 0.58))
                th = int(round(h * 0.58))
                for tx1, ty1, tx2, ty2 in (
                    (0, 0, tw, th),
                    (w - tw, 0, w, th),
                    (0, h - th, tw, h),
                    (w - tw, h - th, w, h),
                ):
                    tile = im.crop((tx1, ty1, tx2, ty2))
                    sc = min(1.0, 1024.0 / float(max(tx2 - tx1, ty2 - ty1)))
                    tile = tile.resize(
                        (max(1, int(round((tx2 - tx1) * sc))), max(1, int(round((ty2 - ty1) * sc)))),
                        Image.Resampling.BICUBIC,
                    )
                    tile_pils.append(tile)
                    tile_jobs.append({"idx_i": idx_i, "tx1": tx1, "ty1": ty1, "tw": tx2 - tx1, "th": ty2 - ty1, "w": w, "h": h})

        # Stage 1A-Tile: Blind 2x2 overlapping tiny-bird recall fallback
        if tile_pils:
            t_outs = self.infer_batch(tile_pils, TILE_PROMPT, max_new_tokens=220, max_bs=self.tile_bs)
            for tj, dt_out in zip(tile_jobs, t_outs):
                idx_i = tj["idx_i"]
                w, h = tj["w"], tj["h"]
                for b in dt_out.get("birds", []) or []:
                    bb_loc = norm1000_to_px(b.get("bird_box"), tj["tw"], tj["th"])
                    if bb_loc is None:
                        continue
                    bb = [
                        max(0.0, min(w, tj["tx1"] + bb_loc[0])),
                        max(0.0, min(h, tj["ty1"] + bb_loc[1])),
                        max(0.0, min(w, tj["tx1"] + bb_loc[2])),
                        max(0.0, min(h, tj["ty1"] + bb_loc[3])),
                    ]
                    hb_loc = norm1000_to_px(b.get("head_box"), tj["tw"], tj["th"])
                    hb = (
                        [
                            max(0.0, min(w, tj["tx1"] + hb_loc[0])),
                            max(0.0, min(h, tj["ty1"] + hb_loc[1])),
                            max(0.0, min(w, tj["tx1"] + hb_loc[2])),
                            max(0.0, min(h, tj["ty1"] + hb_loc[3])),
                        ]
                        if hb_loc is not None
                        else None
                    )
                    dup = any(
                        box_iou(bb, prev["bird_px"]) >= 0.35
                        or in_box(bcenter(bb), prev["bird_px"])
                        or in_box(bcenter(prev["bird_px"]), bb)
                        for prev in cands_by_idx[idx_i]
                    )
                    if not dup:
                        cands_by_idx[idx_i].append({"source": "tile_2x2", "bird_px": bb, "p1_head_px": hb})

        # Stage 1B: 1.65x full-bird context anti-decoy verification + tight bird/head refine
        bird_jobs: list[dict[str, Any]] = []
        bird_crops = []
        for idx_i, (it, im) in enumerate(loaded):
            w, h = im.size
            for bj in cands_by_idx[idx_i]:
                bb = bj["bird_px"]
                bw, bh = max(24.0, bb[2] - bb[0]), max(24.0, bb[3] - bb[1])
                cx, cy = bcenter(bb)
                cw_c = min(float(w), max(220.0, bw * 1.65))
                ch_c = min(float(h), max(220.0, bh * 1.65))
                x1 = int(round(max(0.0, min(w - cw_c, cx - cw_c / 2.0))))
                y1 = int(round(max(0.0, min(h - ch_c, cy - ch_c / 2.0))))
                x2 = int(round(min(w, x1 + cw_c)))
                y2 = int(round(min(h, y1 + ch_c)))
                cw_a, ch_a = max(1, x2 - x1), max(1, y2 - y1)
                crop = im.crop((x1, y1, x2, y2))
                if max(cw_a, ch_a) > 512:
                    sc = 512.0 / float(max(cw_a, ch_a))
                    crop = crop.resize((max(1, int(round(cw_a * sc))), max(1, int(round(ch_a * sc)))), Image.Resampling.BICUBIC)
                elif max(cw_a, ch_a) < 384:
                    sc_up = min(2.5, 448.0 / float(max(cw_a, ch_a)))
                    crop = crop.resize((max(1, int(round(cw_a * sc_up))), max(1, int(round(ch_a * sc_up)))), Image.Resampling.BICUBIC)
                bird_crops.append(crop)
                bird_jobs.append(
                    {
                        "idx_i": idx_i,
                        "iid": it["image_id"],
                        "w": w,
                        "h": h,
                        "source": bj["source"],
                        "p1_bird_px": bb,
                        "p1_head_px": bj["p1_head_px"],
                        "crop_box": [x1, y1, x2, y2],
                    }
                )

        p1b_outs = self.infer_batch(bird_crops, VERIFY_REFINE_PROMPT, max_new_tokens=180)

        eye_crops = []
        eye_job_indices: list[int] = []
        refined_birds: list[dict[str, Any]] = []
        rejected_by_idx: list[list[dict[str, Any]]] = [[] for _ in items]

        for job, d1b in zip(bird_jobs, p1b_outs):
            w, h = job["w"], job["h"]
            cx1, cy1, cx2, cy2 = job["crop_box"]
            cw_a, ch_a = max(1, cx2 - cx1), max(1, cy2 - cy1)

            if d1b.get("is_real_bird") is False:
                rejected_by_idx[job["idx_i"]].append(
                    {
                        "source": job["source"],
                        "p1_bird_score": px_box_to_score(job["p1_bird_px"], w, h),
                        "reject_reason": str(d1b.get("reject_reason", "not_bird")),
                    }
                )
                continue

            rb_loc = norm1000_to_px(d1b.get("bird_box"), cw_a, ch_a)
            ref_bird = (
                [
                    max(0.0, min(w, cx1 + rb_loc[0])),
                    max(0.0, min(h, cy1 + rb_loc[1])),
                    max(0.0, min(w, cx1 + rb_loc[2])),
                    max(0.0, min(h, cy1 + rb_loc[3])),
                ]
                if rb_loc is not None
                else job["p1_bird_px"]
            )

            ref_head = None
            head_vis = d1b.get("head_visible", True) is not False
            if head_vis:
                rh_loc = norm1000_to_px(d1b.get("head_box"), cw_a, ch_a)
                if rh_loc is not None:
                    cand_h = [
                        max(0.0, min(w, cx1 + rh_loc[0])),
                        max(0.0, min(h, cy1 + rh_loc[1])),
                        max(0.0, min(w, cx1 + rh_loc[2])),
                        max(0.0, min(h, cy1 + rh_loc[3])),
                    ]
                    ba = max(1.0, box_area(ref_bird))
                    p1h = job["p1_head_px"]
                    if p1h is not None and (box_area(cand_h) / ba) > 0.62 and (box_area(p1h) / ba) < 0.50:
                        ref_head = p1h
                    else:
                        ref_head = cand_h
                else:
                    ref_head = job["p1_head_px"]

            if ref_head is not None:
                bw, bh = ref_bird[2] - ref_bird[0], ref_bird[3] - ref_bird[1]
                px_m, py_m = 0.08 * bw, 0.08 * bh
                ch_clip = [
                    max(ref_bird[0] - px_m, ref_head[0]),
                    max(ref_bird[1] - py_m, ref_head[1]),
                    min(ref_bird[2] + px_m, ref_head[2]),
                    min(ref_bird[3] + py_m, ref_head[3]),
                ]
                if (ch_clip[2] - ch_clip[0]) >= 3.0 and (ch_clip[3] - ch_clip[1]) >= 3.0:
                    ref_head = ch_clip

            # Stage 1C: Dedicated 384x384 head zoom for eye pupil localization
            target_b = ref_head if ref_head is not None else ref_bird
            tw_b, th_b = max(16.0, target_b[2] - target_b[0]), max(16.0, target_b[3] - target_b[1])
            side = max(128.0, min(max(tw_b, th_b) * (1.95 if ref_head is not None else 1.35), 0.45 * min(w, h)))
            tcx, tcy = bcenter(target_b)
            zx1 = int(round(max(0.0, min(w - side, tcx - side / 2.0))))
            zy1 = int(round(max(0.0, min(h - side, tcy - side / 2.0))))
            zx2 = int(round(min(w, zx1 + side)))
            zy2 = int(round(min(h, zy1 + side)))

            rb_idx = len(refined_birds)
            refined_birds.append(
                {
                    "idx_i": job["idx_i"],
                    "iid": job["iid"],
                    "w": w,
                    "h": h,
                    "source": job["source"],
                    "blur_state": str(d1b.get("blur_state", "unknown")),
                    "bird_px": ref_bird,
                    "head_px": ref_head,
                    "eye_zoom_px": [zx1, zy1, zx2, zy2],
                }
            )
            if ref_head is not None:
                _, im = loaded[job["idx_i"]]
                eye_crops.append(im.crop((zx1, zy1, zx2, zy2)).resize((384, 384), Image.Resampling.BICUBIC))
                eye_job_indices.append(rb_idx)

        p1c_outs = self.infer_batch(eye_crops, ZOOM_EYE_PROMPT, max_new_tokens=120)
        d1c_by_rb = {rb_idx: d1c for rb_idx, d1c in zip(eye_job_indices, p1c_outs)}

        per_img: list[list[dict[str, Any]]] = [[] for _ in items]
        for rb_idx, rb in enumerate(refined_birds):
            w, h = rb["w"], rb["h"]
            d1c = d1c_by_rb.get(rb_idx)
            if d1c is None:
                eye_vis = False
                eps_score: list[list[float]] = []
                occ = "head_hidden"
            else:
                zx1, zy1, zx2, zy2 = rb["eye_zoom_px"]
                zw, zh = max(1, zx2 - zx1), max(1, zy2 - zy1)
                eye_vis = bool(d1c.get("eye_visible", False))
                eps_score = []
                raw_eps = d1c.get("eye_points")
                if not raw_eps and isinstance(d1c.get("eye_point"), list) and len(d1c["eye_point"]) == 2:
                    raw_eps = [d1c["eye_point"]]
                if eye_vis and isinstance(raw_eps, list):
                    for ep in raw_eps[:2]:
                        if isinstance(ep, list) and len(ep) == 2:
                            try:
                                ex = zx1 + float(ep[0]) * zw / 1000.0
                                ey = zy1 + float(ep[1]) * zh / 1000.0
                                eps_score.append(px_pt_to_score((max(0.0, min(w, ex)), max(0.0, min(h, ey))), w, h))
                            except Exception:
                                pass
                if not eps_score:
                    eye_vis = False
                occ = str(d1c.get("eye_occluded_by", "none"))

            b_sc = px_box_to_score(rb["bird_px"], w, h)
            if any(box_iou(b_sc, prev["bird_box_score"]) >= 0.55 for prev in per_img[rb["idx_i"]]):
                continue

            per_img[rb["idx_i"]].append(
                {
                    "source": rb["source"],
                    "blur_state": rb["blur_state"],
                    "bird_box_score": b_sc,
                    "head_box_score": px_box_to_score(rb["head_px"], w, h) if rb["head_px"] is not None else None,
                    "eye_visible": eye_vis,
                    "eye_points_score": eps_score,
                    "eye_occluded_by": occ,
                    "eye_zoom_px": rb["eye_zoom_px"],
                    "bird_px": [round(v, 1) for v in rb["bird_px"]],
                }
            )

        for _, im in loaded:
            im.close()

        dt = round((time.perf_counter() - t0) / max(1, len(items)), 2)
        return [
            {
                "image_id": it["image_id"],
                "split": it["split"],
                "scene": it["scene"],
                "size_bin": it.get("size_bin", ""),
                "is_negative": bool(it.get("is_negative", False)),
                "model_id": self.model_id,
                "use_4bit": self.use_4bit,
                "sec_per_img": dt,
                "birds": per_img[idx_i],
                "rejected_candidates": rejected_by_idx[idx_i],
            }
            for idx_i, it in enumerate(items)
        ]


def mask_to_bbox_and_polys(mask_bool: Any, max_polys: int = 3) -> tuple[list[float] | None, list[list[list[float]]], int]:
    import cv2
    import numpy as np

    ys, xs = np.where(mask_bool)
    pix = int(len(xs))
    if pix < 4:
        return None, [], 0
    box = [round(float(xs.min()), 2), round(float(ys.min()), 2), round(float(xs.max() + 1), 2), round(float(ys.max() + 1), 2)]
    u8 = mask_bool.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:max_polys]
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 4:
            continue
        eps = max(1.0, 0.012 * cv2.arcLength(c, True))
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) >= 3:
            polys.append([[round(float(p[0]), 2), round(float(p[1]), 2)] for p in approx])
    return box, polys, pix


def run_stage2_sam2(
    manifest: dict[str, Any],
    img_dir: pathlib.Path,
    s1_map: dict[str, dict[str, Any]],
    out_jsonl: pathlib.Path,
    masks_npz: pathlib.Path,
) -> None:
    import cv2
    import numpy as np
    import torch
    from transformers import Sam2Model, Sam2Processor

    done_map = load_jsonl_map(out_jsonl)
    todo = [it for it in manifest["images"] if it["image_id"] not in done_map]
    print(f"[Stage 2] SAM 2.1 Hiera Large: {len(done_map)} done, {len(todo)} remaining", flush=True)
    if not todo and masks_npz.exists():
        return

    dtype = _best_gpu_dtype()
    model_id = "facebook/sam2.1-hiera-large"
    print(f"[Stage 2] Loading {model_id} ({dtype})...", flush=True)
    proc = Sam2Processor.from_pretrained(model_id)
    model = Sam2Model.from_pretrained(model_id, dtype=dtype).to("cuda").eval()

    packed_masks: dict[str, Any] = {}
    if masks_npz.exists():
        with np.load(masks_npz) as zf:
            for k in zf.files:
                packed_masks[k] = zf[k]

    t0 = time.perf_counter()
    buf_rows = []
    for idx, it in enumerate(todo, 1):
        iid = it["image_id"]
        birds = s1_map[iid].get("birds", [])
        if not birds:
            buf_rows.append({"image_id": iid, "split": it["split"], "birds": []})
        else:
            im = _open_rgb_exif(img_dir / it["rel_file"])
            boxes_in = [b["bird_px"] for b in birds]
            inputs = proc(images=im, input_boxes=[boxes_in], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                outputs = model(**inputs, multimask_output=True)
            masks_list = proc.post_process_masks(
                outputs.pred_masks.float().cpu(), inputs["original_sizes"].cpu(), binarize=False
            )[0]
            iou_scores = outputs.iou_scores.squeeze(0).float().cpu().numpy()

            out_birds = []
            for bi, b in enumerate(birds):
                q_box = b["bird_box_score"]
                best_m = None
                best_rank = -1.0
                best_meta = None
                for mi in range(masks_list.shape[1]):
                    m_orig = (masks_list[bi, mi].float().numpy() > 0.0).astype(np.uint8)
                    m_s = cv2.resize(m_orig, (int(SCORE_W), int(SCORE_H)), interpolation=cv2.INTER_NEAREST).astype(bool)
                    s_box, s_polys, pix = mask_to_bbox_and_polys(m_s)
                    if s_box is None:
                        continue
                    q_iou = box_iou(s_box, q_box)
                    sam_sc = float(iou_scores[bi, mi])
                    ar = box_area(s_box) / max(1.0, box_area(q_box))
                    pen = 0.35 if ar > 1.8 else 0.0
                    rank = 0.60 * q_iou + 0.40 * sam_sc - pen
                    if rank > best_rank:
                        best_rank = rank
                        best_m = m_s
                        best_meta = (s_box, s_polys, pix, round(sam_sc, 3), round(q_iou, 3))

                if best_m is not None and best_meta is not None:
                    s_box, s_polys, pix, sam_sc, q_iou = best_meta
                    packed_masks[f"{iid}_b{bi}"] = np.packbits(best_m.reshape(-1))
                    out_birds.append(
                        {
                            "bird_idx": bi,
                            "sam_bbox_score": s_box,
                            "sam_polys_score": s_polys,
                            "sam_area_px": pix,
                            "sam_iou_pred": sam_sc,
                            "sam_vs_qwen_iou": q_iou,
                        }
                    )
                else:
                    out_birds.append(
                        {
                            "bird_idx": bi,
                            "sam_bbox_score": None,
                            "sam_polys_score": [],
                            "sam_area_px": 0,
                            "sam_iou_pred": 0.0,
                            "sam_vs_qwen_iou": 0.0,
                        }
                    )
            im.close()
            buf_rows.append({"image_id": iid, "split": it["split"], "birds": out_birds})

        if len(buf_rows) >= 25 or idx == len(todo):
            append_jsonl(out_jsonl, buf_rows)
            buf_rows.clear()
            np.savez_compressed(masks_npz, **packed_masks)
            print(f"  [SAM 2.1] {len(done_map) + idx}/{len(manifest['images'])} ({time.perf_counter() - t0:.1f}s)", flush=True)

    del model, proc
    _free_cuda()


def run_stage3_molmo(
    manifest: dict[str, Any],
    img_dir: pathlib.Path,
    s1_map: dict[str, dict[str, Any]],
    out_jsonl: pathlib.Path,
) -> None:
    from PIL import Image
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    done_map = load_jsonl_map(out_jsonl)
    todo = [it for it in manifest["images"] if it["image_id"] not in done_map]
    print(f"[Stage 3] Molmo3-8B Eye Cross-Check: {len(done_map)} done, {len(todo)} remaining (transformers={transformers.__version__})", flush=True)
    if not todo:
        return

    dtype = _best_gpu_dtype()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gb < 19.0:
        print(f"[Stage 3] Skipping Molmo3-8B on low-VRAM GPU ({vram_gb:.1f}GB < 19GB)", flush=True)
        return

    used_id = "allenai/Molmo3-8B"
    try:
        print(f"[Stage 3] Loading {used_id} ({dtype})...", flush=True)
        proc = AutoProcessor.from_pretrained(used_id)
        if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
            proc.tokenizer.padding_side = "left"
        model = AutoModelForImageTextToText.from_pretrained(used_id, dtype=dtype, device_map={"": 0}).eval()
        print(f"[Stage 3] Loaded {used_id} OK", flush=True)
    except Exception as e:
        print(f"[Stage 3] Could not load {used_id}: {e}; skipping Stage 3 cleanly.", flush=True)
        return

    prompt = "Point to the bird's visible eyes."
    bs = 8 if vram_gb >= 36.0 else 4
    t0 = time.perf_counter()

    for start in range(0, len(todo), 32):
        chunk_items = todo[start : start + 32]
        jobs: list[dict[str, Any]] = []
        per_img_birds: dict[str, list[dict[str, Any]]] = {}

        for it in chunk_items:
            iid = it["image_id"]
            birds = s1_map[iid].get("birds", [])
            per_img_birds[iid] = [{"bird_idx": bi, "molmo_eyes_score": [], "raw": ""} for bi in range(len(birds))]
            if not birds:
                continue
            im = _open_rgb_exif(img_dir / it["rel_file"])
            w, h = im.size
            for bi, b in enumerate(birds):
                if b.get("head_box_score") is None:
                    per_img_birds[iid][bi]["raw"] = "SKIP_NO_HEAD"
                    continue
                zx1, zy1, zx2, zy2 = b["eye_zoom_px"]
                zw, zh = max(1, zx2 - zx1), max(1, zy2 - zy1)
                crop = im.crop((zx1, zy1, zx2, zy2)).resize((384, 384), Image.Resampling.BICUBIC)
                jobs.append({"iid": iid, "bi": bi, "w": w, "h": h, "zx1": zx1, "zy1": zy1, "zw": zw, "zh": zh, "crop": crop})
            im.close()

        j = 0
        while j < len(jobs):
            sub = jobs[j : j + bs]
            try:
                chats = [
                    [{"role": "user", "content": [{"type": "image", "image": jb["crop"]}, {"type": "text", "text": prompt}]}]
                    for jb in sub
                ]
                sizes_batch = [[(jb["crop"].height, jb["crop"].width)] for jb in sub]
                inp = proc.apply_chat_template(
                    chats,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={"return_metadata": True, "padding": True},
                )
                inp.pop("video_metadata", None)
                inp = inp.to(model.device)
                with torch.inference_mode():
                    out = model.generate(**inp, max_new_tokens=64, do_sample=False, return_dict_in_generate=True)
                ids = out.sequences[:, inp["input_ids"].shape[1] :]
                elems_batch = proc.post_process_grounding(ids, out.grounding, inp, target_sizes=sizes_batch)
                for k_idx, (jb, elems) in enumerate(zip(sub, elems_batch)):
                    raw_txt = proc.decode(ids[k_idx], skip_special_tokens=True)
                    pts_score: list[list[float]] = []
                    for el in elems:
                        if el.get("type") == "points" and el.get("points") is not None:
                            pts_t = el["points"]
                            pts_list = pts_t.float().cpu().tolist() if hasattr(pts_t, "tolist") else list(pts_t)
                            for pt in pts_list[:2]:
                                if len(pt) >= 2:
                                    px_c, py_c = float(pt[0]), float(pt[1])
                                    ex = jb["zx1"] + px_c * jb["zw"] / 384.0
                                    ey = jb["zy1"] + py_c * jb["zh"] / 384.0
                                    pts_score.append(
                                        px_pt_to_score((max(0.0, min(jb["w"], ex)), max(0.0, min(jb["h"], ey))), jb["w"], jb["h"])
                                    )
                    per_img_birds[jb["iid"]][jb["bi"]] = {
                        "bird_idx": jb["bi"],
                        "molmo_eyes_score": pts_score[:2],
                        "raw": raw_txt[:120],
                    }
                j += len(sub)
            except torch.cuda.OutOfMemoryError:
                _free_cuda()
                if bs <= 1:
                    raise
                bs = max(1, bs // 2)
                print(f"  [Molmo3 OOM_BACKOFF] bs -> {bs}", flush=True)
            except Exception as e:
                if bs > 1:
                    bs = 1
                    print(f"  [Molmo3 FALLBACK_BS1] {e}", flush=True)
                else:
                    jb = sub[0]
                    per_img_birds[jb["iid"]][jb["bi"]]["raw"] = f"ERR:{e}"
                    j += 1

        buf_rows = [
            {"image_id": it["image_id"], "split": it["split"], "model_id": used_id, "birds": per_img_birds[it["image_id"]]}
            for it in chunk_items
        ]
        append_jsonl(out_jsonl, buf_rows)
        done_now = len(done_map) + start + len(chunk_items)
        print(f"  [Molmo3-8B] {done_now}/{len(manifest['images'])} ({time.perf_counter() - t0:.1f}s)", flush=True)

    del model, proc
    _free_cuda()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Brand-neutral tri-model static bird annotation pipeline.")
    ap.add_argument("--img-dir", type=pathlib.Path, required=True, help="Root directory containing images.")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True, help="Directory for stage JSONLs and packed masks.")
    ap.add_argument("--manifest", type=pathlib.Path, default=None, help="Optional JSON/JSONL manifest; auto-discovers images if omitted.")
    ap.add_argument("--force-qwen", type=str, default=None, help="Override Qwen3-VL model id (e.g. Qwen/Qwen3-VL-8B-Instruct).")
    ap.add_argument("--chunk-size", type=int, default=16, help="Images per Stage 1 checkpoint chunk.")
    ap.add_argument("--no-tile-fallback", action="store_true", help="Disable blind 2x2 tile scan on 0-bird images.")
    ap.add_argument("--skip-sam2", action="store_true", help="Skip Stage 2 SAM 2.1 pixel masks.")
    ap.add_argument("--skip-molmo", action="store_true", help="Skip Stage 3 Molmo3-8B eye cross-check.")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.img_dir, args.manifest)
    (args.out_dir / "resolved_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    s1_path = args.out_dir / "stage1_qwen_hq.jsonl"
    s2_path = args.out_dir / "stage2_sam2.jsonl"
    s2_npz = args.out_dir / "bird_masks_384x256.npz"
    s3_path = args.out_dir / "stage3_molmo.jsonl"

    done1 = load_jsonl_map(s1_path)
    todo1 = [it for it in manifest["images"] if it["image_id"] not in done1]
    print(f"[Stage 1] Qwen3-VL HQ: {len(done1)} done, {len(todo1)} remaining", flush=True)
    if todo1:
        qwen = Qwen3VLStillRunner(force_model=args.force_qwen, enable_tile_fallback=not args.no_tile_fallback)
        t0 = time.perf_counter()
        cs = max(1, int(args.chunk_size))
        for i in range(0, len(todo1), cs):
            chunk = todo1[i : i + cs]
            rows = qwen.process_chunk(chunk, args.img_dir)
            append_jsonl(s1_path, rows)
            n_now = len(done1) + i + len(chunk)
            el = time.perf_counter() - t0
            rate = (i + len(chunk)) / max(1e-3, el)
            eta = (len(todo1) - i - len(chunk)) / max(1e-3, rate)
            det_c = sum(1 for r in rows if r["birds"])
            tile_c = sum(1 for r in rows if any(b["source"] == "tile_2x2" for b in r["birds"]))
            rej_c = sum(len(r["rejected_candidates"]) for r in rows)
            print(
                f"  [Qwen3-VL] {n_now}/{len(manifest['images'])} ({rate:.2f} img/s, ETA {eta / 60:.1f}m) "
                f"chunk_det={det_c}/{len(rows)} tile_hits={tile_c} decoys_rej={rej_c}",
                flush=True,
            )
        del qwen
        _free_cuda()

    s1_map = load_jsonl_map(s1_path)
    if not args.skip_sam2:
        run_stage2_sam2(manifest, args.img_dir, s1_map, s2_path, s2_npz)
    if not args.skip_molmo:
        run_stage3_molmo(manifest, args.img_dir, s1_map, s3_path)

    s2_map = load_jsonl_map(s2_path)
    s3_map = load_jsonl_map(s3_path)
    summary = {
        "total_images": len(manifest["images"]),
        "stage1_count": len(s1_map),
        "stage2_count": len(s2_map),
        "stage3_count": len(s3_map),
        "detected_images": sum(1 for r in s1_map.values() if r.get("birds")),
        "qwen_model": next(iter(s1_map.values()))["model_id"] if s1_map else None,
        "molmo_model": next(iter(s3_map.values()))["model_id"] if s3_map else None,
    }
    (args.out_dir / "summary_hq.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ALL_STAGES_DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
