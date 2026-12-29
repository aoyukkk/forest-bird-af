#!/usr/bin/env python3
"""Fuse Stage 1+2+3 static outputs into provisional drafts and render high-resolution
3-panel audit sheets (1. Full 3:2 Context | 2. Unannotated Raw Zoom | 3. Annotated Zoom)
for human or multimodal-VLM image-by-image verification.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Any

from .pipeline import SCORE_H, SCORE_W, box_area, load_jsonl_map, load_manifest


def score_to_px_box(b: list[float], w: float, h: float) -> list[float]:
    return [b[0] * w / SCORE_W, b[1] * h / SCORE_H, b[2] * w / SCORE_W, b[3] * h / SCORE_H]


def score_to_px_pt(pt: list[float], w: float, h: float) -> tuple[float, float]:
    return (pt[0] * w / SCORE_W, pt[1] * h / SCORE_H)


def draw_dashed_rect(draw: Any, box: list[float], color: tuple[int, int, int], width: int = 2, dash: int = 7) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    for x in range(x1, x2, dash * 2):
        draw.line([(x, y1), (min(x + dash, x2), y1)], fill=color, width=width)
        draw.line([(x, y2), (min(x + dash, x2), y2)], fill=color, width=width)
    for y in range(y1, y2, dash * 2):
        draw.line([(x1, y), (x1, min(y + dash, y2))], fill=color, width=width)
        draw.line([(x2, y), (x2, min(y + dash, y2))], fill=color, width=width)


def build_provisional_records(
    img_dir: pathlib.Path,
    results_dir: pathlib.Path,
    manifest_path: pathlib.Path | None = None,
    prefer_sam: bool = False,
) -> list[dict[str, Any]]:
    resolved_manifest = manifest_path or (results_dir / "resolved_manifest.json" if (results_dir / "resolved_manifest.json").exists() else None)
    manifest = load_manifest(img_dir, resolved_manifest)
    s1 = load_jsonl_map(results_dir / "stage1_qwen_hq.jsonl")
    s2 = load_jsonl_map(results_dir / "stage2_sam2.jsonl")
    s3 = load_jsonl_map(results_dir / "stage3_molmo.jsonl")

    records: list[dict[str, Any]] = []
    for it in manifest["images"]:
        iid = it["image_id"]
        r1 = s1.get(iid, {})
        r2 = s2.get(iid, {})
        r3 = s3.get(iid, {})
        b1_list = r1.get("birds", [])
        b2_list = r2.get("birds", [])
        b3_list = r3.get("birds", [])

        birds_out = []
        flags: list[str] = []
        for bi, b1 in enumerate(b1_list):
            b2 = b2_list[bi] if bi < len(b2_list) else {}
            b3 = b3_list[bi] if bi < len(b3_list) else {}
            q_box = b1["bird_box_score"]
            sam_box = b2.get("sam_bbox_score")
            sam_iou = float(b2.get("sam_vs_qwen_iou", 0.0) or 0.0)
            sam_pred = float(b2.get("sam_iou_pred", 0.0) or 0.0)

            use_sam = False
            if prefer_sam and sam_box is not None and sam_iou >= 0.55:
                ar = box_area(sam_box) / max(1.0, box_area(q_box))
                if 0.50 <= ar <= 1.55:
                    use_sam = True
            prov_bird = sam_box if use_sam else q_box
            prov_src = "sam2" if use_sam else "qwen"

            q_head = b1.get("head_box_score")
            q_eyes = b1.get("eye_points_score", []) if b1.get("eye_visible") else []
            m_eyes = b3.get("molmo_eyes_score", [])

            if sam_box is not None and sam_iou < 0.55:
                flags.append(f"b{bi}:low_sam_iou({sam_iou:.2f})")
            if q_head is None:
                flags.append(f"b{bi}:no_head")
            else:
                hr = box_area(q_head) / max(1.0, box_area(prov_bird))
                if hr > 0.55:
                    flags.append(f"b{bi}:large_head({hr:.2f})")
            if bool(q_eyes) != bool(m_eyes):
                flags.append(f"b{bi}:eye_disagree(Q={len(q_eyes)},M={len(m_eyes)})")
            elif q_eyes and m_eyes:
                d = min(math.hypot(qx - mx, qy - my) for qx, qy in q_eyes for mx, my in m_eyes)
                if d > 3.5:
                    flags.append(f"b{bi}:eye_shift({d:.1f}px)")

            birds_out.append(
                {
                    "bird_idx": bi,
                    "detect_source": b1.get("source"),
                    "blur_state": b1.get("blur_state", "unknown"),
                    "provisional_bird_box": prov_bird,
                    "provisional_bird_source": prov_src,
                    "qwen_bird_box": q_box,
                    "sam_bird_box": sam_box,
                    "sam_vs_qwen_iou": round(sam_iou, 3),
                    "sam_iou_pred": round(sam_pred, 3),
                    "sam_polys_score": b2.get("sam_polys_score", []),
                    "head_box": q_head,
                    "qwen_eye_visible": bool(b1.get("eye_visible")),
                    "qwen_eyes": q_eyes,
                    "qwen_eye_occluded_by": b1.get("eye_occluded_by", "none"),
                    "molmo_eyes": m_eyes,
                    "molmo_raw": b3.get("raw", ""),
                }
            )

        is_neg = bool(it.get("is_negative", False))
        if is_neg and birds_out:
            flags.append("NEG_HAS_DETECTION")
        if (not is_neg) and (not birds_out):
            flags.append("POS_MISSED_BIRD")
        if len(birds_out) > 1:
            flags.append(f"MULTI_BIRD({len(birds_out)})")

        records.append(
            {
                "image_id": iid,
                "split": it.get("split", "custom"),
                "scene": it.get("scene", "unknown"),
                "size_bin": it.get("size_bin", ""),
                "is_negative": is_neg,
                "sha256": it.get("sha256", ""),
                "rel_file": it["rel_file"],
                "img_path": str(img_dir / it["rel_file"]),
                "birds": birds_out,
                "rejected_candidates": r1.get("rejected_candidates", []),
                "flags": flags,
            }
        )
    return records


def _load_fonts():
    from PIL import ImageFont

    for cand in ("DejaVuSansMono.ttf", "consola.ttf", "C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(cand, 14), ImageFont.truetype(cand, 12)
        except Exception:
            continue
    f = ImageFont.load_default()
    return f, f


def render_card(rec: dict[str, Any], masks_npz: dict[str, Any], font: Any, font_sm: Any):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps

    im = ImageOps.exif_transpose(Image.open(rec["img_path"])).convert("RGB")
    w, h = im.size
    pw, ph = 520, 346
    bh = 30
    gap = 6
    card_w = pw * 3 + gap * 2
    card_h = bh + ph
    card = Image.new("RGB", (card_w, card_h), (20, 22, 26))
    dr = ImageDraw.Draw(card)

    iid = rec["image_id"]
    birds = rec["birds"]
    flags = rec["flags"]
    is_neg = bool(rec.get("is_negative", False))

    if any(f in ("NEG_HAS_DETECTION", "POS_MISSED_BIRD") for f in flags):
        hdr_bg = (125, 32, 32)
    elif flags:
        hdr_bg = (88, 66, 22)
    elif is_neg:
        hdr_bg = (48, 36, 48)
    else:
        hdr_bg = (26, 56, 44)

    dr.rectangle([0, 0, card_w - 1, bh - 1], fill=hdr_bg)
    if birds:
        b0 = birds[0]
        bw_s = b0["provisional_bird_box"][2] - b0["provisional_bird_box"][0]
        bh_s = b0["provisional_bird_box"][3] - b0["provisional_bird_box"][1]
        h_s = "H=1" if b0["head_box"] is not None else "H=0"
        info = (
            f"{iid} [{rec['split']}] | N={len(birds)} src={b0['detect_source']} blur={b0['blur_state']} "
            f"box={bw_s:.1f}x{bh_s:.1f}px {h_s} samIoU={b0['sam_vs_qwen_iou']:.2f} "
            f"Qeye={len(b0['qwen_eyes'])}({b0['qwen_eye_occluded_by']}) Meye={len(b0['molmo_eyes'])}"
        )
    else:
        rej = rec.get("rejected_candidates", [])
        rej_s = f" rej={len(rej)}({rej[0]['reject_reason']})" if rej else ""
        info = f"{iid} [{rec['split']}] | N=0 BIRDS{rej_s}"
    if flags:
        info += " | FLAGS=" + ",".join(flags[:3])
    dr.text((8, 6), info[:155], fill=(245, 245, 248), font=font)

    p1 = im.resize((pw, ph), Image.Resampling.LANCZOS)
    d1 = ImageDraw.Draw(p1)
    for b in birds:
        bx = score_to_px_box(b["provisional_bird_box"], pw, ph)
        pad = 10
        d1.rectangle([max(0, bx[0] - pad), max(0, bx[1] - pad), min(pw - 1, bx[2] + pad), min(ph - 1, bx[3] + pad)], outline=(255, 230, 60), width=2)
    for rc in rec.get("rejected_candidates", []):
        rx = score_to_px_box(rc["p1_bird_score"], pw, ph)
        draw_dashed_rect(d1, [rx[0] - 6, rx[1] - 6, rx[2] + 6, rx[3] + 6], (255, 90, 90), width=2)
    card.paste(p1, (0, bh))

    if birds:
        xs1 = [score_to_px_box(b["provisional_bird_box"], w, h)[0] for b in birds]
        ys1 = [score_to_px_box(b["provisional_bird_box"], w, h)[1] for b in birds]
        xs2 = [score_to_px_box(b["provisional_bird_box"], w, h)[2] for b in birds]
        ys2 = [score_to_px_box(b["provisional_bird_box"], w, h)[3] for b in birds]
        ux1, uy1, ux2, uy2 = min(xs1), min(ys1), max(xs2), max(ys2)
        ucx, ucy = 0.5 * (ux1 + ux2), 0.5 * (uy1 + uy2)
        uw, uh = max(120.0, ux2 - ux1), max(80.0, uy2 - uy1)
        zh = min(float(h), max(260.0, uh * 2.4, uw * 2.4 * (2.0 / 3.0)))
        zw = zh * 1.5
        if zw > w:
            zw = float(w)
            zh = zw * (2.0 / 3.0)
        zx1 = max(0.0, min(w - zw, ucx - zw / 2.0))
        zy1 = max(0.0, min(h - zh, ucy - zh / 2.0))
        zx2, zy2 = zx1 + zw, zy1 + zh
    elif rec.get("rejected_candidates"):
        rc = rec["rejected_candidates"][0]
        rb = score_to_px_box(rc["p1_bird_score"], w, h)
        ucx, ucy = 0.5 * (rb[0] + rb[2]), 0.5 * (rb[1] + rb[3])
        zw, zh = min(float(w), 600.0), min(float(h), 400.0)
        zx1 = max(0.0, min(w - zw, ucx - zw / 2.0))
        zy1 = max(0.0, min(h - zh, ucy - zh / 2.0))
        zx2, zy2 = zx1 + zw, zy1 + zh
    else:
        zw, zh = w * 0.65, h * 0.65
        zx1, zy1 = (w - zw) / 2.0, (h - zh) / 2.0
        zx2, zy2 = zx1 + zw, zy1 + zh

    crop_raw = im.crop((int(round(zx1)), int(round(zy1)), int(round(zx2)), int(round(zy2)))).resize((pw, ph), Image.Resampling.BICUBIC)
    card.paste(crop_raw, (pw + gap, bh))

    crop_ann = crop_raw.copy()
    ann_np = np.array(crop_ann, dtype=np.float32)

    def to_zoom(pt_s: list[float]) -> tuple[float, float]:
        px, py = score_to_px_pt(pt_s, w, h)
        return ((px - zx1) * pw / max(1.0, zx2 - zx1), (py - zy1) * ph / max(1.0, zy2 - zy1))

    def box_to_zoom(b_s: list[float]) -> list[float]:
        x1, y1 = to_zoom([b_s[0], b_s[1]])
        x2, y2 = to_zoom([b_s[2], b_s[3]])
        return [x1, y1, x2, y2]

    for b in birds:
        mkey = f"{iid}_b{b['bird_idx']}"
        if mkey in masks_npz:
            bits = np.unpackbits(masks_npz[mkey])[: int(SCORE_W * SCORE_H)].reshape(int(SCORE_H), int(SCORE_W))
            sx1, sy1 = zx1 * SCORE_W / w, zy1 * SCORE_H / h
            sx2, sy2 = zx2 * SCORE_W / w, zy2 * SCORE_H / h
            M = np.array(
                [
                    [pw / max(1e-3, sx2 - sx1), 0.0, -sx1 * pw / max(1e-3, sx2 - sx1)],
                    [0.0, ph / max(1e-3, sy2 - sy1), -sy1 * ph / max(1e-3, sy2 - sy1)],
                ],
                dtype=np.float32,
            )
            m_zoom = cv2.warpAffine(bits.astype(np.uint8) * 255, M, (pw, ph), flags=cv2.INTER_NEAREST) > 127
            ann_np[m_zoom] = ann_np[m_zoom] * 0.72 + np.array([40.0, 220.0, 120.0], dtype=np.float32) * 0.28

    crop_ann = Image.fromarray(np.clip(ann_np, 0, 255).astype(np.uint8))
    d3 = ImageDraw.Draw(crop_ann)

    for b in birds:
        qb = box_to_zoom(b["qwen_bird_box"])
        d3.rectangle(qb, outline=(60, 255, 100), width=2)
        if b["sam_bird_box"] is not None:
            sb = box_to_zoom(b["sam_bird_box"])
            draw_dashed_rect(d3, sb, (200, 255, 60), width=2, dash=6)
        if b["head_box"] is not None:
            hb = box_to_zoom(b["head_box"])
            d3.rectangle(hb, outline=(50, 190, 255), width=2)
        for ep in b["qwen_eyes"]:
            ex, ey = to_zoom(ep)
            d3.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], outline=(255, 240, 40), width=2)
            d3.ellipse([ex - 1, ey - 1, ex + 1, ey + 1], fill=(255, 240, 40))
        for mp in b["molmo_eyes"]:
            mx, my = to_zoom(mp)
            d3.line([(mx - 5, my - 5), (mx + 5, my + 5)], fill=(255, 60, 220), width=2)
            d3.line([(mx - 5, my + 5), (mx + 5, my - 5)], fill=(255, 60, 220), width=2)

    for rc in rec.get("rejected_candidates", []):
        rb = box_to_zoom(rc["p1_bird_score"])
        draw_dashed_rect(d3, rb, (255, 80, 80), width=2, dash=6)
        d3.text((rb[0] + 2, max(2, rb[1] - 14)), f"REJ:{rc['reject_reason']}", fill=(255, 110, 110), font=font_sm)

    d3.rectangle([0, ph - 18, pw - 1, ph - 1], fill=(15, 15, 18))
    d3.text((4, ph - 16), "Grn=QwenBird | DashLime=SAM2 | Cyan=Head | YelO=QwenEye | MagX=MolmoEye", fill=(220, 220, 225), font=font_sm)
    card.paste(crop_ann, ((pw + gap) * 2, bh))

    dr.rectangle([0, bh, 82, bh + 18], fill=(15, 15, 18))
    dr.text((4, bh + 2), "1. FULL 3:2", fill=(230, 230, 235), font=font_sm)
    dr.rectangle([pw + gap, bh, pw + gap + 96, bh + 18], fill=(15, 15, 18))
    dr.text((pw + gap + 4, bh + 2), "2. RAW ZOOM", fill=(230, 230, 235), font=font_sm)

    im.close()
    return card


def main(argv: list[str] | None = None) -> int:
    import numpy as np
    from PIL import Image

    ap = argparse.ArgumentParser(description="Build provisional draft JSONL and render 3-panel audit sheets.")
    ap.add_argument("--img-dir", type=pathlib.Path, required=True)
    ap.add_argument("--results-dir", type=pathlib.Path, required=True, help="Output directory from still.pipeline.")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True, help="Directory for draft JSONL, cards, and sheets.")
    ap.add_argument("--manifest", type=pathlib.Path, default=None)
    ap.add_argument("--cards-per-sheet", type=int, default=5)
    ap.add_argument("--prefer-sam", action="store_true", help="Default provisional bird box to SAM2 when IoU>=0.55.")
    ap.add_argument("--no-render", action="store_true", help="Only write provisional_draft.jsonl and diagnostics.")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = build_provisional_records(args.img_dir, args.results_dir, args.manifest, prefer_sam=args.prefer_sam)
    (args.out_dir / "provisional_draft.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    if not args.no_render:
        sheets_dir = args.out_dir / "audit_sheets"
        cards_dir = args.out_dir / "audit_cards"
        sheets_dir.mkdir(parents=True, exist_ok=True)
        cards_dir.mkdir(parents=True, exist_ok=True)

        masks_npz: dict[str, Any] = {}
        npz_path = args.results_dir / "bird_masks_384x256.npz"
        if npz_path.exists():
            with np.load(npz_path) as zf:
                for k in zf.files:
                    masks_npz[k] = zf[k]

        font, font_sm = _load_fonts()
        cards = []
        for rec in records:
            c = render_card(rec, masks_npz, font, font_sm)
            c.save(cards_dir / f"{rec['image_id']}.jpg", quality=92)
            cards.append((rec["image_id"], c))

        per_sheet = max(1, int(args.cards_per_sheet))
        for si in range(0, len(cards), per_sheet):
            grp = cards[si : si + per_sheet]
            cw, ch = grp[0][1].width, grp[0][1].height
            gap_y = 8
            sheet = Image.new("RGB", (cw, len(grp) * ch + (len(grp) - 1) * gap_y), (12, 12, 14))
            for k, (_, c) in enumerate(grp):
                sheet.paste(c, (0, k * (ch + gap_y)))
            out_s = sheets_dir / f"audit_{si // per_sheet + 1:03d}_{grp[0][0]}_{grp[-1][0]}.jpg"
            sheet.save(out_s, quality=92)
        print(f"Rendered {len(cards)} cards and {(len(cards) + per_sheet - 1) // per_sheet} sheets -> {sheets_dir}")

    flagged = [r for r in records if r["flags"]]
    diag = {
        "total": len(records),
        "detected": sum(1 for r in records if r["birds"]),
        "flagged_count": len(flagged),
        "flagged_items": [{"id": r["image_id"], "split": r["split"], "scene": r["scene"], "flags": r["flags"]} for r in flagged],
    }
    (args.out_dir / "provisional_diag.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in diag.items() if k != "flagged_items"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
