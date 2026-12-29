#!/usr/bin/env python3
"""Resolve per-image human/VLM visual audit verdicts into final audited GT JSONL
and BM1000-compatible anchors JSON with strict geometric invariant checking.

Pure Python standard library for core verdict resolution, geometry validation,
and GT export; optional Pillow when ``--render-qc`` is passed to generate
Before-vs-After zoomed verification sheets.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Any

from .pipeline import SCORE_H, SCORE_W, box_area


def load_jsonl(p: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def clamp_box(b: list[float]) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in b]
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return [
        round(max(0.0, min(SCORE_W, x1)), 2),
        round(max(0.0, min(SCORE_H, y1)), 2),
        round(max(0.0, min(SCORE_W, x2)), 2),
        round(max(0.0, min(SCORE_H, y2)), 2),
    ]


def clamp_pt(pt: list[float]) -> list[float]:
    return [round(max(0.0, min(SCORE_W, float(pt[0]))), 2), round(max(0.0, min(SCORE_H, float(pt[1]))), 2)]


def box_union(a: list[float], b: list[float]) -> list[float]:
    return clamp_box([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])])


def resolve_bird(verdict_b: dict[str, Any], prov_b: dict[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
    """Resolve one bird's final geometry from a visual-audit verdict and provisional draft."""
    notes: list[str] = []

    bc = verdict_b["bird_choice"]
    if isinstance(bc, list) and len(bc) == 4:
        bird_box = clamp_box(bc)
        bird_src = "custom"
    elif bc == "sam2":
        if prov_b is None or prov_b.get("sam_bird_box") is None:
            raise ValueError("bird_choice='sam2' requires provisional sam_bird_box")
        bird_box = clamp_box(prov_b["sam_bird_box"])
        bird_src = "sam2"
    elif bc == "qwen":
        if prov_b is None or prov_b.get("qwen_bird_box") is None:
            raise ValueError("bird_choice='qwen' requires provisional qwen_bird_box")
        bird_box = clamp_box(prov_b["qwen_bird_box"])
        bird_src = "qwen"
    elif bc == "union":
        if prov_b is None or prov_b.get("qwen_bird_box") is None:
            raise ValueError("bird_choice='union' requires provisional qwen_bird_box")
        sb = prov_b.get("sam_bird_box") or prov_b["qwen_bird_box"]
        bird_box = box_union(prov_b["qwen_bird_box"], sb)
        bird_src = "union"
    else:
        raise ValueError(f"Unknown bird_choice: {bc!r}")

    hc = verdict_b["head_choice"]
    if hc == "none" or hc is None:
        head_box = None
        head_src = "none"
    elif hc == "keep":
        if prov_b is None:
            raise ValueError("head_choice='keep' requires provisional bird record")
        head_box = clamp_box(prov_b["head_box"]) if prov_b.get("head_box") is not None else None
        head_src = "qwen" if head_box is not None else "none"
    elif isinstance(hc, list) and len(hc) == 4:
        head_box = clamp_box(hc)
        head_src = "custom"
    else:
        raise ValueError(f"Unknown head_choice: {hc!r}")

    ec = verdict_b["eye_choice"]
    q_eyes = prov_b.get("qwen_eyes", []) if prov_b else []
    m_eyes = prov_b.get("molmo_eyes", []) if prov_b else []
    eye_pts: list[list[float]] = []
    if ec == "none" or ec is None:
        eye_pts = []
        eye_src = "none"
    elif ec == "qwen":
        if not q_eyes:
            raise ValueError("eye_choice='qwen' but qwen_eyes is empty")
        eye_pts = [clamp_pt(p) for p in q_eyes]
        eye_src = "qwen"
    elif ec == "molmo":
        if not m_eyes:
            raise ValueError("eye_choice='molmo' but molmo_eyes is empty")
        eye_pts = [clamp_pt(p) for p in m_eyes]
        eye_src = "molmo"
    elif ec == "avg":
        if not (q_eyes and m_eyes):
            raise ValueError(f"eye_choice='avg' requires both qwen_eyes and molmo_eyes")
        if len(q_eyes) == 1 and len(m_eyes) == 1:
            eye_pts = [clamp_pt([0.5 * (q_eyes[0][0] + m_eyes[0][0]), 0.5 * (q_eyes[0][1] + m_eyes[0][1])])]
        else:
            for qp in q_eyes:
                mp = min(m_eyes, key=lambda p: math.hypot(p[0] - qp[0], p[1] - qp[1]))
                eye_pts.append(clamp_pt([0.5 * (qp[0] + mp[0]), 0.5 * (qp[1] + mp[1])]))
        eye_src = "qwen_molmo_avg"
    elif isinstance(ec, list):
        if len(ec) == 2 and all(isinstance(v, (int, float)) for v in ec):
            eye_pts = [clamp_pt(ec)]
        else:
            eye_pts = [clamp_pt(p) for p in ec]
        eye_src = "custom"
    else:
        raise ValueError(f"Unknown eye_choice: {ec!r}")

    occ = str(verdict_b.get("eye_occluded_by", "none"))
    if eye_pts:
        occ = "none"
    elif head_box is None and occ == "none":
        occ = "head_hidden"

    # Strict geometric invariants
    bw, bh = bird_box[2] - bird_box[0], bird_box[3] - bird_box[1]
    if bw < 2.0 or bh < 2.0:
        notes.append(f"tiny_bird({bw:.1f}x{bh:.1f})")
    if head_box is not None:
        hr = box_area(head_box) / max(1e-6, box_area(bird_box))
        if hr > 0.65:
            notes.append(f"head_ratio_high({hr:.2f})")
        if hr < 0.025:
            notes.append(f"head_ratio_low({hr:.2f})")
        ov = max(
            bird_box[0] - head_box[0],
            bird_box[1] - head_box[1],
            head_box[2] - bird_box[2],
            head_box[3] - bird_box[3],
            0.0,
        )
        if ov > 2.0:
            notes.append(f"head_outside_bird({ov:.2f}px)")
        for ep in eye_pts:
            eov = max(
                head_box[0] - ep[0],
                head_box[1] - ep[1],
                ep[0] - head_box[2],
                ep[1] - head_box[3],
                0.0,
            )
            if eov > 1.2:
                notes.append(f"eye_outside_head({eov:.2f}px)")
    elif eye_pts:
        notes.append("eye_without_head")

    return (
        {
            "bird_idx": int(verdict_b.get("bird_idx", 0)),
            "bird_box": bird_box,
            "bird_box_source": bird_src,
            "head_box": head_box,
            "head_box_source": head_src,
            "eye_visible": len(eye_pts) > 0,
            "eye_points": eye_pts,
            "eye_source": eye_src,
            "eye_occluded_by": occ,
            "blur_state": prov_b.get("blur_state", "unknown") if prov_b else "unknown",
            "sam_polys_score": prov_b.get("sam_polys_score", []) if prov_b else [],
        },
        notes,
    )


def to_bm1000_anchor(rec: dict[str, Any]) -> dict[str, Any]:
    items = []
    b_idx = 0
    e_idx = 0
    for b in rec["birds"]:
        b_idx += 1
        items.append({"id": f"b{b_idx}", "kind": "bird", "box_xyxy": b["bird_box"]})
        if b["head_box"] is not None:
            items.append({"id": f"h{b_idx}", "kind": "head", "box_xyxy": b["head_box"]})
        for ep in b["eye_points"]:
            e_idx += 1
            items.append({"id": f"e{e_idx}", "kind": "eye", "point_xy": ep})
    return {
        "image_id": rec["image_id"],
        "split": rec.get("split", "custom"),
        "cohort": rec.get("scene", "unknown"),
        "presence": "present" if rec["birds"] else "absent",
        "items": items,
    }


def apply_verdicts(
    prov_rows: list[dict[str, Any]],
    verdict_rows: list[dict[str, Any]],
    overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    prov_map = {r["image_id"]: r for r in prov_rows}
    verdict_map = {r["image_id"]: r for r in verdict_rows}
    if set(prov_map) != set(verdict_map):
        missing = sorted(set(prov_map) - set(verdict_map))
        extra = sorted(set(verdict_map) - set(prov_map))
        raise ValueError(f"Verdict ID mismatch: missing={missing[:5]} extra={extra[:5]}")

    ov_map = overrides or {}
    final_rows: list[dict[str, Any]] = []
    anchors_dict: dict[str, dict[str, Any]] = {}
    geom_warnings: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "total": len(prov_rows),
        "present": 0,
        "absent": 0,
        "birds_total": 0,
        "heads_total": 0,
        "eyes_visible": 0,
        "bird_source_counts": {},
        "head_source_counts": {},
        "eye_source_counts": {},
        "eye_occ_counts": {},
    }

    for pr in prov_rows:
        iid = pr["image_id"]
        vr = dict(verdict_map[iid])
        if iid in ov_map:
            ov = ov_map[iid]
            if "birds" in ov:
                vr["birds"] = ov["birds"]
            if "status" in ov:
                vr["status"] = ov["status"]
            if "note" in ov:
                vr["note"] = (vr.get("note", "") + " | OVERRIDE: " + ov["note"]).strip(" |")

        pb_map = {int(b.get("bird_idx", idx)): b for idx, b in enumerate(pr.get("birds", []))}
        fbirds = []
        img_warns: list[str] = []
        for idx_vb, vb in enumerate(vr.get("birds", [])):
            fb, notes = resolve_bird(vb, pb_map.get(int(vb.get("bird_idx", idx_vb))))
            fbirds.append(fb)
            img_warns.extend(notes)

        if fbirds:
            stats["present"] += 1
        else:
            stats["absent"] += 1

        for fb in fbirds:
            stats["birds_total"] += 1
            if fb["head_box"] is not None:
                stats["heads_total"] += 1
            if fb["eye_visible"]:
                stats["eyes_visible"] += 1
            for key, fld in (
                ("bird_source_counts", "bird_box_source"),
                ("head_source_counts", "head_box_source"),
                ("eye_source_counts", "eye_source"),
                ("eye_occ_counts", "eye_occluded_by"),
            ):
                val = fb[fld]
                stats[key][val] = stats[key].get(val, 0) + 1

        rec = {
            "image_id": iid,
            "split": pr.get("split", "custom"),
            "scene": pr.get("scene", "unknown"),
            "size_bin": pr.get("size_bin", ""),
            "sha256": pr.get("sha256", ""),
            "rel_file": pr.get("rel_file", ""),
            "presence": "present" if fbirds else "absent",
            "audit_status": vr.get("status", "verified_ok"),
            "audit_note": vr.get("note", ""),
            "birds": fbirds,
        }
        final_rows.append(rec)
        anchors_dict[iid] = to_bm1000_anchor(rec)
        if img_warns:
            geom_warnings.append({"id": iid, "warnings": img_warns})

    report = {"stats": stats, "geom_warnings_count": len(geom_warnings), "geom_warnings": geom_warnings}
    return final_rows, anchors_dict, report


def render_before_after_qc(
    final_rows: list[dict[str, Any]],
    prov_map: dict[str, dict[str, Any]],
    img_dir: pathlib.Path,
    qc_dir: pathlib.Path,
    per_sheet: int = 6,
) -> list[pathlib.Path]:
    from PIL import Image, ImageDraw, ImageOps
    from .audit_sheets import _load_fonts

    qc_dir.mkdir(parents=True, exist_ok=True)
    font, font_sm = _load_fonts()
    pw, ph, bh, gap = 420, 280, 26, 4
    card_w, card_h = pw * 3 + gap * 2, bh + ph

    cards = []
    for rec in final_rows:
        if not rec["birds"]:
            continue
        iid = rec["image_id"]
        prov = prov_map[iid]
        rel = rec.get("rel_file") or prov.get("rel_file")
        im_path = (img_dir / rel) if rel else pathlib.Path(prov["img_path"])
        im = ImageOps.exif_transpose(Image.open(im_path)).convert("RGB")
        w, h = im.size

        all_boxes = [b["bird_box"] for b in rec["birds"]] + [pb["provisional_bird_box"] for pb in prov.get("birds", [])]
        xs1 = [b[0] * w / SCORE_W for b in all_boxes]
        ys1 = [b[1] * h / SCORE_H for b in all_boxes]
        xs2 = [b[2] * w / SCORE_W for b in all_boxes]
        ys2 = [b[3] * h / SCORE_H for b in all_boxes]
        ux1, uy1, ux2, uy2 = min(xs1), min(ys1), max(xs2), max(ys2)
        ucx, ucy = 0.5 * (ux1 + ux2), 0.5 * (uy1 + uy2)
        uw, uh = max(90.0, ux2 - ux1), max(60.0, uy2 - uy1)
        zh = min(float(h), max(220.0, uh * 2.3, uw * 2.3 * (2.0 / 3.0)))
        zw = zh * 1.5
        if zw > w:
            zw, zh = float(w), float(w) * (2.0 / 3.0)
        zx1 = max(0.0, min(w - zw, ucx - zw / 2.0))
        zy1 = max(0.0, min(h - zh, ucy - zh / 2.0))
        zx2, zy2 = zx1 + zw, zy1 + zh

        def to_z(pt_s: list[float]) -> tuple[float, float]:
            px, py = pt_s[0] * w / SCORE_W, pt_s[1] * h / SCORE_H
            return ((px - zx1) * pw / max(1.0, zx2 - zx1), (py - zy1) * ph / max(1.0, zy2 - zy1))

        def b2z(b_s: list[float]) -> list[float]:
            x1, y1 = to_z([b_s[0], b_s[1]])
            x2, y2 = to_z([b_s[2], b_s[3]])
            return [x1, y1, x2, y2]

        raw_crop = im.crop((int(round(zx1)), int(round(zy1)), int(round(zx2)), int(round(zy2)))).resize((pw, ph), Image.Resampling.BICUBIC)
        im.close()

        p_bef = raw_crop.copy()
        db = ImageDraw.Draw(p_bef)
        for pb in prov.get("birds", []):
            db.rectangle(b2z(pb["provisional_bird_box"]), outline=(180, 255, 80), width=2)
            if pb.get("head_box"):
                db.rectangle(b2z(pb["head_box"]), outline=(70, 190, 255), width=2)
            for ep in pb.get("qwen_eyes", []):
                ex, ey = to_z(ep)
                db.ellipse([ex - 4, ey - 4, ex + 4, ey + 4], outline=(255, 240, 40), width=2)
            for mp in pb.get("molmo_eyes", []):
                mx, my = to_z(mp)
                db.line([(mx - 4, my - 4), (mx + 4, my + 4)], fill=(255, 70, 220), width=2)
                db.line([(mx - 4, my + 4), (mx + 4, my - 4)], fill=(255, 70, 220), width=2)

        p_aft = raw_crop.copy()
        da = ImageDraw.Draw(p_aft)
        for fb in rec["birds"]:
            da.rectangle(b2z(fb["bird_box"]), outline=(50, 255, 110), width=2)
            if fb["head_box"]:
                da.rectangle(b2z(fb["head_box"]), outline=(40, 210, 255), width=2)
            for ep in fb["eye_points"]:
                ex, ey = to_z(ep)
                da.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], outline=(255, 240, 40), width=2)
                da.ellipse([ex - 1, ey - 1, ex + 1, ey + 1], fill=(255, 60, 60))

        card = Image.new("RGB", (card_w, card_h), (18, 20, 24))
        dr = ImageDraw.Draw(card)
        b0 = rec["birds"][0]
        dr.rectangle([0, 0, card_w - 1, bh - 1], fill=(24, 54, 42))
        bw_s = b0["bird_box"][2] - b0["bird_box"][0]
        bh_s = b0["bird_box"][3] - b0["bird_box"][1]
        title = (
            f"{iid} | B={b0['bird_box_source']}({bw_s:.1f}x{bh_s:.1f}) "
            f"H={b0['head_box_source']} E={b0['eye_source']}({b0['eye_occluded_by']})"
        )
        dr.text((6, 5), title[:145], fill=(245, 245, 248), font=font)
        card.paste(raw_crop, (0, bh))
        card.paste(p_bef, (pw + gap, bh))
        card.paste(p_aft, ((pw + gap) * 2, bh))
        for x0, lbl in ((0, "1. RAW ZOOM"), (pw + gap, "2. BEFORE"), ((pw + gap) * 2, "3. AFTER (Audited)")):
            dr.rectangle([x0, bh, x0 + 135, bh + 16], fill=(12, 12, 16))
            dr.text((x0 + 4, bh + 2), lbl, fill=(230, 230, 235), font=font_sm)
        cards.append((iid, card))

    out_paths = []
    for si in range(0, len(cards), per_sheet):
        grp = cards[si : si + per_sheet]
        cw, ch = grp[0][1].width, grp[0][1].height
        gy = 6
        sheet = Image.new("RGB", (cw, len(grp) * ch + (len(grp) - 1) * gy), (10, 10, 12))
        for k, (_, c) in enumerate(grp):
            sheet.paste(c, (0, k * (ch + gy)))
        op = qc_dir / f"qc_{si // per_sheet + 1:03d}_{grp[0][0]}_{grp[-1][0]}.jpg"
        sheet.save(op, quality=92)
        out_paths.append(op)
    return out_paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Apply visual audit verdicts and export final audited GT.")
    ap.add_argument("--draft", type=pathlib.Path, required=True, help="provisional_draft.jsonl from still.audit_sheets.")
    ap.add_argument("--verdicts", type=pathlib.Path, required=True, help="Per-image audit verdicts JSONL.")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--overrides", type=pathlib.Path, default=None, help="Optional JSON dict of per-image manual overrides.")
    ap.add_argument("--img-dir", type=pathlib.Path, default=None, help="Required when --render-qc is set.")
    ap.add_argument("--render-qc", action="store_true", help="Render Before/After zoomed QC sheets.")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prov_rows = load_jsonl(args.draft)
    verdict_rows = load_jsonl(args.verdicts)
    overrides = json.loads(args.overrides.read_text(encoding="utf-8")) if args.overrides and args.overrides.exists() else None
    final_rows, anchors_dict, report = apply_verdicts(prov_rows, verdict_rows, overrides)

    (args.out_dir / "final_gt.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "final_anchors.json").write_text(json.dumps(anchors_dict, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.render_qc:
        if args.img_dir is None:
            raise SystemExit("--img-dir is required when --render-qc is enabled")
        prov_map = {r["image_id"]: r for r in prov_rows}
        sheets = render_before_after_qc(final_rows, prov_map, args.img_dir, args.out_dir / "qc_sheets")
        print(f"Rendered {len(sheets)} Before/After QC sheets -> {args.out_dir / 'qc_sheets'}")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
