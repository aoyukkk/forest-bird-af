"""Forest-Bird Z8-Review-Style SVG Workbench for Benchmark 1000 v2-HQ (Qwen3-VL-32B + SAM 2.1 + Molmo3-8B).

Modelled directly on repo/forest-bird-af/src/forest_bird_annotator/web/z8-review.{html,css,js}:
  - 3-column full-viewport dark layout (Left queue & filters | Center vector SVG stage | Right items & geometry).
  - High-resolution original photo inside crisp 384x256 SVG coordinate space:
      * Smooth cursor-anchored mouse-wheel zoom (50% - 1600%) + Space/Middle-click drag pan + Fit (0).
      * Drag whole box interior to move, drag any of the 4 corners to resize, empty-space marquee multi-select.
      * Full Undo/Redo (Ctrl+Z / Ctrl+Y), Delete/Backspace batch delete, continuous B -> H -> E mode.
      * Exact numeric coordinate editor + per-item delete button on the right panel.
  - Strictly READ-ONLY on frozen Benchmark 1000/1500 v1 & prior human_decisions.completed_backup.json.
  - Saves every confirmed edit atomically to `<work-dir>/hq_review_decisions.json`.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import pathlib
import time
import urllib.parse
import zipfile
from typing import Any

import numpy as np
from PIL import Image

import os

HQ_DIR = pathlib.Path(os.environ.get("HQ_REVIEW_DIR", str(pathlib.Path.cwd() / "hq_review_work")))
RES_DIR = HQ_DIR / "results"
ANC_PATH = HQ_DIR / "gt_anchors_v2.json"
MAN_PATH = HQ_DIR / "upload_manifest.json"
AUD_PATH = HQ_DIR / "tri_model_audit.json"
HUMAN_V2_PATH = pathlib.Path(os.environ.get("HQ_HUMAN_V2_PATH", str(HQ_DIR / "human_decisions.json")))
DECISIONS_PATH = HQ_DIR / "hq_review_decisions.json"


def eye_pt(g: dict) -> list[float]:
    if g.get("point_xy"):
        return [round(float(g["point_xy"][0]), 2), round(float(g["point_xy"][1]), 2)]
    if g.get("center_xy"):
        return [round(float(g["center_xy"][0]), 2), round(float(g["center_xy"][1]), 2)]
    b = g["box_xyxy"]
    return [round(0.5 * (float(b[0]) + float(b[2])), 2), round(0.5 * (float(b[1]) + float(b[3])), 2)]


def dist(a: list[float], b: list[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class ReviewerState:
    def __init__(self) -> None:
        self.s1 = {json.loads(l)["image_id"]: json.loads(l) for l in (RES_DIR / "stage1_qwen_hq.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        self.s2 = {json.loads(l)["image_id"]: json.loads(l) for l in (RES_DIR / "stage2_sam2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        self.s3 = {json.loads(l)["image_id"]: json.loads(l) for l in (RES_DIR / "stage3_molmo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        self.anc = json.loads(ANC_PATH.read_text(encoding="utf-8"))
        hraw = json.loads(HUMAN_V2_PATH.read_text(encoding="utf-8")) if HUMAN_V2_PATH.exists() else {}
        self.hdec = hraw.get("decisions", hraw)
        self.aud = json.loads(AUD_PATH.read_text(encoding="utf-8"))
        self.man = json.loads(MAN_PATH.read_text(encoding="utf-8"))
        self.npz = np.load(RES_DIR / "bm1000_bird_masks_384x256.npz")

        self.zfs: list[zipfile.ZipFile] = []
        self.zip_idx: dict[str, tuple[zipfile.ZipFile, str]] = {}
        for zp in self.man["parts"]:
            zf = zipfile.ZipFile(zp)
            self.zfs.append(zf)
            for name in zf.namelist():
                if name.endswith(".jpg"):
                    self.zip_idx[pathlib.Path(name).stem] = (zf, name)

        self.decisions: dict[str, dict[str, Any]] = {}
        if DECISIONS_PATH.exists():
            try:
                self.decisions = json.loads(DECISIONS_PATH.read_text(encoding="utf-8"))
            except Exception:
                self.decisions = {}

        self.queue = self._build_queue()

    def _build_queue(self) -> dict[str, list[dict[str, Any]]]:
        t1: dict[str, list[str]] = {}
        for iid, r in sorted(self.s1.items()):
            nb_q = len(r["birds"])
            nb_g = sum(1 for g in self.anc.get(iid, {}).get("items", []) if g.get("kind") == "bird")
            if nb_q != nb_g:
                t1.setdefault(iid, []).append(f"鸟数 {nb_g}→{nb_q}")
        for x in self.aud["head_anom"]:
            t1.setdefault(x["image_id"], []).extend(x["reasons"])
        for x in self.aud["sam_low"]:
            t1.setdefault(x["image_id"], []).append(f"SAM_IoU={x['min_sam_iou']}")
        tab1 = [{"image_id": iid, "cohort": self.s1[iid]["cohort"], "reason": " | ".join(sorted(set(rs)))} for iid, rs in sorted(t1.items())]

        t2_map: dict[str, dict[str, Any]] = {}
        for x in self.aud["dual_agree_new_eye"]:
            t2_map[x["image_id"]] = {"image_id": x["image_id"], "cohort": self.s1[x["image_id"]]["cohort"], "reason": "32B+Molmo3 双确认新眼"}
        for iid in sorted(self.s1.keys()):
            if iid in self.hdec:
                continue
            q_eyes = [ep for b in self.s1[iid]["birds"] for ep in (b.get("eye_points_score") or [])]
            m_eyes = [ep for b in self.s3[iid]["birds"] for ep in (b.get("molmo_eyes_score") or [])]
            agreed = []
            for qe in q_eyes:
                for me in m_eyes:
                    if dist(qe, me) <= 4.0:
                        agreed.append([round(0.5 * (qe[0] + me[0]), 2), round(0.5 * (qe[1] + me[1]), 2)])
                        break
            g_eyes = [eye_pt(g) for g in self.anc.get(iid, {}).get("items", []) if g.get("kind") == "eye"]
            if agreed and g_eyes:
                max_sh = max(min(dist(a, ge) for a in agreed) for ge in g_eyes)
                if max_sh > 3.5:
                    t2_map[iid] = {"image_id": iid, "cohort": self.s1[iid]["cohort"], "reason": f"32B+Molmo3 双确认眼位偏移 {max_sh:.1f}px"}
        tab2 = [t2_map[k] for k in sorted(t2_map.keys())]

        tab3 = [
            {"image_id": x["image_id"], "cohort": self.s1[x["image_id"]]["cohort"], "reason": "Molmo3 单独发现疑似漏眼"}
            for x in sorted(self.aud["molmo_only_new_eye"], key=lambda z: z["image_id"])
        ]

        tab4 = [
            {"image_id": iid, "cohort": self.s1[iid]["cohort"], "reason": "困难遮挡/极小鸟召回锚点抽检"}
            for iid, _ in sorted(self.aud["recall_imgs"])
        ]

        tab_all = [
            {"image_id": iid, "cohort": self.s1[iid]["cohort"], "reason": "全量 1000 图浏览"}
            for iid in sorted(self.s1.keys())
        ]

        return {
            "box_anomalies": tab1,
            "eye_consensus": tab2,
            "eye_molmo": tab3,
            "recall_anchors": tab4,
            "all_1000": tab_all,
        }

    def default_item_payload(self, iid: str) -> dict[str, Any]:
        r1 = self.s1[iid]
        r2 = self.s2[iid]
        r3 = self.s3[iid]
        g_items = self.anc.get(iid, {}).get("items", [])

        v1_birds = [g["box_xyxy"] for g in g_items if g.get("kind") == "bird" and g.get("box_xyxy")]
        v1_heads = [g["box_xyxy"] for g in g_items if g.get("kind") == "head" and g.get("box_xyxy")]
        v2_eyes = [eye_pt(g) for g in g_items if g.get("kind") == "eye"]

        hq_birds = []
        hq_heads = []
        q_eyes = []
        m_eyes = []
        for b1, b2, b3 in zip(r1["birds"], r2["birds"], r3["birds"]):
            bb = b2["sam_bbox_score"] if (b2.get("sam_bbox_score") and b2.get("sam_vs_qwen_iou", 0) >= 0.45) else b1["bird_box_score"]
            hq_birds.append([round(float(v), 2) for v in bb])
            if b1.get("head_box_score") is not None:
                hq_heads.append([round(float(v), 2) for v in b1["head_box_score"]])
            for ep in (b1.get("eye_points_score") or []):
                q_eyes.append([round(float(ep[0]), 2), round(float(ep[1]), 2)])
            for ep in (b3.get("molmo_eyes_score") or []):
                m_eyes.append([round(float(ep[0]), 2), round(float(ep[1]), 2)])

        agreed = []
        for qe in q_eyes:
            for me in m_eyes:
                if dist(qe, me) <= 4.0:
                    agreed.append([round(0.5 * (qe[0] + me[0]), 2), round(0.5 * (qe[1] + me[1]), 2)])
                    break

        saved = self.decisions.get(iid)
        cur_birds = saved["birds"] if saved else hq_birds
        cur_heads = saved["heads"] if saved else hq_heads
        cur_eyes = saved["eyes"] if saved else v2_eyes

        return {
            "image_id": iid,
            "cohort": r1["cohort"],
            "packed_wh": r1.get("packed_wh", [1536, 1024]),
            "human_v2_eye_verified": iid in self.hdec,
            "saved": saved is not None,
            "saved_action": saved.get("action") if saved else None,
            "notes": saved.get("notes", "") if saved else "",
            "cur": {"birds": cur_birds, "heads": cur_heads, "eyes": cur_eyes},
            "hq_default": {"birds": hq_birds, "heads": hq_heads, "eyes": v2_eyes},
            "refs": {
                "v1_birds": v1_birds,
                "v1_heads": v1_heads,
                "v2_eyes": v2_eyes,
                "qwen32b_eyes": q_eyes,
                "molmo3_eyes": m_eyes,
                "agreed_eyes": agreed,
            },
        }

    def render_image_jpeg(self, iid: str, show_mask: bool = False) -> bytes:
        zf, name = self.zip_idx[iid]
        raw = zf.read(name)
        if not show_mask:
            return raw
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size
        b2 = self.s2[iid]["birds"]
        acc = np.zeros((256, 384), dtype=bool)
        for bi in range(len(b2)):
            k = f"{iid}_b{bi}"
            if k in self.npz.files:
                acc |= np.unpackbits(self.npz[k])[: 256 * 384].reshape(256, 384).astype(bool)
        if acc.any():
            m_img = Image.fromarray((acc.astype(np.uint8) * 58)).resize((w, h), Image.Resampling.BILINEAR)
            ov = Image.new("RGBA", (w, h), (119, 219, 165, 0))
            ov.putalpha(m_img)
            im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    def save_decision(self, payload: dict[str, Any]) -> None:
        iid = payload["image_id"]
        self.decisions[iid] = {
            "image_id": iid,
            "birds": [[round(float(v), 2) for v in b] for b in payload.get("birds", [])],
            "heads": [[round(float(v), 2) for v in h] for h in payload.get("heads", [])],
            "eyes": [[round(float(v), 2) for v in e] for e in payload.get("eyes", [])],
            "action": payload.get("action", "confirmed"),
            "notes": str(payload.get("notes", "")),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        tmp = DECISIONS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.decisions, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(DECISIONS_PATH)


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>林鸟品牌中立复核台 · Benchmark 1000 v2-HQ</title>
<style>
:root{color-scheme:dark;--bg:#121820;--panel:#1b242f;--line:#334252;--text:#e5edf4;--muted:#9eafbd;--accent:#8fd5c5}
*{box-sizing:border-box}
body{margin:0;font:14px/1.5 system-ui,"Microsoft YaHei",sans-serif;background:var(--bg);color:var(--text);overflow-x:hidden}
button,input,select,textarea{font:inherit;color:inherit}
button{cursor:pointer;border:1px solid #485b6d;background:#263544;border-radius:6px;padding:6px 10px;white-space:nowrap}
button:hover{background:#354c5c}
button:disabled{opacity:.4;cursor:default}
button.active{border-color:var(--accent);color:var(--accent);background:#26443f}
button.primary{color:#102e29;background:#9bd9c8;font-weight:700;border-color:#c6eee0}
button.primary:hover{background:#b4e6d8}
button.warn-btn{border-color:#b45309;background:#451a03;color:#fde68a}
button.warn-btn:hover{background:#78350f}
button.danger{border-color:#991b1b;background:#3f1515;color:#fecaca}
button.danger:hover{background:#7f1d1d}
input,select,textarea{background:#111a23;border:1px solid #405263;border-radius:5px;padding:6px 8px;min-width:0}
input[type=checkbox]{accent-color:var(--accent)}
textarea{resize:vertical;width:100%}

header{min-height:60px;padding:10px 18px;display:flex;gap:14px;align-items:center;border-bottom:1px solid var(--line);flex-wrap:wrap;background:#161f29}
.brand{display:flex;gap:9px;align-items:center}
.brand>span{font-size:26px;color:var(--accent)}
.brand strong{display:block;font-size:17px}
.brand small{font-size:10px;letter-spacing:1.2px;color:var(--muted)}
.tab-pills{display:flex;gap:6px;flex-wrap:wrap}
.tab-pills button{font-size:12px;padding:5px 10px}
#progress{margin-left:auto;font-size:13px;color:var(--muted)}
#saveState{font-size:12px;color:var(--accent);min-width:74px;text-align:right}

main{display:grid;grid-template-columns:215px minmax(480px,1fr) 290px;height:calc(100vh - 61px)}
.queue{border-right:1px solid var(--line);padding:12px;display:flex;flex-direction:column;gap:8px;overflow:hidden;background:#151d26}
.queue>input,.queue>select{width:100%}
#queueCount{font-size:12px;color:var(--muted)}
#queue{display:flex;flex-direction:column;gap:4px;overflow-y:auto;flex:1;padding-right:2px}
#queue button{display:flex;justify-content:space-between;align-items:center;text-align:left;padding:7px 9px;font-size:13px;width:100%}
#queue small{font-size:11px;color:var(--muted)}
#queue button.done small{color:#77dba5}

.work{padding:12px 16px;min-width:0;display:flex;flex-direction:column;overflow:hidden}
.title-row{display:flex;gap:8px;align-items:center;margin-bottom:6px;flex-wrap:wrap}
.title-row>div{margin-right:auto}
h1{font-size:20px;margin:0;display:inline-flex;align-items:center;gap:8px}
#imageMeta{font-size:12px;color:var(--muted)}
.notice{border:1px solid #9a7850;background:#35291c;padding:6px 10px;margin-bottom:6px;border-radius:6px;font-size:12px;color:#fde68a}
.toolbar,.viewbar,.actions{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.toolbar{padding:7px 0;border-top:1px solid var(--line)}
.toolbar button{font-size:12px;padding:5px 9px}
.viewbar{font-size:12px;padding:5px 0 7px}
.viewbar label{display:flex;align-items:center;gap:4px;cursor:pointer}
.viewbar button{font-size:12px;padding:4px 8px}

#stage{position:relative;flex:1;min-height:260px;background:#090e13;border:1px solid #3c5061;border-radius:7px;overflow:hidden}
#canvas{width:100%;height:100%;touch-action:none;user-select:none;outline:none;display:block}
.canvas-footer{font-size:11px;color:var(--muted);display:flex;justify-content:space-between;padding:5px 0}
.bottom{margin-top:4px;background:#1b2731;border:1px solid #3b5264;border-radius:8px;padding:8px 12px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
#decisionPreview{font-size:12px;color:var(--accent)}

.properties{padding:14px 12px;border-left:1px solid var(--line);background:#17212b;overflow-y:auto;display:flex;flex-direction:column;gap:10px}
.properties h2{font-size:15px;margin:0}
.properties h3{font-size:13px;margin:4px 0 0;color:var(--muted)}
.pill{display:inline-block;padding:2px 7px;border:1px solid #4d6478;border-radius:10px;margin:0 4px 4px 0;font-size:11px}
.pill.ok{border-color:#2e7d5b;background:#14382a;color:#9ef0c8}
.pill.warn{border-color:#9a7850;background:#3d3123;color:#fde68a}
#items{display:flex;flex-direction:column;gap:4px;max-height:240px;overflow-y:auto}
.item-row{display:flex;gap:4px;align-items:center}
.item-row .sel-btn{flex:1;text-align:left;font-size:12px;padding:6px 8px;overflow:hidden;text-overflow:ellipsis}
.item-row .del-btn{padding:5px 8px;font-size:12px;color:#fda4af;border-color:#7f1d1d;background:#2f1417}
.item-row .del-btn:hover{background:#7f1d1d;color:#fff}
.geometry-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:6px}
.geometry-grid label{font-size:11px;color:var(--muted);display:flex;flex-direction:column;gap:2px}
.geometry-grid input{width:100%;font-size:12px;padding:4px 6px}
.shape{cursor:move}
.handle{cursor:nwse-resize}
#toast{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);z-index:20;background:#26443f;padding:9px 16px;border:1px solid var(--accent);border-radius:7px;font-size:13px;color:#e5edf4}
#toast[hidden]{display:none}
.muted{color:var(--muted)}
.small{font-size:12px}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>◈</span>
    <div><strong>林鸟品牌中立复核台</strong><small>BENCHMARK 1000 v2-HQ · 32B + SAM 2.1 + MOLMO3</small></div>
  </div>
  <div class="tab-pills" id="tabs"></div>
  <div id="progress">—</div>
  <span id="saveState">就绪</span>
</header>

<main>
  <aside class="queue">
    <input id="search" placeholder="搜索编号，如 0139" oninput="renderQueue()" />
    <select id="filter" onchange="renderQueue()">
      <option value="all">全部</option>
      <option value="todo">仅未确认</option>
      <option value="done">仅已确认</option>
    </select>
    <div id="queueCount"></div>
    <div id="queue"></div>
  </aside>

  <section class="work">
    <div class="title-row">
      <div>
        <h1 id="imageTitle">—</h1>
        <div id="imageMeta">—</div>
      </div>
      <button onclick="navigate(-1)">← 上一张</button>
      <button onclick="navigate(1)">下一张 →</button>
      <button onclick="nextUndecided()">下一个未审 (U)</button>
    </div>
    <div id="notice" class="notice" hidden></div>

    <div class="toolbar">
      <button data-tool="select" class="active" onclick="setTool('select')">V 选择 / 调框</button>
      <button data-tool="pan" onclick="setTool('pan')">移动画面</button>
      <button data-tool="bird" onclick="setTool('bird')">B 鸟框</button>
      <button data-tool="head" onclick="setTool('head')">H 头框</button>
      <button data-tool="eye" onclick="setTool('eye')">E 眼点</button>
      <button id="deleteBtn" onclick="removeSelected()">删除选中 (Del)</button>
      <button id="clearBtn" onclick="clearAll()">清空所有框</button>
      <button id="undoBtn" onclick="undo()">撤销 (Ctrl+Z)</button>
      <button id="redoBtn" onclick="redo()">重做 (Ctrl+Y)</button>
    </div>

    <div class="viewbar">
      <label><input id="showShapes" type="checkbox" checked onchange="renderCanvas()">显示当前标注</label>
      <label><input id="showMask" type="checkbox" onchange="reloadImg()">SAM 2.1 掩码</label>
      <label><input id="showRefs" type="checkbox" checked onchange="renderCanvas()">32B/Molmo3 眼点参考</label>
      <label><input id="showV1" type="checkbox" onchange="renderCanvas()">叠加旧 v1 框</label>
      <label><input id="continuous" type="checkbox" checked>连续标注 B→H→E</label>
      <button onclick="zoom(1.3)" title="缩小">−</button>
      <button onclick="zoom(1/1.3)" title="放大">＋</button>
      <button onclick="zoomToTarget()" title="放大到鸟头/眼">聚焦鸟头 (Z)</button>
      <button onclick="fit()" title="适应全图">适应全图 (0)</button>
      <span id="zoomText" class="muted">100%</span>
    </div>

    <div id="stage">
      <svg id="canvas" viewBox="0 0 384 256" preserveAspectRatio="xMidYMid meet" tabindex="0">
        <image id="canvasImage" x="0" y="0" width="384" height="256" preserveAspectRatio="none"></image>
        <g id="refLayer" pointer-events="none"></g>
        <g id="shapes"></g>
        <g id="preview" pointer-events="none"></g>
      </svg>
    </div>

    <div class="canvas-footer">
      <span>拖动框体移动、拖四角缩放、空白拖框多选；<b>滚轮以光标为中心缩放</b>，<b>空格拖动平移</b>；Delete 删除，Ctrl+Z 撤销，Enter 确认并下一张。</span>
      <span id="coordinates">—</span>
    </div>

    <div class="bottom">
      <div id="decisionPreview">—</div>
      <div class="actions">
        <button class="warn-btn" onclick="applySuggestedEye()">套用 32B/M3 建议眼 (M)</button>
        <button onclick="restoreDefault()">恢复 HQ 初稿 (R)</button>
        <button class="danger" onclick="confirmNoBird()">确认无鸟</button>
        <button class="primary" onclick="confirmAndNext()">确认并下一张 ⏎</button>
      </div>
    </div>
  </section>

  <aside class="properties">
    <h2>本图信息</h2>
    <div id="summary"></div>
    <h3>框与眼点（点 × 直接删除）</h3>
    <div id="items"></div>
    <div id="geometry"></div>
    <label class="small muted">备注
      <textarea id="notes" rows="3" placeholder="如：原图自带相机红框、补标第二只鸟…" oninput="S.notes=this.value"></textarea>
    </label>
    <p class="muted small" style="margin:0;line-height:1.55">
      颜色说明：<span style="color:#4ade80">■ 绿=鸟身</span> · <span style="color:#70bfff">■ 蓝=鸟头</span> · <span style="color:#ffd974">⊕ 黄=当前眼</span><br/>
      参考图层：<span style="color:#fde047">○ 32B眼</span> · <span style="color:#22d3ee">• Molmo3眼</span> · <span style="color:#f87171">＋ v2旧眼</span><br/>
      注：若原图里自带相机实拍红框（如截图投稿），属于图片本身像素，不可编辑也不影响标注。
    </p>
  </aside>
</main>
<div id="toast" hidden></div>

<script>
"use strict";
const $ = id => document.getElementById(id);
const clone = x => JSON.parse(JSON.stringify(x));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

const TAB_NAMES = {
  box_anomalies: "1. 框/鸟数异常",
  eye_consensus: "2. 32B+M3双确认眼",
  eye_molmo: "3. Molmo3补眼",
  recall_anchors: "4. 困难召回抽检",
  all_1000: "全量1000"
};

const COLORS = { bird: "#4ade80", head: "#70bfff", eye: "#ffd974" };

const S = {
  queue: {},
  decided: new Set(),
  tab: "box_anomalies",
  filtered: [],
  id: null,
  reason: "",
  raw: null,
  items: [], // [{id, kind:'bird'|'head'|'eye', box_xyxy:[...]|null, point_xy:[...]|null}]
  nextId: 1,
  notes: "",
  selected: new Set(),
  tool: "select",
  view: { x: 0, y: 0, w: 384, h: 256 },
  undo: [],
  redo: [],
  gesture: null,
  space: false,
  dirty: false
};

let toastTimer = null;
function toast(msg) {
  $("toast").textContent = msg;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 2600);
}

function svgEl(tag, attrs, parent) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, String(v));
  if (parent) parent.append(e);
  return e;
}

function packToItems(cur) {
  let seq = 1;
  const out = [];
  for (const b of (cur.birds || [])) out.push({ id: "b" + (seq++), kind: "bird", box_xyxy: b.slice(), point_xy: null });
  for (const h of (cur.heads || [])) out.push({ id: "h" + (seq++), kind: "head", box_xyxy: h.slice(), point_xy: null });
  for (const e of (cur.eyes || [])) out.push({ id: "e" + (seq++), kind: "eye", box_xyxy: null, point_xy: e.slice() });
  S.nextId = seq;
  return out;
}

function itemsToPayload() {
  return {
    birds: S.items.filter(x => x.kind === "bird" && x.box_xyxy).map(x => x.box_xyxy),
    heads: S.items.filter(x => x.kind === "head" && x.box_xyxy).map(x => x.box_xyxy),
    eyes: S.items.filter(x => x.kind === "eye" && x.point_xy).map(x => x.point_xy)
  };
}

function pushUndo() {
  S.undo.push(clone(S.items));
  if (S.undo.length > 100) S.undo.shift();
  S.redo = [];
  S.dirty = true;
}

function edit(fn) {
  pushUndo();
  fn();
  renderAll();
}

function undo() {
  if (!S.undo.length) return;
  S.redo.push(clone(S.items));
  S.items = S.undo.pop();
  S.selected.clear();
  S.dirty = true;
  renderAll();
}

function redo() {
  if (!S.redo.length) return;
  S.undo.push(clone(S.items));
  S.items = S.redo.pop();
  S.selected.clear();
  S.dirty = true;
  renderAll();
}

async function init() {
  const r = await fetch("/api/queue");
  const d = await r.json();
  S.queue = d.queue;
  S.decided = new Set(d.decided_ids || []);
  renderTabs();
  renderQueue();
  if (S.filtered.length) await load(S.filtered[0].image_id);
}

function renderTabs() {
  const el = $("tabs");
  el.replaceChildren();
  let coreTotal = 0, coreDone = 0;
  for (const [k, label] of Object.entries(TAB_NAMES)) {
    const arr = S.queue[k] || [];
    const done = arr.filter(x => S.decided.has(x.image_id)).length;
    if (k !== "all_1000") { coreTotal += arr.length; coreDone += done; }
    const b = document.createElement("button");
    b.className = k === S.tab ? "active" : "";
    b.textContent = k === "all_1000" ? `${label}` : `${label} (${done}/${arr.length})`;
    b.onclick = () => { S.tab = k; renderTabs(); renderQueue(); if (S.filtered.length) load(S.filtered[0].image_id); };
    el.append(b);
  }
  $("progress").textContent = `重点异常已确认 ${coreDone} / ${coreTotal}`;
}

function renderQueue() {
  const q = $("search").value.trim().toLowerCase();
  const flt = $("filter").value;
  const arr = S.queue[S.tab] || [];
  S.filtered = arr.filter(r => {
    const okQ = !q || r.image_id.toLowerCase().includes(q) || (r.reason || "").toLowerCase().includes(q);
    const done = S.decided.has(r.image_id);
    const okF = flt === "all" || (flt === "todo" && !done) || (flt === "done" && done);
    return okQ && okF;
  });
  $("queueCount").textContent = `显示 ${Math.min(200, S.filtered.length)} / ${S.filtered.length} 张`;
  const box = $("queue");
  box.replaceChildren();
  for (const r of S.filtered.slice(0, 200)) {
    const done = S.decided.has(r.image_id);
    const b = document.createElement("button");
    b.className = (r.image_id === S.id ? "active " : "") + (done ? "done" : "");
    b.innerHTML = `<span>${r.image_id}</span><small>${done ? "✓ 已确认" : "待审"}</small>`;
    b.onclick = () => load(r.image_id);
    box.append(b);
  }
}

async function load(iid) {
  const resp = await fetch(`/api/item?id=${encodeURIComponent(iid)}`);
  if (!resp.ok) { toast("找不到图片 " + iid); return; }
  S.raw = await resp.json();
  S.id = iid;
  const entry = (S.queue[S.tab] || []).find(x => x.image_id === iid);
  S.reason = entry ? entry.reason : "直接查看";
  S.items = packToItems(S.raw.cur);
  S.notes = S.raw.notes || "";
  S.selected.clear();
  S.undo = [];
  S.redo = [];
  S.dirty = false;
  S.view = { x: 0, y: 0, w: 384, h: 256 };
  setTool("select");
  reloadImg();
  renderQueue();
  renderAll();
  // Auto-scroll active item into view
  const actBtn = $("queue").querySelector("button.active");
  if (actBtn) actBtn.scrollIntoView({ block: "nearest" });
}

function reloadImg() {
  if (!S.id) return;
  const m = $("showMask").checked ? 1 : 0;
  $("canvasImage").setAttribute("href", `/api/img?id=${encodeURIComponent(S.id)}&mask=${m}&v=${Date.now()}`);
}

function setTool(t) {
  S.tool = t;
  document.querySelectorAll("[data-tool]").forEach(b => b.classList.toggle("active", b.dataset.tool === t));
  renderCanvas();
}

function fit() {
  S.view = { x: 0, y: 0, w: 384, h: 256 };
  renderCanvas();
}

function zoom(factor, pivot) {
  const old = S.view;
  const p = pivot || { x: old.x + old.w / 2, y: old.y + old.h / 2 };
  const w = clamp(old.w * factor, 24, 576);
  const ratio = w / old.w;
  S.view = {
    x: p.x - (p.x - old.x) * ratio,
    y: p.y - (p.y - old.y) * ratio,
    w,
    h: w * 2 / 3
  };
  renderCanvas();
}

function zoomToTarget() {
  if (!S.raw) return;
  if (S.view.w < 260) { fit(); return; }
  const r = S.raw.refs;
  const curEyes = S.items.filter(x => x.kind === "eye" && x.point_xy).map(x => x.point_xy);
  const curHeads = S.items.filter(x => x.kind === "head" && x.box_xyxy).map(x => x.box_xyxy);
  const curBirds = S.items.filter(x => x.kind === "bird" && x.box_xyxy).map(x => x.box_xyxy);
  let cx = 192, cy = 128, w = 96;
  const pts = curEyes.length ? curEyes : (r.agreed_eyes.length ? r.agreed_eyes : (r.molmo3_eyes.length ? r.molmo3_eyes : r.qwen32b_eyes));
  if (pts.length) {
    cx = pts[0][0]; cy = pts[0][1]; w = 84;
  } else if (curHeads.length) {
    const b = curHeads[0]; cx = (b[0]+b[2])/2; cy = (b[1]+b[3])/2; w = clamp(Math.max(b[2]-b[0], b[3]-b[1]) * 3.5, 64, 220);
  } else if (curBirds.length) {
    const b = curBirds[0]; cx = (b[0]+b[2])/2; cy = (b[1]+b[3])/2; w = clamp(Math.max(b[2]-b[0], b[3]-b[1]) * 2.0, 80, 280);
  }
  const h = w * 2 / 3;
  S.view = { x: clamp(cx - w/2, 0, 384 - w), y: clamp(cy - h/2, 0, 256 - h), w, h };
  renderCanvas();
}

function renderCanvas() {
  const refG = $("refLayer"), shpG = $("shapes");
  refG.replaceChildren();
  shpG.replaceChildren();
  const scale = S.view.w / 384; // keep stroke width constant visually regardless of zoom!
  const sw = Math.max(0.18, 0.75 * scale);

  if (S.raw) {
    // Optional Old v1 boxes
    if ($("showV1").checked) {
      for (const b of S.raw.refs.v1_birds) {
        svgEl("rect", { x: b[0], y: b[1], width: b[2]-b[0], height: b[3]-b[1], fill: "none", stroke: "#f472b6", "stroke-width": sw, "stroke-dasharray": `${3*scale} ${2*scale}` }, refG);
      }
      for (const h of S.raw.refs.v1_heads) {
        svgEl("rect", { x: h[0], y: h[1], width: h[2]-h[0], height: h[3]-h[1], fill: "none", stroke: "#fb923c", "stroke-width": sw * 0.85, "stroke-dasharray": `${2*scale} ${2*scale}` }, refG);
      }
    }
    // Optional 32B / Molmo3 / v2 eye reference markers
    if ($("showRefs").checked) {
      const rCross = 3.2 * scale;
      for (const e of S.raw.refs.v2_eyes) {
        svgEl("path", { d: `M${e[0]-rCross} ${e[1]}H${e[0]+rCross} M${e[0]} ${e[1]-rCross}V${e[1]+rCross}`, stroke: "#f87171", "stroke-width": sw * 0.9 }, refG);
      }
      for (const e of S.raw.refs.qwen32b_eyes) {
        svgEl("circle", { cx: e[0], cy: e[1], r: 3.3 * scale, fill: "none", stroke: "#fde047", "stroke-width": sw * 0.95 }, refG);
      }
      for (const e of S.raw.refs.molmo3_eyes) {
        svgEl("circle", { cx: e[0], cy: e[1], r: 1.5 * scale, fill: "#22d3ee" }, refG);
      }
    }
  }

  // Editable vector shapes (draw birds -> heads -> eyes so eyes/heads are easiest to click on top!)
  if ($("showShapes").checked) {
    const ordered = [
      ...S.items.filter(x => x.kind === "bird"),
      ...S.items.filter(x => x.kind === "head"),
      ...S.items.filter(x => x.kind === "eye")
    ];
    for (const it of ordered) {
      const col = COLORS[it.kind] || "#fff";
      const isSel = S.selected.has(it.id);
      const g = svgEl("g", { "data-id": it.id, class: "shape" }, shpG);
      if (it.box_xyxy) {
        const [x1, y1, x2, y2] = it.box_xyxy;
        // Dark outer halo for contrast over bright foliage
        svgEl("rect", { x: x1, y: y1, width: x2-x1, height: y2-y1, fill: "transparent", stroke: "#0b1120", "stroke-width": sw * (isSel ? 2.6 : 1.7), "pointer-events": "none" }, g);
        // Clickable & draggable box (interior transparent with pointer-events=all OR stroke clickable!)
        svgEl("rect", { x: x1, y: y1, width: x2-x1, height: y2-y1, fill: isSel ? col : "transparent", "fill-opacity": isSel ? 0.12 : 0, stroke: isSel ? "#ffffff" : col, "stroke-width": sw * (isSel ? 1.5 : 1.0), "pointer-events": "all" }, g);
        if (isSel && S.selected.size === 1) {
          const hs = 2.6 * scale;
          [[x1,y1],[x2,y1],[x2,y2],[x1,y2]].forEach(([hx, hy], idx) => {
            svgEl("rect", { x: hx - hs/2, y: hy - hs/2, width: hs, height: hs, fill: "#121820", stroke: col, "stroke-width": sw * 0.9, "data-handle": idx, "data-id": it.id, class: "handle" }, g);
          });
        }
      } else if (it.point_xy) {
        const [ex, ey] = it.point_xy;
        svgEl("circle", { cx: ex, cy: ey, r: 5.5 * scale, fill: "transparent", "pointer-events": "all" }, g);
        svgEl("circle", { cx: ex, cy: ey, r: 2.4 * scale, fill: "none", stroke: "#0b1120", "stroke-width": sw * 2.1, "pointer-events": "none" }, g);
        svgEl("circle", { cx: ex, cy: ey, r: 2.4 * scale, fill: "none", stroke: isSel ? "#ffffff" : col, "stroke-width": sw * 1.2, "pointer-events": "none" }, g);
        const cr = 4.2 * scale;
        svgEl("path", { d: `M${ex-cr} ${ey}h${1.8*scale} M${ex+2.4*scale} ${ey}h${1.8*scale} M${ex} ${ey-cr}v${1.8*scale} M${ex} ${ey+2.4*scale}v${1.8*scale}`, stroke: isSel ? "#ffffff" : col, "stroke-width": sw * 0.9, "pointer-events": "none" }, g);
      }
    }
  }

  $("canvas").setAttribute("viewBox", `${S.view.x} ${S.view.y} ${S.view.w} ${S.view.h}`);
  $("zoomText").textContent = `${Math.round(384 / S.view.w * 100)}%`;
  $("canvas").style.cursor = (S.space || S.tool === "pan") ? "grab" : (S.tool === "select" ? "default" : "crosshair");
}

function renderAll() {
  if (!S.raw) return;
  const idx = S.filtered.findIndex(x => x.image_id === S.id);
  $("imageTitle").textContent = S.id;
  $("imageMeta").textContent = `${S.raw.cohort} · 第 ${idx >= 0 ? idx + 1 : "-"}/${S.filtered.length} 张 · 原图 ${S.raw.packed_wh[0]}×${S.raw.packed_wh[1]}`;
  $("saveState").textContent = S.dirty ? "未保存修改" : (S.decided.has(S.id) ? "已确认保存" : "未确认");
  const nEl = $("notice");
  nEl.hidden = !S.reason;
  nEl.textContent = `复核提示：${S.reason}`;

  const nb = S.items.filter(x => x.kind === "bird").length;
  const nh = S.items.filter(x => x.kind === "head").length;
  const ne = S.items.filter(x => x.kind === "eye").length;
  $("decisionPreview").textContent = `当前：鸟 ${nb} · 头 ${nh} · 眼 ${ne}   |   32B 眼=${S.raw.refs.qwen32b_eyes.length} · Molmo3 眼=${S.raw.refs.molmo3_eyes.length}`;

  $("summary").innerHTML =
    `<span class="pill ${S.decided.has(S.id) ? 'ok' : 'warn'}">${S.decided.has(S.id) ? '已确认' : '待复核'}</span>` +
    `<span class="pill">${S.raw.cohort}</span>` +
    (S.raw.human_v2_eye_verified ? `<span class="pill ok">v2眼已人审</span>` : `<span class="pill warn">v1原眼</span>`);

  if (document.activeElement !== $("notes")) $("notes").value = S.notes;

  // Render editable items list with direct × delete button!
  const listEl = $("items");
  listEl.replaceChildren();
  for (const it of S.items) {
    const row = document.createElement("div");
    row.className = "item-row";
    const btn = document.createElement("button");
    btn.className = "sel-btn" + (S.selected.has(it.id) ? " active" : "");
    btn.style.borderLeft = `3px solid ${COLORS[it.kind]}`;
    const kzh = { bird: "鸟身", head: "鸟头", eye: "鸟眼" }[it.kind];
    const coords = it.box_xyxy ? it.box_xyxy.map(v => v.toFixed(1)).join(", ") : it.point_xy.map(v => v.toFixed(1)).join(", ");
    btn.textContent = `${it.id} · ${kzh} [${coords}]`;
    btn.onclick = () => { S.selected = new Set([it.id]); renderAll(); };
    const del = document.createElement("button");
    del.className = "del-btn";
    del.textContent = "×";
    del.title = "删除该项";
    del.onclick = () => edit(() => { S.items = S.items.filter(x => x.id !== it.id); S.selected.delete(it.id); });
    row.append(btn, del);
    listEl.append(row);
  }

  // Exact numeric geometry editor for single selection
  const geo = $("geometry");
  if (!geo.contains(document.activeElement)) {
    geo.replaceChildren();
    if (S.selected.size === 1) {
      const selId = [...S.selected][0];
      const it = S.items.find(x => x.id === selId);
      if (it) {
        const vals = it.box_xyxy || it.point_xy;
        const lbls = it.box_xyxy ? ["x1", "y1", "x2", "y2"] : ["x", "y"];
        const grid = document.createElement("div");
        grid.className = "geometry-grid";
        vals.forEach((v, i) => {
          const lb = document.createElement("label");
          lb.textContent = lbls[i];
          const inp = document.createElement("input");
          inp.type = "number"; inp.step = "0.5"; inp.value = v.toFixed(1);
          inp.onchange = () => {
            const num = parseFloat(inp.value);
            if (!Number.isFinite(num)) return;
            edit(() => {
              const cur = S.items.find(x => x.id === selId);
              if (!cur) return;
              if (cur.box_xyxy) {
                const b = cur.box_xyxy.slice();
                b[i] = clamp(num, 0, i % 2 === 0 ? 384 : 256);
                cur.box_xyxy = [Math.min(b[0], b[2]-0.5), Math.min(b[1], b[3]-0.5), Math.max(b[0]+0.5, b[2]), Math.max(b[1]+0.5, b[3])];
              } else {
                cur.point_xy[i] = clamp(num, 0, i === 0 ? 384 : 256);
              }
            });
          };
          lb.append(inp); grid.append(lb);
        });
        geo.append(grid);
      }
    }
  }

  $("deleteBtn").disabled = S.selected.size === 0;
  $("undoBtn").disabled = S.undo.length === 0;
  $("redoBtn").disabled = S.redo.length === 0;
  renderCanvas();
}

// SVG pointer coordinate transform
function svgPoint(e, matrix) {
  const p = new DOMPoint(e.clientX, e.clientY);
  return p.matrixTransform(matrix || $("canvas").getScreenCTM().inverse());
}

function marqueeHit(a, b) {
  const l = Math.min(a.x, b.x), r = Math.max(a.x, b.x), t = Math.min(a.y, b.y), bt = Math.max(a.y, b.y);
  return S.items.filter(it => {
    if (it.box_xyxy) return l <= it.box_xyxy[0] && t <= it.box_xyxy[1] && it.box_xyxy[2] <= r && it.box_xyxy[3] <= bt;
    return l <= it.point_xy[0] && it.point_xy[0] <= r && t <= it.point_xy[1] && it.point_xy[1] <= bt;
  }).map(x => x.id);
}

const cv = $("canvas");
cv.addEventListener("wheel", e => {
  e.preventDefault();
  zoom(e.deltaY > 0 ? 1.18 : 1 / 1.18, svgPoint(e));
}, { passive: false });

cv.addEventListener("pointerdown", e => {
  if (!S.raw) return;
  if (e.button === 1 || (e.button === 0 && (S.space || S.tool === "pan"))) {
    e.preventDefault();
    cv.setPointerCapture(e.pointerId);
    const matrix = cv.getScreenCTM().inverse();
    S.gesture = { type: "pan", p: svgPoint(e, matrix), matrix, view: clone(S.view) };
    return;
  }
  if (e.button !== 0) return;
  e.preventDefault();
  cv.setPointerCapture(e.pointerId);
  cv.focus({ preventScroll: true });
  const matrix = cv.getScreenCTM().inverse();
  const p = svgPoint(e, matrix);

  if (S.tool === "select") {
    const tgt = e.target.closest("[data-id]");
    const hitId = $("showShapes").checked ? tgt?.dataset.id : null;
    const handle = e.target.dataset.handle;
    if (!hitId || e.shiftKey) {
      const prev = [...S.selected];
      if (!e.shiftKey) S.selected.clear();
      S.gesture = { type: "marquee", p, matrix, base: e.shiftKey ? prev : [], client: { x: e.clientX, y: e.clientY } };
      renderAll();
    } else {
      if (!S.selected.has(hitId) || handle !== undefined) S.selected = new Set([hitId]);
      const it = S.items.find(x => x.id === hitId);
      S.gesture = { type: "move", p, matrix, id: hitId, handle, snap: clone(S.items), orig: clone(it) };
      renderAll();
    }
  } else if (S.tool === "eye") {
    S.gesture = { type: "eye", p: { x: clamp(p.x, 0, 384), y: clamp(p.y, 0, 256) }, matrix };
  } else {
    S.gesture = { type: "draw", tool: S.tool, p: { x: clamp(p.x, 0, 384), y: clamp(p.y, 0, 256) }, matrix };
  }
});

cv.addEventListener("pointermove", e => {
  const at = svgPoint(e);
  $("coordinates").textContent = `x ${at.x.toFixed(1)} · y ${at.y.toFixed(1)}`;
  const g = S.gesture;
  if (!g) return;
  const p = svgPoint(e, g.matrix);
  const scale = S.view.w / 384;

  if (g.type === "pan") {
    S.view = { ...g.view, x: g.view.x - (p.x - g.p.x), y: g.view.y - (p.y - g.p.y) };
    renderCanvas();
    return;
  }
  if (g.type === "marquee") {
    $("preview").replaceChildren();
    svgEl("rect", { x: Math.min(g.p.x, p.x), y: Math.min(g.p.y, p.y), width: Math.abs(p.x - g.p.x), height: Math.abs(p.y - g.p.y), fill: "#8fd5c5", "fill-opacity": 0.14, stroke: "#b8ffeb", "stroke-width": 0.7 * scale, "stroke-dasharray": `${3*scale} ${2*scale}` }, $("preview"));
    S.selected = new Set([...g.base, ...marqueeHit(g.p, p)]);
    renderCanvas();
    return;
  }
  if (g.type === "eye") {
    g.p = { x: clamp(p.x, 0, 384), y: clamp(p.y, 0, 256) };
    $("preview").replaceChildren();
    svgEl("circle", { cx: g.p.x, cy: g.p.y, r: 2.5 * scale, fill: "none", stroke: COLORS.eye, "stroke-width": 0.9 * scale }, $("preview"));
    return;
  }
  if (g.type === "draw") {
    const x = clamp(p.x, 0, 384), y = clamp(p.y, 0, 256);
    $("preview").replaceChildren();
    svgEl("rect", { x: Math.min(g.p.x, x), y: Math.min(g.p.y, y), width: Math.abs(x - g.p.x), height: Math.abs(y - g.p.y), fill: "none", stroke: COLORS[g.tool], "stroke-width": 0.9 * scale, "stroke-dasharray": `${2.5*scale} ${1.5*scale}` }, $("preview"));
    return;
  }
  if (g.type === "move") {
    const it = S.items.find(x => x.id === g.id);
    if (!it) return;
    const dx = p.x - g.p.x, dy = p.y - g.p.y;
    if (it.box_xyxy) {
      let b = g.orig.box_xyxy.slice();
      if (g.handle !== undefined) {
        const c = Number(g.handle);
        if (c === 0 || c === 3) b[0] = clamp(b[0] + dx, 0, b[2] - 1);
        else b[2] = clamp(b[2] + dx, b[0] + 1, 384);
        if (c === 0 || c === 1) b[1] = clamp(b[1] + dy, 0, b[3] - 1);
        else b[3] = clamp(b[3] + dy, b[1] + 1, 256);
      } else {
        const w = b[2] - b[0], h = b[3] - b[1];
        const nx = clamp(b[0] + dx, 0, 384 - w), ny = clamp(b[1] + dy, 0, 256 - h);
        b = [nx, ny, nx + w, ny + h];
      }
      it.box_xyxy = b.map(v => Math.round(v * 10) / 10);
    } else if (it.point_xy) {
      it.point_xy = [
        Math.round(clamp(g.orig.point_xy[0] + dx, 0, 384) * 10) / 10,
        Math.round(clamp(g.orig.point_xy[1] + dy, 0, 256) * 10) / 10
      ];
    }
    renderCanvas();
  }
});

cv.addEventListener("pointerup", e => {
  const g = S.gesture;
  S.gesture = null;
  $("preview").replaceChildren();
  if (!g || g.type === "pan") return;
  const p = svgPoint(e, g.matrix);

  if (g.type === "marquee") {
    const moved = Math.hypot(e.clientX - g.client.x, e.clientY - g.client.y) >= 3;
    S.selected = new Set(moved ? [...g.base, ...marqueeHit(g.p, p)] : g.base);
    renderAll();
    return;
  }
  if (g.type === "move") {
    if (JSON.stringify(g.snap) !== JSON.stringify(S.items)) {
      S.undo.push(g.snap);
      if (S.undo.length > 100) S.undo.shift();
      S.redo = [];
      S.dirty = true;
    }
    renderAll();
    return;
  }
  if (g.type === "eye") {
    const pt = [Math.round(clamp(p.x, 0, 384) * 100) / 100, Math.round(clamp(p.y, 0, 256) * 100) / 100];
    edit(() => {
      const nid = "e" + (S.nextId++);
      S.items.push({ id: nid, kind: "eye", box_xyxy: null, point_xy: pt });
      S.selected = new Set([nid]);
    });
    setTool("select");
    return;
  }
  if (g.type === "draw") {
    const x1 = Math.round(Math.min(g.p.x, clamp(p.x, 0, 384)) * 10) / 10;
    const y1 = Math.round(Math.min(g.p.y, clamp(p.y, 0, 256)) * 10) / 10;
    const x2 = Math.round(Math.max(g.p.x, clamp(p.x, 0, 384)) * 10) / 10;
    const y2 = Math.round(Math.max(g.p.y, clamp(p.y, 0, 256)) * 10) / 10;
    if (x2 - x1 < 1 || y2 - y1 < 1) return;
    edit(() => {
      const nid = (g.tool === "bird" ? "b" : "h") + (S.nextId++);
      S.items.push({ id: nid, kind: g.tool, box_xyxy: [x1, y1, x2, y2], point_xy: null });
      S.selected = new Set([nid]);
    });
    if ($("continuous").checked) setTool(g.tool === "bird" ? "head" : "eye");
    else setTool("select");
  }
});

function removeSelected() {
  if (!S.selected.size) return;
  const ids = new Set(S.selected);
  edit(() => { S.items = S.items.filter(x => !ids.has(x.id)); S.selected.clear(); });
}

function clearAll() {
  if (!S.items.length) return;
  edit(() => { S.items = []; S.selected.clear(); });
}

function applySuggestedEye() {
  if (!S.raw) return;
  const r = S.raw.refs;
  const sug = r.agreed_eyes.length ? r.agreed_eyes : (r.molmo3_eyes.length ? r.molmo3_eyes : r.qwen32b_eyes);
  if (!sug.length) { toast("本图没有 32B/Molmo3 建议眼"); return; }
  edit(() => {
    S.items = S.items.filter(x => x.kind !== "eye");
    for (const pt of sug) S.items.push({ id: "e" + (S.nextId++), kind: "eye", box_xyxy: null, point_xy: pt.slice() });
  });
  toast(`已套用 ${sug.length} 个 32B/Molmo3 建议眼`);
}

function restoreDefault() {
  if (!S.raw) return;
  edit(() => { S.items = packToItems(S.raw.hq_default); S.selected.clear(); });
  toast("已恢复为 HQ 初稿");
}

async function save(action) {
  if (!S.id) return false;
  const body = { image_id: S.id, ...itemsToPayload(), action, notes: S.notes };
  const resp = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  if (!resp.ok) { toast("保存失败!"); return false; }
  S.decided.add(S.id);
  S.dirty = false;
  renderTabs();
  renderQueue();
  renderAll();
  return true;
}

async function confirmAndNext() {
  if (await save("confirmed")) {
    toast(`已确认 ${S.id}`);
    await navigate(1);
  }
}

async function confirmNoBird() {
  edit(() => { S.items = []; S.selected.clear(); });
  if (await save("no_bird")) {
    toast(`已确认无鸟 ${S.id}`);
    await navigate(1);
  }
}

async function navigate(delta) {
  if (!S.filtered.length) return;
  const i = S.filtered.findIndex(x => x.image_id === S.id);
  const nxt = S.filtered[(i + delta + S.filtered.length) % S.filtered.length];
  if (nxt) await load(nxt.image_id);
}

async function nextUndecided() {
  if (!S.filtered.length) return;
  const i = Math.max(0, S.filtered.findIndex(x => x.image_id === S.id));
  for (let off = 1; off <= S.filtered.length; off++) {
    const r = S.filtered[(i + off) % S.filtered.length];
    if (!S.decided.has(r.image_id)) { await load(r.image_id); return; }
  }
  toast("当前分组已全部复核完毕！");
}

window.addEventListener("keydown", e => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.code === "Space") { e.preventDefault(); S.space = true; renderCanvas(); return; }
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
  if ((e.ctrlKey || e.metaKey) && k === "y") { e.preventDefault(); redo(); return; }
  if (k === "v") setTool("select");
  else if (k === "b") setTool("bird");
  else if (k === "h") setTool("head");
  else if (k === "e") setTool("eye");
  else if (k === "z") zoomToTarget();
  else if (k === "0") fit();
  else if (k === "m") applySuggestedEye();
  else if (k === "r") restoreDefault();
  else if (k === "u") nextUndecided();
  else if (k === "a" || e.key === "Enter") { e.preventDefault(); confirmAndNext(); }
  else if (e.key === "Escape") { S.selected.clear(); setTool("select"); renderAll(); }
  else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); removeSelected(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); navigate(-1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); navigate(1); }
});

window.addEventListener("keyup", e => {
  if (e.code === "Space") { S.space = false; renderCanvas(); }
});

init();
</script>
</body>
</html>
"""


def run_server(port: int) -> None:
    state = ReviewerState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/":
                self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif parsed.path == "/api/queue":
                body = json.dumps({"queue": state.queue, "decided_ids": sorted(state.decisions.keys())}, ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
            elif parsed.path == "/api/item":
                iid = qs.get("id", [""])[0]
                if iid not in state.s1:
                    self._send(404, b'{"error":"not found"}', "application/json")
                    return
                body = json.dumps(state.default_item_payload(iid), ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
            elif parsed.path == "/api/img":
                iid = qs.get("id", [""])[0]
                show_mask = qs.get("mask", ["0"])[0] == "1"
                if iid not in state.zip_idx:
                    self._send(404, b"not found", "text/plain")
                    return
                self._send(200, state.render_image_jpeg(iid, show_mask=show_mask), "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/save":
                self._send(404, b"not found", "text/plain")
                return
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln)
            payload = json.loads(raw.decode("utf-8"))
            state.save_decision(payload)
            self._send(200, b'{"ok":true}', "application/json")

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    counts = {k: len(v) for k, v in state.queue.items() if k != "all_1000"}
    print(f"[HQ Workbench] Serving on http://127.0.0.1:{port}/  queue={counts}", flush=True)
    srv.serve_forever()


def main(argv: list[str] | None = None) -> int:
    global HQ_DIR, RES_DIR, ANC_PATH, MAN_PATH, AUD_PATH, HUMAN_V2_PATH, DECISIONS_PATH
    ap = argparse.ArgumentParser(description="Brand-neutral still-image SVG review workbench.")
    ap.add_argument("--work-dir", type=pathlib.Path, default=HQ_DIR, help="Working directory with results/ and manifests.")
    ap.add_argument("--human-v2", type=pathlib.Path, default=None, help="Optional prior human decisions JSON.")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args(argv)
    HQ_DIR = args.work_dir
    RES_DIR = HQ_DIR / "results"
    ANC_PATH = HQ_DIR / "gt_anchors_v2.json"
    MAN_PATH = HQ_DIR / "upload_manifest.json"
    AUD_PATH = HQ_DIR / "tri_model_audit.json"
    HUMAN_V2_PATH = args.human_v2 if args.human_v2 is not None else (HQ_DIR / "human_decisions.json")
    DECISIONS_PATH = HQ_DIR / "hq_review_decisions.json"
    run_server(args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
