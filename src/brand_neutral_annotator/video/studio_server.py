"""Forest-Bird Z8-Review-Style Video-AF Studio v2 for Open 248 (47,616 frames).

Upgraded with Astra + user joint review ergonomic capabilities:
  - Live Draft Version Switcher: toggle between v4 (dev29 / dev34 / all248) and frozen v3 drafts side-by-side,
    preserving v3's 50 review decisions separately from v4 decisions & surfacing original v3 flag notes!
  - 4 Atomic Video-Level Correction Tools (never drag boxes 192 frames by hand!):
      1) Shift+B — Head-Absent Interval: clear head+eyes of selected bird across [start..end] (keeps Body & other birds).
      2) Shift+R — Re-Anchor Head & Local GPU Retrack: fix 1 head box -> local CoTracker3 multi-point retracks segment (~2-3s).
      3) Shift+X / Shift+P — Eye Hide Interval / Single-or-Dual Eye Local GPU Bidirectional Retrack (~2s, preserves other eye option).
      4) Shift+I — Two-Bird Crossing Identity Fix: swap heads in range, swap full IDs from frame, or drop duplicate head in range.
  - Full Interval Undo/Redo (Ctrl+Z / Ctrl+Y reverts an entire 30-frame atomic op in one keystroke!).
  - Anomaly Jump Navigator (Prev/Next Anomaly from v4 audit) + Slow-Mo (3/6/12/24 fps) playback.
  - Strictly non-destructive: raw MP4s and draft JSONLs are NEVER modified.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import sys
import threading
import time
import urllib.parse
from typing import Any

import cv2

import os

VAF_DIR = pathlib.Path(os.environ.get("VAF_DIR", str(pathlib.Path.cwd() / "video_af_work")))

from .v4.studio_ops import retrack_eye_segment_local, retrack_head_segment_local  # noqa: E402

V3_DRAFTS_DIR = VAF_DIR / "open248_drafts"
V4_ROOT = VAF_DIR / "open248_run" / "v4"
BEST_DIR = V4_ROOT / "selected_best_248"
FINAL_DIR = V4_ROOT / "final_248_curated"
OPEN_ROOT = pathlib.Path(os.environ.get("VAF_OPEN_ROOT", str(VAF_DIR / "videos")))
MANIFEST_PATH = OPEN_ROOT / "manifest.json"
PRIORITY_PATH = V3_DRAFTS_DIR / "audit_priority_queue.json"
DECISIONS_V3_PATH = VAF_DIR / "open248_review_decisions.json"
DECISIONS_V4_PATH = VAF_DIR / "open248_review_decisions_v4.json"
DECISIONS_BEST_PATH = VAF_DIR / "open248_review_decisions_best.json"
DECISIONS_FINAL_PATH = VAF_DIR / "open248_review_decisions_final.json"


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class VideoFrameCache:
    """Thread-safe LRU cache storing decoded 768x512 center-cropped 3:2 JPEG bytes for up to N clips."""

    def __init__(self, max_clips: int = 5) -> None:
        self.max_clips = max_clips
        self._lock = threading.Lock()
        self._clips: OrderedDict[str, list[bytes]] = OrderedDict()
        self._decoding: dict[str, threading.Event] = {}

    def _decode_clip_jpegs(self, video_path: pathlib.Path, out_w: int = 768, out_h: int = 512) -> list[bytes]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        jpegs: list[bytes] = []
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                h, w = bgr.shape[:2]
                target_w = int(round(h * 1.5))
                if target_w <= w:
                    x0 = (w - target_w) // 2
                    crop = bgr[:, x0 : x0 + target_w]
                else:
                    target_h = int(round(w / 1.5))
                    y0 = (h - target_h) // 2
                    crop = bgr[y0 : y0 + target_h, :]
                resized = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
                ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if not ok_enc:
                    raise RuntimeError("JPEG encode failed")
                jpegs.append(buf.tobytes())
        finally:
            cap.release()
        return jpegs

    def get_frame(self, clip_id: str, frame_idx: int, video_path: pathlib.Path) -> bytes:
        with self._lock:
            if clip_id in self._clips:
                self._clips.move_to_end(clip_id)
                arr = self._clips[clip_id]
                return arr[max(0, min(frame_idx, len(arr) - 1))]
            ev = self._decoding.get(clip_id)
            if ev is None:
                ev = threading.Event()
                self._decoding[clip_id] = ev
                owner = True
            else:
                owner = False

        if not owner:
            ev.wait(timeout=60)
            with self._lock:
                arr = self._clips[clip_id]
                return arr[max(0, min(frame_idx, len(arr) - 1))]

        try:
            arr = self._decode_clip_jpegs(video_path)
            with self._lock:
                self._clips[clip_id] = arr
                self._clips.move_to_end(clip_id)
                while len(self._clips) > self.max_clips:
                    self._clips.popitem(last=False)
        finally:
            with self._lock:
                self._decoding.pop(clip_id, None)
            ev.set()

        return arr[max(0, min(frame_idx, len(arr) - 1))]


class DraftDataset:
    def __init__(self, version: str, root_dir: pathlib.Path) -> None:
        self.version = version
        self.root_dir = root_dir
        self.clips: dict[str, dict[str, Any]] = {}
        self.frames: dict[str, list[dict[str, Any]]] = {}
        self.events: dict[str, list[dict[str, Any]]] = {}
        self.anomalies: dict[str, list[dict[str, Any]]] = {}
        self.load()

    def load(self) -> None:
        clips = read_jsonl(self.root_dir / "clips.draft.jsonl")
        frames = read_jsonl(self.root_dir / "frames.draft.jsonl")
        events = read_jsonl(self.root_dir / "events.draft.jsonl")
        self.clips = {c["clip_id"]: c for c in clips}
        f_map: dict[str, list[dict[str, Any]]] = {}
        for f in frames:
            f_map.setdefault(f["clip_id"], []).append(f)
        for cid in f_map:
            f_map[cid].sort(key=lambda x: x["frame_index"])
        self.frames = f_map

        e_map: dict[str, list[dict[str, Any]]] = {}
        for ev in events:
            e_map.setdefault(ev["clip_id"], []).append(ev)
        for cid in e_map:
            e_map[cid].sort(key=lambda x: x.get("start_frame", x.get("t_start_frame", 0)))
        self.events = e_map

        anom_p = self.root_dir / "anomalies.json"
        if anom_p.exists():
            try:
                self.anomalies = json.loads(anom_p.read_text(encoding="utf-8"))
            except Exception:
                self.anomalies = {}


class StudioState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.frame_cache = VideoFrameCache(max_clips=5)
        self.manifest = {r["id"]: r for r in json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))}
        self.datasets: dict[str, DraftDataset] = {}
        self.decisions_by_ver: dict[str, dict[str, dict[str, Any]]] = {"final": {}, "best": {}, "v3": {}, "v4": {}}
        self.priority_map: dict[str, dict[str, Any]] = {}
        self.selection_manifest: dict[str, dict[str, Any]] = {}
        self.curation_manifest: dict[str, dict[str, Any]] = {}
        self.reload_all()

    def _detect_v4_dir(self) -> pathlib.Path | None:
        # Prefer full all248_v42 / all248 if available, then latest regression set
        for tag in ("all248_v42", "all248", "dev40", "dev34", "dev29", "smoke6"):
            p = V4_ROOT / tag
            if (p / "clips.draft.jsonl").exists():
                return p
        return None

    def reload_all(self) -> None:
        ds: dict[str, DraftDataset] = {"v3": DraftDataset("v3", V3_DRAFTS_DIR)}
        v4_dir = self._detect_v4_dir()
        if v4_dir is not None:
            ds["v4"] = DraftDataset("v4", v4_dir)
        sel_man: dict[str, dict[str, Any]] = {}
        if (BEST_DIR / "clips.draft.jsonl").exists():
            ds["best"] = DraftDataset("best", BEST_DIR)
            sm_p = BEST_DIR / "selection_manifest.json"
            if sm_p.exists():
                sel_man = json.loads(sm_p.read_text(encoding="utf-8"))
        cur_man: dict[str, dict[str, Any]] = {}
        if (FINAL_DIR / "clips.draft.jsonl").exists():
            ds["final"] = DraftDataset("final", FINAL_DIR)
            cm_p = FINAL_DIR / "curation_manifest.json"
            if cm_p.exists():
                cur_man = json.loads(cm_p.read_text(encoding="utf-8"))

        pmap: dict[str, dict[str, Any]] = {}
        if PRIORITY_PATH.exists():
            try:
                for item in json.loads(PRIORITY_PATH.read_text(encoding="utf-8")):
                    pmap[item["clip_id"]] = item
            except Exception:
                pass

        d3 = json.loads(DECISIONS_V3_PATH.read_text(encoding="utf-8")) if DECISIONS_V3_PATH.exists() else {}
        d4 = json.loads(DECISIONS_V4_PATH.read_text(encoding="utf-8")) if DECISIONS_V4_PATH.exists() else {}
        db = json.loads(DECISIONS_BEST_PATH.read_text(encoding="utf-8")) if DECISIONS_BEST_PATH.exists() else {}
        df = json.loads(DECISIONS_FINAL_PATH.read_text(encoding="utf-8")) if DECISIONS_FINAL_PATH.exists() else {}

        with self._lock:
            self.datasets = ds
            self.priority_map = pmap
            self.selection_manifest = sel_man
            self.curation_manifest = cur_man
            self.decisions_by_ver = {"final": df, "best": db, "v3": d3, "v4": d4}

    def available_versions(self) -> list[dict[str, Any]]:
        out = []
        if "final" in self.datasets:
            out.append({"id": "final", "label": f"★ 最终精修版 (final_248_curated, {len(self.datasets['final'].clips)}条)"})
        if "best" in self.datasets:
            out.append({"id": "best", "label": f"择优初版 (selected_best_248, {len(self.datasets['best'].clips)}条)"})
        if "v4" in self.datasets:
            out.append({"id": "v4", "label": f"v4.2 原版 ({self.datasets['v4'].root_dir.name}, {len(self.datasets['v4'].clips)}条)"})
        out.append({"id": "v3", "label": f"v3 原版 ({len(self.datasets['v3'].clips)}条)"})
        return out

    def _get_ds(self, ver: str) -> tuple[str, DraftDataset]:
        if ver in self.datasets:
            return ver, self.datasets[ver]
        if "final" in self.datasets:
            return "final", self.datasets["final"]
        if "best" in self.datasets:
            return "best", self.datasets["best"]
        if "v4" in self.datasets:
            return "v4", self.datasets["v4"]
        return "v3", self.datasets["v3"]

    def _save_decisions(self, ver: str) -> None:
        if ver == "final":
            p = DECISIONS_FINAL_PATH
        elif ver == "best":
            p = DECISIONS_BEST_PATH
        elif ver == "v4":
            p = DECISIONS_V4_PATH
        else:
            p = DECISIONS_V3_PATH
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.decisions_by_ver[ver], indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def build_queue_payload(self, ver: str) -> dict[str, Any]:
        with self._lock:
            ver, ds = self._get_ds(ver)
            decs = self.decisions_by_ver[ver]
            v3_decs = self.decisions_by_ver["v3"]
            pmap = self.priority_map
            sel_man = self.selection_manifest
            cur_man = self.curation_manifest
            versions = self.available_versions()

        all_ids = sorted(ds.clips.keys())
        scenarios = sorted({ds.clips[cid]["scenario"] for cid in all_ids})
        meta_by_id: dict[str, dict[str, Any]] = {}
        by_scene: dict[str, list[str]] = {sc: [] for sc in scenarios}

        for cid in all_ids:
            c = ds.clips[cid]
            sc = c["scenario"]
            by_scene[sc].append(cid)
            fl = ds.frames.get(cid, [])
            confs = sum(1 for f in fl if f.get("draft_conflict"))
            anoms = len(ds.anomalies.get(cid, []))
            tids = sorted({b["bird_id"] for f in fl for b in f.get("instances", [])})
            dec = decs.get(cid)
            v3d = v3_decs.get(cid)
            v3_flagged = bool(v3d and v3d.get("status") == "flagged")
            v3_note = (v3d.get("notes") or "") if v3d else ""
            pinfo = pmap.get(cid)
            sm = sel_man.get(cid, {})
            cm = cur_man.get(cid, {})
            sel_ver = (cm.get("selected_version") if ver == "final" else sm.get("selected_version")) or c.get("selected_version") or ""
            rev_tier = sm.get("review_tier") or c.get("review_tier") or ""
            cur_src = cm.get("curation_source") or c.get("curation_source") or ""
            rev_note = (cm.get("review_note") if ver == "final" else sm.get("review_note")) or c.get("review_note") or ""
            reason = rev_note if ver in ("best", "final") else (v3_note or (" · ".join(pinfo["reasons"]) if pinfo else ""))
            eff_status = dec.get("status", "todo") if dec else ("approved" if (ver == "final" and cur_src == "human_confirmed") else "todo")
            meta_by_id[cid] = {
                "clip_id": cid,
                "scenario": sc,
                "tracks": tids,
                "conflicts": confs,
                "anomalies": anoms,
                "v3_flagged": v3_flagged,
                "v3_note": v3_note,
                "selected_version": sel_ver,
                "review_tier": rev_tier,
                "curation_source": cur_src,
                "reason": reason,
                "status": eff_status,
                "edited_frames": len(dec.get("frame_overrides", {})) if dec else 0,
            }

        tab_v3_flagged = [meta_by_id[cid] for cid in all_ids if meta_by_id[cid]["v3_flagged"]]
        tab_v3_reg = [
            meta_by_id[cid] for cid in all_ids
            if not meta_by_id[cid]["v3_flagged"] and v3_decs.get(cid, {}).get("status") in ("approved", "edited_approved")
        ]
        tab_priority = [
            meta_by_id[cid]
            for cid in sorted(pmap.keys(), key=lambda x: (pmap[x]["priority"], x))
            if cid in meta_by_id
        ]
        tab_sample: list[dict[str, Any]] = []
        for sc in scenarios:
            cids = by_scene[sc]
            picks = [cids[0], cids[len(cids) // 2]] if len(cids) >= 2 else cids
            for cid in picks:
                tab_sample.append(meta_by_id[cid])
        tab_empty = [meta_by_id[cid] for cid in all_ids if meta_by_id[cid]["scenario"] in ("动态空林", "动态空水")]
        tab_all = [meta_by_id[cid] for cid in all_ids]
        tab_p0 = [meta_by_id[cid] for cid in all_ids if meta_by_id[cid]["review_tier"] == "P0_MUST_REVIEW"]
        tab_p1 = [meta_by_id[cid] for cid in all_ids if meta_by_id[cid]["review_tier"] == "P1_SPOT_CHECK"]
        tab_non_v42 = [
            meta_by_id[cid] for cid in all_ids
            if meta_by_id[cid]["selected_version"] and meta_by_id[cid]["selected_version"] != "all248_v42"
        ]

        approved_cnt = sum(1 for cid in all_ids if meta_by_id[cid]["status"] in ("approved", "edited_approved"))
        flagged_cnt = sum(1 for cid in all_ids if meta_by_id[cid]["status"] == "flagged")

        if ver == "final":
            tabs = {
                "rep_flagged": [meta_by_id[cid] for cid in all_ids if meta_by_id[cid]["curation_source"] == "agent_repaired_flagged"],
                "rep_defocus": [meta_by_id[cid] for cid in all_ids if meta_by_id[cid]["curation_source"] == "agent_repaired_defocus"],
                "polished": [meta_by_id[cid] for cid in all_ids if meta_by_id[cid]["curation_source"] == "agent_polished"],
                "human_ok": [meta_by_id[cid] for cid in all_ids if meta_by_id[cid]["curation_source"] == "human_confirmed"],
                "all": tab_all,
            }
        elif ver == "best":
            tabs = {
                "p0_suspect": tab_p0,
                "p1_spot": tab_p1,
                "non_v42": tab_non_v42,
                "all": tab_all,
            }
        elif ver == "v4" and len(all_ids) < 100:
            tabs = {
                "v3_flagged": tab_v3_flagged,
                "v3_reg": tab_v3_reg,
                "all": tab_all,
            }
        else:
            tabs = {
                "v3_flagged": tab_v3_flagged,
                "priority": tab_priority,
                "sample32": tab_sample,
                "empty": tab_empty,
                "all": tab_all,
            }

        return {
            "version": ver,
            "versions": versions,
            "tabs": tabs,
            "scenarios": scenarios,
            "stats": {
                "total": len(all_ids),
                "approved": approved_cnt,
                "flagged": flagged_cnt,
                "v3_flagged_total": len(tab_v3_flagged),
                "v3_flagged_done": sum(
                    1 for r in tab_v3_flagged if decs.get(r["clip_id"], {}).get("status") in ("approved", "edited_approved")
                ),
            },
        }

    def _compact_frames(self, raw_frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for f in raw_frames:
            out.append(
                {
                    "f": f["frame_index"],
                    "s": f["state"],
                    "c": bool(f.get("draft_conflict")),
                    "inst": [
                        {
                            "id": b["bird_id"],
                            "b": b.get("bird_bbox_xyxy"),
                            "h": b.get("head_bbox_xyxy"),
                            "severe_border_clip": bool(b.get("severe_border_clip")),
                            "eye_occluded": bool(b.get("eye_occluded")),
                            "e": [
                                [round(float(ep["x"]), 2), round(float(ep["y"]), 2)]
                                if isinstance(ep, dict)
                                else [round(float(ep[0]), 2), round(float(ep[1]), 2)]
                                for ep in (b.get("eyes") or [])
                            ],
                            "p": b.get("visible_polygons") or [],
                        }
                        for b in f.get("instances", [])
                    ],
                }
            )
        return out

    def get_clip_payload(self, ver: str, cid: str) -> dict[str, Any]:
        with self._lock:
            ver, ds = self._get_ds(ver)
            if cid not in ds.clips:
                ver, ds = "v3", self.datasets["v3"]
            clip = ds.clips[cid]
            raw_frames = ds.frames[cid]
            events = ds.events.get(cid, [])
            anomalies = ds.anomalies.get(cid, [])
            dec = self.decisions_by_ver[ver].get(cid)
            v3d = self.decisions_by_ver["v3"].get(cid)
            has_v4 = ("v4" in self.datasets) and (cid in self.datasets["v4"].clips)
            sel_info = self.curation_manifest.get(cid) if ver == "final" else self.selection_manifest.get(cid)

        return {
            "version": ver,
            "has_v4": has_v4,
            "clip": clip,
            "selection_info": sel_info,
            "frames": self._compact_frames(raw_frames),
            "events": events,
            "anomalies": anomalies,
            "v3_feedback": {
                "status": v3d.get("status") if v3d else None,
                "notes": (v3d.get("notes") or "") if v3d else "",
            },
            "decision": dec
            or {
                "clip_id": cid,
                "status": "todo",
                "dropped_tracks": [],
                "frame_overrides": {},
                "notes": "",
            },
        }

    def save_clip_decision(self, payload: dict[str, Any]) -> dict[str, Any]:
        ver = str(payload.get("version", "final" if "final" in self.datasets else ("best" if "best" in self.datasets else ("v4" if "v4" in self.datasets else "v3"))))
        if ver not in ("final", "best", "v3", "v4"):
            ver = "v3"
        cid = str(payload["clip_id"])
        overrides = payload.get("frame_overrides") or {}
        dropped = sorted({str(t) for t in (payload.get("dropped_tracks") or [])})
        status = str(payload.get("status", "approved"))
        if status == "approved" and (overrides or dropped):
            status = "edited_approved"
        rec = {
            "clip_id": cid,
            "version": ver,
            "status": status,
            "dropped_tracks": dropped,
            "frame_overrides": overrides,
            "notes": str(payload.get("notes", "")),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with self._lock:
            self.decisions_by_ver[ver][cid] = rec
            self._save_decisions(ver)
        return rec

    def run_op_retrack_head(self, payload: dict[str, Any]) -> dict[str, Any]:
        cid = str(payload["clip_id"])
        vpath = OPEN_ROOT / self.manifest[cid]["file"]
        overrides = retrack_head_segment_local(
            video_path=vpath,
            bird_id=str(payload["bird_id"]),
            anchor_f=int(payload["anchor_f"]),
            anchor_head_score=[float(v) for v in payload["anchor_head"]],
            seg_start=int(payload["seg_start"]),
            seg_end=int(payload["seg_end"]),
            base_frames=payload["base_frames"],
        )
        return {"ok": True, "overrides": overrides, "count": len(overrides)}

    def run_op_retrack_eye(self, payload: dict[str, Any]) -> dict[str, Any]:
        cid = str(payload["clip_id"])
        vpath = OPEN_ROOT / self.manifest[cid]["file"]
        overrides = retrack_eye_segment_local(
            video_path=vpath,
            bird_id=str(payload["bird_id"]),
            anchor_f=int(payload["anchor_f"]),
            anchor_eyes_score=[[float(p[0]), float(p[1])] for p in payload["anchor_eyes"]],
            seg_start=int(payload["seg_start"]),
            seg_end=int(payload["seg_end"]),
            base_frames=payload["base_frames"],
            replace_all_eyes=bool(payload.get("replace_all_eyes", True)),
        )
        return {"ok": True, "overrides": overrides, "count": len(overrides)}

    def get_frame_jpeg(self, cid: str, frame_idx: int) -> bytes:
        vpath = OPEN_ROOT / self.manifest[cid]["file"]
        return self.frame_cache.get_frame(cid, frame_idx, vpath)

    def get_qc_jpeg(self, ver: str, cid: str) -> bytes | None:
        _, ds = self._get_ds(ver)
        p = ds.root_dir / "qc" / f"qc_{cid}.jpg"
        if not p.exists():
            p = V3_DRAFTS_DIR / "qc" / f"qc_{cid}.jpg"
        return p.read_bytes() if p.exists() else None


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>林鸟视频 AF 复核台 v2 · Video-AF Studio (Open 248)</title>
<style>
:root{color-scheme:dark;--bg:#121820;--panel:#1b242f;--line:#334252;--text:#e5edf4;--muted:#9eafbd;--accent:#8fd5c5}
*{box-sizing:border-box}
body{margin:0;font:13.5px/1.45 system-ui,"Microsoft YaHei",sans-serif;background:var(--bg);color:var(--text);overflow:hidden}
button,input,select,textarea{font:inherit;color:inherit}
button{cursor:pointer;border:1px solid #485b6d;background:#263544;border-radius:6px;padding:4px 9px;white-space:nowrap}
button:hover{background:#354c5c}
button:disabled{opacity:.4;cursor:default}
button.active{border-color:var(--accent);color:var(--accent);background:#26443f}
button.primary{color:#102e29;background:#9bd9c8;font-weight:700;border-color:#c6eee0}
button.primary:hover{background:#b4e6d8}
button.warn-btn{border-color:#b45309;background:#451a03;color:#fde68a}
button.warn-btn:hover{background:#78350f}
button.danger{border-color:#991b1b;background:#3f1515;color:#fecaca}
button.danger:hover{background:#7f1d1d}
button.op-btn{border-color:#0284c7;background:#0c2d48;color:#bae6fd;font-weight:600}
button.op-btn:hover{background:#0369a1;color:#fff}
input,select,textarea{background:#111a23;border:1px solid #405263;border-radius:5px;padding:4px 7px;min-width:0}
input[type=checkbox]{accent-color:var(--accent)}
textarea{resize:vertical;width:100%}

header{height:56px;padding:0 14px;display:flex;gap:10px;align-items:center;border-bottom:1px solid var(--line);background:#161f29}
.brand{display:flex;gap:8px;align-items:center;flex-shrink:0}
.brand>span{font-size:22px;color:var(--accent)}
.brand strong{display:block;font-size:15px}
.brand small{font-size:10px;letter-spacing:1px;color:var(--muted)}
#verSel{font-size:12px;font-weight:600;border-color:var(--accent);color:var(--accent)}
.tab-pills{display:flex;gap:5px;flex-wrap:nowrap;overflow-x:auto}
.tab-pills button{font-size:12px;padding:4px 8px}
#progress{margin-left:auto;font-size:12px;color:var(--muted);white-space:nowrap}
#saveState{font-size:12px;color:var(--accent);min-width:82px;text-align:right;white-space:nowrap}

main{display:grid;grid-template-columns:236px minmax(520px,1fr) 316px;height:calc(100vh - 56px)}
.queue{border-right:1px solid var(--line);padding:10px;display:flex;flex-direction:column;gap:6px;overflow:hidden;background:#151d26}
.queue>input,.queue>select{width:100%;font-size:12px}
#queueCount{font-size:11px;color:var(--muted)}
#queue{display:flex;flex-direction:column;gap:4px;overflow-y:auto;flex:1;padding-right:2px}
#queue button{display:flex;flex-direction:column;align-items:stretch;gap:2px;text-align:left;padding:6px 8px;font-size:12px;width:100%}
#queue .q-top{display:flex;justify-content:space-between;align-items:center}
#queue .q-sub{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
#queue button.approved .q-st{color:#77dba5}
#queue button.edited .q-st{color:#38bdf8}
#queue button.flagged .q-st{color:#fca5a5}

.work{padding:9px 13px;min-width:0;display:flex;flex-direction:column;overflow:hidden;gap:5px}
.title-row{display:flex;gap:5px;align-items:center;flex-wrap:wrap}
.title-row .tinfo{margin-right:auto;display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
h1{font-size:18px;margin:0}
#clipMeta{font-size:11.5px;color:var(--muted)}
.notice{border:1px solid #9a7850;background:#35291c;padding:4px 9px;border-radius:6px;font-size:12px;color:#fde68a}
.notice.ok{border-color:#2e7d5b;background:#14382a;color:#9ef0c8}

.toolbar,.viewbar,.opbar,.transport,.actions{display:flex;gap:5px;align-items:center;flex-wrap:wrap}
.toolbar{padding-top:5px;border-top:1px solid var(--line)}
.opbar{background:#121e2b;border:1px solid #284158;border-radius:6px;padding:5px 8px;font-size:12px}
.toolbar button,.viewbar button,.opbar button,.transport button{font-size:12px;padding:4px 8px}
.viewbar{font-size:12px}
.viewbar label{display:flex;align-items:center;gap:4px;cursor:pointer}

#stageWrap{position:relative;flex:1;min-height:220px;background:#090e13;border:1px solid #3c5061;border-radius:7px;overflow:hidden;display:flex;align-items:center;justify-content:center}
#canvas{width:100%;height:100%;touch-action:none;user-select:none;outline:none;display:block}
#qcView{width:100%;height:100%;object-fit:contain;display:none;cursor:zoom-in}
#qcView.active{display:block}
#canvas.hidden{display:none}
#busyOverlay{position:absolute;inset:0;background:rgba(9,14,19,.72);display:none;align-items:center;justify-content:center;font-size:15px;font-weight:700;color:var(--accent);z-index:5}
#busyOverlay.show{display:flex}

.timeline-box{background:#151f29;border:1px solid #334252;border-radius:7px;padding:6px 9px;display:flex;flex-direction:column;gap:5px}
#timelineCanvas{width:100%;height:34px;border-radius:4px;cursor:pointer;display:block;background:#0c131a}
.transport{justify-content:space-between}
.t-group{display:flex;gap:4px;align-items:center;flex-wrap:wrap}
.frame-readout{font-variant-numeric:tabular-nums;font-size:12px;color:var(--accent);font-weight:600;min-width:132px}

.canvas-footer{font-size:11px;color:var(--muted);display:flex;justify-content:space-between}
.bottom{background:#1b2731;border:1px solid #3b5264;border-radius:8px;padding:6px 10px;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
#decisionPreview{font-size:12px;color:var(--accent)}

.properties{padding:10px;border-left:1px solid var(--line);background:#17212b;overflow-y:auto;display:flex;flex-direction:column;gap:8px}
.properties h2{font-size:14px;margin:0}
.properties h3{font-size:12px;margin:2px 0 0;color:var(--muted)}
.pill{display:inline-block;padding:2px 7px;border:1px solid #4d6478;border-radius:10px;margin:0 4px 3px 0;font-size:11px}
.pill.ok{border-color:#2e7d5b;background:#14382a;color:#9ef0c8}
.pill.warn{border-color:#9a7850;background:#3d3123;color:#fde68a}
.pill.err{border-color:#991b1b;background:#3f1515;color:#fecaca}
.pill.info{border-color:#0369a1;background:#0c2d48;color:#7dd3fc}

.track-row{display:flex;gap:5px;align-items:center;justify-content:space-between;background:#111a23;border:1px solid #334252;border-radius:5px;padding:4px 7px;font-size:12px}
#items{display:flex;flex-direction:column;gap:4px;max-height:175px;overflow-y:auto}
.item-row{display:flex;gap:4px;align-items:center}
.item-row .sel-btn{flex:1;text-align:left;font-size:11px;padding:4px 7px;overflow:hidden;text-overflow:ellipsis}
.item-row .del-btn{padding:3px 7px;font-size:12px;color:#fda4af;border-color:#7f1d1d;background:#2f1417}
.item-row .del-btn:hover{background:#7f1d1d;color:#fff}
.geometry-grid{display:grid;grid-template-columns:1fr 1fr;gap:5px;margin-top:4px}
.geometry-grid label{font-size:11px;color:var(--muted);display:flex;flex-direction:column;gap:2px}
.geometry-grid input{width:100%;font-size:12px;padding:3px 6px}

#eventsList,#anomList{display:flex;flex-direction:column;gap:3px;max-height:110px;overflow-y:auto}
.ev-btn{text-align:left;font-size:11px;padding:4px 7px;display:flex;justify-content:space-between;gap:6px;background:#131d27;border-color:#2d3d4e}
.ev-btn:hover{background:#223344}

dialog{background:#17212b;color:var(--text);border:1px solid #485b6d;border-radius:9px;padding:16px 18px;max-width:440px;width:92%}
dialog::backdrop{background:rgba(0,0,0,.6)}
dialog h3{margin:0 0 10px;font-size:15px;color:var(--accent)}
.dlg-row{display:flex;gap:8px;align-items:center;margin:8px 0;font-size:12.5px}
.dlg-row label{min-width:74px;color:var(--muted)}
.dlg-row input,.dlg-row select{flex:1}
.dlg-actions{display:flex;justify-content:flex-end;gap:8px;margin-top:14px}

.shape{cursor:move}
.handle{cursor:nwse-resize}
#toast{position:fixed;bottom:16px;left:50%;transform:translateX(-50%);z-index:30;background:#26443f;padding:8px 15px;border:1px solid var(--accent);border-radius:7px;font-size:13px;color:#e5edf4}
#toast[hidden]{display:none}
.muted{color:var(--muted)}
.small{font-size:11px}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>◈</span>
    <div><strong>林鸟视频 AF 复核台 v2</strong><small>VIDEO-AF STUDIO · OPEN 248</small></div>
  </div>
  <select id="verSel" onchange="switchVersion(this.value)" title="切换 v4/v3 草稿版本"></select>
  <div class="tab-pills" id="tabs"></div>
  <div id="progress">—</div>
  <span id="saveState">就绪</span>
</header>

<main>
  <aside class="queue">
    <input id="search" placeholder="搜索编号/场景/备注" oninput="renderQueue()" />
    <select id="sceneFilter" onchange="renderQueue()"><option value="">全部场景</option></select>
    <select id="statusFilter" onchange="renderQueue()">
      <option value="all">全部状态</option>
      <option value="todo">仅待审</option>
      <option value="done">仅已通过</option>
      <option value="flagged">仅已标问题</option>
    </select>
    <div id="queueCount"></div>
    <div id="queue"></div>
  </aside>

  <section class="work">
    <div class="title-row">
      <div class="tinfo">
        <h1 id="clipTitle">—</h1>
        <span id="clipMeta">—</span>
      </div>
      <button id="toggleCompareBtn" onclick="quickToggleV3V4()" title="原地一键切 v3/v4 同帧对比">切 v3/v4 对比</button>
      <button id="modeFrameBtn" class="active" onclick="setViewMode('frame')">逐帧 SVG (F)</button>
      <button id="modeQcBtn" onclick="setViewMode('qc')">16格总览 (G)</button>
      <button onclick="navigateClip(-1)">← 上一条</button>
      <button onclick="navigateClip(1)">下一条 →</button>
      <button onclick="nextUndecided()">下一个未审 (U)</button>
    </div>
    <div id="notice" class="notice" hidden></div>

    <div class="opbar">
      <span class="muted" style="font-weight:600">视频级纠错:</span>
      <select id="activeTrackSel" title="当前操作鸟" style="font-size:12px;padding:3px 6px">
        <option value="b1">b1 (绿/青)</option>
        <option value="b2">b2 (橙/粉)</option>
      </select>
      <button class="op-btn" onclick="openHeadAbsentModal()" title="从当前帧起清除该鸟头与眼，保留鸟身和其他鸟">① 头消失区间 (Shift+B)</button>
      <button class="op-btn" onclick="openRetrackHeadModal()" title="以当前帧头框为锚，本地 GPU 自动重追该段">② 头框重追段 (Shift+R)</button>
      <button class="op-btn" onclick="openEyeHideModal()" title="清除区间眼点，保留头框与鸟身">③ 藏眼区间 (Shift+X)</button>
      <button class="op-btn" onclick="openRetrackEyeModal()" title="以当前帧眼点为锚，本地 GPU 双向重追该段">④ 眼点重追段 (Shift+P)</button>
      <button class="op-btn" onclick="openCrossingModal()" title="双鸟交叉身份/头眼互换纠正">⑤ 交叉纠正 (Shift+I)</button>
      <span style="margin-left:auto;display:flex;gap:4px">
        <button id="undoBtn" onclick="undo()" title="支持整段一键撤销">撤销 (Ctrl+Z)</button>
        <button id="redoBtn" onclick="redo()">重做</button>
      </span>
    </div>

    <div class="toolbar">
      <button data-tool="select" class="active" onclick="setTool('select')">V 选/调框</button>
      <button data-tool="pan" onclick="setTool('pan')">平移</button>
      <button data-tool="bird" onclick="setTool('bird')">B 鸟框</button>
      <button data-tool="head" onclick="setTool('head')">H 头框</button>
      <button data-tool="eye" onclick="setTool('eye')">E 眼点</button>
      <button id="deleteBtn" onclick="removeSelected()">删选中 (Del)</button>
      <button onclick="clearCurrentFrame()">本帧无鸟 (N)</button>
      <label class="small" style="margin-left:6px"><input id="showShapes" type="checkbox" checked onchange="renderCanvas()">框/眼</label>
      <label class="small"><input id="showPoly" type="checkbox" checked onchange="renderCanvas()">SAM轮廓</label>
      <label class="small"><input id="continuous" type="checkbox" checked>连续B→H→E</label>
      <button onclick="zoom(1.3)">−</button>
      <button onclick="zoom(1/1.3)">＋</button>
      <button onclick="zoomToTarget()">聚焦鸟头 (Z)</button>
      <button onclick="fit()">全图 (0)</button>
      <span id="zoomText" class="muted small">100%</span>
    </div>

    <div id="stageWrap">
      <svg id="canvas" viewBox="0 0 384 256" preserveAspectRatio="xMidYMid meet" tabindex="0">
        <image id="canvasImage" x="0" y="0" width="384" height="256" preserveAspectRatio="none"></image>
        <g id="polyLayer" pointer-events="none"></g>
        <g id="shapes"></g>
        <g id="preview" pointer-events="none"></g>
      </svg>
      <img id="qcView" alt="16-frame QC overview" onclick="setViewMode('frame')" title="点击切回逐帧精修" />
      <div id="busyOverlay">⏳ 本地 RTX 4080 正在重追该段…</div>
    </div>

    <div class="timeline-box">
      <canvas id="timelineCanvas" width="960" height="34"></canvas>
      <div class="transport">
        <div class="t-group">
          <button onclick="jumpFrame(0)">⏮ 0</button>
          <button onclick="stepFrame(-16)">◀ -16</button>
          <button onclick="stepFrame(-1)">‹ -1</button>
          <button id="playBtn" class="primary" onclick="togglePlay()">▶ 播放 (K)</button>
          <button onclick="stepFrame(1)">+1 ›</button>
          <button onclick="stepFrame(16)">+16 ▶</button>
          <select id="fpsSel" style="font-size:11px;padding:3px 5px">
            <option value="3">3 fps (0.125×)</option>
            <option value="6">6 fps (0.25×)</option>
            <option value="12" selected>12 fps (0.5×)</option>
            <option value="24">24 fps (1×)</option>
          </select>
        </div>
        <div class="t-group">
          <button onclick="jumpAnomaly(-1)">◀ 上一异常</button>
          <button onclick="jumpAnomaly(1)">下一异常 ▶</button>
          <button onclick="jumpNextEvent()">下一事件 (J)</button>
          <span class="frame-readout" id="frameReadout">#000 / 191 · 0.00s</span>
        </div>
      </div>
    </div>

    <div class="canvas-footer">
      <span><b>K</b>播放 · <b>,/.</b>±1帧 · <b>[/]</b>±16帧 · <b>F/G</b>切总览 · <b>Shift+B/R/X/P/I</b>视频级纠错 · <b>Ctrl+Z</b>整段撤销 · <b>Enter</b>通过并下一条</span>
      <span id="coordinates">—</span>
    </div>

    <div class="bottom">
      <div id="decisionPreview">—</div>
      <div class="actions">
        <button onclick="restoreFrameDraft()">恢复本帧</button>
        <button onclick="restoreClipDraft()">恢复整片</button>
        <button class="warn-btn" onclick="saveClip('flagged')">标记问题</button>
        <button class="primary" onclick="approveAndNext()">通过并下一条 ⏎</button>
      </div>
    </div>
  </section>

  <aside class="properties">
    <h2>视频信息</h2>
    <div id="clipSummary"></div>

    <h3>轨迹管理</h3>
    <div id="tracksBox" style="display:flex;flex-direction:column;gap:4px"></div>

    <h3>当前帧标注（点 × 删除）</h3>
    <div id="items"></div>
    <div id="geometry"></div>

    <h3>异常审计点（点击直跳）</h3>
    <div id="anomList"></div>

    <h3>事件锚点（点击直跳）</h3>
    <div id="eventsList"></div>

    <label class="small muted">复核备注
      <textarea id="notes" rows="2" placeholder="记录确认结论或残留问题…" oninput="S.notes=this.value;S.dirty=true"></textarea>
    </label>
  </aside>
</main>

<dialog id="opDialog">
  <h3 id="dlgTitle">视频级操作</h3>
  <div id="dlgBody"></div>
  <div class="dlg-actions">
    <button onclick="$('opDialog').close()">取消</button>
    <button id="dlgConfirm" class="primary">执行</button>
  </div>
</dialog>

<div id="toast" hidden></div>

<script>
"use strict";
const $ = id => document.getElementById(id);
const clone = x => JSON.parse(JSON.stringify(x));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

const TAB_NAMES = {
  rep_flagged: "1. 标红精修",
  rep_defocus: "2. 脱焦精修",
  polished: "3. 微调去抖",
  human_ok: "4. 您已确认",
  p0_suspect: "1. 必查存疑",
  p1_spot: "2. 建议抽查",
  non_v42: "3. 非v4.2选版",
  v3_flagged: "1. v3标红复验",
  v3_reg: "2. 回归验证",
  priority: "优先核查",
  sample32: "场景抽检32",
  empty: "空景负样本",
  all: "全部视频"
};
const STATE_COLORS = { E: "#22c55e", H: "#38bdf8", B: "#f59e0b", N: "#475569" };
const TRACK_COLORS = {
  b1: { bird: "#4ade80", head: "#38bdf8", eye: "#fde047" },
  b2: { bird: "#fb923c", head: "#f472b6", eye: "#fef08a" },
  b3: { bird: "#a78bfa", head: "#c084fc", eye: "#fde047" }
};

const S = {
  version: "v4",
  versions: [],
  tabs: {},
  stats: {},
  tab: "v3_flagged",
  filtered: [],
  clipId: null,
  clipData: null,
  droppedTracks: new Set(),
  frameOverrides: {},
  notes: "",
  dirty: false,
  viewMode: "frame",
  f: 0,
  playing: false,
  playTimer: null,
  items: [],
  nextItemSeq: 1,
  selected: new Set(),
  tool: "select",
  view: { x: 0, y: 0, w: 384, h: 256 },
  // Unified clip-level Undo/Redo stack (covers BOTH single-frame edits AND 30-frame interval ops!)
  undoStack: [],
  redoStack: [],
  gesture: null,
  space: false,
  tlDrag: false
};

let toastTimer = null;
function toast(msg) {
  $("toast").textContent = msg;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 2800);
}

function setBusy(on, msg = "⏳ 本地 RTX 4080 正在重追该段…") {
  $("busyOverlay").textContent = msg;
  $("busyOverlay").classList.toggle("show", on);
}

function svgEl(tag, attrs, parent) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, String(v));
  if (parent) parent.append(e);
  return e;
}

function inferState(inst) {
  if (inst.some(b => (b.e || []).length > 0)) return "E";
  if (inst.some(b => b.h != null)) return "H";
  if (inst.some(b => b.b != null)) return "B";
  return "N";
}

function getEffectiveFrame(fi) {
  const key = String(fi);
  if (S.frameOverrides[key]) return S.frameOverrides[key];
  const raw = S.clipData.frames[fi];
  const inst = (raw.inst || []).filter(b => !S.droppedTracks.has(b.id));
  const state = S.droppedTracks.size ? inferState(inst) : raw.s;
  return { s: state, inst, c: raw.c, overridden: false };
}

function instToItems(inst) {
  let seq = 1;
  const out = [];
  for (const b of inst) {
    const tid = b.id || "b1";
    if (b.b) out.push({ id: `${tid}_B_${seq++}`, tid, kind: "bird", box_xyxy: b.b.slice(), point_xy: null });
    if (b.h) out.push({ id: `${tid}_H_${seq++}`, tid, kind: "head", box_xyxy: b.h.slice(), point_xy: null });
    for (const ep of (b.e || [])) {
      out.push({ id: `${tid}_E_${seq++}`, tid, kind: "eye", box_xyxy: null, point_xy: ep.slice() });
    }
  }
  S.nextItemSeq = seq;
  return out;
}

function itemsToInst(items, rawInst) {
  const rawByTid = Object.fromEntries((rawInst || []).map(b => [b.id, b]));
  const byTid = {};
  for (const it of items) {
    const tid = it.tid || "b1";
    if (!byTid[tid]) byTid[tid] = { id: tid, b: null, h: null, e: [], p: rawByTid[tid]?.p || [],
      severe_border_clip: !!rawByTid[tid]?.severe_border_clip, eye_occluded: !!rawByTid[tid]?.eye_occluded };
    if (it.kind === "bird" && it.box_xyxy) byTid[tid].b = it.box_xyxy.slice();
    else if (it.kind === "head" && it.box_xyxy) byTid[tid].h = it.box_xyxy.slice();
    else if (it.kind === "eye" && it.point_xy) byTid[tid].e.push(it.point_xy.slice());
  }
  // Enforce E => H invariant on every manual edit too!
  for (const k of Object.keys(byTid)) {
    if (!byTid[k].h) byTid[k].e = [];
  }
  return Object.keys(byTid).sort().map(k => byTid[k]);
}

function pushClipUndo(label) {
  S.undoStack.push({ label, dropped: [...S.droppedTracks], overrides: clone(S.frameOverrides) });
  if (S.undoStack.length > 50) S.undoStack.shift();
  S.redoStack = [];
  S.dirty = true;
}

function undo() {
  if (!S.undoStack.length) return;
  S.redoStack.push({ label: "redo", dropped: [...S.droppedTracks], overrides: clone(S.frameOverrides) });
  const prev = S.undoStack.pop();
  S.droppedTracks = new Set(prev.dropped);
  S.frameOverrides = prev.overrides;
  S.dirty = true;
  loadCurrentFrameState();
  renderAll();
  toast(`已撤销: ${prev.label}`);
}

function redo() {
  if (!S.redoStack.length) return;
  S.undoStack.push({ label: "undo", dropped: [...S.droppedTracks], overrides: clone(S.frameOverrides) });
  const nxt = S.redoStack.pop();
  S.droppedTracks = new Set(nxt.dropped);
  S.frameOverrides = nxt.overrides;
  S.dirty = true;
  loadCurrentFrameState();
  renderAll();
  toast("已重做");
}

function commitCurrentFrameEdit() {
  const raw = S.clipData.frames[S.f];
  const inst = itemsToInst(S.items, raw.inst);
  S.frameOverrides[String(S.f)] = { s: inferState(inst), inst, c: false, overridden: true };
  S.dirty = true;
}

function editFrame(label, fn) {
  pushClipUndo(label);
  fn();
  commitCurrentFrameEdit();
  renderAll();
}

async function init(ver = "v4") {
  const r = await fetch(`/api/queue?ver=${encodeURIComponent(ver)}`);
  const d = await r.json();
  S.version = d.version;
  S.versions = d.versions;
  S.tabs = d.tabs;
  S.stats = d.stats;
  $("verSel").innerHTML = S.versions.map(v => `<option value="${v.id}" ${v.id===S.version?'selected':''}>${v.label}</option>`).join("");
  const tabKeys = Object.keys(S.tabs);
  if (!S.tabs[S.tab]) S.tab = tabKeys[0];
  $("sceneFilter").innerHTML = `<option value="">全部 ${d.scenarios.length} 场景</option>` +
    d.scenarios.map(s => `<option value="${s}">${s}</option>`).join("");
  renderTabs();
  renderQueue();
  if (S.filtered.length) await loadClip(S.filtered[0].clip_id);
}

async function switchVersion(ver, keepClip = true) {
  const prevClip = keepClip ? S.clipId : null;
  const prevF = S.f;
  const r = await fetch(`/api/queue?ver=${encodeURIComponent(ver)}`);
  const d = await r.json();
  S.version = d.version;
  S.versions = d.versions;
  S.tabs = d.tabs;
  S.stats = d.stats;
  $("verSel").value = S.version;
  if (!S.tabs[S.tab]) S.tab = Object.keys(S.tabs)[0];
  renderTabs();
  renderQueue();
  if (prevClip && (S.tabs.all || []).some(x => x.clip_id === prevClip)) {
    await loadClip(prevClip, prevF);
  } else if (S.filtered.length) {
    await loadClip(S.filtered[0].clip_id);
  }
}

async function quickToggleV3V4() {
  const ids = S.versions.map(v => v.id);
  if (ids.length < 2) { toast("暂无可切换版本"); return; }
  const curIdx = ids.indexOf(S.version);
  const target = ids[(curIdx + 1) % ids.length];
  await switchVersion(target, true);
  toast(`已切换至 ${S.version.toUpperCase()}（保持同帧 #${S.f}）`);
}

async function refreshQueueOnly() {
  const r = await fetch(`/api/queue?ver=${encodeURIComponent(S.version)}`);
  const d = await r.json();
  S.tabs = d.tabs;
  S.stats = d.stats;
  renderTabs();
  renderQueue();
}

function renderTabs() {
  const el = $("tabs");
  el.replaceChildren();
  for (const [k, arr] of Object.entries(S.tabs)) {
    const done = arr.filter(x => x.status === "approved" || x.status === "edited_approved").length;
    const b = document.createElement("button");
    b.className = k === S.tab ? "active" : "";
    b.textContent = `${TAB_NAMES[k] || k} (${done}/${arr.length})`;
    b.onclick = () => {
      S.tab = k;
      renderTabs();
      renderQueue();
      if (S.filtered.length) loadClip(S.filtered[0].clip_id);
    };
    el.append(b);
  }
  const st = S.stats;
  $("progress").textContent = `${S.version.toUpperCase()} 通过 ${st.approved || 0}/${st.total || 0}`;
}

function renderQueue() {
  const q = $("search").value.trim().toLowerCase();
  const scF = $("sceneFilter").value;
  const stF = $("statusFilter").value;
  const arr = S.tabs[S.tab] || [];
  S.filtered = arr.filter(r => {
    const okQ = !q || r.clip_id.toLowerCase().includes(q) || r.scenario.toLowerCase().includes(q) || (r.reason || "").toLowerCase().includes(q);
    const okSc = !scF || r.scenario === scF;
    const isDone = r.status === "approved" || r.status === "edited_approved";
    const okSt = stF === "all" || (stF === "todo" && r.status === "todo") || (stF === "done" && isDone) || (stF === "flagged" && r.status === "flagged");
    return okQ && okSc && okSt;
  });
  $("queueCount").textContent = `显示 ${S.filtered.length} / ${arr.length} 条`;
  const box = $("queue");
  box.replaceChildren();
  for (const r of S.filtered) {
    const b = document.createElement("button");
    const cls = [r.clip_id === S.clipId ? "active" : ""];
    let stTxt = "待审";
    if (r.status === "approved") { cls.push("approved"); stTxt = "✓ 通过"; }
    else if (r.status === "edited_approved") { cls.push("edited"); stTxt = `✎ 已修(${r.edited_frames}帧)`; }
    else if (r.status === "flagged") { cls.push("flagged"); stTxt = "⚑ 问题"; }
    b.className = cls.join(" ");
    const tag = S.version === "final"
      ? (r.curation_source === "agent_repaired_flagged" ? "🔧标红已修" : (r.curation_source === "agent_repaired_defocus" ? "🎯脱焦已修" : (r.curation_source === "agent_polished" ? "✨微调去抖" : (r.curation_source === "human_confirmed" ? "✓人工确认" : "自动通过"))))
      : (S.version === "best"
        ? `${r.review_tier === "P0_MUST_REVIEW" ? "🔴" : (r.review_tier === "P1_SPOT_CHECK" ? "🟡" : "")}[${r.selected_version === "all248_v42" ? "v4.2" : r.selected_version}]`
        : (r.v3_flagged ? "原v3标红" : (r.anomalies ? `⚡${r.anomalies}异常` : (r.tracks.length > 1 ? `K=${r.tracks.length}` : ""))));
    b.innerHTML = `<div class="q-top"><strong>${r.clip_id}</strong><span class="q-st">${stTxt}</span></div>` +
      `<div class="q-sub"><span>${r.scenario}</span><span>${tag}</span></div>`;
    b.onclick = () => loadClip(r.clip_id);
    box.append(b);
  }
}

async function loadClip(cid, preserveFrame = null) {
  stopPlay();
  $("saveState").textContent = "载入中…";
  const resp = await fetch(`/api/clip?ver=${encodeURIComponent(S.version)}&id=${encodeURIComponent(cid)}`);
  if (!resp.ok) { toast("加载失败: " + cid); return; }
  S.clipData = await resp.json();
  S.clipId = cid;
  const dec = S.clipData.decision || {};
  S.droppedTracks = new Set(dec.dropped_tracks || []);
  S.frameOverrides = clone(dec.frame_overrides || {});
  S.notes = dec.notes || "";
  S.dirty = false;
  S.undoStack = [];
  S.redoStack = [];
  S.view = { x: 0, y: 0, w: 384, h: 256 };
  setTool("select");

  if (preserveFrame !== null) {
    S.f = clamp(preserveFrame, 0, S.clipData.frames.length - 1);
  } else {
    const firstAnom = (S.clipData.anomalies || [])[0];
    S.f = firstAnom ? firstAnom.frame : 0;
  }

  $("qcView").src = `/api/qc?ver=${encodeURIComponent(S.version)}&id=${encodeURIComponent(cid)}&v=${Date.now()}`;
  loadCurrentFrameState();
  renderQueue();
  renderAll();
  const actBtn = $("queue").querySelector("button.active");
  if (actBtn) actBtn.scrollIntoView({ block: "nearest" });
}

function loadCurrentFrameState() {
  if (!S.clipData) return;
  const eff = getEffectiveFrame(S.f);
  S.items = instToItems(eff.inst);
  S.selected.clear();
  $("canvasImage").setAttribute("href", `/api/frame?id=${encodeURIComponent(S.clipId)}&f=${S.f}`);
}

function jumpFrame(fi) {
  if (!S.clipData) return;
  S.f = clamp(Math.round(fi), 0, S.clipData.frames.length - 1);
  loadCurrentFrameState();
  renderAll();
}

function stepFrame(delta) { jumpFrame(S.f + delta); }

function togglePlay() { S.playing ? stopPlay() : startPlay(); }
function startPlay() {
  if (!S.clipData || S.playing) return;
  if (S.viewMode === "qc") setViewMode("frame");
  S.playing = true;
  $("playBtn").textContent = "⏸ 暂停 (K)";
  const fps = Number($("fpsSel").value) || 12;
  S.playTimer = setInterval(() => {
    S.f = (S.f + 1) % S.clipData.frames.length;
    loadCurrentFrameState();
    renderCanvas();
    renderTimeline();
    renderFrameInfoOnly();
  }, Math.round(1000 / fps));
}
function stopPlay() {
  S.playing = false;
  if (S.playTimer) { clearInterval(S.playTimer); S.playTimer = null; }
  $("playBtn").textContent = "▶ 播放 (K)";
}

function setViewMode(mode) {
  if (mode === "qc") stopPlay();
  S.viewMode = mode;
  $("modeFrameBtn").classList.toggle("active", mode === "frame");
  $("modeQcBtn").classList.toggle("active", mode === "qc");
  $("canvas").classList.toggle("hidden", mode === "qc");
  $("qcView").classList.toggle("active", mode === "qc");
}

function setTool(t) {
  S.tool = t;
  document.querySelectorAll("[data-tool]").forEach(b => b.classList.toggle("active", b.dataset.tool === t));
  renderCanvas();
}

function fit() { S.view = { x: 0, y: 0, w: 384, h: 256 }; renderCanvas(); }
function zoom(factor, pivot) {
  const old = S.view;
  const p = pivot || { x: old.x + old.w / 2, y: old.y + old.h / 2 };
  const w = clamp(old.w * factor, 24, 576);
  const ratio = w / old.w;
  S.view = { x: p.x - (p.x - old.x) * ratio, y: p.y - (p.y - old.y) * ratio, w, h: w * 2 / 3 };
  renderCanvas();
}
function zoomToTarget() {
  if (S.view.w < 260) { fit(); return; }
  const tid = $("activeTrackSel").value;
  const eyes = S.items.filter(x => x.kind === "eye" && x.tid === tid).map(x => x.point_xy);
  const heads = S.items.filter(x => x.kind === "head" && x.tid === tid).map(x => x.box_xyxy);
  const allHeads = heads.length ? heads : S.items.filter(x => x.kind === "head").map(x => x.box_xyxy);
  const allBirds = S.items.filter(x => x.kind === "bird").map(x => x.box_xyxy);
  let cx = 192, cy = 128, w = 96;
  if (eyes.length) { cx = eyes[0][0]; cy = eyes[0][1]; w = 80; }
  else if (allHeads.length) { const b = allHeads[0]; cx = (b[0]+b[2])/2; cy = (b[1]+b[3])/2; w = clamp(Math.max(b[2]-b[0], b[3]-b[1])*3.5, 64, 220); }
  else if (allBirds.length) { const b = allBirds[0]; cx = (b[0]+b[2])/2; cy = (b[1]+b[3])/2; w = clamp(Math.max(b[2]-b[0], b[3]-b[1])*2.0, 80, 280); }
  const h = w * 2 / 3;
  S.view = { x: clamp(cx - w/2, 0, 384 - w), y: clamp(cy - h/2, 0, 256 - h), w, h };
  renderCanvas();
}

// ==================== 4 ATOMIC VIDEO-LEVEL OPERATIONS ====================
function findContiguousHeadSpan(bid, f0) {
  const n = S.clipData.frames.length;
  let end = f0;
  for (let f = f0; f < n; f++) {
    const b = getEffectiveFrame(f).inst.find(x => x.id === bid);
    if (!b || (!b.b && !b.h)) break;
    end = f;
  }
  return end;
}

function openModal(title, html, onConfirm) {
  stopPlay();
  $("dlgTitle").textContent = title;
  $("dlgBody").innerHTML = html;
  const btn = $("dlgConfirm");
  btn.onclick = async () => {
    $("opDialog").close();
    await onConfirm();
  };
  $("opDialog").showModal();
}

function openHeadAbsentModal() {
  if (!S.clipData) return;
  const bid = $("activeTrackSel").value;
  const defEnd = findContiguousHeadSpan(bid, S.f);
  openModal(
    `① 头消失区间 (${bid} 清除头框与眼点)`,
    `<p class="small muted">保留 <b>${bid}</b> 的鸟身框/掩码以及其他鸟的所有标注，仅清空所选区间内 <b>${bid}</b> 的头框与眼点（自动变为 B 状态）。支持一键 Ctrl+Z 撤销。</p>
     <div class="dlg-row"><label>目标鸟</label><input id="mBid" value="${bid}" readonly></div>
     <div class="dlg-row"><label>起始帧</label><input id="mS" type="number" min="0" max="191" value="${S.f}"></div>
     <div class="dlg-row"><label>结束帧</label><input id="mE" type="number" min="0" max="191" value="${defEnd}"></div>`,
    async () => {
      const s = clamp(Number($("mS").value), 0, S.clipData.frames.length - 1);
      const e = clamp(Number($("mE").value), s, S.clipData.frames.length - 1);
      pushClipUndo(`头消失区间 ${bid} [#${s}..#${e}]`);
      for (let f = s; f <= e; f++) {
        const eff = clone(getEffectiveFrame(f));
        for (const b of eff.inst) {
          if (b.id === bid) { b.h = null; b.e = []; }
        }
        S.frameOverrides[String(f)] = { s: inferState(eff.inst), inst: eff.inst, c: false, overridden: true };
      }
      loadCurrentFrameState();
      renderAll();
      toast(`已清除 ${bid} 头/眼 [#${s}..#${e}] (${e - s + 1} 帧)`);
    }
  );
}

function openEyeHideModal() {
  if (!S.clipData) return;
  const bid = $("activeTrackSel").value;
  const defEnd = Math.min(S.clipData.frames.length - 1, S.f + 24);
  openModal(
    `③ 隐藏眼点区间 (${bid} 保留头框→H)`,
    `<p class="small muted">清空区间内 <b>${bid}</b> 的眼点（保留鸟身、头框和其他鸟）。支持一键 Ctrl+Z 撤销。</p>
     <div class="dlg-row"><label>起始帧</label><input id="mS" type="number" min="0" max="191" value="${S.f}"></div>
     <div class="dlg-row"><label>结束帧</label><input id="mE" type="number" min="0" max="191" value="${defEnd}"></div>`,
    async () => {
      const s = clamp(Number($("mS").value), 0, S.clipData.frames.length - 1);
      const e = clamp(Number($("mE").value), s, S.clipData.frames.length - 1);
      pushClipUndo(`藏眼区间 ${bid} [#${s}..#${e}]`);
      for (let f = s; f <= e; f++) {
        const eff = clone(getEffectiveFrame(f));
        for (const b of eff.inst) {
          if (b.id === bid) { b.e = []; }
        }
        S.frameOverrides[String(f)] = { s: inferState(eff.inst), inst: eff.inst, c: false, overridden: true };
      }
      loadCurrentFrameState();
      renderAll();
      toast(`已隐藏 ${bid} 眼点 [#${s}..#${e}]`);
    }
  );
}

function openRetrackHeadModal() {
  if (!S.clipData) return;
  const bid = $("activeTrackSel").value;
  const hItem = S.items.find(x => x.tid === bid && x.kind === "head" && x.box_xyxy);
  if (!hItem) { toast(`请先在当前帧为 ${bid} 画出正确头框 (按 H)，再按 Shift+R 重追！`); return; }
  const sDef = Math.max(0, S.f - 24);
  const eDef = Math.min(S.clipData.frames.length - 1, S.f + 24);
  openModal(
    `② 头框单帧锚定 → 本地 GPU 重追 (${bid})`,
    `<p class="small muted">以当前帧 <b>#${S.f}</b> 的 <b>${bid}</b> 头框为人工锁定锚点，调用本机 RTX 4080 CoTracker3 双向重追该区间（出画自动消失，不碰鸟身和其他鸟）。</p>
     <div class="dlg-row"><label>区间起点</label><input id="mS" type="number" min="0" max="191" value="${sDef}"></div>
     <div class="dlg-row"><label>区间终点</label><input id="mE" type="number" min="0" max="191" value="${eDef}"></div>`,
    async () => {
      const s = clamp(Number($("mS").value), 0, S.f);
      const e = clamp(Number($("mE").value), S.f, S.clipData.frames.length - 1);
      setBusy(true, `⏳ 本地 GPU 重追 ${bid} 头框 [#${s}..#${e}]…`);
      try {
        const baseFrames = S.clipData.frames.map((_, fi) => getEffectiveFrame(fi));
        const resp = await fetch("/api/op/retrack_head", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            clip_id: S.clipId, bird_id: bid, anchor_f: S.f,
            anchor_head: hItem.box_xyxy, seg_start: s, seg_end: e, base_frames: baseFrames
          })
        });
        const res = await resp.json();
        if (!res.ok) throw new Error(res.error || "failed");
        pushClipUndo(`重追头框 ${bid} [#${s}..#${e}]`);
        Object.assign(S.frameOverrides, res.overrides);
        loadCurrentFrameState();
        renderAll();
        toast(`✓ 已重追 ${bid} 头框 ${res.count} 帧（可 Ctrl+Z 撤销）`);
      } catch (err) {
        toast("重追失败: " + err.message);
      } finally {
        setBusy(false);
      }
    }
  );
}

function openRetrackEyeModal() {
  if (!S.clipData) return;
  const bid = $("activeTrackSel").value;
  const eItems = S.items.filter(x => x.tid === bid && x.kind === "eye" && x.point_xy);
  if (!eItems.length) { toast(`请先在当前帧为 ${bid} 点出 1 或 2 个瞳孔 (按 E)，再按 Shift+P 重追！`); return; }
  const sDef = Math.max(0, S.f - 28);
  const eDef = Math.min(S.clipData.frames.length - 1, S.f + 28);
  openModal(
    `④ 眼点单/双点锚定 → 本地 GPU 双向重追 (${bid})`,
    `<p class="small muted">以当前帧 <b>#${S.f}</b> 的 ${eItems.length} 个眼点为锚点，本地 RTX 4080 双向重追（自动停在遮挡/无头边界）。</p>
     <div class="dlg-row"><label>区间起点</label><input id="mS" type="number" min="0" max="191" value="${sDef}"></div>
     <div class="dlg-row"><label>区间终点</label><input id="mE" type="number" min="0" max="191" value="${eDef}"></div>
     <div class="dlg-row"><label>模式</label><select id="mMode"><option value="replace">替换区间全部眼点</option><option value="append">追加保留另一只眼（补第二眼）</option></select></div>`,
    async () => {
      const s = clamp(Number($("mS").value), 0, S.f);
      const e = clamp(Number($("mE").value), S.f, S.clipData.frames.length - 1);
      const replaceAll = $("mMode").value === "replace";
      setBusy(true, `⏳ 本地 GPU 重追 ${bid} 眼点 [#${s}..#${e}]…`);
      try {
        const baseFrames = S.clipData.frames.map((_, fi) => getEffectiveFrame(fi));
        const resp = await fetch("/api/op/retrack_eye", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            clip_id: S.clipId, bird_id: bid, anchor_f: S.f,
            anchor_eyes: eItems.map(x => x.point_xy), seg_start: s, seg_end: e,
            base_frames: baseFrames, replace_all_eyes: replaceAll
          })
        });
        const res = await resp.json();
        if (!res.ok) throw new Error(res.error || "failed");
        pushClipUndo(`重追眼点 ${bid} [#${s}..#${e}]`);
        Object.assign(S.frameOverrides, res.overrides);
        loadCurrentFrameState();
        renderAll();
        toast(`✓ 已重追 ${bid} 眼点 ${res.count} 帧（可 Ctrl+Z 撤销）`);
      } catch (err) {
        toast("重追失败: " + err.message);
      } finally {
        setBusy(false);
      }
    }
  );
}

function openCrossingModal() {
  if (!S.clipData) return;
  const bid = $("activeTrackSel").value;
  openModal(
    `⑤ 双鸟交叉身份/头眼纠正`,
    `<div class="dlg-row"><label>操作类型</label>
       <select id="mOp">
         <option value="swap_heads">区间内互换 b1/b2 的头框与眼点（保留鸟身）</option>
         <option value="swap_ids">从起始帧起互换 b1/b2 完整身份</option>
         <option value="drop_head">区间内清除 ${bid} 的串头/被遮头眼</option>
       </select>
     </div>
     <div class="dlg-row"><label>起始帧</label><input id="mS" type="number" min="0" max="191" value="${S.f}"></div>
     <div class="dlg-row"><label>结束帧</label><input id="mE" type="number" min="0" max="191" value="${Math.min(191, S.f + 16)}"></div>`,
    async () => {
      const op = $("mOp").value;
      const s = clamp(Number($("mS").value), 0, S.clipData.frames.length - 1);
      const e = op === "swap_ids" ? S.clipData.frames.length - 1 : clamp(Number($("mE").value), s, S.clipData.frames.length - 1);
      pushClipUndo(`交叉纠正 ${op} [#${s}..#${e}]`);
      for (let f = s; f <= e; f++) {
        const eff = clone(getEffectiveFrame(f));
        const i1 = eff.inst.find(x => x.id === "b1");
        const i2 = eff.inst.find(x => x.id === "b2");
        if (op === "swap_heads" && i1 && i2) {
          const th = i1.h, te = i1.e;
          i1.h = i2.h; i1.e = i2.e;
          i2.h = th; i2.e = te;
        } else if (op === "swap_ids") {
          for (const b of eff.inst) {
            if (b.id === "b1") b.id = "b2";
            else if (b.id === "b2") b.id = "b1";
          }
        } else if (op === "drop_head") {
          const t = eff.inst.find(x => x.id === bid);
          if (t) { t.h = null; t.e = []; }
        }
        S.frameOverrides[String(f)] = { s: inferState(eff.inst), inst: eff.inst, c: false, overridden: true };
      }
      loadCurrentFrameState();
      renderAll();
      toast(`✓ 已完成交叉纠正 [#${s}..#${e}]`);
    }
  );
}

// ==================== TIMELINE & RENDERING ====================
function renderTimeline() {
  if (!S.clipData) return;
  const cv = $("timelineCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const n = S.clipData.frames.length;
  const fw = W / n;
  ctx.clearRect(0, 0, W, H);

  for (let i = 0; i < n; i++) {
    const eff = getEffectiveFrame(i);
    ctx.fillStyle = STATE_COLORS[eff.s] || "#475569";
    ctx.fillRect(i * fw, 8, Math.ceil(fw), H - 14);
    if (S.frameOverrides[String(i)]) {
      ctx.fillStyle = "#e0f2fe";
      ctx.fillRect(i * fw, H - 5, Math.ceil(fw), 4);
    }
    if (eff.c) {
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(i * fw - 1, 0, Math.max(3, fw + 2), 7);
    }
  }
  ctx.fillStyle = "rgba(255,255,255,0.4)";
  for (let k = 0; k < n; k += 16) ctx.fillRect(k * fw, H - 6, 1.5, 6);

  // Anomaly markers (orange-red triangles on top)
  ctx.fillStyle = "#f97316";
  for (const a of (S.clipData.anomalies || [])) {
    const x = (a.frame + 0.5) * fw;
    ctx.fillRect(x - 2, 0, 4, 7);
  }
  // Event diamonds
  ctx.fillStyle = "#fde047";
  for (const ev of (S.clipData.events || [])) {
    const ef = ev.start_frame ?? ev.t_start_frame ?? 0;
    const x = (ef + 0.5) * fw;
    ctx.beginPath();
    ctx.moveTo(x, 1); ctx.lineTo(x + 3.2, 4.5); ctx.lineTo(x, 8); ctx.lineTo(x - 3.2, 4.5);
    ctx.closePath(); ctx.fill();
  }

  const px = (S.f + 0.5) * fw;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(px - 1.2, 0, 2.4, H);
}

function renderCanvas() {
  const polyG = $("polyLayer"), shpG = $("shapes");
  polyG.replaceChildren();
  shpG.replaceChildren();
  if (!S.clipData) return;

  const scale = S.view.w / 384;
  const sw = Math.max(0.18, 0.8 * scale);

  if ($("showPoly").checked) {
    const eff = getEffectiveFrame(S.f);
    for (const b of eff.inst) {
      const col = (TRACK_COLORS[b.id] || TRACK_COLORS.b1).bird;
      for (const poly of (b.p || [])) {
        if (!poly || poly.length < 3) continue;
        const pts = poly.map(pt => `${pt[0]},${pt[1]}`).join(" ");
        svgEl("polygon", { points: pts, fill: col, "fill-opacity": 0.16, stroke: col, "stroke-width": sw * 0.65, "stroke-opacity": 0.75 }, polyG);
      }
    }
  }

  if ($("showShapes").checked) {
    const ordered = [
      ...S.items.filter(x => x.kind === "bird"),
      ...S.items.filter(x => x.kind === "head"),
      ...S.items.filter(x => x.kind === "eye")
    ];
    for (const it of ordered) {
      const tc = TRACK_COLORS[it.tid] || TRACK_COLORS.b1;
      const col = tc[it.kind] || "#fff";
      const isSel = S.selected.has(it.id);
      const g = svgEl("g", { "data-id": it.id, class: "shape" }, shpG);
      if (it.box_xyxy) {
        const [x1, y1, x2, y2] = it.box_xyxy;
        svgEl("rect", { x: x1, y: y1, width: x2-x1, height: y2-y1, fill: "transparent", stroke: "#0b1120", "stroke-width": sw * (isSel ? 2.5 : 1.7), "pointer-events": "none" }, g);
        svgEl("rect", { x: x1, y: y1, width: x2-x1, height: y2-y1, fill: isSel ? col : "transparent", "fill-opacity": isSel ? 0.14 : 0, stroke: isSel ? "#ffffff" : col, "stroke-width": sw * (isSel ? 1.5 : 1.0), "pointer-events": "all" }, g);
        if (it.kind === "bird") {
          svgEl("text", { x: x1 + 2*scale, y: Math.max(8*scale, y1 - 2*scale), fill: col, "font-size": 7.5*scale, "font-weight": "700", "pointer-events": "none" }, g).textContent = it.tid;
        }
        if (isSel && S.selected.size === 1) {
          const hs = 2.6 * scale;
          [[x1,y1],[x2,y1],[x2,y2],[x1,y2]].forEach(([hx, hy], idx) => {
            svgEl("rect", { x: hx - hs/2, y: hy - hs/2, width: hs, height: hs, fill: "#121820", stroke: col, "stroke-width": sw * 0.9, "data-handle": idx, "data-id": it.id, class: "handle" }, g);
          });
        }
      } else if (it.point_xy) {
        const [ex, ey] = it.point_xy;
        svgEl("circle", { cx: ex, cy: ey, r: 5.2 * scale, fill: "transparent", "pointer-events": "all" }, g);
        svgEl("circle", { cx: ex, cy: ey, r: 2.3 * scale, fill: "none", stroke: "#0b1120", "stroke-width": sw * 2.1, "pointer-events": "none" }, g);
        svgEl("circle", { cx: ex, cy: ey, r: 2.3 * scale, fill: col, stroke: isSel ? "#ffffff" : "#ef4444", "stroke-width": sw * 0.9, "pointer-events": "none" }, g);
      }
    }
  }

  $("canvas").setAttribute("viewBox", `${S.view.x} ${S.view.y} ${S.view.w} ${S.view.h}`);
  $("zoomText").textContent = `${Math.round(384 / S.view.w * 100)}%`;
  $("canvas").style.cursor = (S.space || S.tool === "pan") ? "grab" : (S.tool === "select" ? "default" : "crosshair");
}

function renderFrameInfoOnly() {
  if (!S.clipData) return;
  const eff = getEffectiveFrame(S.f);
  const sec = (S.f / 24.0).toFixed(2);
  $("frameReadout").textContent = `#${String(S.f).padStart(3,"0")} / ${S.clipData.frames.length - 1} · ${sec}s · [${eff.s}]`;
  const nb = S.items.filter(x => x.kind === "bird").length;
  const nh = S.items.filter(x => x.kind === "head").length;
  const ne = S.items.filter(x => x.kind === "eye").length;
  $("decisionPreview").textContent = `[${S.version.toUpperCase()}] 帧 #${S.f} (${eff.s})：鸟 ${nb} · 头 ${nh} · 眼 ${ne}   |   已改 ${Object.keys(S.frameOverrides).length} 帧`;
}

function renderAll() {
  if (!S.clipData) return;
  const c = S.clipData.clip;
  const idx = S.filtered.findIndex(x => x.clip_id === S.clipId);
  $("clipTitle").textContent = `${S.clipId} · ${c.scenario}`;
  $("clipMeta").textContent = `${S.version.toUpperCase()} · 第 ${idx >= 0 ? idx + 1 : "-"}/${S.filtered.length} 条 · ${c.frame_count} 帧`;

  const decStatus = (S.clipData.decision || {}).status || "todo";
  $("saveState").textContent = S.dirty ? "未保存修改" : (decStatus === "todo" ? "待审核" : (decStatus === "flagged" ? "已标问题" : "已保存通过"));

  const nEl = $("notice");
  const fb = S.clipData.v3_feedback || {};
  const si = S.clipData.selection_info || null;
  if (S.version === "final" && si) {
    nEl.hidden = false;
    const cs = si.curation_source || "";
    nEl.className = cs.startsWith("agent_repaired") ? "notice" : "notice ok";
    const lblMap = {
      agent_repaired_flagged: "🔧 标红已精修",
      agent_repaired_defocus: "🎯 脱焦已精修",
      agent_polished: "✨ 微调去抖",
      human_confirmed: "✓ 您已人工确认",
      auto_verified_clean: "✓ 自动核验无异常"
    };
    const frTxt = (si.suspect_frames || []).length ? ` ｜ 重点帧: #${si.suspect_frames.join(", #")}` : "";
    nEl.textContent = `${lblMap[cs] || cs} · [${si.selected_version}]${frTxt} — ${si.review_note}`;
  } else if (S.version === "best" && si) {
    nEl.hidden = false;
    const isP0 = si.review_tier === "P0_MUST_REVIEW";
    const isP1 = si.review_tier === "P1_SPOT_CHECK";
    nEl.className = isP0 ? "notice" : (isP1 ? "notice" : "notice ok");
    const tierLbl = isP0 ? "🔴 必查存疑" : (isP1 ? "🟡 建议抽查" : "✓ 已择优");
    const frTxt = (si.suspect_frames || []).length ? ` ｜ 定位帧: #${si.suspect_frames.join(", #")}` : "";
    nEl.textContent = `${tierLbl} · 选定版本 [${si.selected_version}]${frTxt} — ${si.review_note}`;
  } else if (fb.status === "flagged") {
    nEl.hidden = false;
    nEl.className = S.version === "v4" ? "notice ok" : "notice";
    nEl.textContent = `原 v3 标红备注：${fb.notes || "（无文字备注）"}   ${S.version === "v4" ? "← 请核验 v4 修复结果！" : ""}`;
  } else {
    nEl.hidden = true;
  }

  const sc = { E: 0, H: 0, B: 0, N: 0 };
  let dualEye = 0;
  const allTids = new Set();
  for (let i = 0; i < S.clipData.frames.length; i++) {
    const ef = getEffectiveFrame(i);
    sc[ef.s] = (sc[ef.s] || 0) + 1;
    if (ef.inst.some(b => (b.e || []).length >= 2)) dualEye++;
    for (const b of S.clipData.frames[i].inst) allTids.add(b.id);
  }
  const stPill = decStatus === "approved" || decStatus === "edited_approved"
    ? `<span class="pill ok">已通过</span>`
    : (decStatus === "flagged" ? `<span class="pill err">已标问题</span>` : `<span class="pill warn">待审</span>`);
  const selBadge = (S.version === "best" || S.version === "final") && si ? `<span class="pill ok">源: ${si.selected_version}</span>` : "";
  $("clipSummary").innerHTML = stPill + `<span class="pill info">${S.version.toUpperCase()} · ${c.scenario}</span>` + selBadge +
    (dualEye ? `<span class="pill ok">双眼 ${dualEye} 帧</span>` : "") +
    `<div class="small muted">E=${sc.E} · H=${sc.H} · B=${sc.B} · N=${sc.N}</div>`;

  // Tracks
  const tb = $("tracksBox");
  tb.replaceChildren();
  if (!allTids.size) {
    tb.innerHTML = `<div class="small muted">纯负样本（无鸟）</div>`;
  } else {
    for (const tid of [...allTids].sort()) {
      const dropped = S.droppedTracks.has(tid);
      const col = (TRACK_COLORS[tid] || TRACK_COLORS.b1).bird;
      const row = document.createElement("div");
      row.className = "track-row";
      row.innerHTML = `<span><b style="color:${col}">■ ${tid}</b> ${dropped ? '<span class="muted">(已剔除)</span>' : ""}</span>`;
      const btn = document.createElement("button");
      btn.style.fontSize = "11px"; btn.style.padding = "2px 7px";
      btn.className = dropped ? "" : "danger";
      btn.textContent = dropped ? "恢复" : "整片剔除";
      btn.onclick = () => {
        pushClipUndo(`${dropped ? "恢复" : "剔除"}轨迹 ${tid}`);
        if (dropped) S.droppedTracks.delete(tid);
        else S.droppedTracks.add(tid);
        loadCurrentFrameState();
        renderAll();
      };
      row.append(btn);
      tb.append(row);
    }
  }

  // Items list
  const listEl = $("items");
  listEl.replaceChildren();
  for (const it of S.items) {
    const row = document.createElement("div");
    row.className = "item-row";
    const btn = document.createElement("button");
    btn.className = "sel-btn" + (S.selected.has(it.id) ? " active" : "");
    const tc = TRACK_COLORS[it.tid] || TRACK_COLORS.b1;
    btn.style.borderLeft = `3px solid ${tc[it.kind]}`;
    const kzh = { bird: "鸟身", head: "鸟头", eye: "鸟眼" }[it.kind];
    const coords = it.box_xyxy ? it.box_xyxy.map(v => v.toFixed(1)).join(", ") : it.point_xy.map(v => v.toFixed(1)).join(", ");
    btn.textContent = `${it.tid}·${kzh} [${coords}]`;
    btn.onclick = () => { S.selected = new Set([it.id]); $("activeTrackSel").value = it.tid; renderAll(); };
    const del = document.createElement("button");
    del.className = "del-btn"; del.textContent = "×";
    del.onclick = () => editFrame(`删除 ${it.tid} ${kzh}`, () => { S.items = S.items.filter(x => x.id !== it.id); S.selected.delete(it.id); });
    row.append(btn, del);
    listEl.append(row);
  }

  // Geometry editor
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
          const lb = document.createElement("label"); lb.textContent = lbls[i];
          const inp = document.createElement("input"); inp.type = "number"; inp.step = "0.5"; inp.value = v.toFixed(1);
          inp.onchange = () => {
            const num = parseFloat(inp.value);
            if (!Number.isFinite(num)) return;
            editFrame("微调坐标", () => {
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

  // Anomalies list
  const aEl = $("anomList");
  aEl.replaceChildren();
  const anoms = S.clipData.anomalies || [];
  if (!anoms.length) {
    aEl.innerHTML = `<div class="small muted">无自动审计异常点</div>`;
  } else {
    for (const a of anoms) {
      const b = document.createElement("button");
      b.className = "ev-btn";
      b.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis">${a.bird_id} · ${(a.reasons || [a.kind])[0]}</span><span class="muted">#${a.frame}</span>`;
      b.onclick = () => { if (S.viewMode === "qc") setViewMode("frame"); jumpFrame(a.frame); };
      aEl.append(b);
    }
  }

  // Events list
  const evEl = $("eventsList");
  evEl.replaceChildren();
  const evs = S.clipData.events || [];
  if (!evs.length) {
    evEl.innerHTML = `<div class="small muted">无事件</div>`;
  } else {
    for (const ev of evs) {
      const f0 = ev.start_frame ?? ev.t_start_frame ?? 0;
      const b = document.createElement("button");
      b.className = "ev-btn";
      b.innerHTML = `<span>${ev.kind || "event"}</span><span class="muted">#${f0}</span>`;
      b.onclick = () => { if (S.viewMode === "qc") setViewMode("frame"); jumpFrame(f0); };
      evEl.append(b);
    }
  }

  if (document.activeElement !== $("notes")) $("notes").value = S.notes;
  $("deleteBtn").disabled = S.selected.size === 0;
  $("undoBtn").disabled = S.undoStack.length === 0;
  $("redoBtn").disabled = S.redoStack.length === 0;
  renderFrameInfoOnly();
  renderTimeline();
  renderCanvas();
}

function clearCurrentFrame() {
  editFrame(`本帧 #${S.f} 设无鸟`, () => { S.items = []; S.selected.clear(); });
  toast(`已将帧 #${S.f} 设为 N`);
}
function restoreFrameDraft() {
  pushClipUndo(`恢复帧 #${S.f}`);
  delete S.frameOverrides[String(S.f)];
  loadCurrentFrameState();
  renderAll();
}
function restoreClipDraft() {
  pushClipUndo("恢复整片初稿");
  S.droppedTracks.clear();
  S.frameOverrides = {};
  loadCurrentFrameState();
  renderAll();
}
function removeSelected() {
  if (!S.selected.size) return;
  const ids = new Set(S.selected);
  editFrame("删除选中项", () => { S.items = S.items.filter(x => !ids.has(x.id)); S.selected.clear(); });
}

function jumpAnomaly(dir) {
  const fs = [...new Set((S.clipData?.anomalies || []).map(a => a.frame))].sort((a,b) => a-b);
  if (!fs.length) { toast("本片无审计异常点"); return; }
  let tgt;
  if (dir > 0) tgt = fs.find(f => f > S.f) ?? fs[0];
  else tgt = [...fs].reverse().find(f => f < S.f) ?? fs[fs.length - 1];
  if (S.viewMode === "qc") setViewMode("frame");
  jumpFrame(tgt);
}

function jumpNextEvent() {
  const fs = [...new Set((S.clipData?.events || []).map(e => e.start_frame ?? e.t_start_frame ?? 0))].sort((a,b) => a-b);
  if (!fs.length) { toast("本片无事件"); return; }
  const nxt = fs.find(f => f > S.f) ?? fs[0];
  if (S.viewMode === "qc") setViewMode("frame");
  jumpFrame(nxt);
}

async function saveClip(status) {
  if (!S.clipId) return false;
  const resp = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      version: S.version,
      clip_id: S.clipId,
      status,
      dropped_tracks: [...S.droppedTracks],
      frame_overrides: S.frameOverrides,
      notes: S.notes
    })
  });
  if (!resp.ok) { toast("保存失败!"); return false; }
  const res = await resp.json();
  S.clipData.decision = res.decision;
  S.dirty = false;
  await refreshQueueOnly();
  renderAll();
  toast(status === "flagged" ? `已标记问题 ${S.clipId}` : `已保存通过 ${S.clipId}`);
  return true;
}

async function approveAndNext() { if (await saveClip("approved")) await navigateClip(1); }
async function navigateClip(delta) {
  if (!S.filtered.length) return;
  const i = S.filtered.findIndex(x => x.clip_id === S.clipId);
  const nxt = S.filtered[(i + delta + S.filtered.length) % S.filtered.length];
  if (nxt) await loadClip(nxt.clip_id);
}
async function nextUndecided() {
  if (!S.filtered.length) return;
  const i = Math.max(0, S.filtered.findIndex(x => x.clip_id === S.clipId));
  for (let off = 1; off <= S.filtered.length; off++) {
    const r = S.filtered[(i + off) % S.filtered.length];
    if (r.status === "todo") { await loadClip(r.clip_id); return; }
  }
  toast("当前分组已全部审完！");
}

// Timeline scrub
const tl = $("timelineCanvas");
function scrubFromEvent(e) {
  if (!S.clipData) return;
  const rect = tl.getBoundingClientRect();
  const fi = Math.round(clamp((e.clientX - rect.left) / rect.width, 0, 1) * (S.clipData.frames.length - 1));
  if (fi !== S.f) jumpFrame(fi);
}
tl.addEventListener("pointerdown", e => { stopPlay(); S.tlDrag = true; tl.setPointerCapture(e.pointerId); scrubFromEvent(e); });
tl.addEventListener("pointermove", e => { if (S.tlDrag) scrubFromEvent(e); });
tl.addEventListener("pointerup", () => { S.tlDrag = false; });

// SVG pointer editing
function svgPoint(e, matrix) { return new DOMPoint(e.clientX, e.clientY).matrixTransform(matrix || $("canvas").getScreenCTM().inverse()); }
const cv = $("canvas");
cv.addEventListener("wheel", e => { e.preventDefault(); zoom(e.deltaY > 0 ? 1.18 : 1 / 1.18, svgPoint(e)); }, { passive: false });

cv.addEventListener("pointerdown", e => {
  if (!S.clipData) return;
  stopPlay();
  if (e.button === 1 || (e.button === 0 && (S.space || S.tool === "pan"))) {
    e.preventDefault(); cv.setPointerCapture(e.pointerId);
    const matrix = cv.getScreenCTM().inverse();
    S.gesture = { type: "pan", p: svgPoint(e, matrix), matrix, view: clone(S.view) };
    return;
  }
  if (e.button !== 0) return;
  e.preventDefault(); cv.setPointerCapture(e.pointerId); cv.focus({ preventScroll: true });
  const matrix = cv.getScreenCTM().inverse();
  const p = svgPoint(e, matrix);

  if (S.tool === "select") {
    const tgt = e.target.closest("[data-id]");
    const hitId = $("showShapes").checked ? tgt?.dataset.id : null;
    const handle = e.target.dataset.handle;
    if (!hitId) { S.selected.clear(); renderAll(); }
    else {
      S.selected = new Set([hitId]);
      const it = S.items.find(x => x.id === hitId);
      if (it) $("activeTrackSel").value = it.tid;
      S.gesture = { type: "move", p, matrix, id: hitId, handle, preOverrides: clone(S.frameOverrides), preDropped: [...S.droppedTracks], orig: clone(it) };
      renderAll();
    }
  } else if (S.tool === "eye") {
    S.gesture = { type: "eye", p: { x: clamp(p.x, 0, 384), y: clamp(p.y, 0, 256) }, matrix };
  } else {
    S.gesture = { type: "draw", tool: S.tool, p: { x: clamp(p.x, 0, 384), y: clamp(p.y, 0, 256) }, matrix };
  }
});

cv.addEventListener("pointermove", e => {
  if (!S.clipData) return;
  const at = svgPoint(e);
  $("coordinates").textContent = `x ${at.x.toFixed(1)} · y ${at.y.toFixed(1)}`;
  const g = S.gesture;
  if (!g) return;
  const p = svgPoint(e, g.matrix);
  const scale = S.view.w / 384;

  if (g.type === "pan") { S.view = { ...g.view, x: g.view.x - (p.x - g.p.x), y: g.view.y - (p.y - g.p.y) }; renderCanvas(); return; }
  if (g.type === "eye") {
    g.p = { x: clamp(p.x, 0, 384), y: clamp(p.y, 0, 256) };
    $("preview").replaceChildren();
    svgEl("circle", { cx: g.p.x, cy: g.p.y, r: 2.5 * scale, fill: "none", stroke: "#fde047", "stroke-width": 0.9 * scale }, $("preview"));
    return;
  }
  if (g.type === "draw") {
    const x = clamp(p.x, 0, 384), y = clamp(p.y, 0, 256);
    const col = (TRACK_COLORS[$("activeTrackSel").value] || TRACK_COLORS.b1)[g.tool];
    $("preview").replaceChildren();
    svgEl("rect", { x: Math.min(g.p.x, x), y: Math.min(g.p.y, y), width: Math.abs(x - g.p.x), height: Math.abs(y - g.p.y), fill: "none", stroke: col, "stroke-width": 0.9 * scale, "stroke-dasharray": `${2.5*scale} ${1.5*scale}` }, $("preview"));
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
      it.point_xy = [Math.round(clamp(g.orig.point_xy[0] + dx, 0, 384) * 10) / 10, Math.round(clamp(g.orig.point_xy[1] + dy, 0, 256) * 10) / 10];
    }
    renderCanvas();
  }
});

cv.addEventListener("pointerup", e => {
  const g = S.gesture; S.gesture = null; $("preview").replaceChildren();
  if (!g || g.type === "pan") return;
  const p = svgPoint(e, g.matrix);
  const tid = $("activeTrackSel").value;

  if (g.type === "move") {
    S.undoStack.push({ label: `移动帧 #${S.f}`, dropped: g.preDropped, overrides: g.preOverrides });
    if (S.undoStack.length > 50) S.undoStack.shift();
    S.redoStack = [];
    commitCurrentFrameEdit();
    renderAll();
    return;
  }
  if (g.type === "eye") {
    const pt = [Math.round(clamp(p.x, 0, 384) * 100) / 100, Math.round(clamp(p.y, 0, 256) * 100) / 100];
    editFrame(`点眼 #${S.f}`, () => {
      const nid = `${tid}_E_${S.nextItemSeq++}`;
      S.items.push({ id: nid, tid, kind: "eye", box_xyxy: null, point_xy: pt });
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
    editFrame(`画${g.tool} #${S.f}`, () => {
      S.items = S.items.filter(x => !(x.tid === tid && x.kind === g.tool));
      const nid = `${tid}_${g.tool === "bird" ? "B" : "H"}_${S.nextItemSeq++}`;
      S.items.push({ id: nid, tid, kind: g.tool, box_xyxy: [x1, y1, x2, y2], point_xy: null });
      S.selected = new Set([nid]);
    });
    if ($("continuous").checked) setTool(g.tool === "bird" ? "head" : "eye");
    else setTool("select");
  }
});

window.addEventListener("keydown", e => {
  if ($("opDialog").open) return;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.code === "Space") { e.preventDefault(); S.space = true; renderCanvas(); return; }
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && k === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
  if ((e.ctrlKey || e.metaKey) && k === "y") { e.preventDefault(); redo(); return; }
  if (e.shiftKey) {
    if (k === "b") { e.preventDefault(); openHeadAbsentModal(); return; }
    if (k === "r") { e.preventDefault(); openRetrackHeadModal(); return; }
    if (k === "x") { e.preventDefault(); openEyeHideModal(); return; }
    if (k === "p") { e.preventDefault(); openRetrackEyeModal(); return; }
    if (k === "i") { e.preventDefault(); openCrossingModal(); return; }
  }
  if (k === "k") { e.preventDefault(); togglePlay(); }
  else if (k === ",") { e.preventDefault(); stopPlay(); stepFrame(-1); }
  else if (k === ".") { e.preventDefault(); stopPlay(); stepFrame(1); }
  else if (k === "[") { e.preventDefault(); stopPlay(); stepFrame(-16); }
  else if (k === "]") { e.preventDefault(); stopPlay(); stepFrame(16); }
  else if (k === "g") setViewMode("qc");
  else if (k === "f") setViewMode("frame");
  else if (k === "v") setTool("select");
  else if (k === "b") setTool("bird");
  else if (k === "h") setTool("head");
  else if (k === "e") setTool("eye");
  else if (k === "n") clearCurrentFrame();
  else if (k === "j") jumpNextEvent();
  else if (k === "z") zoomToTarget();
  else if (k === "0") fit();
  else if (k === "u") nextUndecided();
  else if (e.key === "Enter") { e.preventDefault(); approveAndNext(); }
  else if (e.key === "Escape") { S.selected.clear(); setTool("select"); renderAll(); }
  else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); removeSelected(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); navigateClip(-1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); navigateClip(1); }
});
window.addEventListener("keyup", e => { if (e.code === "Space") { S.space = false; renderCanvas(); } });

init("final");
</script>
</body>
</html>
"""


def run_server(port: int) -> None:
    state = StudioState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            ver = qs.get("ver", ["final"])[0]
            if parsed.path == "/":
                self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif parsed.path == "/api/queue":
                body = json.dumps(state.build_queue_payload(ver), ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
            elif parsed.path == "/api/clip":
                cid = qs.get("id", [""])[0]
                if cid not in state.manifest:
                    self._send(404, b'{"error":"clip not found"}', "application/json")
                    return
                body = json.dumps(state.get_clip_payload(ver, cid), ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
            elif parsed.path == "/api/frame":
                cid = qs.get("id", [""])[0]
                fi = int(qs.get("f", ["0"])[0])
                if cid not in state.manifest:
                    self._send(404, b"not found", "text/plain")
                    return
                self._send(200, state.get_frame_jpeg(cid, fi), "image/jpeg", cache="private, max-age=3600")
            elif parsed.path == "/api/qc":
                cid = qs.get("id", [""])[0]
                jpg = state.get_qc_jpeg(ver, cid)
                if jpg is None:
                    self._send(404, b"qc not found", "text/plain")
                    return
                self._send(200, jpg, "image/jpeg")
            elif parsed.path == "/api/reload":
                state.reload_all()
                self._send(200, json.dumps({"ok": True, "versions": state.available_versions()}, ensure_ascii=False).encode("utf-8"), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(ln).decode("utf-8"))
            try:
                if self.path == "/api/save":
                    rec = state.save_clip_decision(payload)
                    self._send(200, json.dumps({"ok": True, "decision": rec}, ensure_ascii=False).encode("utf-8"), "application/json")
                elif self.path == "/api/op/retrack_head":
                    res = state.run_op_retrack_head(payload)
                    self._send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")
                elif self.path == "/api/op/retrack_eye":
                    res = state.run_op_retrack_eye(payload)
                    self._send(200, json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")
                else:
                    self._send(404, b'{"error":"unknown endpoint"}', "application/json")
            except Exception as ex:
                self._send(500, json.dumps({"ok": False, "error": str(ex)}, ensure_ascii=False).encode("utf-8"), "application/json")

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[Video-AF Studio v2] Serving on http://127.0.0.1:{port}/  versions={state.available_versions()}", flush=True)
    srv.serve_forever()


def main(argv: list[str] | None = None) -> int:
    global VAF_DIR, V3_DRAFTS_DIR, V4_ROOT, BEST_DIR, FINAL_DIR, OPEN_ROOT, MANIFEST_PATH, PRIORITY_PATH
    global DECISIONS_V3_PATH, DECISIONS_V4_PATH, DECISIONS_BEST_PATH, DECISIONS_FINAL_PATH
    ap = argparse.ArgumentParser(description="Video-AF Studio v2 interactive review workbench.")
    ap.add_argument("--vaf-dir", type=pathlib.Path, default=VAF_DIR, help="Video-AF working directory.")
    ap.add_argument("--videos-root", type=pathlib.Path, default=None, help="Directory with clips and manifest.json.")
    ap.add_argument("--port", type=int, default=8767)
    args = ap.parse_args(argv)
    VAF_DIR = args.vaf_dir
    V3_DRAFTS_DIR = VAF_DIR / "open248_drafts"
    V4_ROOT = VAF_DIR / "open248_run" / "v4"
    BEST_DIR = V4_ROOT / "selected_best_248"
    FINAL_DIR = V4_ROOT / "final_248_curated"
    OPEN_ROOT = args.videos_root if args.videos_root is not None else (VAF_DIR / "videos")
    MANIFEST_PATH = OPEN_ROOT / "manifest.json"
    PRIORITY_PATH = V3_DRAFTS_DIR / "audit_priority_queue.json"
    DECISIONS_V3_PATH = VAF_DIR / "open248_review_decisions.json"
    DECISIONS_V4_PATH = VAF_DIR / "open248_review_decisions_v4.json"
    DECISIONS_BEST_PATH = VAF_DIR / "open248_review_decisions_best.json"
    DECISIONS_FINAL_PATH = VAF_DIR / "open248_review_decisions_final.json"
    run_server(args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
