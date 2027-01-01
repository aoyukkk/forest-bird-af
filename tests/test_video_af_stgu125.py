"""Unit and publication-contract tests for Video-AF v1.3 (STGU-125) and FlowBIF-v5 Open 40."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

import forest_bird_flowbif_v5 as cli
import video_af_stgu125 as stgu
import video_af_v1_2 as v12


def _clip(cid: str, scenario: str, n: int) -> dict:
    return {
        "clip_id": cid,
        "split": "open",
        "scenario": scenario,
        "leakage_group_id": f"G_{cid}",
        "fps_num": 24,
        "fps_den": 1,
        "frame_count": n,
        "duration_us": n * 41667,
        "score_plane": [384, 256],
        "crop_xyxy_source": [100, 0, 1180, 720],
    }


def _inst(bid: str = "b1", body=(100, 80, 200, 160), head=(130, 90, 170, 120), eye=(150, 105), vis: str = "visible") -> dict:
    return {
        "bird_id": bid,
        "bird_bbox_xyxy": list(body),
        "head_bbox_xyxy": list(head) if head is not None else None,
        "eyes": [list(eye)] if (eye is not None and vis == "visible") else [],
        "eye_visibility": vis,
        "visible_polygons": [],
        "identity_verified": True,
    }


def _frame(cid: str, idx: int, state: str, instances=None, distractors=None, no_target_kind: str | None = None) -> dict:
    return {
        "clip_id": cid,
        "frame_index": idx,
        "pts_us": idx * 41667,
        "duration_us": 41667,
        "state": state,
        "no_target_kind": no_target_kind if state == "N" else None,
        "reviewed": True,
        "instances": instances or [],
        "distractors": distractors or [],
    }


def _sel(kind: str, x: float, y: float, score: float = 0.95, action: str = "guide") -> dict:
    return {"kind": kind, "point_xy": [x, y], "score": score, "action": action}


def _pred(cid: str, idx: int, selected: dict | None, include_pts: bool = True) -> dict:
    row = {
        "clip_id": cid,
        "frame_index": idx,
        "selected": selected,
        "candidates": [selected] if selected is not None else [],
    }
    if include_pts:
        row["pts_us"] = idx * 41667
    return row


class VideoAfStgu125AlgorithmTests(unittest.TestCase):
    def test_1_label_invariance_bird_head_eye_identical_stgu125(self):
        clips = [_clip("C1", "高速横飞", 6)]
        frames = [_frame("C1", i, "E", instances=[_inst()]) for i in range(6)]
        res_eye = stgu.evaluate_stgu125_run(clips, frames, [], [_pred("C1", i, _sel("eye", 150, 105)) for i in range(6)], include_v12_aux=False)
        res_head = stgu.evaluate_stgu125_run(clips, frames, [], [_pred("C1", i, _sel("head", 150, 105)) for i in range(6)], include_v12_aux=False)
        res_bird = stgu.evaluate_stgu125_run(clips, frames, [], [_pred("C1", i, _sel("bird", 150, 105)) for i in range(6)], include_v12_aux=False)
        self.assertEqual(res_eye["stgu_125"], 100.0)
        self.assertEqual(res_head["stgu_125"], 100.0)
        self.assertEqual(res_bird["stgu_125"], 100.0)
        self.assertEqual(res_bird["spatial_eye_hit"], 100.0)
        self.assertEqual(res_bird["strict_eye_hit"], 0.0)

    def test_2_sustained_125ms_window_penalizes_flicker_and_ping_pong_switching(self):
        clips = [_clip("C1", "双鸟空交", 6)]
        b1 = _inst("b1", body=(40, 80, 120, 160), head=(60, 90, 100, 120), eye=(80, 105))
        b2 = _inst("b2", body=(240, 80, 320, 160), head=(260, 90, 300, 120), eye=(280, 105))
        frames = [_frame("C1", i, "E", instances=[b1, b2]) for i in range(6)]

        # Alternating between b1 and b2 every frame: STGU-1 = 100, STGU-125 = 16.67 (only frame 0 has len(win)=1)
        preds_alt = [_pred("C1", i, _sel("eye", 80 if i % 2 == 0 else 280, 105)) for i in range(6)]
        r_alt = stgu.evaluate_stgu125_run(clips, frames, [], preds_alt, include_v12_aux=False)
        self.assertEqual(r_alt["stgu_1"], 100.0)
        self.assertAlmostEqual(r_alt["stgu_125_exact"], 100.0 / 6.0, places=6)

        # Staying locked on b1: both STGU-1 and STGU-125 = 100.0
        preds_stay = [_pred("C1", i, _sel("eye", 80, 105)) for i in range(6)]
        r_stay = stgu.evaluate_stgu125_run(clips, frames, [], preds_stay, include_v12_aux=False)
        self.assertEqual(r_stay["stgu_125"], 100.0)

    def test_3_empty_scene_penalty_and_exact_decomposition(self):
        # 5 visible scenarios (perfect 100) + 1 empty scenario (50% false locks) => C_N = 10.0, STGU-125 = 90.0
        vis_names = ["远距小飞鸟", "高速横飞", "俯冲急转", "开阔起飞", "双鸟空交"]
        clips = [_clip(f"V{i}", sc, 4) for i, sc in enumerate(vis_names)] + [_clip("E0", "空水空天", 4)]
        frames, preds = [], []
        for i, sc in enumerate(vis_names):
            cid = f"V{i}"
            for f in range(4):
                frames.append(_frame(cid, f, "E", instances=[_inst()]))
                preds.append(_pred(cid, f, _sel("eye", 150, 105)))
        for f in range(4):
            frames.append(_frame("E0", f, "N", no_target_kind="empty_scene"))
            preds.append(_pred("E0", f, _sel("bird", 50, 50) if f < 2 else None))

        r = stgu.evaluate_stgu125_run(clips, frames, [], preds, include_v12_aux=False)
        self.assertAlmostEqual(r["g_vis"], 100.0, places=6)
        self.assertAlmostEqual(r["c_n"], 10.0, places=6)
        self.assertAlmostEqual(r["stgu_125"], 90.0, places=6)
        self.assertLess(r["stgu_all"]["check_diff"], 1e-9)
        self.assertEqual(r["stgu_by_scenario"]["空水空天"]["EmptyFAR_pct"], 50.0)

    def test_4_spatial_hierarchy_near_eye_distractor_and_hold(self):
        clips = [_clip("C1", "高速横飞", 5)]
        # head diag = sqrt(40^2 + 30^2) = 50 -> r = clamp(0.15*50=7.5, 2.5, 6.0) = 6.0 px
        frames = [
            _frame("C1", 0, "E", instances=[_inst()], distractors=[{"box_xyxy": [10, 10, 30, 30]}]),
            _frame("C1", 1, "H", instances=[_inst(vis="hidden")]),
            _frame("C1", 2, "B", instances=[_inst(head=None, eye=None, vis="hidden")]),
            _frame("C1", 3, "E", instances=[_inst()]),
            _frame("C1", 4, "E", instances=[_inst()]),
        ]
        # f0: distractor hit -> -1.0; f1: head hit on H -> +1.0; f2: body hit on B -> +1.0;
        # f3: body-only hit on E -> +0.25; f4: hold -> 0.0
        preds = [
            _pred("C1", 0, _sel("bird", 20, 20)),
            _pred("C1", 1, _sel("bird", 150, 105)),
            _pred("C1", 2, _sel("bird", 110, 140)),
            _pred("C1", 3, _sel("bird", 110, 140)),
            _pred("C1", 4, _sel("eye", 150, 105, action="hold")),
        ]
        r = stgu.evaluate_stgu125_run(clips, frames, [], preds, include_v12_aux=False)
        # Regime changes at f0->f1->f2->f3; at f3->f4 hold gives 0.0. Sum u = -1 + 1 + 1 + 0.25 + 0 = 1.25 / 5 = 25.0
        self.assertAlmostEqual(r["stgu_125_exact"], 25.0, places=6)

        # Input validation guards via v12.validate_and_index
        with self.assertRaises(stgu.ValidationError):
            v12.validate_and_index(clips, frames, [_pred("C1", 0, None, include_pts=False)] + preds[1:])
        with self.assertRaises(stgu.ValidationError):
            v12.validate_and_index(clips, frames, [_pred("C1", 0, _sel("eye", float("nan"), 10))] + preds[1:])
        with self.assertRaises(stgu.ValidationError):
            v12.validate_and_index(clips, frames, [_pred("C1", 0, _sel("eye", 500, 10))] + preds[1:])


class FlowBifV5PublicationContractTests(unittest.TestCase):
    def test_lock_and_checksums_pass(self):
        res = cli.verify_repo_and_optional_gt()
        self.assertTrue(res["ok"], res["errors"])
        self.assertGreaterEqual(res["git_files_verified"], 10)

    def test_flowbif_v5_inventory_and_split_track_invariants(self):
        bm = ROOT / "benchmark" / "flowbif-v5"
        clips = stgu.read_jsonl(bm / "flowbif-v5-clips.jsonl")
        events = stgu.read_jsonl(bm / "flowbif-v5-events.jsonl")
        audit = json.loads((bm / "flowbif-v5-audit-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(clips), 40)
        self.assertEqual(sum(c["frame_count"] for c in clips), 7680)
        self.assertEqual(len({c["scenario"] for c in clips}), 6)
        self.assertEqual(len(events), 146)
        self.assertTrue(audit["p0_pass"])
        self.assertEqual(audit["p0_errors_total"], 0)
        self.assertFalse(audit["private_set_accessed"])
        self.assertTrue(all(c["split"] == "open" for c in clips))

        lb = json.loads((bm / "flowbif-v5-leaderboard-stgu125.json").read_text(encoding="utf-8"))
        self.assertTrue(lb["forbid_cross_track_ranking"])
        self.assertFalse(lb["private_set_accessed"])
        self.assertEqual(len(lb["tracks"]["Frame-24"]), 6)
        self.assertGreaterEqual(len(lb["tracks"]["Online-24"]), 2)
        for track, rows in lb["tracks"].items():
            for row in rows:
                self.assertEqual(row["track"], track)
                self.assertNotIn("v2_w1", row["id"])

    def test_composite_80_20_exact_math_and_cli_score(self):
        bm = ROOT / "benchmark" / "flowbif-v5"
        comp = json.loads((bm / "static-bif-composite-80-20.json").read_text(encoding="utf-8"))
        self.assertEqual(comp["weights"], {"static": 0.80, "bif": 0.20})
        self.assertFalse(comp["private_set_accessed"])
        self.assertEqual(len(comp["rows"]), 8)

        ids = [r["id"] for r in comp["rows"]]
        self.assertIn("z8_bird_v3_w4", ids)
        self.assertNotIn("z8_bird_v2_w1", ids)

        for r in comp["rows"]:
            calc = cli.compute_composite(r["static"]["v4_1500_exact"], r["bif"]["stgu_125_exact"])
            self.assertAlmostEqual(calc["total_80_20_exact"], r["composite"]["total_80_20_exact"], places=9)
            self.assertEqual(calc["total_80_20"], r["composite"]["total_80_20"])
            self.assertEqual(calc["total_70_30"], r["composite"]["total_70_30"])
            self.assertEqual(calc["total_50_50"], r["composite"]["total_50_50"])

        # CLI score smoke test
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            stgu.write_jsonl(td / "clips.jsonl", [_clip("T1", "高速横飞", 3)])
            stgu.write_jsonl(td / "frames.jsonl", [_frame("T1", i, "E", instances=[_inst()]) for i in range(3)])
            stgu.write_jsonl(td / "events.jsonl", [])
            stgu.write_jsonl(td / "pred.jsonl", [_pred("T1", i, _sel("bird", 150, 105)) for i in range(3)])
            out_json = td / "out.json"
            rc = cli.main([
                "score",
                "--gt-dir", str(td),
                "--predictions", str(td / "pred.jsonl"),
                "--static-v4", "80.0",
                "--no-v12-aux",
                "--allow-custom-gt",
                "--output", str(out_json),
            ])
            self.assertEqual(rc, 0)
            out = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(out["stgu_125"], 100.0)
            self.assertEqual(out["static_bif_composite_80_20"]["total_80_20"], 84.0)

    def test_no_local_path_leaks_in_published_flowbif_benchmark(self):
        bm = ROOT / "benchmark" / "flowbif-v5"
        targets = list(bm.glob("*")) + [
            ROOT / "scripts" / "tools" / "video_af_stgu125.py",
            ROOT / "scripts" / "tools" / "forest_bird_flowbif_v5.py",
        ]
        for p in targets:
            if p.is_file():
                txt = p.read_text(encoding="utf-8").lower()
                for forbidden in ("e:\\z8", "e:/z8", "c:\\users", "c:/users", "gho_", "aikunapp", "password"):
                    self.assertNotIn(forbidden, txt, f"Leak {forbidden!r} in {p}")


if __name__ == "__main__":
    unittest.main()
