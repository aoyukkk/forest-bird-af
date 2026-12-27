"""Anti-gaming, regression, and publication contract unit tests for Video-AF v1.2 & 80/20 Composite."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

import forest_bird_video_af_v1_2 as cli  # noqa: E402
import video_af_v1_2 as v12  # noqa: E402

DUR_US = 41667  # 24 fps


def _clip(cid: str, scenario: str, n: int, lg: str | None = None) -> dict:
    return dict(
        clip_id=cid,
        scenario=scenario,
        leakage_group_id=(lg if lg is not None else f"grp_{cid}"),
        frame_count=n,
    )


def _frame(cid: str, idx: int, state: str, *, instances=None, distractors=None, no_target_kind=None, reviewed=True) -> dict:
    d = dict(
        clip_id=cid,
        frame_index=idx,
        pts_us=idx * DUR_US,
        duration_us=DUR_US,
        state=state,
        reviewed=reviewed,
        instances=instances if instances is not None else [],
        distractors=distractors if distractors is not None else [],
    )
    if no_target_kind is not None:
        d["no_target_kind"] = no_target_kind
    return d


def _inst(bid="b1", *, body=(100, 80, 220, 180), head=(130, 90, 180, 130), eyes=((150, 105),), eye_vis="visible", id_ver=True, vis_poly=None) -> dict:
    d = dict(
        bird_id=bid,
        bird_bbox_xyxy=list(body) if body else None,
        head_bbox_xyxy=list(head) if head else None,
        eyes=[list(e) for e in eyes] if eyes else [],
        eye_visibility=eye_vis,
        identity_verified=id_ver,
    )
    if vis_poly is not None:
        d["visible_polygons"] = vis_poly
    return d


def _pred(cid: str, idx: int, selected=None, candidates=None, include_pts=True) -> dict:
    p = dict(clip_id=cid, frame_index=idx, selected=selected, candidates=candidates if candidates is not None else [])
    if include_pts:
        p["pts_us"] = idx * DUR_US
    return p


def _sel(kind: str, x: float, y: float, score: float = 0.9, action: str = "guide") -> dict:
    return dict(kind=kind, point_xy=[x, y], score=score, action=action)


class VideoAfV12EngineTests(unittest.TestCase):
    def test_1_perfect_and_abstain_and_fallback_baselines(self):
        clips = [_clip("C1", "sc_e", 10)]
        frames = [_frame("C1", i, "E", instances=[_inst()]) for i in range(10)]
        events = [dict(event_id="e1", clip_id="C1", kind="acquire_eye", eligible_level="eye", start_frame=0, end_frame_exclusive=10)]

        p_perf = [_pred("C1", i, _sel("eye", 150, 105), [_sel("eye", 150, 105)]) for i in range(10)]
        r_perf = v12.evaluate_run(clips, frames, events, p_perf, include_sensitivities=False)
        self.assertTrue(math.isclose(r_perf["vgu_standard"], 100.0, abs_tol=1e-6))
        self.assertTrue(math.isclose(r_perf["vgu_precision"], 100.0, abs_tol=1e-6))
        self.assertTrue(math.isclose(r_perf["eye_vgu"], 100.0, abs_tol=1e-6))
        self.assertLess(r_perf["vgu_standard_detail"]["decomposition"]["check_diff"], 1e-9)

        p_abs = [_pred("C1", i, None) for i in range(10)]
        r_abs = v12.evaluate_run(clips, frames, events, p_abs, include_sensitivities=False)
        self.assertTrue(math.isclose(r_abs["vgu_standard"], 0.0, abs_tol=1e-6))
        self.assertTrue(math.isclose(r_abs["eye_vgu"], 0.0, abs_tol=1e-6))

        p_head = [_pred("C1", i, _sel("head", 155, 110)) for i in range(10)]
        r_head = v12.evaluate_run(clips, frames, events, p_head, include_sensitivities=False)
        self.assertTrue(math.isclose(r_head["vgu_standard"], 80.0, abs_tol=1e-6))
        self.assertTrue(math.isclose(r_head["vgu_precision"], 70.0, abs_tol=1e-6))
        self.assertTrue(math.isclose(r_head["eye_vgu"], 0.0, abs_tol=1e-6))

        p_body = [_pred("C1", i, _sel("bird", 150, 105)) for i in range(10)]
        r_body = v12.evaluate_run(clips, frames, events, p_body, include_sensitivities=False)
        self.assertTrue(math.isclose(r_body["vgu_standard"], 55.0, abs_tol=1e-6))
        self.assertTrue(math.isclose(r_body["vgu_precision"], 40.0, abs_tol=1e-6))

    def test_2_unknown_eye_visibility_fix_and_background_penalty(self):
        clips = [_clip("C1", "sc_h", 6)]
        frames = [
            _frame("C1", 0, "H", instances=[_inst(eyes=[], eye_vis="unknown")]),
            _frame("C1", 1, "H", instances=[_inst(eyes=[], eye_vis="unknown")]),
            _frame("C1", 2, "H", instances=[_inst(eyes=[], eye_vis="hidden")]),
            _frame("C1", 3, "H", instances=[_inst(eyes=[], eye_vis="hidden")]),
            _frame("C1", 4, "E", instances=[_inst(eyes=[(150, 105)], eye_vis="visible")]),
            _frame("C1", 5, "E", instances=[_inst(eyes=[(150, 105)], eye_vis="visible")]),
        ]
        preds = [
            _pred("C1", 0, _sel("eye", 155, 110)),
            _pred("C1", 1, _sel("eye", 10, 10)),
            _pred("C1", 2, _sel("eye", 155, 110)),
            _pred("C1", 3, _sel("head", 155, 110)),
            _pred("C1", 4, _sel("eye", 150, 105)),
            _pred("C1", 5, _sel("eye", 158, 105)),
        ]
        r = v12.evaluate_run(clips, frames, [], preds, include_sensitivities=False)
        aud = r["frame_audits"]["C1"]
        self.assertEqual(aud[0]["outcome"], "eye_on_unknown_head")
        self.assertEqual(aud[0]["u_i"], 0.0)
        self.assertFalse(aud[0]["false_eye"])
        self.assertFalse(aud[0]["wrong_scene_target"])
        self.assertEqual(aud[1]["outcome"], "background_miss")
        self.assertEqual(aud[1]["u_i"], -0.80)
        self.assertTrue(aud[1]["wrong_scene_target"])
        self.assertEqual(aud[2]["outcome"], "false_eye_on_hidden_head")
        self.assertEqual(aud[2]["u_i"], -0.80)
        self.assertTrue(aud[2]["false_eye"])
        self.assertFalse(aud[2]["wrong_scene_target"])
        self.assertEqual(aud[3]["outcome"], "head_best_hit")
        self.assertEqual(aud[3]["u_i"], 1.0)
        self.assertEqual(aud[5]["outcome"], "overclaimed_eye_on_head")
        self.assertEqual(aud[5]["u_i"], 0.0)
        self.assertGreater(aud[5]["soft_eye_q"], 0.5)

        aud_sp = v12.evaluate_frame(frames[5], preds[5], utility=v12.UTILITY_SPATIAL_CANDIDATE)
        self.assertGreater(aud_sp["u_i"], 0.70)
        self.assertLess(aud_sp["u_i"], 0.90)
        aud_sp2 = v12.evaluate_frame(frames[2], preds[2], utility=v12.UTILITY_SPATIAL_CANDIDATE)
        self.assertEqual(aud_sp2["u_i"], 0.0)
        self.assertTrue(aud_sp2["false_eye"])

    def test_3_hijack_decoupling_from_on_head_false_eye(self):
        clips = [_clip("C1", "turn", 10)]
        frames = [_frame("C1", i, "E", instances=[_inst()]) for i in range(4)] + [
            _frame("C1", 4, "H", instances=[_inst(eyes=[], eye_vis="hidden")]),
            _frame("C1", 5, "E", instances=[_inst()]),
            _frame("C1", 6, "E", instances=[_inst()]),
            _frame("C1", 7, "E", instances=[_inst()]),
            _frame("C1", 8, "E", instances=[_inst()]),
            _frame("C1", 9, "E", instances=[_inst()]),
        ]
        preds = [
            _pred("C1", 0, _sel("eye", 150, 105)),
            _pred("C1", 1, _sel("eye", 150, 105)),
            _pred("C1", 2, _sel("eye", 150, 105)),
            _pred("C1", 3, _sel("eye", 150, 105)),
            _pred("C1", 4, _sel("eye", 155, 110)),
            _pred("C1", 5, _sel("eye", 150, 105)),
            _pred("C1", 6, _sel("eye", 150, 105)),
            _pred("C1", 7, _sel("eye", 150, 105)),
            _pred("C1", 8, _sel("eye", 10, 10)),
            _pred("C1", 9, None),
        ]
        r = v12.evaluate_run(clips, frames, [], preds, include_sensitivities=False)
        st = r["stability_and_continuity"]
        self.assertEqual(st["semantic_failures"], 1)
        self.assertEqual(st["spatial_hijacks"], 1)
        self.assertEqual(st["dropouts"], 0)
        self.assertIsNone(st["reflection_lock_duration_ms"])

    def test_4_no_candidate_discount_and_empty_decomposition(self):
        clips = [_clip("C1", "target", 4), _clip("C2", "empty", 4)]
        frames = [
            _frame("C1", 0, "E", instances=[_inst()]),
            _frame("C1", 1, "E", instances=[_inst()]),
            _frame("C1", 2, "N", no_target_kind="out_of_frame"),
            _frame("C1", 3, "N", no_target_kind="dive_absent"),
        ] + [_frame("C2", i, "N", no_target_kind="empty_scene") for i in range(4)]
        preds = [
            _pred("C1", 0, _sel("eye", 10, 10), [_sel("eye", 150, 105), _sel("eye", 10, 10)]),
            _pred("C1", 1, _sel("eye", 150, 105)),
            _pred("C1", 2, _sel("bird", 50, 50)),
            _pred("C1", 3, _sel("head", 50, 50)),
            _pred("C2", 0, _sel("eye", 50, 50)),
            _pred("C2", 1, None),
            _pred("C2", 2, None),
            _pred("C2", 3, None),
        ]
        r = v12.evaluate_run(clips, frames, [], preds, include_sensitivities=False)
        self.assertEqual(r["frame_audits"]["C1"][0]["u_i"], -0.80)
        dec = r["vgu_standard_detail"]["decomposition"]
        self.assertLess(dec["check_diff"], 1e-9)
        self.assertGreater(dec["C_empty"], 0)
        self.assertGreater(dec["C_out_of_frame"], 0)
        self.assertGreater(dec["C_dive_absent"], 0)
        self.assertTrue(math.isclose(dec["G_visible"] - dec["C_no_target_total"], r["vgu_standard"], abs_tol=1e-4))

    def test_5_free_continuity_and_abstain_bridge_anti_gaming(self):
        clips = [_clip("C1", "cross", 8)]
        b1 = _inst("b1", body=(20, 80, 120, 180), head=(40, 90, 90, 130), eyes=[(60, 105)])
        b2 = _inst("b2", body=(220, 80, 320, 180), head=(240, 90, 290, 130), eyes=[(260, 105)])
        frames = [_frame("C1", i, "E", instances=[b1, b2]) for i in range(8)]

        p_alt = [_pred("C1", i, _sel("eye", 60 if i % 2 == 0 else 260, 105)) for i in range(8)]
        r_alt = v12.evaluate_run(clips, frames, [], p_alt, include_sensitivities=False)
        self.assertTrue(math.isclose(r_alt["vgu_standard"], 100.0, abs_tol=1e-6))
        self.assertEqual(r_alt["stability_and_continuity"]["free_continuity"]["raw_switches"], 7)

        p_game = [
            _pred("C1", 0, _sel("eye", 60, 105)),
            _pred("C1", 1, None),
            _pred("C1", 2, _sel("eye", 260, 105)),
            _pred("C1", 3, None),
            _pred("C1", 4, _sel("eye", 60, 105)),
            _pred("C1", 5, None),
            _pred("C1", 6, _sel("eye", 260, 105)),
            _pred("C1", 7, _sel("eye", 260, 105)),
        ]
        r_game = v12.evaluate_run(clips, frames, [], p_game, include_sensitivities=False)
        fc = r_game["stability_and_continuity"]["free_continuity"]
        self.assertEqual(fc["raw_switches"], 0)
        self.assertEqual(fc["bridged_125ms_switches"], 3)

    def test_6_designated_target_gt_only_denominator_and_symmetry(self):
        b1_ok = _inst("b1", body=(20, 80, 120, 180), head=(40, 90, 90, 130), eyes=[(60, 105)], id_ver=True)
        b2_ok = _inst("b2", body=(220, 80, 320, 180), head=(240, 90, 290, 130), eyes=[(260, 105)], id_ver=True)
        b1_unk = _inst("b1", body=(120, 80, 220, 180), head=(140, 90, 190, 130), eyes=[(160, 105)], id_ver=False)
        b2_unk = _inst("b2", body=(120, 80, 220, 180), head=(140, 90, 190, 130), eyes=[(160, 105)], id_ver=False)
        frames = [
            _frame("C1", 0, "E", instances=[b1_ok, b2_ok]),
            _frame("C1", 1, "E", instances=[b1_unk, b2_unk]),
            _frame("C1", 2, "E", instances=[b1_ok, b2_ok]),
        ]
        pm_a = {0: _pred("C1", 0, _sel("eye", 60, 105)), 1: _pred("C1", 1, _sel("eye", 160, 105)), 2: _pred("C1", 2, _sel("eye", 60, 105))}
        pm_b = {0: _pred("C1", 0, _sel("eye", 60, 105)), 1: _pred("C1", 1, None), 2: _pred("C1", 2, _sel("eye", 60, 105))}
        ra = v12.evaluate_designated_target(frames, pm_a, "b1")
        rb = v12.evaluate_designated_target(frames, pm_b, "b1")
        self.assertEqual(ra["evaluable_ms"], rb["evaluable_ms"])
        self.assertEqual(ra["identity_unknown_ms"], rb["identity_unknown_ms"])
        self.assertGreater(ra["identity_unknown_ms"], 0)
        self.assertEqual(ra["id_correct_time_ratio"], 1.0)
        self.assertEqual(rb["id_correct_time_ratio"], 1.0)

    def test_7_motion_compensated_jitter_zero_on_perfect_tracking(self):
        clips = [_clip("C1", "fast", 6)]
        frames, preds = [], []
        for i in range(6):
            ex = 60.0 + i * 15.0
            frames.append(_frame("C1", i, "E", instances=[_inst("b1", body=(ex - 40, 80, ex + 40, 180), head=(ex - 20, 85, ex + 20, 125), eyes=[(ex, 105)])]))
            preds.append(_pred("C1", i, _sel("eye", ex, 105)))
        r = v12.evaluate_run(clips, frames, [], preds, include_sensitivities=False)
        mc = r["stability_and_continuity"]["motion_compensated_jitter"]
        self.assertEqual(mc["pairs"], 5)
        self.assertEqual(mc["p50_px"], 0.0)
        self.assertEqual(mc["p95_px"], 0.0)
        self.assertEqual(mc["coverage_ratio"], 1.0)

    def test_8_strict_validation_and_invariance(self):
        clips = [_clip("A_clip", "s1", 2), _clip("B_clip", "s1", 2)]
        frames = [
            _frame("A_clip", 0, "E", instances=[_inst()]),
            _frame("A_clip", 1, "E", instances=[_inst()]),
            _frame("B_clip", 0, "E", instances=[_inst()]),
            _frame("B_clip", 1, "E", instances=[_inst()]),
        ]
        preds = [
            _pred("A_clip", 0, _sel("eye", 150, 105, 0.9), [_sel("eye", 150, 105, 0.9)]),
            _pred("A_clip", 1, _sel("eye", 10, 10, 0.9), [_sel("eye", 10, 10, 0.9)]),
            _pred("B_clip", 0, _sel("eye", 150, 105, 0.9), [_sel("eye", 150, 105, 0.9)]),
            _pred("B_clip", 1, _sel("eye", 10, 10, 0.9), [_sel("eye", 10, 10, 0.9)]),
        ]
        r1 = v12.evaluate_run(clips, frames, [], preds, include_sensitivities=False)

        ren = {"A_clip": "Z_clip", "B_clip": "0_clip"}
        clips2 = [dict(c, clip_id=ren[c["clip_id"]]) for c in clips]
        frames2 = [dict(f, clip_id=ren[f["clip_id"]]) for f in frames]
        preds2 = [dict(p, clip_id=ren[p["clip_id"]]) for p in preds]
        r2 = v12.evaluate_run(clips2, frames2, [], preds2, include_sensitivities=False)
        self.assertEqual(r1["vgu_standard"], r2["vgu_standard"])
        self.assertEqual(r1["video_eye_ap_all"]["eye_ap"], r2["video_eye_ap_all"]["eye_ap"])

        with self.assertRaises(v12.ValidationError):
            v12.validate_and_index(clips[:1], frames[:2], [_pred("A_clip", 0, None, include_pts=False), _pred("A_clip", 1, None)])
        with self.assertRaises(v12.ValidationError):
            v12.validate_and_index(clips[:1], frames[:2], [_pred("A_clip", 0, _sel("eye", float("nan"), 10)), _pred("A_clip", 1, None)])
        with self.assertRaises(v12.ValidationError):
            v12.validate_and_index(clips[:1], frames[:2], [_pred("A_clip", 0, _sel("eye", 400, 10)), _pred("A_clip", 1, None)])
        with self.assertRaises(v12.ValidationError):
            v12.validate_and_index(clips[:1], [dict(frames[0], reviewed=False), frames[1]], preds[:2], require_reviewed=True)
        with self.assertRaises(v12.ValidationError):
            v12.validate_and_index(clips[:1], frames[:2], [_pred("A_clip", 0, _sel("eye", 150, 105, action="hold")), _pred("A_clip", 1, None)], allow_hold=False)

        good_vgu = r1["vgu_standard_detail"]
        bad_vgu = dict(good_vgu, per_clip={k: dict(v, leakage_group_id=None) for k, v in good_vgu["per_clip"].items()})
        with self.assertRaises(v12.ValidationError):
            v12.paired_bootstrap_vgu(bad_vgu, bad_vgu, resamples=100, strict_leakage_group=True)
        with self.assertRaises(v12.ValidationError):
            v12.paired_bootstrap_vgu(good_vgu, bad_vgu, resamples=100, strict_leakage_group=True)
        with self.assertRaises(v12.ValidationError):
            v12.paired_bootstrap_vgu(bad_vgu, good_vgu, resamples=100, strict_leakage_group=True)

        diff_grp = dict(good_vgu, per_clip={k: dict(v, leakage_group_id=f"{v['leakage_group_id']}_other") for k, v in good_vgu["per_clip"].items()})
        with self.assertRaises(v12.ValidationError):
            v12.paired_bootstrap_vgu(good_vgu, diff_grp, resamples=100, strict_leakage_group=True)
        with self.assertRaises(v12.ValidationError):
            v12.paired_bootstrap_vgu(good_vgu, diff_grp, resamples=100, strict_leakage_group=False)

        diff_sc = dict(good_vgu, per_clip={k: dict(v, scenario="other_scenario") for k, v in good_vgu["per_clip"].items()})
        with self.assertRaises(v12.ValidationError):
            v12.paired_bootstrap_vgu(good_vgu, diff_sc, resamples=100, strict_leakage_group=True)

        subset_vgu = dict(good_vgu, per_clip={k: v for k, v in list(good_vgu["per_clip"].items())[:1]})
        with self.assertRaises(v12.ValidationError):
            v12.paired_bootstrap_vgu(good_vgu, subset_vgu, resamples=100, strict_leakage_group=True)

    def test_9_dual_event_onset_and_confirm_and_short_window(self):
        clips = [_clip("C1", "ev", 15)]
        frames = [_frame("C1", i, "E", instances=[_inst()]) for i in range(15)]
        preds = [_pred("C1", i, _sel("eye", 150, 105) if i >= 5 else None) for i in range(15)]
        events = [
            dict(event_id="e_ok", clip_id="C1", kind="acquire_eye", eligible_level="eye", start_frame=0, end_frame_exclusive=15),
            dict(event_id="e_short", clip_id="C1", kind="acquire_eye", eligible_level="eye", start_frame=13, end_frame_exclusive=15),
        ]
        r = v12.evaluate_run(clips, frames, events, preds, include_sensitivities=False)
        ev = r["temporal_events"]["acquire_eye"]
        self.assertEqual(ev["too_short_censored"], 1)
        self.assertEqual(ev["evaluable"], 1)
        self.assertEqual(ev["success"], 1)
        self.assertEqual(ev["recall_onset"]["R_onset@250ms"]["rate"], 1.0)
        self.assertEqual(ev["recall_confirm"]["R_confirm@250ms"]["rate"], 0.0)
        self.assertEqual(ev["recall_confirm"]["R_confirm@500ms"]["rate"], 1.0)


class VideoAfV12PublicationContractTests(unittest.TestCase):
    def test_lock_and_checksums_pass(self):
        res = cli.verify_repo_and_optional_gt()
        self.assertTrue(res["ok"], res["errors"])
        self.assertGreaterEqual(res["git_files_verified"], 7)

    def test_open248_inventory_and_split_track_invariants(self):
        bm = ROOT / "benchmark" / "video-af-v1.2"
        clips = v12.read_jsonl(bm / "open248-clips.jsonl")
        self.assertEqual(len(clips), 248)
        self.assertEqual(sum(c["frame_count"] for c in clips), 47616)
        self.assertEqual(len({c["scenario"] for c in clips}), 16)

        lb = json.loads((bm / "open248-leaderboard-v1.2.json").read_text(encoding="utf-8"))
        self.assertTrue(lb["forbid_cross_track_ranking"])
        self.assertFalse(lb["private_set_accessed"])
        self.assertEqual(len(lb["tracks"]["Frame-24"]), 5)
        self.assertEqual(len(lb["tracks"]["Online-24"]), 6)

        for track, rows in lb["tracks"].items():
            for row in rows:
                self.assertEqual(row["track"], track)
                dec = row["vgu_standard_detail"]["decomposition"]
                self.assertLess(abs(float(dec["check_diff"])), 1e-6)

    def test_composite_80_20_exact_math_and_cli_score(self):
        bm = ROOT / "benchmark" / "video-af-v1.2"
        comp = json.loads((bm / "static-video-composite-80-20.json").read_text(encoding="utf-8"))
        self.assertEqual(comp["weights"], {"static": 0.80, "video": 0.20})
        self.assertFalse(comp["private_set_accessed"])
        self.assertEqual(len(comp["main_systems"]), 8)

        for row in comp["main_systems"] + comp["ablation_references"]:
            calc = cli.compute_composite(
                row["static_v4_exact"],
                row["video_vgu_std_exact"],
                row["video_vgu_prec_exact"],
            )
            self.assertAlmostEqual(calc["total_80_20_std_exact"], row["total_80_20_std_exact"], places=9)
            self.assertEqual(calc["total_80_20_std"], row["total_80_20_std"])
            self.assertEqual(calc["total_80_20_prec"], row["total_80_20_prec"])
            self.assertEqual(calc["total_70_30_std"], row["total_70_30_std"])
            self.assertEqual(calc["total_50_50_std"], row["total_50_50_std"])

        # Smoke-test CLI score on a tiny temporary synthetic GT + prediction
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            v12.write_jsonl(td / "clips.jsonl", [_clip("T1", "sc", 2)])
            v12.write_jsonl(td / "frames.jsonl", [_frame("T1", 0, "E", instances=[_inst()]), _frame("T1", 1, "E", instances=[_inst()])])
            v12.write_jsonl(td / "events.jsonl", [])
            v12.write_jsonl(td / "pred.jsonl", [_pred("T1", 0, _sel("eye", 150, 105)), _pred("T1", 1, _sel("eye", 150, 105))])
            out_json = td / "out.json"
            rc = cli.main(["score", "--gt-dir", str(td), "--predictions", str(td / "pred.jsonl"), "--static-v4", "80.0", "--no-sensitivities", "--allow-custom-gt", "--output", str(out_json)])
            self.assertEqual(rc, 0)
            out = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(out["vgu_standard"], 100.0)
            self.assertEqual(out["static_video_composite_80_20"]["total_80_20_std"], 84.0)

    def test_no_local_path_leaks_in_published_video_benchmark(self):
        bm = ROOT / "benchmark" / "video-af-v1.2"
        targets = list(bm.glob("*")) + [
            ROOT / "scripts" / "tools" / "video_af_v1_2.py",
            ROOT / "scripts" / "tools" / "forest_bird_video_af_v1_2.py",
        ]
        for p in targets:
            if p.is_file():
                txt = p.read_text(encoding="utf-8").lower()
                for forbidden in ("e:\\z8", "c:\\users", "gho_", "password"):
                    self.assertNotIn(forbidden, txt, f"Leak {forbidden!r} in {p}")


if __name__ == "__main__":
    unittest.main()
