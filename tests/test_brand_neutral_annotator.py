"""Pure-stdlib unit tests for brand_neutral_annotator (static & Video-AF v4.2 helpers)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from brand_neutral_annotator.still.audit_sheets import build_provisional_records  # noqa: E402
from brand_neutral_annotator.still.pipeline import (  # noqa: E402
    build_auto_manifest,
    norm1000_to_px,
    parse_json_reply,
    px_box_to_score,
    px_pt_to_score,
    select_qwen_spec_for_vram,
)
from brand_neutral_annotator.still.verdicts import apply_verdicts, main as verdicts_main, resolve_bird  # noqa: E402
from brand_neutral_annotator.video.v4 import config as v4_config  # noqa: E402


class TestStillPipelineHelpers(unittest.TestCase):
    def test_parse_json_reply_handles_fences_and_trailing_comma(self) -> None:
        raw = '```json\n{"birds": [{"bird_box": [100, 200, 300, 400],}],}\n```'
        parsed = parse_json_reply(raw)
        self.assertEqual(parsed["birds"][0]["bird_box"], [100, 200, 300, 400])
        self.assertEqual(parse_json_reply("no json here"), {})

    def test_norm1000_and_score_plane_conversion(self) -> None:
        px = norm1000_to_px([500, 250, 250, 750], 2000.0, 1000.0)
        self.assertEqual(px, [500.0, 250.0, 1000.0, 750.0])
        self.assertEqual(px_box_to_score(px, 2000.0, 1000.0), [96.0, 64.0, 192.0, 192.0])
        self.assertEqual(px_pt_to_score((1000.0, 500.0), 2000.0, 1000.0), [192.0, 128.0])
        self.assertIsNone(norm1000_to_px([10, 10, 10.5, 10.5], 2000.0, 1000.0))

    def test_vram_tier_selection(self) -> None:
        m80, q4_80, _, _, _ = select_qwen_spec_for_vram(80.0)
        self.assertEqual((m80, q4_80), ("Qwen/Qwen3-VL-32B-Instruct", False))
        m40, q4_40, _, _, _ = select_qwen_spec_for_vram(40.0)
        self.assertEqual((m40, q4_40), ("Qwen/Qwen3-VL-32B-Instruct", True))
        m24, q4_24, crop_bs, tile_bs, full_bs = select_qwen_spec_for_vram(22.5)
        self.assertEqual((m24, q4_24, crop_bs, tile_bs, full_bs), ("Qwen/Qwen3-VL-8B-Instruct", False, 8, 4, 2))
        m12, q4_12, _, _, _ = select_qwen_spec_for_vram(12.0)
        self.assertEqual((m12, q4_12), ("Qwen/Qwen3-VL-8B-Instruct", True))

    def test_auto_manifest_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "a.jpg").write_bytes(b"fake")
            (root / "sub").mkdir()
            (root / "sub" / "b.png").write_bytes(b"fake")
            (root / "ignore.txt").write_text("hi", encoding="utf-8")
            man = build_auto_manifest(root)
            ids = [x["image_id"] for x in man["images"]]
            self.assertEqual(ids, ["a", "b"])


class TestStillAuditAndVerdicts(unittest.TestCase):
    def _sample_provisional_bird(self) -> dict:
        return {
            "bird_idx": 0,
            "detect_source": "full_1536",
            "blur_state": "mild_defocus",
            "provisional_bird_box": [100.0, 80.0, 180.0, 140.0],
            "provisional_bird_source": "qwen",
            "qwen_bird_box": [100.0, 80.0, 180.0, 140.0],
            "sam_bird_box": [104.0, 82.0, 184.0, 138.0],
            "sam_vs_qwen_iou": 0.85,
            "sam_iou_pred": 0.91,
            "sam_polys_score": [],
            "head_box": [102.0, 82.0, 128.0, 102.0],
            "qwen_eye_visible": True,
            "qwen_eyes": [[112.0, 90.0]],
            "qwen_eye_occluded_by": "none",
            "molmo_eyes": [[114.0, 92.0]],
            "molmo_raw": "point",
        }

    def test_resolve_bird_union_and_avg_eye(self) -> None:
        prov_b = self._sample_provisional_bird()
        res, warns = resolve_bird(
            {"bird_idx": 0, "bird_choice": "union", "head_choice": "keep", "eye_choice": "avg", "eye_occluded_by": "none"},
            prov_b,
        )
        self.assertEqual(warns, [])
        self.assertEqual(res["bird_box"], [100.0, 80.0, 184.0, 140.0])
        self.assertEqual(res["bird_box_source"], "union")
        self.assertEqual(res["eye_points"], [[113.0, 91.0]])
        self.assertEqual(res["eye_source"], "qwen_molmo_avg")

    def test_resolve_bird_head_hidden_and_geometry_warnings(self) -> None:
        prov_b = self._sample_provisional_bird()
        hidden, warns_h = resolve_bird(
            {"bird_idx": 0, "bird_choice": "qwen", "head_choice": "none", "eye_choice": "none"},
            prov_b,
        )
        self.assertEqual(warns_h, [])
        self.assertIsNone(hidden["head_box"])
        self.assertEqual(hidden["eye_occluded_by"], "head_hidden")

        _, warns_bad = resolve_bird(
            {"bird_idx": 0, "bird_choice": "qwen", "head_choice": [102.0, 82.0, 128.0, 102.0], "eye_choice": [[150.0, 120.0]]},
            prov_b,
        )
        self.assertTrue(any(w.startswith("eye_outside_head(") for w in warns_bad))

    def test_build_provisional_and_cli_verdicts_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            img_dir = root / "imgs"
            res_dir = root / "results"
            out_dir = root / "final"
            img_dir.mkdir()
            res_dir.mkdir()
            (img_dir / "img1.jpg").write_bytes(b"x")
            (img_dir / "neg1.jpg").write_bytes(b"y")

            manifest = {
                "images": [
                    {"image_id": "img1", "split": "open", "scene": "forest", "is_negative": False, "rel_file": "img1.jpg"},
                    {"image_id": "neg1", "split": "open", "scene": "empty", "is_negative": True, "rel_file": "neg1.jpg"},
                ]
            }
            (res_dir / "resolved_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (res_dir / "stage1_qwen_hq.jsonl").write_text(
                json.dumps(
                    {
                        "image_id": "img1",
                        "birds": [
                            {
                                "source": "full_1536",
                                "blur_state": "sharp",
                                "bird_box_score": [100.0, 80.0, 180.0, 140.0],
                                "head_box_score": [102.0, 82.0, 128.0, 102.0],
                                "eye_visible": False,
                                "eye_points_score": [],
                                "eye_occluded_by": "blur",
                            }
                        ],
                    }
                )
                + "\n"
                + json.dumps({"image_id": "neg1", "birds": []})
                + "\n",
                encoding="utf-8",
            )
            (res_dir / "stage2_sam2.jsonl").write_text(
                json.dumps({"image_id": "img1", "birds": [{"bird_idx": 0, "sam_bbox_score": [102.0, 81.0, 179.0, 139.0], "sam_vs_qwen_iou": 0.92, "sam_iou_pred": 0.95}]})
                + "\n"
                + json.dumps({"image_id": "neg1", "birds": []})
                + "\n",
                encoding="utf-8",
            )
            (res_dir / "stage3_molmo.jsonl").write_text(
                json.dumps({"image_id": "img1", "birds": [{"bird_idx": 0, "molmo_eyes_score": [[112.0, 90.0]], "raw": "p"}]})
                + "\n"
                + json.dumps({"image_id": "neg1", "birds": []})
                + "\n",
                encoding="utf-8",
            )

            prov = build_provisional_records(img_dir, res_dir)
            self.assertEqual(len(prov), 2)
            self.assertIn("b0:eye_disagree(Q=0,M=1)", prov[0]["flags"])
            self.assertEqual(prov[1]["flags"], [])

            draft_p = root / "draft.jsonl"
            draft_p.write_text("\n".join(json.dumps(r) for r in prov) + "\n", encoding="utf-8")
            verdicts_p = root / "verdicts.jsonl"
            verdicts_p.write_text(
                json.dumps(
                    {
                        "image_id": "img1",
                        "status": "fixed",
                        "birds": [{"bird_idx": 0, "bird_choice": "qwen", "head_choice": "keep", "eye_choice": "molmo", "eye_occluded_by": "none"}],
                        "note": "molmo pupil clear",
                    }
                )
                + "\n"
                + json.dumps({"image_id": "neg1", "status": "verified_ok", "birds": [], "note": "empty"})
                + "\n",
                encoding="utf-8",
            )

            rc = verdicts_main(["--draft", str(draft_p), "--verdicts", str(verdicts_p), "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            anc = json.loads((out_dir / "final_anchors.json").read_text(encoding="utf-8"))
            self.assertEqual(anc["img1"]["presence"], "present")
            self.assertEqual([it["kind"] for it in anc["img1"]["items"]], ["bird", "head", "eye"])
            self.assertEqual(anc["neg1"]["presence"], "absent")
            self.assertEqual(anc["neg1"]["items"], [])

            with self.assertRaises(ValueError):
                apply_verdicts(prov, [json.loads(verdicts_p.read_text(encoding="utf-8").splitlines()[0])])


class TestVideoV4ConfigSanity(unittest.TestCase):
    def test_video_v4_config_defaults_are_portable(self) -> None:
        self.assertEqual((v4_config.SCORE_W, v4_config.SCORE_H), (384.0, 256.0))
        self.assertEqual(v4_config.pts_us(24), 1_000_000)
        self.assertEqual(v4_config.VAF_DIR.name, "video_af_work")
        self.assertEqual(v4_config.OPEN_ROOT.name, "videos")
        self.assertEqual(v4_config.COTRACKER_LOCAL_REPO.name, "co-tracker")


if __name__ == "__main__":
    unittest.main()
