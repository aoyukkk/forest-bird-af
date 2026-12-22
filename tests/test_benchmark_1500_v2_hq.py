"""Unit tests for Benchmark 1500 v2-HQ brand-neutral ground truth and hierarchical-af-ap-v1."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/tools"))

import forest_bird_benchmark as bm
import forest_bird_benchmark_1500_v2_hq as hq
import hierarchical_af_ap_v1 as hap


class HierarchicalAfApTests(unittest.TestCase):
    def test_rle_roundtrip_and_overlap(self):
        # 10x10 synthetic mask with a 4x4 square at [2:6, 3:7]
        w, h = 10, 10
        flat = [0] * (w * h)
        for y in range(2, 6):
            for x in range(3, 7):
                flat[y * w + x] = 1
        rle = hap.encode_rle_rows(flat, width=w, height=h)
        self.assertEqual(rle["area"], 16)
        area, spans = hap.decode_rle_row_spans(rle)
        self.assertEqual(area, 16)
        self.assertTrue(hap.spans_point_near(4.0, 3.0, spans, dilate=0))
        self.assertFalse(hap.spans_point_near(0.0, 0.0, spans, dilate=0))
        on_m, rec_m = hap.spans_box_overlap([3.0, 2.0, 7.0, 6.0], area, spans)
        self.assertAlmostEqual(on_m, 1.0, places=5)
        self.assertAlmostEqual(rec_m, 1.0, places=5)

    def test_anti_giant_box_and_eye_priority(self):
        refs = {
            "img1": {
                "image_id": "img1",
                "presence": "present",
                "items": [
                    {"id": "b0", "kind": "bird", "box_xyxy": [100.0, 100.0, 150.0, 140.0]},
                    {"id": "h0", "kind": "head", "box_xyxy": [105.0, 102.0, 125.0, 118.0]},
                    {"id": "e0", "kind": "eye", "point_xy": [114.0, 109.0]},
                ],
            },
            "neg1": {"image_id": "neg1", "presence": "absent", "items": []},
        }
        # 1) Giant full-frame box MUST fail anti-giant-box guard!
        giant_rows = {
            "img1": {"image_id": "img1", "candidates": [{"kind": "bird", "box_xyxy": [0.0, 0.0, 384.0, 256.0], "score": 0.99}]},
            "neg1": {"image_id": "neg1", "candidates": []},
        }
        res_giant = hap.score(refs, giant_rows)
        self.assertEqual(res_giant["bird_plus_ap"], 0.0)

        # 2) Eye hitting + slightly higher-scoring off-target head MUST NOT lose TP once tau drops below eye score!
        prio_rows = {
            "img1": {
                "image_id": "img1",
                "candidates": [
                    {"kind": "head", "box_xyxy": [260.0, 200.0, 290.0, 225.0], "score": 0.90},
                    {"kind": "eye", "point_xy": [114.0, 109.0], "score": 0.80},
                ],
            },
            "neg1": {"image_id": "neg1", "candidates": []},
        }
        res_prio = hap.score(refs, prio_rows)
        self.assertEqual(res_prio["eye_ap"], 100.0)
        self.assertEqual(res_prio["head_plus_ap"], 100.0)
        self.assertEqual(res_prio["bird_plus_ap"], 100.0)

        # 3) False positive on negative image with high score MUST reduce AP strictly below 100!
        fp_rows = {
            "img1": {"image_id": "img1", "candidates": [{"kind": "eye", "point_xy": [114.0, 109.0], "score": 0.70}]},
            "neg1": {"image_id": "neg1", "candidates": [{"kind": "eye", "point_xy": [50.0, 50.0], "score": 0.95}]},
        }
        res_fp = hap.score(refs, fp_rows)
        self.assertLess(res_fp["eye_ap"], 60.0)
        self.assertLess(res_fp["head_plus_ap"], 60.0)
        self.assertLess(res_fp["bird_plus_ap"], 60.0)


class Benchmark1500V2HqContractTests(unittest.TestCase):
    def test_locks_inventory_and_leaderboard_replay(self):
        manifest, refs, masks_by_id, stock = hq.load()
        self.assertEqual(len(refs), 1500)
        self.assertEqual(len(masks_by_id), 1000)
        inv = hq._inventory(manifest, refs, masks_by_id)
        self.assertEqual(inv["total_birds"], 1027)
        self.assertEqual(inv["total_heads"], 1002)
        self.assertEqual(inv["total_eyes"], 813)
        self.assertEqual(inv["birds_with_sam_mask"], 1024)

        saved_lb = json.loads((hq.DATA / "leaderboard-v2-hq.json").read_text(encoding="utf-8"))
        # Replay stock baseline and verify exact parity with committed leaderboard JSON
        stock_live = hq.measure(manifest, refs, masks_by_id, stock)
        self.assertEqual(stock_live["score_v4_1500"], saved_lb["scores"]["z8_stock"]["score_v4_1500"])
        self.assertEqual(
            stock_live["hierarchical_af_ap_1500"],
            saved_lb["scores"]["z8_stock"]["hierarchical_af_ap_1500"],
        )


if __name__ == "__main__":
    unittest.main()
