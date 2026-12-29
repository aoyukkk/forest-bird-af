# Video-AF v1.2 (Open 248) & 80/20 Static+Video Composite Benchmark

**English** · [简体中文](README.zh-CN.md)

**Video-AF v1.2** evaluates continuous 24 fps bird-AF guidance utility, temporal continuity, re-acquisition latency, and empty-scene restraint on the **Open 248** synthetic video test set (`248` clips · `47,616` frames · `16` scenarios · model-blind audited GT), and pairs with [Benchmark 1500 v2-HQ](../1500-v2-hq/README.md) under the **`80%` Static + `20%` Video** cross-brand composite score.

[Protocol Specification](SPEC.md) · [Protocol JSON](protocol-v1.2.json) · [Scoring Engine](../../scripts/tools/video_af_v1_2.py) · [CLI Tool](../../scripts/tools/forest_bird_video_af_v1_2.py) · [Video-AF v4.2 Annotation Pipeline & Studio v2](../../src/brand_neutral_annotator/README.md) · [Open 248 Leaderboard JSON](open248-leaderboard-v1.2.json) · [80/20 Composite JSON](static-video-composite-80-20.json) · [Lock & Checksums](lock.json)

> **Scope & Honesty Boundaries**:
> 1. **Synthetic mid-to-large bird domain**: Open 248 (`FlowBird-Expand-v3`, 720p, 8 s @ 24 fps) consists of 95.0% bird-present frames with bird area `≥3%` and 81.0% with head diagonal `≥40 px`. It complements the real-photo small-bird/occlusion difficulty of Benchmark 1500 v2-HQ, and **must not** be interpreted as real-world distant small-bird or in-camera 30/60 Hz closed-loop AF hit rate.
> 2. **Strict split-track discipline**: `Frame-24` (stateless per-frame detection) and `Online-24` (causal stateful tracking/rescue) measure distinct temporal interfaces. Video-AF v1.2 never merges tracks into an undifferentiated video ranking; the 80/20 static+video overview tags every row's video track explicitly and provides strict within-track tables below.
> 3. **Audit provenance & withheld split**: Open 248 GT combines multi-model curation (`Qwen3-VL-32B` + `SAM 2.1` + `Molmo3-8B` + `38/248` human-confirmed clips) with a programmatic model-blind audit (`17` defocus clips, `1,454` `E→H unknown` frames, `97` head-turn boundary `unknown` frames). The `Private` holdout split is strictly withheld and unaccessed.

![Cross-Brand 80/20 Static+Video Composite](../../docs/figures/figure-static-video-composite-80-20.png)
![Video-AF v1.2 Split-Track Open 248 Results](../../docs/figures/figure-video-af-v1.2-split-tracks.png)

---

## 1. Download the Open 248 Test Set (GitHub Release `video-af-v1.2-open248`)

Compact metadata (`open248-clips.jsonl`, `open248-events.jsonl`, `open248-audit-manifest.json`, `protocol-v1.2.json`, leaderboards, and SHA-256 `lock.json`) live directly in this Git directory. Full 47,616-frame audited GT (`frames.jsonl`, 26.95 MB raw), all 248 720p MP4 videos with per-frame RGB hashes, contact sheets, and the reproducible Nikon Z8 Stock 744 prediction baseline are distributed via GitHub Release [`video-af-v1.2-open248`](https://github.com/aoyukkk/forest-bird-af/releases/tag/video-af-v1.2-open248):

| Release Archive | Contents | Purpose |
|---|---|---|
| [`video-af-v1.2-open248-gt.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/video-af-v1.2-open248-gt.zip) | `clips.jsonl`, `frames.jsonl` (47,616 frames), `events.jsonl`, `audit_manifest.json`, `protocol_v1_2.json`, `blind_audit_evidence/` | Complete audited GT + visual blind-audit provenance |
| [`video-af-v1.2-open248-videos-part01-of02.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/video-af-v1.2-open248-videos-part01-of02.zip) | Clips 1–124 (`V*/V*.mp4` + `V*/V*.frames.json`) | 720p 24 fps test videos + decoded RGB frame hashes (Part 1/2) |
| [`video-af-v1.2-open248-videos-part02-of02.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/video-af-v1.2-open248-videos-part02-of02.zip) | Clips 125–248 (`V*/V*.mp4` + `V*/V*.frames.json`) | 720p 24 fps test videos + decoded RGB frame hashes (Part 2/2) |
| [`video-af-v1.2-open248-contact-sheets.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/video-af-v1.2-open248-contact-sheets.zip) | 248 `V*/sheet.jpg` visual grids + `manifest.json` | Optional visual browsing & scenario overview |
| [`video-af-v1.2-open248-z8-stock-baseline.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/video-af-v1.2-open248-z8-stock-baseline.zip) | `z8_stock_frame24.jsonl` (coordinate predictions only; zero weights) | One-command score replay verifying `VGU-Std 68.05` |
| [`SHA256SUMS.txt`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/SHA256SUMS.txt) | SHA-256 checksums for all release assets | Integrity verification (mirrored in [`lock.json`](lock.json)) |

### Open 248 Dataset Inventory (16 Scenarios · 248 Clips · 47,616 Frames)

- **State distribution** (47,616 frames on `384×256` score plane, center-cropped `1080×720` from `1280×720`): `E` = `33,238`, `H` = `3,959`, `B` = `1,526`, `N` = `8,893`.
- **Per-instance eye visibility**: `visible` = `35,368`, `hidden` = `5,352`, `unknown` = `1,553` (defocus ramp + head-turn boundary).
- **16 scenarios**: Foliage Occlusion (`枝叶遮挡`, 16), Reed Crossing (`穿越芦苇`, 14), Short Full Occlusion (`短时全遮`, 15), Dive & Re-emerge (`潜水再现`, 16), Frame Entry/Exit (`画面进出`, 18), Defocus Recovery (`脱焦恢复`, 17), Head-Turn Reveal (`转头露眼`, 14), Eye-Occluded Head (`遮眼露头`, 14), Head/Body Fallback (`头身回退`, 16), Small Bird Approach (`小鸟接近`, 14), Takeoff Tracking (`起飞跟随`, 16), Dive & Turn (`俯冲转向`, 15), Two-Bird Crossing (`双鸟交叉`, 14), Shoreline Reflection (`近岸倒影`, 16), Dynamic Empty Forest (`动态空林`, 15), Dynamic Empty Water (`动态空水`, 18).

---

## 2. Cross-Brand 80/20 Static + Video Composite Total Score

Primary formula (unrounded inputs, rounded last):

$$S_{\text{total}}^{(80/20)} = 0.80 \times \mathrm{BM1500\_v2\_HQ}_{\text{v4}} + 0.20 \times \mathrm{Video\_AF\_v1.2}_{\text{VGU-Std}}$$

### 2.1 Overview (8 Representative Systems · Video Track Explicitly Tagged)

| # | System | Video Track | **80/20 (Std)** | **80/20 (Prec)** | Static BM1500 (80%) | Video VGU-Std (20%) | Video Eye-VGU | 70/30 | 50/50 | Static (Ord / Hard / Neg FP) | Video Empty Cost |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | **Nikon Z8 · FIELD1 (single pass)** | `Frame-24` | **79.55** | **79.26** | 80.94 (64.75) | 73.98 (14.80) | 77.51 | 78.85 | 77.46 | 96.1 / 74.8 / 12.0% | -2.70 |
| 2 | **Nikon Z8 · FIELD1+YCX (default ctrl)** | `Online-24` | **77.46** | **77.14** | 80.44 (64.35) | 65.55 (13.11) | 72.58 | 75.97 | 72.99 | 95.8 / 77.0 / 16.0% | -5.47 |
| 3 | **Nikon Z8 · 04.71.d9 (tell+24Hz)** | `Online-24` | **74.79** | **74.72** | 82.46 (65.97) | 44.08 (8.82) | 63.78 | 70.95 | 63.27 | 90.8 / 81.5 / 9.2% | -9.91 |
| 4 | **Sony α7R VI · 1.02** | `Frame-24` | **71.11** | **70.90** | 71.40 (57.12) | 69.96 (13.99) | 78.76 | 70.97 | 70.68 | 96.5 / 50.6 / 5.6% | -0.95 |
| 5 | **Panasonic S5 II · 3.74** | `Frame-24` | **71.04** | **70.89** | 71.80 (57.44) | 68.01 (13.60) | 75.47 | 70.66 | 69.91 | 95.4 / 58.2 / 10.8% | -5.07 |
| 6 | **Sony α1 II** | `Frame-24` | **69.51** | **69.21** | 70.18 (56.14) | 66.82 (13.36) | 74.19 | 69.17 | 68.50 | 93.8 / 51.3 / 6.0% | -0.96 |
| 7 | **Canon EOS R5 II · 1.3.2** | `Online-24` | **59.25** | **58.31** | 57.29 (45.83) | 67.09 (13.42) | 39.47 | 60.23 | 62.19 | 87.6 / 32.6 / 7.2% | -0.55 |
| 8 | **Nikon Z8 · Stock 744** | `Frame-24` | **56.53** | **55.69** | 53.65 (42.92) | 68.05 (13.61) | 46.07 | 57.97 | 60.85 | 93.4 / 25.0 / 14.4% | -3.63 |

> `Sony α7R VI (71.11)` and `Panasonic S5 II (71.04)` are within `0.07` pts on the same `Frame-24` track (effectively tied). Cross-track rows reflect distinct stateless vs. stateful video assumptions—always inspect the split-track tables below.

### 2.2 Within-Track 80/20 Tables

**Video Track `Frame-24` (Stateless Per-Frame · 5 Systems)**

| Track # | System | **80/20 (Std)** | **80/20 (Prec)** | Static BM1500 | Video VGU-Std | Video Eye-VGU | Static Eye AP | 70/30 | 50/50 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Nikon Z8 · FIELD1 (single pass)** | **79.55** | **79.26** | 80.94 | 73.98 | 77.51 | 67.29 | 78.85 | 77.46 |
| 2 | **Sony α7R VI · 1.02** | **71.11** | **70.90** | 71.40 | 69.96 | 78.76 | 80.38 | 70.97 | 70.68 |
| 3 | **Panasonic S5 II · 3.74** | **71.04** | **70.89** | 71.80 | 68.01 | 75.47 | 73.91 | 70.66 | 69.91 |
| 4 | **Sony α1 II** | **69.51** | **69.21** | 70.18 | 66.82 | 74.19 | 76.06 | 69.17 | 68.50 |
| 5 | **Nikon Z8 · Stock 744** | **56.53** | **55.69** | 53.65 | 68.05 | 46.07 | 41.13 | 57.97 | 60.85 |

**Video Track `Online-24` (Causal Stateful · 3 Main + 2 Adapter Ablations)**

| Role | System | **80/20 (Std)** | **80/20 (Prec)** | Static BM1500 | Video VGU-Std | Video Eye-VGU | 2-Bird Switch/s | 70/30 | 50/50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ablation | **Nikon Z8 · FIELD1+YCX (legacy cf_rescue)** | **77.48** | **77.19** | 80.44 | 65.65 | 74.55 | 2.92 | 76.00 | 73.04 |
| Main | **Nikon Z8 · FIELD1+YCX (default ctrl)** | **77.46** | **77.14** | 80.44 | 65.55 | 72.58 | 2.95 | 75.97 | 72.99 |
| Main | **Nikon Z8 · 04.71.d9 (tell+24Hz)** | **74.79** | **74.72** | 82.46 | 44.08 | 63.78 | 0.30 | 70.95 | 63.27 |
| Ablation | **Nikon Z8 · 04.71.d9 (tell native 30Hz)** | **74.16** | **74.10** | 82.46 | 40.94 | 60.09 | 0.30 | 70.01 | 61.70 |
| Main | **Canon EOS R5 II · 1.3.2** | **59.25** | **58.31** | 57.29 | 67.09 | 39.47 | 0.79 | 60.23 | 62.19 |

---

## 3. Video-AF v1.2 Open 248 Detailed Results (Strict Split Tracks)

### 3.1 Track `Frame-24` (Stateless Per-Frame)

| # | System | **VGU-Std** | **VGU-Prec** | **Eye-VGU** | Spat-Cand | `G_vis` | −Empty | −OOF | −Dive | −Occ | Empty FAR (0-FP) | Switch/s (125m) | Jitter P95 (px) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Nikon Z8 · FIELD1 (single pass)** | **73.98** | **72.54** | **77.51** | 75.18 | 77.08 | -2.70 | -0.05 | -0.31 | -0.04 | 25.0% (3/33) | 3.81 | 2.80 |
| 2 | **Sony α7R VI · 1.02** | **69.96** | **68.86** | **78.76** | 71.52 | 70.93 | -0.95 | -0.01 | -0.01 | -0.00 | 8.6% (13/33) | 4.38 | 4.21 |
| 3 | **Nikon Z8 · Stock 744** | **68.05** | **63.83** | **46.07** | 62.96 | 71.95 | -3.63 | -0.08 | -0.09 | -0.11 | 31.9% (6/33) | 4.16 | 2.05 |
| 4 | **Panasonic S5 II · 3.74** | **68.01** | **67.27** | **75.47** | 70.60 | 73.32 | -5.07 | -0.00 | -0.14 | -0.10 | 37.8% (4/33) | 2.33 | 1.52 |
| 5 | **Sony α1 II** | **66.82** | **65.32** | **74.19** | 67.60 | 67.80 | -0.96 | -0.01 | -0.01 | -0.00 | 8.6% (14/33) | 4.11 | 3.96 |

### 3.2 Track `Online-24` (Causal Stateful · Including Controlled Adapter Ablations)

| System | **VGU-Std** | **VGU-Prec** | **Eye-VGU** | Spat-Cand | `G_vis` | −Empty | −OOF | −Dive | −Occ | Empty FAR (0-FP) | Switch/s (125m) | Jitter P95 (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Canon EOS R5 II · 1.3.2** | **67.09** | **62.38** | **39.47** | 60.62 | 67.67 | -0.55 | -0.01 | -0.01 | -0.01 | 5.4% (16/33) | 0.79 | 2.47 |
| **Nikon Z8 · FIELD1+YCX (legacy cf_rescue)** | **65.65** | **64.20** | **74.55** | 68.32 | 73.46 | -5.59 | -1.04 | -1.01 | -0.18 | 52.5% (1/33) | 2.92 | 3.07 |
| **Nikon Z8 · FIELD1+YCX (default ctrl)** | **65.55** | **63.92** | **72.58** | 67.79 | 73.20 | -5.47 | -1.04 | -0.98 | -0.17 | 51.3% (2/33) | 2.95 | 3.05 |
| **Nikon Z8 · 04.71.d9 (tell+24Hz)** | **44.08** | **43.75** | **63.78** | 53.97 | 56.61 | -9.91 | -0.91 | -1.22 | -0.50 | 80.6% (0/33) | 0.30 | 2.23 |
| **Nikon Z8 · 04.71.d9 (legacy replay)** | **42.17** | **41.87** | **60.00** | 52.85 | 53.54 | -8.57 | -0.82 | -1.32 | -0.67 | 68.3% (3/33) | 0.30 | 2.15 |
| **Nikon Z8 · 04.71.d9 (tell native 30Hz)** | **40.94** | **40.64** | **60.09** | 51.61 | 53.43 | -9.81 | -0.92 | -1.22 | -0.54 | 79.8% (0/33) | 0.30 | 2.15 |

Full per-scenario breakdowns, `3×3×3` utility sensitivity grids, scale-stratified buckets, event recovery (`R_onset`/`R_confirm`), and 10,000-resample within-track paired bootstrap CIs are recorded in [`open248-leaderboard-v1.2.json`](open248-leaderboard-v1.2.json).

---

## 4. CLI Usage (Python 3.11+ Standard Library Only)

```bash
# 1. Verify committed checksums (no external downloads needed)
python scripts/tools/forest_bird_video_af_v1_2.py verify

# 2. Print frozen Video-AF v1.2 split-track + 80/20 composite leaderboards
python scripts/tools/forest_bird_video_af_v1_2.py leaderboard

# 3. Verify downloaded Open 248 GT archive & score a prediction JSONL
python scripts/tools/forest_bird_video_af_v1_2.py verify --gt-dir /path/to/open248_gt
python scripts/tools/forest_bird_video_af_v1_2.py score \
  --gt-dir /path/to/open248_gt \
  --predictions /path/to/z8_stock_frame24.jsonl \
  --static-v4 53.65 \
  --output result_v12.json

# 4. Run full 18-case anti-gaming & contract unit tests
python -m unittest tests.test_video_af_v1_2 -v
```

### Prediction JSONL Schema (1 line per frame, 47,616 lines for Open 248)

```json
{
  "clip_id": "V001",
  "frame_index": 0,
  "pts_us": 0,
  "selected": {"kind": "eye", "point_xy": [226.0, 84.0], "score": 0.983, "action": "guide"},
  "candidates": [
    {"kind": "bird", "point_xy": [184.0, 127.0], "score": 1.0},
    {"kind": "head", "point_xy": [220.0, 79.0], "score": 1.0},
    {"kind": "eye", "point_xy": [226.0, 84.0], "score": 0.983}
  ]
}
```

Set `"selected": null` to abstain cleanly (`u_i = 0.0`). Coordinates lie on the `384×256` score plane obtained by center-cropping `1280×720` to `1080×720` (`crop_xyxy_source = [100, 0, 1180, 720]`) and resizing to `384×256`.
