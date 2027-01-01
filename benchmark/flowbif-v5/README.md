# FlowBIF-v5 (Open 40) · STGU-125 Flying-Bird Benchmark & 80/20 Static+BIF Composite

**English** · [简体中文](README.zh-CN.md)

**FlowBIF-v5** replaces the earlier perched/mixed synthetic video set (Open 248, now retired and withdrawn from GitHub Releases) with a focused **40-clip pure Bird-in-Flight (BIF)** 24 fps benchmark (`7,680` frames · `6` flying & empty-sky/water scenarios · `100%` 2-round visually cross-verified GT with `P0 = 0`) scored under the label-invariant **`STGU-125`** protocol (`video-af-v1.3-stgu125`), and pairs with [Benchmark 1500 v2-HQ](../1500-v2-hq/README.md) under the **`80%` Static + `20%` BIF (`飞板表现`)** cross-brand composite total score.

[Protocol Specification](SPEC.md) · [Protocol JSON](protocol-v1.3-stgu125.json) · [STGU-125 Scoring Engine](../../scripts/tools/video_af_stgu125.py) · [CLI Tool](../../scripts/tools/forest_bird_flowbif_v5.py) · [FlowBIF-v5 Leaderboard JSON](flowbif-v5-leaderboard-stgu125.json) · [80/20 Composite JSON](static-bif-composite-80-20.json) · [Audit Manifest](flowbif-v5-audit-manifest.json) · [Lock & Checksums](lock.json)

> **Why FlowBIF-v5 + `STGU-125` Replaced Open 248 + `VGU-Std`**:
> 1. **Pure flying-bird focus**: Removed contrived perched/branch-obstruction clips and shifted to real Bird-in-Flight challenges—distant tiny flying birds, high-speed horizontal panning, steep diving/banking turns, open takeoff, two-bird aerial crossing, and empty sky/water false-lock controls.
> 2. **100% label-invariant spatial utility (`STGU-125`)**: Rewards depend solely on *where* the active AF point lands on the true bird's eye/head/body geometry—eliminating cross-brand penalties caused by whether a camera labels a lock as `"bird"`, `"head"`, or `"eye"`.
> 3. **Sustained 125 ms (3-frame) same-bird tracking requirement**: A single lucky frame no longer counts; the active point must stay on the same bird for `3` consecutive frames (`125 ms @ 24 fps`), directly separating true predictive trackers from frame-by-frame detectors.
> 4. **Scope & honesty boundaries**: Offline firmware replay measures **AI subject detection & AF guidance-point accuracy**, not in-camera lens motor / PDAF closed-loop focus rate. The `Private` holdout split is strictly withheld and unaccessed.

![Cross-Brand 80/20 Static + FlowBIF-v5 Composite](../../docs/figures/figure-static-bif-composite-80-20.png)

---

## 1. Download the FlowBIF-v5 Open 40 Test Set (GitHub Release `video-af-v1.3-flowbif-v5`)

Compact metadata (`flowbif-v5-clips.jsonl`, `flowbif-v5-events.jsonl`, `flowbif-v5-audit-manifest.json`, `protocol-v1.3-stgu125.json`, leaderboards, and SHA-256 `lock.json`) live directly in this Git directory. The complete 7,680-frame audited GT (`frames.jsonl`), all 40 720p MP4 clips with per-frame RGB hashes, contact sheets, and the reproducible Nikon Z8 Stock 744 coordinate baseline are distributed via GitHub Release [`video-af-v1.3-flowbif-v5`](https://github.com/aoyukkk/forest-bird-af/releases/tag/video-af-v1.3-flowbif-v5):

| Release Archive | Contents | Purpose |
|---|---|---|
| [`flowbif-v5-open40-gt.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.3-flowbif-v5/flowbif-v5-open40-gt.zip) | `clips.jsonl`, `frames.jsonl` (7,680 frames), `events.jsonl` (146 events), `audit_manifest.json`, `protocol_v1_3.json` | Complete 2-round audited GT (`P0 = 0`) |
| [`flowbif-v5-open40-videos.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.3-flowbif-v5/flowbif-v5-open40-videos.zip) | All 40 clips (`V5001`–`V5079`, `.mp4` + `.frames.json`) + `manifest.json` | 720p 24 fps pure-BIF videos + decoded RGB frame hashes |
| [`flowbif-v5-open40-contact-sheets.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.3-flowbif-v5/flowbif-v5-open40-contact-sheets.zip) | 40 `V50XX/sheet.jpg` visual grids + `manifest.json` | Visual browsing & scenario overview |
| [`flowbif-v5-open40-z8-stock-baseline.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.3-flowbif-v5/flowbif-v5-open40-z8-stock-baseline.zip) | `z8_stock_frame24.jsonl` (coordinate predictions only; zero weights) | One-command replay verifying `STGU-125 = 33.70` / `80/20 = 49.66` |
| [`SHA256SUMS.txt`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.3-flowbif-v5/SHA256SUMS.txt) | SHA-256 checksums for all release archives | Integrity verification (mirrored in [`lock.json`](lock.json)) |

### FlowBIF-v5 Open 40 Inventory (6 Scenarios · 40 Clips · 7,680 Frames · 146 Events)

- **Score plane**: `384×256`, center-cropped `1080×720` (`crop_xyxy_source = [100, 0, 1180, 720]`) from `1280×720` 8 s @ 24 fps MP4s.
- **Frame states**: `E` = `5,212`, `H` = `1,540`, `B` = `160`, `N` = `768`.
- **Instance eye visibility**: `visible` = `5,956`, `hidden` = `2,108` (`P0 = 0` across all 40/40 clips after 2-round cross-verification).
- **6 scenarios**: Distant Tiny BIF (`远距小飞鸟`, 8), High-Speed Panning (`高速横飞`, 8), Dive & Sharp Turn (`俯冲急转`, 8), Open Takeoff (`开阔起飞`, 6), Two-Bird Aerial Crossing (`双鸟空交`, 6), Empty Sky / Water Control (`空水空天`, 4).

---

## 2. Cross-Brand 80/20 Static + FlowBIF-v5 Composite Total Score

Primary formula (computed on unrounded component scores, rounded to 2 decimals at display time):

$$S_{\text{total}}^{(80/20)} = 0.80 \times \mathrm{BM1500\_v2\_HQ}_{\text{v4}} + 0.20 \times \mathrm{FlowBIF\_v5}_{\text{STGU-125}}$$

### 2.1 Main Leaderboard (7 Camera Bodies · 8 Configurations · Video Track Explicitly Tagged)

| # | System | Video Track | **80/20 Total** | Static BM1500 (80%) | Ord / Hard / Tiny | Static Neg FP ↓ | **FlowBIF STGU-125 (20%)** | Distant / Panning / Takeoff / Dive / Cross | BIF Eye Hit | BIF Empty FAR ↓ | 70/30 · 50/50 |
|---:|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| 1 | **Nikon Z8 · Bird AF Boost V3 (`04.71.w4`)** | `Online-24` | **81.96** | **85.49** (68.39) | 95.7 / **83.7** / **80.6** | 56 (11.2%) | **67.82** (13.56) | **73.7** / **94.2** / **90.5** / **68.5** / **57.9** | **78.9%** | 45.6% | 80.19 · 76.66 |
| 2 | **Sony α7R VI · Stock 1.02 (Sens 5)** | `Frame-24` | **66.37** | 73.16 (58.52) | **97.3** / 52.4 / 30.4 | **19 (3.8%)** | 39.24 (7.85) | 23.9 / 70.3 / 64.0 / 35.5 / 24.5 | 74.2% | 22.1% | 62.98 · 56.20 |
| 3 | **Panasonic S5 II · Stock 3.7 (int. 3.74)** | `Frame-24` | **64.72** | 71.80 (57.44) | 95.4 / 58.2 / 27.8 | 54 (10.8%) | 36.41 (7.28) | 12.0 / 59.5 / 60.5 / 41.2 / 22.4 | 52.6% | 13.5% | 61.18 · 54.10 |
| 4 | **Sony α1 · 3rd-Party FW V2.60 (2× ROI)** | `Frame-24` | **64.27** | 71.67 (57.34) | 92.1 / 56.1 / 45.9 | 29 (5.8%) | 34.66 (6.93) | 30.7 / 63.9 / 50.6 / 30.6 / 17.8 | 50.1% | 20.3% | 60.57 · 53.16 |
| 5 | **Sony α1 II · Stock 4.00 (Sens 5, =α7R V 4.00)** | `Frame-24` | **61.23** | 71.06 (56.85) | 94.0 / 51.4 / 30.2 | 20 (4.0%) | 21.91 (4.38) | 15.0 / 47.0 / 35.9 / 18.7 / 14.7 | 44.1% | 21.7% | 56.32 · 46.49 |
| 6 | **Sony α1 · 3rd-Party FW V2.60 (1-pass)** | `Frame-24` | **53.51** | 60.06 (48.05) | 90.8 / 32.6 / 17.0 | **19 (3.8%)** | 27.27 (5.45) | 10.8 / 49.3 / 50.0 / 27.9 / 15.1 | 43.3% | 16.7% | 50.23 · 43.67 |
| 7 | **Canon EOS R5 II · Stock 1.3.2** | `Online-24` | **52.69** | 57.29 (45.83) | 87.6 / 32.6 / 14.3 | 36 (7.2%) | 34.27 (6.85) | 17.6 / 40.3 / 63.3 / 30.8 / 27.5 | 45.0% | **8.1%** | 50.39 · 45.78 |
| 8 | **Nikon Z8 · Stock C 3.11 (744)** | `Frame-24` | **49.66** | 53.65 (42.92) | 93.4 / 25.0 / 2.5 | 72 (14.4%) | 33.70 (6.74) | 7.9 / 55.8 / 76.7 / 34.4 / 17.0 | 48.9% | 23.4% | 47.67 · 43.67 |

### 2.2 Strict Within-Track FlowBIF-v5 `STGU-125` Results

**Track `Online-24` (Causal Stateful Tracking · Main + Z8 V3 Mode Ablations)**

| Role | System | **STGU-125** | `G_vis` | `−C_N` | Spatial Eye Hit | Distant | Panning | Takeoff | Dive | Cross | Empty FAR ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ablation | **Nikon Z8 · V3 (`04.71.w4`, Flight 12Hz Sync Shown)** | **71.99** | 78.58 | -6.59 | 78.3% | 84.2 | 93.5 | 92.0 | 71.1 | 52.1 | 32.9% |
| **Main** | **Nikon Z8 · V3 (`04.71.w4`, Flight 24Hz Async Shown)** | **67.82** | 76.94 | -9.11 | **78.9%** | 73.7 | **94.2** | 90.5 | 68.5 | **57.9** | 45.6% |
| Ablation | **Nikon Z8 · V3 (`04.71.w4`, Flight 24Hz Async Full)** | **63.06** | 76.94 | -13.88 | 79.0% | 73.7 | 94.2 | 90.5 | 68.5 | 57.9 | 69.4% |
| Ablation | **Nikon Z8 · V3 (`04.71.w4`, Perched 24Hz Async Shown)** | **49.25** | 56.05 | -6.80 | 69.8% | 35.3 | 68.1 | 73.9 | 54.0 | 49.0 | 34.0% |
| **Main** | **Canon EOS R5 II · Stock 1.3.2** | **34.27** | 35.88 | **-1.61** | 45.0% | 17.6 | 40.3 | 63.3 | 30.8 | 27.5 | **8.1%** |

**Track `Frame-24` (Stateless Per-Frame Detection · 6 Configurations)**

| Track # | System | **STGU-125** | `G_vis` | `−C_N` | Spatial Eye Hit | Distant | Panning | Takeoff | Dive | Cross | Empty FAR ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Sony α7R VI · Stock 1.02 (Sens 5)** | **39.24** | 43.67 | -4.43 | **74.2%** | 23.9 | **70.3** | 64.0 | 35.5 | **24.5** | 22.1% |
| 2 | **Panasonic S5 II · Stock 3.7 (int. 3.74)** | **36.41** | 39.12 | **-2.71** | 52.6% | 12.0 | 59.5 | 60.5 | **41.2** | 22.4 | **13.5%** |
| 3 | **Sony α1 · 3rd-Party FW V2.60 (2× ROI)** | **34.66** | 38.72 | -4.06 | 50.1% | **30.7** | 63.9 | 50.6 | 30.6 | 17.8 | 20.3% |
| 4 | **Nikon Z8 · Stock C 3.11 (744)** | **33.70** | 38.39 | -4.69 | 48.9% | 7.9 | 55.8 | **76.7** | 34.4 | 17.0 | 23.4% |
| 5 | **Sony α1 · 3rd-Party FW V2.60 (1-pass)** | **27.27** | 30.60 | -3.33 | 43.3% | 10.8 | 49.3 | 50.0 | 27.9 | 15.1 | 16.7% |
| 6 | **Sony α1 II · Stock 4.00 (Sens 5, =α7R V 4.00)** | **21.91** | 26.26 | -4.35 | 44.1% | 15.0 | 47.0 | 35.9 | 18.7 | 14.7 | 21.7% |

---

## 3. CLI Usage (Python 3.11+ Standard Library Only)

```bash
# 1. Verify committed FlowBIF-v5 checksums (no external downloads needed)
python scripts/tools/forest_bird_flowbif_v5.py verify

# 2. Print frozen FlowBIF-v5 STGU-125 and 80/20 composite leaderboards
python scripts/tools/forest_bird_flowbif_v5.py leaderboard

# 3. Verify downloaded FlowBIF-v5 GT archive & replay Nikon Z8 Stock 744 baseline
python scripts/tools/forest_bird_flowbif_v5.py verify --gt-dir /path/to/flowbif_v5_gt
python scripts/tools/forest_bird_flowbif_v5.py score \
  --gt-dir /path/to/flowbif_v5_gt \
  --predictions /path/to/z8_stock_frame24.jsonl \
  --static-v4 53.65 \
  --output result_stgu125.json

# 4. Run full STGU-125 + core Video-AF unit & publication contract tests
python -m unittest tests.test_video_af_stgu125 -v
```
