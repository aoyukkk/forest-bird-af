# Forest Bird Benchmark 1500 v2-HQ (Brand-Neutral Re-Annotation & 3-Tier Hierarchical AF AP)

**English** · [简体中文](README.zh-CN.md)

**Benchmark 1500 v2-HQ** upgrades the 1,000 positive-cohort annotations of [Benchmark 1500](../1500/README.md) with **brand-neutral full-bird silhouettes (SAM 2.1 RLE masks), tight non-bloated full-bird-context head boxes, and tri-model + human-verified eyes**, while leaving all frozen `v1` inputs, negatives, locks and historical scores untouched.

[Scoring CLI](../../scripts/tools/forest_bird_benchmark_1500_v2_hq.py) · [Hierarchical 3-Tier AF AP](../../scripts/tools/hierarchical_af_ap_v1.py) · [Annotation Pipeline Code](../../src/brand_neutral_annotator/README.md) · [Replay Leaderboard JSON](leaderboard-v2-hq.json) · [Cross-Brand Summary JSON](cross-brand-summary-v2-hq.json) · [Lock & Checksums](lock.json)

## Why v2-HQ & `hierarchical-af-ap-v1`?

1. **Eliminating Z8-stock box bias in `v1`**: In `v1`, many bird and head boxes were reviewed directly on top of Nikon Z8 stock proposals, which draw tighter torso-only boxes than full-silhouette detectors. On `v1`, standard COCO `Bird AP@50` artificially boosted Z8 stock (`65.91`) while penalizing full-bird models such as `FIELD1` (`33.83`) and `Sony α7R VI` (`26.40`). Switching to brand-neutral `v2-HQ` boxes immediately reverses that distortion (`FIELD1 79.31`, `Sony α7R VI 77.08`, `Z8 stock 17.97`).
2. **Fair cross-brand AP across box conventions**: Different camera vendors still follow different native box-tightness conventions (e.g., Canon R5 II and Nikon Z8 stock emit tight torso/square head boxes that under-score under strict `IoU@50`, and Sony α7R VI frequently outputs an `eye` without a redundant `head` box). **`hierarchical-af-ap-v1`** solves this with **zero operating thresholds and zero hand-tuned score weights** via three exact 101-point PR curves:
   - **Tier 1 (`Eye AP`)**: exact bird-eye point AP (`eye-ap-v1`).
   - **Tier 2 (`Head+ AP`)**: exact threshold-sweep PR curve under real camera AF priority **`eye > head`** (at every threshold `τ`, each frame gets at most one AF lock; head boxes must pass an anti-giant-box guard `area ≤ max(3.5×GT, 35% frame)` and hit via `IoU ≥ 0.25`, `IoP ≥ 0.50`, or center-in-head).
   - **Tier 3 (`Bird+ AP`)**: exact threshold-sweep PR curve under **`eye > head > bird`** priority evaluated directly against **SAM 2.1 pixel-level bird masks** (`bird-masks-v2-hq.jsonl`, pure-JSON RLE) with anti-giant-box guard `area ≤ max(2.8×GT, 85% frame)`.

![Cross-Brand Leaderboard v2-HQ](../../docs/figures/figure-benchmark1500-v2-hq-leaderboard.png)
![Brand-Neutral Bias Removal v1 vs v2-HQ](../../docs/figures/figure-benchmark1500-v2-hq-bias-removal.png)

## Re-Annotation Pipeline & Label Inventory

Every positive-cohort image (500 Hard + 500 Ordinary; high-res EXIF-oriented originals, strictly zero camera-brand weights) was processed through a three-model brand-neutral pipeline followed by targeted human review:

1. **Stage 1 (`Qwen/Qwen3-VL-32B-Instruct`)**: High-res full-image detection + `1.35×` full-bird context refinement (eliminating crop-border head bloat: `0 / 1025` heads with `head/bird > 0.50`) + dedicated `384×384` eye-pupil zoom.
2. **Stage 2 (`facebook/sam2.1-hiera-large`)**: Pixel-exact bird body masks on the `384×256` score plane (`median SAM vs 32B IoU = 0.939`, `98.5% ≥ 0.75`).
3. **Stage 3 (`allenai/Molmo3-8B`)**: Independent native-attention sub-pixel eye pointing cross-check (`median 32B vs Molmo3 agreement = 0.61 px`, `≤ 3 px = 99.5%`).
4. **Human verification (415 total)**: Preserves all **344** prior human-verified `v2` eye decisions (`0 / 344` disagreed by `> 5 px` with dual-model consensus) plus **71** newly reviewed Box+Eye anomaly items covering 100% of bird-count diffs, head anomalies, low-SAM-IoU cases, dual-model eye shifts/additions, Molmo3 candidate eyes, and recall-anchor hard birds.

| Label Version | Birds | SAM 2.1 Masks | Heads | Eyes (Hard / Ordinary) | Present Frames |
|---|---:|---:|---:|---:|---:|
| Frozen `v1` | 1,015 | 0 | 877 | 653 (200 / 453) | 998 |
| `v2` (Eyes re-verified) | 1,017 | 0 | 879 | 792 (292 / 500) | 999 |
| **`v2-HQ` (Brand-Neutral Final)** | **1,027** | **1,024** | **1,002** | **813 (312 / 501)** | **999** |

## Offline Results · Cross-Brand Summary (`v2-HQ`)

Offline single-frame evaluation using each brand's closest OEM operating strategy on the exact same 1,500 inputs (500 Hard + 500 Ordinary + 500 Negative). Not in-camera focus success rate.

| Camera / Model | `v4` (`v1 → HQ`) | Ordinary | Hard | Neg FP | `Bird AP@50` (`v1 → HQ`) | `Eye AP` | `Head+ AP` | `Bird+ AP (Mask)` | 3-Tier Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Z8 FIELD1 (single pass) | 84.25 → **80.94** | 96.1 | 74.8 | 12.0% | 34.15 → **79.31** | 67.29 | 81.44 | 91.47 | 80.07 |
| Z8 FIELD1 + YCX HD rescue | 83.87 → **80.44** | 95.8 | **77.0** | 16.0% | 33.83 → **79.06** | 66.25 | **83.37** | **93.30** | **80.97** |
| Panasonic S5 II (FW 3.74) | 73.74 → **71.80** | 95.4 | 58.2 | 10.8% | 61.83 → **75.71** | 73.91 | 78.10 | 86.20 | 79.40 |
| Sony α7R VI (v1.02) | 71.42 → **71.40** | **96.5** | 50.6 | **5.6%** | 26.40 → **77.08** | **80.38** | 74.95 | 81.57 | 78.97 |
| Sony α1 II | 69.94 → **70.18** | 93.8 | 51.3 | 6.0% | 26.25 → **76.22** | 76.06 | 72.68 | 81.60 | 76.78 |
| Canon EOS R5 II (FW 1.3.2) | 58.18 → **57.29** | 87.6 | 32.6 | 7.2% | 46.67 → 21.01 | 59.44 | 67.77 | 81.79 | 69.67 |
| Nikon Z8 Stock (744 AF-ON) | 56.10 → **53.65** | 93.4 | 25.0 | 14.4% | 65.91 → **17.97** | 41.13 | 59.60 | 66.43 | 55.72 |

## Reproducible 8-Way Public Prediction Replay (Python 3.11+ stdlib only)

Replayed directly from the 8 frozen prediction files in [`../1500/predictions/`](../1500/predictions/) and Nikon stock baseline via `python scripts/tools/forest_bird_benchmark_1500_v2_hq.py leaderboard`:

| Replay Model | `v4 1500` ↑ | Ordinary | Hard | Neg FP ↓ | `Eye AP` | `Head+ AP` | `Bird+ AP` | 3-Tier Mean ↑ | `Bird AP@50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `z8_v4_birdnp_hr_full` | **57.83** | 92.3 | 33.8 | 11.6% | 50.10 | 68.05 | 73.24 | 63.80 | 58.52 |
| `z8_v3_birdnp_hr_full` | **57.73** | 91.4 | 30.6 | **7.2%** | 50.02 | 64.27 | 69.56 | 61.28 | 56.90 |
| `z8_v3` | **57.57** | 94.0 | 27.9 | 7.6% | 61.06 | 64.38 | 67.18 | 64.21 | 57.80 |
| `z8_v4` | **56.61** | 95.6 | 28.8 | 12.8% | 63.30 | 66.19 | 70.52 | 66.67 | 58.62 |
| `z8_v2_birdnp_hr_full` | **54.17** | 93.2 | **36.9** | 24.2% | 50.42 | 68.98 | **76.45** | 65.28 | 59.56 |
| `z8_v2` | **52.87** | **96.3** | 32.7 | 26.6% | **64.38** | **69.16** | 73.84 | **69.13** | **59.70** |
| `z8_stock_birdnp_hr_full` | **52.30** | 91.7 | 30.8 | 21.0% | 47.28 | 65.45 | 70.48 | 61.07 | 18.47 |
| `z8_stock` | **50.81** | 94.8 | 26.2 | 23.6% | 46.56 | 64.73 | 68.87 | 60.05 | 18.40 |

## CLI Usage

Requires only Python 3.11+ standard library (zero GPU, numpy, or vendor assets):

```bash
python scripts/tools/forest_bird_benchmark_1500_v2_hq.py verify
python scripts/tools/forest_bird_benchmark_1500_v2_hq.py score
python scripts/tools/forest_bird_benchmark_1500_v2_hq.py leaderboard
python scripts/tools/forest_bird_benchmark_1500_v2_hq.py score --inputs BASE_ROOT --negative-inputs NEG_ROOT --predictions model1500.jsonl --output result_v2_hq.json
```
