# forest-bird-af

**English** | [简体中文](README.zh-CN.md)

**[FlowBIF-v5 (Open 40) · STGU-125 & 80/20 Static+BIF Composite](benchmark/flowbif-v5/README.md) is available.** Replaces the retired Open 248 video set with `40` pure Bird-in-Flight 24 fps clips (`7,680` frames · `6` scenarios · 2-round visually cross-verified GT with `P0 = 0`), introduces the pure-stdlib label-invariant **`STGU-125`** (`video-af-v1.3-stgu125`) sustained 125 ms temporal spatial scoring engine, and pairs with **`BM1500 v2-HQ`** under the **`80%` Static + `20%` BIF (`STGU-125`)** cross-brand composite total score.

[FlowBIF-v5 Overview & Release Downloads](benchmark/flowbif-v5/README.md) · [80/20 Composite JSON](benchmark/flowbif-v5/static-bif-composite-80-20.json) · [FlowBIF-v5 Leaderboard JSON](benchmark/flowbif-v5/flowbif-v5-leaderboard-stgu125.json) · [STGU-125 Scoring Engine](scripts/tools/video_af_stgu125.py)

**[Forest Bird Benchmark 1500 v2-HQ](benchmark/1500-v2-hq/README.md)** (Static Brand-Neutral Re-Annotation + Zero-Hyperparameter 3-Tier AF AP) replaces Z8-biased bird/head boxes with `Qwen3-VL-32B` + `SAM 2.1` pixel-exact RLE bird masks + `Molmo3-8B` eye cross-checks + **415 human verifications** (`1,027` birds / `1,024` masks / `1,002` heads / `813` eyes) and **`hierarchical-af-ap-v1`** (`Eye AP` / `Head+ AP` / `Mask Bird+ AP`). Frozen [Benchmark 1500 v1](benchmark/1500/README.md) inputs, locks and scores remain unchanged.

[v2-HQ Protocol, Cross-Brand Results & CLI](benchmark/1500-v2-hq/README.md) · [v2-HQ Replay Leaderboard](benchmark/1500-v2-hq/leaderboard-v2-hq.json) · [Cross-Brand Summary](benchmark/1500-v2-hq/cross-brand-summary-v2-hq.json) · [Hierarchical AF AP Code](scripts/tools/hierarchical_af_ap_v1.py)

[Frozen Benchmark 1500 v1](benchmark/1500/README.md) · [v1 Stock baseline](benchmark/1500/firmware-composite-af-v4.json) · [v1 Leaderboard JSON](benchmark/1500/leaderboard-v4.json) · [Negative sources and input hashes](benchmark/1500/negative-manifest.jsonl)

[Benchmark 1000 protocol, Eye AP & scoring](benchmark/1000/README.md) · [Nikon v3 + Eye AP baseline](benchmark/1000/firmware-eye-ap-v1.json) · [Nikon v3 baseline](benchmark/1000/firmware-composite-af-v3.json) · [Legacy v1 baseline](benchmark/1000/firmware-box-tolerant-v1.json) · [Download the 500 public hard inputs](https://github.com/aoyukkk/forest-bird-af/releases/download/benchmark-500-v1/forest-bird-benchmark-500-v1-inputs.zip)

The ordinary and negative cohorts publish annotations, input hashes and Nikon predictions, not images or model inputs without redistribution clearance. Historical dataset splits and scores are unchanged. Early exploratory training and pilot logs were archived out of the repository to keep this tree focused on the dataset and benchmark.

Updated: **2027-01-01**.

**[Brand-Neutral Multi-Model Annotation Architecture (Static + Video-AF v4.2)](docs/tools/brand-neutral-annotation-architecture.md)** is now open-sourced in [`src/brand_neutral_annotator/`](src/brand_neutral_annotator/README.md): full tri-model static pipeline (`Qwen3-VL-32B/8B` + blind `2×2` tile recall + `1.65×` anti-decoy/head-occlusion refine + `SAM 2.1 Large` + `Molmo3-8B` eye cross-check + 3-panel visual audit & verdict fusion), Video-AF v4.2 temporal anti-drift engine (`SAM 2.1` + `CoTracker3` + local TTA recheck), and interactive SVG / Video-AF Studio v2 review workbenches.

## Start here

| I want to… | Open |
|---|---|
| Score a model on pure flying-bird video (`FlowBIF-v5` Open 40 · `STGU-125`) or compute the 80/20 Static+BIF total | [FlowBIF-v5 & 80/20 Composite](benchmark/flowbif-v5/README.md) |
| Score a model on brand-neutral Benchmark 1500 v2-HQ (`composite-af-v4` + `hierarchical-af-ap-v1`) | [Benchmark 1500 v2-HQ](benchmark/1500-v2-hq/README.md) |
| Score a model on frozen Benchmark 1500 v1 including background penalties | [Protocol, leaderboard and CLI](benchmark/1500/README.md) |
| Compare a new model on Benchmark 1000 (`composite-af-v3` + `eye-ap-v1`) | [Benchmark 1000](benchmark/1000/README.md) · [Benchmark 500 Hard](benchmark/500/README.md) |
| Reuse the historical test split and metrics | [Historical protocol](benchmark/v1/README.md) · [80-image Nikon test scores](benchmark/v1/firmware-test.json) |
| Download photographs or exact 384×256 inputs | [Image downloads](data/README.md#image-downloads) |
| Use the complete confirmed labels | [Labels and formats](data/annotations-2026-10-25/README.md) |
| Run the brand-neutral tri-model annotation pipeline (static or Video-AF v4.2) | [Annotation Architecture](docs/tools/brand-neutral-annotation-architecture.md) · [`src/brand_neutral_annotator/`](src/brand_neutral_annotator/README.md) |
| Review or correct annotations | [Local review tool](docs/tools/z8-review.md) |
| Check dataset spec, validation or scripts | [Documentation](docs/INDEX.md) · [Scripts](scripts/README.md) |

## What is ready

| Artifact | Current state |
|---|---|
| FlowBIF-v5 (Open 40) · STGU-125 & 80/20 Composite | `40` 720p 24 fps pure BIF clips (`7,680` frames, `6` scenarios, `P0 = 0` 2-round cross-verified GT) via Release [`video-af-v1.3-flowbif-v5`](https://github.com/aoyukkk/forest-bird-af/releases/tag/video-af-v1.3-flowbif-v5) + pure-stdlib `STGU-125` scorer + 80/20 cross-brand total (`Private` split withheld) |
| Benchmark 1500 v2-HQ | Brand-neutral re-annotated labels (`1,027` birds, `1,024` SAM 2.1 RLE masks, `1,002` heads, `813` eyes) + zero-hyperparam `hierarchical-af-ap-v1` + `composite-af-v4` |
| Benchmark 1500 v1 | 1,500 frozen inputs, negative FP and eye FP rates, 8 replayable results |
| Benchmark 1000 | 1,000 frozen images (500 Hard + 500 Ordinary), scored via `composite-af-v3` and `eye-ap-v1` (bird-eye AP / PR) |
| Public Images | Five published Releases: 568 JPG, 7 PNG, 119 NEF; image files stay outside Git |
| Model inputs | 694 frozen RGB PNGs plus exact CHW buffers and hashes |
| Confirmed labels | 547 records; original points, boxes, IDs and auxiliary items retained |
| Deduplicated queue | 535 confirmed usable images and **1 adjudication item** (`fb_0588`) |
| Archived duplicates | 12 confirmed and 146 draft records retained; these drafts are not a new annotation backlog |
| Evaluation split | 375 train / 80 validation / 80 test, grouped before training |

The [694-record snapshot](data/annotations-2026-10-25/labels/community-corrections-v1.jsonl)
also includes drafts and the adjudication item. **Unconfirmed records are not
negatives.** The [120-image ranking](data/annotations-2026-10-25/docs/CURATION.md)
is a browsing aid, not the complete label set or a test set.

## Use the labels correctly

- [confirmed.jsonl](data/annotations-2026-10-25/confirmed/confirmed.jsonl)
  preserves full geometry on the frozen **384×256 input**.
- Eyes remain points unless their boundaries were actually boxed. COCO/YOLO
  views contain **1,041 source boxes** and keep **160 point-only eyes separately**;
  no fixed-size eye boxes are invented. See [formats](data/annotations-2026-10-25/confirmed/README.md).
- COCO/YOLO are **partial box views**, not complete standalone BHE training
  targets. A missing eye box is unknown, not background.
- Review was assisted by visible Z8 proposals, not independently blinded.
  Multi-bird part association is not established.
- Because different camera brands and models follow different bird/head box tightness conventions, cross-brand AP comparisons should use **`hierarchical-af-ap-v1`** on [Benchmark 1500 v2-HQ](benchmark/1500-v2-hq/README.md) (`Eye AP` / `Head+ AP` / `Mask Bird+ AP`, or **`eye-ap-v1`** for eye-only comparisons) rather than naive box IoU mAP.

## Check a checkout

These checks need Python 3.11+ and the standard library, without a GPU, photos
or vendor package:

```bash
git clone https://github.com/aoyukkk/forest-bird-af.git
cd forest-bird-af
python scripts/tools/verify_annotations.py
python scripts/tools/verify_links.py
python scripts/tools/verify_repo.py
python scripts/tools/forest_bird_flowbif_v5.py verify
python scripts/tools/forest_bird_flowbif_v5.py leaderboard
python scripts/tools/forest_bird_benchmark_1500_v2_hq.py verify
python scripts/tools/forest_bird_benchmark_1500_v2_hq.py leaderboard
python scripts/tools/forest_bird_benchmark_1500.py leaderboard
python scripts/tools/forest_bird_benchmark_1000.py score --metric-protocol eye-ap-v1
```

For the annotation UI, install [requirements-annotator.txt](requirements-annotator.txt).
See [tests](tests/README.md) and [publication boundaries](docs/releases/not-published.md).
Firmware, original/modified vendor weights, feature caches and the production database are not distributed.

## Repository map

| Directory | Purpose |
|---|---|
| [benchmark/](benchmark/flowbif-v5/README.md) | FlowBIF-v5 (Open 40 · STGU-125) + 80/20 Composite and Benchmark 1500 v2-HQ / 1500 / 1000 / 500 / v1 |
| [data/](data/README.md) | Downloads, stable IDs, labels, curation and splits |
| [scripts/](scripts/README.md) | Benchmark scoring, dataset pipeline, annotator, publishing and checks |
| [src/brand_neutral_annotator/](src/brand_neutral_annotator/README.md) | Brand-neutral tri-model static pipeline, 3-panel audit/verdict tools, Video-AF v4.2 engine & Studio v2 |
| [src/forest_bird_annotator/](src/forest_bird_annotator/README.md) | Annotation service and browser UI |
| [docs/](docs/INDEX.md) | Dataset protocol, tools, workflow and validation notes |
| [experiments/](experiments/README.md) | Prelabel batch validation and runtime locks |
| [tests/](tests/README.md) | Unit tests and published-data contracts |

## Credits and licenses

Special thanks to **[y-g-jiang](https://github.com/y-g-jiang)** for supporting this project and contributing valuable feedback on dataset quality and evaluation methodology.

Code: [Apache-2.0](LICENSE). Original documentation and metadata: CC BY 4.0.
Photographs retain contributor copyrights; see [photo terms](data/community-2026-10-24/README.md#rights).
Thanks to the photographers and upstream projects in [Acknowledgments](ACKNOWLEDGMENTS.md).
