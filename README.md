# forest-bird-af

**English** | [简体中文](README.zh-CN.md)

**[Forest Bird Benchmark 1500](benchmark/1500/README.md) is available.** The same `composite-af-v3` protocol now covers 500 Hard, 500 Ordinary and 500 reviewed empty scenes. False detections on negatives lose points; silence earns none. Stock moves from 66.62 to **61.39**, and V4 scores **63.93**. This measures offline single-frame recognition, not camera focus success.

[8-way comparison and instructions](benchmark/1500/README.md) · [Stock baseline](benchmark/1500/firmware-composite-af-v3.json) · [Leaderboard JSON](benchmark/1500/leaderboard.json) · [Negative sources and input hashes](benchmark/1500/negative-manifest.jsonl)

[Benchmark 1000 protocol, Eye AP & scoring](benchmark/1000/README.md) · [Nikon v3 + Eye AP baseline](benchmark/1000/firmware-eye-ap-v1.json) · [Nikon v3 baseline](benchmark/1000/firmware-composite-af-v3.json) · [Legacy v1 baseline](benchmark/1000/firmware-box-tolerant-v1.json) · [Download the 500 public hard inputs](https://github.com/aoyukkk/forest-bird-af/releases/download/benchmark-500-v1/forest-bird-benchmark-500-v1-inputs.zip)

The ordinary and negative cohorts publish annotations, input hashes and Nikon predictions, not images or model inputs without redistribution clearance. Historical dataset splits and scores are unchanged. Early exploratory training and pilot logs were archived out of the repository to keep this tree focused on the dataset and benchmark.

Updated: **2026-12-18**.

## Start here

| I want to… | Open |
|---|---|
| Score a model on Benchmark 1500 including background penalties | [Protocol, leaderboard and CLI](benchmark/1500/README.md) |
| Compare a new model on Benchmark 1000 (`composite-af-v3` + `eye-ap-v1`) | [Benchmark 1000](benchmark/1000/README.md) · [Benchmark 500 Hard](benchmark/500/README.md) |
| Reuse the historical test split and metrics | [Historical protocol](benchmark/v1/README.md) · [80-image Nikon test scores](benchmark/v1/firmware-test.json) |
| Download photographs or exact 384×256 inputs | [Image downloads](data/README.md#image-downloads) |
| Use the complete confirmed labels | [Labels and formats](data/annotations-2026-10-25/README.md) |
| Review or correct annotations | [Local review tool](docs/tools/z8-review.md) |
| Check dataset spec, validation or scripts | [Documentation](docs/INDEX.md) · [Scripts](scripts/README.md) |

## What is ready

| Artifact | Current state |
|---|---|
| Benchmark 1500 | 1,500 frozen inputs, negative FP and eye FP rates, 8 replayable results |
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
- Because different camera brands and models follow different bird/head box tightness conventions, cross-brand AP comparisons should use **`eye-ap-v1`** (bird-eye point AP with low-threshold `≥ 0.01` exports) rather than box IoU mAP.

## Check a checkout

These checks need Python 3.11+ and the standard library, without a GPU, photos
or vendor package:

```bash
git clone https://github.com/aoyukkk/forest-bird-af.git
cd forest-bird-af
python scripts/tools/verify_annotations.py
python scripts/tools/verify_links.py
python scripts/tools/verify_repo.py
python scripts/tools/forest_bird_benchmark_1500.py leaderboard
python scripts/tools/forest_bird_benchmark_1000.py score --metric-protocol eye-ap-v1
```

For the annotation UI, install [requirements-annotator.txt](requirements-annotator.txt).
See [tests](tests/README.md) and [publication boundaries](docs/releases/not-published.md).
Firmware, original/modified vendor weights, feature caches and the production database are not distributed.

## Repository map

| Directory | Purpose |
|---|---|
| [benchmark/](benchmark/1500/README.md) | Benchmark 1500 / 1000 / 500 / v1 frozen cohorts, protocols and baselines |
| [data/](data/README.md) | Downloads, stable IDs, labels, curation and splits |
| [scripts/](scripts/README.md) | Benchmark scoring, dataset pipeline, annotator, publishing and checks |
| [src/forest_bird_annotator/](src/forest_bird_annotator/README.md) | Annotation service and browser UI |
| [docs/](docs/INDEX.md) | Dataset protocol, tools, workflow and validation notes |
| [experiments/](experiments/README.md) | Prelabel batch validation and runtime locks |
| [tests/](tests/README.md) | Unit tests and published-data contracts |

## Credits and licenses

Special thanks to **[y-g-jiang](https://github.com/y-g-jiang)** for supporting this project and contributing valuable feedback on dataset quality and evaluation methodology.

Code: [Apache-2.0](LICENSE). Original documentation and metadata: CC BY 4.0.
Photographs retain contributor copyrights; see [photo terms](data/community-2026-10-24/README.md#rights).
Thanks to the photographers and upstream projects in [Acknowledgments](ACKNOWLEDGMENTS.md).
