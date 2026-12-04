# Forest Bird Benchmark v1

**English** | [简体中文](README.zh-CN.md)

This page records the historical strict protocol. Add `--metric-protocol strict-v1` to `score` to reproduce these numbers; see [Benchmark 500](../500/README.md) for the current default.

Compare a new model with **Nikon Z8 C3.11 resource744** on identical frozen **384×256 RGB inputs**. The benchmark uses the original boxes and eye points from the first human correction round, frozen on 2026-10-25. Scoring needs Python 3.11+ only. Reproducing the Nikon scores needs no GPU, images or firmware package.

## Dataset and splits

Of 694 registered photographs, 547 were explicitly confirmed in the first round. After excluding 12 folded duplicates, **535** enter the original splits. Drafts, pending adjudications, folded images and later point reviews are not ground truth for v1. [Source lock and hashes](lock.json).

| Split | Images | Groups | Confirmed empty | Use |
|---|---:|---:|---:|---|
| train | 375 | 56 | 1 | Fit; firmware numbers are diagnostic |
| val | 80 | 6 | 1 | Select weights, thresholds and postprocessing |
| test | 80 | 5 | 0 | Historical comparison after locking choices |

The reviewer saw Nikon proposals in the first round, so confirmation bias is possible. This is a public, previously used split, not a new blinded test. Groups reduce duplicate-frame effects but do not establish independent capture events. One group accounts for **58/80** test images. Report frame-weighted, equal-group and per-group results together. Training group `fb_0496` (21 images) may be related to validation group `fb_0377`; exclude that training group if fitting on community images and disclose it. The frozen split remains unchanged.

## Nikon baseline

| Historical test metric | Nikon |
|---|---:|
| Bird box F1, IoU ≥ 0.50 | 47.33% (TP/FP/FN: 31/17/52) |
| Head box F1, IoU ≥ 0.50 | 54.72% (29/18/30) |
| Eye point F1, distance ≤ 4 px | 29.63% (4/1/18) |
| Strict macro F1 across three parts | **43.89%** |
| Geometric guidance support, per frame | **31/80 (38.75%)** |
| Geometric support, equal-group mean | 28.62% |
| Final eye hit, distance ≤ 4 px | 4/22 eye-labelled frames (18.18%) |
| Selection rate on confirmed empty frames | N/A (zero frames) |

[Test JSON](firmware-test.json) · [Validation JSON](firmware-val.json) · [Train diagnostic JSON](firmware-train.json) · [Baseline provenance and cross-check](firmware-provenance.json).

Scores use archived predictions from the byte-identified original firmware model and its original IPU postprocessor executed locally. Slots `0/4→bird, 1→head, 2/3→eye`; auxiliary slot 5 is ignored. These are offline detector and candidate scores. Camera ISP input, focus control and optical focus success are outside the benchmark.

## Score a new model

Run from the repository root. Use `--split val` for debugging and threshold selection.

1. Generate the input list: `python scripts/tools/forest_bird_benchmark.py manifest --split test --output test-inputs.json`. It lists image IDs, paths, input hashes, groups and required ZIP URLs and checksums.
2. Download the [first](https://github.com/aoyukkk/forest-bird-af/releases/download/community-images-2026-10-24-v1/z8-inputs-384x256-20261024.zip), [second](https://github.com/aoyukkk/forest-bird-af/releases/download/community-images-2026-10-24-v2/z8-inputs-384x256-20261024-batch02.zip) and [fourth](https://github.com/aoyukkk/forest-bird-af/releases/download/community-images-2026-10-24-v4/z8-inputs-384x256-20261024-batch04.zip) input ZIPs to `../downloads`. Validation needs the first two only; use the manifest for other splits.
3. Extract and verify the selected PNGs: `python scripts/tools/forest_bird_benchmark.py prepare-inputs --split test --archives ../downloads --inputs ../fb-test`. For previously extracted inputs, use `verify-inputs --split test --inputs ../fb-test`.
4. Run the model on `../fb-test/input-png/` and export JSONL as below. Model-specific resize and normalization are fine; map predictions back to frozen input coordinates. Do not use original-resolution files or crops defined by labels in the main comparison. Report high-resolution or multi-crop variants separately.
5. Score and compare:

```bash
python scripts/tools/forest_bird_benchmark.py score --split test --inputs ../fb-test --predictions ../new-model-test.jsonl --details --output ../comparison-test.json
```

The report contains `firmware`, `candidate`, paired gains/losses and per-group metrics. Omit `--predictions` and `--inputs` to reproduce the firmware score. To get a complete working prediction example, run `export-firmware --split test --output firmware-example.jsonl`. Output paths must be new files.

### JSONL format

Provide one row per requested image, including `"candidates":[]` when there are no detections. `input_sha256` is the manifest's CHW uint8 hash, not the PNG file hash. It binds rows to the manifest but cannot establish which file a model actually read. `--inputs` verifies all PNGs on disk.

```json
{"image_id":"<manifest image_id>","input_sha256":"<manifest input_sha256>","candidates":[{"kind":"bird","box_xyxy":[100,50,160,120],"score":0.82},{"kind":"eye","point_xy":[123.5,68.0],"score":0.73}]}
```

Use `bird/head/eye`, finite scores in [0,1] and continuous pixel coordinates with top-left origin. Bird and head require xyxy boxes; an eye may be a point or the center of a submitted eye box. Convert COCO IDs, xywh and network-space coordinates before export. Bird-only models can be compared on bird boxes and coarse guidance; they do not solve head or eye localization.

## Metric definitions and comparison rules

- **Part detection** evaluates submitted postprocessed candidates, without any extra guidance thresholds. Bird/head use IoU ≥ 0.50 (boxes clipped to the image for IoU); eye uses Euclidean distance ≤ 4 px. At 8 px we report a separate diagnostic. Maximum one-to-one matching is per image and part. We report TP/FP/FN, precision, recall, and F1; strict macro F1 equally weights the three parts. This scores an operating point, not mAP.
- **Partial labels**: a part contributes counts only on frames labelled for that part or explicitly confirmed empty. Predictions for unlabelled parts on present frames are ignored and counted separately. Incomplete instances on a labelled frame may still affect conditional precision.
- **Guidance** selects the highest score above its threshold in eye → head → bird priority, with input order breaking equal scores. Defaults are `0.60/0.50/0.40` (inclusive). A point in any reference bird/head box, or within 4 px of any reference eye, has geometric support. All present frames, including abstentions, are in the denominator. Outside points, abstention and unassessed eyes are separate. A point inside a box can be on an occluder; geometric support establishes neither subject identity, depth nor optical focus.
- **Strict final eye hit** requires selecting an eye and landing within 4 px of a reference eye. The denominator is all eye-labelled frames, including head/bird selections and abstentions. Unlabelled eyes are not marked wrong. Empty selection rate uses explicit empty frames only and is `null` on test.
- **Lock choices on validation**: new models may calibrate `--eye-threshold`, `--head-threshold`, and `--bird-threshold` on val; Nikon thresholds remain fixed. Lock weights, NMS, and candidate filters before test. Save the model version, manifest, JSONL, command and report, and disclose prior use of these data. Any latency comparison should specify device, batch size, warmup and timing boundary. This benchmark supplies no camera latency.

Photographs retain the [original release terms](../../data/README.md#rights). The repository supplies scoring code, labels, hashes and predictions; images remain in existing Releases. Firmware and vendor weights are not distributed.
