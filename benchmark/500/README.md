# Forest Bird Benchmark 500 Hard

**English** | [简体中文](README.zh-CN.md)

This is the hard cohort of [Benchmark 1000](../1000/README.md). The original 500 images, labels, download URLs and commands are unchanged.

A fixed **500-image** public evaluation set for comparing third-party bird models with the Nikon Z8 C3.11 factory detector. Inputs are previously published **384×256 RGB PNGs**. Bird boxes, head boxes and eye points come from the first human correction round.

[Download all 500 inputs (one ZIP, 85.9 MB)](https://github.com/aoyukkk/forest-bird-af/releases/download/benchmark-500-v1/forest-bird-benchmark-500-v1-inputs.zip) · [ZIP checksum](input-bundle.json) · [Frozen cohort and exclusions](cohort.json) · [Current firmware scores](firmware-box-tolerant-v1.json) · [Legacy scores](firmware.json)

From the 535 confirmed deduplicated frames, retain every historical validation and test image. Drop training group `fb_0496` (21 images) because of a suspected related validation scene, then remove 14 bird-present images from the largest remaining training group by a fixed hash order on image IDs. Selection does not use model scores. The 500 include **340 historical train, 80 validation and 80 test images** across 66 groups, with 498 bird-present and two explicitly empty frames.

A third-party model that has not used these data can score all 500 after locking weights and inference settings. Disclose training or calibration overlap and report the 80 historical test frames separately. If those were used too, describe the result as public-set replay. The original reviewer saw Nikon proposals, and the data are already public; this is not a new blinded test.

## Nikon baseline on all 500

| Detection metric | Current primary | Legacy strict |
|---|---:|---:|
| Bird box F1 | 53.11% | 51.00% |
| Head box F1 | 56.20% | 55.01% |
| Eye point F1 (distance ≤ 4 px) | 38.76% | 38.76% |
| Three-part macro F1 | **49.36%** | 48.26% |

| Guidance metric (unchanged) | Nikon Z8 C3.11 |
|---|---:|
| Geometrically supported final point | **233/498 (46.79%)** |
| Geometric support, equal-group mean | 43.48% |
| Selected eye hit (≤ 4 px) | 49/192 eye-labelled frames (25.52%) |
| Selected point outside labels / abstained on bird-present frames | 85 / 180 |
| Selection on confirmed empty frames | 0/2 (too few to estimate false lock rate) |

Scores use [verified archived firmware outputs](../v1/firmware-provenance.json). Geometric support does not establish optical focus. Unlabelled parts are not negatives.

### Primary protocol: tolerant head and bird boxes

The default `box-tolerant-v1` retains all strict matches (IoU ≥ 0.50). Below 0.50, a same-class box also matches when **IoU ≥ 0.30 and the predicted box center lies inside the reference box**. Matching remains one-to-one. This accepts boxes that are looser or tighter around a target while excluding very low overlap and off-target centers on the new branch of the rule. Eye matching stays at ≤ 4 px. Guidance and explicit-empty rules still follow the [historical definitions](../v1/README.md#metric-definitions-and-comparison-rules).

The primary JSON fields are `detection_box_tolerant` and `box_tolerant_macro_f1`; `detection` and `strict_macro_f1` retain strict scores. Add `--metric-protocol strict-v1` for exact legacy replay. This revision follows inspection of example frames; rescore all models with the same protocol before comparing them.

## Score a new model

Unzip the bundle and retain `manifest.json` and `input-png/`. Run inference on those 500 PNGs, mapping predictions back to 384×256. Export one row per image using the [JSONL format](../v1/README.md#jsonl-format) and the manifest's `input_sha256`. Use an empty candidate list when nothing was detected.

```bash
python scripts/tools/forest_bird_benchmark.py score --split benchmark500 --inputs ../fb500 --predictions ../new-model-500.jsonl --details --output ../comparison-500.json
```

The scorer verifies inputs, rejects missing or extra IDs, and reports Nikon, candidate and paired geometric gains/losses. Omit `--inputs` and `--predictions` to replay the Nikon score only. Use `--split val` or `--split test` with matching predictions for the historical splits. Do not tune on all 500 and report that result as a test score. If the unified bundle is unavailable, use [the five original input archives](../../data/README.md#image-downloads) and `prepare-inputs --split benchmark500 --archives ../downloads --inputs ../fb500`.

## Branch false locks

**Branch false locks are currently N/A.** The first-pass labels do not identify branches. A point outside annotated boxes may land on a branch, other background or an unlabelled bird. A point inside a bird box can still land on a foreground branch. The 85 outside-label points are not 85 branch false locks.

For a branch-specific subset, freeze a cohort of cluttered scenes, pool each model's **final point**, merge identical points on the same image and hide their source during review. Label each point as visible bird surface, foreground branch, other non-bird surface or unclear. Report **confirmed branch locks / fixed subset frame count**, alongside usable surface hits, abstentions and unresolved points. This makes abstaining visible. Candidate false positives remain part of conditional F1. A confirmed branch lock counts once on this track and does not earn bird-surface credit; do not apply an additional arbitrary penalty. Verifying which surface actually received focus needs camera or sequence evidence.

The ZIP repackages already public inputs under the [original photo terms](../../data/README.md#rights). Scoring code is Apache 2.0 under the repository license. Firmware and vendor weights are not distributed.
