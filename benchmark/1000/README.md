# Forest Bird Benchmark 1000

**English** | [简体中文](README.zh-CN.md)

**Status: annotation complete; frozen on 2026-12-09.** Two cohorts of 500 images each, bound to 384×256 RGB inputs.

| Cohort | Composition | Access |
|---|---|---|
| [Benchmark 500 Hard](../500/README.md) | Original public 500 images, first-round human corrections and historical split | [Existing public input ZIP](https://github.com/aoyukkk/forest-bird-af/releases/download/benchmark-500-v1/forest-bird-benchmark-500-v1-inputs.zip) |
| Benchmark 500 Ordinary | 154 local photos and 346 NABirds images, mainly single-bird scenes, with human corrections and review; excludes 18 standby images | [Input hashes and sources](ordinary-manifest.jsonl), [confirmed labels](ordinary-labels.jsonl), [factory predictions](ordinary-firmware.jsonl); no pixels in this repository |

Ordinary photos and derived inputs are not redistributed. Obtain NABirds under its [original research terms](https://dl.allaboutbirds.org/nabirds); the manifest includes NABirds IDs. Independently acquired images may not match the frozen bytes. A new-model run requires the authorized exact inputs. The supplied Nikon results can be recomputed without the images.

## Nikon baseline

Offline replay of Nikon Z8 C3.11 resource744. The [hard-cohort box-tolerant protocol](../500/README.md) accepts IoU ≥ 0.50, or IoU ≥ 0.30 when the prediction center is inside the reference box. Eye matching stays at ≤ 4 px.

| Cohort | Bird F1 | Head F1 | Eye F1 | Part macro F1 | Geometric guidance support |
|---|---:|---:|---:|---:|---:|
| Hard 500 | 53.11% | 56.20% | 38.76% | **49.36%** | 233/498 (46.79%) |
| Ordinary 500 | 97.84% | 92.32% | 81.50% | **90.55%** | 494/500 (98.80%) |
| Pooled 1000 | 77.50% | 78.31% | 71.34% | **75.71%** | 727/998 (72.85%) |

The [JSON baseline](firmware-box-tolerant-v1.json) retains strict IoU results as well. Pooled F1 is recomputed from pooled counts, not averaged across cohorts. Ordinary has no explicit empty frames and no frozen capture grouping. Ordinary and pooled reports therefore omit group-weighted support. Neither cohort measures branch false locks or actual camera focus.

## Score a model

Run from the repository root. Use the exact frozen inputs and write [one prediction row per image](../v1/README.md#jsonl-format), including empty candidate lists. Map candidate coordinates back to 384×256. Guidance uses fixed thresholds of 0.60 (eye), 0.50 (head) and 0.40 (bird) for both models.

```bash
# Recompute the supplied baseline without image files
python scripts/tools/forest_bird_benchmark_1000.py score

# Check and score a complete local copy with input-png/ in its root
python scripts/tools/forest_bird_benchmark_1000.py verify-inputs --inputs ../fb1000
python scripts/tools/forest_bird_benchmark_1000.py score --inputs ../fb1000 --predictions ../model.jsonl --output ../comparison-1000.json

# Score only the public hard cohort
python scripts/tools/forest_bird_benchmark_1000.py score --subset hard --inputs ../fb500 --predictions ../hard-model.jsonl
```

Use `manifest` for IDs and hashes, `export-firmware` to export saved Nikon candidates, or `--subset ordinary` for the ordinary cohort only. Report individual cohorts before pooled results.

## Limitations

- Labels were reviewed with Nikon proposals visible, not blind. Existing eye boxes use their centers for scoring; manually placed points remain points. Unlabelled parts are not treated as evidence of absence.
- The [lock](lock.json) lists known unannotated parts in the accepted ordinary snapshot. Ordinary is a selection preference, not a guarantee of unobstructed birds.
- Of the NABirds images, 306 and 39 match source IDs in the historical YOLO part experiment's training and validation sets, respectively. Hard also contains historical train/validation examples. Disclose overlap for each evaluated model; the full benchmark is not a fresh independent blind test.
- No original photos, private paths, reviewer identities, vendor firmware or model weights are published here.
