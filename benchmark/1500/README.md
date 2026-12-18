# Forest Bird Benchmark 1500

**English** · [简体中文](README.zh-CN.md)

**Does a bird detector stay quiet when there is no bird?** This benchmark adds 500 reviewed negatives to the frozen 500 Hard and 500 Ordinary images, keeping [Benchmark 1000's composite-af-v3](../1000/README.md) unchanged. Replay the table with Python 3.11+ and its standard library, without images or models.

[Scorer](../../scripts/tools/forest_bird_benchmark_1500.py) · [Stock baseline](firmware-composite-af-v3.json) · [Leaderboard JSON](leaderboard.json) · [Inputs and sources](negative-manifest.jsonl) · [Labels](negative-labels.jsonl) · [Checksums](lock.json)

## Single-frame offline results

| Detector | AF 1500 ↑ | AF 1000 | Penalty ↓ | FP images ↓ | Eye FP images ↓ | Ordinary | Hard | Tiny | Eye AP 1000 / 1500 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V4 | **63.93** | 66.78 | 2.85 | 64 (12.8%) | 24 (4.8%) | 96.23 | 37.21 | 10.00 | 72.57 / 72.34 |
| V4 + NP | **63.69** | 66.30 | 2.61 | 58 (11.6%) | 27 (5.4%) | 92.90 | 39.58 | 11.64 | 53.76 / 53.61 |
| V2 | **63.41** | 69.37 | 5.96 | 133 (26.6%) | 50 (10.0%) | 97.10 | 41.52 | 10.86 | 72.84 / 72.50 |
| V2 + NP | **63.25** | 68.76 | 5.51 | 121 (24.2%) | 58 (11.6%) | 94.03 | 43.38 | 13.74 | 53.87 / 53.59 |
| V3 | **62.38** | 64.08 | 1.71 | 38 (7.6%) | 18 (3.6%) | 94.60 | 33.44 | 4.65 | 70.40 / 70.20 |
| V3 + NP | **61.76** | 63.40 | 1.64 | 36 (7.2%) | 20 (4.0%) | 92.00 | 34.69 | 6.49 | 54.30 / 54.18 |
| Stock | **61.39** | 66.62 | 5.23 | 118 (23.6%) | 6 (1.2%) | 95.76 | 37.37 | 5.24 | 59.40 / 59.26 |
| Stock + NP | **61.00** | 65.74 | 4.74 | 105 (21.0%) | 24 (4.8%) | 92.02 | 39.35 | 6.09 | 49.19 / 48.98 |

- Ranked by unrounded AF 1500. Both FP columns count images out of the **500 new negatives**, not boxes. Eye FP is a subset of FP. See `negative.by_scene` for scene breakdowns. Tiny uses the original <40 px maximum-extent subset.
- Stock is Nikon Z8 C3.11 resource744. V2, V3 and V4 are [YCX81's 744 detectors](https://github.com/YCX81/expeed7-models). + NP means public BIRDNP V1 (96×64), with 1.65× expanded high-resolution candidate crops, verification and eye refinement. V2 labels the detector, **not** BIRDNP V2. This is not a dual-engine, tracking or in-camera test.
- Stock loses 5.23 points on 118 FP images; V4 loses 2.85 on 64. Adding NP to V4 reduces overall FP images to 58 but raises eye FP images from 24 to 27. These outputs are not proof of branch locks or missed focus. Small score gaps do not establish significant advantages.
- Eye AP is diagnostic only. Both columns use `eye-ap-v1`, separately on 1000 and 1500; eyes predicted on negatives count as false positives. AP is limited by candidate truncation and the refinement score mapping, not a full low-threshold PR ceiling.

## Scoring

1. Fixed gates: bird ≥ 0.40, head ≥ 0.50, eye ≥ 0.60. Select eye > head > bird, highest score within a class. Existing hit, abstention, outside and background rules are unchanged.
2. An empty scene with no admitted candidate earns zero, not a reward. Otherwise deduct 0.40 once, with no special eye surcharge. Sort candidates by normalized excess confidence `w = (score − threshold) / (1 − threshold)`. Exempt only the lowest w from the **extra** charge. Deduct `0.03 + 0.06 × w` per remaining candidate, capped at 0.40 extra; the frame floor is −0.55.
3. **AF 1500 = 100 × sum of all 1500 frame scores / 998 = AF 1000 − Negative500 penalty.** Two empty Hard images are already in AF 1000. There are 998 present and 502 explicitly absent images. Silence everywhere scores zero, perfect predictions score 100, and severe errors can score below zero. Do not average the three cohorts or subtract the FP rate again.
4. A single admitted false box costs about 0.0401 leaderboard points. A bird at 0.70 plus a head at 0.90 yields w values 0.5 and 0.8, a frame cost of 0.478 and a leaderboard loss of about 0.0479. Only displayed values are rounded.

## Reproduce and evaluate

Run at repository root. The last two commands create new files only. Stock combines frozen 1000 outputs and [negative predictions](negative-firmware.jsonl). [Seven additional exports](predictions/) contain only input identities, candidate geometry, classes and scores. Replaying predictions is not running the vendor models.

~~~bash
python scripts/tools/forest_bird_benchmark_1500.py score
python scripts/tools/forest_bird_benchmark_1500.py leaderboard
python scripts/tools/forest_bird_benchmark_1500.py manifest --output manifest1500.json
python scripts/tools/forest_bird_benchmark_1500.py export-firmware --output stock1500.jsonl
~~~

For a new detector, provide [one JSONL row per image](../v1/README.md#jsonl-format), containing the manifest's `image_id` and `input_sha256` plus `candidates`. Map back to 384×256. Use `box_xyxy` for bird/head and optionally `point_xy` for eyes. Use an empty list only if inference ran with no candidates. All 1500 rows are mandatory; duplicate IDs, wrong hashes and invalid geometry fail validation. Do not train or tune on this test set.

~~~bash
python scripts/tools/forest_bird_benchmark_1500.py verify-inputs --inputs BASE_ROOT --negative-inputs NEG_ROOT
python scripts/tools/forest_bird_benchmark_1500.py score --inputs BASE_ROOT --negative-inputs NEG_ROOT --predictions model1500.jsonl --output result.json
~~~

Each root contains `input-png/`. Omit `--negative-inputs NEG_ROOT` if colocated. Read `candidate` for the submitted model; `firmware` is the fixed reference. Runs without negatives remain on [Benchmark 1000](../1000/README.md), not this leaderboard.

## Data and limitations

- Negative500 comes from Wikimedia Commons. Human review covered 577 candidates with 9 exclusions. Further checks held out a bird and potential repeated scenes. Fixed order within quotas selected 487 primary and 13 reserve images: branches 170, foliage 130, reeds 80, water 70, rocks 50. The cohort was frozen before inference. This mixture is not an estimate of real-world encounter frequencies.
- No Ordinary or Negative pixels are redistributed here. Consult the Commons source pages for credits and reuse terms. The original run used Commons `imageinfo` thumbnails (`iiurlwidth=1280`), falling back to the original if absent. Pillow 11.0.0: EXIF transpose, RGB, full-frame bilinear resize to 384×256, PNG `compress_level=2`. The input hash covers RGB CHW bytes, the PNG hash covers encoded bytes. Source and encoder changes can break exact reproduction; substitutes are not accepted.
- The original [Hard](../500/README.md) and [Ordinary](../1000/README.md) sources, access restrictions, labels and score files are unchanged. This is an offline comparison, not an independent blind test or a generalization guarantee.
