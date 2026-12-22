# Forest Bird Benchmark 1500

**English** · [简体中文](README.zh-CN.md)

**Default: composite-af-v4.** Same frozen 500 Hard, 500 Ordinary and 500 Negative inputs and submission format. New costs distinguish false bodies, heads and eyes, and penalize outside selections more. Replay with Python 3.11+ and its standard library; no models or photos needed.

[Scorer](../../scripts/tools/forest_bird_benchmark_1500.py) · [Stock baseline](firmware-composite-af-v4.json) · [Leaderboard JSON](leaderboard-v4.json) · [Inputs and sources](negative-manifest.jsonl) · [Labels](negative-labels.jsonl) · [Checksums](lock.json)

## Single-frame offline results · composite-af-v4

| Detector | AF 1500 ↑ | v4 / 1000 | Penalty ↓ | FP images ↓ | Eye FP images ↓ | Ordinary | Hard | Tiny | Eye AP 1000 / 1500 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V3 | **58.95** | 62.33 | 3.38 | 38 (7.6%) | 18 (3.6%) | 94.67 | 29.85 | 1.52 | 70.40 / 70.20 |
| V4 + NP | **58.88** | 64.12 | 5.24 | 58 (11.6%) | 27 (5.4%) | 93.00 | 35.13 | 6.52 | 53.76 / 53.61 |
| V3 + NP | **58.68** | 61.98 | 3.29 | 36 (7.2%) | 20 (4.0%) | 92.04 | 31.79 | 4.24 | 54.30 / 54.18 |
| V4 | **58.51** | 64.13 | 5.62 | 64 (12.8%) | 24 (4.8%) | 96.31 | 31.82 | 4.33 | 72.57 / 72.34 |
| V2 + NP | **54.99** | 65.94 | 10.95 | 121 (24.2%) | 58 (11.6%) | 93.96 | 37.81 | 6.33 | 53.87 / 53.59 |
| V2 | **54.29** | 65.96 | 11.66 | 133 (26.6%) | 50 (10.0%) | 97.09 | 34.70 | 2.06 | 72.84 / 72.50 |
| Stock + NP | **54.22** | 63.21 | 9.00 | 105 (21.0%) | 24 (4.8%) | 91.90 | 34.41 | -1.41 | 49.19 / 48.98 |
| Stock | **54.05** | 63.75 | 9.70 | 118 (23.6%) | 6 (1.2%) | 95.79 | 31.58 | -2.96 | 59.40 / 59.26 |

- Ranked by unrounded AF 1500. Both FP columns count images out of the **500 new negatives**, not boxes. Eye FP is a subset of FP. See `negative.by_scene` for scene breakdowns. Tiny uses the original <40 px maximum-extent subset.
- Stock is Nikon Z8 C3.11 resource744. V2, V3 and V4 are [YCX81's 744 detectors](https://github.com/YCX81/expeed7-models). + NP means public BIRDNP V1 (96×64), with 1.65× expanded high-resolution candidate crops, verification and eye refinement. V2 labels the detector, **not** BIRDNP V2. This is not a dual-engine, tracking or in-camera test.
- Stock loses 9.70 points on 118 FP images; YCX81 V4 loses 5.62 on 64. The detector name V4 is unrelated to scoring version v4. Static false positives do not prove sustained locks. Small gaps do not establish significant advantages.
- Eye AP is diagnostic only. Both columns use `eye-ap-v1`, separately on 1000 and 1500; eyes predicted on negatives count as false positives. AP is limited by candidate truncation and the refinement score mapping, not a full low-threshold PR ceiling.

## Scoring

1. Gates: bird ≥ 0.40, head ≥ 0.50, eye ≥ 0.60. Select eye > head > bird, highest score within class. Keep [v3 hit geometry](../1000/README.md). Score the selected center: eye 1, head 0.80 if an eye is labeled else 1, body 0.55 if a finer part is labeled else 1. Abstention 0. Outside with a valid alternative −0.30; all outside −0.80.
2. On explicit negatives, silence scores zero. Charge only the selected kind once: body 0.70, head 0.85 or eye 1.00.
3. Group outside candidates on all frames using spatial proxies. Process body, head, eye in that order, descending confidence within each. Match same-kind representatives by box IoU ≥ 0.50 or eye distance ≤ 4 px. A new part may attach by center containment in a head (body if no head). Prefer same kind, then head, then body, nearest center for ties. Keep maximum normalized excess confidence w = (score − threshold) / (1 − threshold) per group. Exempt the lowest group from extras, charge 0.03 + 0.06 × w for each other group, cap extras at 0.40, floor frame at −1.25. One nested false body/head/eye group costs 1.00.
4. **AF 1500 = 100 × sum of frame scores / 998 = v4 on 1000 − Negative500 penalty**. Two empty Hard images count only once in the original 1000. Scores can be negative. Subsets use v4; never subtract from historical v3 scores. Eye AP is unchanged.

[Archived v3 leaderboard](leaderboard.json) · [v3 stock](firmware-composite-af-v3.json) · [v4 implementation](../../scripts/tools/composite_af_v4.py). CLI score and leaderboard default to v4; append --protocol v3 for historical results. The Python measure and leaderboard APIs retain their v3 default for compatibility; pass protocol='v4' explicitly.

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
