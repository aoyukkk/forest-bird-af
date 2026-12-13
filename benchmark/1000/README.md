# Forest Bird Benchmark 1000

**English** | [简体中文](README.zh-CN.md)

**Status: annotation complete; cohorts and inputs frozen on 2026-12-09; `composite-af-v3` added on 2026-12-11; `eye-ap-v1` (bird-eye AP / PR) added on 2026-12-13.** Two cohorts of 500 images each, bound to 384×256 RGB inputs.

| Cohort | Composition | Access |
|---|---|---|
| [Benchmark 500 Hard](../500/README.md) | Original public 500 images, first-round human corrections and historical split | [Existing public input ZIP](https://github.com/aoyukkk/forest-bird-af/releases/download/benchmark-500-v1/forest-bird-benchmark-500-v1-inputs.zip) |
| Benchmark 500 Ordinary | 154 local photos and 346 NABirds images, mainly single-bird scenes, with human corrections and review; excludes 18 standby images | [Input hashes and sources](ordinary-manifest.jsonl), [confirmed labels](ordinary-labels.jsonl), [factory predictions](ordinary-firmware.jsonl); no pixels in this repository |

Ordinary photos and derived inputs are not redistributed. Obtain NABirds under its [original research terms](https://dl.allaboutbirds.org/nabirds); the manifest includes NABirds IDs. Independently acquired images may not match the frozen bytes. A new-model run requires the authorized exact inputs. The supplied Nikon results can be recomputed without the images.

## Nikon baseline

Offline replay of Nikon Z8 C3.11 resource744 at locked cloud evaluation thresholds (`eye ≥ 0.60`, `head ≥ 0.50`, `bird ≥ 0.40`). The [box-tolerant part protocol](../500/README.md) accepts IoU ≥ 0.50, or IoU ≥ 0.30 when the prediction center is inside the reference box, with eye matching at ≤ 4 px. The new **`composite-af-v3`** protocol adds a unified single-frame AF score (0–100) alongside part F1.

| Cohort | Bird F1 | Head F1 | Eye F1 | Part macro F1 | Geometric guidance support | **Composite AF v3** (`v2` / BG pen) | Tiny `<40px` v3 | **Eye AP** (truncated stock*) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard 500 | 53.11% | 56.20% | 38.76% | **49.36%** | 233/498 (46.79%) | **37.37** (`38.25` / `-0.88`) | **5.24** (n=132) | 24.41% |
| Ordinary 500 | 97.84% | 92.32% | 81.50% | **90.55%** | 494/500 (98.80%) | **95.76** (`95.95` / `-0.19`) | — | 75.23% |
| Pooled 1000 | 77.50% | 78.31% | 71.34% | **75.71%** | 727/998 (72.85%) | **66.62** (`67.16` / `-0.54`) | **5.24** (n=132) | 59.40% |

Machine-readable baselines: [firmware-eye-ap-v1.json](firmware-eye-ap-v1.json) (`composite-af-v3` + `eye-ap-v1`), [firmware-composite-af-v3.json](firmware-composite-af-v3.json) (default `composite-af-v3`), and [firmware-box-tolerant-v1.json](firmware-box-tolerant-v1.json) (preserved legacy baseline; strict IoU metrics remain in all three). \*Note: the committed Nikon JSONL is threshold-truncated at the firmware gate (`eye ≥ 0.60`), so its Eye AP reflects only the high-confidence tail; for full untruncated Eye AP, candidates should export low-threshold predictions down to `0.01` (operating-point `composite-af-v3` and F1 remain unchanged because they still filter at the operating threshold). Pooled F1 is recomputed from pooled counts, not averaged across cohorts. Ordinary has no explicit empty frames and no frozen capture grouping, so ordinary and pooled reports omit group-weighted support. Neither cohort has foreground branch-surface ground truth, so offline geometry support does not equal actual camera focus.

## Composite AF v3 scoring protocol (`composite-af-v3`)

Each image is evaluated at the fixed cloud operating thresholds (default `eye 0.60 / head 0.50 / bird 0.40`, independent of in-camera host admission gates). Primary selection follows `eye > head > bird`, breaking ties by highest score.

### 1. Per-frame base score (`v2` AF hierarchy)

| Frame outcome | Credit | Rule details |
|---|---:|---|
| **Eye hit** | `+1.00` | Primary center within adaptive eye radius `clamp(0.15 × head_diag, 2.5, 6.0)` px (4.0 px if no head box) and inside a reference head box when heads are labelled. If a present frame has no finer part labelled, locking its highest available part also scores `+1.00`. |
| **Head hit (eye labelled)** | `+0.80` | Primary center falls inside a reference head box when an eye is labelled. |
| **Body hit (head/eye labelled)** | `+0.55` | Primary center falls inside a reference bird box when a head or eye is labelled. |
| **Abstain** | `0.00` | No candidate passes threshold on a present frame. |
| **Correctable outside lock** | `0.00` / `-0.10` | Primary center falls outside bird geometry, **but** another admitted candidate on the same frame hits the bird (`0.00` if co-occurring eye/head; `-0.10` if co-occurring body only). |
| **Pure outside lock** | `-0.40` | Primary center falls outside bird geometry and **no** admitted candidate hits the bird (or any admitted box on an explicit empty frame). |

### 2. Confidence-weighted background false-box penalty (`v3` addition)

On every frame, collect all admitted candidates whose center falls `outside` all labelled bird/head/eye geometry, and compute each box's normalized excess confidence above its kind threshold:

$$w = \mathrm{clamp}\!\left(\frac{\text{score} - \text{thr}}{1 - \text{thr}},\; 0,\; 1\right)$$

1. Sort the frame's background false boxes ascending by $w$ and **forgive the 1 lowest-confidence stray box** (`grace = 1`; frames with `≤ 1` background box incur `0` extra penalty).
2. From the 2nd background false box onward, deduct **`0.03 + 0.06 × w`** per box (`-0.03` at threshold up to `-0.09` at `score = 1.0`), capped at **`-0.40`** extra penalty per frame.
3. Clamp total per-frame score at a minimum floor of **`-0.55`**.
4. Normalize the summed frame scores over present frames and scale by `100` (`score_v3 = 100 × Σ frame_v3 / N_present`).

### Protocol changelog and rationale (`box-tolerant-v1` → `v2` → `composite-af-v3`)

| Change | What changed | Why it was changed |
|---|---|---|
| **1. Adaptive eye tolerance (`2.5–6.0 px`) + hierarchical credit (`+1.00 / +0.80 / +0.55`)** | Added a unified AF score alongside part F1; raised body-lock credit from `0.50` to `0.55` and scaled eye radius with head size. | In real birding—especially on slightly defocused or distant frames—locking the bird body or head first brings the subject into focus so subsequent frames acquire the eye. Fixed `4 px` radius is overly tight on close-up large heads and overly loose on tiny distant heads. |
| **2. Split outside locks into `correctable` (`0 / -0.10`) vs `pure` (`-0.40`)** | Replaced flat `-0.50` outside penalties with co-occurrence-aware penalties. | When a model detects both a true bird eye/head and a stray branch box on the same frame, tracker/selection arbitration can recover; a pure background lock with zero true-bird cues cannot. |
| **3. Added `v3` confidence-weighted background false-box penalty (`grace=1`, `-0.03` to `-0.09`, cap `-0.40`, floor `-0.55`)** | Penalizes frames that emit multiple background false boxes while leaving true-bird boxes unpenalized. | **Anti-spam fix**: under `v2`, a model emitting ~7.5 boxes/image (~4 background boxes/image) could drive abstention near 0% and convert many branch primary locks into low-penalty `correctable` frames despite ~40% part F1. **Why background-only (not total box count)**: genuine multi-bird frames (up to 8 birds) and multi-window detections on a true bird should never be penalized. **Why `grace = 1` + floor `-0.55`**: avoids punishing a benign single stray box on a hit frame, preserves single-box `correctable` behavior, and prevents double-jeopardy stacking on `-0.40` `pure` frames. **Why confidence-weighted (`0.03 + 0.06·w`)**: enforces equal responsibility (low-confidence boxes admitted to score points still pay a `-0.03` floor) while penalizing confident false locks (`-0.09`) 3× harder than borderline noise, with threshold normalization ensuring cross-brand fairness. |

### 3. Bird-Eye AP protocol (`eye-ap-v1`)

Because different camera brands and models use incompatible bounding-box tightness conventions (e.g., tight torso boxes vs full-wingspan boxes), **`eye-ap-v1`** evaluates **bird eyes only** as a threshold-free, box-convention-agnostic complement to `composite-af-v3`:

1. Pool all `kind == "eye"` candidates across the cohort (using `point_xy`, or box center if boxed) and sort descending by score (deterministic tie-break by `(image_id, orig_idx)`).
2. Greedily match each eye prediction one-to-one against the nearest unmatched reference eye on the same image within the same adaptive radius used by `composite-af-v3`: `clamp(0.15 × head_diag, 2.5, 6.0)` px (4.0 px fallback if no head box is labelled). Predictions on absent frames count as false positives.
3. Compute **COCO 101-point interpolated AP** over recall `{0.00, 0.01, …, 1.00}`, along with `max_recall`, operating-point precision/recall/F1 at `--eye-threshold`, and a sampled PR curve (`pr_101` and `pr_curve`).
4. **Low-threshold export recommendation**: to avoid truncating the PR curve, export eye candidates down to `0.01`; `composite-af-v3` and F1 automatically filter by `--eye-threshold` and are unaffected.

## Score a model

Run from the repository root. Use the exact frozen inputs and write [one prediction row per image](../v1/README.md#jsonl-format), including empty candidate lists. Map candidate coordinates back to 384×256. Default evaluation runs `composite-af-v3` at fixed thresholds of `0.60` (eye), `0.50` (head) and `0.40` (bird); pass `--metric-protocol eye-ap-v1` (or `--include-eye-ap`) to compute **both `composite-af-v3` and `eye-ap-v1`** in one run.

```bash
# Recompute composite-af-v3 + eye-ap-v1 baseline without image files
python scripts/tools/forest_bird_benchmark_1000.py score --metric-protocol eye-ap-v1

# Recompute the default composite-af-v3 baseline byte-for-byte
python scripts/tools/forest_bird_benchmark_1000.py score

# Replay the legacy box-tolerant-v1 baseline byte-for-byte
python scripts/tools/forest_bird_benchmark_1000.py score --metric-protocol box-tolerant-v1

# Check and score a complete local copy with input-png/ in its root (v3 + Eye AP)
python scripts/tools/forest_bird_benchmark_1000.py verify-inputs --inputs ../fb1000
python scripts/tools/forest_bird_benchmark_1000.py score --metric-protocol eye-ap-v1 --inputs ../fb1000 --predictions ../model.jsonl --output ../comparison-1000.json

# Score only the public hard cohort
python scripts/tools/forest_bird_benchmark_1000.py score --metric-protocol eye-ap-v1 --subset hard --inputs ../fb500 --predictions ../hard-model.jsonl
```

Use `manifest` for IDs and hashes, `export-firmware` to export saved Nikon candidates, `--subset ordinary` for the ordinary cohort only, or `--eye-threshold / --head-threshold / --bird-threshold` when evaluating a cross-brand detector at its native operating thresholds (firmware thresholds stay locked). Report individual cohorts before pooled results.

## Limitations

- Labels were reviewed with Nikon proposals visible, not blind. Existing eye boxes use their centers for scoring; manually placed points remain points. Unlabelled parts are not treated as evidence of absence.
- The [lock](lock.json) lists known unannotated parts in the accepted ordinary snapshot. Ordinary is a selection preference, not a guarantee of unobstructed birds.
- Of the NABirds images, 306 and 39 match source IDs in the historical YOLO part experiment's training and validation sets, respectively. Hard also contains historical train/validation examples. Disclose overlap for each evaluated model; the full benchmark is not a fresh independent blind test.
- No original photos, private paths, reviewer identities, vendor firmware or model weights are published here.
