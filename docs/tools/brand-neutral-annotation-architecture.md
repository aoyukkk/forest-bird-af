# Brand-Neutral Multi-Model Annotation Architecture (Static & Video-AF v4.2)

**English** | [简体中文](brand-neutral-annotation-architecture.zh-CN.md)

This document describes the complete open-weight multi-model annotation architecture and visual verification workflow used to produce **brand-neutral** Bird / Head / Eye + Pixel-Mask ground truth for [Benchmark 1500 v2-HQ](../../benchmark/1500-v2-hq/README.md) and [FlowBIF-v5 (Open 40 · STGU-125)](../../benchmark/flowbif-v5/README.md).

Source package: [`src/brand_neutral_annotator/`](../../src/brand_neutral_annotator/README.md) · Optional GPU dependencies: [`requirements-brand-neutral-annotator.txt`](../../requirements-brand-neutral-annotator.txt).

---

## 1. Why Brand-Neutral Multi-Model Annotation?

1. **Eliminating camera-vendor framing bias**: Early camera-assisted labels inherited tight torso-centric boxes from one manufacturer's firmware, unfairly inflating that brand's naive `Bird AP@50` while penalizing full-silhouette models. Using **zero camera-vendor weights** and anchoring bird extents with **SAM 2.1 pixel masks** + independent open-weight VLMs removes brand bias completely.
2. **Solving hard wildlife edge cases**: Telephoto forest and water bird photography routinely features tiny distant birds (`15–40 px` on the `384×256` score plane), soft optical defocus, wing motion blur, foliage/reed occlusion (`head_hidden` or `eye_occluded`), backlighting, and natural decoys (curled dead leaves, oak galls, pinecones, tree knots, floating sticks). Single-pass detectors systematically miss tiny birds, hallucinate eyes on blurred/occluded heads, or bloat head boxes into the chest.
3. **Cross-family consensus + visual audit**: Combining three distinct model families (`Qwen3-VL` + `SAM 2.1` + `Molmo3-8B`) exposes disagreements automatically, and rendering 3-panel zoomed audit sheets makes every single image verifiable by either a human reviewer or an independent multimodal auditor.

---

## 2. Open-Weight Foundation Model Stack & VRAM Tiers

| Role | Open-Weight Model | Purpose | VRAM / Precision Strategy |
|---|---|---|---|
| **Detector & Context Refiner** | `Qwen/Qwen3-VL-32B-Instruct` or `Qwen/Qwen3-VL-8B-Instruct` | Full-frame detection (`1536px`), blind `2×2` tile recall fallback (`1024px`), `1.65×` anti-decoy & head/occlusion refine, `384×384` pupil zoom | `≥70 GB`: 32B BF16 · `36–70 GB`: 32B NF4 (or 8B BF16 for throughput) · `20–36 GB` (L4/G4): 8B BF16 (`full_bs=2, tile_bs=4, crop_bs=8`) · `<20 GB`: 8B NF4 |
| **Pixel-Exact Body/Head Masks** | `facebook/sam2.1-hiera-large` | Static `384×256` bitpacked body masks & contour polygons; video multi-source bidirectional body propagation & ROI head tracking | BF16 (`CC ≥ 8.0`) / FP16 |
| **Independent Eye Cross-Check** | `allenai/Molmo3-8B` | Native-attention sub-pixel eye pointing on `384×384` head zooms (independent architecture from Qwen3-VL) | `≥19 GB` VRAM (`transformers ≥ 5.26.0`); automatically skipped on low-VRAM GPUs |
| **Continuous Video Point Tracker** | `facebookresearch/co-tracker` (`CoTracker3`) | Bidirectional multi-point head/eye tracking across 24 fps clips and interactive 2-second local interval retracking in Studio v2 | Used in Video-AF v4.2 (`video/v4/point_tracker.py`, `studio_ops.py`) |

---

## 3. Static Image Architecture (`src/brand_neutral_annotator/still/`)

```mermaid
flowchart LR
    IMG["Raw High-Res Image (EXIF-transposed)"] --> S1A["Stage 1A: Qwen3-VL Full Frame (1536px)"]
    S1A -->|"0 birds found (blind)"| TILE["Stage 1A-Tile: 2x2 Overlapping Tiles (58% -> 1024px)"]
    S1A -->|"candidates >= 1"| S1B["Stage 1B: 1.65x Bird Context Crop\nAnti-Decoy + Tight Bird + head_visible + Tight Head"]
    TILE --> S1B
    S1B -->|"is_real_bird = false"| REJ["Logged as Rejected Decoy"]
    S1B -->|"head_visible = true"| S1C["Stage 1C: 384x384 Head Zoom\nQwen3-VL Unobstructed Eye Pupil"]
    S1B --> S2["Stage 2: SAM 2.1 Hiera Large\nFlood-Guarded 384x256 Mask & Polygons"]
    S1B -->|"head_visible = true"| S3["Stage 3: Molmo3-8B\nIndependent 384x384 Eye Pointing"]
    S1C --> FUSE["audit_sheets.py\n3-Panel Audit Cards (Full | Raw Zoom | Annotated Zoom)"]
    S2 --> FUSE
    S3 --> FUSE
    FUSE --> AUD["Human Workbench (review_server.py)\nor Independent Multimodal VLM Audit"]
    AUD --> VER["verdicts.py\nStrict Geometry Check + Final GT & Before/After QC"]
```

### Key Static Guardrails & Design Decisions

1. **Blind `2×2` Tile Recall Fallback (`Stage 1A-Tile`)**: Whenever full-frame `1536px` detection returns `0` birds (strictly blind to whether the image is positive or negative), four overlapping `58% × 58%` quadrants resized to `1024px` are scanned. This catches `20–30 px` distant/defocused birds while preserving `0%` false positives on empty foliage/water decoys because every tile hit still passes Stage 1B's `1.65×` anti-decoy gate.
2. **`1.65×` Full-Bird Context Refine (`Stage 1B`)**:
   - **Anti-decoy verification**: Explicitly rejects curled dead leaves, hanging oak galls/nuts, pinecones, tree knots/stubs, stones, floating sticks, reflections, and shadows.
   - **Anti-head-bloat guard**: Refining `head_box` inside full-bird context eliminates crop-border torso swallowing; any refined head exceeding `62%` of bird area falls back to Stage 1A's tighter head when available.
   - **Explicit `head_visible=false` gate**: Prevents hallucinating head boxes when foliage, tree trunks, or reeds completely hide the bird's head (`eye_occluded_by="head_hidden"`).
3. **Separated Eye Zoom + Dual-Family Cross-Check (`Stage 1C` + `Stage 3`)**:
   - Both `Qwen3-VL` and `Molmo3-8B` inspect the exact same `384×384` head zoom independently.
   - Strict non-guessing policy: blurred, motion-smeared, backlit-shadowed, facing-away, or twig/reed-occluded eyes must be marked `eye_visible=false` with an explicit `eye_occluded_by` reason.
   - Disagreements (`Q=0/M=1`, `Q=1/M=0`, `shift > 3.5 px`, or dual Molmo points) are automatically surfaced in `provisional_diag.json` and highlighted in the audit-sheet header bar.
4. **3-Panel Visual Audit & Strict Verdict Invariants (`audit_sheets.py` + `verdicts.py`)**:
   - Every card places `1. FULL 3:2` (locator box + rejected decoy boxes), `2. RAW ZOOM` (completely unannotated visual ground truth), and `3. ANNOTATED ZOOM` (SAM mask + green Qwen box + dashed-lime SAM box + cyan head + yellow-circle Qwen eye + magenta-cross Molmo eye) side-by-side.
   - Reviewers select `qwen` / `sam2` / `union` / custom `[x1,y1,x2,y2]` for `bird_choice`, `keep` / `none` / custom for `head_choice`, and `qwen` / `molmo` / `avg` / `none` / custom `[[x,y]]` for `eye_choice`.
   - `verdicts.py` enforces coordinate bounds `[0, 384] × [0, 256]`, `head_box` containment inside `bird_box`, `eye` containment inside `head_box`, and renders side-by-side Before/After QC sheets for final verification.

---

## 4. Video-AF v4.2 Architecture (`src/brand_neutral_annotator/video/`)

Continuous 24 fps video introduces failure modes that static frame-by-frame labeling cannot solve: head boxes drifting onto tails during water dives, boxes lingering on borders after the bird exits, identity swaps when two birds cross, and transient eye flicker during rapid head turns.

```mermaid
flowchart TD
    VID["720p 24fps Clip (192 frames, center 3:2 crop -> 384x256)"] --> VS1["Stage 1: stage1_keyframes.py\nQwen3-VL Keyframes + Molmo3-8B Eyes + Initial SAM 2.1"]
    VS1 --> PA1["Phase A1: v4/body_sam.py\nMulti-Source Bidirectional SAM 2.1 Large Body Masks\n+ Lab Color / Static-Decoy / Seam-Agreement Filters"]
    PA1 --> PA2["Phase A2: v4/observation_audit.py\nPer-Track Anchor Audit & Exit/Dive/Crossing Triggers"]
    PA2 --> PB["Phase B: v4/head_sam.py + v4/point_tracker.py\nROI SAM 2.1 Head Tracking + CoTracker3 Bidirectional Points\n+ Hungarian Slot Matching"]
    PB --> PC["Phase C: v4/local_recheck.py\nTargeted Local VLM TTA Recheck (Flip + Tight/Wide Crops)"]
    PC --> PD["Phase D: v4/fusion.py\nTemporal State Fusion (E / H / B / N)\nDive/Exit Suppression + Crossing ID Arbitration + P0 Validator"]
    PD --> STU["Video-AF Studio v2 (studio_server.py + v4/studio_ops.py)\nShift+B/R/X/P/I Atomic Interval Ops + Local GPU Retrack"]
```

### Key Video-AF v4.2 Modules

- **`video/stage1_keyframes.py`**: Dense keyframe sampling with `Qwen3-VL` (`full` + `head zoom`) and `Molmo3-8B` eye verification to establish multi-anchor observations.
- **`video/v4/body_sam.py`**: Multi-source bidirectional `SAM 2.1 Hiera Large` body propagation with raw/clean mask cache separation, `seam_overlap` consensus, CIELAB color distance rejection, static-decoy suppression, and border-clip handling.
- **`video/v4/head_sam.py` & `video/v4/point_tracker.py`**: Tracks heads inside body-anchored `384×384` ROIs and propagates interior head/eye points bidirectionally with `CoTracker3`, preventing head boxes from jumping onto wings or tails during dives and turns.
- **`video/v4/local_recheck.py`**: Runs targeted multi-crop / horizontal-flip Test-Time Augmentation (`TTA`) rechecks strictly on ambiguous frames (exit boundaries, water dives, eye reappearance, low-confidence transitions).
- **`video/v4/fusion.py`**: Combines audited anchors, clean body masks, ROI heads, tracked eyes, and local rechecks into causally consistent per-frame `E / H / B / N` trajectories with automated P0 contract validation.
- **`video/studio_server.py` & `video/v4/studio_ops.py`**: **Video-AF Studio v2** browser UI supporting side-by-side draft version switching (`v3` vs `v4`), 3/6/12/24 fps playback, anomaly jump navigation, and 4 atomic interval tools (`Shift+B` head-absent range, `Shift+R` single-frame head re-anchor + local GPU CoTracker3 retrack, `Shift+X`/`Shift+P` eye hide / bidirectional GPU eye retrack, `Shift+I` two-bird crossing ID fix) with single-keystroke interval Undo/Redo.

---

## 5. Verification & Reproducibility

Pure-stdlib unit tests covering static verdict resolution, geometric invariant checks, JSON reply parsing, BM1000 anchor export, and Video-AF v4 geometry helpers live in [`tests/test_brand_neutral_annotator.py`](../../tests/test_brand_neutral_annotator.py):

```bash
python -m unittest tests.test_brand_neutral_annotator -v
```
