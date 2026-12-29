# brand_neutral_annotator

**English** | [简体中文](README.zh-CN.md)

Open-source implementation of the **brand-neutral multi-model annotation architecture** used to build `Forest Bird Benchmark 1500 v2-HQ` and `Video-AF v1.2 (Open 248)` — with **zero camera-vendor weights or framing priors**.

For full methodology, design rationale, and Mermaid architecture diagrams see [Brand-Neutral Multi-Model Annotation Architecture](../../docs/tools/brand-neutral-annotation-architecture.md).

## Package layout

| Module | Purpose |
|---|---|
| `still/pipeline.py` | Tri-model static image pipeline: `Qwen3-VL-32B/8B` (1536px full + blind `2×2` tile recall fallback + `1.65×` anti-decoy & head-occlusion refine + `384×384` pupil-only zoom) + `SAM 2.1 Hiera Large` pixel masks + `Molmo3-8B` independent eye cross-check |
| `still/audit_sheets.py` | Fuses Stage 1+2+3 outputs into `provisional_draft.jsonl`, flags cross-model disagreements, and renders high-resolution 3-panel (`FULL 3:2 \| RAW ZOOM \| ANNOTATED ZOOM`) cards & 5-card audit sheets |
| `still/verdicts.py` | Pure-stdlib verdict resolver, geometric invariant validator (`head-in-bird`, `eye-in-head`, `head/bird` bounds), Before/After QC sheet renderer, and BM1000-compatible anchor exporter |
| `still/review_server.py` | Interactive SVG browser review workbench (SAM mask toggle, Qwen/Molmo eye references, box/corner editing, undo/redo, atomic JSON persistence) |
| `video/stage1_keyframes.py` | Video Stage 1 keyframe annotator (`Qwen3-VL` full + head zoom + `Molmo3-8B` eye check + initial `SAM 2.1` tracking) |
| `video/v4/` | Video-AF v4.2 temporal anti-drift engine: multi-source bidirectional `SAM 2.1 Large` body tracking (`body_sam.py`), ROI `SAM 2.1` head tracking (`head_sam.py`), `CoTracker3` bidirectional point tracking (`point_tracker.py`), local VLM TTA recheck (`local_recheck.py`), observation audit (`observation_audit.py`), temporal state fusion (`fusion.py`), atomic interval retrack ops (`studio_ops.py`), and end-to-end runner (`run_v4.py`) |
| `video/studio_server.py` | **Video-AF Studio v2** browser workbench with draft version switcher, slow-mo playback, anomaly jump navigator, and `Shift+B/R/X/P/I` atomic video-level correction ops backed by local GPU CoTracker3 retracking |

## Install

Core verdict resolution and geometry validation run on Python 3.11+ stdlib alone. For GPU inference and review workbenches:

```bash
pip install -r requirements-brand-neutral-annotator.txt
```

## Quick start

### 1. Static images (any folder of photos)

```bash
# Stage 1 (Qwen3-VL) + Stage 2 (SAM 2.1 Large) + Stage 3 (Molmo3-8B)
PYTHONPATH=src python -m brand_neutral_annotator.still.pipeline \
  --img-dir /path/to/images \
  --out-dir /path/to/still_work/results

# Render 3-panel visual audit sheets (Full | Raw Zoom | Annotated Zoom)
PYTHONPATH=src python -m brand_neutral_annotator.still.audit_sheets \
  --img-dir /path/to/images \
  --results-dir /path/to/still_work/results \
  --out-dir /path/to/still_work

# Apply human or multimodal-VLM verdicts & export verified GT + Before/After QC
PYTHONPATH=src python -m brand_neutral_annotator.still.verdicts \
  --draft /path/to/still_work/provisional_draft.jsonl \
  --verdicts /path/to/still_work/verdicts.jsonl \
  --out-dir /path/to/still_work/final_gt \
  --img-dir /path/to/images --render-qc

# Optional: launch interactive SVG review workbench
PYTHONPATH=src python -m brand_neutral_annotator.still.review_server \
  --work-dir /path/to/still_work --port 8766
```

### 2. Continuous video (Video-AF v4.2 + Studio v2)

```bash
# Stage 1 keyframes & initial tracking
PYTHONPATH=src python -m brand_neutral_annotator.video.stage1_keyframes --help

# Stage 2 Video-AF v4.2 temporal anti-drift fusion (set VAF_DIR / VAF_OPEN_ROOT)
PYTHONPATH=src python -m brand_neutral_annotator.video.v4.run_v4 --help

# Launch Video-AF Studio v2 browser workbench
PYTHONPATH=src python -m brand_neutral_annotator.video.studio_server \
  --vaf-dir /path/to/video_af_work \
  --videos-root /path/to/videos \
  --port 8767
```

## Boundaries

This package contains **code, prompts, and schema tooling only** — no private datasets, no camera firmware or vendor model weights, and no personal paths or network proxies.
