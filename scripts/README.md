# Scripts

**English** | [简体中文](README.zh-CN.md)

Grouped by task. Everything runs on the standard library or the environment
described in `docs/training/README.md`; scripts that need the vendor model
package and CUDA expect you to bring your own, since the repository holds no
vendor assets.

## pipeline/ — photo to prelabel

| Script | Purpose |
|---|---|
| `prepare_community_release.py` | Stable ID registry and source mapping |
| `extract_verified_rar.py` / `extract_verified_zip.py` | Extract, verify every file, then delete the archive |
| `sanitize_jpeg.py` | Strip JPEG metadata, keep sampling, colour and orientation |
| `finalize_community_release.py` | Image integrity, NEF review images, public copy packaging |
| `nef_review.py` | Verify compressed TIFF payload and extract the embedded JPEG |
| `z8_input.py` / `package_z8_inputs.py` | Build the fixed 384 x 256 simulation input |
| `prelabel_community.py` | Vendor post-processing inference |
| `validate_e7_backend.py` / `validate_e7_batch.py` | Model identity, CPU/GPU parity, batch config |
| `package_prelabels.py` / `build_review_page.py` | Package candidates and the review page |

## annotator/ — local annotation service

| Script | Purpose |
|---|---|
| `annotator.py` | Initialise a workspace, import frozen inputs |
| `launch_annotator.py` | Start the local service (default 127.0.0.1:8765) |
| `remote_annotator.py` / `share_annotator.py` | Remote collaborative access |
| `dedupe_annotator.py` | Similarity scan and queue folding |
| `verify_annotator_workspace.py` | Workspace structure and hash checks |

## training/ — native heads and YOLO26 parts

`prepare_z8_training.py`, `train_z8_heads.py`, `evaluate_z8_training.py`,
`probe_z8_finetune.py`, `probe_z8_multibird.py`, `benchmark_z8_candidate.py`,
plus `z8_probe_labels.py`, `z8_trainable_heads.py`, `z8_training_targets.py` and
`e7_backend.py`.

The independent YOLO26 parts scripts (`prepare_public_community.py`,
`prepare_bird_parts.py`, `import_nabirds_parts.py`, `prepare_yolo26_weights.py`,
`bird_parts_model.py`, `train_bird_parts.py`, `evaluate_bird_parts.py`,
`predict_bird_parts.py`) support B/H boxes and eye points without vendor weights.

## publish/ — database to public files

| Script | Output |
|---|---|
| `export_confirmed_labels.py` | Every human-confirmed label (JSONL/CSV/COCO/YOLO) |
| `export_z8_labels.py` | 694 per-image records |
| `export_split_manifest.py` | Frozen train/val/test split |
| `export_dedupe_queue.py` | Deduplicated queue |
| `export_best_images.py` | Review-priority ordering |
| `export_label_formats.py` | COCO/YOLO for one record |

## tools/ — benchmark scoring, verification and diagnostics

| Script | Purpose |
|---|---|
| [`forest_bird_flowbif_v5.py`](../benchmark/flowbif-v5/README.md) | FlowBIF-v5 (Open 40 · STGU-125) verifier, scorer, split-track leaderboard & 80/20 Static+BIF composite CLI |
| `video_af_stgu125.py` | Pure-stdlib Video-AF v1.3 (`STGU-125`) label-invariant sustained 125 ms spatial-temporal scoring engine |
| `video_af_v1_2.py` | Pure-stdlib shared video geometry, input validation & auxiliary v1.2 diagnostics (`VGU-Std`, `Eye-VGU`, continuity, jitter) |
| [`forest_bird_benchmark_1500_v2_hq.py`](../benchmark/1500-v2-hq/README.md) | Brand-neutral Benchmark 1500 v2-HQ verifier, dual-protocol scorer (`composite-af-v4` + `hierarchical-af-ap-v1`) & 8-way replay |
| `hierarchical_af_ap_v1.py` | Pure-stdlib zero-hyperparameter 3-Tier Hierarchical Camera-AF AP (`Eye AP`, `Head+ AP`, `Mask Bird+ AP`) & RLE mask codec |
| [`forest_bird_benchmark_1500.py`](../benchmark/1500/README.md) | Composite AF, negative FP rates, Eye AP and 8-way leaderboard replay |
| `forest_bird_benchmark_1000.py` | Score Benchmark 1000 (`composite-af-v3`, `eye-ap-v1`, `box-tolerant-v1`) |
| `forest_bird_benchmark.py` | Score Benchmark 500 and historical v1 splits (includes `eye-ap-v1` / `detection-ap-v1`) |
| `verify_repo.py` | Scan the tree for vendor assets or photos |
| `verify_annotations.py` | Check labels, splits, queue, confirmed export, private fields |
| `verify_links.py` | Check relative Markdown file targets after directory changes |
| `verify_review_page.mjs` | Static check of the review page |
| `compare_saved_decoders.py` | Compare two decoder outputs |
