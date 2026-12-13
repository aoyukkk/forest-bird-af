# Prelabel batch records

**English** | [简体中文](README.zh-CN.md)

Each subdirectory is one dataset prelabel batch and keeps that run's validation evidence:
batch consistency, decoder comparison, runtime lock, bilingual page checks and a
summary. Earlier exploratory training trial logs were removed to keep this directory focused on dataset provenance.

| Directory | Content |
|---|---|
| `community-prelabel-2026-10-24/` | First batch, 296 images |
| `community-prelabel-2026-10-24-batch02/` | Batch 02, 227 images |
| `community-prelabel-2026-10-24-batch03/` | Batch 03, 47 NEFs (camera-embedded JPEG) |
| `community-prelabel-2026-10-24-batch04/` | Batch 04, 64 images |
| `community-prelabel-2026-10-25-batch05/` | Batch 05, 60 images |

Images ship through releases; manifests live under `data/`.

Historical runtime locks retain their original source paths and hashes. [source-relocations.json](source-relocations.json) maps them to the current layout without asserting that refactored code produced the frozen run.
