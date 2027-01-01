# Documentation index

[简体中文](INDEX.zh-CN.md) | **English**

Documentation is grouped by purpose. Each folder has its own index; this page is
the entry point.

## Find by intent

| I want to… | Entry |
|---|---|
| know what the project is and where it stands | [Root README](../README.md) |
| score a model on pure flying-bird video (`FlowBIF-v5` Open 40 · `STGU-125`) or 80/20 Static+BIF total | [FlowBIF-v5](../benchmark/flowbif-v5/README.md) |
| score a model on brand-neutral Benchmark 1500 v2-HQ (`composite-af-v4` + `hierarchical-af-ap-v1`) | [Benchmark 1500 v2-HQ](../benchmark/1500-v2-hq/README.md) |
| score a model on Benchmark 1000 (`composite-af-v3` + `eye-ap-v1`) | [Benchmark 1000](../benchmark/1000/README.md) |
| use the human-confirmed labels | [Confirmed labels](../data/annotations-2026-10-25/confirmed/README.md) |
| run the brand-neutral tri-model static & Video-AF v4.2 annotation pipelines | [Brand-Neutral Annotation Architecture](tools/brand-neutral-annotation-architecture.md) · [Package](../src/brand_neutral_annotator/README.md) |
| install and use the annotation tool | [Toolchain](../data/annotations-2026-10-25/docs/TOOLCHAIN.md) · [Tools](tools/README.md) |
| know the rules for data, IDs and fields | [Protocol](protocol/README.md) |
| check prelabel model identity and GPU parity | [Reports](reports/README.md) |
| see what is deliberately withheld | [Publication boundary](releases/not-published.md) |
| read the unpacking and container formats | [Reference](reference/README.md) |

## Folders

| Folder | Content | Index |
|---|---|---|
| `docs/overview/` | Project overview and the archived AI first-pass workflow | [overview](overview/README.md) |
| `docs/protocol/` | Data spec, annotation fields, examples | [protocol](protocol/README.md) |
| `docs/tools/` | Annotator, Z8 review, remote access, AI first-pass prompts | [tools](tools/README.md) |
| `docs/workflow/` | Prelabelling, human review, photo call | [workflow](workflow/README.md) |
| `docs/reports/` | Prelabel validation report | [reports](reports/README.md) |
| `docs/releases/` | Publication boundary | [releases](releases/README.md) |
| `docs/reference/` | Unpack guide and NAB container format | [reference](reference/README.md) |

## Code and data

| Folder | Content | Index |
|---|---|---|
| `benchmark/` | FlowBIF-v5 (Open 40 · STGU-125) + 80/20 Composite and Benchmark 1500 v2-HQ / 1500 / 1000 / 500 / v1 | [benchmark](../benchmark/flowbif-v5/README.md) |
| `data/` | Register, batch manifests, published labels | [data](../data/README.md) |
| `src/brand_neutral_annotator/` | Brand-neutral tri-model static & Video-AF v4.2 pipelines and review studios | [brand_neutral_annotator](../src/brand_neutral_annotator/README.md) |
| `src/forest_bird_annotator/` | Annotation service and front end | [src](../src/forest_bird_annotator/README.md) |
| `scripts/` | Benchmark scoring, pipeline, annotator, publishing and checks | [scripts](../scripts/README.md) |
| `experiments/` | Validation records for prelabel runs | [experiments](../experiments/README.md) |
| `tests/` | Unit and contract tests | [tests](../tests/README.md) |

## House rules

- Put new documents in the matching topic folder and update that folder's `README.md` and `README.zh-CN.md`.
- Ship Chinese and English together as `.md` and `.zh-CN.md`.
- Run `python scripts/tools/verify_repo.py` and `python scripts/tools/verify_links.py` before committing.
