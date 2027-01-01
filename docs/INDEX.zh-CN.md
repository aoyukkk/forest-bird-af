# 文档索引

[English](INDEX.md) | **简体中文**

全部文档按用途分目录。每个目录有一个索引页，这里只给入口。

## 按用途找

| 我想… | 入口 |
|---|---|
| 先知道这个项目在做什么、进展到哪 | [根 README](../README.zh-CN.md) |
| 在纯飞鸟动态基准（`FlowBIF-v5` Open 40 · `STGU-125`）上评测或查看 80/20 综合总分 | [FlowBIF-v5](../benchmark/flowbif-v5/README.zh-CN.md) |
| 在品牌中立版 Benchmark 1500 v2-HQ 上评分（`composite-af-v4` + 三级 AF AP） | [Benchmark 1500 v2-HQ](../benchmark/1500-v2-hq/README.zh-CN.md) |
| 在 Benchmark 1000 上评分（`composite-af-v3` + `eye-ap-v1`） | [Benchmark 1000](../benchmark/1000/README.zh-CN.md) |
| 使用人工校准好的标注 | [人工校准标注](../data/annotations-2026-10-25/confirmed/README.zh-CN.md) |
| 复现品牌中立多模型静图与 Video-AF v4.2 标注架构 | [品牌中立标注架构](tools/brand-neutral-annotation-architecture.zh-CN.md) · [源码包](../src/brand_neutral_annotator/README.zh-CN.md) |
| 看标注工具怎么装、怎么用 | [标注工具链](../data/annotations-2026-10-25/docs/TOOLCHAIN.zh-CN.md) · [工具说明](tools/README.zh-CN.md) |
| 知道数据、编号、标注字段的规矩 | [协议与规范](protocol/README.zh-CN.md) |
| 看预标注模型身份与 GPU 校验 | [报告](reports/README.zh-CN.md) |
| 知道哪些东西刻意没公开 | [发布边界](releases/not-published.zh-CN.md) |
| 看固件解包与模型容器格式 | [参考资料](reference/README.zh-CN.md) |

## 目录列表

| 目录 | 内容 | 索引 |
|---|---|---|
| `docs/overview/` | 项目概览、AI 初标流程历史版本 | [overview](overview/README.zh-CN.md) |
| `docs/protocol/` | 数据规范、标注字段、示例 | [protocol](protocol/README.zh-CN.md) |
| `docs/tools/` | 标注工具、Z8 复核、远程协作、AI 初标提示词 | [tools](tools/README.zh-CN.md) |
| `docs/workflow/` | 预标注、人工复核、照片征集文案 | [workflow](workflow/README.zh-CN.md) |
| `docs/reports/` | 预标注校验报告 | [reports](reports/README.zh-CN.md) |
| `docs/releases/` | 公开边界与未发布清单 | [releases](releases/README.zh-CN.md) |
| `docs/reference/` | 解包指南、NAB 容器格式 | [reference](reference/README.zh-CN.md) |

## 代码与数据

| 目录 | 内容 | 索引 |
|---|---|---|
| `benchmark/` | FlowBIF-v5（Open 40 · STGU-125）+ 80/20 总分与 Benchmark 1500 v2-HQ / 1500 / 1000 / 500 / v1 | [benchmark](../benchmark/flowbif-v5/README.zh-CN.md) |
| `data/` | 注册表、各批清单、已标注结果 | [data](../data/README.zh-CN.md) |
| `src/brand_neutral_annotator/` | 品牌中立静图三模型、Video-AF v4.2 引擎与交互复核台 | [brand_neutral_annotator](../src/brand_neutral_annotator/README.zh-CN.md) |
| `src/forest_bird_annotator/` | 标注服务与前端 | [src](../src/forest_bird_annotator/README.zh-CN.md) |
| `scripts/` | 基准评分、数据流水线、标注工具、导出与校验 | [scripts](../scripts/README.zh-CN.md) |
| `experiments/` | 预标注运行的校验记录 | [experiments](../experiments/README.zh-CN.md) |
| `tests/` | 单元与契约测试 | [tests](../tests/README.zh-CN.md) |

## 维护规则

- 新增文档放进对应主题目录，并更新该目录的 `README.md` 与 `README.zh-CN.md`。
- 中文与英文成对出现，文件名用 `.md` 与 `.zh-CN.md`。
- 提交前跑 `python scripts/tools/verify_repo.py` 与 `python scripts/tools/verify_links.py`。
