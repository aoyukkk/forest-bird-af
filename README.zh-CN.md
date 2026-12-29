# forest-bird-af

[English](README.md) | **简体中文**

**[Video-AF v1.2（Open 248）与 80/20 静+动综合总分](benchmark/video-af-v1.2/README.zh-CN.md) 已发布。** 新增 248 条 720p 24 fps 连续合成视频测试集（`47,616` 帧 · `16` 类场景 · 模型盲审 GT）、纯 Python 标准库 **`video-af-v1.2`** 评测引擎（严格区分 `Frame-24` / `Online-24` 双轨、`VGU-Standard` / `VGU-Precision` / `Eye-VGU`、精确 VGU 拆解、时序连续性与运动补偿抖动），以及 **`80%` 静态（`BM1500 v2-HQ`）+ `20%` 视频（`Video-AF v1.2`）** 跨品牌综合总分。

[Video-AF v1.2 协议、榜单与测试集下载](benchmark/video-af-v1.2/README.zh-CN.md) · [80/20 综合总分 JSON](benchmark/video-af-v1.2/static-video-composite-80-20.json) · [Open 248 分轨榜单 JSON](benchmark/video-af-v1.2/open248-leaderboard-v1.2.json) · [Video-AF v1.2 引擎源码](scripts/tools/video_af_v1_2.py)

**[Forest Bird Benchmark 1500 v2-HQ](benchmark/1500-v2-hq/README.zh-CN.md)**（静态品牌中立高精度重标 + 零超参三级 AF AP）在完全冻结旧版输入与历史成绩的基础上，采用 `Qwen3-VL-32B` + `SAM 2.1` 像素级全鸟 RLE 掩码 + `Molmo3-8B` 眼点交叉核验 + **415 次人工复核**，彻底消除旧 `v1` 的 Z8 原厂框主场偏差（`1,027` 鸟身 / `1,024` 像素掩码 / `1,002` 鸟头 / `813` 鸟眼），并配备零超参 **`hierarchical-af-ap-v1`** 三级相机 AF AP（`Eye AP / Head+ AP / Mask Bird+ AP`）。

[v2-HQ 协议、跨品牌总榜与命令](benchmark/1500-v2-hq/README.zh-CN.md) · [v2-HQ 8 组复算榜单](benchmark/1500-v2-hq/leaderboard-v2-hq.json) · [跨品牌汇总 JSON](benchmark/1500-v2-hq/cross-brand-summary-v2-hq.json) · [三级层级 AF AP 算法](scripts/tools/hierarchical_af_ap_v1.py)

[冻结旧版 Benchmark 1500 v1](benchmark/1500/README.zh-CN.md) · [v1 原厂基线](benchmark/1500/firmware-composite-af-v4.json) · [v1 榜单 JSON](benchmark/1500/leaderboard-v4.json) · [空景来源与输入哈希](benchmark/1500/negative-manifest.jsonl)

[Benchmark 1000 协议、鸟眼 AP 与评分](benchmark/1000/README.zh-CN.md) · [原厂 v3 + 鸟眼 AP 基线](benchmark/1000/firmware-eye-ap-v1.json) · [原厂 v3 基线](benchmark/1000/firmware-composite-af-v3.json) · [旧版 v1 基线](benchmark/1000/firmware-box-tolerant-v1.json) · [下载 500 张公开难例](https://github.com/aoyukkk/forest-bird-af/releases/download/benchmark-500-v1/forest-bird-benchmark-500-v1-inputs.zip)

常规组和空景组公开标注、输入哈希和原厂候选，不分发未获再分发许可的照片或输入。历史数据集划分与成绩保持不变；早期探索性训练与试跑日志已清理，仓库聚焦于数据集构建与评测基准。

更新于 **2026-12-29**。

**[品牌中立多模型标注架构（静态图 + Video-AF v4.2）](docs/tools/brand-neutral-annotation-architecture.zh-CN.md)** 现已在 [`src/brand_neutral_annotator/`](src/brand_neutral_annotator/README.zh-CN.md) 完整开源：包含静态图三模型精标管线（`Qwen3-VL-32B/8B` + `2×2` 盲扫分块 + `1.65×` 防诱饵/遮头精修 + `SAM 2.1 Large` + `Molmo3-8B` 独立眼检 + 三联复核图与裁决校验）、Video-AF v4.2 时序防漂移引擎（`SAM 2.1` + `CoTracker3` + 局部 TTA 复检），以及静态 SVG / Video-AF Studio v2 交互式复核台。

## 从这里开始

| 你想做什么 | 入口 |
|---|---|
| 在连续视频基准（`Video-AF v1.2` Open 248）上评测或计算 80/20 静+动综合总分 | [Video-AF v1.2 与 80/20 综合总分](benchmark/video-af-v1.2/README.zh-CN.md) |
| 在品牌中立版 Benchmark 1500 v2-HQ 上评测（`composite-af-v4` + 零超参三级 AF AP） | [Benchmark 1500 v2-HQ](benchmark/1500-v2-hq/README.zh-CN.md) |
| 在冻结旧版 Benchmark 1500 v1 上评测模型（含空景扣分） | [评分规则、排行榜与命令](benchmark/1500/README.zh-CN.md) |
| 在 Benchmark 1000 上评测模型（`composite-af-v3` + `eye-ap-v1`） | [Benchmark 1000](benchmark/1000/README.zh-CN.md) · [Benchmark 500 难例](benchmark/500/README.zh-CN.md) |
| 复跑历史测试集及指标 | [历史协议](benchmark/v1/README.zh-CN.md) · [80 张原厂测试成绩](benchmark/v1/firmware-test.json) |
| 下载照片或精确的 384×256 输入 | [图片下载](data/README.zh-CN.md#图片下载) |
| 使用完整人工确认标注 | [标注与格式](data/annotations-2026-10-25/README.zh-CN.md) |
| 复现品牌中立多模型标注架构（静态图三模型与 Video-AF v4.2） | [品牌中立标注架构](docs/tools/brand-neutral-annotation-architecture.zh-CN.md) · [`src/brand_neutral_annotator/`](src/brand_neutral_annotator/README.zh-CN.md) |
| 查看、修改标注 | [本地人工复核工具](docs/tools/z8-review.zh-CN.md) |
| 查看数据规范、校验与脚本 | [文档索引](docs/INDEX.zh-CN.md) · [脚本索引](scripts/README.zh-CN.md) |

## 当前可用内容

| 产物 | 状态 |
|---|---|
| Video-AF v1.2 (Open 248) 与 80/20 总分 | `248` 条 720p 24 fps 视频（`47,616` 帧、`16` 类场景、盲审 GT）通过 Release [`video-af-v1.2-open248`](https://github.com/aoyukkk/forest-bird-af/releases/tag/video-af-v1.2-open248) 分发 + 纯标准库 `video-af-v1.2` 引擎 + 80/20 跨品牌综合总分（`Private` 留出集不公开） |
| Benchmark 1500 v2-HQ | 品牌中立高精度标注（`1,027` 鸟、`1,024` SAM 2.1 RLE 掩码、`1,002` 头、`813` 眼）+ 零超参 `hierarchical-af-ap-v1` + `composite-af-v4` |
| Benchmark 1500 v1 | 1,500 张冻结输入、空景误报与眼误报、8 组可复算结果 |
| Benchmark 1000 | 1,000 张冻结评测集（500 难例 + 500 常规），支持 `composite-af-v3` 与 `eye-ap-v1`（鸟眼 AP / PR） |
| 公开图片 | 五批 Release 已公开：568 JPG、7 PNG、119 NEF；图片本体不放 Git |
| 模型输入 | 694 张冻结 RGB PNG、对应 CHW 输入和哈希 |
| 人工确认标注 | 547 条，保留原始眼点、框、形状 ID 和辅助区域 |
| 去重后的复核队列 | 535 张已确认可用，**仅 1 张待裁决**（`fb_0588`） |
| 重复图归档 | 保留 12 条已确认、146 条草稿；这些草稿不是新增待标任务 |
| 评估划分 | 训练 375 / 验证 80 / 测试 80，训练前按关联组冻结 |

[694 条全量快照](data/annotations-2026-10-25/labels/community-corrections-v1.jsonl)
还包括草稿和待裁决项。**未确认记录不能当作无鸟负例。**
[120 张优先浏览清单](data/annotations-2026-10-25/docs/CURATION.zh-CN.md)仅用于查看顺序，
不是完整标签集，也不是测试集。

## 怎样使用标注

- 以 [confirmed.jsonl](data/annotations-2026-10-25/confirmed/confirmed.jsonl) 为无损入口，
  坐标绑定冻结的 **384×256 输入**。
- 眼睛只有实际标过边界才有眼框。COCO/YOLO 视图包含 **1,041 个原有框**，
  另外保留 **160 个纯眼点**，不制造固定尺寸眼框。[格式说明](data/annotations-2026-10-25/confirmed/README.zh-CN.md)。
- COCO/YOLO 是**部分框视图**，不能直接当作完整 BHE 检测训练真值；
  缺少眼框不代表该处是背景。
- 本轮是在显示 Z8 候选后人工复核，不是独立盲标；多鸟部位的实例关联尚未建立。
- 由于不同品牌与模型的鸟身/鸟头画框松紧规范不统一，跨品牌无门槛 AP 对比请优先使用 [Benchmark 1500 v2-HQ](benchmark/1500-v2-hq/README.zh-CN.md) 的 **`hierarchical-af-ap-v1`**（零超参三级相机 AF AP：`Eye AP / Head+ AP / Mask Bird+ AP`），或使用 **`eye-ap-v1`** 单独评测鸟眼点 AP。

## 下载后先检查

公开数据检查与基准复算仅需 Python 3.11+ 标准库，不需要 GPU、照片或厂商包：

```bash
git clone https://github.com/aoyukkk/forest-bird-af.git
cd forest-bird-af
python scripts/tools/verify_annotations.py
python scripts/tools/verify_links.py
python scripts/tools/verify_repo.py
python scripts/tools/forest_bird_video_af_v1_2.py verify
python scripts/tools/forest_bird_video_af_v1_2.py leaderboard
python scripts/tools/forest_bird_benchmark_1500_v2_hq.py verify
python scripts/tools/forest_bird_benchmark_1500_v2_hq.py leaderboard
python scripts/tools/forest_bird_benchmark_1500.py leaderboard
python scripts/tools/forest_bird_benchmark_1000.py score --metric-protocol eye-ap-v1
```

标注界面依赖见 [requirements-annotator.txt](requirements-annotator.txt)，详见[测试指南](tests/README.zh-CN.md)与[发布边界](docs/releases/not-published.zh-CN.md)。
仓库不包含固件、原厂或修改后的厂商权重、特征缓存和生产标注数据库。

## 仓库地图

| 目录 | 内容 |
|---|---|
| [benchmark/](benchmark/video-af-v1.2/README.zh-CN.md) | Video-AF v1.2（Open 248）+ 80/20 综合总分与 Benchmark 1500 v2-HQ / 1500 / 1000 / 500 / v1 |
| [data/](data/README.zh-CN.md) | 图片下载、编号、标注、去重和划分 |
| [scripts/](scripts/README.zh-CN.md) | 基准评分、数据流水线、标注工具、导出和检查 |
| [src/brand_neutral_annotator/](src/brand_neutral_annotator/README.zh-CN.md) | 品牌中立三模型静态精标管线、三联核验工具、Video-AF v4.2 引擎与 Studio v2 复核台 |
| [src/forest_bird_annotator/](src/forest_bird_annotator/README.zh-CN.md) | 标注服务与浏览器前端 |
| [docs/](docs/INDEX.zh-CN.md) | 数据规范、标注工具、流程与校验说明 |
| [experiments/](experiments/README.zh-CN.md) | 数据集预标注批次的校验与运行时锁 |
| [tests/](tests/README.zh-CN.md) | 单元测试与公开数据契约检查 |

## 致谢与许可

特别感谢 **[y-g-jiang](https://github.com/y-g-jiang)** 对本项目的支持，以及在数据集审查与评测指标改进上的宝贵建议。

代码采用 [Apache-2.0](LICENSE)，原创文档和元数据采用 CC BY 4.0。
照片版权归投稿者，遵循[照片使用范围](data/community-2026-10-24/README.zh-CN.md#使用范围)。
感谢提供照片的摄影者和[致谢名单](ACKNOWLEDGMENTS.md)中的上游项目。
