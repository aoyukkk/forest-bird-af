# FlowBIF-v5（Open 40）· STGU-125 飞板表现基准与 80/20 静+飞综合总分

[English](README.md) | **简体中文**

**FlowBIF-v5** 正式替代旧版混合林间视频集（Open 248 已退役并从 GitHub Releases 撤下），聚焦 **40 条纯飞鸟（Bird-in-Flight）** 24 fps 高难动态测试集（`7,680` 帧 · `6` 类纯飞鸟与空水空天场景 · 全集 2 轮独立交叉视觉终审且 `P0 = 0`），配套标签无关的 **`STGU-125`**（`video-af-v1.3-stgu125`）时序空间效用评分协议，并与 [Benchmark 1500 v2-HQ](../1500-v2-hq/README.zh-CN.md) 按 **`80%` 静态 + `20%` 飞板表现** 构成跨品牌综合总分。

[评分协议规范](SPEC.zh-CN.md) · [协议参数 JSON](protocol-v1.3-stgu125.json) · [STGU-125 核心引擎](../../scripts/tools/video_af_stgu125.py) · [命令行工具](../../scripts/tools/forest_bird_flowbif_v5.py) · [飞板分轨榜单 JSON](flowbif-v5-leaderboard-stgu125.json) · [80/20 综合总分 JSON](static-bif-composite-80-20.json) · [终审清单](flowbif-v5-audit-manifest.json) · [校验锁与哈希](lock.json)

> **为什么升级为 FlowBIF-v5 + `STGU-125`？**
> 1. **纯飞鸟真实痛点聚焦**：剔除早年略显刻意的林间摆枝/静态栖息镜头，全面转向纯飞鸟实战挑战——远距小飞鸟、高速横飞、俯冲急转、开阔起飞、双鸟空交与空水空天误报对照。
> 2. **100% 标签无关空间评分（`STGU-125`）**：帧级奖励完全取决于当前活跃对焦引导点落在真实鸟眼/鸟头/鸟身像素轮廓上的几何位置，不再因不同品牌把同一引导点标成 `"bird"`、`"head"` 或 `"eye"` 而产生跨品牌标签偏置。
> 3. **连续 125 ms（3 帧）同鸟稳定追踪门限**：单帧偶然命中不再得分，必须连续 3 帧（24 fps 下 125 ms）稳定落在同一只鸟上才计入有效引导，清晰拉开高速预测追踪与逐帧单图检测的能力差距。
> 4. **评测边界与私有集隔离**：全部成绩均基于实读固件模型离线复放，衡量 **AI 主体识别与对焦引导点定位精度**，不代表实机马达与 PDAF 闭环合焦率。`Private` 私有留出集全程隔离不公开。

![林鸟自动对焦跨品牌实测总榜（静态 BM1500 + FlowBIF-v5 飞板表现）](../../docs/figures/figure-static-bif-composite-80-20.png)

---

## 一、下载 FlowBIF-v5 Open 40 测试集（GitHub Release `video-af-v1.3-flowbif-v5`）

轻量清单与结果（`flowbif-v5-clips.jsonl`、`flowbif-v5-events.jsonl`、`flowbif-v5-audit-manifest.json`、`protocol-v1.3-stgu125.json`、榜单 JSON 与 `lock.json`）直接随本 Git 仓库分发；完整 7,680 帧逐帧终审标注（`frames.jsonl`）、全部 40 条 720p MP4 视频与逐帧 RGB 哈希、总览拼图以及可一键复算的 Nikon Z8 原厂 744 坐标基线通过 GitHub Release [`video-af-v1.3-flowbif-v5`](https://github.com/aoyukkk/forest-bird-af/releases/tag/video-af-v1.3-flowbif-v5) 分发：

| Release 压缩包 | 内容 | 用途 |
|---|---|---|
| [`flowbif-v5-open40-gt.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.3-flowbif-v5/flowbif-v5-open40-gt.zip) | `clips.jsonl`、`frames.jsonl`（7,680 帧）、`events.jsonl`（146 事件）、`audit_manifest.json`、`protocol_v1_3.json` | 完整 2 轮交叉终审真值（`P0 = 0`） |
| [`flowbif-v5-open40-videos.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.3-flowbif-v5/flowbif-v5-open40-videos.zip) | 全部 40 条视频（`V5001`–`V5079`，`.mp4` + `.frames.json`）与 `manifest.json` | 720p 24 fps 纯飞鸟测试视频与逐帧 RGB 哈希 |
| [`flowbif-v5-open40-contact-sheets.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.3-flowbif-v5/flowbif-v5-open40-contact-sheets.zip) | 40 张 `V50XX/sheet.jpg` 抽帧总览图 + `manifest.json` | 可选视觉速览与场景检查 |
| [`flowbif-v5-open40-z8-stock-baseline.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.3-flowbif-v5/flowbif-v5-open40-z8-stock-baseline.zip) | `z8_stock_frame24.jsonl`（仅坐标预测，不含任何权重） | 一键复算验证 `STGU-125 = 33.70` / `80/20 = 49.66` |
| [`SHA256SUMS.txt`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.3-flowbif-v5/SHA256SUMS.txt) | 全部 Release 压缩包 SHA-256 校验值 | 完整性核对（与 [`lock.json`](lock.json) 同步） |

### FlowBIF-v5 Open 40 数据集盘点（6 类场景 · 40 条视频 · 7,680 帧 · 146 事件）

- **评分平面**：由 `1280×720`（8 秒 @ 24 fps）中心裁切 `1080×720`（`crop_xyxy_source = [100, 0, 1180, 720]`）再缩放至 `384×256`。
- **帧级状态分布**：`E` = `5,212`，`H` = `1,540`，`B` = `160`，`N` = `768`。
- **实例眼部可见性**：`visible` = `5,956`，`hidden` = `2,108`（全部 40/40 条经 2 轮独立交叉终审，`P0 = 0`）。
- **6 类场景**：远距小飞鸟（8）、高速横飞（8）、俯冲急转（8）、开阔起飞（6）、双鸟空交（6）、空水空天（4，纯负样本对照）。

---

## 二、跨品牌 80/20 静态 + 飞板表现综合总分

主公式（未四舍五入精确加权，展示时保留两位小数）：

$$S_{\text{total}}^{(80/20)} = 0.80 \times \mathrm{BM1500\_v2\_HQ}_{\text{v4}} + 0.20 \times \mathrm{FlowBIF\_v5}_{\text{STGU-125}}$$

### 2.1 主总榜（7 款机身 · 8 组配置 · 显式标注视频赛道）

| 排名 | 机型 · 固件与复放口径 | 视频赛道 | **综合总分 (80/20)** | 静态总分 (80%) | 常规 / 困难 / 极小鸟 | 静态空景误报 ↓ | **飞板表现 (20%)** | 远距 / 横飞 / 起飞 / 俯冲 / 双鸟 | 飞板锁眼 | 飞板空景 ↓ | 权重对照 (70/30 · 50/50) |
|---:|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| 1 | **Nikon Z8 · 拍鸟增强 V3 (`04.71.w4`)** | `Online-24` | **81.96** | **85.49** (68.39) | 95.7 / **83.7** / **80.6** | 56 (11.2%) | **67.82** (13.56) | **73.7** / **94.2** / **90.5** / **68.5** / **57.9** | **78.9%** | 45.6% | 80.19 · 76.66 |
| 2 | **Sony α7R VI · 原厂 1.02 (5档)** | `Frame-24` | **66.37** | 73.16 (58.52) | **97.3** / 52.4 / 30.4 | **19 (3.8%)** | 39.24 (7.85) | 23.9 / 70.3 / 64.0 / 35.5 / 24.5 | 74.2% | 22.1% | 62.98 · 56.20 |
| 3 | **Panasonic S5 II · 原厂 3.7（内部 3.74）** | `Frame-24` | **64.72** | 71.80 (57.44) | 95.4 / 58.2 / 27.8 | 54 (10.8%) | 36.41 (7.28) | 12.0 / 59.5 / 60.5 / 41.2 / 22.4 | 52.6% | 13.5% | 61.18 · 54.10 |
| 4 | **Sony α1 · 三方固件 V2.60（点/区 2× ROI）** | `Frame-24` | **64.27** | 71.67 (57.34) | 92.1 / 56.1 / 45.9 | 29 (5.8%) | 34.66 (6.93) | 30.7 / 63.9 / 50.6 / 30.6 / 17.8 | 50.1% | 20.3% | 60.57 · 53.16 |
| 5 | **Sony α1 II · 原厂 4.00（= α7R V 4.00 同源）** | `Frame-24` | **61.23** | 71.06 (56.85) | 94.0 / 51.4 / 30.2 | 20 (4.0%) | 21.91 (4.38) | 15.0 / 47.0 / 35.9 / 18.7 / 14.7 | 44.1% | 21.7% | 56.32 · 46.49 |
| 6 | **Sony α1 · 三方固件 V2.60（广域单全图）** | `Frame-24` | **53.51** | 60.06 (48.05) | 90.8 / 32.6 / 17.0 | **19 (3.8%)** | 27.27 (5.45) | 10.8 / 49.3 / 50.0 / 27.9 / 15.1 | 43.3% | 16.7% | 50.23 · 43.67 |
| 7 | **Canon EOS R5 II · 原厂 1.3.2** | `Online-24` | **52.69** | 57.29 (45.83) | 87.6 / 32.6 / 14.3 | 36 (7.2%) | 34.27 (6.85) | 17.6 / 40.3 / 63.3 / 30.8 / 27.5 | 45.0% | **8.1%** | 50.39 · 45.78 |
| 8 | **Nikon Z8 · 原厂 C 3.11（744）** | `Frame-24` | **49.66** | 53.65 (42.92) | 93.4 / 25.0 / 2.5 | 72 (14.4%) | 33.70 (6.74) | 7.9 / 55.8 / 76.7 / 34.4 / 17.0 | 48.9% | 23.4% | 47.67 · 43.67 |

### 2.2 严格分轨 FlowBIF-v5 `STGU-125` 详细成绩

**赛道一：`Online-24`（因果在线跟踪 · 含 Z8 V3 多模式对照）**

| 类型 | 方案 | **STGU-125** | `G_vis` | `−C_N` | 飞板锁眼 | 远距小飞鸟 | 高速横飞 | 开阔起飞 | 俯冲急转 | 双鸟空交 | 空景误报 ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 消融对照 | **Nikon Z8 · 拍鸟增强 V3 (飞板 12Hz 同步实显)** | **71.99** | 78.58 | -6.59 | 78.3% | 84.2 | 93.5 | 92.0 | 71.1 | 52.1 | 32.9% |
| **主口径** | **Nikon Z8 · 拍鸟增强 V3 (飞板 24Hz 异步实显)** | **67.82** | 76.94 | -9.11 | **78.9%** | 73.7 | **94.2** | 90.5 | 68.5 | **57.9** | 45.6% |
| 消融对照 | **Nikon Z8 · 拍鸟增强 V3 (飞板 24Hz 异步全口径)** | **63.06** | 76.94 | -13.88 | 79.0% | 73.7 | 94.2 | 90.5 | 68.5 | 57.9 | 69.4% |
| 消融对照 | **Nikon Z8 · 拍鸟增强 V3 (栖息 24Hz 异步实显)** | **49.25** | 56.05 | -6.80 | 69.8% | 35.3 | 68.1 | 73.9 | 54.0 | 49.0 | 34.0% |
| **主口径** | **Canon EOS R5 II · 原厂 1.3.2** | **34.27** | 35.88 | **-1.61** | 45.0% | 17.6 | 40.3 | 63.3 | 30.8 | 27.5 | **8.1%** |

**赛道二：`Frame-24`（无状态逐帧检测 · 6 组配置）**

| 轨内序 | 方案 | **STGU-125** | `G_vis` | `−C_N` | 飞板锁眼 | 远距小飞鸟 | 高速横飞 | 开阔起飞 | 俯冲急转 | 双鸟空交 | 空景误报 ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Sony α7R VI · 原厂 1.02 (5档)** | **39.24** | 43.67 | -4.43 | **74.2%** | 23.9 | **70.3** | 64.0 | 35.5 | **24.5** | 22.1% |
| 2 | **Panasonic S5 II · 原厂 3.7（内部 3.74）** | **36.41** | 39.12 | **-2.71** | 52.6% | 12.0 | 59.5 | 60.5 | **41.2** | 22.4 | **13.5%** |
| 3 | **Sony α1 · 三方固件 V2.60（点/区 2× ROI）** | **34.66** | 38.72 | -4.06 | 50.1% | **30.7** | 63.9 | 50.6 | 30.6 | 17.8 | 20.3% |
| 4 | **Nikon Z8 · 原厂 C 3.11（744）** | **33.70** | 38.39 | -4.69 | 48.9% | 7.9 | 55.8 | **76.7** | 34.4 | 17.0 | 23.4% |
| 5 | **Sony α1 · 三方固件 V2.60（广域单全图）** | **27.27** | 30.60 | -3.33 | 43.3% | 10.8 | 49.3 | 50.0 | 27.9 | 15.1 | 16.7% |
| 6 | **Sony α1 II · 原厂 4.00（= α7R V 4.00 同源）** | **21.91** | 26.26 | -4.35 | 44.1% | 15.0 | 47.0 | 35.9 | 18.7 | 14.7 | 21.7% |

---

## 三、命令行使用（仅需 Python 3.11+ 标准库）

```bash
# 1. 校验仓库内全部冻结文件哈希（无需下载额外大文件）
python scripts/tools/forest_bird_flowbif_v5.py verify

# 2. 打印 FlowBIF-v5 STGU-125 分轨榜单与 80/20 静+飞综合总分表
python scripts/tools/forest_bird_flowbif_v5.py leaderboard

# 3. 校验下载的 FlowBIF-v5 GT 并复算 Nikon Z8 原厂 744 坐标基线
python scripts/tools/forest_bird_flowbif_v5.py verify --gt-dir /path/to/flowbif_v5_gt
python scripts/tools/forest_bird_flowbif_v5.py score \
  --gt-dir /path/to/flowbif_v5_gt \
  --predictions /path/to/z8_stock_frame24.jsonl \
  --static-v4 53.65 \
  --output result_stgu125.json

# 4. 运行全部 STGU-125 与视频基准契约单元测试
python -m unittest tests.test_video_af_stgu125 -v
```
