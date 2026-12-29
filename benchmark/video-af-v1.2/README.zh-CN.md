# Video-AF v1.2（Open 248）与 80/20 静+动综合总分基准

[English](README.md) | **简体中文**

**Video-AF v1.2** 在 **Open 248** 合成视频测试集（`248` 条视频 · `47,616` 帧 · `16` 类挑战场景 · 模型盲审 GT）上评估连续 24 fps 视频鸟类 AF 引导净效用、时序连续性、重捕延迟与无鸟克制能力，并与 [Benchmark 1500 v2-HQ](../1500-v2-hq/README.zh-CN.md) 按 **`80%` 静态 + `20%` 视频** 构成跨品牌综合总分。

[协议规范](SPEC.zh-CN.md) · [协议参数 JSON](protocol-v1.2.json) · [核心评分引擎](../../scripts/tools/video_af_v1_2.py) · [命令行工具](../../scripts/tools/forest_bird_video_af_v1_2.py) · [Video-AF v4.2 标注源码与复核台](../../src/brand_neutral_annotator/README.zh-CN.md) · [Open 248 榜单 JSON](open248-leaderboard-v1.2.json) · [80/20 综合总分 JSON](static-video-composite-80-20.json) · [校验锁与哈希](lock.json)

> **适用范围与诚实边界**：
> 1. **合成中大鸟域边界**：Open 248（`FlowBird-Expand-v3`，720p，8 秒 @ 24 fps）中 95.0% 目标帧鸟面积 `≥3%`、81.0% 鸟头对角线 `≥40 px`，与静态 Benchmark 1500 v2-HQ 的实拍远距小鸟/密集枝叶遮挡形成互补；**不得**等同于真实野外远距小鸟或真机 30/60 Hz 相位+镜头闭环实拍合焦成功率。
> 2. **严格分轨原则**：`Frame-24`（无状态逐帧检测）与 `Online-24`（因果在线跟踪/救援）属于不同时序接口构念。Video-AF v1.2 永久分轨呈现、严禁跨赛道混排冠军；80/20 静+动总表逐行显式标注视频赛道，并在下方提供严格分轨对照表。
> 3. **盲审溯源与私有留出集隔离**：Open 248 GT 结合多模型精标（`Qwen3-VL-32B` + `SAM 2.1` + `Molmo3-8B` + `38/248` 条人工终审）与程序化模型盲审（17 条脱焦恢复共 `1,454` 帧 `E→H unknown`、`97` 帧转头边界 `unknown`）。`Private` 留出集全程未读取、不公开发布。

![跨品牌 80/20 静+动综合总分](../../docs/figures/figure-static-video-composite-80-20.png)
![Video-AF v1.2 Open 248 严格分轨结果](../../docs/figures/figure-video-af-v1.2-split-tracks.png)

---

## 一、下载 Open 248 测试集（GitHub Release `video-af-v1.2-open248`）

轻量清单与结果（`open248-clips.jsonl`、`open248-events.jsonl`、`open248-audit-manifest.json`、`protocol-v1.2.json`、榜单 JSON 与 `lock.json`）直接随本 Git 仓库分发；完整 47,616 帧逐帧盲审标注（`frames.jsonl`，原始 26.95 MB）、全部 248 条 720p MP4 视频与逐帧 RGB 哈希、16 格总览拼图及可一键复算的 Nikon Z8 原厂 744 坐标基线通过 GitHub Release [`video-af-v1.2-open248`](https://github.com/aoyukkk/forest-bird-af/releases/tag/video-af-v1.2-open248) 分发：

| Release 压缩包 | 内容 | 用途 |
|---|---|---|
| [`video-af-v1.2-open248-gt.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/video-af-v1.2-open248-gt.zip) | `clips.jsonl`、`frames.jsonl`（47,616 帧）、`events.jsonl`、`audit_manifest.json`、`protocol_v1_2.json`、`blind_audit_evidence/` | 完整盲审真值与盲审视觉证据 |
| [`video-af-v1.2-open248-videos-part01-of02.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/video-af-v1.2-open248-videos-part01-of02.zip) | 第 1–124 条视频（`V*/V*.mp4` + `V*/V*.frames.json`） | 720p 24 fps 测试视频与逐帧 RGB 哈希（分卷 1/2） |
| [`video-af-v1.2-open248-videos-part02-of02.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/video-af-v1.2-open248-videos-part02-of02.zip) | 第 125–248 条视频（`V*/V*.mp4` + `V*/V*.frames.json`） | 720p 24 fps 测试视频与逐帧 RGB 哈希（分卷 2/2） |
| [`video-af-v1.2-open248-contact-sheets.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/video-af-v1.2-open248-contact-sheets.zip) | 248 张 `V*/sheet.jpg` 抽帧总览图 + `manifest.json` | 可选视觉速览与场景检查 |
| [`video-af-v1.2-open248-z8-stock-baseline.zip`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/video-af-v1.2-open248-z8-stock-baseline.zip) | `z8_stock_frame24.jsonl`（仅坐标预测，不含任何权重） | 一键复算验证 `VGU-Std 68.05` 基线 |
| [`SHA256SUMS.txt`](https://github.com/aoyukkk/forest-bird-af/releases/download/video-af-v1.2-open248/SHA256SUMS.txt) | 全部 Release 压缩包 SHA-256 校验值 | 完整性核对（与 [`lock.json`](lock.json) 同步） |

### Open 248 数据集盘点（16 类场景 · 248 条视频 · 47,616 帧）

- **状态分布**（`1280×720` 中心裁切 `1080×720` 后映射至 `384×256` 评分平面）：`E` = `33,238`，`H` = `3,959`，`B` = `1,526`，`N` = `8,893`。
- **逐实例眼部可见性**：`visible` = `35,368`，`hidden` = `5,352`，`unknown` = `1,553`（脱焦过渡段与转头边界帧）。
- **16 类场景**：枝叶遮挡（16）、穿越芦苇（14）、短时全遮（15）、潜水再现（16）、画面进出（18）、脱焦恢复（17）、转头露眼（14）、遮眼露头（14）、头身回退（16）、小鸟接近（14）、起飞跟随（16）、俯冲转向（15）、双鸟交叉（14）、近岸倒影（16）、动态空林（15，负样本）、动态空水（18，负样本）。

---

## 二、跨品牌 80/20 静+动综合总分

主公式（未四舍五入精确加权，展示时保留两位小数）：

$$S_{\text{total}}^{(80/20)} = 0.80 \times \mathrm{BM1500\_v2\_HQ}_{\text{v4}} + 0.20 \times \mathrm{Video\_AF\_v1.2}_{\text{VGU-Std}}$$

### 2.1 总览表（8 套代表性方案 · 逐行显式标注视频赛道）

| 序 | 方案 | 视频赛道 | **80/20 (Std)** | **80/20 (Prec)** | 静态 BM1500 (80%) | 视频 VGU-Std (20%) | 视频 Eye-VGU | 70/30 | 50/50 | 静态构成 (常规/困难/空景FP) | 视频空景扣分 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | **Nikon Z8 · FIELD1 单跑** | `Frame-24` | **79.55** | **79.26** | 80.94 (64.75) | 73.98 (14.80) | 77.51 | 78.85 | 77.46 | 96.1 / 74.8 / 12.0% | -2.70 |
| 2 | **Nikon Z8 · FIELD1+YCX (默认位)** | `Online-24` | **77.46** | **77.14** | 80.44 (64.35) | 65.55 (13.11) | 72.58 | 75.97 | 72.99 | 95.8 / 77.0 / 16.0% | -5.47 |
| 3 | **Nikon Z8 · 04.71.d9 (tell+24Hz)** | `Online-24` | **74.79** | **74.72** | 82.46 (65.97) | 44.08 (8.82) | 63.78 | 70.95 | 63.27 | 90.8 / 81.5 / 9.2% | -9.91 |
| 4 | **Sony α7R VI · 1.02** | `Frame-24` | **71.11** | **70.90** | 71.40 (57.12) | 69.96 (13.99) | 78.76 | 70.97 | 70.68 | 96.5 / 50.6 / 5.6% | -0.95 |
| 5 | **Panasonic S5 II · 3.74** | `Frame-24` | **71.04** | **70.89** | 71.80 (57.44) | 68.01 (13.60) | 75.47 | 70.66 | 69.91 | 95.4 / 58.2 / 10.8% | -5.07 |
| 6 | **Sony α1 II** | `Frame-24` | **69.51** | **69.21** | 70.18 (56.14) | 66.82 (13.36) | 74.19 | 69.17 | 68.50 | 93.8 / 51.3 / 6.0% | -0.96 |
| 7 | **Canon EOS R5 II · 1.3.2** | `Online-24` | **59.25** | **58.31** | 57.29 (45.83) | 67.09 (13.42) | 39.47 | 60.23 | 62.19 | 87.6 / 32.6 / 7.2% | -0.55 |
| 8 | **Nikon Z8 · 原厂 744** | `Frame-24` | **56.53** | **55.69** | 53.65 (42.92) | 68.05 (13.61) | 46.07 | 57.97 | 60.85 | 93.4 / 25.0 / 14.4% | -3.63 |

> `Sony α7R VI (71.11)` 与 `Panasonic S5 II (71.04)` 同属 `Frame-24` 且仅差 `0.07` 分（实质并列梯队）；跨 `Frame-24` 与 `Online-24` 包含不同时序接口假设，请结合下方分轨表一起解读。

### 2.2 严格分轨 80/20 对照表

**视频赛道 `Frame-24`（无状态逐帧 · 5 套方案）**

| 轨内序 | 方案 | **80/20 (Std)** | **80/20 (Prec)** | 静态 BM1500 | 视频 VGU-Std | 视频 Eye-VGU | 静态 Eye AP | 70/30 | 50/50 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Nikon Z8 · FIELD1 单跑** | **79.55** | **79.26** | 80.94 | 73.98 | 77.51 | 67.29 | 78.85 | 77.46 |
| 2 | **Sony α7R VI · 1.02** | **71.11** | **70.90** | 71.40 | 69.96 | 78.76 | 80.38 | 70.97 | 70.68 |
| 3 | **Panasonic S5 II · 3.74** | **71.04** | **70.89** | 71.80 | 68.01 | 75.47 | 73.91 | 70.66 | 69.91 |
| 4 | **Sony α1 II** | **69.51** | **69.21** | 70.18 | 66.82 | 74.19 | 76.06 | 69.17 | 68.50 |
| 5 | **Nikon Z8 · 原厂 744** | **56.53** | **55.69** | 53.65 | 68.05 | 46.07 | 41.13 | 57.97 | 60.85 |

**视频赛道 `Online-24`（因果在线跟踪 · 3 套主方案 + 2 套适配器消融）**

| 类型 | 方案 | **80/20 (Std)** | **80/20 (Prec)** | 静态 BM1500 | 视频 VGU-Std | 视频 Eye-VGU | 双鸟 Switch/s | 70/30 | 50/50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 消融对照 | **Nikon Z8 · FIELD1+YCX (旧 cf_rescue)** | **77.48** | **77.19** | 80.44 | 65.65 | 74.55 | 2.92 | 76.00 | 73.04 |
| 主方案 | **Nikon Z8 · FIELD1+YCX (默认位)** | **77.46** | **77.14** | 80.44 | 65.55 | 72.58 | 2.95 | 75.97 | 72.99 |
| 主方案 | **Nikon Z8 · 04.71.d9 (tell+24Hz)** | **74.79** | **74.72** | 82.46 | 44.08 | 63.78 | 0.30 | 70.95 | 63.27 |
| 消融对照 | **Nikon Z8 · 04.71.d9 (tell 原生30Hz)** | **74.16** | **74.10** | 82.46 | 40.94 | 60.09 | 0.30 | 70.01 | 61.70 |
| 主方案 | **Canon EOS R5 II · 1.3.2** | **59.25** | **58.31** | 57.29 | 67.09 | 39.47 | 0.79 | 60.23 | 62.19 |

---

## 三、Video-AF v1.2 Open 248 分轨详细成绩

### 3.1 赛道一：`Frame-24`（无状态逐帧检测）

| 轨内序 | 方案 | **VGU-Std** | **VGU-Prec** | **Eye-VGU** | Spat-Cand | `G_vis` | −空景 | −出画 | −入水 | −全遮 | 空景 FAR (零误报) | 双鸟 Switch/s | 抖动 P95 (px) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Nikon Z8 · FIELD1 单跑** | **73.98** | **72.54** | **77.51** | 75.18 | 77.08 | -2.70 | -0.05 | -0.31 | -0.04 | 25.0% (3/33) | 3.81 | 2.80 |
| 2 | **Sony α7R VI · 1.02** | **69.96** | **68.86** | **78.76** | 71.52 | 70.93 | -0.95 | -0.01 | -0.01 | -0.00 | 8.6% (13/33) | 4.38 | 4.21 |
| 3 | **Nikon Z8 · 原厂 744** | **68.05** | **63.83** | **46.07** | 62.96 | 71.95 | -3.63 | -0.08 | -0.09 | -0.11 | 31.9% (6/33) | 4.16 | 2.05 |
| 4 | **Panasonic S5 II · 3.74** | **68.01** | **67.27** | **75.47** | 70.60 | 73.32 | -5.07 | -0.00 | -0.14 | -0.10 | 37.8% (4/33) | 2.33 | 1.52 |
| 5 | **Sony α1 II** | **66.82** | **65.32** | **74.19** | 67.60 | 67.80 | -0.96 | -0.01 | -0.01 | -0.00 | 8.6% (14/33) | 4.11 | 3.96 |

### 3.2 赛道二：`Online-24`（因果在线跟踪 · 含受控适配器消融）

| 方案 | **VGU-Std** | **VGU-Prec** | **Eye-VGU** | Spat-Cand | `G_vis` | −空景 | −出画 | −入水 | −全遮 | 空景 FAR (零误报) | 双鸟 Switch/s | 抖动 P95 (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Canon EOS R5 II · 1.3.2** | **67.09** | **62.38** | **39.47** | 60.62 | 67.67 | -0.55 | -0.01 | -0.01 | -0.01 | 5.4% (16/33) | 0.79 | 2.47 |
| **Nikon Z8 · FIELD1+YCX (旧 cf_rescue)** | **65.65** | **64.20** | **74.55** | 68.32 | 73.46 | -5.59 | -1.04 | -1.01 | -0.18 | 52.5% (1/33) | 2.92 | 3.07 |
| **Nikon Z8 · FIELD1+YCX (默认位)** | **65.55** | **63.92** | **72.58** | 67.79 | 73.20 | -5.47 | -1.04 | -0.98 | -0.17 | 51.3% (2/33) | 2.95 | 3.05 |
| **Nikon Z8 · 04.71.d9 (tell+24Hz换算)** | **44.08** | **43.75** | **63.78** | 53.97 | 56.61 | -9.91 | -0.91 | -1.22 | -0.50 | 80.6% (0/33) | 0.30 | 2.23 |
| **Nikon Z8 · 04.71.d9 (旧复放)** | **42.17** | **41.87** | **60.00** | 52.85 | 53.54 | -8.57 | -0.82 | -1.32 | -0.67 | 68.3% (3/33) | 0.30 | 2.15 |
| **Nikon Z8 · 04.71.d9 (完整 tell 30Hz)** | **40.94** | **40.64** | **60.09** | 51.61 | 53.43 | -9.81 | -0.92 | -1.22 | -0.54 | 79.8% (0/33) | 0.30 | 2.15 |

全部 16 场景明细、`3×3×3` 效用敏感性、尺度分层、双口径事件恢复（`R_onset`/`R_confirm`）及 10,000 次同轨配对 Bootstrap 置信区间均归档于 [`open248-leaderboard-v1.2.json`](open248-leaderboard-v1.2.json)。

---

## 四、命令行使用（仅需 Python 3.11+ 标准库）

```bash
# 1. 校验仓库内全部冻结文件哈希（无需下载额外大文件）
python scripts/tools/forest_bird_video_af_v1_2.py verify

# 2. 打印 Video-AF v1.2 分轨榜单与 80/20 静+动综合总分表
python scripts/tools/forest_bird_video_af_v1_2.py leaderboard

# 3. 校验下载的 Open 248 GT 并评测任意预测 JSONL
python scripts/tools/forest_bird_video_af_v1_2.py verify --gt-dir /path/to/open248_gt
python scripts/tools/forest_bird_video_af_v1_2.py score \
  --gt-dir /path/to/open248_gt \
  --predictions /path/to/z8_stock_frame24.jsonl \
  --static-v4 53.65 \
  --output result_v12.json

# 4. 运行全部 18 项防刷分与契约单元测试
python -m unittest tests.test_video_af_v1_2 -v
```

### 预测 JSONL 格式（每帧 1 行，Open 248 共 47,616 行）

```json
{
  "clip_id": "V001",
  "frame_index": 0,
  "pts_us": 0,
  "selected": {"kind": "eye", "point_xy": [226.0, 84.0], "score": 0.983, "action": "guide"},
  "candidates": [
    {"kind": "bird", "point_xy": [184.0, 127.0], "score": 1.0},
    {"kind": "head", "point_xy": [220.0, 79.0], "score": 1.0},
    {"kind": "eye", "point_xy": [226.0, 84.0], "score": 0.983}
  ]
}
```

输出 `"selected": null` 表示诚实弃权（`u_i = 0.0`）。坐标统一定义在 `384×256` 评分平面上（由 `1280×720` 视频中心裁切 `1080×720`，`crop_xyxy_source = [100, 0, 1180, 720]`，再缩放至 `384×256` 得到）。
