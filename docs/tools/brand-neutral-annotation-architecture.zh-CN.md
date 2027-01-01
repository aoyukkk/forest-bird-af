# 品牌中立多模型标注架构说明（静态图 + Video-AF v4.2）

[English](brand-neutral-annotation-architecture.md) | **简体中文**

本文完整介绍用于构建 [Benchmark 1500 v2-HQ](../../benchmark/1500-v2-hq/README.zh-CN.md) 与 [FlowBIF-v5（Open 40 · STGU-125）](../../benchmark/flowbif-v5/README.zh-CN.md) 的**品牌中立多模型自动精标与视觉核验架构**——全流程仅使用开源基座模型与几何/时序守卫，**零相机厂商权重参与**。

源码目录：[`src/brand_neutral_annotator/`](../../src/brand_neutral_annotator/README.zh-CN.md) · 可选 GPU 依赖清单：[`requirements-brand-neutral-annotator.txt`](../../requirements-brand-neutral-annotator.txt)。

---

## 一、为什么采用品牌中立多模型标注架构？

1. **彻底消除相机厂商主场偏差**：早期借用单一相机原厂建议框辅助复核会产生隐性的框紧度偏向（例如原厂偏内收躯干框在常规 `Bird AP@50` 下反而压制全鸟轮廓模型）。完全脱离厂商模型、以 **`SAM 2.1` 像素级全鸟掩码 + 跨家族开源多模态大模型**重建真值，才能保证跨品牌评测的公平性。
2. **攻克野外林鸟与水鸟难例**：长焦生态实拍常同时出现极小远鸟（在 `384×256` 评分平面仅 `15–40 px`）、光学脱焦、飞鸟动态模糊、枝叶/芦苇遮挡（`遮头露身`、`遮眼露头`）、逆光剪影以及大量自然诱饵（卷曲枯叶、橡树虫瘿、松果、树节、浮木）。单次检测器极易漏检极小鸟、在糊头/遮挡头上幻觉画眼，或让头框吞并胸背。
3. **跨家族共识 + 三联放大核验**：组合三个独立模型家族（`Qwen3-VL` + `SAM 2.1` + `Molmo3-8B`）自动暴露分歧，并渲染高分辨率三联复核大图，让人工复核员或独立多模态评审模型逐张精确把关。

---

## 二、开源基座模型栈与显存分档

| 角色 | 开源模型 | 核心职责 | 显存 / 精度策略 |
|---|---|---|---|
| **检测与上下文精修** | `Qwen/Qwen3-VL-32B-Instruct` 或 `Qwen/Qwen3-VL-8B-Instruct` | 全图检测（`1536px`）、盲扫 `2×2` 分块召回（`1024px`）、`1.65×` 防诱饵与头框/遮头精修、`384×384` 纯瞳孔定位 | `≥70 GB`：32B BF16 · `36–70 GB`：32B NF4（追求吞吐可切 8B BF16）· `20–36 GB`（L4/G4）：8B BF16（`full_bs=2, tile_bs=4, crop_bs=8`）· `<20 GB`：8B NF4 |
| **像素级鸟身/鸟头掩码** | `facebook/sam2.1-hiera-large` | 静态图 `384×256` 位压缩像素掩码与轮廓多边形；视频多源双向鸟身分割与 ROI 鸟头跟踪 | BF16（`CC ≥ 8.0`）/ FP16 |
| **独立眼点交叉核验** | `allenai/Molmo3-8B` | 原生注意力亚像素指点，在完全相同的 `384×384` 头部放大图上独立核验鸟眼 | `≥19 GB` 显存（需 `transformers ≥ 5.26.0`）；低显存设备自动优雅跳过 |
| **连续视频点追踪器** | `facebookresearch/co-tracker`（`CoTracker3`） | 24 fps 连续视频头部/眼点双向追踪，以及 Studio v2 中的 2 秒本地 GPU 区间重追 | 用于 Video-AF v4.2（`video/v4/point_tracker.py`、`studio_ops.py`） |

---

## 三、静态图三模型与三联复核架构（`src/brand_neutral_annotator/still/`）

```mermaid
flowchart LR
    IMG["高分辨率原图（EXIF 扶正）"] --> S1A["阶段 1A：Qwen3-VL 全图检测 (1536px)"]
    S1A -->|"检出 0 只鸟（类别盲扫）"| TILE["阶段 1A-Tile：2x2 重叠分块扫描 (58% -> 1024px)"]
    S1A -->|"候选 >= 1"| S1B["阶段 1B：1.65x 全鸟上下文裁剪\n防诱饵判定 + 紧凑鸟框 + head_visible + 紧凑头框"]
    TILE --> S1B
    S1B -->|"is_real_bird = false"| REJ["记录为被拒自然诱饵"]
    S1B -->|"head_visible = true"| S1C["阶段 1C：384x384 头部特写\nQwen3-VL 无遮挡瞳孔精定"]
    S1B --> S2["阶段 2：SAM 2.1 Hiera Large\n防溢出 384x256 像素掩码与轮廓"]
    S1B -->|"head_visible = true"| S3["阶段 3：Molmo3-8B\n独立 384x384 亚像素眼点指认"]
    S1C --> FUSE["audit_sheets.py\n生成三联高清复核图（全图 | 无标注放大 | 叠框放大）"]
    S2 --> FUSE
    S3 --> FUSE
    FUSE --> AUD["SVG 人工复核台 (review_server.py)\n或独立多模态大模型逐张视觉核验"]
    AUD --> VER["verdicts.py\n严格几何不变量校验 + 终版 GT 与前后对比 QC"]
```

### 静态图关键设计与防错护栏

1. **盲扫 `2×2` 重叠分块召回（`Stage 1A-Tile`）**：对全图 `1536px` 检出 `0` 只鸟的任意图片（严格不读取图片类别/正负标签），自动切出 4 块 `58% × 58%` 重叠象限并缩放到 `1024px` 二次扫描。既能捞回 `20–30 px` 的极小虚焦林鸟，又因所有分块候选仍须通过阶段 1B 的 `1.65×` 防诱饵审查，可在空景诱饵图上维持近零误报。
2. **`1.65×` 全鸟上下文精修（`Stage 1B`）**：
   - **反诱饵审查**：显式排除卷曲枯叶、虫瘿、松果、苔藓树节、石头、浮木、水面反光与倒影。
   - **防头框吞胸守卫**：在全鸟上下文内同时精修鸟框与头框，避免贴边裁剪导致的头框吞胸/吞背；若精修头框面积超过鸟框 `62%` 则自动回退到阶段 1A 的紧凑头框。
   - **显式遮头开关（`head_visible=false`）**：当树叶、树干或芦苇完全遮住鸟头时允许直接输出 `head_box = null`（`eye_occluded_by="head_hidden"`），拒绝在树叶或胸背上硬画假头框。
3. **独立眼部放大 + 跨家族交叉核验（`Stage 1C` + `Stage 3`）**：
   - `Qwen3-VL` 与 `Molmo3-8B` 独立查看同一张 `384×384` 头部特写。
   - **严禁猜眼原则**：脱焦糊头、动态模糊、逆光死黑、背头或被枝叶/芦苇挡眼时一律置为 `eye_visible=false` 并标注具体遮挡原因。
   - 两模型间的一切分歧（`Q=0/M=1`、`Q=1/M=0`、眼位偏移 `>3.5 px`、Molmo 报出双点）都会在 `provisional_diag.json` 与三联图标题栏自动标亮。
4. **三联高清复核图与几何不变量校验（`audit_sheets.py` + `verdicts.py`）**：
   - 每张图并排呈现 `1. FULL 3:2`（全图定位框与被拒诱饵框）、`2. RAW ZOOM`（零叠加原图放大，作为唯一视觉真值依据）与 `3. ANNOTATED ZOOM`（SAM 掩码 + 绿框 Qwen + 浅绿虚线 SAM + 青框鸟头 + 黄圈 Qwen 眼 + 洋红叉 Molmo 眼）。
   - 审核裁决支持 `bird_choice`（`qwen` / `sam2` / `union` / 自定义坐标）、`head_choice`（`keep` / `none` / 自定义坐标）与 `eye_choice`（`qwen` / `molmo` / `avg` / `none` / 自定义坐标）。
   - `verdicts.py` 自动强制校验 `[0, 384] × [0, 256]` 坐标界限、头框在鸟框内、眼点在头框内与头身比异常告警，并输出前后对比放大 QC 图。

---

## 四、Video-AF v4.2 连续视频精标架构（`src/brand_neutral_annotator/video/`）

24 fps 连续视频面临静态逐帧标注无法解决的时序难题：潜水瞬间头框漂移到尾巴、鸟飞出画面后头框残留在边缘、双鸟交叉时身份互换，以及快速转头时眼部状态闪烁。

```mermaid
flowchart TD
    VID["720p 24fps 视频（192 帧，中心 3:2 裁切 -> 384x256）"] --> VS1["阶段 1：stage1_keyframes.py\nQwen3-VL 关键帧检测 + Molmo3-8B 眼检 + 初始 SAM 2.1"]
    VS1 --> PA1["Phase A1：v4/body_sam.py\n多源双向 SAM 2.1 Large 鸟身分割\n+ CIELAB 色差 / 静态假目标 / 接缝一致过滤"]
    PA1 --> PA2["Phase A2：v4/observation_audit.py\n逐轨锚点审计与出画/潜水/交叉风险触发"]
    PA2 --> PB["Phase B：v4/head_sam.py + v4/point_tracker.py\nROI SAM 2.1 鸟头追踪 + CoTracker3 双向点追踪\n+ 匈牙利实例匹配"]
    PB --> PC["Phase C：v4/local_recheck.py\n局部疑难帧多尺度/水平翻转 TTA 复检"]
    PC --> PD["Phase D：v4/fusion.py\n时序状态融合 (E / H / B / N)\n潜水出画头抑制 + 双鸟交叉仲裁 + P0 契约校验"]
    PD --> STU["Video-AF Studio v2 (studio_server.py + v4/studio_ops.py)\nShift+B/R/X/P/I 原子区间修正 + 本地 GPU 2 秒局部重追"]
```

### Video-AF v4.2 核心模块说明

- **`video/stage1_keyframes.py`**：使用 `Qwen3-VL`（全图 + 头部特写）与 `Molmo3-8B` 对关键帧密集采样，建立多锚点初始观测。
- **`video/v4/body_sam.py`**：多源双向 `SAM 2.1 Hiera Large` 鸟身掩码传播，严格分离原始缓存与清洗缓存，内置接缝重叠共识、CIELAB 背景色差剔除、静态假目标过滤与边缘裁切判定。
- **`video/v4/head_sam.py` 与 `video/v4/point_tracker.py`**：在鸟身锚定的 `384×384` ROI 内运行 `SAM 2.1` 鸟头追踪，并用 `CoTracker3` 对头内与眼部特征点做双向追踪，根治入水、俯冲与大角度转向时的头框锁尾漂移。
- **`video/v4/local_recheck.py`**：仅对高风险边界帧（进出画面、入水再现、眼部重现、低置信跃变）触发局部多尺度与水平翻转 `TTA` 复检，兼顾精度与算力开销。
- **`video/v4/fusion.py`**：将审计锚点、清洗鸟身掩码、ROI 鸟头、追踪眼点与局部复检结果融合为时序自洽的 `E / H / B / N` 逐帧真值，并执行 P0 契约校验。
- **`video/studio_server.py` 与 `video/v4/studio_ops.py`**：**Video-AF Studio v2** 浏览器工作台，支持多版本草稿实时切换对比、3/6/12/24 fps 慢放、异常帧跳转，以及 4 项视频级原子区间修正工具（`Shift+B` 批量无头区间、`Shift+R` 单帧定头 + 本地 GPU CoTracker3 区间重追、`Shift+X`/`Shift+P` 批量藏眼或单/双眼双向重追、`Shift+I` 双鸟交叉身份修复）和一键区间撤销/重做。

---

## 五、离线单元测试

静态裁决融合、几何不变量守卫、JSON 解析、BM1000 Anchors 导出与 Video-AF v4 几何辅助函数的纯标准库单元测试位于 [`tests/test_brand_neutral_annotator.py`](../../tests/test_brand_neutral_annotator.py)：

```bash
python -m unittest tests.test_brand_neutral_annotator -v
```
