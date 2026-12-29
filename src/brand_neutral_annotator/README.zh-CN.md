# brand_neutral_annotator（品牌中立多模型标注架构）

[English](README.md) | **简体中文**

本包完整开源了用于构建 `Forest Bird Benchmark 1500 v2-HQ` 与 `Video-AF v1.2（Open 248）` 的**品牌中立多模型标注架构、完整 Prompt 与交互式复核台**，全程**零相机厂商权重参与、零厂商画框先验**。

完整方法论、模型选型、显存分档与 Mermaid 架构图见 [品牌中立多模型标注架构说明](../../docs/tools/brand-neutral-annotation-architecture.zh-CN.md)。

## 模块组成

| 模块 | 作用 |
|---|---|
| `still/pipeline.py` | 静态图三模型自动精标管线：`Qwen3-VL-32B/8B`（`1536px` 全图检测 + 0 检出时盲扫 `2×2` 分块召回 + `1.65×` 全鸟上下文防诱饵/遮头精修 + `384×384` 纯瞳孔放大）+ `SAM 2.1 Hiera Large` 像素级鸟身掩码 + `Molmo3-8B` 独立原生注意力眼点交叉核验 |
| `still/audit_sheets.py` | 融合三阶段结果生成 `provisional_draft.jsonl` 与分歧诊断 `provisional_diag.json`，并渲染高清三联审核卡片与 5 图拼页大图（`全图定位 \| 无标注原图放大 \| 三模型叠框放大`） |
| `still/verdicts.py` | 纯 Python 标准库裁决融合与严格几何不变量校验器（`头在鸟内`、`眼在头内`、头身比守卫），支持渲染前后对比 QC 图并导出 BM1000 兼容 Anchors JSON |
| `still/review_server.py` | 静态图 SVG 交互式复核台（SAM 掩码开关、Qwen/Molmo 眼点参考、矢量拖拽微调、撤销重做、原子保存） |
| `video/stage1_keyframes.py` | 视频 Stage 1 关键帧标注管线（`Qwen3-VL` 关键帧检测与头部放大 + `Molmo3-8B` 眼检 + 初始 `SAM 2.1` 跟踪） |
| `video/v4/` | Video-AF v4.2 时序防漂移精标引擎：多源双向 `SAM 2.1 Large` 鸟身分割（`body_sam.py`）、ROI `SAM 2.1` 鸟头跟踪（`head_sam.py`）、`CoTracker3` 双向点追踪（`point_tracker.py`）、局部 VLM TTA 复检（`local_recheck.py`）、观测审计（`observation_audit.py`）、时序状态融合（`fusion.py`）、原子级区间重追接口（`studio_ops.py`）与端到端运行器（`run_v4.py`） |
| `video/studio_server.py` | **Video-AF Studio v2** 视频交互复核台：多版本草稿实时切换、3/6/12/24 fps 慢放、异常帧跳转，以及 `Shift+B/R/X/P/I` 视频级原子区间修正（支持本地 GPU CoTracker3 2 秒局部重追） |

## 安装依赖

核心裁决融合与几何校验仅需 Python 3.11+ 标准库。运行 GPU 多模型推理与交互式复核台请安装：

```bash
pip install -r requirements-brand-neutral-annotator.txt
```

## 快速上手

### 1. 静态图（任意图片目录）

```bash
# 阶段 1（Qwen3-VL）+ 阶段 2（SAM 2.1 Large）+ 阶段 3（Molmo3-8B）
PYTHONPATH=src python -m brand_neutral_annotator.still.pipeline \
  --img-dir /path/to/images \
  --out-dir /path/to/still_work/results

# 渲染三联高清复核大图（全图 | 原图放大 | 三模型叠框放大）
PYTHONPATH=src python -m brand_neutral_annotator.still.audit_sheets \
  --img-dir /path/to/images \
  --results-dir /path/to/still_work/results \
  --out-dir /path/to/still_work

# 应用人工或多模态大模型逐张裁决，校验几何并导出终版 GT 与前后对比图
PYTHONPATH=src python -m brand_neutral_annotator.still.verdicts \
  --draft /path/to/still_work/provisional_draft.jsonl \
  --verdicts /path/to/still_work/verdicts.jsonl \
  --out-dir /path/to/still_work/final_gt \
  --img-dir /path/to/images --render-qc

# 可选：启动静态图 SVG 浏览器复核台
PYTHONPATH=src python -m brand_neutral_annotator.still.review_server \
  --work-dir /path/to/still_work --port 8766
```

### 2. 连续视频（Video-AF v4.2 + Studio v2）

```bash
# 阶段 1 关键帧检测与初始跟踪
PYTHONPATH=src python -m brand_neutral_annotator.video.stage1_keyframes --help

# 阶段 2 Video-AF v4.2 时序防漂移融合（可通过 VAF_DIR / VAF_OPEN_ROOT 指定工作目录）
PYTHONPATH=src python -m brand_neutral_annotator.video.v4.run_v4 --help

# 启动 Video-AF Studio v2 视频复核台
PYTHONPATH=src python -m brand_neutral_annotator.video.studio_server \
  --vaf-dir /path/to/video_af_work \
  --videos-root /path/to/videos \
  --port 8767
```

## 开源边界

本模块仅包含**纯代码、Prompt 与数据格式校验工具**，不包含任何私有留出集数据、相机厂商固件/权重，也不包含个人路径或代理配置。
