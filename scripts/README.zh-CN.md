# 脚本

[English](README.md) | **简体中文**

按任务分组。所有脚本只依赖标准库或已在 `docs/training/README.zh-CN.md` 说明的环境；
涉及原厂模型包与 CUDA 的脚本需要自备，仓库不含厂商资产。

## pipeline/ — 从原片到预标注

| 脚本 | 作用 |
|---|---|
| `prepare_community_release.py` | 稳定编号登记与来源映射 |
| `extract_verified_rar.py` / `extract_verified_zip.py` | 解压并逐文件校验哈希，完成后删除压缩包 |
| `sanitize_jpeg.py` | 去除 JPEG 元数据段，保留压缩采样、色彩与方向 |
| `finalize_community_release.py` | 图片完整性校验、NEF 审核图、公开副本打包 |
| `nef_review.py` | 校验 TIFF 压缩图像数据并提取机内 JPEG |
| `z8_input.py` / `package_z8_inputs.py` | 生成固定 384×256 模拟输入 |
| `prelabel_community.py` | Z8 原厂后处理推理 |
| `validate_e7_backend.py` / `validate_e7_batch.py` | 模型身份、CPU/GPU 一致性、批量配置校验 |
| `package_prelabels.py` / `build_review_page.py` | 打包候选与复核页面 |

## annotator/ — 本地标注服务

| 脚本 | 作用 |
|---|---|
| `annotator.py` | 初始化工作区、导入冻结输入 |
| `launch_annotator.py` | 启动本地服务（默认 127.0.0.1:8765） |
| `remote_annotator.py` / `share_annotator.py` | 远程协作访问 |
| `dedupe_annotator.py` | 去重扫描与队列折叠 |
| `verify_annotator_workspace.py` | 工作区结构与哈希校验 |

## training/ — 原生检测头与 YOLO26 部位模型

`prepare_z8_training.py`、`train_z8_heads.py`、`evaluate_z8_training.py`、
`probe_z8_finetune.py`、`probe_z8_multibird.py`、`benchmark_z8_candidate.py`，
配套 `z8_probe_labels.py`、`z8_trainable_heads.py`、`z8_training_targets.py`、`e7_backend.py`。

独立的 YOLO26 部位脚本（`prepare_public_community.py`、`prepare_bird_parts.py`、
`import_nabirds_parts.py`、`prepare_yolo26_weights.py`、`bird_parts_model.py`、
`train_bird_parts.py`、`evaluate_bird_parts.py`、`predict_bird_parts.py`）支持鸟/头框和眼点，训练无需厂商权重。

## publish/ — 生产库到公开文件

| 脚本 | 输出 |
|---|---|
| `export_confirmed_labels.py` | 全部人工确认标注（JSONL/CSV/COCO/YOLO） |
| `export_z8_labels.py` | 694 条逐图记录 |
| `export_split_manifest.py` | 冻结训练/验证/测试划分 |
| `export_dedupe_queue.py` | 去重队列清单 |
| `export_best_images.py` | 复核优先顺序清单 |
| `export_label_formats.py` | 单条记录的 COCO/YOLO 转换 |

## tools/ — 基准评分、校验与诊断

| 脚本 | 作用 |
|---|---|
| [`forest_bird_flowbif_v5.py`](../benchmark/flowbif-v5/README.zh-CN.md) | FlowBIF-v5（Open 40 · STGU-125）校验、评分、分轨榜单与 80/20 静+飞综合总分命令行工具 |
| `video_af_stgu125.py` | 纯标准库 Video-AF v1.3（`STGU-125`）标签无关连续 125 ms 时空效用核心评分引擎 |
| `video_af_v1_2.py` | 纯标准库视频几何、输入校验与 v1.2 辅助诊断库（`VGU-Std`、`Eye-VGU`、连续性与运动补偿抖动） |
| [`forest_bird_benchmark_1500_v2_hq.py`](../benchmark/1500-v2-hq/README.zh-CN.md) | 品牌中立 Benchmark 1500 v2-HQ 校验、双协议评分（`composite-af-v4` + `hierarchical-af-ap-v1`）与 8 组复算 |
| `hierarchical_af_ap_v1.py` | 纯标准库零超参三级层级相机 AF AP（`Eye AP / Head+ AP / Mask Bird+ AP`）与 RLE 掩码编解码 |
| [`forest_bird_benchmark_1500.py`](../benchmark/1500/README.zh-CN.md) | 综合评分、空景误报、鸟眼 AP 与 8 组离线榜单复算 |
| `forest_bird_benchmark_1000.py` | Benchmark 1000 评分（`composite-af-v3`、`eye-ap-v1`、`box-tolerant-v1`） |
| `forest_bird_benchmark.py` | Benchmark 500 及历史 v1 划分评分（支持 `eye-ap-v1` / `detection-ap-v1`） |
| `verify_repo.py` | 扫描仓库是否误入厂商资产或照片 |
| `verify_annotations.py` | 校验标签、划分、队列、确认导出与敏感字段 |
| `verify_links.py` | 检查 Markdown 相对文件目标和移动后的文档链接 |
| `verify_review_page.mjs` | 复核页静态检查 |
| `compare_saved_decoders.py` | 两套解码器输出对比 |
