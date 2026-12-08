# 林鸟 Benchmark 1000

[English](README.md) | **简体中文**

**状态：标注完成，队列与输入已冻结（2026-12-09）。** 两组各 500 张，全部绑定 384×256 RGB 输入。

| 子集 | 组成 | 怎样获取 |
|---|---|---|
| [Benchmark 500 难例](../500/README.zh-CN.md) | 原有公开 500 张，保留第一轮人工确认标注、历史划分及下载入口 | [原有公开输入 ZIP](https://github.com/aoyukkk/forest-bird-af/releases/download/benchmark-500-v1/forest-bird-benchmark-500-v1-inputs.zip) |
| Benchmark 500 常规 | 154 张本地照片 + 346 张 NABirds，优先单鸟，经人工纠错与复核；18 张多鸟备用未入组 | [输入哈希与来源](ordinary-manifest.jsonl)、[人工确认标注](ordinary-labels.jsonl)、[原厂候选](ordinary-firmware.jsonl)；本仓库不分发这组像素 |

常规组原片及派生输入未获再分发许可，不出现在 Git 或 Release。NABirds 按[原始研究条款](https://dl.allaboutbirds.org/nabirds)取得，清单提供公开数据集 ID；自行取得图片不保证与冻结版本逐字节相同，评分前需通过哈希核验。具有授权的完整本地输入可用于新模型评分；仅用公开文件可复算已提供的原厂成绩。

## 原厂分组基线

Nikon Z8 C3.11 resource744 的离线复放。用 [难例组的宽松框口径](../500/README.zh-CN.md#新主口径鸟框和头框允许大小偏差)：IoU ≥ 0.50，或 IoU ≥ 0.30 且预测中心落在参考框内，眼点距离 ≤ 4 px。

| 子集 | 鸟框 F1 | 头框 F1 | 眼点 F1 | 三部位宏 F1 | 最终落点有几何支持 |
|---|---:|---:|---:|---:|---:|
| 难例 500 | 53.11% | 56.20% | 38.76% | **49.36%** | 233/498（46.79%） |
| 常规 500 | 97.84% | 92.32% | 81.50% | **90.55%** | 494/500（98.80%） |
| 合计 1000（汇总计数后重算） | 77.50% | 78.31% | 71.34% | **75.71%** | 727/998（72.85%） |

[机器可读基线](firmware-box-tolerant-v1.json)也保留严格 IoU 口径。合计 F1 不是两组 F1 的平均值。常规组没有明确无鸟图，也没有冻结拍摄事件组，因此不估计常规组无鸟误锁率，不报告常规及合计的组等权支持率。两组均没有树枝表面真值，不能从几何支持推断枝条误锁或相机实际合焦。

## 给新模型打分

命令从仓库根目录运行。模型应读取冻结 PNG，把候选映回 384×256，按 [JSONL 接口](../v1/README.zh-CN.md#jsonl-接口)一图一行导出；无候选也写空列表。两组用相同的固定选点阈值：眼 0.60、头 0.50、身 0.40；不要在这 1000 张上反向调参再当测试成绩。

```bash
# 只复算原厂基线，无需下载图像
python scripts/tools/forest_bird_benchmark_1000.py score

# 有合法完整输入时：input-png/ 位于 --inputs 目录下
python scripts/tools/forest_bird_benchmark_1000.py verify-inputs --inputs ../fb1000
python scripts/tools/forest_bird_benchmark_1000.py score --inputs ../fb1000 --predictions ../model.jsonl --output ../comparison-1000.json

# 仅用公开难例，不需要常规图
python scripts/tools/forest_bird_benchmark_1000.py score --subset hard --inputs ../fb500 --predictions ../hard-model.jsonl
```

`manifest` 生成同一子集的图号与哈希；`export-firmware` 导出原厂候选；`--subset ordinary` 单独评常规组。报告首先看分组，再看合计。

## 使用限制

- 标注由原厂候选辅助，不是独立盲标。眼框保留人工确认的原有几何，评分用框中心；真正的眼点保留为点，不补造框。缺标部位不作无鸟负例。
- 常规组按用户确认的最终修订原样冻结。[锁文件](lock.json)列出少量已知未补标部位（两张次要鸟体、一张眼点）。常规不代表所有照片都清晰无遮挡。
- 常规组 NABirds 中 306 张与历史 YOLO 部位实验训练划分重合，39 张与其验证划分重合（按来源 ID）；原难例也包含历史训练和验证图。模型需披露自己使用过的图，不能把完整 1000 张称为独立盲测。
- 不含原始照片、私人路径、标注者身份、厂商模型、固件或权重。仓库许可不覆盖源照片。
