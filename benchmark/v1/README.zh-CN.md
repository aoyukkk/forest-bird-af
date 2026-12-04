# 林鸟 Benchmark v1

[English](README.md) | **简体中文**

本页记录历史严格口径。要复现本页分数，请在 `score` 命令加上 `--metric-protocol strict-v1`；当前默认口径见 [Benchmark 500](../500/README.zh-CN.md)。

用同一批冻结的 **384×256 RGB 输入**，对比新模型与 **Nikon Z8 C3.11 原厂 resource744**。参考标注取自 2026-10-25 的第一轮人工纠错快照，保留当时的框和眼点。评测脚本只需 Python 3.11+，复现原厂分数无需 GPU、图片或厂商模型。

## 数据与划分

694 张已登记照片中，547 张在第一轮明确确认；其中 12 张为已折叠重复图，余下 **535 张**进入既有划分。草稿、待裁决和折叠图均不计分。之后新增的点位复核不作此基准真值。所有源文件哈希见 [lock.json](lock.json)。

| 划分 | 图片 | 关联组 | 人工确认无鸟 | 用途 |
|---|---:|---:|---:|---|
| train | 375 | 56 | 1 | 训练，原厂成绩仅供诊断 |
| val | 80 | 6 | 1 | 选权重、阈值和后处理 |
| test | 80 | 5 | 0 | 权重和规则锁定后的历史测试对比 |

首轮标注时可见原厂候选，有确认偏差风险。这是公开、重复使用过的历史划分；不是独立盲测。关联组用于减少重复帧的影响，不等于已证实独立的拍摄事件。测试有 **58/80** 张来自同一组；请同时报告总体、组等权指标和各组结果。已知训练组 `fb_0496`（21 张）与验证组 `fb_0377` 疑似有关联；用社区图训练时建议排除该训练组并披露。评测不因此改动原划分。

## 原厂基线

| 历史测试指标 | 原厂 |
|---|---:|
| 鸟框 F1，IoU ≥ 0.50 | 47.33%（TP/FP/FN：31/17/52） |
| 头框 F1，IoU ≥ 0.50 | 54.72%（29/18/30） |
| 眼点 F1，距离 ≤ 4 px | 29.63%（4/1/18） |
| 三部位严格宏 F1 | **43.89%** |
| 几何支持，按帧 | **31/80（38.75%）** |
| 几何支持，组等权 | 28.62% |
| 最终选眼命中，距离 ≤ 4 px | 4/22 有眼标注帧（18.18%） |
| 确认无鸟帧的误选率 | N/A（分母 0） |

[测试 JSON](firmware-test.json) · [验证 JSON](firmware-val.json) · [训练诊断 JSON](firmware-train.json) · [基线来源与交叉核验](firmware-provenance.json)。

原厂分数用五批冻结预测计算。它们来自与固件逐字节相同的模型体和本地执行的原 IPU 后处理。原厂数值类槽按 `0/4→bird、1→head、2/3→eye` 合并；辅助槽 5 忽略。**这是原厂检测网络及其候选输出的离线分数。** 机身实际 ISP 输入、调焦控制和镜头合焦率不在本基准中。

## 怎么给新模型打分

在仓库根目录执行。以下以 `test` 为例，调试或定阈值请先用 `--split val`：

1. 获取清单：`python scripts/tools/forest_bird_benchmark.py manifest --split test --output test-inputs.json`。它含每张图的 ID、文件名、输入哈希、组别，以及所需 ZIP 的 URL 和哈希。
2. 下载 [第一批输入 ZIP](https://github.com/aoyukkk/forest-bird-af/releases/download/community-images-2026-10-24-v1/z8-inputs-384x256-20261024.zip)、[第二批输入 ZIP](https://github.com/aoyukkk/forest-bird-af/releases/download/community-images-2026-10-24-v2/z8-inputs-384x256-20261024-batch02.zip) 和 [第四批输入 ZIP](https://github.com/aoyukkk/forest-bird-af/releases/download/community-images-2026-10-24-v4/z8-inputs-384x256-20261024-batch04.zip) 到 `../downloads`。验证只需前两包；其他划分以清单为准。
3. 提取并校验：`python scripts/tools/forest_bird_benchmark.py prepare-inputs --split test --archives ../downloads --inputs ../fb-test`。它只提取所选划分的 PNG。已解压时，可用 `verify-inputs --split test --inputs ../fb-test` 复验。
4. 让新模型读取 `../fb-test/input-png/`，导出下述 JSONL。允许模型自身的归一化和缩放；输出必须逆变换回冻结图的像素坐标。不要使用原分辨率或人工框裁剪生成主成绩。若另做高清或多裁剪实验，单独标记输入条件。
5. 评分与配对对照：

```bash
python scripts/tools/forest_bird_benchmark.py score --split test --inputs ../fb-test --predictions ../new-model-test.jsonl --details --output ../comparison-test.json
```

输出包括 `firmware`、`candidate`、逐图新增／丢失的几何支持，以及每组结果。要只复现原厂分数，省略 `--predictions` 和 `--inputs`；要生成可运行的完整预测样例，用 `export-firmware --split test --output firmware-example.jsonl`。输出文件需为新文件。

### JSONL 接口

一图一行，必须提交所选划分的全部 ID，每个恰好一次。无候选也交 `"candidates":[]`。`input_sha256` 是清单中的 CHW uint8 输入哈希（不是 PNG 文件哈希）；它用于绑定记录，不能单独证明模型实际读了哪张图。提供 `--inputs` 会校验磁盘上的全部 PNG。

```json
{"image_id":"<manifest image_id>","input_sha256":"<manifest input_sha256>","candidates":[{"kind":"bird","box_xyxy":[100,50,160,120],"score":0.82},{"kind":"eye","point_xy":[123.5,68.0],"score":0.73}]}
```

`kind` 是 `bird/head/eye`，score 为有限的 [0,1] 数值。坐标左上为原点，xyxy 使用连续像素坐标。鸟／头需要框；眼可直接提交点，只有眼框时取框中心。COCO 的类别编号、xywh 或模型网络内部坐标请提前转换。只输出鸟框的模型可以比鸟框指标和粗引导；它未解决头眼定位，不能用鸟框成绩替代完整 B/H/E 结果。

## 指标与公平对照

- **部位检测**：使用模型经自身后处理后提交的候选，不额外按引导阈值过滤。鸟、头采用 IoU ≥ 0.50（IoU 前裁到图内）；眼用欧氏距离 ≤ 4 px，另报 8 px 作宽容诊断。每张图每部位做最大一对一匹配；重复候选不能重复得分。报告 TP/FP/FN、精确率、召回率和 F1，严格宏 F1 为三部位等权平均。这里衡量一个锁定的工作点，不是 mAP。
- **部分标注**：某图有该部位标注，才为该部位计算 TP/FP/FN；明确无鸟帧可对全部部位计 FP。有鸟但缺该部位时，忽略该部位预测并报告数量。图内未补齐的实例仍可能影响条件精确率，因此它不是全图真实误检率。
- **落点支持**：评测器按眼 → 头 → 鸟选一个点；每类取达到阈值的最高分，同分取 JSONL 中先出现的候选。默认眼／头／鸟阈值为 `0.60/0.50/0.40`。点在任一标注鸟／头框内或距任一标注眼 ≤ 4 px，计为有几何支持；分母为全部有鸟图，放弃也留在分母。框外、放弃和未知眼单独计数。框内仍可能是树枝；这一指标不证明选中了指定鸟、正确景深或已经合焦。
- **严格最终眼命中**：有眼标注的图中，最终选的是眼且距离最近标注眼 ≤ 4 px 才命中。直接选头／鸟或放弃，仍留在分母。眼未标注时不判错。无鸟误选率只用明确无鸟帧；test 上输出 `null`。
- **阈值与披露**：可在 val 设定新模型自己的 `--eye-threshold`、`--head-threshold`、`--bird-threshold`，原厂阈值固定。NMS、候选筛选和权重也必须在跑 test 前锁定。请一起保存权重版本、输入清单、预测 JSONL、命令和报告，说明模型是否见过本项目数据。若报告延迟，注明设备、批大小、预热与计时边界；本基准不提供机身延迟。

照片沿用 [原发布的使用范围](../../data/README.zh-CN.md#许可)。仓库公开评测代码、标注、哈希和预测，图片继续由原 Releases 提供，厂商固件和权重不分发。
