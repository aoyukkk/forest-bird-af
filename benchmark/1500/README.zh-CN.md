# Forest Bird Benchmark 1500

[English](README.md) · **简体中文**

**默认评分为 composite-af-v4。** 冻结的 500 张难例、500 张常规图、500 张空景和提交格式均不变。新规则区分空景误报身、头、眼，并加重有鸟错选。可用 Python 3.11+ 标准库复算下表，不需要模型或照片。

[评分脚本](../../scripts/tools/forest_bird_benchmark_1500.py) · [原厂基线](firmware-composite-af-v4.json) · [榜单 JSON](leaderboard-v4.json) · [输入与来源](negative-manifest.jsonl) · [人工标签](negative-labels.jsonl) · [校验清单](lock.json)

## 离线单帧结果 · composite-af-v4

| 模型 | 综合 1500 ↑ | v4 千图 | 空景扣分 ↓ | 误报图 ↓ | 报眼图 ↓ | 常规 | 难例 | Tiny | Eye AP 1000 / 1500 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V3 | **58.95** | 62.33 | 3.38 | 38 (7.6%) | 18 (3.6%) | 94.67 | 29.85 | 1.52 | 70.40 / 70.20 |
| V4 + NP | **58.88** | 64.12 | 5.24 | 58 (11.6%) | 27 (5.4%) | 93.00 | 35.13 | 6.52 | 53.76 / 53.61 |
| V3 + NP | **58.68** | 61.98 | 3.29 | 36 (7.2%) | 20 (4.0%) | 92.04 | 31.79 | 4.24 | 54.30 / 54.18 |
| V4 | **58.51** | 64.13 | 5.62 | 64 (12.8%) | 24 (4.8%) | 96.31 | 31.82 | 4.33 | 72.57 / 72.34 |
| V2 + NP | **54.99** | 65.94 | 10.95 | 121 (24.2%) | 58 (11.6%) | 93.96 | 37.81 | 6.33 | 53.87 / 53.59 |
| V2 | **54.29** | 65.96 | 11.66 | 133 (26.6%) | 50 (10.0%) | 97.09 | 34.70 | 2.06 | 72.84 / 72.50 |
| 原厂 + NP | **54.22** | 63.21 | 9.00 | 105 (21.0%) | 24 (4.8%) | 91.90 | 34.41 | -1.41 | 49.19 / 48.98 |
| 原厂 | **54.05** | 63.75 | 9.70 | 118 (23.6%) | 6 (1.2%) | 95.79 | 31.58 | -2.96 | 59.40 / 59.26 |

- 按未舍入的综合分排序。误报图、报眼图的分母都是新增的 500 张，一图多框只记一张。两者有重叠，不能相加。分场景结果见 JSON 的 `negative.by_scene`。Tiny 沿用旧集最大边小于 40 px 的目标子集。
- 原厂为 Nikon Z8 C3.11 resource744。V2、V3、V4 指 [YCX81 的 744 检测器](https://github.com/YCX81/expeed7-models)；+ NP 指公开 BIRDNP V1（96×64），在高分辨率素材上按一级候选做 1.65 倍扩框、验真及眼点精修。此处的 V2 是一级检测器版本，**不是** BIRDNP V2。不是双引擎、时序追踪或机身实拍结果。
- 原厂 118 张误报扣 9.70 分，YCX81 V4 的 64 张扣 5.62 分。模型名 V4 与评分协议 v4 无关。空景误报不代表持续误锁，小分差不代表显著优势。
- Eye AP 不加进综合分。两列分别在原 1000 与完整 1500 上按 `eye-ap-v1` 重新计算；新空景中的眼点为假阳性。这里使用已导出的候选，受模型输出截断与二级眼点置信度映射影响，不能视为完整低门槛 PR 上限。

## 评分规则

1. 身 ≥ 0.40、头 ≥ 0.50、眼 ≥ 0.60；先眼后头再身，同类取最高分。沿用 [v3 命中几何](../1000/README.zh-CN.md)。按主选中心命中位置计分：眼 1；头在标眼时 0.80，否则 1；身在有头或眼时 0.55，否则 1。弃权 0。主选落在背景、其他达标候选能命中时 −0.30，全错 −0.80。
2. 明确无鸟：不报 0；按主选类别一次扣身 0.70、头 0.85 或眼 1.00，不叠加基础罚分。
3. 有鸟和无鸟的额外背景罚分均按空间目标近似去重。依次处理身、头、眼，各类按置信度降序；同类身/头与组内代表框 IoU ≥ 0.50 或眼距 ≤ 4 px 合并。新部位中心落入已有头框（无头则身框）时可并入；多匹配优先同类、再头、再身，同级选最近。每组取最大的归一化超阈值置信度 w = (score − threshold) / (1 − threshold)。最低的一组免额外扣分，其余每组扣 0.03 + 0.06 × w，额外最多扣 0.40，单帧最低 −1.25。嵌套身头眼组成一组时，空景只扣 1.00。
4. **综合分 = 100 × 全部单帧得分之和 / 998 = v4 千图 − 新空景扣分**。原难例的两张空景只计入千图一次。总分可为负。千图、难例、常规及 Tiny 均按 v4 重算，不能混用历史 v3 分数。Eye AP 不变。

[历史 v3 榜单](leaderboard.json) · [v3 原厂](firmware-composite-af-v3.json) · [v4 实现](../../scripts/tools/composite_af_v4.py)。命令行 score 和 leaderboard 默认 v4，追加 --protocol v3 可复现旧版。为兼容已有脚本，Python measure 和 leaderboard 保留 v3 默认值，调用新版须显式指定 protocol='v4'。

## 复算与提交新模型

仓库根目录执行。前两条只读，后两条只创建新文件。原厂使用旧集冻结输出与 [空景原厂候选](negative-firmware.jsonl)。[其余七组](predictions/)仅包含可评分的候选几何、类别、分数和输入身份。候选回放不等于重新执行厂商模型。

~~~bash
python scripts/tools/forest_bird_benchmark_1500.py score
python scripts/tools/forest_bird_benchmark_1500.py leaderboard
python scripts/tools/forest_bird_benchmark_1500.py manifest --output manifest1500.json
python scripts/tools/forest_bird_benchmark_1500.py export-firmware --output stock1500.jsonl
~~~

对新模型，按 [JSONL 格式](../v1/README.zh-CN.md#jsonl-接口) 输出每图一行，使用清单中的 `image_id`、`input_sha256` 与 `candidates`。坐标映回 384×256，头和身用 `box_xyxy`，眼可用 `point_xy`。执行后无候选写空数组，未执行不能补空。必须恰好覆盖 1500 张；缺图、重复 ID、错误哈希、非法几何拒收。禁止用本测试集训练或调阈值。

~~~bash
python scripts/tools/forest_bird_benchmark_1500.py verify-inputs --inputs BASE_ROOT --negative-inputs NEG_ROOT
python scripts/tools/forest_bird_benchmark_1500.py score --inputs BASE_ROOT --negative-inputs NEG_ROOT --predictions model1500.jsonl --output result.json
~~~

两个根目录各含 `input-png/`。若合并存放，省略 `--negative-inputs NEG_ROOT`。新模型看 `candidate`，不要误读固定的 `firmware`。只有原 1000 的预测请继续用 [旧版入口](../1000/README.zh-CN.md)，不进入本榜。

## 数据与限制

- Negative500 来源于 Wikimedia Commons，人工复核 577 项，排除 9 项；另隔离可疑有鸟及同景风险样本，以原顺序按配额选取首选 487 张、备选 13 张。枝条 170、林叶 130、芦苇 80、水面 70、石滩 50。先冻结再推理。场景占比是测试设计，不等于真实观鸟时的概率。
- 不随仓库再分发常规组和空景像素。清单提供 Commons 来源页，使用前核对各文件署名和许可。空景来源为当时的 Commons `imageinfo`（`iiurlwidth=1280`）返回的缩略图，缺失时用原尺寸文件。Pillow 11.0.0 按 EXIF 扶正、转 RGB、整图双线性缩至 384×256，PNG `compress_level=2`。`input_sha256` 对 RGB CHW 字节计算，`png_sha256` 对文件字节计算。来源和编码器版本变动可能导致哈希不符；不允许以近似图替代。
- 原 1000 的 [难例](../500/README.zh-CN.md) 和 [常规组](../1000/README.zh-CN.md) 沿用原来源、授权限制、标注和评分文件。榜单是离线对照，不是独立盲测或泛化保证。
