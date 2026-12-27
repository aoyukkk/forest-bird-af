# Video-AF v1.2 正式评测协议规范与 80/20 静动综合总分

[English](SPEC.md) | **简体中文**

- **协议 ID**：`video-af-v1.2`（向后保留 `video-af-v1.1` 的 `VGU-Standard` 精确可比性）
- **封板日期**：2026-12-27
- **适用边界**：本协议衡量**连续 24 fps 视频（`384×256` 评分平面）上的二维主体/眼部引导效用、时序连续性、恢复速度与无鸟段克制**。合成集结果**不得**等同于真实野外远距小鸟实拍或真机 30/60 Hz 相位+镜头闭环合焦成功率。

---

## 1. 严格分轨呈现（严禁跨赛道 1..N 混排冠军）

按时序接口严格划分三条赛道：

- **`Frame-24`**：无状态逐帧检测与选点底子（无跨帧记忆或维持状态）；
- **`Online-24`**：因果在线有状态引导/跟踪（可使用历史帧、裁剪救援或固件状态机，严禁偷看未来帧）；
- **`Native-clock-replay`**：原生机内时钟复放赛道（用于帧率严格对齐的原生硬件时钟序列）。

跨赛道仅允许用于受控机制消融（如 `FIELD1` vs `FIELD1+YCX`），并必须在每行显式标注视频赛道。

---

## 2. 双主指标 + 眼部专项并行

1. **`VGU-Standard`（H=0.80, B=0.55）**：场景均衡净视频引导效用（`100` = 完美主选，`0` = 全程弃权，负分 = 不如弃权）：
   - 命中当前最高可见级别（`E→眼`、`H→头`、`B→身`）：`+1.00`
   - 诚实回退（`E→头` `+0.80`，`E→身` / `H→身` `+0.55`）
   - 弃权 / 经证实的 `hold` / 在 `eye_visibility == "unknown"` 实例的真头或真身上报眼：`0.00`
   - 在确认 `hidden` 的真头或真身上错报眼（假眼）：`-0.80`
   - 错锁背景/干扰物/错鸟：`-0.80`
   - 无鸟帧（`N`）误锁：`bird = -0.70`，`head = -0.85`，`eye = -1.00`
2. **`VGU-Precision`（H=0.70, B=0.40）**：采用更严格回退权重，暴露“眼可见时靠保守头框吃回退分”的结构性依赖。
3. **`Eye-VGU`**：纯眼部净引导效用（`E` 中眼 `+1.0`，`E` 非眼 `0.0`，确认 `hidden` 假眼 `-0.80`，`N` 假眼 `-1.00`，背景/干扰假眼 `-0.80`，按 `E` 态总时长场景均衡归一化）。
4. **`VGU-Spatial-Candidate`** *(独立诊断候选)*：引入 `1.0r → 2.0r` 平滑近眼质量与头内隐藏眼部分计分，仅供几何落点对照，不取代 `VGU-Standard` / `VGU-Precision`。

### 精确 VGU 加法拆解

每套评测结果均严格满足恒等式（`|check_diff| < 1e-9`）：

$$\mathrm{VGU} = G_{\text{visible}} - C_{\text{empty}} - C_{\text{out\_of\_frame}} - C_{\text{dive\_absent}} - C_{\text{short\_occlusion}}$$

---

## 3. 核心语义修复与防刷分契约

- **逐实例 `eye_visibility == "unknown"`**：按所命中实例自身的 `eye_visibility` 裁决（如脱焦恢复过渡段、转头露眼边界帧）；`unknown` 实例上落入真头/真身的眼预测记 `0.00` 且不计假眼，落在背景/干扰仍扣 `-0.80`。
- **空间落点与语义声明解耦**：独立记录 `spatially_on_target` / `wrong_scene_target` / `eye_claim_correct`。留在真鸟头上的 `false_eye_on_hidden` 或 `overclaimed_eye` **不污染 `Spatial Hijacks/min` 或 `Dropouts/min`**；稳锁失效强制拆为 4 类互斥原因：`Dropout` / `Spatial Hijack` / `Semantic Failure` / `Identity Switch`。
- **指定身份 GT 预锁分母**：`designated_target` 在判定弃权、`hold` 与干扰物之前先检查 `identity_verified`，模型输出永远不能缩小自身可评估分母。
- **可见多边形眼域与 `N/A` 透明性**：当 GT 眼本身位于 `visible_polygons` 内时，`hit_eye` 同步要求落点位于 `visible_polygons` 内；GT 不含倒影干扰区时，`reflection_lock_duration_ms` 明确输出 `null`（`N/A`），不误导性输出 `0.0`。
- **眼点判定半径**：`384×256` 平面上 $r = \mathrm{clamp}(0.15 \cdot D_{\text{head}},\, 2.5,\, 6.0)\ \text{px}$（无头框回退 `4.0 px`），同步扫描 $m \in \{4, 6, 8, 10\}\ \text{px}$ 敏感性。

---

## 4. 时序连续性、事件找回、尺度分层与统计纪律

- **Free-Selection Continuity（多鸟帧）**：同时报原始切换率 `raw_switches/s`、**125 ms 弃权桥接切换率**（封堵插 1 帧弃权隐藏切鸟的漏洞）、`100 ms` 确认切换率与中位停留时长。
- **稳 GT 闪烁（Flicker/s）**：仅在 GT 状态与可见鸟 ID 稳定窗口计算（总闪烁、锁/弃闪烁、眼/头闪烁、头/身闪烁）。
- **运动补偿抖动（Motion-Compensated Jitter）**：连续同鸟中眼帧计算 $J_t = \|(p_t - p_{t-1}) - (g_t - g_{t-1})\|$，报 `P50/P95`（`px`、`/head_diag`、`/r`）。
- **双口径事件找回**：同时报 `R_onset@250/500/1000ms` 与 `R_confirm@250/500/1000ms` 及短窗截尾数。
- **尺度分层**：按鸟身面积 `<1% / 1–3% / 3–10% / 10–25% / ≥25%` 与鸟头对角线 `<16 / 16–28 / 28–40 / 40–64 / ≥64 px` 分层，对 `e_seconds < 10 s` 或 `clips < 5` 标 `low_support=true`。
- **敏感性与 Bootstrap**：`3×3×3` 效用敏感性（27 格）、独立 `false_eye` 扫描（`0 / -0.4 / -0.8 / -1.0`）、`3×3` 空景×瞬态无鸟倍率矩阵（`0.5 / 1.0 / 2.0`），以及 10,000 次场景分层配对 Bootstrap（严格双边 `leakage_group_id` 校验，输出 `boot_prop_a_gt_b` 与逐片胜负平）。

---

## 5. 跨品牌静+动综合总分公式（`80/20`）

为同时衡量实拍静态困难小鸟/枝叶遮挡/空林克制（**Benchmark 1500 v2-HQ**，`composite-af-v4`）与连续视频追焦连续性/重捕恢复/时序粘性风险（**Video-AF v1.2 Open 248**，`VGU-Standard`）：

$$S_{\text{total}}^{(80/20)} = 0.80 \times \mathrm{BM1500\_v2\_HQ}_{\text{v4}} + 0.20 \times \mathrm{Video\_AF\_v1.2}_{\text{VGU-Std}}$$

- 由**未四舍五入的精确分项**加权后在最终展示时保留 2 位小数。
- 同步报告 `VGU-Precision (H=0.70)` 精度口径总分（`80/20 Prec`）及 `70/30`、`50/50` 权重敏感性，逐行显式标注视频赛道（`Frame-24` / `Online-24`）并附严格分轨对照表。
- 机器可读参数见 [`protocol-v1.2.json`](protocol-v1.2.json)；纯 Python 3.11+ 标准库参考评分引擎见 [`scripts/tools/video_af_v1_2.py`](../../scripts/tools/video_af_v1_2.py)。
