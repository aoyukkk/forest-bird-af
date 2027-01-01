# Video-AF v1.3（`STGU-125`）评分协议规范与 80/20 静+飞综合公式

[English](SPEC.md) | **简体中文**

- **协议标识**：`video-af-v1.3-stgu125`
- **基准测试集**：`FlowBIF-v5 Open 40`（`40` 条 · `7,680` 帧 · `6` 类纯飞鸟与空水空天场景 · `24 fps`）
- **冻结日期**：2027-01-01
- **适用边界**：衡量 **24 fps 连续飞鸟视频上的标签无关 2D 持续引导空间效用与空景克制能力**（`384×256` 评分平面）。离线复放衡量 AI 主体识别与对焦引导点精度，**不**等同于实机镜头马达速度或 PDAF 硬件闭环合焦率。

---

## 一、标签无关帧级空间奖励（$r_{t,b}$）

对任意有效帧 $t$（`state != "U"`），当模型输出非空 `selected` 且 `action != "hold"` 时，仅按活跃引导点 $p_t = (x_t, y_t)$ 与真值像素轮廓的几何落点打分，**完全不依赖相机对该点标注为 `bird`、`head` 还是 `eye`**：

- **状态 `E`（鸟眼可见）**：
  - 命中眼点（$d \le r$，若存在 `visible_polygons` 需位于可见多边形内）：$r_{t,b} = 1.00$
  - 命中鸟头且位于近眼过渡带（$r < d < 2r$）：$r_{t,b} = 0.50 + 0.50 \cdot q(d/r)$，$q$ 在 $[1, 2]$ 上平滑衰减
  - 命中鸟头（$d \ge 2r$）：$r_{t,b} = 0.50$
  - 命中鸟身（SAM 2.1 像素轮廓多边形或鸟身框）：$r_{t,b} = 0.25$
- **状态 `H`（仅鸟头可辨）**：
  - 命中鸟头：$r_{t,b} = 1.00$
  - 命中鸟身：$r_{t,b} = 0.50$
- **状态 `B`（仅鸟身可辨）**：
  - 命中鸟身：$r_{t,b} = 1.00$
- **背景 / 干扰物 / 无鸟帧 `N`**：$e_t = 1.00$（效用 $-1.00$）。
- **弃权（`selected == null`）或 `hold`**：$r_{t,b} = 0.00,\ e_t = 0.00$。
- **鸟眼接受半径**：$r = \mathrm{clamp}(0.15 \cdot D_{\text{head}},\, 2.5,\, 6.0)\ \text{px}$（`384×256` 平面，无头框时回退 `4.0 px`）。

---

## 二、连续 125 ms 同鸟稳定窗口（`STGU-125`）

记 $W_t$ 为截至当前帧、最长 $K = 3$ 帧（24 fps 下即 `125 ms`）的尾随窗口；在视频起始处或 `(gt_state, visible_bird_id_set)` 发生变化时截断重置。当前帧净效用为：

$$u_t = \max_{b \in \bigcap_{j \in W_t} \mathrm{hits}_j} \left(\min_{j \in W_t} r_{j,b}\right) - e_t$$

- 在 `125 ms` 内发生双鸟乱跳或丢帧断锁时，窗口内共同命中的鸟 ID 交集为空，该帧有效奖励归零，直到重新建立连续稳定跟踪。
- 取 $K = 1$ 即退化为单帧瞬时参考指标 **`STGU-1`**。

---

## 三、场景等权比值汇总与精确拆解

对每条视频 $c$（有效时长 $T_c$）：

$$A_c = \frac{1}{T_c} \sum_t \Delta t \cdot u_t, \qquad D_c = \frac{1}{T_c} \sum_t \Delta t \cdot \mathbf{1}[\text{state}_t \in \{E, H, B\}]$$

在全部场景 $s \in \mathcal{S}$（FlowBIF-v5 包含 `5` 个可见纯飞鸟场景 + `1` 个空水空天对照场景）上做等权比值汇总：

$$\mathrm{STGU\text{-}125} = 100 \times \frac{\sum_{s \in \mathcal{S}} \mathrm{mean}_{c \in s}(A_c)}{\sum_{s \in \mathcal{S}} \mathrm{mean}_{c \in s}(D_c)} = G_{\text{vis}} - C_N$$

- $G_{\text{vis}}$ 为可见帧（`E/H/B`）上的归一化持续引导增益。
- $C_N$ 为空景误报惩罚（5 个可见场景 + 1 个空景等权时，精确等于 $20\% \times \text{空景误报率}$）。
- 严格满足精确加性恒等式：$|\mathrm{STGU\text{-}125} - (G_{\text{vis}} - C_N)| < 10^{-9}$。
- 同步输出 `Spatial_Eye_Hit`、`Strict_Eye_Hit` 及 Video-AF v1.2 辅助诊断指标（`VGU-Std`、`Eye-VGU`、`125 ms Switch/s`、运动补偿抖动 `Jitter P95`）。

---

## 四、赛道标注与 80/20 静态 + 飞板综合总分公式

所有方案均显式标注时序赛道（`Frame-24` 无状态逐帧 vs `Online-24` 因果在线跟踪），同时提供严格轨内分表与跨品牌 80/20 总览表：

$$S_{\text{total}}^{(80/20)} = 0.80 \times \mathrm{BM1500\_v2\_HQ}_{\text{v4}} + 0.20 \times \mathrm{FlowBIF\_v5}_{\text{STGU-125}}$$

- 使用**未四舍五入**的精确分项加权计算，展示时保留两位小数。
- 附带 `70/30` 与 `50/50` 权重敏感性对照。
- 机器可读参数见 [`protocol-v1.3-stgu125.json`](protocol-v1.3-stgu125.json)；纯标准库参考引擎见 [`scripts/tools/video_af_stgu125.py`](../../scripts/tools/video_af_stgu125.py)。
