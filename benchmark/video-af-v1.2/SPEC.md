# Video-AF v1.2 Protocol Specification & 80/20 Composite Formula

**English** | [简体中文](SPEC.zh-CN.md)

- **Protocol ID**: `video-af-v1.2` (backward-comparable with `video-af-v1.1` `VGU-Standard` math)
- **Frozen Date**: 2026-12-27
- **Scope & Boundary**: Measures **2D subject/eye guidance utility, temporal continuity, re-acquisition speed, and empty-scene restraint on continuous 24 fps video** (`384×256` score plane). Synthetic video results **do not** equal real-world wild-bird tracking or in-camera 30/60 Hz phase-detect + lens closed-loop focus hit rate.

---

## 1. Track Separation (Mandatory)

Models are strictly partitioned by temporal interface and **must never be collapsed into a single undifferentiated cross-track champion ranking**:

- **`Frame-24`**: Stateless frame-by-frame detection & selection baseline (no cross-frame memory or hold state).
- **`Online-24`**: Causal stateful online guidance / tracking (may use past frames, crop-rescue, or firmware state machines; zero future lookahead).
- **`Native-clock-replay`**: Native camera clock replay track (reserved for hardware-clock matched sequences).

Cross-track comparisons are permitted only for controlled mechanism ablations (e.g., `FIELD1` vs `FIELD1+YCX`), with track labels explicitly displayed on every row.

---

## 2. Headline & Diagnostic Video Metrics

1. **`VGU-Standard` (`H=0.80, B=0.55`)**: Scenario-balanced net video guidance utility (`100` = oracle best-visible guidance, `0` = always abstain, negative = worse than abstaining).
   - Best-visible hit (`E→eye`, `H→head`, `B→bird`): `+1.00`
   - Honest fallback (`E→head`: `+0.80`; `E→bird` or `H→bird`: `+0.55`)
   - Abstain / verified `hold` / `eye_visibility == "unknown"` eye on true head or body: `0.00`
   - Verified `hidden` false-eye claim (`eye` on head/body whose eye is confirmed hidden): `-0.80`
   - Wrong target / background / distractor lock: `-0.80`
   - No-target (`N`) false lock: `bird = -0.70`, `head = -0.85`, `eye = -1.00`
2. **`VGU-Precision` (`H=0.70, B=0.40`)**: Stricter fallback utility that surfaces models relying on conservative head boxes when eyes are clearly visible.
3. **`Eye-VGU`**: Pure eye net guidance utility (`E` eye hit `+1.0`, `E` non-eye `0.0`, confirmed `hidden` false eye `-0.80`, `N` false eye `-1.00`, background/distractor false eye `-0.80`), scenario-balanced and normalized by total `E`-state duration.
4. **`VGU-Spatial-Candidate`** *(diagnostic only)*: Continuous `1.0r → 2.0r` near-eye quality and decoupled on-head hidden eye credit; reported alongside—never replacing—`VGU-Standard` and `VGU-Precision`.

### Exact Additive VGU Decomposition

Every evaluated run satisfies the exact identity (`|check_diff| < 1e-9`):

$$\mathrm{VGU} = G_{\text{visible}} - C_{\text{empty}} - C_{\text{out\_of\_frame}} - C_{\text{dive\_absent}} - C_{\text{short\_occlusion}}$$

---

## 3. Scorer Semantics & Anti-Gaming Guarantees

- **Per-instance `eye_visibility == "unknown"`**: Evaluated per matched bird instance (e.g., ambiguous defocus ramp or head-turn boundary frames). An eye point landing on an `unknown` instance's head/body receives `0.00` and is **not** charged as a false eye; landing on background/distractor still incurs `-0.80`.
- **Orthogonal spatial vs. semantic failure accounting**: Decouples `spatially_on_target`, `wrong_scene_target`, and `eye_claim_correct`. An on-head `false_eye_on_hidden` or `overclaimed_eye` never inflates `Spatial Hijacks/min` or `Dropouts/min`. Track-loss events decompose into four mutually exclusive causes: `Dropout`, `Spatial Hijack`, `Semantic Failure`, and `Identity Switch`.
- **GT-only denominator lock for `designated_target`**: `identity_verified` is evaluated before abstain, `hold`, or distractor checks so model predictions can never shrink their own evaluable denominator.
- **Visible-polygon eye gating & transparent `N/A`**: When a GT eye lies inside `visible_polygons`, `hit_eye` requires the predicted point to also fall inside `visible_polygons`. When GT contains zero reflection distractor zones, `reflection_lock_duration_ms` outputs `null` (`N/A`) rather than a misleading `0.0`.
- **Eye acceptance radius**: $r = \mathrm{clamp}(0.15 \cdot D_{\text{head}},\, 2.5,\, 6.0)\ \text{px}$ on the `384×256` score plane (fallback `4.0 px` if head box is absent), accompanied by radius sensitivity across $m \in \{4, 6, 8, 10\}\ \text{px}$.

---

## 4. Temporal Continuity, Events, Scale & Statistical Rigor

- **Free-Selection Continuity** (multi-bird frames): reports `raw_switches/s`, **125 ms abstain-bridged switches/s** (closing the 1-frame abstain-to-hide-switch loophole), `100 ms` confirmed switches/s, and median dwell duration.
- **Stable-GT Flicker/s**: computed only on windows where GT state and visible bird IDs are constant (total, lock/abstain, eye/head, head/body).
- **Motion-Compensated Jitter**: on consecutive same-bird eye hits, $J_t = \|(p_t - p_{t-1}) - (g_t - g_{t-1})\|$ reported at `P50/P95` in `px`, `/head_diag`, and `/r`.
- **Dual-Definition Event Recovery**: reports both `R_onset@250/500/1000ms` and `R_confirm@250/500/1000ms` with explicit short-window right-censoring counts.
- **Scale Stratification**: bird area buckets (`<1%`, `1-3%`, `3-10%`, `10-25%`, `>=25%`) and head diagonal buckets (`<16`, `16-28`, `28-40`, `40-64`, `>=64 px`), flagging `low_support=true` whenever `e_seconds < 10 s` or `clips < 5`.
- **Sensitivities & Bootstrap**: `3×3×3` utility grid (27 cells), independent `false_eye` sweep (`0 / -0.4 / -0.8 / -1.0`), `3×3` empty × transient-N cost multiplier matrix (`0.5 / 1.0 / 2.0`), and 10,000-resample scenario-stratified paired bootstrap with strict dual-side `leakage_group_id` checks (`boot_prop_a_gt_b` + clip win/loss/tie counts).

---

## 5. Static + Video Cross-Brand Composite Total Score (`80/20`)

To combine single-frame real-photo small-bird/occlusion/empty-forest difficulty (**Benchmark 1500 v2-HQ**, `composite-af-v4`) with continuous-video tracking, recovery, and temporal stickiness (**Video-AF v1.2 Open 248**, `VGU-Standard`):

$$S_{\text{total}}^{(80/20)} = 0.80 \times \mathrm{BM1500\_v2\_HQ}_{\text{v4}} + 0.20 \times \mathrm{Video\_AF\_v1.2}_{\text{VGU-Std}}$$

- Computed from **unrounded** component scores and rounded to 2 decimal places at display time.
- Reported alongside `VGU-Precision (H=0.70)` composite (`80/20 Prec`) and weight-sensitivity columns (`70/30` and `50/50`), always tagging each row's video track (`Frame-24` vs `Online-24`) and providing separate within-track tables.
- Machine-readable parameters live in [`protocol-v1.2.json`](protocol-v1.2.json); reference scoring engine is [`scripts/tools/video_af_v1_2.py`](../../scripts/tools/video_af_v1_2.py) (pure Python 3.11+ standard library).
