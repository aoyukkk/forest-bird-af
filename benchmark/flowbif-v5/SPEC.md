# Video-AF v1.3 (`STGU-125`) Protocol Specification & 80/20 Composite Formula

**English** | [简体中文](SPEC.zh-CN.md)

- **Protocol ID**: `video-af-v1.3-stgu125`
- **Dataset**: `FlowBIF-v5 Open 40` (`40` clips · `7,680` frames · `6` pure flying-bird & empty sky/water scenarios · `24 fps`)
- **Frozen Date**: 2027-01-01
- **Scope & Boundary**: Measures **2D label-invariant sustained subject/eye guidance utility and empty-scene restraint on continuous 24 fps flying-bird video** (`384×256` score plane). Offline replay measures AI subject recognition and AF guidance-point accuracy; it does **not** measure in-camera lens motor speed or phase-detect closed-loop hit rate.

---

## 1. Label-Invariant Frame Spatial Reward ($r_{t,b}$)

On every evaluable frame $t$ (`state != "U"`), the active guidance point $p_t = (x_t, y_t)$ (when `selected` is non-null and `action != "hold"`) is evaluated strictly against pixel-exact ground-truth bird geometry—completely independent of the model's semantic label (`bird` / `head` / `eye`):

- **State `E` (visible eye on bird $b$)**:
  - `hit_eye` ($d \le r$, inside `visible_polygons` if present): $r_{t,b} = 1.00$
  - `hit_head` and near-eye ($r < d < 2r$): $r_{t,b} = 0.50 + 0.50 \cdot q(d/r)$ where $q$ smoothly decays from $1 \to 0$ over $[1, 2]$
  - `hit_head` ($d \ge 2r$): $r_{t,b} = 0.50$
  - `hit_body` (inside pixel-exact SAM 2.1 contour polygon / body box): $r_{t,b} = 0.25$
- **State `H` (head reliable, eye hidden/unresolvable)**:
  - `hit_head`: $r_{t,b} = 1.00$
  - `hit_body`: $r_{t,b} = 0.50$
- **State `B` (only body reliable)**:
  - `hit_body`: $r_{t,b} = 1.00$
- **Background / distractor / no-target (`N`)**: $e_t = 1.00$ (utility $-1.00$).
- **Abstain (`selected == null`) or `hold`**: $r_{t,b} = 0.00,\ e_t = 0.00$.
- **Eye acceptance radius**: $r = \mathrm{clamp}(0.15 \cdot D_{\text{head}},\, 2.5,\, 6.0)\ \text{px}$ on the `384×256` score plane (fallback `4.0 px` if head box is absent).

---

## 2. Sustained 125 ms Same-Bird Temporal Window (`STGU-125`)

Let $W_t$ be the trailing window of up to $K = 3$ frames (`125 ms @ 24 fps`), truncated at clip start or whenever `(gt_state, visible_bird_id_set)` changes. Frame utility is:

$$u_t = \max_{b \in \bigcap_{j \in W_t} \mathrm{hits}_j} \left(\min_{j \in W_t} r_{j,b}\right) - e_t$$

- Switching across two birds inside `125 ms` or dropping out for a frame drops the window intersection to $\emptyset$, yielding $0$ reward for that frame until sustained same-bird lock is re-established.
- Setting $K = 1$ yields the instantaneous reference metric **`STGU-1`**.

---

## 3. Scenario-Balanced Ratio Aggregation & Exact Decomposition

For each clip $c$ with valid duration $T_c$:

$$A_c = \frac{1}{T_c} \sum_t \Delta t \cdot u_t, \qquad D_c = \frac{1}{T_c} \sum_t \Delta t \cdot \mathbf{1}[\text{state}_t \in \{E, H, B\}]$$

Across all scenarios $s \in \mathcal{S}$ (`5` visible flying-bird scenarios + `1` empty sky/water scenario in FlowBIF-v5):

$$\mathrm{STGU\text{-}125} = 100 \times \frac{\sum_{s \in \mathcal{S}} \mathrm{mean}_{c \in s}(A_c)}{\sum_{s \in \mathcal{S}} \mathrm{mean}_{c \in s}(D_c)} = G_{\text{vis}} - C_N$$

- $G_{\text{vis}}$ is the normalized sustained guidance gain across visible bird frames (`E/H/B`).
- $C_N$ is the normalized empty-scene false-lock penalty (in FlowBIF-v5 with 5 equal-weight visible scenarios and 1 empty scenario, $C_N = 0.20 \times \text{EmptyFAR\%}$).
- Exact additive identity holds to floating-point precision: $|\mathrm{STGU\text{-}125} - (G_{\text{vis}} - C_N)| < 10^{-9}$.
- Auxiliary diagnostics (`Spatial_Eye_Hit`, `Strict_Eye_Hit`, and Video-AF v1.2 `VGU-Std`, `Eye-VGU`, `125 ms Switch/s`, `Motion-Compensated Jitter P95`) are reported alongside `STGU-125`.

---

## 4. Track Separation & 80/20 Static + BIF Composite Formula

Models are always tagged by temporal track (`Frame-24` stateless per-frame vs. `Online-24` causal stateful tracking), and strict within-track tables are reported alongside the 80/20 combined overview:

$$S_{\text{total}}^{(80/20)} = 0.80 \times \mathrm{BM1500\_v2\_HQ}_{\text{v4}} + 0.20 \times \mathrm{FlowBIF\_v5}_{\text{STGU-125}}$$

- Computed from **unrounded** component scores and rounded to 2 decimal places at display time.
- Reported together with `70/30` and `50/50` weight-sensitivity references.
- Machine-readable parameters: [`protocol-v1.3-stgu125.json`](protocol-v1.3-stgu125.json); pure-stdlib reference implementation: [`scripts/tools/video_af_stgu125.py`](../../scripts/tools/video_af_stgu125.py).
