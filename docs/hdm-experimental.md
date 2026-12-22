# Hybrid Decision Model (HDM) — Experimental Design Draft

- **Status:** Experimental design draft (no engine or server code modified).
- **Date:** 2026-12-19
- **Reference:** *The Value of Thinking: Learning When to Reason in Hybrid Decision Models* ([arXiv:2611.16961](https://arxiv.org/abs/2611.16961))
- **Target Runtime:** `ds-sm120` serving frozen `deepseek-ai/DeepSeek-V4.1-Flash` on `sfuture` (4× RTX PRO 6000 Blackwell `sm_120a`, 96 GiB GDDR7/GPU, Threadripper PRO 9955WX, 125 GiB DDR5).

---

## 1. Goal

Turn our existing `ds-sm120` DeepSeek-V4.1-Flash instance into a unified **System-1 + System-2 decision endpoint** (replacing the unused `d1-3B` sidecar proxy on `POST /v1/decisions`, `/v1/systemone`, and `/v1/decisions/batch` in `crates/ds-server/src/lib.rs`) without running a second model or modifying DeepSeek's weights.

Callers choose one of three modes per request:

- `reasoning: "none"` (**Fast / System 1, 0 tokens**): Single prefill pass ending in `</think>\nAnswer:`; read calibrated probabilities directly over candidate option logits.
- `reasoning: "always"` (**Slow / System 2, up to `B` tokens**): Generate `<think>...</think>`, then read probabilities over the same candidate option logits at `\nAnswer:`.
- `reasoning: "adaptive"` (**HDM zero-or-`T` routing**): Run the fast prefill pass first, evaluate a tiny learned **self-routing block** on the hidden state + fast distribution stats, and escalate to `<think>` (reusing the fast pass's KV prefix in GDDR7) only when the predicted **value of thinking** exceeds a caller-supplied price `λ`.

---

## 2. How HDM Training Works

**Core invariant:** All 40 layers of DeepSeek-V4.1-Flash (`HIDDEN_SIZE = 5,120`, `VOCAB_SIZE = 129,280` in `crates/ds-config/src/lib.rs`) remain **100% frozen**. Only a tiny feed-forward **self-routing block** (~hundreds of KB of parameters) is trained.

### Step A — Self-Labeled Data Collection (No Manual Routing Labels)

Start from any labeled decision/QA/eval dataset where ground-truth answers `y*` exist (the paper achieves strong cross-domain transfer from just ~1,150 questions on MMLU-Pro).

For each example `i`, run frozen DeepSeek twice using a shared system/user prompt template (no second prefill needed on escalation):

1. **Fast pass (`0` generated tokens):**
   - Prefill prompt ending at `</think>\nAnswer:`.
   - Extract the readout hidden vector `h_i` (`5,120` dims, BF16 = `10 KiB`) and candidate option logits `z_i = (W_out h_i)_{C_i}`, giving probabilities `p_i = softmax(z_i)`.
   - Record fast correctness `a_fast ∈ {0, 1}` and **8 distribution statistics `s_i`**:
     - `max_prob`, `normalized_entropy`, `top2_margin`, `concentration`, `log(K)` (candidate count), and question-type one-hot (`choice`, `score`, `noul`/bool).
2. **Slow pass (greedy CoT up to budget `B`, stop at `</think>`):**
   - Generate reasoning tokens (`T_i` tokens spent), append `\nAnswer:`, and read the candidate option logits `z_i_slow`.
   - Record slow correctness `a_slow ∈ {0, 1}` and token count `T_i`.

### Step B — Supervised Training (Non-Episodic Tasks)

- **Input:** Concatenated feature vector `x_i = [h_i, s_i]` (`5,128` floats raw, or `72` floats after `PCA-64` compression on `h_i`).
- **Target (`y_i ∈ {0, 1, 2, 3}`):** Joint 4-way outcome of `(a_fast, a_slow)`:
  - `0` — `(1, 1)` **Both right**: thinking wastes tokens.
  - `1` — `(1, 0)` **Fast only**: thinking hurts (overthinking).
  - `2` — `(0, 1)` **Slow only**: thinking rescues the answer.
  - `3` — `(0, 0)` **Neither right**: thinking cannot help.
- **Output:** 4-class distribution `o_i = (o_0, o_1, o_2, o_3) = P_θ(· | h_i, s_i)`.
- **Loss function:** Standard 4-class cross-entropy (AdamW, `lr = 1e-3`, weight decay `0.05`, dropout `0.3`, batch `256`, early stopping):

```math
\mathcal{L}(\theta) = -\frac{1}{|\mathcal{D}|} \sum_{i \in \mathcal{D}} \log P_\theta(y_i \mid h_i, s_i)
```

Because the cost parameter `λ` does not appear in the supervised loss, **one fitted block covers every operating point on the cost–accuracy curve**.

### Inference Decision Rule

From the predicted 4-class probabilities `o_i`, compute the two marginals:

- Calibrated fast-mode confidence: `c_i = P(fast✓) = o_0 + o_1`
- **Value of thinking** (log probability ratio of slow vs. fast correctness):

```math
v_i = \log \frac{P(\text{slow}\checkmark)}{P(\text{fast}\checkmark)} = \log \frac{o_0 + o_2}{o_0 + o_1}
```

Escalate to slow reasoning iff:

```math
\text{escalate}_i = \mathbf{1}[v_i > \lambda]
```

where `λ` is set per request (`λ = 0` escalates whenever slow is more likely to be correct than fast; higher `λ` enforces stricter token savings).

### Step C — CDPO for Episodic / Agentic Tasks (Optional RL Regime)

When per-step labels do not exist and only terminal episode reward `R` is observed (e.g., multi-step coding or web agents), the same frozen-backbone router can be trained via **Calibrated Decision Policy Optimisation (CDPO)**:

1. Run rollouts once under an acting policy `μ`, logging `(x_t, e_t ∈ {0, 1})` per decision and terminal episode return `R`.
2. Each epoch, sample a per-decision price `λ_t ~ U[-0.2, 0.5]` and compute the escalation-discounted return:
   ```math
   G_t = R \cdot \exp\Big(-\lambda_t \sum_s e_s\Big), \qquad A_t = G_t - \bar{G}
   ```
3. Form a differentiable soft escalation policy `π_θ(e_t = 1 | x_t, λ_t) = σ((v_t - λ_t) / τ)` (`τ = 0.05`) and update `θ` with a critic-free PPO clipped surrogate (`ε = 0.2`, per-decision ratio `ρ_t = π_θ / μ`):
   ```math
   \mathcal{L}(\theta) = -\mathbb{E}_{t, \lambda}\Big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)\,A_t\big)\Big]
   ```

---

## 3. Feasibility on Our 4× RTX PRO 6000 (`sfuture`) Setup

**Highly feasible — requires zero multi-GPU backprop and minimal disruption to live serving.**

| Phase | Where It Runs | Resource Footprint | Estimated Runtime |
| --- | --- | --- | --- |
| **1. Data collection** | Existing `ds-sm120` on 4× RTX PRO 6000 (inference only) | 0 extra VRAM; `~10 KiB`/example on disk (`10k` examples ≈ `100 MiB`) | ~15–40 min for `5k` examples at `315–715 tok/s` |
| **2. Router training** | Host CPU (16C Threadripper 9955WX) or 1 GPU | `<1 GiB` DDR5 (68 GiB free) or `<100 MiB` VRAM | Seconds to `<2 min` |
| **3. Production routing** | Pure Rust (`f32`) inside `ds-server` | `<1 MiB` RAM, `0 B` VRAM | `<0.1 ms` per request |

### Minimal Engine Prerequisites

1. **Readout feature hook in `ds-engine`:** Return the last-token pre-`lm_head` hidden vector (`[5,120]` BF16/FP32) and candidate-token logits (Rank 0 already gathers full-vocab logits in `crates/ds-engine/src/model/decode.rs:815`) after a single prefill pass without sampling a token.
2. **KV prefix reuse on escalation:** Render fast and slow modes from an identical prefix up to `<think>` so escalating from fast to slow reuses the prompt KV cache already resident in GDDR7 rather than paying a second prefill.
3. **Decision route wiring in `ds-server`:** Route `/v1/decisions`, `/v1/systemone`, and `/v1/decisions/batch` to native DeepSeek fast/slow/adaptive handlers instead of the unused `d1_proxy`.

---

## 4. Identified Gaps & Planned Experimental Improvements

The following gaps combine limitations explicitly noted in `arXiv:2611.16961` with practical serving concerns on `ds-sm120`:

### 4.1 Flat Escalation Price `λ` Ignores Variable CoT Length `T_i`
- **Gap:** Optimal routing under per-token discount `ρ` is `v_i > ρ · T_i_slow`, not `v_i > λ`. Replacing `T_i_slow` with a dataset average `T̄_slow` misprices every query by `ρ · (T_i_slow - T̄_slow)`—escalating too eagerly on 3,000-token rabbit holes and too rarely on 80-token sanity checks.
- **Improvement:** Add a second lightweight regression head on `[h_i, s_i]` to predict `log(T_hat_i)` using the `T_i` counts already logged during data collection, and route on **value per expected token** (`v_i / T_hat_i > ρ`).

### 4.2 Binary `0`-or-`B` Misses the "Short Think" Regime
- **Gap:** Standard HDM only chooses between `0` tokens and full thinking up to budget `B` (e.g., 4,096). Many borderline decisions resolve in 64–256 tokens.
- **Improvement:** Collect labels at three budgets (`0`, `short = 256`, `deep = 2048`) and extend the router to pick among `{fast, brief, deep}` by maximizing expected discounted utility.

### 4.3 Suboptimal Readout Layer (`-1` vs. Intermediate Layers)
- **Gap:** Table 5 of the paper shows an intermediate layer (~2/3 depth) outperformed layer `-1` by **+0.046 AUROC** on unseen categories (`0.762` vs. `0.716`), because the final layer specializes in surface next-token logits while middle-late layers encode semantic uncertainty. The paper stuck to layer `-1` only for cross-model generality.
- **Improvement:** Since we control the `ds-sm120` forward pass over all 40 layers, expose a configurable tap at **layers 26–28** (or concatenate layer 27 + layer 39 through a small bottleneck). Cost: one extra `10 KiB` copy during prefill, zero extra FLOPs.

### 4.4 Option-Code Prior & Position Bias in Fast Mode
- **Gap:** Appendix D notes that mapping options to single-token codes (`A/B/C/D`) injects token priors and slot-order biases. Content readout with PMI normalization removes token priors but adds `K` continuation passes.
- **Improvement:** For fixed-schema workloads (triage, guardrails, tool routing), run the content-free prior pass **once at startup** and subtract the cached static prior vector from fast-mode logits at zero runtime cost. Optionally add a tiny calibrated temperature/bias layer on the fast readout for high-cardinality label sets (e.g., 50+ classes).

### 4.5 CDPO Credit Assignment & Off-Policy Variance
- **Gap:** Appendix F highlights three flaws in CDPO: (1) every step in an episode receives the full episode return (weak credit assignment across long horizons), (2) per-step importance ratios bias trajectory gradients, and (3) single-shot offline rollouts re-scored at random `λ` collapse effective sample size (`ESS`).
- **Improvement:** Perform periodic on-policy refreshes (small rounds of fresh rollouts), monitor `ESS`, and add either counterfactual step branching on sampled turns or a lightweight step-level baseline instead of flat episode returns.

### 4.6 Out-of-Distribution (OOD) & Prompt-Shift Calibration Drift
- **Gap:** A small MLP fitted on one domain/template can become silently overconfident on unfamiliar inputs or modified prompt templates, under-escalating hard queries.
- **Improvement:** Apply post-hoc temperature scaling / conformal calibration on a held-out split, and pair the router with a cheap OOD detector (cosine or Mahalanobis distance of `h_i` against training centroids) that conservatively defaults to escalation when an input is out-of-distribution.

### 4.7 Prefill vs. Decode Tail-Latency Isolation
- **Gap:** Mixing 30 ms fast-mode prefills with 2,000-token slow escalations inside the same batch risks inflating System-1 p99 latency under concurrency.
- **Improvement:** Give zero-token fast readouts a priority prefill lane in the scheduler, and hand escalated requests off to the standard decode queue while preserving their GDDR7 prefix KV state.
