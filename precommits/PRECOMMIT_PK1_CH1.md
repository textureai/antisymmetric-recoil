# PRECOMMIT — `PK-1` (Depth-Gauge Alignment) & `CH-1` (Orthogonal Key-Zone Self-Repair)

**Committed:** 2026-11-27 (prior to Hyperstack launch).

---

## Part A: `PK-1` — Zero-Pair `lm_head` Gauge vs. Mid-Layer Factual Procrustes

### Models & Directed Pairs (4 pairs)
- Within-family, unequal width (`1536 ↔ 2048`, identical vocab):
  1. `Qwen/Qwen2.5-1.5B -> Qwen/Qwen2.5-3B`
  2. `Qwen/Qwen2.5-3B -> Qwen/Qwen2.5-1.5B`
- Cross-family, equal width (`2048 ↔ 2048`, different tokenizers):
  3. `ibm-granite/granite-3.1-2b-base -> Qwen/Qwen2.5-3B`
  4. `Qwen/Qwen2.5-3B -> ibm-granite/granite-3.1-2b-base`

### Protocol
- Dataset: `NeelNanda/counterfact-tracing` (deduplicated `(relation_id, subject)` where subject ends strictly before final prompt token).
- Shared recalled facts (both donor & recipient match greedy next-token `target_true`), split strictly by disjoint normalized subject: up to 1,200 train, 200 val, 300 test (paired with a different-answer test subject in the same relation).
- Layer grid: 8 fractional depths `[0.05, 0.15, 0.25, 0.30, 0.35, 0.45, 0.65, 0.85]` for both donor and recipient; select `(\ell_A^*, \ell_B^*)` maximizing validation transfer accuracy of `procrustes_frob`.
- Maps evaluated on test at `(\ell_A^*, \ell_B^*)` and along matched fractional depths:
  1. `self_swap` (ceiling)
  2. `procrustes_frob`: \(R=UV^\top\), \(s=\|\tilde{Z}_B\|_F / \|\tilde{Z}_A\|_F\)
  3. `procrustes_ls`: same \(R\), least-squares scale \(s_{\text{LS}}=\mathrm{tr}(\Sigma)/\|\tilde{Z}_A\|_F^2\)
  4. `lm_head_procrustes`: zero-pair \(R_{\text{lm}}\) fit on centered shared-vocabulary `lm_head` rows (exact surface-token matches, up to 20,000 tokens), applied with mid-layer \(\mu_A,\mu_B,s_{\text{frob}}\)
  5. `embed_procrustes`: same using `embed_tokens` rows
  6. `mknn_selected`: `procrustes_frob` at the layer pair maximizing val mutual 10-NN similarity
  7. `ctrl_shuffled_facts`: `procrustes_frob` fit on randomly permuted train pairs
  8. `ctrl_random_orth`: random orthogonal \(R_{\text{rand}}\) with matched \(\mu_A,\mu_B,s_{\text{frob}}\)
- Also report: PCA compression curve (`k in [16, 32, 64, 128, 256, 512, full]`) and gauge alignment score \(\mathrm{mean\_sv}(R_{\text{mid}}(\ell)^\top R_{\text{lm}})\) across depth.

### Precommitted Gates (`PK-1`)
- **`PK1_REPLICATION`:** `procrustes_frob >= 0.50 * self_swap` and `>= 5 * max(controls)` on `>= 3/4` directed pairs, and beats `mknn_selected` by `>= 10 pp` on `>= 3/4` pairs.
- **`PK1_SHELL`:** `procrustes_frob > procrustes_ls` on `>= 3/4` pairs with positive mean margin.
- **`PK1_GAUGE_VERDICT` (classification gate):**
  - `lm_head_procrustes / procrustes_frob >= 0.50` (median across pairs) → **`GLOBAL_GAUGE`**
  - `lm_head_procrustes / procrustes_frob < 0.20` (median) → **`DEPTH_ROTATING_GAUGE`**
  - `0.20..0.50` → **`PARTIAL_GLOBAL_GAUGE`**

---

## Part B: `CH-1` — Orthogonal Key-Zone Self-Repair (2×2 Factorial + Chantless Baseline)

### Target Model & Zones
- Model: `Qwen/Qwen2.5-3B` (`L=36`, `d=2048`, SwiGLU `intermediate_size=11008`).
- **Mid-layer key zone (`22–38%`):** layers `8..13` (6 layers).
- **Late-layer readout MLP zone (`75–100%`):** layers `28..35` (8 layers).

### Data Splits (Strictly Disjoint Normalized Subjects)
From `NeelNanda/counterfact-tracing` scored on frozen `Qwen/Qwen2.5-3B`:
- **Dark-memory definition (miss on 0-shot direct prompt):** passes 3-shot same-relation ICL OR ranks `target_true` within top-1 among up to 50 relation answers in 0-shot logits.
- Select top relations with abundant dark memories (so unseen dark memories share the relational lookup structure with the 25 training mistakes):
  - `train_mistakes`: **25** dark-memory failures (stratified across selected relations).
  - `eval_unseen_dark`: **100** disjoint-subject dark-memory failures (same relations).
  - `eval_unseen_non_dark`: **60** disjoint-subject non-dark misses (specificity control).
  - `replay_facts`: **64** known facts (used for `replay_h0` + A-GEM during training).
  - `eval_retained_facts`: **300** disjoint-subject known facts (held-out factual retention).
- **General generative retention (`eval_wikitext`):** 48 held-out 128-token chunks from `Salesforce/wikitext` (`wikitext-2-raw-v1` test); 16 disjoint chunks used in `replay_h0`.

### Experimental Arms (All Guarded by Float32 `replay_h0` KL + A-GEM Projection)
1. **`late_ffn_switch`** (Chantless baseline): STE binary gates on gated-MLP hidden activations (`down_proj` input) in layers `28..35`, hard-thresholded to exact `{0, 1}` at eval.
2. **`late_lora`**: unconstrained rank-4 residual LoRA (`Δh = B A h`) in layers `28..35`.
3. **`late_cayley`**: exact norm-preserving rank-4 Cayley orthogonal rotation (`R = (I - A/2)(I + A/2)^{-1}`, `A = U V^T - V U^T`) in layers `28..35`.
4. **`mid_lora`**: unconstrained rank-4 residual LoRA in layers `8..13`.
5. **`mid_cayley`** (proposed): exact norm-preserving rank-4 Cayley orthogonal rotation in layers `8..13`.

### Blind Controls (Run for Every Arm)
- **`base`**: untouched model.
- **`empty`**: replay-only (no mistake loss).
- **`flipped`**: same 25 mistake prompts trained toward `target_false`.
- **`shuffled`**: same 25 mistake prompts with `target_true` labels randomly permuted across the 25 prompts.

### Precommitted Gates (`CH-1`)
- **`CH1_FIXES_ABOVE_CONTROLS`:** `unseen_dark_fix_rate(real) - max(base, empty, flipped, shuffled) >= +5.0 pp` (and `>= +5` unseen dark fixes above `shuffled`).
- **`CH1_RETENTION_SAFE`:** `eval_retained_facts` retention `>= 97.0%` (`<= 3.0 pp` drop) AND `eval_wikitext` mean token `KL(base || edited) <= 0.05` nats AND WikiText top-1 agreement `>= 95.0%`.
- **`CH1_DARK_SELECTIVE`:** `unseen_dark_fix_rate > unseen_non_dark_fix_rate`.
- **`CH1_MAIN_VERDICT`:**
  - **`PASS_ORTHOGONAL_KEYZONE`:** `mid_cayley` passes `CH1_FIXES_ABOVE_CONTROLS` + `CH1_RETENTION_SAFE` AND beats both `late_ffn_switch` and `mid_lora` on net retention-adjusted score (`unseen_dark_fixed - retained_facts_broken`) with lower or matched WikiText KL.
  - **`PASS_DEPTH_DOMINANT`:** `mid_cayley` and `mid_lora` both pass `CH1_FIXES_ABOVE_CONTROLS` + `CH1_RETENTION_SAFE` and beat `late_*` arms, with `< 2` net-fix gap between Cayley and LoRA.
  - **`PARTIAL`:** Some arm passes fixes or retention, or late continuous beats mid.
  - **`FAIL`:** No arm passes both `CH1_FIXES_ABOVE_CONTROLS` and `CH1_RETENTION_SAFE`.
