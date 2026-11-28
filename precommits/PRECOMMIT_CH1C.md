# PRECOMMIT — `CH-1c`: Matched-Footprint Recoil Control & 3-Seed Replication Across Two Model Families

**Committed prior to GPU execution:** 2026-11-27 (committed and pushed to `textureai/keyzone-repair` before VM launch so the precommit hash strictly precedes all experiment artifacts).

---

## Questions Resolved by `CH-1c`

1. **Matched-Footprint Recoil Separation (Rank vs. Antisymmetry):**
   In `CH-1b`, `mid_cayley(r=4)` touches $2r = 8$ active input directions ($\mathrm{col}(U)\oplus\mathrm{col}(V)$) while `mid_lora(r=4)` touches $r = 4$ input directions ($\mathrm{col}(A)$). To separate **genuine antisymmetric recoil** from a **pure active-rank footprint effect**, we run two matched-footprint comparisons in the mid key zone (`22–38%` depth):
   - **Active dim = 4:** `mid_cayley_r2` ($2r=4$) vs. `mid_lora_r4` ($r=4$).
   - **Active dim = 8:** `mid_cayley_r4` ($2r=8$) vs. `mid_lora_r8` ($r=8$).
   We also directly log the two linear-order Cayley terms on WikiText and dark memories: $\|V(U^\top h)\|/\|h\|$ vs. $\|U(V^\top h)\|/\|h\|$.

   **Precommitted classification gate (`CH1C_RECOIL_MECHANISM`):**
   - **`ANTISYMMETRIC_RECOIL_CONFIRMED`:** At BOTH matched active footprints (`dim=4`: `mid_cayley_r2` vs `mid_lora_r4`; `dim=8`: `mid_cayley_r4` vs `mid_lora_r8`), Cayley has strictly larger 3-seed mean off-task WikiText rotation angle ($\theta_{\mathrm{WT}}$ ratio $\ge 1.15\times$) AND higher 3-seed mean WikiText KL ($\ge 1.25\times$) on BOTH models, while `mid_lora_r8 / mid_lora_r4` KL ratio $< 1.25\times$.
   - **`RANK_FOOTPRINT_DOMINANT`:** `mid_lora_r8` matches `mid_cayley_r4` (within $\pm 15\%$ on both $\theta_{\mathrm{WT}}$ and WT KL) and `mid_cayley_r2` matches `mid_lora_r4` (within $\pm 15\%$).
   - **`MIXED`:** Intermediate outcome (e.g., partial rank effect plus residual antisymmetric penalty, or differs across models).

2. **3-Seed Statistical Replication of `CH-1b` (`seeds = [42, 43, 44]`):**
   Each seed draws an independent subject-disjoint split (`25` train dark mistakes, `100` eval unseen dark, `60` eval unseen non-dark, `64` replay facts, `300` eval retained facts) and independent adapter initialization across all 6 arms:
   - Core $2\times 2$ factorial: `mid_lora_r4`, `mid_cayley_r4`, `late_lora_r4`, `late_cayley_r4`.
   - Matched-footprint controls: `mid_lora_r8`, `mid_cayley_r2`.
   Controls per arm: `real`, `flipped`, `shuffled` on all 3 seeds, plus `empty` on seed 42 (verifying `kl0 < 1e-5` and `wt_kl < 1e-4` on every arm).

   **Precommitted statistical gates (3-seed mean ± SD per model):**
   - **`CH1C_MID_LOWER_COLLATERAL`:** 3-seed mean `extra_broken` (above untouched base) is lower for `mid_lora_r4` than `late_lora_r4` on all 3/3 seeds (and similarly `mid_cayley_r4 < late_cayley_r4` on 3/3 seeds).
   - **`CH1C_REAL_ABOVE_FLIPPED`:** 3-seed mean $\Delta_{\mathrm{flp}} = \text{unseen\_dark}(\text{real}) - \text{unseen\_dark}(\text{flipped}) \ge +5.0$ fixes on all 6 arms.
   - **`CH1C_EMPTY_CLEAN`:** `step0_replay_kl < 1e-5` and `empty wt_kl < 1e-4` across all 6 arms on both models.

---

## Models & Hardware

- **GPU 0 (`cuda:0`):** `Qwen/Qwen2.5-3B` ($L=36$, $d=2048$; `mid=[8..13]`, `late=[28..35]`).
- **GPU 1 (`cuda:1`):** `ibm-granite/granite-3.1-2b-base` ($L=40$, $d=2048$; `mid=[9..14]`, `late=[32..39]`).
- **Hyperparameters (identical across all 6 arms and 3 seeds):** `steps=60`, `peak_lr=1.5e-3`, 5-step warmup + cosine decay to `1e-5`, `replay_weight=2.0`, `kl_deadzone=1e-5`, exact batch-matched replay refs (`16` facts, `2` WikiText chunks).
