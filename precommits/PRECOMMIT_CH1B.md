# PRECOMMIT — `CH-1b`: Noise-Free Orthogonal Key-Zone Self-Repair Across Two Model Families

**Committed:** 2026-11-27 (prior to Hyperstack launch; follow-up to `CH-1` in `RESULTS.md`).

---

## Motivation (Diagnosed From `CH-1`)

In `CH-1` (`Qwen/Qwen2.5-3B`, 25 dark-memory mistakes):
- Moving rank-4 continuous adapters from late readout (`28–35`) to mid key zone (`8–13`) cut broken held-out facts **2.6–3.0×** (`41→16` LoRA, `36→12` Cayley) and dropped WikiText KL by `38%` (`0.0164→0.0102`), while Chantless `late_ffn_switch` collapsed WikiText (`KL=0.430`, top-1 `70.2%`, `31.4%` rows zeroed).
- **Diagnostic catch:** The `empty` control revealed an optimizer artifact — batch-size mismatch between `precompute_base_outputs` (64/4) and training slices (16/2) produced nonzero `O(1e-4)` step-0 bf16 KL, which constant-LR `AdamW` (`lr=3e-3`) normalized into full `±3e-3` steps even with zero lesson loss (`empty` alone broke `11–19` facts and added `0.0076–0.0194` KL, hitting Cayley `2.3×` harder).

`CH-1b` eliminates that artifact cleanly and tests the exact 2×2 continuous factorial across **two model families**.

---

## Fixes Applied Identically Across All Arms

1. **Exact batch-matched replay reference:** Precompute `rf_logp` on the exact fixed 16-item replay batches and `rt_logp` on the exact fixed 2-item WikiText replay batches used during training. Assert `step0_replay_kl < 1e-5` at identity on every run.
2. **Zero-KL guard + cosine LR schedule:** If `loss_replay < 1e-5`, set `g_old = 0` (preventing AdamW normalization of machine-epsilon noise). Use `lr = 1.5e-3` with 5-step linear warmup and cosine decay to `1e-5` over `steps = 60`, `replay_weight = 2.0`.
3. **Hook geometry decomposition (recorded before `eval_wikitext_kl_exact`):** Measure on `eval_unseen_dark` and `eval_wikitext`:
   - `rel_delta_norm` (`||h1 - h0|| / ||h0||`)
   - `rel_radial_drift` (`| ||h1|| - ||h0|| | / ||h0||`)
   - `radial_energy_frac` (fraction of `Δh` energy along `h0 / ||h0||` vs. tangential)
   - `mean_angle_deg` (angular rotation of residual vectors in degrees)

---

## Design (2 Models × 4 Arms × 4 Controls, Parallel on `n3-L40x2-spot`)

- **Model 1 (`cuda:0`):** `Qwen/Qwen2.5-3B` (`L=36`, `d=2048`): `mid = [8..13]` (6 layers, `22–38%`), `late = [28..35]` (8 layers, `78–100%`).
- **Model 2 (`cuda:1`):** `ibm-granite/granite-3.1-2b-base` (`L=40`, `d=2048`): `mid = [9..14]` (6 layers, `22.5–37.5%`), `late = [32..39]` (8 layers, `80–100%`).
- **Arms (exact 2×2 continuous factorial, rank=4):** `mid_cayley`, `mid_lora`, `late_cayley`, `late_lora`.
- **Controls (per arm):** `real`, `empty`, `flipped`, `shuffled` + `base`.
- **Splits:** Strictly subject-disjoint CounterFact (`max_rows=10000`): `25` train dark mistakes, `100` eval unseen dark, `60` eval unseen non-dark, `64` replay facts, `300` eval retained facts (`150` same-rel + `150` other-rel), `16` replay + `48` eval 128-token WikiText-2 test chunks.

---

## Precommitted Gates (`CH-1b`, Scored Per Model)

1. **`CH1B_EMPTY_CLEAN` (sanity gate):** For all 4 arms, `empty` has `step0_replay_kl < 1e-5`, `wt_kl < 1e-4`, and `retained_broken <= base_broken + 1`.
2. **`CH1B_FIXES_ABOVE_CONTROLS`:** `unseen_dark_fix_rate(real) - max(base, empty, flipped, shuffled) >= +5.0 pp` AND `unseen_dark_fixed(real) - unseen_dark_fixed(shuffled) >= 5`.
3. **`CH1B_RETENTION_SAFE`:** `retained_total_acc >= 0.97` AND `wt_kl <= 0.02` AND `wt_top1_agree >= 0.96`.
4. **`CH1B_DARK_SELECTIVE`:** `unseen_dark_fix_rate > unseen_nondark_fix_rate`.
5. **Per-Model Verdict (`CH1B_MODEL_VERDICT`):**
   - **`PASS_ORTHOGONAL_KEYZONE`:** `mid_cayley` passes `FIXES` + `RETENTION_SAFE` AND beats `mid_lora`, `late_lora`, `late_cayley` on `net_gain = unseen_dark_fixed - retained_broken` with `wt_kl(mid_cayley) <= wt_kl(mid_lora) + 1e-3`.
   - **`PASS_DEPTH_DOMINANT`:** Both `mid_cayley` and `mid_lora` pass `FIXES` + `RETENTION_SAFE` and beat `late_*` on `net_gain`, with `mid_lora` matching or beating `mid_cayley`.
   - **`PASS_MID_LORA_ONLY`:** `mid_lora` passes `FIXES` + `RETENTION_SAFE` and beats `late_*`, while `mid_cayley` does not.
   - **`PARTIAL`:** Some arm passes `FIXES` or `RETENTION_SAFE`, or late beats mid.
   - **`FAIL`:** No arm passes both `FIXES` and `RETENTION_SAFE`.
