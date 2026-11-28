# Rotating Gauges and Antisymmetric Recoil

**Empirical Tests of Cross-Model Factual Alignment and Key-Zone Dark-Memory Self-Repair**  
*Texture / Anthony D'Onofrio (LUNICITY AI) — November 2026*

[**Read the Paper (PDF)**](paper/main.pdf) · [**Gate Specs**](precommits/) · [**Raw JSON Results**](results/) · [**Experiment Scripts**](scripts/)

---

## Summary

Single-seed ($s=42$) empirical tests of two recent factual-geometry proposals—[**Plato's Key**](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (cross-model mid-layer Procrustes alignment & dark memories) and [**Chantless**](https://github.com/DeusExperiments/chantless) (continual self-repair via late-MLP binary neuron switching)—evaluated with explicit gates, four blind controls (`base`, `empty`, `flipped`, `shuffled`), and direct residual geometry decomposition across `Qwen2.5-1.5B`, `Qwen2.5-3B`, and `ibm-granite/granite-3.1-2b-base`.

### Gate Outcomes & Headline Findings (Including Failures)

1. **`PK-1` (Cross-model gauge alignment) — 2 of 3 gates failed:**
   - **Failed `PK1_REPLICATION`** ($2/4$ pairs reached $\ge 0.50\times$ self-swap; $3/4$ required) and **failed `PK1_SHELL`** ($2/4$ pairs had Frobenius $>$ least-squares). With $N_{\text{train}}=425$--$468 \ll d=2048$, full-dim Procrustes is underdetermined.
   - **Passed `PARTIAL_GLOBAL_GAUGE`:** A zero-pair orthogonal map $R_{\mathrm{lm}}$ fit solely on 20,000 exact shared surface-vocabulary rows of `lm_head` (zero factual pairs) retained a median **37.1%** of full-dim transfer (**36.5%** of PCA-regularized transfer; range 17–69%, **3–7×** above shuffled/random controls), even cross-family (`Granite-3.1-2B ↔ Qwen2.5-3B`).
   - Across matched fractional depths $\ell/L \in [0.15, 0.85]$, trace alignment $\tau(\ell)$ rises from $0.023 \to 0.060$ (within Qwen) and $0.010 \to 0.032$ (cross-family); passive `mKNN` layer selection collapses to **0.0%–0.3%** cross-family transfer.

2. **`CH-1` & `CH-1b` (Key-zone self-repair) — `PARTIAL` on both models; mid layers lower collateral damage:**
   - Training a **192 KB rank-4** mid-layer adapter on 25 dark-memory mistakes (no donor LLM) unlocked **22–46/100** unseen dark memories (**+8 to +27 pp** above the `flipped`-label control, which itself unlocked 11–25/100 via generic relation-format nudging).
   - In `CH-1`, our unregularized Chantless-style STE binary switching configuration fixed `66/100` only by zeroing **31.4%** (`27,650 / 88,064`) of late FFN rows, collapsing WikiText-2 fluency (`KL = 0.430` nats, top-1 `70.2%`, PPL `18.7 → 27.2`). *(Reflects our unregularized STE config, not Chantless's tuned sparsity schedule.)*
   - In noise-free `CH-1b`, mid key-zone edits (`22–38%` depth) lowered collateral factual damage (`+2–4` vs. `+5–17` extra broken facts out of 300 above base), sweeping late edits on `Granite-3.1-2B`. However, both models scored **`PARTIAL`**: 3/4 mid runs missed the $\ge 96\%$ WikiText top-1 gate (`93.3–94.9%`), and on `Qwen2.5-3B` late layers beat mid layers on net gain (`+20–21` vs. `+12` raw; `+27–28` vs. `+19` base-adjusted). All `CH-1`/`CH-1b` counts are single-seed ($s=42$, $N=100$ dark / $N=300$ retained); multi-seed replication is needed for tight confidence intervals on small count gaps.

3. **Antisymmetric Recoil (Proposition 1) — why unconstrained LoRA beats exact Cayley rotation on fluency:**
   - Unconstrained rank-4 residual LoRA already puts **99.9%** of its update energy tangentially (`radial_energy_frac = 0.06%–0.08%`).
   - Enforcing skew-symmetric Cayley rotation ($S = UV^\top - VU^\top$) couples the write subspace $V$ back into the read operator ($v \mapsto -u$), doubling the active input subspace ($2r$ vs. $r$), inflating off-task WikiText rotation angles by **1.36–1.43×** (`1.73–1.83°` vs. `1.27–1.28°`, matching the theoretical $\sqrt{2} \approx 1.41\times$ prediction), and raising WikiText-2 KL by **1.72–1.76×** across both model families.

4. **Methodological audit (`empty` control):**
   - In `CH-1`, our blind zero-lesson `empty` control caught that bf16 batch-size mismatches (`64/4` vs. `16/2`) + constant-LR AdamW broke `11–19` facts and injected `0.0076–0.0194` nats KL at zero loss. Exact batch-matched replay + a zero-KL guard + cosine LR eliminated this completely in `CH-1b` (`empty` WT KL = `0.00000`, top-1 = `1.0000` on all 8/8 arm×model runs).

---

## Key Figures

### Cross-Model Vocabulary Gauge & Depth Alignment (`PK-1`)
![PK-1 cross-model transfer and depth alignment](paper/figures/fig1_pk1_gauge_depth.png)

### Antisymmetric Recoil: High-Dimensional Tangentiality vs. Skew-Symmetric Cayley (`CH-1b`)
![CH-1b antisymmetric recoil and radial vs tangential decomposition](paper/figures/fig4_recoil_geometry.png)

---

## Cross-Family Summary (`CH-1b`, Noise-Free 2×2 Factorial, Seed 42)

| Model / Arm | Dark (/100) | Controls (`E / F / S`) | `real − flp` | Non-Dark (/60) | Ret (`+Δbrk` vs. base) | Net (adj) | WT KL ↓ | WT Top-1 ↑ | Selectivity `d_dark / d_wt` | WT Angle | Radial `E_rad` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Granite-3.1-2B** — `mid_lora` | **46** | `0 / 19 / 15` | `+27` | 7 | `96.0%` (`+4`) | `+34` (`+42`) | **`0.00919`** | `94.7%` | **`1.13×`** | **`1.28°`** | `0.0008` |
| **Granite-3.1-2B** — `mid_cayley` | 45 | `0 / 22 / 11` | `+23` | 8 | **`96.7%` (`+2`)** | **`+35` (`+43`)** | `0.01577` | `93.3%` | `1.03×` | `1.83°` | `0.0003` |
| Granite-3.1-2B — `late_lora` | 36 | `0 / 11 / 7` | `+25` | 8 | `94.7%` (`+8`) | `+20` (`+28`) | `0.03007` | **`94.9%`** | `1.01×` | `1.06°` | `0.0010` |
| Granite-3.1-2B — `late_cayley` | 40 | `0 / 12 / 12` | `+28` | 8 | `95.7%` (`+5`) | `+27` (`+35`) | `0.02964` | `94.1%` | `1.03×` | `1.35°` | `0.0002` |
| **Qwen2.5-3B** — `mid_lora` | 22 | `1 / 11 / 1` | `+11` | 4 | **`96.7%` (`+3`)** | `+12` (`+19`) | **`0.00530`** | `96.0%` | **`2.03×`** | **`1.27°`** | `0.0006` |
| **Qwen2.5-3B** — `mid_cayley` | 22 | `1 / 14 / 3` | `+8` | **1** | **`96.7%` (`+3`)** | `+12` (`+19`) | `0.00934` | `94.9%` | `1.70×` | `1.73°` | `0.0003` |
| Qwen2.5-3B — `late_lora` | **44** | `1 / 21 / 8` | `+23` | 4 | `92.0%` (`+17`) | `+20` (`+27`) | `0.00547` | **`96.5%`** | `1.65×` | `0.84°` | `0.0004` |
| Qwen2.5-3B — `late_cayley` | 42 | `1 / 25 / 7` | `+17` | 5 | `93.0%` (`+14`) | **`+21` (`+28`)** | `0.00730` | `95.9%` | `1.47×` | `1.09°` | `0.0002` |

*(Untouched base retained `292/300` on Granite and `293/300` on Qwen; `Net` = `dark − brk`, `adj` = `dark − Δbrk`.)*

---

## Reproduction

### Regenerate all 4 paper figures from the committed JSONs (CPU, ~3 seconds)
```bash
python3 scripts/generate_figures.py
```

### Re-run the GPU experiments (1× or 2× 48 GB GPU, PyTorch + Transformers + Datasets)
```bash
# PK-1: Zero-pair lm_head gauge vs. mid-layer Procrustes (~15 min on 1x L40)
python3 scripts/pk1_depth_gauge.py --output_dir out_pk1 --device cuda:0

# CH-1: 5-arm comparison incl. unregularized STE late-FFN switches (~7 min on 1x L40)
python3 scripts/ch1_keyzone_repair.py --model_id Qwen/Qwen2.5-3B --output_dir out_ch1 --device cuda:0

# CH-1b: Noise-free 2x2 factorial across Qwen2.5-3B and Granite-3.1-2B (~5 min in parallel on 2x L40)
python3 scripts/ch1b_keyzone_repair.py --model_id Qwen/Qwen2.5-3B --tag qwen3b --output_dir out_ch1b --device cuda:0
python3 scripts/ch1b_keyzone_repair.py --model_id ibm-granite/granite-3.1-2b-base --tag granite2b --output_dir out_ch1b --device cuda:1
```

### Rebuild the PDF
```bash
cd paper && latexmk -pdf main.tex
```

---

## Citation

```bibtex
@misc{donofrio2026keyzonerepair,
  title        = {Rotating Gauges and Antisymmetric Recoil: Empirical Tests of Cross-Model Factual Alignment and Key-Zone Dark-Memory Self-Repair},
  author       = {D'Onofrio, Anthony},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://github.com/textureai/keyzone-repair}},
  note         = {Texture / LUNICITY AI}
}
```
