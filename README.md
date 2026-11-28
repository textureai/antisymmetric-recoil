# Antisymmetric Recoil in Low-Rank Factual Editing

**with Empirical Tests of Plato's Key and Chantless**  
*Texture / Anthony D'Onofrio (LUNICITY AI) — November 2026*

[**Read the Paper (PDF)**](paper/main.pdf) · [**Precommit & Gate Specs**](precommits/) · [**Raw JSON Results**](results/) · [**Experiment Scripts**](scripts/)

---

## Summary

Orthogonal parameterizations such as skew-symmetric Cayley rotations are widely motivated as norm-preserving alternatives to LoRA for protecting pretrained geometry during targeted edits. Across three open-weight base models from two families (`Qwen2.5-1.5B`, `Qwen2.5-3B`, and `ibm-granite/granite-3.1-2b-base`), we find the opposite for surgical factual editing—and prove why via a **publicly pre-registered matched-footprint, 3-seed control (`CH-1c`, commit [`879dbbd`](https://github.com/textureai/antisymmetric-recoil/tree/precommit-ch1c), tag `precommit-ch1c`, pushed strictly prior to GPU launch)**:

### Headline Findings & Upfront Gate Outcomes (Including Failures)

1. **Antisymmetric Recoil (`CH-1c`) — `ANTISYMMETRIC_RECOIL_CONFIRMED` on both families (6/6 model × seed pairs):**
   - In high dimension ($r \ll d=2048$), unconstrained low-rank LoRA is already **99.9% tangential** ($E_{\mathrm{rad}} = 0.04\%\text{--}0.11\%$), leaving almost no radial distortion for exact orthogonality to remove.
   - Enforcing skew-symmetry ($S = UV^\top - VU^\top$) locks the write subspace $V$ back into the read operator via the conjugate recoil term $-U(V^\top h)$.
   - **Ruling out the $2r$-vs.-$r$ active-rank confounder:** Even at **matched active input dimension** (and *half* the parameters of LoRA!), Cayley inflates off-task WikiText-2 KL by **2.88×** (Qwen) / **2.29×** (Granite) at $d_{\mathrm{act}}=4$ (`Cayley r=2` vs. `LoRA r=4`), and by **1.85×** (Qwen) / **1.60×** (Granite) at $d_{\mathrm{act}}=8$ (`Cayley r=4` vs. `LoRA r=8`), with **1.21–1.42×** wider off-task rotation angles across 6/6 seeds.
   - Doubling unconstrained LoRA rank ($r=4\to 8$, $d_{\mathrm{act}}=4\to 8$) instead leaves WikiText-2 KL flat or **lower** (**0.92×** Qwen, **1.07×** Granite) while raising dark-memory fixes.
   - Direct activation measurements confirm that Cayley's two linear-order conjugate terms match closely in norm (**balance `0.86–0.96`** across all 6 Cayley arms).
   - **Why KL rises faster than angle (`CH-1d`):** At fixed perturbation norm ($\varepsilon=0.025 \approx 1.43^\circ$), raw subspace sensitivity along $Q_U, Q_V, Q_A, Q_B$ is only `1.04–1.20×` random (`38.5–50.3 × 10⁻³` nats KL), whereas trained LoRA achieves **4.3–7.6× lower `KL/deg²`** via coordinated cross-layer replay suppression. Exact causal term ablation on trained Cayley shows the working edit half $-U(V^\top h)$ drives **66–81%** of dark-memory repairs (`19.7–36.3/100`), while its dead-weight conjugate $+V(U^\top h)$ fixes only **6.3–7.0/100** yet *alone* inflicts **7.7–17.6 × 10⁻³ nats** of WikiText-2 KL—eroding replay suppression and pushing `KL/deg²` up to **2.06×** LoRA on Qwen `d=4`.

2. **Dark-Memory Self-Repair across Depth & 3 Seeds (`CH-1`, `CH-1b`, `CH-1c`) — *"late layers edit harder, mid layers edit cleaner"*:**
   - Training a **192–384 KB** mid-layer LoRA adapter on 25 dark-memory mistakes (zero donor LLM) unlocks **32.3–36.3/100** unseen dark memories on `Qwen2.5-3B` and **46.0–49.0/100** on `Granite-3.1-2B` (3-seed means; **+18.3 to +24.3 pp** above `flipped` for mid-layer LoRA; all 6/6 arms per model beat `flipped`, ranging `+7.0` to `+30.0 pp`).
   - Mid-layer edits (`22–38%` depth) cut collateral broken facts relative to late layers (`78–100%`) on **11/12** paired model × arm × seed runs (**6/6** for LoRA: `+3.3±2.5` vs. `+12.7±3.8` Qwen; `+7.3±3.1` vs. `+12.7±5.0` Granite; **5/6** for Cayley, missing strict 3/3 on Granite). Note that Granite `mid_lora_r4` (`95.7%` retention, `95.0%` top-1) still sits below the stricter `CH-1b` thresholds (`97%` / `96%`). Conversely, late layers achieve larger answer-specific margins above `flipped` on both models (`+25.0` to `+30.0 pp`) and fix more dark memories on `Qwen2.5-3B` (`52.0±6.9` vs. `32.3±10.0`).
   - In `CH-1`, our unregularized [**Chantless**](https://github.com/DeusExperiments/chantless)-style STE binary switching baseline fixed `66/100` only by zeroing **31.4%** (`27,650 / 88,064`) of late FFN rows, collapsing WikiText-2 fluency (`KL = 0.430` nats, top-1 `70.2%`). *(Reflects our unregularized STE config, not Chantless's tuned sparsity schedule.)*
   - **Blind `empty`-control audit:** In `CH-1`, unmatched bf16 replay batch sizes + constant-LR AdamW broke `11–19` facts at zero lesson loss. Exact batch parity + a zero-KL guard + cosine LR eliminated this completely across all **20/20** `CH-1b` + `CH-1c` `empty` checks (`KL = 0.00000`, `0` extra broken facts).

3. **Plato's Key Stress Test (`PK-1`) — 2 of 3 gates failed:**
   - Testing [**Plato's Key**](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) at $N_{\text{train}}=425\text{--}468 \ll d=2048$: **failed `PK1_REPLICATION`** ($2/4$ pairs $\ge 0.50\times$ self-swap) and **failed `PK1_SHELL`** ($2/4$ Frob $>$ LS).
   - **Passed `PARTIAL_GLOBAL_GAUGE`:** A zero-pair orthogonal map $R_{\mathrm{lm}}$ fit solely on 20,000 exact shared surface-vocabulary rows of `lm_head` retained a median **37.1%** of full-dim (**36.5%** of best-PCA) supervised transfer (**3–7×** above shuffled/random controls), while passive `mKNN` layer selection collapsed to **0.0–0.3%** cross-family.

---

## Key Figures

### Antisymmetric Recoil at Matched Active Input Dimension (`CH-1c`, 3 Seeds)
![CH-1c matched-footprint antisymmetric recoil and direct conjugate verification](paper/figures/fig1_antisymmetric_recoil.png)

### 3-Seed Cross-Family Dark-Memory Self-Repair (`CH-1c`)
![CH-1c 3-seed cross-family dark-memory repair and WikiText fluency](paper/figures/fig3_ch1c_3seed_repair.png)

---

## Matched-Footprint Recoil Table (`CH-1c`, Seeds `42, 43, 44`)

| Comparison | Active Input Dim | Qwen2.5-3B Angle | Qwen2.5-3B WT KL | Granite-3.1-2B Angle | Granite-3.1-2B WT KL |
|---|---:|---:|---:|---:|---:|
| **Matched $d_{\mathrm{act}}=4$:** `mid_cayley_r2` / `mid_lora_r4` | 4 vs. 4 | **1.21 ± 0.05×** | **2.88×** (`3.02±1.10×`) | **1.42 ± 0.01×** | **2.29×** (`2.30±0.14×`) |
| **Matched $d_{\mathrm{act}}=8$:** `mid_cayley_r4` / `mid_lora_r8` | 8 vs. 8 | **1.25 ± 0.02×** | **1.85×** (`1.84±0.10×`) | **1.23 ± 0.01×** | **1.60×** (`1.62±0.24×`) |
| **Pure rank control:** `mid_lora_r8` / `mid_lora_r4` | 8 vs. 4 | 1.06 ± 0.08× | **0.92×** (`0.95±0.17×`) | 1.15 ± 0.03× | 1.07× (`1.07±0.07×`) |

## 3-Seed Self-Repair Summary (`CH-1c`, Mean ± SD over Seeds `42, 43, 44`)

| Model / Arm | `d_act` (Size) | Dark (/100) | `real − flp` | Shuf | Extra Brk (/300) | Ret (%) | WT KL (×10⁻³) ↓ | WT Top-1 (%) ↑ | WT Angle | Radial `E_rad` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen** `mid_lora_r4` | 4 (192 KB) | `32.3±10.0` | `+18.3±7.5` | `7.3±5.5` | **`+3.3±2.5`** | **`97.1±0.5`** | `5.22±1.22` | `96.0±0.2` | `1.31±0.11°` | `0.0006` |
| **Qwen** `mid_cayley_r2` | 4 (96 KB) | `27.7±7.8` | `+7.0±7.5` | `9.7±6.1` | `+4.7±4.0` | `96.7±0.7` | `15.05±3.02` | `94.2±0.6` | `1.59±0.17°` | `0.0003` |
| **Qwen** `mid_lora_r8` | 8 (384 KB) | `36.3±12.9` | `+19.7±13.6` | `7.7±5.5` | `+5.7±0.6` | `96.3±0.6` | **`4.81±0.34`** | **`96.3±0.1`** | `1.39±0.02°` | `0.0006` |
| **Qwen** `mid_cayley_r4` | 8 (192 KB) | `30.0±8.5` | `+13.3±7.6` | `12.0±8.2` | `+4.7±2.1` | `96.7±0.0` | `8.89±1.10` | `94.9±0.2` | `1.73±0.04°` | `0.0003` |
| Qwen `late_lora_r4` | 4 (256 KB) | **`52.0±6.9`** | **`+28.0±6.2`** | `8.7±0.6` | `+12.7±3.8` | `94.0±1.9` | `7.03±1.59` | `96.1±0.3` | `0.86±0.02°` | `0.0004` |
| Qwen `late_cayley_r4` | 8 (256 KB) | `51.0±8.2` | `+25.0±8.0` | `10.7±3.5` | `+13.0±1.0` | `93.9±0.8` | `8.33±0.95` | `95.6±0.2` | `1.12±0.02°` | `0.0002` |
| **Granite** `mid_lora_r4` | 4 (192 KB) | `46.0±5.0` | `+21.7±9.2` | `15.0±3.0` | `+7.3±3.1` | `95.7±0.3` | **`8.89±0.97`** | `95.0±0.6` | `1.25±0.03°` | `0.0008` |
| **Granite** `mid_cayley_r2` | 4 (96 KB) | `45.0±8.2` | `+19.0±3.6` | `16.3±4.5` | `+8.3±6.1` | `95.3±1.5` | `20.32±1.08` | `92.7±0.1` | `1.78±0.04°` | `0.0004` |
| **Granite** `mid_lora_r8` | 8 (384 KB) | **`49.0±4.6`** | `+24.3±4.0` | `15.7±2.5` | **`+5.0±5.0`** | **`96.4±1.0`** | `9.52±1.55` | **`95.0±0.5`** | `1.44±0.05°` | `0.0011` |
| **Granite** `mid_cayley_r4` | 8 (192 KB) | `46.0±2.6` | `+20.0±2.6` | `15.3±3.8` | `+7.3±6.8` | `95.7±1.7` | `15.19±0.55` | `93.6±0.3` | `1.78±0.06°` | `0.0003` |
| Granite `late_lora_r4` | 4 (256 KB) | `44.0±6.9` | `+28.3±4.2` | `8.0±1.0` | `+12.7±5.0` | `93.9±1.1` | `23.25±10.26` | `95.0±0.5` | `1.07±0.02°` | `0.0010` |
| Granite `late_cayley_r4` | 8 (256 KB) | `45.7±6.0` | **`+30.0±7.2`** | `12.0±3.0` | `+10.7±4.9` | `94.6±1.0` | `23.08±9.82` | `94.5±0.4` | `1.38±0.06°` | `0.0002` |

---

## Reproduction

### Regenerate all 4 paper figures from committed JSONs (CPU, ~3 seconds)
```bash
python3 scripts/generate_figures.py
```

### Re-run the GPU experiments (1× or 2× 48 GB GPU, PyTorch + Transformers + Datasets)
```bash
# CH-1c (pre-registered at commit 879dbbd / tag precommit-ch1c):
# Matched-footprint recoil controls + 3-seed replication (~15 min in parallel on 2x L40)
python3 scripts/ch1c_recoil_multiseed.py --model_id Qwen/Qwen2.5-3B --tag qwen3b --output_dir out_ch1c --device cuda:0 --seeds 42,43,44
python3 scripts/ch1c_recoil_multiseed.py --model_id ibm-granite/granite-3.1-2b-base --tag granite2b --output_dir out_ch1c --device cuda:1 --seeds 42,43,44

# PK-1: Zero-pair lm_head gauge vs. mid-layer Procrustes (~15 min on 1x L40)
python3 scripts/pk1_depth_gauge.py --output_dir out_pk1 --device cuda:0

# CH-1: 5-arm comparison incl. unregularized STE late-FFN switches (~7 min on 1x L40)
python3 scripts/ch1_keyzone_repair.py --model_id Qwen/Qwen2.5-3B --output_dir out_ch1 --device cuda:0

# CH-1b: Single-seed noise-free 2x2 factorial (~5 min in parallel on 2x L40)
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
@misc{donofrio2026antisymmetricrecoil,
  title        = {Antisymmetric Recoil in Low-Rank Factual Editing, with Empirical Tests of Plato's Key and Chantless},
  author       = {D'Onofrio, Anthony},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://github.com/textureai/antisymmetric-recoil}},
  note         = {Texture / LUNICITY AI}
}
```
