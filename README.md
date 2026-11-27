# Rotating Gauges and Antisymmetric Recoil

**Empirical Tests of Cross-Model Factual Alignment and Key-Zone Dark-Memory Self-Repair**  
*LUNICITY AI — November 2026*

[**Read the Paper (PDF, 12 pages)**](paper/main.pdf) · [**Precommitted Gates**](precommits/) · [**Raw JSON Results**](results/) · [**Experiment Scripts**](scripts/)

---

## Summary

We test two recent hypotheses on factual geometry in pretrained language models—[**Plato's Key**](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (cross-model mid-layer Procrustes alignment & dark memories) and [**Chantless**](https://github.com/DeusExperiments/chantless) (continual self-repair via late-MLP binary neuron switching)—under precommitted gates, matched blind controls (`base`, `empty`, `flipped`, `shuffled`), and direct geometric decomposition across three open-weight models from two families (`Qwen2.5-1.5B`, `Qwen2.5-3B`, and `ibm-granite/granite-3.1-2b-base`).

### Headline Findings

1. **Partially global, monotonically depth-rotating gauges (`PK-1`):**
   - A **zero-pair** orthogonal Procrustes map $R_{\mathrm{lm}}$ fit solely on 20,000 exact shared surface-vocabulary rows of `lm_head` (zero factual pairs) retains a median **37.1%** (range **20–73%**, **3–7×** above controls) of supervised mid-layer factual transfer—even cross-family (`Granite-3.1-2B ↔ Qwen2.5-3B`).
   - Along matched fractional depths, trace alignment $\frac{1}{d_{\min}}\mathrm{tr}(R_{\mathrm{mid}}(\ell)^\top R_{\mathrm{lm}})$ rises **monotonically** from `0.15` to `0.85` depth in **4/4** directed pairs.
   - Passive `mKNN` layer selection collapses to **0.0%–0.3%** cross-family causal transfer.

2. **Donor-free mid-layer key-zone self-repair beats late edits and late binary switching (`CH-1`, `CH-1b`):**
   - **41.3%–55.7%** of 0-shot CounterFact misses qualify as verified dark memories. Training a **192 KB rank-4** mid-layer adapter on just **25** dark-memory mistakes (no donor model) unlocks **22–46%** of unseen subject-disjoint dark memories (`8–17×` above non-dark misses).
   - **Chantless-style late-MLP binary switching** fixes `66/100` only by zeroing **31.4%** (`27,650 / 88,064`) of late FFN rows, collapsing WikiText-2 fluency (`KL = 0.430` nats, **42× worse** than mid-layer LoRA, top-1 agreement `70.2%`, PPL `18.7 → 27.2`).
   - Moving rank-4 continuous edits from late readout layers (`78–100%`) to the mid key zone (`22–38%`) preserves **98.6%–99.3%** of base-recalled facts (`+2` to `+4` extra broken out of 300), cutting collateral factual damage by **2.0–5.7×** across both model families.

3. **Antisymmetric Recoil: why unconstrained rank-4 LoRA beats exact Cayley rotation by 42–43% on WikiText KL (`CH-1b`):**
   - Direct geometric telemetry refutes the assumption that explicit orthogonal constraints are needed to protect the residual hypersphere: unconstrained rank-4 LoRA already puts **99.9%** of its update energy tangentially (`radial_energy_frac = 0.06%–0.08%`).
   - Enforcing skew-symmetric Cayley rotation ($A = UV^\top - VU^\top$) couples the write subspace $V$ back into the read operator ($v \mapsto -u$), doubling the active input footprint ($2r$ vs. $r$), lowering dark-vs-WikiText input selectivity, inflating off-task WikiText rotation angles by **1.36–1.43×** (matching the theoretical $\sqrt{2} \approx 1.41\times$ recoil prediction), and raising WikiText-2 KL by **1.72–1.76×** on both Qwen and Granite.

4. **Methodological audit (`empty` control):**
   - In `CH-1`, our blind zero-lesson `empty` control caught that bf16 batch-size mismatches (`64/4` vs. `16/2`) + constant-LR AdamW broke `11–19` facts and injected `0.0076–0.0194` nats KL even at zero loss. Exact batch-matched replay + a zero-KL guard + cosine LR eliminated this completely in `CH-1b` (`empty` WT KL = `0.00000`, top-1 = `1.0000` on all 8/8 arm×model runs).

---

## Key Figures

### Cross-Model Vocabulary Gauge & Monotone Depth Rotation (`PK-1`)
![PK-1 cross-model transfer and monotone depth rotation](paper/figures/fig1_pk1_gauge_depth.png)

### Antisymmetric Recoil: High-Dimensional Tangentiality vs. Skew-Symmetric Cayley (`CH-1b`)
![CH-1b antisymmetric recoil and radial vs tangential decomposition](paper/figures/fig4_recoil_geometry.png)

---

## Cross-Family Summary (`CH-1b`, Noise-Free 2×2 Factorial)

| Model / Arm | Unseen Dark (/100) | Controls (`E / F / S`) | Non-Dark (/60) | Retention (`vs. base`, `extra broken`) | WikiText-2 KL ↓ | WT Top-1 ↑ | Selectivity `d_dark / d_wt` | WT Angle | Radial Energy `E_rad` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Granite-3.1-2B** — `mid_lora` | **46** | `0 / 19 / 15` | **7** | `96.0%` (`98.6%`, `+4`) | **`0.00919`** | **`94.7%`** | **`1.13×`** | **`1.28°`** | `0.0008` |
| **Granite-3.1-2B** — `mid_cayley` | **45** | `0 / 22 / 11` | 8 | **`96.7%`** (`99.3%`, **`+2`**) | `0.01577` | `93.3%` | `1.03×` | `1.83°` | `0.0003` |
| Granite-3.1-2B — `late_lora` | 36 | `0 / 11 / 7` | 8 | `94.7%` (`97.3%`, `+8`) | `0.03007` | `94.9%` | `1.01×` | `1.06°` | `0.0010` |
| Granite-3.1-2B — `late_cayley` | 40 | `0 / 12 / 12` | 8 | `95.7%` (`98.3%`, `+5`) | `0.02964` | `94.1%` | `1.03×` | `1.35°` | `0.0002` |
| **Qwen2.5-3B** — `mid_lora` | **22** | `1 / 11 / 1` | 4 | **`96.7%`** (`99.0%`, **`+3`**) | **`0.00530`** | **`96.0%`** | **`2.03×`** | **`1.27°`** | `0.0006` |
| **Qwen2.5-3B** — `mid_cayley` | **22** | `1 / 14 / 3` | **1** | **`96.7%`** (`99.0%`, **`+3`**) | `0.00934` | `94.9%` | `1.70×` | `1.73°` | `0.0003` |
| Qwen2.5-3B — `late_lora` | 44 | `1 / 21 / 8` | 4 | `92.0%` (`94.2%`, `+17`) | `0.00547` | `96.5%` | `1.65×` | `0.84°` | `0.0004` |
| Qwen2.5-3B — `late_cayley` | 42 | `1 / 25 / 7` | 5 | `93.0%` (`95.2%`, `+14`) | `0.00730` | `95.9%` | `1.47×` | `1.09°` | `0.0002` |

---

## Reproduction

### Regenerate all 4 paper figures directly from the committed JSONs (CPU, ~3 seconds)
```bash
python3 scripts/generate_figures.py
```

### Re-run the GPU experiments (1× or 2× 48 GB GPU, PyTorch + Transformers + Datasets)
```bash
# PK-1: Zero-pair lm_head gauge vs. mid-layer Procrustes (~15 min on 1x L40)
python3 scripts/pk1_depth_gauge.py --output_dir out_pk1 --device cuda:0

# CH-1: 5-arm comparison incl. Chantless late-MLP binary switches (~7 min on 1x L40)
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
@misc{lunicity2026keyzonerepair,
  title        = {Rotating Gauges and Antisymmetric Recoil: Empirical Tests of Cross-Model Factual Alignment and Key-Zone Dark-Memory Self-Repair},
  author       = {{LUNICITY AI}},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://github.com/textureai/keyzone-repair}}
}
```
