#!/usr/bin/env python3
"""
CH-1d: Direct Logit-Sensitivity & Causal Term-Ablation Diagnostic for Antisymmetric Recoil.

Reuses the exact dataset mining, splits, replay batches, and training loop from
ch1c_recoil_multiseed.py across 3 independent seeds (42, 43, 44) for the 4 mid-layer arms:
  - mid_lora_r4   (d_act = 4)
  - mid_cayley_r2 (d_act = 4)
  - mid_lora_r8   (d_act = 8)
  - mid_cayley_r4 (d_act = 8)

For each trained adapter, performs two direct causal probes on held-out WikiText-2 (48 chunks):
  1. Fixed-norm directional logit sensitivity (eps = 0.025, ~1.43 deg):
     Injects equal-norm isotropic kicks strictly inside the orthonormalized learned subspaces:
       - Cayley: Q_U (columns of U), Q_V (columns of V), Q_UV, Q_rand (matched-rank random orth perp {U,V})
       - LoRA:   Q_A (read columns of A), Q_B (write columns of B^T), Q_rand (matched-rank random orth perp {A,B^T})
     and measures exact WikiText-2 KL(base || perturbed) per fixed perturbation norm.
  2. Exact causal term ablation on trained Cayley (U, V):
     Evaluates four exact modes on WikiText-2 (KL, angle, KL/deg^2) and eval_unseen_dark:
       - full_cayley : exact Woodbury R h
       - linear_both : h + (h U) V^T - (h V) U^T
       - term_vu_only: h + (h U) V^T   (output along V; -U(V^T h) ablated)
       - term_uv_only: h - (h V) U^T   (output along -U; +V(U^T h) ablated)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics as stats
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch1c_recoil_multiseed as ch1c


def log(tag: str, msg: str) -> None:
    print(f"[CH-1d:{tag} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def orthonormal_basis(mat: torch.Tensor) -> torch.Tensor:
    """Return orthonormal columns (d, r) via QR in float32."""
    Q, _ = torch.linalg.qr(mat.detach().float(), mode="reduced")
    return Q


def random_orth_perp(avoid: List[torch.Tensor], d: int, rank: int, device: torch.device, gen: torch.Generator) -> torch.Tensor:
    """Sample a random (d, rank) orthonormal basis orthogonal to the columns of `avoid`."""
    Z = torch.randn(d, rank, device=device, dtype=torch.float32, generator=gen)
    if avoid:
        C = torch.cat([a.detach().float() for a in avoid], dim=1)
        Qc, _ = torch.linalg.qr(C, mode="reduced")
        Z = Z - Qc @ (Qc.T @ Z)
    Q, _ = torch.linalg.qr(Z, mode="reduced")
    return Q


@torch.no_grad()
def precompute_ew_base_logp(model, wt_cache: dict) -> List[dict]:
    """Precompute exact base log-probs on the 48 WikiText eval chunks in batches of 8 (stored on CPU)."""
    ew_inp = wt_cache["ew_inp"]
    batches = []
    for i in range(0, len(ew_inp), 8):
        b = ew_inp[i : i + 8]
        out = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
        logp = F.log_softmax(out, dim=-1).cpu()
        batches.append({"inp": b, "base_logp_cpu": logp})
    return batches


@torch.no_grad()
def eval_fixed_norm_subspace_kl(
    model,
    layers: List[int],
    bases_per_layer: Dict[int, torch.Tensor],
    ew_batches: List[dict],
    device: torch.device,
    eps: float = 0.025,
    n_draws: int = 3,
    seed_offset: int = 0,
) -> Dict[str, float]:
    """Inject equal-norm random isotropic kicks inside bases_per_layer[l] across all mid layers,
    and measure exact held-out WikiText-2 KL(base || perturbed) and mean rotation angle."""
    kls = []
    angs = []

    for draw in range(n_draws):
        gen = torch.Generator(device=device)
        gen.manual_seed(10000 + seed_offset * 97 + draw * 13)
        angles_draw = []
        handles = []

        def make_hook(Q_l: torch.Tensor):
            r_l = Q_l.shape[1]
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    h = out[0]
                    rest = out[1:]
                    is_tup = True
                else:
                    h = out
                    rest = ()
                    is_tup = False
                orig_dtype = h.dtype
                hf = h.float()
                shape = hf.shape
                X = hf.reshape(-1, shape[-1])  # (N, d)
                Z = torch.randn(X.shape[0], r_l, device=X.device, dtype=torch.float32, generator=gen)
                D = Z @ Q_l.T  # (N, d), strictly inside span(Q_l)
                D = D / (D.norm(dim=-1, keepdim=True) + 1e-8)
                h_norm = X.norm(dim=-1, keepdim=True)
                Y = X + (eps * h_norm) * D
                cos = F.cosine_similarity(X, Y, dim=-1).clamp(-1.0, 1.0)
                angles_draw.append(float((torch.acos(cos) * (180.0 / math.pi)).mean().item()))
                h_new = Y.reshape(shape).to(orig_dtype)
                return (h_new,) + rest if is_tup else h_new
            return _hook

        for l_idx in layers:
            handles.append(model.model.layers[l_idx].register_forward_hook(make_hook(bases_per_layer[l_idx])))

        kl_sum = 0.0
        n_tok = 0
        try:
            for item in ew_batches:
                logits = model(input_ids=item["inp"], use_cache=False).logits[:, :-1, :].float()
                logp_ed = F.log_softmax(logits, dim=-1)
                logp_base = item["base_logp_cpu"].to(device)
                kl = (logp_base.exp() * (logp_base - logp_ed)).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                n_tok += int(kl.numel())
        finally:
            for h in handles:
                h.remove()

        kls.append(kl_sum / max(1, n_tok))
        angs.append(float(np.mean(angles_draw)))

    mean_kl = float(np.mean(kls))
    mean_ang = float(np.mean(angs))
    return {
        "wt_kl": round(mean_kl, 7),
        "wt_kl_sd_draws": round(float(np.std(kls)), 7),
        "mean_angle_deg": round(mean_ang, 4),
        "kl_per_deg2_x1e3": round((mean_kl * 1000.0) / max(1e-9, mean_ang * mean_ang), 5),
    }


@torch.no_grad()
def eval_cayley_term_ablation(
    model,
    tok,
    bank: ch1c.HookedAdapterBank,
    splits: dict,
    ew_batches: List[dict],
    device: torch.device,
) -> Dict[str, dict]:
    """Evaluate exact Cayley vs linearized both vs +V(U^T h) only vs -U(V^T h) only
    on held-out WikiText-2 (KL, angle, KL/deg^2) and eval_unseen_dark."""
    modes = ["full_cayley", "linear_both", "term_vu_only", "term_uv_only"]
    out_modes = {}

    for mode in modes:
        angles_wt = []
        rel_norms_wt = []
        handles = []

        def make_hook(ad: ch1c.CayleyResidualAdapter, m: str, record: List[bool]):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    h = out[0]
                    rest = out[1:]
                    is_tup = True
                else:
                    h = out
                    rest = ()
                    is_tup = False
                orig_dtype = h.dtype
                hf = h.float()
                if m == "full_cayley":
                    y = ad(h).float()
                elif m == "linear_both":
                    y = hf + (hf @ ad.U) @ ad.V.T - (hf @ ad.V) @ ad.U.T
                elif m == "term_vu_only":
                    y = hf + (hf @ ad.U) @ ad.V.T
                elif m == "term_uv_only":
                    y = hf - (hf @ ad.V) @ ad.U.T
                else:
                    raise ValueError(m)
                if record[0]:
                    X = hf.reshape(-1, hf.shape[-1])
                    Y = y.reshape(-1, y.shape[-1])
                    dh = Y - X
                    rel_norms_wt.append(float((dh.norm(dim=-1) / (X.norm(dim=-1) + 1e-8)).mean().item()))
                    cos = F.cosine_similarity(X, Y, dim=-1).clamp(-1.0, 1.0)
                    angles_wt.append(float((torch.acos(cos) * (180.0 / math.pi)).mean().item()))
                h_new = y.to(orig_dtype)
                return (h_new,) + rest if is_tup else h_new
            return _hook

        record_flag = [False]
        for l_idx in bank.layers:
            ad = bank.adapters[str(l_idx)]
            handles.append(model.model.layers[l_idx].register_forward_hook(make_hook(ad, mode, record_flag)))

        try:
            record_flag[0] = False
            ud_h, ud_n, _ = ch1c.eval_fact_accuracy(model, tok, splits["eval_unseen_dark"], device)

            record_flag[0] = True
            kl_sum = 0.0
            n_tok = 0
            for item in ew_batches:
                logits = model(input_ids=item["inp"], use_cache=False).logits[:, :-1, :].float()
                logp_ed = F.log_softmax(logits, dim=-1)
                logp_base = item["base_logp_cpu"].to(device)
                kl = (logp_base.exp() * (logp_base - logp_ed)).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                n_tok += int(kl.numel())
            wt_kl = kl_sum / max(1, n_tok)
            ang = float(np.mean(angles_wt))
            reln = float(np.mean(rel_norms_wt))
        finally:
            for h in handles:
                h.remove()

        out_modes[mode] = {
            "unseen_dark_fixed": int(ud_h),
            "unseen_dark_total": int(ud_n),
            "wt_kl": round(wt_kl, 7),
            "mean_angle_deg": round(ang, 4),
            "rel_delta_norm": round(reln, 5),
            "kl_per_deg2_x1e3": round((wt_kl * 1000.0) / max(1e-9, ang * ang), 5),
        }
    return out_modes


def train_and_probe_arm(
    model,
    tok,
    arm_name: str,
    kind: str,
    rank: int,
    layers: List[int],
    splits: dict,
    rf_batches: List[dict],
    wt_cache: dict,
    ew_batches: List[dict],
    device: torch.device,
    seed: int,
    steps: int = 60,
    peak_lr: float = 1.5e-3,
    replay_weight: float = 2.0,
    eps: float = 0.025,
) -> dict:
    """Train one mid-layer arm identically to CH-1c (real), then run directional sensitivity
    and (for Cayley) exact causal term ablation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    bank = ch1c.HookedAdapterBank(model, kind=kind, layers=layers, rank=rank).to(device)
    bank.attach(model, track_geom=False)

    params = [p for p in bank.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in params)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    train_items = splits["train_mistakes"]
    tr_inp, tr_mask, tr_lpos = ch1c.batch_pad(train_items, pad_id, device)
    tr_targets = torch.tensor([x["target_id"] for x in train_items], dtype=torch.long, device=device)

    opt = torch.optim.AdamW(params, lr=peak_lr, weight_decay=0.0)
    rt_batches = wt_cache["rt_batches"]

    for step in range(steps):
        cur_lr = ch1c.cosine_warmup_lr(step, steps, peak_lr=peak_lr, min_lr=1e-5, warmup=5)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        rf_b = rf_batches[step % len(rf_batches)]
        rf_logits = model(input_ids=rf_b["inp"], attention_mask=rf_b["mask"], use_cache=False).logits
        rf_sel = rf_logits[torch.arange(len(rf_b["lpos"]), device=device), rf_b["lpos"]].float()
        rf_logp_cur = F.log_softmax(rf_sel, dim=-1)
        rf_logp_ref = rf_b["logp"]
        kl_rf = (rf_logp_ref.exp() * (rf_logp_ref - rf_logp_cur)).sum(dim=-1).mean()

        rt_b = rt_batches[step % len(rt_batches)]
        rt_logits = model(input_ids=rt_b["inp"], use_cache=False).logits[:, :-1, :].float()
        rt_logp_cur = F.log_softmax(rt_logits, dim=-1)
        rt_logp_ref = rt_b["logp_cpu"].to(device)
        kl_rt = (rt_logp_ref.exp() * (rt_logp_ref - rt_logp_cur)).sum(dim=-1).mean()

        loss_replay = kl_rf + kl_rt
        r_val = float(loss_replay.detach().item())
        if r_val > 1e-5:
            loss_replay.backward()
            g_old = ch1c.flatten_grads(params)
        else:
            g_old = torch.zeros(total_params, device=device, dtype=torch.float32)

        opt.zero_grad(set_to_none=True)
        tr_logits = model(input_ids=tr_inp, attention_mask=tr_mask, use_cache=False).logits
        tr_sel = tr_logits[torch.arange(len(tr_lpos), device=device), tr_lpos].float()
        loss_lesson = F.cross_entropy(tr_sel, tr_targets)
        loss_lesson.backward()
        g_new = ch1c.flatten_grads(params)

        g_old_norm2 = float(torch.dot(g_old, g_old).item())
        if g_old_norm2 > 1e-12:
            dot = torch.dot(g_new, g_old)
            if dot.item() < 0.0:
                g_new = g_new - (dot / (g_old_norm2 + 1e-12)) * g_old

        g_total = g_new + replay_weight * g_old
        ch1c.set_flat_grads(params, g_total)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    # Baseline eval of this trained adapter (matches CH-1c)
    bank.attach(model, track_geom=True)
    _ = ch1c.eval_wikitext_retention(model, wt_cache)
    geom_wt = bank.summary_stats()
    wt_kl = ch1c.eval_wikitext_kl_exact(model, bank, wt_cache)
    bank.detach()

    d = model.config.hidden_size
    gen_r = torch.Generator(device=device)
    gen_r.manual_seed(seed * 1009 + rank * 37)

    subspace_sens = {}
    if kind == "cayley":
        bases_U = {l: orthonormal_basis(bank.adapters[str(l)].U) for l in layers}
        bases_V = {l: orthonormal_basis(bank.adapters[str(l)].V) for l in layers}
        bases_UV = {l: orthonormal_basis(torch.cat([bank.adapters[str(l)].U, bank.adapters[str(l)].V], dim=1)) for l in layers}
        bases_rand_r = {l: random_orth_perp([bases_U[l], bases_V[l]], d, rank, device, gen_r) for l in layers}
        u_frob = float(np.mean([bank.adapters[str(l)].U.detach().float().norm().item() for l in layers]))
        v_frob = float(np.mean([bank.adapters[str(l)].V.detach().float().norm().item() for l in layers]))

        subspace_sens["Q_U"] = eval_fixed_norm_subspace_kl(model, layers, bases_U, ew_batches, device, eps=eps, n_draws=3, seed_offset=seed * 10 + 1)
        subspace_sens["Q_V"] = eval_fixed_norm_subspace_kl(model, layers, bases_V, ew_batches, device, eps=eps, n_draws=3, seed_offset=seed * 10 + 2)
        subspace_sens["Q_UV"] = eval_fixed_norm_subspace_kl(model, layers, bases_UV, ew_batches, device, eps=eps, n_draws=3, seed_offset=seed * 10 + 3)
        subspace_sens["Q_rand"] = eval_fixed_norm_subspace_kl(model, layers, bases_rand_r, ew_batches, device, eps=eps, n_draws=5, seed_offset=seed * 10 + 4)
        subspace_sens["U_frob_mean"] = round(u_frob, 4)
        subspace_sens["V_frob_mean"] = round(v_frob, 4)

        term_ablation = eval_cayley_term_ablation(model, tok, bank, splits, ew_batches, device)
    else:
        bases_A = {l: orthonormal_basis(bank.adapters[str(l)].A) for l in layers}
        bases_B = {l: orthonormal_basis(bank.adapters[str(l)].B.T) for l in layers}
        bases_rand_r = {l: random_orth_perp([bases_A[l], bases_B[l]], d, rank, device, gen_r) for l in layers}
        a_frob = float(np.mean([bank.adapters[str(l)].A.detach().float().norm().item() for l in layers]))
        b_frob = float(np.mean([bank.adapters[str(l)].B.detach().float().norm().item() for l in layers]))

        subspace_sens["Q_A_read"] = eval_fixed_norm_subspace_kl(model, layers, bases_A, ew_batches, device, eps=eps, n_draws=3, seed_offset=seed * 10 + 5)
        subspace_sens["Q_B_write"] = eval_fixed_norm_subspace_kl(model, layers, bases_B, ew_batches, device, eps=eps, n_draws=3, seed_offset=seed * 10 + 6)
        subspace_sens["Q_rand"] = eval_fixed_norm_subspace_kl(model, layers, bases_rand_r, ew_batches, device, eps=eps, n_draws=5, seed_offset=seed * 10 + 7)
        subspace_sens["A_frob_mean"] = round(a_frob, 4)
        subspace_sens["B_frob_mean"] = round(b_frob, 4)
        term_ablation = None

    del bank, opt
    gc.collect()
    torch.cuda.empty_cache()

    ang_wt = geom_wt["mean_angle_deg"]
    return {
        "arm": arm_name,
        "kind": kind,
        "rank": rank,
        "seed": seed,
        "trained_wt_kl": round(wt_kl, 6),
        "trained_wt_ang_deg": round(ang_wt, 4),
        "trained_kl_per_deg2_x1e3": round((wt_kl * 1000.0) / max(1e-9, ang_wt * ang_wt), 4),
        "subspace_sensitivity": subspace_sens,
        "term_ablation": term_ablation,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--eps", type=float, default=0.025)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    log(args.tag, f"Loading {args.model_id} on {device} | seeds={seeds} eps={args.eps}")
    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = model.config.num_hidden_layers
    mid_start = int(round(0.22 * n_layers))
    mid_layers = list(range(mid_start, mid_start + 6))
    log(args.tag, f"L={n_layers}, d={model.config.hidden_size}, mid_layers={mid_layers}")

    pools = ch1c.mine_base_pools(model, tok, device, args.tag, max_rows=10000)
    wt_cache = ch1c.precompute_wt_cache(model, pools, device)
    ew_batches = precompute_ew_base_logp(model, wt_cache)

    arms_cfg = [
        ("mid_lora_r4", "lora", 4),
        ("mid_cayley_r2", "cayley", 2),
        ("mid_lora_r8", "lora", 8),
        ("mid_cayley_r4", "cayley", 4),
    ]

    per_seed = {}
    for seed in seeds:
        log(args.tag, f"=== SEED {seed} ===")
        splits = ch1c.sample_splits_for_seed(pools, seed=seed)
        rf_batches = ch1c.precompute_rf_batches(model, tok, splits, device)
        per_seed[str(seed)] = {}
        for arm_name, kind, rank in arms_cfg:
            res = train_and_probe_arm(
                model, tok, arm_name, kind, rank, mid_layers,
                splits, rf_batches, wt_cache, ew_batches, device, seed=seed, eps=args.eps
            )
            per_seed[str(seed)][arm_name] = res
            ss = res["subspace_sensitivity"]
            if kind == "cayley":
                ta = res["term_ablation"]
                log(
                    args.tag,
                    f"  [s={seed} {arm_name:13s}] KL(eps) Q_U={ss['Q_U']['wt_kl']*1e3:.2f} "
                    f"Q_V={ss['Q_V']['wt_kl']*1e3:.2f} Q_rand={ss['Q_rand']['wt_kl']*1e3:.2f} "
                    f"(U/rand={ss['Q_U']['wt_kl']/ss['Q_rand']['wt_kl']:.2f}x, V/rand={ss['Q_V']['wt_kl']/ss['Q_rand']['wt_kl']:.2f}x) | "
                    f"ABL full={ta['full_cayley']['wt_kl']*1e3:.2f}(dk={ta['full_cayley']['unseen_dark_fixed']}) "
                    f"lin={ta['linear_both']['wt_kl']*1e3:.2f}(dk={ta['linear_both']['unseen_dark_fixed']}) "
                    f"vu(+V)={ta['term_vu_only']['wt_kl']*1e3:.2f}(dk={ta['term_vu_only']['unseen_dark_fixed']},kpd2={ta['term_vu_only']['kl_per_deg2_x1e3']:.2f}) "
                    f"uv(-U)={ta['term_uv_only']['wt_kl']*1e3:.2f}(dk={ta['term_uv_only']['unseen_dark_fixed']},kpd2={ta['term_uv_only']['kl_per_deg2_x1e3']:.2f})"
                )
            else:
                log(
                    args.tag,
                    f"  [s={seed} {arm_name:13s}] KL(eps) Q_A={ss['Q_A_read']['wt_kl']*1e3:.2f} "
                    f"Q_B={ss['Q_B_write']['wt_kl']*1e3:.2f} Q_rand={ss['Q_rand']['wt_kl']*1e3:.2f} "
                    f"(A/rand={ss['Q_A_read']['wt_kl']/ss['Q_rand']['wt_kl']:.2f}x, B/rand={ss['Q_B_write']['wt_kl']/ss['Q_rand']['wt_kl']:.2f}x)"
                )

    def ms(vals):
        return {"mean": round(float(stats.mean(vals)), 5), "sd": round(float(stats.stdev(vals)) if len(vals) > 1 else 0.0, 5)}

    agg = {}
    for arm_name, kind, rank in arms_cfg:
        runs = [per_seed[str(s)][arm_name] for s in seeds]
        if kind == "cayley":
            agg[arm_name] = {
                "Q_U_kl_x1e3": ms([r["subspace_sensitivity"]["Q_U"]["wt_kl"] * 1e3 for r in runs]),
                "Q_V_kl_x1e3": ms([r["subspace_sensitivity"]["Q_V"]["wt_kl"] * 1e3 for r in runs]),
                "Q_UV_kl_x1e3": ms([r["subspace_sensitivity"]["Q_UV"]["wt_kl"] * 1e3 for r in runs]),
                "Q_rand_kl_x1e3": ms([r["subspace_sensitivity"]["Q_rand"]["wt_kl"] * 1e3 for r in runs]),
                "U_over_rand": ms([r["subspace_sensitivity"]["Q_U"]["wt_kl"] / r["subspace_sensitivity"]["Q_rand"]["wt_kl"] for r in runs]),
                "V_over_rand": ms([r["subspace_sensitivity"]["Q_V"]["wt_kl"] / r["subspace_sensitivity"]["Q_rand"]["wt_kl"] for r in runs]),
                "U_over_V": ms([r["subspace_sensitivity"]["Q_U"]["wt_kl"] / r["subspace_sensitivity"]["Q_V"]["wt_kl"] for r in runs]),
                "ablation": {
                    m: {
                        "wt_kl_x1e3": ms([r["term_ablation"][m]["wt_kl"] * 1e3 for r in runs]),
                        "ang_deg": ms([r["term_ablation"][m]["mean_angle_deg"] for r in runs]),
                        "kl_per_deg2_x1e3": ms([r["term_ablation"][m]["kl_per_deg2_x1e3"] for r in runs]),
                        "unseen_dark_fixed": ms([r["term_ablation"][m]["unseen_dark_fixed"] for r in runs]),
                    }
                    for m in ["full_cayley", "linear_both", "term_vu_only", "term_uv_only"]
                },
            }
        else:
            agg[arm_name] = {
                "Q_A_kl_x1e3": ms([r["subspace_sensitivity"]["Q_A_read"]["wt_kl"] * 1e3 for r in runs]),
                "Q_B_kl_x1e3": ms([r["subspace_sensitivity"]["Q_B_write"]["wt_kl"] * 1e3 for r in runs]),
                "Q_rand_kl_x1e3": ms([r["subspace_sensitivity"]["Q_rand"]["wt_kl"] * 1e3 for r in runs]),
                "A_over_rand": ms([r["subspace_sensitivity"]["Q_A_read"]["wt_kl"] / r["subspace_sensitivity"]["Q_rand"]["wt_kl"] for r in runs]),
                "B_over_rand": ms([r["subspace_sensitivity"]["Q_B_write"]["wt_kl"] / r["subspace_sensitivity"]["Q_rand"]["wt_kl"] for r in runs]),
                "B_over_A": ms([r["subspace_sensitivity"]["Q_B_write"]["wt_kl"] / r["subspace_sensitivity"]["Q_A_read"]["wt_kl"] for r in runs]),
            }

    elapsed = round(time.time() - t0, 2)
    summary = {
        "experiment": "CH-1d",
        "tag": args.tag,
        "model_id": args.model_id,
        "elapsed_sec": elapsed,
        "seeds": seeds,
        "eps": args.eps,
        "mid_layers": mid_layers,
        "aggregate": agg,
        "per_seed": per_seed,
    }
    (out_dir / f"ch1d_{args.tag}_summary.json").write_text(json.dumps(summary, indent=2))

    lines = [
        f"experiment=CH-1d",
        f"tag={args.tag}",
        f"model_id={args.model_id}",
        f"elapsed_sec={elapsed}",
    ]
    for arm_name, kind, _ in arms_cfg:
        a = agg[arm_name]
        if kind == "cayley":
            ab = a["ablation"]
            lines.append(
                f"{arm_name}: U/rand={a['U_over_rand']['mean']:.2f}±{a['U_over_rand']['sd']:.2f}x "
                f"V/rand={a['V_over_rand']['mean']:.2f}±{a['V_over_rand']['sd']:.2f}x | "
                f"full_kl={ab['full_cayley']['wt_kl_x1e3']['mean']:.2f} "
                f"vu_kl={ab['term_vu_only']['wt_kl_x1e3']['mean']:.2f}(dk={ab['term_vu_only']['unseen_dark_fixed']['mean']:.1f},kpd2={ab['term_vu_only']['kl_per_deg2_x1e3']['mean']:.2f}) "
                f"uv_kl={ab['term_uv_only']['wt_kl_x1e3']['mean']:.2f}(dk={ab['term_uv_only']['unseen_dark_fixed']['mean']:.1f},kpd2={ab['term_uv_only']['kl_per_deg2_x1e3']['mean']:.2f})"
            )
        else:
            lines.append(
                f"{arm_name}: A/rand={a['A_over_rand']['mean']:.2f}±{a['A_over_rand']['sd']:.2f}x "
                f"B/rand={a['B_over_rand']['mean']:.2f}±{a['B_over_rand']['sd']:.2f}x "
                f"B/A={a['B_over_A']['mean']:.2f}±{a['B_over_A']['sd']:.2f}x"
            )
    lines.append("ALL_DONE")
    (out_dir / f"CH1D_{args.tag}_MANIFEST.txt").write_text("\n".join(lines) + "\n")
    log(args.tag, f"DONE in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
