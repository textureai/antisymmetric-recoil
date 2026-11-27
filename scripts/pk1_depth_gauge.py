#!/usr/bin/env python3
"""
PK-1: Depth-Gauge Alignment Test (Plato's Key vs. Zero-Pair lm_head Procrustes).

Tests across 4 directed model pairs (within-family unequal-width & cross-family equal-width):
  1. Qwen/Qwen2.5-1.5B <-> Qwen/Qwen2.5-3B
  2. ibm-granite/granite-3.1-2b-base <-> Qwen/Qwen2.5-3B

Measures:
  - Self-swap ceiling
  - Supervised mid-layer Procrustes + Frobenius spread scale (Plato's Key)
  - Supervised mid-layer Procrustes + least-squares scale (shell ablation)
  - Zero-pair lm_head-anchored Procrustes (and embed_tokens Procrustes)
  - Passive mKNN-selected layer pair vs. causal transfer-selected layer pair
  - Controls: shuffled training pairs, random orthogonal rotation
  - Depth profile of gauge alignment between R_mid(ell) and R_lm_head
  - PCA compression curve k in [16, 32, 64, 128, 256, 512, full]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


FRAC_DEPTHS = [0.05, 0.15, 0.25, 0.30, 0.35, 0.45, 0.65, 0.85]
PCA_KS = [16, 32, 64, 128, 256, 512]


def log(msg: str) -> None:
    print(f"[PK-1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def layer_indices(num_layers: int, fracs: List[float]) -> List[int]:
    idxs = []
    for f in fracs:
        idx = int(round(f * (num_layers - 1)))
        idx = max(0, min(num_layers - 1, idx))
        if idx not in idxs:
            idxs.append(idx)
    return idxs


def prepare_counterfact_facts(max_rows: int = 8000) -> List[dict]:
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train")
    seen = set()
    by_rel: Dict[str, List[dict]] = defaultdict(list)
    for row in ds.select(range(min(max_rows, len(ds)))):
        rel = str(row["relation_id"])
        subj = str(row["subject"]).strip()
        prompt = str(row["prompt"])
        target = str(row["target_true"]).strip()
        if not subj or not target or not prompt:
            continue
        key = (rel, subj.lower())
        if key in seen:
            continue
        pref = str(row.get("relation_prefix", ""))
        start = prompt.find(subj, max(0, len(pref) - 2))
        if start < 0:
            start = prompt.find(subj)
        if start < 0:
            continue
        end = start + len(subj)
        if end >= len(prompt) - 1:
            # Need at least some suffix after subject so last subject token < final prompt token
            continue
        seen.add(key)
        by_rel[rel].append({
            "relation_id": rel,
            "subject": subj,
            "subject_norm": subj.lower(),
            "prompt": prompt,
            "subj_char_start": start,
            "subj_char_end": end,
            "target_true": " " + target,
            "target_norm": target.lower(),
        })
    facts = []
    for rel, items in sorted(by_rel.items(), key=lambda kv: -len(kv[1])):
        if len(items) >= 40:
            facts.extend(items)
    log(f"Prepared {len(facts)} clean CounterFact rows across {len([r for r, v in by_rel.items() if len(v) >= 40])} relations.")
    return facts


def tokenize_facts_for_model(facts: List[dict], tok) -> Tuple[List[dict], List[int]]:
    valid = []
    keep_indices = []
    for idx, f in enumerate(facts):
        enc = tok(f["prompt"], add_special_tokens=True, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        if len(ids) < 3 or len(ids) > 96:
            continue
        # Find last token overlapping [subj_char_start, subj_char_end)
        t_subj = -1
        for ti, (s, e) in enumerate(offs):
            if e > f["subj_char_start"] and s < f["subj_char_end"]:
                t_subj = ti
        if t_subj < 0 or t_subj >= len(ids) - 1:
            continue
        tgt_ids = tok.encode(f["target_true"], add_special_tokens=False)
        if not tgt_ids:
            continue
        item = dict(f)
        item["input_ids"] = ids
        item["t_subj"] = t_subj
        item["target_id"] = tgt_ids[0]
        valid.append(item)
        keep_indices.append(idx)
    return valid, keep_indices


@torch.no_grad()
def screen_model_recall(
    model, tok, facts: List[dict], device: torch.device, batch_size: int = 64
) -> Tuple[List[int], Dict[int, dict]]:
    """Return global indices of facts that this model recalls 0-shot (greedy top-1 == target_id)."""
    valid, orig_idxs = tokenize_facts_for_model(facts, tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    recalled_global = []
    meta_by_global: Dict[int, dict] = {}
    for start in range(0, len(valid), batch_size):
        batch = valid[start : start + batch_size]
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        last_pos = []
        for bi, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[bi, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn_mask[bi, :L] = 1
            last_pos.append(L - 1)
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits = out.logits
        pos_t = torch.tensor(last_pos, device=device)
        preds = logits[torch.arange(len(batch), device=device), pos_t].argmax(dim=-1).cpu().tolist()
        for bi, (x, pred) in enumerate(zip(batch, preds)):
            gidx = orig_idxs[start + bi]
            if pred == x["target_id"]:
                recalled_global.append(gidx)
                meta_by_global[gidx] = x
    return recalled_global, meta_by_global


@torch.no_grad()
def extract_keys_at_layers(
    model, tok, items: List[dict], layers: List[int], device: torch.device, batch_size: int = 32
) -> Dict[int, torch.Tensor]:
    """Extract float32 hidden state at layer output `l` at each item's `t_subj`."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    d = model.config.hidden_size
    N = len(items)
    store = {l: torch.empty((N, d), dtype=torch.float32) for l in layers}
    for start in range(0, N, batch_size):
        batch = items[start : start + batch_size]
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        t_subjs = []
        for bi, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[bi, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn_mask[bi, :L] = 1
            t_subjs.append(x["t_subj"])
        out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states  # hs[0] = embed, hs[l+1] = output of layers[l]
        b_idx = torch.arange(len(batch), device=device)
        t_idx = torch.tensor(t_subjs, device=device)
        for l in layers:
            store[l][start : start + len(batch)] = hs[l + 1][b_idx, t_idx].float().cpu()
    return store


@torch.no_grad()
def eval_swap_accuracy(
    model,
    tok,
    recipient_items: List[dict],
    donor_target_ids: List[int],
    replacement_vecs: torch.Tensor,  # (N, d_B) float32 on CPU
    layer_B: int,
    device: torch.device,
    batch_size: int = 32,
) -> float:
    """Swap replacement_vecs[i] into recipient_items[i] at layer_B output, position t_subj."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    N = len(recipient_items)
    hits = 0
    for start in range(0, N, batch_size):
        batch = recipient_items[start : start + batch_size]
        reps = replacement_vecs[start : start + len(batch)].to(device=device, dtype=model.dtype)
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        t_subjs = []
        last_pos = []
        for bi, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[bi, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn_mask[bi, :L] = 1
            t_subjs.append(x["t_subj"])
            last_pos.append(L - 1)
        b_idx = torch.arange(len(batch), device=device)
        t_idx = torch.tensor(t_subjs, device=device)

        def hook_fn(_module, _inp, output):
            if isinstance(output, tuple):
                h = output[0].clone()
                h[b_idx, t_idx] = reps
                return (h,) + output[1:]
            h = output.clone()
            h[b_idx, t_idx] = reps
            return h

        handle = model.model.layers[layer_B].register_forward_hook(hook_fn)
        try:
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        finally:
            handle.remove()
        pos_t = torch.tensor(last_pos, device=device)
        preds = out.logits[b_idx, pos_t].argmax(dim=-1).cpu().tolist()
        for bi, pred in enumerate(preds):
            if pred == donor_target_ids[start + bi]:
                hits += 1
    return hits / max(1, N)


def fit_procrustes(Z_A: torch.Tensor, Z_B: torch.Tensor) -> dict:
    """Closed-form orthogonal Procrustes with Frobenius and least-squares scales (float64)."""
    Za = Z_A.double()
    Zb = Z_B.double()
    mu_A = Za.mean(dim=0)
    mu_B = Zb.mean(dim=0)
    Za_c = Za - mu_A
    Zb_c = Zb - mu_B
    C = Zb_c.T @ Za_c  # (d_B, d_A)
    U, S, Vh = torch.linalg.svd(C, full_matrices=False)
    R = U @ Vh  # (d_B, d_A)
    norm_a = torch.linalg.norm(Za_c).item()
    norm_b = torch.linalg.norm(Zb_c).item()
    s_frob = norm_b / (norm_a + 1e-12)
    s_ls = S.sum().item() / (norm_a * norm_a + 1e-12)
    return {
        "R": R.float(),
        "mu_A": mu_A.float(),
        "mu_B": mu_B.float(),
        "s_frob": float(s_frob),
        "s_ls": float(s_ls),
    }


def apply_map(Z_A: torch.Tensor, R: torch.Tensor, mu_A: torch.Tensor, mu_B: torch.Tensor, s: float) -> torch.Tensor:
    return mu_B + s * ((Z_A - mu_A) @ R.T)


def fit_pca_procrustes(Z_A_tr: torch.Tensor, Z_B_tr: torch.Tensor, Z_A_te: torch.Tensor, k: int) -> torch.Tensor:
    """Plato's Key PCA compression: top-k PCs per model, remaining recipient PCs set to training mean."""
    Za = Z_A_tr.double()
    Zb = Z_B_tr.double()
    mu_A = Za.mean(0)
    mu_B = Zb.mean(0)
    Za_c = Za - mu_A
    Zb_c = Zb - mu_B
    # Thin SVD on centered train matrices
    _, _, Vha = torch.linalg.svd(Za_c, full_matrices=False)
    _, _, Vhb = torch.linalg.svd(Zb_c, full_matrices=False)
    k_eff = min(k, Vha.shape[0], Vhb.shape[0])
    Pa = Vha[:k_eff].T  # (d_A, k)
    Pb = Vhb[:k_eff].T  # (d_B, k)
    Za_k = Za_c @ Pa    # (N, k)
    Zb_k = Zb_c @ Pb    # (N, k)
    U, _, Vh = torch.linalg.svd(Zb_k.T @ Za_k, full_matrices=False)
    R_k = U @ Vh        # (k, k)
    s_k = (torch.linalg.norm(Zb_k) / (torch.linalg.norm(Za_k) + 1e-12)).item()
    z_te_k = (Z_A_te.double() - mu_A) @ Pa
    z_hat_k = s_k * (z_te_k @ R_k.T)
    z_hat = mu_B + z_hat_k @ Pb.T
    return z_hat.float()


def compute_mknn(Z_A: torch.Tensor, Z_B: torch.Tensor, k: int = 10) -> float:
    """Mutual k-NN cosine similarity (PRH primary metric)."""
    A = Z_A.float()
    B = Z_B.float()
    A = A / (A.norm(dim=-1, keepdim=True) + 1e-12)
    B = B / (B.norm(dim=-1, keepdim=True) + 1e-12)
    sim_A = A @ A.T
    sim_B = B @ B.T
    sim_A.fill_diagonal_(-1e9)
    sim_B.fill_diagonal_(-1e9)
    k_eff = min(k, A.shape[0] - 1)
    nn_A = sim_A.topk(k_eff, dim=-1).indices.cpu().numpy()
    nn_B = sim_B.topk(k_eff, dim=-1).indices.cpu().numpy()
    overlaps = [len(set(nn_A[i]).intersection(set(nn_B[i]))) / k_eff for i in range(A.shape[0])]
    return float(np.mean(overlaps))


def shared_vocab_indices(tok_A, tok_B, max_tokens: int = 20000) -> Tuple[List[int], List[int]]:
    """Match exact single-token surface strings across two tokenizers."""
    if tok_A.get_vocab() == tok_B.get_vocab():
        spec = set(tok_A.all_special_ids)
        ids = [i for i in range(min(len(tok_A), 50000)) if i not in spec][:max_tokens]
        return ids, ids

    def build_map(tok):
        spec = set(tok.all_special_ids)
        m = {}
        vocab_size = len(tok)
        for i in range(vocab_size):
            if i in spec:
                continue
            s = tok.decode([i])
            if not s or "\ufffd" in s:
                continue
            if s not in m:
                m[s] = i
        return m

    mA = build_map(tok_A)
    mB = build_map(tok_B)
    common = sorted(set(mA.keys()).intersection(mB.keys()), key=lambda s: (mA[s] + mB[s], s))
    common = common[:max_tokens]
    return [mA[s] for s in common], [mB[s] for s in common]


def build_swap_pairs(items: List[dict], rng: np.random.Generator) -> Tuple[List[dict], List[int], List[int]]:
    """For each recipient item i, pick a donor item j in the SAME relation with a DIFFERENT target_norm."""
    by_rel: Dict[str, List[int]] = defaultdict(list)
    for i, x in enumerate(items):
        by_rel[x["relation_id"]].append(i)
    rec_items = []
    donor_indices = []
    donor_target_ids = []
    for i, x in enumerate(items):
        cands = [j for j in by_rel[x["relation_id"]] if items[j]["target_norm"] != x["target_norm"]]
        if not cands:
            continue
        j = int(rng.choice(cands))
        rec_items.append(x)
        donor_indices.append(j)
        donor_target_ids.append(items[j]["target_id"])
    return rec_items, donor_indices, donor_target_ids


def gauge_alignment_stats(R1: torch.Tensor, R2: torch.Tensor) -> dict:
    """Compare two semi-orthogonal maps R1, R2 of shape (d_B, d_A)."""
    # R1^T R2 has shape (d_A, d_A); cosine of Frobenius inner product normalized by min(d_A, d_B)
    d_min = min(R1.shape[0], R1.shape[1])
    cos_frob = float((R1.double() * R2.double()).sum().item() / d_min)
    # Also report mean singular value of R1^T R2 (subspace overlap independent of residual rotation)
    sv = torch.linalg.svdvals(R1.double().T @ R2.double())
    return {
        "normalized_trace": cos_frob,
        "mean_sv": float(sv[:d_min].mean().item()),
        "top10_sv": float(sv[: min(10, d_min)].mean().item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--max_rows", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.time()

    model_ids = [
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-3B",
        "ibm-granite/granite-3.1-2b-base",
    ]
    directed_pairs = [
        ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"),
        ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-1.5B"),
        ("ibm-granite/granite-3.1-2b-base", "Qwen/Qwen2.5-3B"),
        ("Qwen/Qwen2.5-3B", "ibm-granite/granite-3.1-2b-base"),
    ]

    facts = prepare_counterfact_facts(args.max_rows)

    # Phase 1: Screen recall + save lm_head / embed_tokens / layer grids per model
    tokenizers = {}
    recalled_sets: Dict[str, set] = {}
    meta_by_model: Dict[str, Dict[int, dict]] = {}
    lm_heads: Dict[str, torch.Tensor] = {}
    embeds: Dict[str, torch.Tensor] = {}
    model_info: Dict[str, dict] = {}

    for mid in model_ids:
        log(f"Screening recall & extracting vocab weights for {mid} ...")
        tok = AutoTokenizer.from_pretrained(mid, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16).to(device).eval()
        rec_idxs, meta = screen_model_recall(model, tok, facts, device)
        recalled_sets[mid] = set(rec_idxs)
        meta_by_model[mid] = meta
        tokenizers[mid] = tok
        lm_heads[mid] = model.lm_head.weight.detach().float().cpu()
        embeds[mid] = model.get_input_embeddings().weight.detach().float().cpu()
        nL = model.config.num_hidden_layers
        dH = model.config.hidden_size
        model_info[mid] = {
            "num_layers": nL,
            "hidden_size": dH,
            "vocab_size": len(tok),
            "tie_word_embeddings": bool(getattr(model.config, "tie_word_embeddings", False)),
            "grid_layers": layer_indices(nL, FRAC_DEPTHS),
            "n_recalled": len(rec_idxs),
        }
        log(f"  {mid}: L={nL}, d={dH}, tied={model_info[mid]['tie_word_embeddings']}, recalled={len(rec_idxs)}/{len(facts)}")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Phase 2: Build deterministic disjoint-subject splits for each unordered pair & extract keys once per model
    pair_splits = {}
    needed_gidxs: Dict[str, set] = {mid: set() for mid in model_ids}

    for (mA, mB) in directed_pairs:
        rng = np.random.default_rng(args.seed)
        shared = sorted(recalled_sets[mA].intersection(recalled_sets[mB]))
        # Group by subject_norm to enforce strictly disjoint subjects across train/val/test
        by_subj: Dict[str, List[int]] = defaultdict(list)
        for g in shared:
            by_subj[facts[g]["subject_norm"]].append(g)
        subjs = list(by_subj.keys())
        rng.shuffle(subjs)
        train_g, val_g, test_g = [], [], []
        for s in subjs:
            items = by_subj[s]
            if len(test_g) < 320:
                test_g.extend(items)
            elif len(val_g) < 220:
                val_g.extend(items)
            elif len(train_g) < 1200:
                train_g.extend(items)
        train_g = train_g[:1200]
        val_g = val_g[:200]
        test_g = test_g[:300]
        pair_splits[(mA, mB)] = {"train": train_g, "val": val_g, "test": test_g, "n_shared_total": len(shared)}
        for g in train_g + val_g + test_g:
            needed_gidxs[mA].add(g)
            needed_gidxs[mB].add(g)
        log(f"Pair {mA} -> {mB}: shared={len(shared)}, train={len(train_g)}, val={len(val_g)}, test={len(test_g)}")

    # Extract cached keys for all needed_gidxs per model at grid_layers
    cached_keys: Dict[str, Dict[int, Dict[int, torch.Tensor]]] = {}  # mid -> layer -> {gidx -> vec}
    for mid in model_ids:
        glist = sorted(needed_gidxs[mid])
        items = [meta_by_model[mid][g] for g in glist]
        layers = model_info[mid]["grid_layers"]
        log(f"Extracting keys for {mid} on {len(glist)} facts across layers {layers} ...")
        model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16).to(device).eval()
        raw = extract_keys_at_layers(model, tokenizers[mid], items, layers, device)
        cached_keys[mid] = {l: {g: raw[l][i] for i, g in enumerate(glist)} for l in layers}
        del model, raw
        gc.collect()
        torch.cuda.empty_cache()

    def stack_keys(mid: str, layer: int, gidxs: List[int]) -> torch.Tensor:
        d = cached_keys[mid][layer]
        return torch.stack([d[g] for g in gidxs], dim=0)

    # Phase 3: Evaluate all directed pairs grouped by recipient model (loads each recipient model only once!)
    results_by_pair = {}
    recipients_order = sorted(set(mB for _, mB in directed_pairs))

    for mB in recipients_order:
        log(f"Loading recipient {mB} for causal swap evaluations ...")
        model_B = AutoModelForCausalLM.from_pretrained(mB, torch_dtype=torch.bfloat16).to(device).eval()
        tok_B = tokenizers[mB]

        for (mA, mB_check) in directed_pairs:
            if mB_check != mB:
                continue
            pname = f"{mA} -> {mB}"
            log(f"=== Evaluating {pname} ===")
            sp = pair_splits[(mA, mB)]
            tr_g, va_g, te_g = sp["train"], sp["val"], sp["test"]
            layers_A = model_info[mA]["grid_layers"]
            layers_B = model_info[mB]["grid_layers"]

            rng_va = np.random.default_rng(args.seed + 101)
            rng_te = np.random.default_rng(args.seed + 202)
            va_items_B = [meta_by_model[mB][g] for g in va_g]
            te_items_B = [meta_by_model[mB][g] for g in te_g]
            va_rec, va_don_idx, va_don_tgt = build_swap_pairs(va_items_B, rng_va)
            te_rec, te_don_idx, te_don_tgt = build_swap_pairs(te_items_B, rng_te)
            va_don_g = [va_g[j] for j in va_don_idx]
            te_don_g = [te_g[j] for j in te_don_idx]

            # Sanity check: identity swap (recipient's own key into itself) at mid layer must be ~1.00
            mid_lB = layers_B[len(layers_B) // 2]
            id_acc = eval_swap_accuracy(
                model_B, tok_B, te_items_B[:64], [x["target_id"] for x in te_items_B[:64]],
                stack_keys(mB, mid_lB, te_g[:64]), mid_lB, device
            )
            log(f"  [Sanity] identity self-insertion acc at L{mid_lB}: {id_acc:.4f}")

            # 1. Layer-grid search on VAL: transfer accuracy & mKNN
            val_transfer_grid = {}
            val_mknn_grid = {}
            best_val_acc = -1.0
            best_pair_layers = (layers_A[0], layers_B[0])
            best_mknn = -1.0
            best_mknn_layers = (layers_A[0], layers_B[0])

            for lA in layers_A:
                ZA_tr = stack_keys(mA, lA, tr_g)
                ZA_va_all = stack_keys(mA, lA, va_g)
                ZA_va_don = stack_keys(mA, lA, va_don_g)
                for lB in layers_B:
                    ZB_tr = stack_keys(mB, lB, tr_g)
                    ZB_va_all = stack_keys(mB, lB, va_g)
                    mknn = compute_mknn(ZA_va_all, ZB_va_all, k=10)
                    val_mknn_grid[f"{lA},{lB}"] = round(mknn, 5)
                    if mknn > best_mknn:
                        best_mknn = mknn
                        best_mknn_layers = (lA, lB)
                    mp = fit_procrustes(ZA_tr, ZB_tr)
                    z_hat = apply_map(ZA_va_don, mp["R"], mp["mu_A"], mp["mu_B"], mp["s_frob"])
                    acc = eval_swap_accuracy(model_B, tok_B, va_rec, va_don_tgt, z_hat, lB, device)
                    val_transfer_grid[f"{lA},{lB}"] = round(acc, 5)
                    if acc > best_val_acc:
                        best_val_acc = acc
                        best_pair_layers = (lA, lB)

            lA_star, lB_star = best_pair_layers
            lA_mknn, lB_mknn = best_mknn_layers
            log(
                f"  Best val transfer: L_A={lA_star} ({lA_star/(model_info[mA]['num_layers']-1):.2%}), "
                f"L_B={lB_star} ({lB_star/(model_info[mB]['num_layers']-1):.2%}) acc={best_val_acc:.4f} | "
                f"Best mKNN: L_A={lA_mknn}, L_B={lB_mknn} mKNN={best_mknn:.4f}"
            )

            # 2. Fit zero-pair lm_head & embed_tokens Procrustes
            idxA, idxB = shared_vocab_indices(tokenizers[mA], tokenizers[mB], max_tokens=20000)
            mp_lm = fit_procrustes(lm_heads[mA][idxA], lm_heads[mB][idxB])
            mp_emb = fit_procrustes(embeds[mA][idxA], embeds[mB][idxB])
            log(f"  Zero-pair vocab anchors: {len(idxA)} exact shared tokens")

            # 3. Test-set evaluations at (lA_star, lB_star)
            ZA_tr = stack_keys(mA, lA_star, tr_g)
            ZB_tr = stack_keys(mB, lB_star, tr_g)
            ZA_te_don = stack_keys(mA, lA_star, te_don_g)
            ZB_te_don = stack_keys(mB, lB_star, te_don_g)

            mp_star = fit_procrustes(ZA_tr, ZB_tr)
            acc_self = eval_swap_accuracy(model_B, tok_B, te_rec, te_don_tgt, ZB_te_don, lB_star, device)
            acc_frob = eval_swap_accuracy(
                model_B, tok_B, te_rec, te_don_tgt,
                apply_map(ZA_te_don, mp_star["R"], mp_star["mu_A"], mp_star["mu_B"], mp_star["s_frob"]),
                lB_star, device,
            )
            acc_ls = eval_swap_accuracy(
                model_B, tok_B, te_rec, te_don_tgt,
                apply_map(ZA_te_don, mp_star["R"], mp_star["mu_A"], mp_star["mu_B"], mp_star["s_ls"]),
                lB_star, device,
            )
            # Zero-pair lm_head & embed Procrustes (with mid-layer mean/scale AND pure raw lm_head scale)
            acc_lm_midscale = eval_swap_accuracy(
                model_B, tok_B, te_rec, te_don_tgt,
                apply_map(ZA_te_don, mp_lm["R"], mp_star["mu_A"], mp_star["mu_B"], mp_star["s_frob"]),
                lB_star, device,
            )
            acc_lm_rawscale = eval_swap_accuracy(
                model_B, tok_B, te_rec, te_don_tgt,
                mp_lm["s_frob"] * (ZA_te_don @ mp_lm["R"].T),
                lB_star, device,
            )
            acc_emb_midscale = eval_swap_accuracy(
                model_B, tok_B, te_rec, te_don_tgt,
                apply_map(ZA_te_don, mp_emb["R"], mp_star["mu_A"], mp_star["mu_B"], mp_star["s_frob"]),
                lB_star, device,
            )

            # mKNN-selected layer pair evaluated on test
            mp_mknn = fit_procrustes(stack_keys(mA, lA_mknn, tr_g), stack_keys(mB, lB_mknn, tr_g))
            acc_mknn = eval_swap_accuracy(
                model_B, tok_B, te_rec, te_don_tgt,
                apply_map(stack_keys(mA, lA_mknn, te_don_g), mp_mknn["R"], mp_mknn["mu_A"], mp_mknn["mu_B"], mp_mknn["s_frob"]),
                lB_mknn, device,
            )

            # Controls: shuffled train pairing & random orthogonal rotation
            rng_ctrl = np.random.default_rng(args.seed + 303)
            perm = rng_ctrl.permutation(len(tr_g))
            mp_shuf = fit_procrustes(ZA_tr[perm], ZB_tr)
            acc_shuf = eval_swap_accuracy(
                model_B, tok_B, te_rec, te_don_tgt,
                apply_map(ZA_te_don, mp_shuf["R"], mp_shuf["mu_A"], mp_shuf["mu_B"], mp_shuf["s_frob"]),
                lB_star, device,
            )
            # Random semi-orthogonal matrix of shape (d_B, d_A)
            g_rand = torch.Generator().manual_seed(args.seed + 404)
            M_rand = torch.randn((ZB_tr.shape[1], ZA_tr.shape[1]), generator=g_rand, dtype=torch.float64)
            Ur, _, Vhr = torch.linalg.svd(M_rand, full_matrices=False)
            R_rand = (Ur @ Vhr).float()
            acc_rand = eval_swap_accuracy(
                model_B, tok_B, te_rec, te_don_tgt,
                apply_map(ZA_te_don, R_rand, mp_star["mu_A"], mp_star["mu_B"], mp_star["s_frob"]),
                lB_star, device,
            )

            # 4. Depth profile along matched fractional depths (self, frob, lm_head, gauge alignment)
            depth_profile = []
            for fi, frac in enumerate(FRAC_DEPTHS):
                lA_d = layers_A[min(fi, len(layers_A) - 1)]
                lB_d = layers_B[min(fi, len(layers_B) - 1)]
                ZA_tr_d = stack_keys(mA, lA_d, tr_g)
                ZB_tr_d = stack_keys(mB, lB_d, tr_g)
                ZA_te_d = stack_keys(mA, lA_d, te_don_g)
                ZB_te_d = stack_keys(mB, lB_d, te_don_g)
                mp_d = fit_procrustes(ZA_tr_d, ZB_tr_d)
                d_self = eval_swap_accuracy(model_B, tok_B, te_rec, te_don_tgt, ZB_te_d, lB_d, device)
                d_frob = eval_swap_accuracy(
                    model_B, tok_B, te_rec, te_don_tgt,
                    apply_map(ZA_te_d, mp_d["R"], mp_d["mu_A"], mp_d["mu_B"], mp_d["s_frob"]),
                    lB_d, device,
                )
                d_lm = eval_swap_accuracy(
                    model_B, tok_B, te_rec, te_don_tgt,
                    apply_map(ZA_te_d, mp_lm["R"], mp_d["mu_A"], mp_d["mu_B"], mp_d["s_frob"]),
                    lB_d, device,
                )
                align_lm = gauge_alignment_stats(mp_d["R"], mp_lm["R"])
                align_emb = gauge_alignment_stats(mp_d["R"], mp_emb["R"])
                depth_profile.append({
                    "frac": frac,
                    "lA": lA_d,
                    "lB": lB_d,
                    "self_swap": round(d_self, 5),
                    "procrustes_frob": round(d_frob, 5),
                    "lm_head_midscale": round(d_lm, 5),
                    "ratio_lm_to_frob": round(d_lm / max(d_frob, 1e-6), 4),
                    "align_R_vs_Rlm": align_lm,
                    "align_R_vs_Remb": align_emb,
                })

            # 5. PCA compression curve at (lA_star, lB_star)
            pca_curve = {}
            for k in PCA_KS:
                z_hat_k = fit_pca_procrustes(ZA_tr, ZB_tr, ZA_te_don, k)
                acc_k = eval_swap_accuracy(model_B, tok_B, te_rec, te_don_tgt, z_hat_k, lB_star, device)
                pca_curve[str(k)] = {
                    "acc": round(acc_k, 5),
                    "rel_to_full": round(acc_k / max(acc_frob, 1e-6), 4),
                }

            pair_res = {
                "donor": mA,
                "recipient": mB,
                "n_shared_total": sp["n_shared_total"],
                "n_train": len(tr_g),
                "n_val_pairs": len(va_rec),
                "n_test_pairs": len(te_rec),
                "n_shared_vocab_anchors": len(idxA),
                "sanity_identity_acc": round(id_acc, 5),
                "best_val_layers": {
                    "lA": lA_star,
                    "lB": lB_star,
                    "fracA": round(lA_star / (model_info[mA]["num_layers"] - 1), 3),
                    "fracB": round(lB_star / (model_info[mB]["num_layers"] - 1), 3),
                    "val_acc": round(best_val_acc, 5),
                },
                "best_mknn_layers": {
                    "lA": lA_mknn,
                    "lB": lB_mknn,
                    "fracA": round(lA_mknn / (model_info[mA]["num_layers"] - 1), 3),
                    "fracB": round(lB_mknn / (model_info[mB]["num_layers"] - 1), 3),
                    "val_mknn": round(best_mknn, 5),
                },
                "scales_at_star": {
                    "s_frob": round(mp_star["s_frob"], 5),
                    "s_ls": round(mp_star["s_ls"], 5),
                    "ratio_ls_to_frob": round(mp_star["s_ls"] / max(mp_star["s_frob"], 1e-12), 4),
                },
                "test_acc": {
                    "self_swap": round(acc_self, 5),
                    "procrustes_frob": round(acc_frob, 5),
                    "procrustes_ls": round(acc_ls, 5),
                    "lm_head_midscale": round(acc_lm_midscale, 5),
                    "lm_head_rawscale": round(acc_lm_rawscale, 5),
                    "embed_midscale": round(acc_emb_midscale, 5),
                    "mknn_selected": round(acc_mknn, 5),
                    "ctrl_shuffled_facts": round(acc_shuf, 5),
                    "ctrl_random_orth": round(acc_rand, 5),
                },
                "ratios": {
                    "frob_over_self": round(acc_frob / max(acc_self, 1e-6), 4),
                    "frob_minus_ls": round(acc_frob - acc_ls, 5),
                    "lm_over_frob": round(acc_lm_midscale / max(acc_frob, 1e-6), 4),
                    "emb_over_frob": round(acc_emb_midscale / max(acc_frob, 1e-6), 4),
                    "frob_minus_mknn": round(acc_frob - acc_mknn, 5),
                },
                "gauge_align_at_star": {
                    "vs_lm_head": gauge_alignment_stats(mp_star["R"], mp_lm["R"]),
                    "vs_embed": gauge_alignment_stats(mp_star["R"], mp_emb["R"]),
                },
                "depth_profile": depth_profile,
                "pca_curve": pca_curve,
                "val_transfer_grid": val_transfer_grid,
                "val_mknn_grid": val_mknn_grid,
            }
            results_by_pair[pname] = pair_res
            log(
                f"  TEST {pname}: self={acc_self:.3f} | frob={acc_frob:.3f} | ls={acc_ls:.3f} | "
                f"lm_head={acc_lm_midscale:.3f} (raw={acc_lm_rawscale:.3f}) | emb={acc_emb_midscale:.3f} | "
                f"mknn={acc_mknn:.3f} | shuf={acc_shuf:.3f} | rand={acc_rand:.3f}"
            )

        del model_B
        gc.collect()
        torch.cuda.empty_cache()

    # Phase 4: Score Precommitted Gates
    pairs_list = list(results_by_pair.values())
    n_rep = sum(
        1 for p in pairs_list
        if p["ratios"]["frob_over_self"] >= 0.50
        and p["test_acc"]["procrustes_frob"] >= 5.0 * max(p["test_acc"]["ctrl_shuffled_facts"], p["test_acc"]["ctrl_random_orth"], 1e-4)
    )
    n_beat_mknn = sum(1 for p in pairs_list if p["ratios"]["frob_minus_mknn"] >= 0.10)
    n_shell = sum(1 for p in pairs_list if p["ratios"]["frob_minus_ls"] > 0.0)
    mean_shell_margin = float(np.mean([p["ratios"]["frob_minus_ls"] for p in pairs_list]))
    med_lm_ratio = float(np.median([p["ratios"]["lm_over_frob"] for p in pairs_list]))

    if med_lm_ratio >= 0.50:
        gauge_verdict = "GLOBAL_GAUGE"
    elif med_lm_ratio < 0.20:
        gauge_verdict = "DEPTH_ROTATING_GAUGE"
    else:
        gauge_verdict = "PARTIAL_GLOBAL_GAUGE"

    gates = {
        "PK1_REPLICATION": {
            "pass": bool(n_rep >= 3 and n_beat_mknn >= 3),
            "n_frob_ge_half_self_and_5x_ctrl": n_rep,
            "n_beat_mknn_by_10pp": n_beat_mknn,
        },
        "PK1_SHELL": {
            "pass": bool(n_shell >= 3 and mean_shell_margin > 0.0),
            "n_frob_gt_ls": n_shell,
            "mean_frob_minus_ls": round(mean_shell_margin, 5),
        },
        "PK1_GAUGE_VERDICT": {
            "verdict": gauge_verdict,
            "median_lm_head_over_frob": round(med_lm_ratio, 4),
            "per_pair_lm_over_frob": {k: v["ratios"]["lm_over_frob"] for k, v in results_by_pair.items()},
        },
    }

    summary = {
        "experiment": "PK-1",
        "elapsed_sec": round(time.time() - t0, 2),
        "model_info": model_info,
        "gates": gates,
        "pairs": results_by_pair,
    }
    (out_dir / "pk1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "PK1_MANIFEST.txt").write_text(
        f"experiment=PK-1\nelapsed_sec={summary['elapsed_sec']}\n"
        f"PK1_REPLICATION={gates['PK1_REPLICATION']['pass']}\n"
        f"PK1_SHELL={gates['PK1_SHELL']['pass']}\n"
        f"PK1_GAUGE_VERDICT={gauge_verdict} (median_lm_over_frob={med_lm_ratio:.4f})\n"
        f"ALL_DONE\n"
    )
    log(f"DONE in {summary['elapsed_sec']}s | Gates: {json.dumps(gates)}")


if __name__ == "__main__":
    main()
