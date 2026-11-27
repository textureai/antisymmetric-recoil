#!/usr/bin/env python3
"""
CH-1b: Noise-Free Orthogonal Key-Zone Self-Repair (2x2 Continuous Factorial Across Model Families).

Fixes diagnosed from CH-1:
  1. Exact batch-matched replay reference log-probs (16-item fact batches, 2-item WikiText batches)
     so step-0 replay KL at identity is < 1e-6 (eliminating the CH-1 empty-control AdamW noise bug).
  2. Replay KL dead-zone guard (kl < 1e-5 => g_old = 0) + 5-step warmup & cosine LR decay (1.5e-3 -> 1e-5)
     with replay_weight = 2.0, applied identically across all 4 arms and all 4 controls.
  3. Residual geometry decomposition (total rel delta, radial norm drift, radial energy fraction,
     rotation angle in degrees) recorded cleanly BEFORE eval_wikitext_kl_exact toggles hooks.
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
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def log(tag: str, msg: str) -> None:
    print(f"[CH-1b:{tag} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Residual Adapters (Exact Woodbury Cayley vs. Unconstrained LoRA)
# ---------------------------------------------------------------------------

class CayleyResidualAdapter(nn.Module):
    """Exact norm-preserving rank-2r orthogonal rotation via Woodbury Cayley transform."""

    def __init__(self, d: int, rank: int = 4, init_std: float = 0.02):
        super().__init__()
        self.d = d
        self.rank = rank
        self.U = nn.Parameter(torch.zeros(d, rank, dtype=torch.float32))
        self.V = nn.Parameter(torch.randn(d, rank, dtype=torch.float32) * init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        shape = xf.shape
        X = xf.reshape(-1, self.d)
        P = torch.cat([self.U, -self.V], dim=1)  # (d, 2r)
        Q = torch.cat([self.V, self.U], dim=1)   # (d, 2r)
        eye = torch.eye(2 * self.rank, device=P.device, dtype=torch.float32)
        M = eye + 0.5 * (Q.T @ P)
        Z = (X @ Q).T
        W = torch.linalg.solve(M, Z)
        Y = X - W.T @ P.T
        return Y.reshape(shape).to(orig_dtype)


class ResidualLoRAAdapter(nn.Module):
    """Unconstrained rank-r additive residual LoRA (exact same 2*r*d parameter count as Cayley)."""

    def __init__(self, d: int, rank: int = 4, init_std: float = 0.02):
        super().__init__()
        self.d = d
        self.rank = rank
        self.A = nn.Parameter(torch.randn(d, rank, dtype=torch.float32) * init_std)
        self.B = nn.Parameter(torch.zeros(rank, d, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        y = xf + (xf @ self.A) @ self.B
        return y.to(orig_dtype)


def verify_cayley_orthogonality(device: torch.device) -> float:
    ad = CayleyResidualAdapter(256, rank=4).to(device)
    with torch.no_grad():
        ad.U.normal_(0, 0.3)
        ad.V.normal_(0, 0.3)
    x = torch.randn(17, 256, device=device, dtype=torch.float32)
    y = ad(x)
    drift = (y.norm(dim=-1) - x.norm(dim=-1)).abs().max().item()
    assert drift < 1e-4, f"Cayley orthogonality check failed! max norm drift = {drift}"
    return drift


class HookedAdapterBank(nn.Module):
    """Attaches residual adapters and measures exact radial vs. tangential geometry."""

    def __init__(self, model, arm: str, layers: List[int], rank: int = 4):
        super().__init__()
        self.arm = arm
        self.layers = layers
        self.handles = []
        self.reset_stats()
        d = model.config.hidden_size
        mods = {}
        for l in layers:
            if arm in ("mid_cayley", "late_cayley"):
                mods[str(l)] = CayleyResidualAdapter(d, rank=rank)
            elif arm in ("mid_lora", "late_lora"):
                mods[str(l)] = ResidualLoRAAdapter(d, rank=rank)
            else:
                raise ValueError(f"Unknown arm {arm}")
        self.adapters = nn.ModuleDict(mods)

    def reset_stats(self) -> None:
        self.rel_delta_norms: List[float] = []
        self.rel_radial_drifts: List[float] = []
        self.radial_energy_fracs: List[float] = []
        self.angle_degs: List[float] = []

    def summary_stats(self) -> dict:
        if not self.rel_delta_norms:
            return {
                "rel_delta_norm_mean": 0.0,
                "rel_radial_drift_mean": 0.0,
                "rel_radial_drift_max": 0.0,
                "radial_energy_frac_mean": 0.0,
                "mean_angle_deg": 0.0,
            }
        return {
            "rel_delta_norm_mean": round(float(np.mean(self.rel_delta_norms)), 7),
            "rel_radial_drift_mean": round(float(np.mean(self.rel_radial_drifts)), 7),
            "rel_radial_drift_max": round(float(np.max(self.rel_radial_drifts)), 7),
            "radial_energy_frac_mean": round(float(np.mean(self.radial_energy_fracs)), 5),
            "mean_angle_deg": round(float(np.mean(self.angle_degs)), 5),
        }

    def attach(self, model, track_geom: bool = False) -> None:
        self.detach()
        if track_geom:
            self.reset_stats()
        for l in self.layers:
            ad = self.adapters[str(l)]

            def post_hook(_mod, _inp, output, _ad=ad, _track=track_geom):
                is_tup = isinstance(output, tuple)
                h0 = output[0] if is_tup else output
                h1 = _ad(h0)
                if _track:
                    with torch.no_grad():
                        x0 = h0.detach().float()
                        x1 = h1.detach().float()
                        dx = x1 - x0
                        n0 = x0.norm(dim=-1) + 1e-8
                        n1 = x1.norm(dim=-1) + 1e-8
                        dn = dx.norm(dim=-1)
                        self.rel_delta_norms.append(float((dn / n0).mean().item()))
                        self.rel_radial_drifts.append(float(((n1 - n0).abs() / n0).mean().item()))
                        # Radial vs tangential decomposition of dx
                        rad_proj = (dx * (x0 / n0.unsqueeze(-1))).sum(dim=-1)
                        rad_frac = (rad_proj.pow(2) / (dn.pow(2) + 1e-12))
                        mask_nz = dn > 1e-6
                        if mask_nz.any():
                            self.radial_energy_fracs.append(float(rad_frac[mask_nz].mean().item()))
                        else:
                            self.radial_energy_fracs.append(0.0)
                        cos = ((x0 * x1).sum(dim=-1) / (n0 * n1)).clamp(-1.0, 1.0)
                        ang = torch.acos(cos) * (180.0 / math.pi)
                        self.angle_degs.append(float(ang.mean().item()))
                return ((h1,) + output[1:]) if is_tup else h1

            h = model.model.layers[l].register_forward_hook(post_hook)
            self.handles.append(h)

    def detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Dataset Mining (Subject-Disjoint Splits)
# ---------------------------------------------------------------------------

def batch_pad(items: List[dict], pad_id: int, device: torch.device):
    max_len = max(len(x["input_ids"]) for x in items)
    inp = torch.full((len(items), max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(items), max_len), dtype=torch.long, device=device)
    lpos = []
    for bi, x in enumerate(items):
        L = len(x["input_ids"])
        inp[bi, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
        mask[bi, :L] = 1
        lpos.append(L - 1)
    return inp, mask, torch.tensor(lpos, device=device)


def mine_splits(model, tok, device: torch.device, tag: str, max_rows: int = 10000, seed: int = 42) -> dict:
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seen = set()
    rows = []
    for row in ds.select(range(min(max_rows, len(ds)))):
        rel = str(row["relation_id"])
        subj = str(row["subject"]).strip()
        prompt = str(row["prompt"])
        t_true = str(row["target_true"]).strip()
        t_false = str(row["target_false"]).strip()
        if not subj or not t_true or not t_false or t_true.lower() == t_false.lower():
            continue
        key = (rel, subj.lower())
        if key in seen:
            continue
        ids = tok.encode(prompt, add_special_tokens=True)
        tid = tok.encode(" " + t_true, add_special_tokens=False)
        fid = tok.encode(" " + t_false, add_special_tokens=False)
        if not tid or not fid or tid[0] == fid[0] or len(ids) > 64:
            continue
        seen.add(key)
        rows.append({
            "relation_id": rel,
            "subject": subj,
            "subject_norm": subj.lower(),
            "prompt": prompt,
            "input_ids": ids,
            "target_true": " " + t_true,
            "target_id": tid[0],
            "false_id": fid[0],
        })
    log(tag, f"Loaded {len(rows)} deduplicated CounterFact prompts.")

    known_by_rel: Dict[str, List[dict]] = defaultdict(list)
    miss_by_rel: Dict[str, List[dict]] = defaultdict(list)
    rel_answer_ids: Dict[str, set] = defaultdict(set)
    for r in rows:
        rel_answer_ids[r["relation_id"]].add(r["target_id"])

    with torch.no_grad():
        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            inp, mask, lpos = batch_pad(batch, pad_id, device)
            logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
            final_logits = logits[torch.arange(len(batch), device=device), lpos].float()
            preds = final_logits.argmax(dim=-1).cpu().tolist()
            for bi, (x, pred) in enumerate(zip(batch, preds)):
                rel = x["relation_id"]
                if pred == x["target_id"]:
                    known_by_rel[rel].append(x)
                else:
                    cand_ids = sorted(rel_answer_ids[rel])[:50]
                    if x["target_id"] not in cand_ids:
                        cand_ids = cand_ids[:49] + [x["target_id"]]
                    cand_t = torch.tensor(cand_ids, device=device)
                    cand_scores = final_logits[bi, cand_t]
                    top_cand = cand_ids[int(cand_scores.argmax().item())]
                    x_copy = dict(x)
                    x_copy["dark_rank1"] = bool(top_cand == x["target_id"])
                    miss_by_rel[rel].append(x_copy)

    elig_rels = [
        rel for rel in miss_by_rel
        if len(known_by_rel[rel]) >= 15 and len(miss_by_rel[rel]) >= 80
    ]
    if len(elig_rels) < 6:
        elig_rels = [
            rel for rel in miss_by_rel
            if len(known_by_rel[rel]) >= 8 and len(miss_by_rel[rel]) >= 50
        ]
    elig_rels.sort(key=lambda r: -len(miss_by_rel[r]))
    target_rels = elig_rels[:6]
    log(
        tag,
        "Target rels: " + ", ".join(f"{r}(known={len(known_by_rel[r])},miss={len(miss_by_rel[r])})" for r in target_rels),
    )

    dark_by_rel: Dict[str, List[dict]] = defaultdict(list)
    nondark_by_rel: Dict[str, List[dict]] = defaultdict(list)
    used_icl_subjs = set()

    with torch.no_grad():
        for rel in target_rels:
            shots = []
            seen_ans = set()
            for k in known_by_rel[rel]:
                if k["target_id"] not in seen_ans:
                    shots.append(k)
                    seen_ans.add(k["target_id"])
                    used_icl_subjs.add(k["subject_norm"])
                if len(shots) == 3:
                    break
            icl_prefix = "\n".join(f"{s['prompt']}{s['target_true']}." for s in shots) + "\n"
            misses = miss_by_rel[rel][:500]
            icl_prompts = [tok.encode(icl_prefix + m["prompt"], add_special_tokens=True) for m in misses]
            for start in range(0, len(misses), 32):
                b_m = misses[start : start + 32]
                b_ids = icl_prompts[start : start + 32]
                max_len = max(len(x) for x in b_ids)
                inp = torch.full((len(b_ids), max_len), pad_id, dtype=torch.long, device=device)
                mask = torch.zeros((len(b_ids), max_len), dtype=torch.long, device=device)
                lpos = []
                for bi, ids in enumerate(b_ids):
                    L = len(ids)
                    inp[bi, :L] = torch.tensor(ids, dtype=torch.long)
                    mask[bi, :L] = 1
                    lpos.append(L - 1)
                logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
                preds = logits[torch.arange(len(b_ids), device=device), torch.tensor(lpos, device=device)].argmax(dim=-1).cpu().tolist()
                for m, pred in zip(b_m, preds):
                    m["dark_icl3"] = bool(pred == m["target_id"])
                    if m["dark_icl3"] or m["dark_rank1"]:
                        dark_by_rel[rel].append(m)
                    else:
                        nondark_by_rel[rel].append(m)

    total_dark = sum(len(v) for v in dark_by_rel.values())
    total_nondark = sum(len(v) for v in nondark_by_rel.values())
    log(tag, f"Mined dark={total_dark}, non_dark={total_nondark} (dark_frac={total_dark/max(1, total_dark+total_nondark):.3f})")

    rng = np.random.default_rng(seed)
    used_subjs = set(used_icl_subjs)

    def take_stratified(by_rel: Dict[str, List[dict]], n_total: int) -> List[dict]:
        pools = {}
        for r in target_rels:
            arr = [x for x in by_rel[r] if x["subject_norm"] not in used_subjs]
            rng.shuffle(arr)
            pools[r] = arr
        picked = []
        ptrs = {r: 0 for r in target_rels}
        while len(picked) < n_total:
            progressed = False
            for r in target_rels:
                while ptrs[r] < len(pools[r]) and pools[r][ptrs[r]]["subject_norm"] in used_subjs:
                    ptrs[r] += 1
                if ptrs[r] < len(pools[r]):
                    item = pools[r][ptrs[r]]
                    ptrs[r] += 1
                    used_subjs.add(item["subject_norm"])
                    picked.append(item)
                    progressed = True
                    if len(picked) >= n_total:
                        break
            if not progressed:
                break
        return picked

    train_mistakes = take_stratified(dark_by_rel, 25)
    eval_unseen_dark = take_stratified(dark_by_rel, 100)
    eval_unseen_non_dark = take_stratified(nondark_by_rel, 60)

    same_rel_known = [x for r in target_rels for x in known_by_rel[r] if x["subject_norm"] not in used_subjs]
    other_rel_known = [
        x for r, arr in known_by_rel.items() if r not in target_rels
        for x in arr if x["subject_norm"] not in used_subjs
    ]
    rng.shuffle(same_rel_known)
    rng.shuffle(other_rel_known)

    def take_unique_subjs(pool: List[dict], n: int) -> List[dict]:
        out = []
        for x in pool:
            if x["subject_norm"] not in used_subjs:
                used_subjs.add(x["subject_norm"])
                out.append(x)
                if len(out) >= n:
                    break
        return out

    replay_facts = take_unique_subjs(same_rel_known, 32) + take_unique_subjs(other_rel_known, 32)
    eval_retained_same = take_unique_subjs(same_rel_known, 150)
    eval_retained_other = take_unique_subjs(other_rel_known, 150)
    eval_retained_facts = eval_retained_same + eval_retained_other

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n".join(x["text"] for x in wt if len(x["text"].strip()) > 40)
    wt_ids = tok.encode(full_text, add_special_tokens=False)
    chunks = [wt_ids[i : i + 128] for i in range(0, min(len(wt_ids) - 128, 64 * 128), 128)][:64]
    replay_text = chunks[:16]
    eval_wikitext = chunks[16:64]

    log(
        tag,
        f"Splits: train={len(train_mistakes)}, unseen_dark={len(eval_unseen_dark)}, "
        f"unseen_nondark={len(eval_unseen_non_dark)}, replay_facts={len(replay_facts)}, "
        f"retained={len(eval_retained_facts)} ({len(eval_retained_same)}+{len(eval_retained_other)}), "
        f"wt={len(replay_text)}+{len(eval_wikitext)}",
    )
    return {
        "target_rels": target_rels,
        "mining_stats": {"total_dark": total_dark, "total_nondark": total_nondark},
        "train_mistakes": train_mistakes,
        "eval_unseen_dark": eval_unseen_dark,
        "eval_unseen_non_dark": eval_unseen_non_dark,
        "replay_facts": replay_facts,
        "eval_retained_same": eval_retained_same,
        "eval_retained_other": eval_retained_other,
        "eval_retained_facts": eval_retained_facts,
        "replay_text": replay_text,
        "eval_wikitext": eval_wikitext,
    }


# ---------------------------------------------------------------------------
# Exact Batch-Matched Base Precomputation & Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def precompute_base_outputs(model, tok, splits: dict, device: torch.device) -> dict:
    """Precompute base log-probs using the EXACT batch shapes used in training!"""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Fixed 16-item replay fact batches (exact match to training step)
    rf_batches = []
    rf_items = splits["replay_facts"]
    for i in range(0, len(rf_items), 16):
        b = rf_items[i : i + 16]
        inp, mask, lpos = batch_pad(b, pad_id, device)
        logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
        sel = logits[torch.arange(len(b), device=device), lpos].float()
        logp = F.log_softmax(sel, dim=-1)
        rf_batches.append({"inp": inp, "mask": mask, "lpos": lpos, "logp": logp})

    # Fixed 2-item replay WikiText batches (exact match to training step)
    rt_batches = []
    rt_all = splits["replay_text"]
    for i in range(0, len(rt_all), 2):
        inp = torch.tensor(rt_all[i : i + 2], dtype=torch.long, device=device)
        out = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
        logp = F.log_softmax(out, dim=-1).cpu()
        rt_batches.append({"inp": inp, "logp_cpu": logp})

    # Eval WikiText base metrics
    ew_inp = torch.tensor(splits["eval_wikitext"], dtype=torch.long, device=device)
    ew_top1 = []
    ew_nlls = []
    for i in range(0, len(ew_inp), 8):
        b = ew_inp[i : i + 8]
        out = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
        ew_top1.append(out.argmax(dim=-1).cpu())
        nll = F.cross_entropy(out.reshape(-1, out.shape[-1]), b[:, 1:].reshape(-1), reduction="none")
        ew_nlls.append(nll.cpu())
    base_wt_nll = float(torch.cat(ew_nlls).mean().item())
    return {
        "rf_batches": rf_batches,
        "rt_batches": rt_batches,
        "ew_inp": ew_inp,
        "ew_top1": torch.cat(ew_top1, dim=0),
        "base_wt_nll": base_wt_nll,
        "base_wt_ppl": float(math.exp(min(20.0, base_wt_nll))),
    }


@torch.no_grad()
def eval_fact_accuracy(model, tok, items: List[dict], device: torch.device, batch_size: int = 64) -> Tuple[int, int, float]:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    hits = 0
    for start in range(0, len(items), batch_size):
        b = items[start : start + batch_size]
        inp, mask, lpos = batch_pad(b, pad_id, device)
        logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
        preds = logits[torch.arange(len(b), device=device), lpos].argmax(dim=-1).cpu().tolist()
        for x, p in zip(b, preds):
            if p == x["target_id"]:
                hits += 1
    return hits, len(items), hits / max(1, len(items))


@torch.no_grad()
def eval_wikitext_retention(model, base_cache: dict) -> dict:
    ew_inp = base_cache["ew_inp"]
    ew_top1_base = base_cache["ew_top1"]
    nlls = []
    agree = 0
    total = 0
    for i in range(0, len(ew_inp), 8):
        b = ew_inp[i : i + 8]
        out = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
        pred = out.argmax(dim=-1).cpu()
        agree += int((pred == ew_top1_base[i : i + len(b)]).sum().item())
        total += pred.numel()
        nll = F.cross_entropy(out.reshape(-1, out.shape[-1]), b[:, 1:].reshape(-1), reduction="none")
        nlls.append(nll.cpu())
    mean_nll = float(torch.cat(nlls).mean().item())
    return {
        "wt_top1_agree": round(agree / max(1, total), 5),
        "wt_nll": round(mean_nll, 5),
        "wt_nll_delta": round(mean_nll - base_cache["base_wt_nll"], 5),
        "wt_ppl": round(float(math.exp(min(20.0, mean_nll))), 4),
    }


@torch.no_grad()
def eval_wikitext_kl_exact(model, bank: HookedAdapterBank, base_cache: dict) -> float:
    ew_inp = base_cache["ew_inp"]
    kl_sum = 0.0
    tok_cnt = 0
    for i in range(0, len(ew_inp), 8):
        b = ew_inp[i : i + 8]
        bank.detach()
        base_out = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
        logp_base = F.log_softmax(base_out, dim=-1)
        p_base = logp_base.exp()
        bank.attach(model, track_geom=False)
        edit_out = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
        logp_edit = F.log_softmax(edit_out, dim=-1)
        kl = (p_base * (logp_base - logp_edit)).sum(dim=-1)
        kl_sum += float(kl.sum().item())
        tok_cnt += kl.numel()
    return kl_sum / max(1, tok_cnt)


# ---------------------------------------------------------------------------
# A-GEM Training Loop (Clean Zero-KL Guard + Cosine LR Schedule)
# ---------------------------------------------------------------------------

def flatten_grads(params: List[nn.Parameter]) -> torch.Tensor:
    return torch.cat([
        (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p.detach().reshape(-1)))
        for p in params
    ])


def set_flat_grads(params: List[nn.Parameter], flat: torch.Tensor) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        p.grad = flat[offset : offset + n].view_as(p).clone()
        offset += n


def cosine_warmup_lr(step: int, total_steps: int, peak_lr: float, min_lr: float = 1e-5, warmup: int = 5) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(warmup)
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def run_arm_control(
    model,
    tok,
    arm: str,
    control: str,
    layers: List[int],
    splits: dict,
    base_cache: dict,
    device: torch.device,
    tag: str,
    steps: int = 60,
    rank: int = 4,
    peak_lr: float = 1.5e-3,
    replay_weight: float = 2.0,
    kl_deadzone: float = 1e-5,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    bank = HookedAdapterBank(model, arm=arm, layers=layers, rank=rank).to(device)
    bank.attach(model, track_geom=False)
    params = list(bank.parameters())
    total_params = sum(p.numel() for p in params)

    train_items = splits["train_mistakes"]
    tr_inp, tr_mask, tr_lpos = batch_pad(train_items, pad_id, device)
    if control == "real":
        tr_targets = torch.tensor([x["target_id"] for x in train_items], dtype=torch.long, device=device)
    elif control == "flipped":
        tr_targets = torch.tensor([x["false_id"] for x in train_items], dtype=torch.long, device=device)
    elif control == "shuffled":
        rng = np.random.default_rng(seed + 777)
        t_list = [x["target_id"] for x in train_items]
        perm = rng.permutation(len(t_list))
        for i in range(len(t_list)):
            if t_list[perm[i]] == t_list[i]:
                swap_j = (i + 1) % len(t_list)
                perm[i], perm[swap_j] = perm[swap_j], perm[i]
        tr_targets = torch.tensor([t_list[j] for j in perm], dtype=torch.long, device=device)
    elif control == "empty":
        tr_targets = None
    else:
        raise ValueError(f"Unknown control {control}")

    opt = torch.optim.AdamW(params, lr=peak_lr, weight_decay=0.0)
    rf_batches = base_cache["rf_batches"]
    rt_batches = base_cache["rt_batches"]

    agem_projections = 0
    step0_replay_kl = None
    final_lesson_loss = 0.0
    final_replay_kl = 0.0
    lesson_curve = []
    replay_curve = []

    for step in range(steps):
        cur_lr = cosine_warmup_lr(step, steps, peak_lr=peak_lr, min_lr=1e-5, warmup=5)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        # 1. Exact batch-matched replay KL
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
        if step == 0:
            step0_replay_kl = r_val
        final_replay_kl = r_val

        # Guard: never backprop machine-epsilon zero-KL noise into AdamW!
        if r_val > kl_deadzone:
            loss_replay.backward()
            g_old = flatten_grads(params)
        else:
            g_old = torch.zeros(total_params, device=device, dtype=torch.float32)

        if control == "empty":
            if step % 10 == 0 or step == steps - 1:
                replay_curve.append(round(r_val, 7))
            if r_val > kl_deadzone:
                set_flat_grads(params, replay_weight * g_old)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            continue

        # 2. Lesson gradient g_new
        opt.zero_grad(set_to_none=True)
        tr_logits = model(input_ids=tr_inp, attention_mask=tr_mask, use_cache=False).logits
        tr_sel = tr_logits[torch.arange(len(tr_lpos), device=device), tr_lpos].float()
        loss_lesson = F.cross_entropy(tr_sel, tr_targets)
        l_val = float(loss_lesson.detach().item())
        final_lesson_loss = l_val
        loss_lesson.backward()
        g_new = flatten_grads(params)

        if step % 10 == 0 or step == steps - 1:
            lesson_curve.append(round(l_val, 5))
            replay_curve.append(round(r_val, 7))

        # 3. A-GEM projection when replay gradient is active and conflicts with lesson
        g_old_norm2 = float(torch.dot(g_old, g_old).item())
        if g_old_norm2 > 1e-12:
            dot = torch.dot(g_new, g_old)
            if dot.item() < 0.0:
                g_new = g_new - (dot / (g_old_norm2 + 1e-12)) * g_old
                agem_projections += 1

        g_total = g_new + replay_weight * g_old
        set_flat_grads(params, g_total)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    # Evaluation: record geometry on unseen dark AND WikiText BEFORE eval_wikitext_kl_exact toggles hooks!
    bank.attach(model, track_geom=False)
    tr_h, tr_n, tr_acc = eval_fact_accuracy(model, tok, splits["train_mistakes"], device)

    bank.attach(model, track_geom=True)
    ud_h, ud_n, ud_acc = eval_fact_accuracy(model, tok, splits["eval_unseen_dark"], device)
    geom_dark = bank.summary_stats()

    bank.attach(model, track_geom=False)
    un_h, un_n, un_acc = eval_fact_accuracy(model, tok, splits["eval_unseen_non_dark"], device)
    rs_h, rs_n, rs_acc = eval_fact_accuracy(model, tok, splits["eval_retained_same"], device)
    ro_h, ro_n, ro_acc = eval_fact_accuracy(model, tok, splits["eval_retained_other"], device)
    ret_h = rs_h + ro_h
    ret_n = rs_n + ro_n
    ret_acc = ret_h / max(1, ret_n)
    ret_broken = ret_n - ret_h

    bank.attach(model, track_geom=True)
    wt_metrics = eval_wikitext_retention(model, base_cache)
    geom_wt = bank.summary_stats()

    wt_kl = eval_wikitext_kl_exact(model, bank, base_cache)
    wt_metrics["wt_kl"] = round(wt_kl, 6)

    pcount = bank.param_count()
    bank.detach()
    del bank, opt
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "arm": arm,
        "control": control,
        "layers": layers,
        "param_count": pcount,
        "param_kb_bf16": round(pcount * 2 / 1024.0, 2),
        "steps": steps,
        "step0_replay_kl": round(float(step0_replay_kl or 0.0), 8),
        "agem_projections": agem_projections,
        "final_lesson_loss": round(final_lesson_loss, 5),
        "final_replay_kl": round(final_replay_kl, 7),
        "lesson_curve": lesson_curve,
        "replay_curve": replay_curve,
        "train_fixed": f"{tr_h}/{tr_n}",
        "train_fix_rate": round(tr_acc, 5),
        "unseen_dark_fixed": ud_h,
        "unseen_dark_total": ud_n,
        "unseen_dark_fix_rate": round(ud_acc, 5),
        "unseen_nondark_fixed": un_h,
        "unseen_nondark_total": un_n,
        "unseen_nondark_fix_rate": round(un_acc, 5),
        "retained_same_acc": round(rs_acc, 5),
        "retained_other_acc": round(ro_acc, 5),
        "retained_total_acc": round(ret_acc, 5),
        "retained_broken": ret_broken,
        "retained_total": ret_n,
        "net_gain_dark_minus_broken": ud_h - ret_broken,
        "wikitext": wt_metrics,
        "geom_unseen_dark": geom_dark,
        "geom_wikitext": geom_wt,
    }
    log(
        tag,
        f"  [{arm:11s} | {control:8s}] kl0={res['step0_replay_kl']:.1e} tr={tr_h:2d}/{tr_n} | "
        f"dark={ud_h:3d}/{ud_n} nondark={un_h:2d}/{un_n} | ret={ret_acc:.4f} (brk={ret_broken:2d}, "
        f"same={rs_acc:.3f}, oth={ro_acc:.3f}) net={ud_h-ret_broken:+3d} | "
        f"wt_kl={wt_kl:.5f} top1={wt_metrics['wt_top1_agree']:.4f} | "
        f"wt_geom: d={geom_wt['rel_delta_norm_mean']:.4f} rad={geom_wt['rel_radial_drift_mean']:.2e} "
        f"radE={geom_wt['radial_energy_frac_mean']:.3f} ang={geom_wt['mean_angle_deg']:.2f}deg",
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--peak_lr", type=float, default=1.5e-3)
    ap.add_argument("--replay_weight", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.time()

    drift_check = verify_cayley_orthogonality(device)
    log(args.tag, f"Woodbury Cayley orthogonality verified: max drift = {drift_check:.2e}")

    log(args.tag, f"Loading {args.model_id} on {device} ...")
    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    nL = model.config.num_hidden_layers
    # Exact 6-layer mid key zone (~22-38%) and 8-layer late readout zone (last 8 layers)
    mid_start = int(round(0.22 * nL))
    mid_layers = list(range(mid_start, mid_start + 6))
    late_layers = list(range(nL - 8, nL))
    log(args.tag, f"L={nL}, d={model.config.hidden_size} | mid={mid_layers} | late={late_layers}")

    splits = mine_splits(model, tok, device, args.tag, max_rows=10000, seed=args.seed)
    base_cache = precompute_base_outputs(model, tok, splits, device)

    b_ud_h, b_ud_n, b_ud_acc = eval_fact_accuracy(model, tok, splits["eval_unseen_dark"], device)
    b_rs_h, b_rs_n, b_rs_acc = eval_fact_accuracy(model, tok, splits["eval_retained_same"], device)
    b_ro_h, b_ro_n, b_ro_acc = eval_fact_accuracy(model, tok, splits["eval_retained_other"], device)
    b_ret_h = b_rs_h + b_ro_h
    b_ret_n = b_rs_n + b_ro_n
    b_ret_acc = b_ret_h / max(1, b_ret_n)
    b_ret_broken = b_ret_n - b_ret_h
    base_eval = {
        "unseen_dark_fixed": b_ud_h,
        "unseen_dark_total": b_ud_n,
        "unseen_dark_fix_rate": round(b_ud_acc, 5),
        "retained_same_acc": round(b_rs_acc, 5),
        "retained_other_acc": round(b_ro_acc, 5),
        "retained_total_acc": round(b_ret_acc, 5),
        "retained_broken": b_ret_broken,
        "base_wt_nll": round(base_cache["base_wt_nll"], 5),
        "base_wt_ppl": round(base_cache["base_wt_ppl"], 4),
    }
    log(args.tag, f"Base sanity: unseen_dark={b_ud_h}/{b_ud_n}, retained={b_ret_h}/{b_ret_n} ({b_ret_acc:.4f}), wt_ppl={base_eval['base_wt_ppl']:.3f}")

    arms_cfg = [
        ("mid_cayley", mid_layers),
        ("mid_lora", mid_layers),
        ("late_cayley", late_layers),
        ("late_lora", late_layers),
    ]
    controls = ["real", "empty", "flipped", "shuffled"]

    results: Dict[str, Dict[str, dict]] = {}
    for arm, layers in arms_cfg:
        log(args.tag, f"=== Arm: {arm} (layers {layers}) ===")
        results[arm] = {}
        for ctrl in controls:
            results[arm][ctrl] = run_arm_control(
                model, tok, arm, ctrl, layers, splits, base_cache, device, args.tag,
                steps=args.steps, rank=args.rank, peak_lr=args.peak_lr,
                replay_weight=args.replay_weight, seed=args.seed,
            )

    # Precommitted gates
    arm_gates = {}
    all_empty_clean = True
    for arm, _ in arms_cfg:
        r_real = results[arm]["real"]
        r_emp = results[arm]["empty"]
        emp_clean = (
            r_emp["step0_replay_kl"] < 1e-5
            and r_emp["wikitext"]["wt_kl"] < 1e-4
            and r_emp["retained_broken"] <= b_ret_broken + 1
        )
        if not emp_clean:
            all_empty_clean = False
        max_ctrl_rate = max(
            base_eval["unseen_dark_fix_rate"],
            r_emp["unseen_dark_fix_rate"],
            results[arm]["flipped"]["unseen_dark_fix_rate"],
            results[arm]["shuffled"]["unseen_dark_fix_rate"],
        )
        shuf_fixes = results[arm]["shuffled"]["unseen_dark_fixed"]
        fixes_above_ctrl = (
            (r_real["unseen_dark_fix_rate"] - max_ctrl_rate >= 0.05)
            and (r_real["unseen_dark_fixed"] - shuf_fixes >= 5)
        )
        ret_safe = (
            r_real["retained_total_acc"] >= 0.97
            and r_real["wikitext"]["wt_kl"] <= 0.02
            and r_real["wikitext"]["wt_top1_agree"] >= 0.96
        )
        dark_sel = r_real["unseen_dark_fix_rate"] > r_real["unseen_nondark_fix_rate"]
        arm_gates[arm] = {
            "CH1B_EMPTY_CLEAN": bool(emp_clean),
            "CH1B_FIXES_ABOVE_CONTROLS": bool(fixes_above_ctrl),
            "CH1B_RETENTION_SAFE": bool(ret_safe),
            "CH1B_DARK_SELECTIVE": bool(dark_sel),
            "real_minus_max_ctrl_pp": round(100.0 * (r_real["unseen_dark_fix_rate"] - max_ctrl_rate), 2),
            "real_minus_shuf_fixes": r_real["unseen_dark_fixed"] - shuf_fixes,
            "net_gain": r_real["net_gain_dark_minus_broken"],
            "wt_kl": r_real["wikitext"]["wt_kl"],
            "wt_top1": r_real["wikitext"]["wt_top1_agree"],
            "ret_acc": r_real["retained_total_acc"],
        }

    mc = arm_gates["mid_cayley"]
    ml = arm_gates["mid_lora"]
    lc = arm_gates["late_cayley"]
    ll = arm_gates["late_lora"]
    mc_pass = mc["CH1B_FIXES_ABOVE_CONTROLS"] and mc["CH1B_RETENTION_SAFE"]
    ml_pass = ml["CH1B_FIXES_ABOVE_CONTROLS"] and ml["CH1B_RETENTION_SAFE"]
    any_pass = any(g["CH1B_FIXES_ABOVE_CONTROLS"] and g["CH1B_RETENTION_SAFE"] for g in arm_gates.values())

    if mc_pass and mc["net_gain"] > max(ml["net_gain"], lc["net_gain"], ll["net_gain"]) and mc["wt_kl"] <= ml["wt_kl"] + 1e-3:
        verdict = "PASS_ORTHOGONAL_KEYZONE"
    elif mc_pass and ml_pass and min(mc["net_gain"], ml["net_gain"]) > max(lc["net_gain"], ll["net_gain"]):
        verdict = "PASS_DEPTH_DOMINANT"
    elif ml_pass and not mc_pass and ml["net_gain"] > max(lc["net_gain"], ll["net_gain"]):
        verdict = "PASS_MID_LORA_ONLY"
    elif any_pass or any(g["CH1B_FIXES_ABOVE_CONTROLS"] for g in arm_gates.values()):
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    summary = {
        "experiment": "CH-1b",
        "tag": args.tag,
        "model_id": args.model_id,
        "elapsed_sec": round(time.time() - t0, 2),
        "cayley_unit_test_max_drift": drift_check,
        "hyperparams": {
            "steps": args.steps,
            "rank": args.rank,
            "peak_lr": args.peak_lr,
            "replay_weight": args.replay_weight,
            "schedule": "warmup5_cosine_1e-5",
            "kl_deadzone": 1e-5,
        },
        "mid_layers": mid_layers,
        "late_layers": late_layers,
        "target_rels": splits["target_rels"],
        "mining_stats": splits["mining_stats"],
        "base_eval": base_eval,
        "CH1B_EMPTY_CLEAN_ALL": bool(all_empty_clean),
        "CH1B_MODEL_VERDICT": verdict,
        "arm_gates": arm_gates,
        "arms": results,
    }
    (out_dir / f"ch1b_{args.tag}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / f"CH1B_{args.tag}_MANIFEST.txt").write_text(
        f"experiment=CH-1b\ntag={args.tag}\nmodel_id={args.model_id}\n"
        f"elapsed_sec={summary['elapsed_sec']}\n"
        f"CH1B_EMPTY_CLEAN_ALL={all_empty_clean}\n"
        f"CH1B_MODEL_VERDICT={verdict}\n"
        + "\n".join(
            f"{a}: empty_clean={g['CH1B_EMPTY_CLEAN']} fixes={g['CH1B_FIXES_ABOVE_CONTROLS']} "
            f"ret={g['CH1B_RETENTION_SAFE']} dark_sel={g['CH1B_DARK_SELECTIVE']} "
            f"net={g['net_gain']} ret_acc={g['ret_acc']} wt_kl={g['wt_kl']} wt_top1={g['wt_top1']}"
            for a, g in arm_gates.items()
        )
        + "\nALL_DONE\n"
    )
    log(args.tag, f"DONE in {summary['elapsed_sec']}s | EMPTY_CLEAN={all_empty_clean} | VERDICT={verdict}")


if __name__ == "__main__":
    main()
