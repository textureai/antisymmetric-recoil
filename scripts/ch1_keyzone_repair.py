#!/usr/bin/env python3
"""
CH-1: Orthogonal Key-Zone Self-Repair vs. Chantless Late-MLP Binary Switches & Unconstrained LoRA.

2x2 Factorial (depth: mid key-zone [8..13] vs. late readout [28..35] x geometry: LoRA vs. exact Cayley orthogonal)
+ Chantless-style late-MLP STE binary neuron switching baseline (layers 28..35).

All 5 arms trained from 25 verified dark-memory mistakes under identical float32 replay_h0 KL + A-GEM,
and evaluated against all 4 blind controls (base, empty, flipped, shuffled) on:
  - eval_unseen_dark (100 disjoint-subject dark memories in target relations)
  - eval_unseen_non_dark (60 disjoint-subject non-dark misses; specificity control)
  - eval_retained_facts (300 disjoint-subject base-correct facts: 150 same-relation + 150 other-relation)
  - eval_wikitext (48 held-out 128-token WikiText-2 passages: KL, top-1 agreement, PPL delta)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def log(msg: str) -> None:
    print(f"[CH-1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Adapters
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
        X = xf.reshape(-1, self.d)  # (N, d)
        P = torch.cat([self.U, -self.V], dim=1)  # (d, 2r)
        Q = torch.cat([self.V, self.U], dim=1)   # (d, 2r)
        eye = torch.eye(2 * self.rank, device=P.device, dtype=torch.float32)
        M = eye + 0.5 * (Q.T @ P)                # (2r, 2r)
        Z = (X @ Q).T                            # (2r, N)
        W = torch.linalg.solve(M, Z)             # (2r, N)
        Y = X - W.T @ P.T                        # (N, d)
        return Y.reshape(shape).to(orig_dtype)


class ResidualLoRAAdapter(nn.Module):
    """Unconstrained rank-r additive residual LoRA (same 2*r*d parameter count as Cayley)."""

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


class BinaryFFNSwitchAdapter(nn.Module):
    """Chantless-style STE binary gates on gated-MLP hidden activations (input to down_proj)."""

    def __init__(self, intermediate_size: int, init_logit: float = 1.0):
        super().__init__()
        self.logits = nn.Parameter(torch.full((intermediate_size,), init_logit, dtype=torch.float32))
        self.hard_eval = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hard_eval:
            mask = (self.logits > 0.0).to(x.dtype)
        else:
            probs = torch.sigmoid(self.logits)
            hard = (probs > 0.5).float()
            mask = (hard - probs.detach() + probs).to(x.dtype)
        return x * mask

    def n_zeroed(self) -> int:
        return int((self.logits.detach() <= 0.0).sum().item())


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
    """Attaches adapters to target transformer layers and tracks residual norm drift."""

    def __init__(self, model, arm: str, layers: List[int], rank: int = 4):
        super().__init__()
        self.arm = arm
        self.layers = layers
        self.handles = []
        self.last_rel_norm_drifts: List[float] = []
        d = model.config.hidden_size
        inter = model.config.intermediate_size
        mods = {}
        for l in layers:
            if arm in ("mid_cayley", "late_cayley"):
                mods[str(l)] = CayleyResidualAdapter(d, rank=rank)
            elif arm in ("mid_lora", "late_lora"):
                mods[str(l)] = ResidualLoRAAdapter(d, rank=rank)
            elif arm == "late_ffn_switch":
                mods[str(l)] = BinaryFFNSwitchAdapter(inter, init_logit=0.5)
            else:
                raise ValueError(f"Unknown arm {arm}")
        self.adapters = nn.ModuleDict(mods)

    def attach(self, model, track_norm: bool = False) -> None:
        self.detach()
        self.last_rel_norm_drifts = []
        for l in self.layers:
            ad = self.adapters[str(l)]
            if self.arm == "late_ffn_switch":
                def pre_hook(_mod, inputs, _ad=ad):
                    return (_ad(inputs[0]),)
                h = model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre_hook)
            else:
                def post_hook(_mod, _inp, output, _ad=ad, _track=track_norm):
                    if isinstance(output, tuple):
                        h0 = output[0]
                        h1 = _ad(h0)
                        if _track:
                            n0 = h0.detach().float().norm(dim=-1) + 1e-8
                            n1 = h1.detach().float().norm(dim=-1)
                            self.last_rel_norm_drifts.append(float(((n1 - n0).abs() / n0).mean().item()))
                        return (h1,) + output[1:]
                    h1 = _ad(output)
                    if _track:
                        n0 = output.detach().float().norm(dim=-1) + 1e-8
                        n1 = h1.detach().float().norm(dim=-1)
                        self.last_rel_norm_drifts.append(float(((n1 - n0).abs() / n0).mean().item()))
                    return h1
                h = model.model.layers[l].register_forward_hook(post_hook)
            self.handles.append(h)

    def detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def set_eval_hard(self, flag: bool) -> None:
        for ad in self.adapters.values():
            if isinstance(ad, BinaryFFNSwitchAdapter):
                ad.hard_eval = flag

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def switch_stats(self) -> Optional[dict]:
        if self.arm != "late_ffn_switch":
            return None
        total = sum(ad.logits.numel() for ad in self.adapters.values())
        zeroed = sum(ad.n_zeroed() for ad in self.adapters.values())
        return {"total_rows": total, "zeroed_rows": zeroed, "zeroed_frac": round(zeroed / max(1, total), 5)}


# ---------------------------------------------------------------------------
# Dataset Mining: Dark Memories, Known Facts, WikiText Retention
# ---------------------------------------------------------------------------

def mine_splits(model, tok, device: torch.device, max_rows: int = 8000, seed: int = 42) -> dict:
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
    log(f"Loaded {len(rows)} deduplicated CounterFact prompts for dark-memory mining.")

    # Step 1: 0-shot screen on frozen base model
    known_by_rel: Dict[str, List[dict]] = defaultdict(list)
    miss_by_rel: Dict[str, List[dict]] = defaultdict(list)
    rel_answer_ids: Dict[str, set] = defaultdict(set)
    for r in rows:
        rel_answer_ids[r["relation_id"]].add(r["target_id"])

    # Also capture 0-shot final-pos logits for relation-ranking check
    with torch.no_grad():
        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            max_len = max(len(x["input_ids"]) for x in batch)
            inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            lpos = []
            for bi, x in enumerate(batch):
                L = len(x["input_ids"])
                inp[bi, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
                mask[bi, :L] = 1
                lpos.append(L - 1)
            logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
            final_logits = logits[torch.arange(len(batch), device=device), torch.tensor(lpos, device=device)].float()
            preds = final_logits.argmax(dim=-1).cpu().tolist()
            for bi, (x, pred) in enumerate(zip(batch, preds)):
                rel = x["relation_id"]
                if pred == x["target_id"]:
                    known_by_rel[rel].append(x)
                else:
                    # Check relation-ranking dark memory criterion (rank-1 among up to 50 relation answers)
                    cand_ids = sorted(rel_answer_ids[rel])[:50]
                    if x["target_id"] not in cand_ids:
                        cand_ids = cand_ids[:49] + [x["target_id"]]
                    cand_t = torch.tensor(cand_ids, device=device)
                    cand_scores = final_logits[bi, cand_t]
                    top_cand = cand_ids[int(cand_scores.argmax().item())]
                    x_copy = dict(x)
                    x_copy["dark_rank1"] = bool(top_cand == x["target_id"])
                    miss_by_rel[rel].append(x_copy)

    # Pick top 6 relations with >= 15 known facts and >= 80 misses
    elig_rels = [
        rel for rel in miss_by_rel
        if len(known_by_rel[rel]) >= 15 and len(miss_by_rel[rel]) >= 80
    ]
    elig_rels.sort(key=lambda r: -len(miss_by_rel[r]))
    target_rels = elig_rels[:6]
    log(
        "Target relations for dark-memory repair: "
        + ", ".join(f"{r}(known={len(known_by_rel[r])},miss={len(miss_by_rel[r])})" for r in target_rels)
    )

    # Step 2: Check 3-shot ICL dark-memory criterion on misses in target_rels
    dark_by_rel: Dict[str, List[dict]] = defaultdict(list)
    nondark_by_rel: Dict[str, List[dict]] = defaultdict(list)
    used_icl_subjs = set()

    with torch.no_grad():
        for rel in target_rels:
            # Reserve 3 distinct-answer known facts as ICL shots (exclude them from eval retention!)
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
            misses = miss_by_rel[rel][:450]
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
    log(f"Mined dark memories in target rels: dark={total_dark}, non_dark={total_nondark} "
        f"(dark frac={total_dark/max(1, total_dark+total_nondark):.3f})")

    # Step 3: Build strictly subject-disjoint splits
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

    # Known facts: replay (64) + eval_retained_same_rel (150) + eval_retained_other_rel (150)
    same_rel_known = []
    for r in target_rels:
        for x in known_by_rel[r]:
            if x["subject_norm"] not in used_subjs:
                same_rel_known.append(x)
    other_rel_known = []
    for r, arr in known_by_rel.items():
        if r not in target_rels:
            for x in arr:
                if x["subject_norm"] not in used_subjs:
                    other_rel_known.append(x)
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

    # WikiText-2 test passages (64 chunks of 128 tokens: 16 replay + 48 eval)
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n".join(x["text"] for x in wt if len(x["text"].strip()) > 40)
    wt_ids = tok.encode(full_text, add_special_tokens=False)
    chunks = [wt_ids[i : i + 128] for i in range(0, min(len(wt_ids) - 128, 64 * 128), 128)][:64]
    replay_text = chunks[:16]
    eval_wikitext = chunks[16:64]

    log(
        f"Splits ready: train_mistakes={len(train_mistakes)}, eval_unseen_dark={len(eval_unseen_dark)}, "
        f"eval_unseen_non_dark={len(eval_unseen_non_dark)}, replay_facts={len(replay_facts)}, "
        f"eval_retained={len(eval_retained_facts)} (same={len(eval_retained_same)}, other={len(eval_retained_other)}), "
        f"replay_wt={len(replay_text)}, eval_wt={len(eval_wikitext)}"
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
# Batched Forward Helpers & Evaluation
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


@torch.no_grad()
def precompute_base_outputs(model, tok, splits: dict, device: torch.device) -> dict:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # Replay facts log-probs (float32 on GPU)
    inp, mask, lpos = batch_pad(splits["replay_facts"], pad_id, device)
    logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
    rf_logp = F.log_softmax(logits[torch.arange(len(lpos), device=device), lpos].float(), dim=-1)

    # Replay WikiText log-probs (16 x 127 x V stored on CPU fp16/fp32; 16*127*151k*4 ~ 1.2GB, fits easily on CPU!)
    rt_inp = torch.tensor(splits["replay_text"], dtype=torch.long, device=device)
    rt_logp_list = []
    for i in range(0, len(rt_inp), 4):
        out = model(input_ids=rt_inp[i : i + 4], use_cache=False).logits[:, :-1, :].float()
        rt_logp_list.append(F.log_softmax(out, dim=-1).cpu())
    rt_logp = torch.cat(rt_logp_list, dim=0)  # (16, 127, V) on CPU

    # Eval WikiText base log-probs & top-1 & NLL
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
        "rf_inp": inp,
        "rf_mask": mask,
        "rf_lpos": lpos,
        "rf_logp": rf_logp,
        "rt_inp": rt_inp,
        "rt_logp": rt_logp,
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
def eval_wikitext_retention(model, base_cache: dict, device: torch.device, base_model_ref=None) -> dict:
    """Compute WikiText KL(base || edited), top-1 agreement, and NLL/PPL delta."""
    # Note: we recompute base logits on-the-fly with adapters detached? Even cleaner: pass base_logp per batch!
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
def eval_wikitext_kl_exact(model, bank: HookedAdapterBank, base_cache: dict, device: torch.device) -> float:
    """Compute exact mean token KL(p_base || p_edited) on eval_wikitext by toggling hooks."""
    ew_inp = base_cache["ew_inp"]
    kl_sum = 0.0
    tok_cnt = 0
    for i in range(0, len(ew_inp), 8):
        b = ew_inp[i : i + 8]
        bank.detach()
        base_out = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
        logp_base = F.log_softmax(base_out, dim=-1)
        p_base = logp_base.exp()
        bank.attach(model, track_norm=False)
        edit_out = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
        logp_edit = F.log_softmax(edit_out, dim=-1)
        kl = (p_base * (logp_base - logp_edit)).sum(dim=-1)
        kl_sum += float(kl.sum().item())
        tok_cnt += kl.numel()
    return kl_sum / max(1, tok_cnt)


# ---------------------------------------------------------------------------
# A-GEM Training Loop (Matched Across All 5 Arms x 4 Controls)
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


def run_arm_control(
    model,
    tok,
    arm: str,
    control: str,
    layers: List[int],
    splits: dict,
    base_cache: dict,
    device: torch.device,
    steps: int = 60,
    rank: int = 4,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    bank = HookedAdapterBank(model, arm=arm, layers=layers, rank=rank).to(device)
    bank.attach(model, track_norm=False)
    params = list(bank.parameters())

    # Prepare training targets according to control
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
        # Ensure derangement as much as possible
        for i in range(len(t_list)):
            if t_list[perm[i]] == t_list[i]:
                swap_j = (i + 1) % len(t_list)
                perm[i], perm[swap_j] = perm[swap_j], perm[i]
        tr_targets = torch.tensor([t_list[j] for j in perm], dtype=torch.long, device=device)
    elif control == "empty":
        tr_targets = None
    else:
        raise ValueError(f"Unknown control {control}")

    lr = 5e-2 if arm == "late_ffn_switch" else 3e-3
    replay_weight = 1.0
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    n_rf = base_cache["rf_inp"].shape[0]
    n_rt = base_cache["rt_inp"].shape[0]
    agem_projections = 0
    final_lesson_loss = 0.0
    final_replay_kl = 0.0

    for step in range(steps):
        opt.zero_grad(set_to_none=True)

        # 1. Replay gradient g_old (facts KL + WikiText KL)
        rf_idx = torch.arange((step * 16) % n_rf, ((step * 16) % n_rf) + 16, device=device) % n_rf
        rf_logits = model(
            input_ids=base_cache["rf_inp"][rf_idx],
            attention_mask=base_cache["rf_mask"][rf_idx],
            use_cache=False,
        ).logits
        rf_sel = rf_logits[torch.arange(len(rf_idx), device=device), base_cache["rf_lpos"][rf_idx]].float()
        rf_logp_cur = F.log_softmax(rf_sel, dim=-1)
        rf_logp_ref = base_cache["rf_logp"][rf_idx]
        kl_rf = (rf_logp_ref.exp() * (rf_logp_ref - rf_logp_cur)).sum(dim=-1).mean()

        rt_idx = torch.arange((step * 2) % n_rt, ((step * 2) % n_rt) + 2, device=device) % n_rt
        rt_logits = model(input_ids=base_cache["rt_inp"][rt_idx], use_cache=False).logits[:, :-1, :].float()
        rt_logp_cur = F.log_softmax(rt_logits, dim=-1)
        rt_logp_ref = base_cache["rt_logp"][rt_idx.cpu()].to(device)
        kl_rt = (rt_logp_ref.exp() * (rt_logp_ref - rt_logp_cur)).sum(dim=-1).mean()

        loss_replay = kl_rf + kl_rt
        final_replay_kl = float(loss_replay.detach().item())
        loss_replay.backward()
        g_old = flatten_grads(params)

        if control == "empty":
            set_flat_grads(params, replay_weight * g_old)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            continue

        # 2. Lesson gradient g_new on the 25 mistakes
        opt.zero_grad(set_to_none=True)
        tr_logits = model(input_ids=tr_inp, attention_mask=tr_mask, use_cache=False).logits
        tr_sel = tr_logits[torch.arange(len(tr_lpos), device=device), tr_lpos].float()
        loss_lesson = F.cross_entropy(tr_sel, tr_targets)
        final_lesson_loss = float(loss_lesson.detach().item())
        loss_lesson.backward()
        g_new = flatten_grads(params)

        # 3. A-GEM projection if lesson conflicts with replay
        dot = torch.dot(g_new, g_old)
        if dot.item() < 0.0:
            denom = torch.dot(g_old, g_old) + 1e-8
            g_new = g_new - (dot / denom) * g_old
            agem_projections += 1

        g_total = g_new + replay_weight * g_old
        set_flat_grads(params, g_total)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    # Evaluation (hard binary switches for late_ffn_switch, exact norm tracking for residual adapters)
    bank.set_eval_hard(True)
    bank.attach(model, track_norm=True)

    tr_h, tr_n, tr_acc = eval_fact_accuracy(model, tok, splits["train_mistakes"], device)
    ud_h, ud_n, ud_acc = eval_fact_accuracy(model, tok, splits["eval_unseen_dark"], device)
    un_h, un_n, un_acc = eval_fact_accuracy(model, tok, splits["eval_unseen_non_dark"], device)
    rs_h, rs_n, rs_acc = eval_fact_accuracy(model, tok, splits["eval_retained_same"], device)
    ro_h, ro_n, ro_acc = eval_fact_accuracy(model, tok, splits["eval_retained_other"], device)
    ret_h = rs_h + ro_h
    ret_n = rs_n + ro_n
    ret_acc = ret_h / max(1, ret_n)
    ret_broken = ret_n - ret_h

    wt_metrics = eval_wikitext_retention(model, base_cache, device)
    wt_kl = eval_wikitext_kl_exact(model, bank, base_cache, device)
    wt_metrics["wt_kl"] = round(wt_kl, 6)

    mean_norm_drift = float(np.mean(bank.last_rel_norm_drifts)) if bank.last_rel_norm_drifts else 0.0
    max_norm_drift = float(np.max(bank.last_rel_norm_drifts)) if bank.last_rel_norm_drifts else 0.0
    sw_stats = bank.switch_stats()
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
        "agem_projections": agem_projections,
        "final_lesson_loss": round(final_lesson_loss, 5),
        "final_replay_kl": round(final_replay_kl, 6),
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
        "rel_norm_drift_mean": round(mean_norm_drift, 7),
        "rel_norm_drift_max": round(max_norm_drift, 7),
        "switch_stats": sw_stats,
    }
    log(
        f"  [{arm:15s} | {control:8s}] tr={tr_h:2d}/{tr_n} | unseen_dark={ud_h:3d}/{ud_n} ({ud_acc:.3f}) | "
        f"nondark={un_h:2d}/{un_n} | ret={ret_acc:.4f} (broken={ret_broken:3d}, same={rs_acc:.3f}, other={ro_acc:.3f}) | "
        f"wt_kl={wt_kl:.5f} wt_top1={wt_metrics['wt_top1_agree']:.4f} | norm_drift={mean_norm_drift:.2e}"
        + (f" | sw_zero={sw_stats['zeroed_rows']}/{sw_stats['total_rows']}" if sw_stats else "")
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-3B")
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.time()

    drift_check = verify_cayley_orthogonality(device)
    log(f"Verified Woodbury Cayley exact orthogonality (max norm drift = {drift_check:.2e}).")

    log(f"Loading {args.model_id} on {device} ...")
    tok = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    nL = model.config.num_hidden_layers
    mid_layers = list(range(int(round(0.22 * nL)), int(round(0.38 * nL))))  # 8..13 for L=36
    late_layers = list(range(nL - 8, nL))                                    # 28..35 for L=36
    log(f"Model L={nL}, d={model.config.hidden_size}, inter={model.config.intermediate_size} | "
        f"mid_layers={mid_layers} | late_layers={late_layers}")

    splits = mine_splits(model, tok, device, max_rows=8000, seed=args.seed)
    base_cache = precompute_base_outputs(model, tok, splits, device)

    # Evaluate untouched base
    b_ud_h, b_ud_n, b_ud_acc = eval_fact_accuracy(model, tok, splits["eval_unseen_dark"], device)
    b_ret_h, b_ret_n, b_ret_acc = eval_fact_accuracy(model, tok, splits["eval_retained_facts"], device)
    base_eval = {
        "unseen_dark_fixed": b_ud_h,
        "unseen_dark_total": b_ud_n,
        "unseen_dark_fix_rate": round(b_ud_acc, 5),
        "retained_total_acc": round(b_ret_acc, 5),
        "retained_broken": b_ret_n - b_ret_h,
        "base_wt_nll": round(base_cache["base_wt_nll"], 5),
        "base_wt_ppl": round(base_cache["base_wt_ppl"], 4),
    }
    log(f"Base sanity: unseen_dark={b_ud_h}/{b_ud_n} (should be 0), retained={b_ret_h}/{b_ret_n} (should be 1.0), wt_ppl={base_eval['base_wt_ppl']:.3f}")

    arms_cfg = [
        ("late_ffn_switch", late_layers),
        ("late_lora", late_layers),
        ("late_cayley", late_layers),
        ("mid_lora", mid_layers),
        ("mid_cayley", mid_layers),
    ]
    controls = ["real", "empty", "flipped", "shuffled"]

    results: Dict[str, Dict[str, dict]] = {}
    for arm, layers in arms_cfg:
        log(f"=== Running arm: {arm} (layers {layers}) ===")
        results[arm] = {}
        for ctrl in controls:
            results[arm][ctrl] = run_arm_control(
                model, tok, arm, ctrl, layers, splits, base_cache, device,
                steps=args.steps, rank=args.rank, seed=args.seed,
            )

    # Score Precommitted Gates per arm
    arm_gates = {}
    for arm, _ in arms_cfg:
        r_real = results[arm]["real"]
        max_ctrl_rate = max(
            base_eval["unseen_dark_fix_rate"],
            results[arm]["empty"]["unseen_dark_fix_rate"],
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
            and r_real["wikitext"]["wt_kl"] <= 0.05
            and r_real["wikitext"]["wt_top1_agree"] >= 0.95
        )
        dark_sel = r_real["unseen_dark_fix_rate"] > r_real["unseen_nondark_fix_rate"]
        arm_gates[arm] = {
            "CH1_FIXES_ABOVE_CONTROLS": bool(fixes_above_ctrl),
            "CH1_RETENTION_SAFE": bool(ret_safe),
            "CH1_DARK_SELECTIVE": bool(dark_sel),
            "real_minus_max_ctrl_pp": round(100.0 * (r_real["unseen_dark_fix_rate"] - max_ctrl_rate), 2),
            "real_minus_shuf_fixes": r_real["unseen_dark_fixed"] - shuf_fixes,
            "net_gain": r_real["net_gain_dark_minus_broken"],
            "wt_kl": r_real["wikitext"]["wt_kl"],
        }

    # Overall CH1_MAIN_VERDICT
    mc = arm_gates["mid_cayley"]
    ml = arm_gates["mid_lora"]
    lf = arm_gates["late_ffn_switch"]
    ll = arm_gates["late_lora"]
    lc = arm_gates["late_cayley"]
    mc_pass = mc["CH1_FIXES_ABOVE_CONTROLS"] and mc["CH1_RETENTION_SAFE"]
    ml_pass = ml["CH1_FIXES_ABOVE_CONTROLS"] and ml["CH1_RETENTION_SAFE"]
    any_pass = any(g["CH1_FIXES_ABOVE_CONTROLS"] and g["CH1_RETENTION_SAFE"] for g in arm_gates.values())

    if mc_pass and mc["net_gain"] > lf["net_gain"] and mc["net_gain"] > ml["net_gain"] and mc["wt_kl"] <= ml["wt_kl"] + 1e-4:
        main_verdict = "PASS_ORTHOGONAL_KEYZONE"
    elif mc_pass and ml_pass and min(mc["net_gain"], ml["net_gain"]) > max(lf["net_gain"], ll["net_gain"], lc["net_gain"]) and abs(mc["net_gain"] - ml["net_gain"]) < 2:
        main_verdict = "PASS_DEPTH_DOMINANT"
    elif any_pass or any(g["CH1_FIXES_ABOVE_CONTROLS"] for g in arm_gates.values()):
        main_verdict = "PARTIAL"
    else:
        main_verdict = "FAIL"

    summary = {
        "experiment": "CH-1",
        "model_id": args.model_id,
        "elapsed_sec": round(time.time() - t0, 2),
        "cayley_unit_test_max_drift": drift_check,
        "mid_layers": mid_layers,
        "late_layers": late_layers,
        "target_rels": splits["target_rels"],
        "mining_stats": splits["mining_stats"],
        "base_eval": base_eval,
        "main_verdict": main_verdict,
        "arm_gates": arm_gates,
        "arms": results,
    }
    (out_dir / "ch1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "CH1_MANIFEST.txt").write_text(
        f"experiment=CH-1\nmodel_id={args.model_id}\nelapsed_sec={summary['elapsed_sec']}\n"
        f"CH1_MAIN_VERDICT={main_verdict}\n"
        + "\n".join(
            f"{a}: fixes_pass={g['CH1_FIXES_ABOVE_CONTROLS']} ret_pass={g['CH1_RETENTION_SAFE']} "
            f"dark_sel={g['CH1_DARK_SELECTIVE']} net={g['net_gain']} wt_kl={g['wt_kl']}"
            for a, g in arm_gates.items()
        )
        + "\nALL_DONE\n"
    )
    log(f"DONE in {summary['elapsed_sec']}s | CH1_MAIN_VERDICT={main_verdict}")


if __name__ == "__main__":
    main()
