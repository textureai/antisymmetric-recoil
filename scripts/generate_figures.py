#!/usr/bin/env python3
"""Regenerate all 4 paper figures from results/*.json into paper/figures/."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_keyzone_paper")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#1F5FA8"
LIGHT_BLUE = "#5B9BD5"
ORANGE = "#C8501E"
AMBER = "#D9822B"
GREEN = "#2E8540"
PURPLE = "#7A4FA3"
GREY = "#6B6B6B"
LIGHT_GREY = "#D8DCE2"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.3,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "-",
    "savefig.bbox": "tight",
    "savefig.dpi": 220,
})


def load_data():
    pk1 = json.loads((RES / "pk1_summary.json").read_text())
    ch1 = json.loads((RES / "ch1_summary.json").read_text())
    ch1c_q = json.loads((RES / "ch1c_qwen3b_summary.json").read_text())
    ch1c_g = json.loads((RES / "ch1c_granite2b_summary.json").read_text())
    return pk1, ch1, ch1c_q, ch1c_g


def make_fig1_antisymmetric_recoil(ch1c_q: dict, ch1c_g: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(13.6, 4.3), gridspec_kw={"width_ratios": [1.18, 1.15, 1.05]}
    )

    groups = [
        ("Qwen\n$d_{\\mathrm{act}}{=}4$", ch1c_q, "mid_lora_r4", "mid_cayley_r2"),
        ("Qwen\n$d_{\\mathrm{act}}{=}8$", ch1c_q, "mid_lora_r8", "mid_cayley_r4"),
        ("Granite\n$d_{\\mathrm{act}}{=}4$", ch1c_g, "mid_lora_r4", "mid_cayley_r2"),
        ("Granite\n$d_{\\mathrm{act}}{=}8$", ch1c_g, "mid_lora_r8", "mid_cayley_r4"),
    ]
    x = np.arange(len(groups))
    w = 0.34

    kl_l_m = [d["aggregate"][al]["wt_kl"]["mean"] * 1000 for _, d, al, _ in groups]
    kl_l_s = [d["aggregate"][al]["wt_kl"]["sd"] * 1000 for _, d, al, _ in groups]
    kl_c_m = [d["aggregate"][ac]["wt_kl"]["mean"] * 1000 for _, d, _, ac in groups]
    kl_c_s = [d["aggregate"][ac]["wt_kl"]["sd"] * 1000 for _, d, _, ac in groups]

    ax1.bar(
        x - w / 2, kl_l_m, yerr=kl_l_s, width=w, color=BLUE, edgecolor="black", linewidth=0.5,
        capsize=3, error_kw={"lw": 1.0}, label="Asymmetric LoRA ($r{=}4,8$)"
    )
    ax1.bar(
        x + w / 2, kl_c_m, yerr=kl_c_s, width=w, color=ORANGE, edgecolor="black", linewidth=0.5,
        capsize=3, error_kw={"lw": 1.0}, label="Skew-sym Cayley ($r{=}2,4$)"
    )

    for i, (lm, ls, cm, cs) in enumerate(zip(kl_l_m, kl_l_s, kl_c_m, kl_c_s)):
        ratio = cm / lm
        ax1.text(
            i + w / 2, cm + cs + 0.7, f"{ratio:.2f}×", ha="center", va="bottom",
            fontsize=8.2, color=ORANGE, fontweight="bold"
        )
        ax1.text(
            i - w / 2, lm + ls + 0.5, f"{lm:.1f}", ha="center", va="bottom",
            fontsize=7.3, color=BLUE, fontweight="bold"
        )

    ax1.annotate(
        "LoRA $r{:}4{\\to}8$:\n0.92× (flat/down)",
        xy=(0.83, kl_l_m[1] + kl_l_s[1] + 2.2), xytext=(0.40, 21.8),
        fontsize=7.3, color=BLUE, ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#EEF4FB", ec=BLUE, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
    )
    ax1.axvline(1.5, color="#BBBBBB", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups])
    ax1.set_ylabel("WikiText-2 KL ($\\times 10^{-3}$ nats, 3-seed mean $\\pm$ SD)")
    ax1.set_ylim(0, 26.8)
    ax1.set_title("(a) Matched-footprint off-task KL")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    ang_l_m = [d["aggregate"][al]["wt_angle_deg"]["mean"] for _, d, al, _ in groups]
    ang_l_s = [d["aggregate"][al]["wt_angle_deg"]["sd"] for _, d, al, _ in groups]
    ang_c_m = [d["aggregate"][ac]["wt_angle_deg"]["mean"] for _, d, _, ac in groups]
    ang_c_s = [d["aggregate"][ac]["wt_angle_deg"]["sd"] for _, d, _, ac in groups]

    ax2.bar(
        x - w / 2, ang_l_m, yerr=ang_l_s, width=w, color=BLUE, edgecolor="black", linewidth=0.5,
        capsize=3, error_kw={"lw": 1.0}, label="Asymmetric LoRA (<0.11% rad)"
    )
    ax2.bar(
        x + w / 2, ang_c_m, yerr=ang_c_s, width=w, color=ORANGE, edgecolor="black", linewidth=0.5,
        capsize=3, error_kw={"lw": 1.0}, label="Skew-sym Cayley (0.03% rad)"
    )

    for i, (lm, ls, cm, cs) in enumerate(zip(ang_l_m, ang_l_s, ang_c_m, ang_c_s)):
        ratio = cm / lm
        ax2.text(
            i + w / 2, cm + cs + 0.05, f"{cm:.2f}°\n({ratio:.2f}×)", ha="center", va="bottom",
            fontsize=7.4, color=ORANGE, fontweight="bold"
        )
        ax2.text(
            i - w / 2, lm + ls + 0.05, f"{lm:.2f}°", ha="center", va="bottom",
            fontsize=7.3, color=BLUE, fontweight="bold"
        )

    ax2.axvline(1.5, color="#BBBBBB", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel("Mean WikiText-2 rotation angle (deg)")
    ax2.set_ylim(0, 2.45)
    ax2.set_title("(b) Matched-footprint off-task rotation")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    cay_arms = [
        ("Qwen\nMid $r{=}2$", ch1c_q, "mid_cayley_r2"),
        ("Qwen\nMid $r{=}4$", ch1c_q, "mid_cayley_r4"),
        ("Qwen\nLate $r{=}4$", ch1c_q, "late_cayley_r4"),
        ("Gran.\nMid $r{=}2$", ch1c_g, "mid_cayley_r2"),
        ("Gran.\nMid $r{=}4$", ch1c_g, "mid_cayley_r4"),
        ("Gran.\nLate $r{=}4$", ch1c_g, "late_cayley_r4"),
    ]
    xc = np.arange(len(cay_arms))
    wc = 0.35
    vu_m = [d["aggregate"][a]["cayley_vu_norm_wt"]["mean"] * 100 for _, d, a in cay_arms]
    vu_s = [d["aggregate"][a]["cayley_vu_norm_wt"]["sd"] * 100 for _, d, a in cay_arms]
    uv_m = [d["aggregate"][a]["cayley_uv_norm_wt"]["mean"] * 100 for _, d, a in cay_arms]
    uv_s = [d["aggregate"][a]["cayley_uv_norm_wt"]["sd"] * 100 for _, d, a in cay_arms]
    bal_m = [d["aggregate"][a]["cayley_conjugate_balance_wt"]["mean"] for _, d, a in cay_arms]

    ax3.bar(
        xc - wc / 2, vu_m, yerr=vu_s, width=wc, color=GREEN, edgecolor="black", linewidth=0.5,
        capsize=2.5, error_kw={"lw": 0.9}, label="Write term $\\|V(U^\\top h)\\|/\\|h\\|$"
    )
    ax3.bar(
        xc + wc / 2, uv_m, yerr=uv_s, width=wc, color=PURPLE, edgecolor="black", linewidth=0.5,
        capsize=2.5, error_kw={"lw": 0.9}, label="Recoil term $\\|U(V^\\top h)\\|/\\|h\\|$"
    )
    for i, (vm, vs, um, us, bm) in enumerate(zip(vu_m, vu_s, uv_m, uv_s, bal_m)):
        top = max(vm + vs, um + us) + 0.08
        ax3.text(i, top, f"{bm:.2f}", ha="center", va="bottom", fontsize=7.2, color="#333333", fontweight="bold")

    ax3.axvline(2.5, color="#BBBBBB", linestyle="--", linewidth=0.9)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([c[0] for c in cay_arms], fontsize=7.6)
    ax3.set_ylabel("Relative term norm on WikiText-2 (%)")
    ax3.set_ylim(0, 3.10)
    ax3.set_title("(c) Direct conjugate recoil balance (Prop. 1)")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT / "fig1_antisymmetric_recoil.pdf")
    fig.savefig(OUT / "fig1_antisymmetric_recoil.png")
    plt.close(fig)


def make_fig2_ch1_pareto_and_empty(ch1: dict, ch1c_q: dict, ch1c_g: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    arm_meta = [
        ("late_ffn_switch", "Late FFN switch\n(STE, our config; 31.4% zeroed)", ORANGE, "X", (0.58, 49)),
        ("late_lora", "Late LoRA (L28–35)", "#666666", "s", (0.017, 57)),
        ("late_cayley", "Late Cayley (L28–35)", PURPLE, "D", (0.042, 34)),
        ("mid_lora", "Mid LoRA (L8–13)", BLUE, "o", (0.0033, 52)),
        ("mid_cayley", "Mid Cayley (L8–13)", GREEN, "^", (0.0075, 14)),
    ]
    for arm, lbl, col, mk, (tx, ty) in arm_meta:
        r = ch1["arms"][arm]["real"]
        kl = r["wikitext"]["wt_kl"]
        dark = r["unseen_dark_fixed"]
        brk = r["retained_broken"]
        ax1.scatter([kl], [dark], s=95 + 4.5 * brk, color=col, marker=mk, edgecolor="black", linewidth=0.7, zorder=5)
        ax1.annotate(
            f"{lbl}\n(brk={brk}, top1={r['wikitext']['wt_top1_agree']*100:.1f}%)",
            xy=(kl, dark),
            xytext=(tx, ty),
            fontsize=7.3,
            color=col,
            fontweight="bold" if "Mid" in lbl or "STE" in lbl else "normal",
            ha="right" if tx > 0.2 else "left",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.85, shrinkA=2, shrinkB=7),
        )

    ax1.axvline(0.05, color="#999999", linestyle=":", linewidth=1.0)
    ax1.text(0.053, 8, "CH-1 KL\ngate (0.05)", fontsize=7.2, color="#666666")
    ax1.set_xscale("log")
    ax1.set_xlim(0.003, 0.9)
    ax1.set_ylim(5, 76)
    ax1.set_xlabel("Held-out WikiText-2 KL(base $\\|$ edited) [nats, log scale]")
    ax1.set_ylabel("Unseen dark memories unlocked (/100)")
    ax1.set_title("(a) CH-1 on Qwen2.5-3B: binary switching vs. mid/late continuous")

    arms_order = [
        ("mid_lora", "mid_lora_r4", "Mid\nLoRA"),
        ("mid_cayley", "mid_cayley_r4", "Mid\nCayley"),
        ("late_lora", "late_lora_r4", "Late\nLoRA"),
        ("late_cayley", "late_cayley_r4", "Late\nCayley"),
    ]
    x = np.arange(len(arms_order))
    w = 0.25

    ch1_emp_kl = [ch1["arms"][a1]["empty"]["wikitext"]["wt_kl"] * 1000 for a1, _, _ in arms_order]
    ch1c_q_emp = [ch1c_q["empty_checks_seed0"][a2]["wt_kl"] * 1000 for _, a2, _ in arms_order]
    ch1c_g_emp = [ch1c_g["empty_checks_seed0"][a2]["wt_kl"] * 1000 for _, a2, _ in arms_order]

    b1 = ax2.bar(x - w, ch1_emp_kl, width=w, color=ORANGE, label="CH-1 empty (unmatched batch + const AdamW)")
    ax2.bar(x, ch1c_q_emp, width=w, color=BLUE, label="CH-1b/1c empty — Qwen2.5-3B (= 0.000)")
    ax2.bar(x + w, ch1c_g_emp, width=w, color=GREEN, label="CH-1b/1c empty — Granite-3.1-2B (= 0.000)")

    for bar, val, (a1, _, _) in zip(b1, ch1_emp_kl, arms_order):
        brk = ch1["arms"][a1]["empty"]["retained_broken"]
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.5,
            f"{val:.1f}\n(brk {brk})",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=ORANGE,
            fontweight="bold",
        )
    for xi in x:
        ax2.text(xi + 0.12, 0.5, "0.0", ha="center", va="bottom", fontsize=7.5, color=BLUE, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, _, lbl in arms_order])
    ax2.set_ylabel("Empty-control WikiText KL ($\\times 10^{-3}$ nats)")
    ax2.set_ylim(0, 24.5)
    ax2.set_title("(b) Empty-control audit: AdamW zero-KL artifact eliminated")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig2_ch1_pareto.pdf")
    fig.savefig(OUT / "fig2_ch1_pareto.png")
    plt.close(fig)


def make_fig3_ch1c_3seed_repair(ch1c_q: dict, ch1c_g: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.0))

    arms = ["mid_lora_r4", "mid_cayley_r2", "mid_lora_r8", "mid_cayley_r4", "late_lora_r4", "late_cayley_r4"]
    arm_labels = [
        "Mid LoRA\n($r{=}4,d{=}4$)",
        "Mid Cay.\n($r{=}2,d{=}4$)",
        "Mid LoRA\n($r{=}8,d{=}8$)",
        "Mid Cay.\n($r{=}4,d{=}8$)",
        "Late LoRA\n($r{=}4,d{=}4$)",
        "Late Cay.\n($r{=}4,d{=}8$)",
    ]
    arm_colors = [BLUE, ORANGE, LIGHT_BLUE, AMBER, "#7F8FA6", PURPLE]
    x = np.arange(len(arms))

    rows = [
        (ch1c_q, "Qwen/Qwen2.5-3B (L=36; mid 8–13 vs. late 28–35; 3 seeds)", 0),
        (ch1c_g, "ibm-granite/granite-3.1-2b-base (L=40; mid 9–14 vs. late 32–39; 3 seeds)", 1),
    ]

    for data, title_prefix, r_idx in rows:
        axL, axR = axes[r_idx]
        agg = data["aggregate"]

        real_m = [agg[a]["unseen_dark_real"]["mean"] for a in arms]
        real_s = [agg[a]["unseen_dark_real"]["sd"] for a in arms]
        flp_m = [agg[a]["unseen_dark_flipped"]["mean"] for a in arms]
        flp_s = [agg[a]["unseen_dark_flipped"]["sd"] for a in arms]
        brk_m = [agg[a]["extra_broken"]["mean"] for a in arms]
        brk_s = [agg[a]["extra_broken"]["sd"] for a in arms]

        w = 0.26
        axL.bar(
            x - w, real_m, yerr=real_s, width=w, color=BLUE, edgecolor="black", linewidth=0.5,
            capsize=2.5, error_kw={"lw": 0.9}, label="Unseen dark fixed (real, /100)"
        )
        axL.bar(
            x, flp_m, yerr=flp_s, width=w, color=LIGHT_GREY, edgecolor="#555555", linewidth=0.5,
            capsize=2.5, error_kw={"lw": 0.9}, label="Flipped control (/100)"
        )
        axL.bar(
            x + w, brk_m, yerr=brk_s, width=w, color=ORANGE, edgecolor="black", linewidth=0.5,
            capsize=2.5, error_kw={"lw": 0.9}, label="Extra facts broken vs. base (/300)"
        )

        for i, (rm, rs, bm, bs) in enumerate(zip(real_m, real_s, brk_m, brk_s)):
            axL.text(i - w, rm + rs + 1.0, f"{rm:.0f}", ha="center", va="bottom", fontsize=7.5, color=BLUE, fontweight="bold")
            axL.text(i + w, bm + bs + 1.0, f"+{bm:.1f}", ha="center", va="bottom", fontsize=7.3, color=ORANGE, fontweight="bold")

        axL.axvline(3.5, color="#BBBBBB", linestyle="--", linewidth=0.9)
        axL.set_xticks(x)
        axL.set_xticklabels(arm_labels, fontsize=7.7)
        axL.set_ylabel("Count (mean $\\pm$ SD, 3 seeds)")
        axL.set_ylim(0, 68 if r_idx == 0 else 65)
        axL.set_title(f"{title_prefix}\n(left) Factual dark-memory repair vs. collateral damage")
        if r_idx == 0:
            axL.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

        kl_m = [agg[a]["wt_kl"]["mean"] * 1000 for a in arms]
        kl_s = [agg[a]["wt_kl"]["sd"] * 1000 for a in arms]
        t1_m = [agg[a]["wt_top1"]["mean"] * 100 for a in arms]
        t1_s = [agg[a]["wt_top1"]["sd"] * 100 for a in arms]

        axR.bar(
            x, kl_m, yerr=kl_s, width=0.52, color=arm_colors, edgecolor="black", linewidth=0.5,
            capsize=3, error_kw={"lw": 0.9}
        )
        for i, (km, ks) in enumerate(zip(kl_m, kl_s)):
            axR.text(i, km + ks + 0.45, f"{km:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

        axR.axvline(3.5, color="#BBBBBB", linestyle="--", linewidth=0.9)
        axR.set_xticks(x)
        axR.set_xticklabels(arm_labels, fontsize=7.7)
        axR.set_ylabel("WikiText-2 KL ($\\times 10^{-3}$ nats, lower is better)")
        axR.set_ylim(0, 32.0 if r_idx == 0 else 58.0)
        axR.set_title("(right) General text fluency: WikiText-2 KL & top-1 agreement")

        axR2 = axR.twinx()
        axR2.spines["top"].set_visible(False)
        axR2.grid(False)
        axR2.errorbar(
            x, t1_m, yerr=t1_s, color="black", marker="o", linestyle="--", linewidth=1.1,
            markersize=4.5, capsize=2.5, label="WT top-1 agree (%)"
        )
        for xi, t1, t1sd in zip(x, t1_m, t1_s):
            axR2.text(
                xi, t1 + t1sd + 0.30, f"{t1:.1f}%", ha="center", va="bottom",
                fontsize=7.2, color="black",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
            )
        axR2.set_ylabel("WikiText-2 top-1 agreement (%)")
        axR2.set_ylim(84.0, 99.0) if r_idx == 0 else axR2.set_ylim(81.0, 99.0)
        if r_idx == 0:
            axR2.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.4)

    fig.tight_layout(h_pad=2.2, w_pad=2.4)
    fig.savefig(OUT / "fig3_ch1c_3seed_repair.pdf")
    fig.savefig(OUT / "fig3_ch1c_3seed_repair.png")
    plt.close(fig)


def make_fig4_pk1(pk1: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.22, 1.0]})

    pair_keys = [
        ("Qwen/Qwen2.5-3B -> Qwen/Qwen2.5-1.5B", "Qwen 3B\n→ 1.5B"),
        ("Qwen/Qwen2.5-1.5B -> Qwen/Qwen2.5-3B", "Qwen 1.5B\n→ 3B"),
        ("ibm-granite/granite-3.1-2b-base -> Qwen/Qwen2.5-3B", "Granite 2B\n→ Qwen 3B"),
        ("Qwen/Qwen2.5-3B -> ibm-granite/granite-3.1-2b-base", "Qwen 3B\n→ Granite 2B"),
    ]
    x = np.arange(len(pair_keys))
    w = 0.14

    series = [
        ("Self-swap (ceiling)", [pk1["pairs"][k]["test_acc"]["self_swap"] * 100 for k, _ in pair_keys], LIGHT_GREY, "#444444"),
        ("Procrustes (Frob)", [pk1["pairs"][k]["test_acc"]["procrustes_frob"] * 100 for k, _ in pair_keys], BLUE, BLUE),
        ("Procrustes (LS)", [pk1["pairs"][k]["test_acc"]["procrustes_ls"] * 100 for k, _ in pair_keys], LIGHT_BLUE, LIGHT_BLUE),
        ("Zero-pair lm_head", [pk1["pairs"][k]["test_acc"]["lm_head_midscale"] * 100 for k, _ in pair_keys], GREEN, GREEN),
        ("mKNN-selected", [pk1["pairs"][k]["test_acc"]["mknn_selected"] * 100 for k, _ in pair_keys], ORANGE, ORANGE),
        ("Max control", [
            max(pk1["pairs"][k]["test_acc"]["ctrl_shuffled_facts"], pk1["pairs"][k]["test_acc"]["ctrl_random_orth"]) * 100
            for k, _ in pair_keys
        ], GREY, GREY),
    ]

    offsets = np.linspace(-2.5 * w, 2.5 * w, len(series))
    for (label, vals, color, edge), off in zip(series, offsets):
        bars = ax1.bar(x + off, vals, width=w, label=label, color=color, edgecolor=edge, linewidth=0.6)
        if label in ("Zero-pair lm_head", "mKNN-selected"):
            for b, v in zip(bars, vals):
                ax1.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.7,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color=edge,
                    fontweight="bold",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in pair_keys])
    ax1.set_ylabel("CounterFact test transfer accuracy (%)")
    ax1.set_ylim(0, 56)
    ax1.set_title("(a) Cross-model factual transfer vs. zero-pair vocabulary gauge")
    ax1.legend(ncol=2, loc="upper right", frameon=True, framealpha=0.94)

    styles = [
        ("Qwen/Qwen2.5-3B -> Qwen/Qwen2.5-1.5B", "Qwen 3B → 1.5B", BLUE, "o", "-"),
        ("Qwen/Qwen2.5-1.5B -> Qwen/Qwen2.5-3B", "Qwen 1.5B → 3B", LIGHT_BLUE, "s", "--"),
        ("ibm-granite/granite-3.1-2b-base -> Qwen/Qwen2.5-3B", "Granite 2B → Qwen 3B", ORANGE, "^", "-"),
        ("Qwen/Qwen2.5-3B -> ibm-granite/granite-3.1-2b-base", "Qwen 3B → Granite 2B", PURPLE, "D", "--"),
    ]
    for k, lbl, col, mk, ls in styles:
        prof = pk1["pairs"][k]["depth_profile"]
        fracs = [p["frac"] for p in prof]
        traces = [p["align_R_vs_Rlm"]["normalized_trace"] for p in prof]
        ax2.plot(fracs, traces, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.7, markersize=5.2)

    ax2.axvspan(0.22, 0.38, color=GREEN, alpha=0.09, label="Mid key zone (22–38%)")
    ax2.set_xlabel("Matched fractional depth $\\ell / L$")
    ax2.set_ylabel(r"Gauge alignment $\frac{1}{d_{\min}}\mathrm{tr}(R_{\mathrm{mid}}(\ell)^\top R_{\mathrm{lm}})$")
    ax2.set_xlim(0.02, 0.89)
    ax2.set_ylim(0.0, 0.068)
    ax2.set_title("(b) Monotone rotation toward $R_{\\mathrm{lm}}$ with depth (4/4 pairs)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig4_pk1_gauge_depth.pdf")
    fig.savefig(OUT / "fig4_pk1_gauge_depth.png")
    plt.close(fig)


def main() -> None:
    pk1, ch1, ch1c_q, ch1c_g = load_data()
    make_fig1_antisymmetric_recoil(ch1c_q, ch1c_g)
    make_fig2_ch1_pareto_and_empty(ch1, ch1c_q, ch1c_g)
    make_fig3_ch1c_3seed_repair(ch1c_q, ch1c_g)
    make_fig4_pk1(pk1)
    print("Generated 4 figures in", OUT)


if __name__ == "__main__":
    main()
