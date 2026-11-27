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
ORANGE = "#C8501E"
GREEN = "#2E8540"
PURPLE = "#7A4FA3"
GREY = "#6B6B6B"
LIGHT_GREY = "#D8DCE2"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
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
    ch1b_q = json.loads((RES / "ch1b_qwen3b_summary.json").read_text())
    ch1b_g = json.loads((RES / "ch1b_granite2b_summary.json").read_text())
    return pk1, ch1, ch1b_q, ch1b_g


def make_fig1_pk1(pk1: dict) -> None:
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
        ("Procrustes (LS)", [pk1["pairs"][k]["test_acc"]["procrustes_ls"] * 100 for k, _ in pair_keys], "#6BA3D6", "#6BA3D6"),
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
        ("Qwen/Qwen2.5-1.5B -> Qwen/Qwen2.5-3B", "Qwen 1.5B → 3B", "#5B9BD5", "s", "--"),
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
    fig.savefig(OUT / "fig1_pk1_gauge_depth.pdf")
    fig.savefig(OUT / "fig1_pk1_gauge_depth.png")
    plt.close(fig)


def make_fig2_ch1_pareto_and_empty(ch1: dict, ch1b_q: dict, ch1b_g: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    arm_meta = [
        ("late_ffn_switch", "Late FFN switch\n(Chantless, 31.4% zeroed)", ORANGE, "X", (0.58, 49)),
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
            fontweight="bold" if "Mid" in lbl or "Chantless" in lbl else "normal",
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

    arms_order = ["mid_lora", "mid_cayley", "late_lora", "late_cayley"]
    arm_labels = ["Mid\nLoRA", "Mid\nCayley", "Late\nLoRA", "Late\nCayley"]
    x = np.arange(len(arms_order))
    w = 0.25

    ch1_emp_kl = [ch1["arms"][a]["empty"]["wikitext"]["wt_kl"] * 1000 for a in arms_order]
    ch1b_q_emp = [ch1b_q["arms"][a]["empty"]["wikitext"]["wt_kl"] * 1000 for a in arms_order]
    ch1b_g_emp = [ch1b_g["arms"][a]["empty"]["wikitext"]["wt_kl"] * 1000 for a in arms_order]

    b1 = ax2.bar(x - w, ch1_emp_kl, width=w, color=ORANGE, label="CH-1 empty (unmatched batch + const AdamW)")
    ax2.bar(x, ch1b_q_emp, width=w, color=BLUE, label="CH-1b empty — Qwen2.5-3B (= 0.000)")
    ax2.bar(x + w, ch1b_g_emp, width=w, color=GREEN, label="CH-1b empty — Granite-3.1-2B (= 0.000)")

    for bar, val, arm in zip(b1, ch1_emp_kl, arms_order):
        brk = ch1["arms"][arm]["empty"]["retained_broken"]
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
    ax2.set_xticklabels(arm_labels)
    ax2.set_ylabel("Empty-control WikiText KL ($\\times 10^{-3}$ nats)")
    ax2.set_ylim(0, 24.5)
    ax2.set_title("(b) Empty-control audit: AdamW zero-KL artifact eliminated")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig2_ch1_pareto.pdf")
    fig.savefig(OUT / "fig2_ch1_pareto.png")
    plt.close(fig)


def make_fig3_ch1b_crossfamily(ch1b_q: dict, ch1b_g: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8))

    arms = ["mid_lora", "mid_cayley", "late_lora", "late_cayley"]
    arm_labels = ["Mid LoRA", "Mid Cayley", "Late LoRA", "Late Cayley"]
    arm_colors = [BLUE, GREEN, "#8A9BB0", PURPLE]
    x = np.arange(len(arms))

    rows = [
        (ch1b_g, "ibm-granite/granite-3.1-2b-base (L=40; mid 9–14 vs. late 32–39)", 0),
        (ch1b_q, "Qwen/Qwen2.5-3B (L=36; mid 8–13 vs. late 28–35)", 1),
    ]

    for data, title_prefix, r_idx in rows:
        axL, axR = axes[r_idx]
        base_brk = data["base_eval"]["retained_broken"]

        real_dark = [data["arms"][a]["real"]["unseen_dark_fixed"] for a in arms]
        shuf_dark = [data["arms"][a]["shuffled"]["unseen_dark_fixed"] for a in arms]
        extra_brk = [data["arms"][a]["real"]["retained_broken"] - base_brk for a in arms]

        w = 0.24
        b_real = axL.bar(x - w, real_dark, width=w, color=BLUE, label="Unseen dark fixed (real, /100)")
        axL.bar(x, shuf_dark, width=w, color=LIGHT_GREY, edgecolor="#666666", linewidth=0.6, label="Shuffled control (/100)")
        b_brk = axL.bar(x + w, extra_brk, width=w, color=ORANGE, label="Extra facts broken vs. base (/300)")

        for bar, v in zip(b_real, real_dark):
            axL.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v}", ha="center", va="bottom", fontsize=8, color=BLUE, fontweight="bold")
        for bar, v in zip(b_brk, extra_brk):
            axL.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"+{v}", ha="center", va="bottom", fontsize=8, color=ORANGE, fontweight="bold")

        axL.set_xticks(x)
        axL.set_xticklabels(arm_labels)
        axL.set_ylabel("Count (fixes /100; extra broken /300)")
        axL.set_ylim(0, 56)
        axL.set_title(f"{title_prefix}\n(left) Factual dark-memory repair vs. collateral damage")
        if r_idx == 0:
            axL.legend(loc="upper right", frameon=True, framealpha=0.92)

        wt_kl = [data["arms"][a]["real"]["wikitext"]["wt_kl"] * 1000 for a in arms]
        wt_top1 = [data["arms"][a]["real"]["wikitext"]["wt_top1_agree"] * 100 for a in arms]
        bars = axR.bar(x, wt_kl, width=0.50, color=arm_colors, edgecolor="black", linewidth=0.6)
        for bar, v in zip(bars, wt_kl):
            axR.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        axR.set_xticks(x)
        axR.set_xticklabels(arm_labels)
        axR.set_ylabel("WikiText-2 KL ($\\times 10^{-3}$ nats, lower is better)")
        axR.set_ylim(0, 36 if r_idx == 0 else 13.5)
        axR.set_title("(right) General text fluency: WikiText-2 KL & top-1 agreement")

        axR2 = axR.twinx()
        axR2.spines["top"].set_visible(False)
        axR2.grid(False)
        axR2.plot(x, wt_top1, color="black", marker="o", linestyle="--", linewidth=1.2, markersize=5, label="WT top-1 agree (%)")
        for xi, t1 in zip(x, wt_top1):
            axR2.text(xi, t1 + 0.25, f"{t1:.1f}%", ha="center", va="bottom", fontsize=7.5, color="black")
        axR2.set_ylabel("WikiText-2 top-1 agreement (%)")
        axR2.set_ylim(91.5, 98.2)
        if r_idx == 0:
            axR2.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout(h_pad=2.2, w_pad=2.4)
    fig.savefig(OUT / "fig3_ch1b_crossfamily.pdf")
    fig.savefig(OUT / "fig3_ch1b_crossfamily.png")
    plt.close(fig)


def make_fig4_recoil_geometry(ch1b_q: dict, ch1b_g: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    groups = [
        ("Granite\nMid", ch1b_g, "mid_lora", "mid_cayley"),
        ("Granite\nLate", ch1b_g, "late_lora", "late_cayley"),
        ("Qwen\nMid", ch1b_q, "mid_lora", "mid_cayley"),
        ("Qwen\nLate", ch1b_q, "late_lora", "late_cayley"),
    ]
    x = np.arange(len(groups))
    w = 0.34

    ang_lora = [d["arms"][al]["real"]["geom_wikitext"]["mean_angle_deg"] for _, d, al, _ in groups]
    ang_cay = [d["arms"][ac]["real"]["geom_wikitext"]["mean_angle_deg"] for _, d, _, ac in groups]
    rad_lora = [d["arms"][al]["real"]["geom_wikitext"]["radial_energy_frac_mean"] * 100 for _, d, al, _ in groups]
    rad_cay = [d["arms"][ac]["real"]["geom_wikitext"]["radial_energy_frac_mean"] * 100 for _, d, _, ac in groups]

    b1 = ax1.bar(x - w / 2, ang_lora, width=w, color=BLUE, label="Asymmetric LoRA (read $A$, write $B$)")
    b2 = ax1.bar(x + w / 2, ang_cay, width=w, color=ORANGE, label="Skew-symmetric Cayley ($UV^\\top - VU^\\top$)")

    for bar, ang, rad in zip(b1, ang_lora, rad_lora):
        ax1.text(bar.get_x() + bar.get_width() / 2, ang + 0.04, f"{ang:.2f}°\n({rad:.2f}% rad)", ha="center", va="bottom", fontsize=7.0, color=BLUE, fontweight="bold")
    for bar, ang, rad in zip(b2, ang_cay, rad_cay):
        ax1.text(bar.get_x() + bar.get_width() / 2, ang + 0.04, f"{ang:.2f}°\n({rad:.2f}% rad)", ha="center", va="bottom", fontsize=7.0, color=ORANGE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups])
    ax1.set_ylabel("Mean off-task WikiText rotation angle (deg)")
    ax1.set_ylim(0, 2.35)
    ax1.set_title("(a) Off-task rotation & radial energy (LoRA is 99.9% tangential)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    pairs_plot = [
        ("Qwen Mid", ch1b_q, "mid_lora", "mid_cayley", BLUE, (0.02, 2.2)),
        ("Qwen Late", ch1b_q, "late_lora", "late_cayley", "#4E86BC", (-0.15, -3.5)),
        ("Granite Mid", ch1b_g, "mid_lora", "mid_cayley", GREEN, (0.04, 0.7)),
        ("Granite Late", ch1b_g, "late_lora", "late_cayley", PURPLE, (0.05, -1.2)),
    ]

    for lbl, d, al, ac, col, (dx_lbl, dy_lbl) in pairs_plot:
        rl = d["arms"][al]["real"]
        rc = d["arms"][ac]["real"]
        sel_l = rl["geom_unseen_dark"]["rel_delta_norm_mean"] / rl["geom_wikitext"]["rel_delta_norm_mean"]
        sel_c = rc["geom_unseen_dark"]["rel_delta_norm_mean"] / rc["geom_wikitext"]["rel_delta_norm_mean"]
        kl_l = rl["wikitext"]["wt_kl"] * 1000
        kl_c = rc["wikitext"]["wt_kl"] * 1000

        ax2.scatter([sel_l], [kl_l], color=col, marker="o", s=75, edgecolor="black", linewidth=0.7, zorder=5)
        ax2.scatter([sel_c], [kl_c], color=col, marker="^", s=85, edgecolor="black", linewidth=0.7, zorder=5)
        ax2.annotate(
            "",
            xy=(sel_c, kl_c),
            xytext=(sel_l, kl_l),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.6, shrinkA=5, shrinkB=5),
        )
        mid_x = 0.5 * (sel_l + sel_c) + dx_lbl
        mid_y = 0.5 * (kl_l + kl_c) + dy_lbl
        ratio_kl = kl_c / kl_l
        ax2.text(mid_x, mid_y, f"{lbl}\n({ratio_kl:.2f}× KL)", fontsize=7.6, color=col, fontweight="bold")

    ax2.scatter([], [], color="black", marker="o", s=55, label="Asymmetric LoRA")
    ax2.scatter([], [], color="black", marker="^", s=60, label="Skew-symmetric Cayley")
    ax2.set_xlabel("Input selectivity ratio $\\|\\Delta h_{\\mathrm{dark}}\\| / \\|\\Delta h_{\\mathrm{WT}}\\|$ (higher is better)")
    ax2.set_ylabel("Held-out WikiText-2 KL ($\\times 10^{-3}$ nats)")
    ax2.set_xlim(0.95, 2.22)
    ax2.set_ylim(2, 34)
    ax2.set_title("(b) Antisymmetric recoil: LoRA $\\rightarrow$ Cayley lowers selectivity & raises KL")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig4_recoil_geometry.pdf")
    fig.savefig(OUT / "fig4_recoil_geometry.png")
    plt.close(fig)


def main() -> None:
    pk1, ch1, ch1b_q, ch1b_g = load_data()
    make_fig1_pk1(pk1)
    make_fig2_ch1_pareto_and_empty(ch1, ch1b_q, ch1b_g)
    make_fig3_ch1b_crossfamily(ch1b_q, ch1b_g)
    make_fig4_recoil_geometry(ch1b_q, ch1b_g)
    print("Generated 4 figures in", OUT)


if __name__ == "__main__":
    main()
