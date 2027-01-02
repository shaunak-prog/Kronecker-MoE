#!/usr/bin/env python3
"""Render diagnostic + lineage figures from measured JSON artifacts.

Inputs
------
results/diagnostics/slow_learning_init.json   (from diagnose_slow_learning.py)

Outputs
-------
analysis/research/init_diagnostics.png|svg  (repo diagnostics incl. calibrated asymmetric/control)
paper/figures/init_birthscale.png|svg       (paper: asymmetric initialization vs dense only)
paper/figures/lineage.png|svg               (paper: CORE/V1/V2 + baselines)
paper/figures/kronecker_overview.png|svg     (algebra + stored-parameter accounting)
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

COLORS = {
    "dense": "#333333",
    "dense-moe": "#D55E00",
    "kronecker": "#0072B2",
    "kronecker-cal": "#009E73",
    "lowrank-moe": "#CC79A7",
}


def load_diag(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def init_figure(diag: dict, out_png: str, out_svg: str) -> None:
    order = [
        ("dense_66", "Dense\n66", "init"),
        ("dense_704", "Dense\n704", "init"),
        ("kronecker_r2", "Kron r2\nasymmetric", "asym"),
        ("kronecker_cal_r2", "Kron r2\ncalibrated\nasymmetric", "cal"),
        ("kronecker_r6", "Kron r6\nasymmetric", "asym"),
        ("kronecker_cal_r6", "Kron r6\ncalibrated\nasymmetric", "cal"),
        ("lowrank_r6", "Low-rank\nr6", "cal"),
    ]
    labels = [lab for _, lab, _ in order]
    ratios = [diag[k]["init"]["ratio_mean"] for k, _, _ in order]
    rms = [diag[k]["init"]["rms_mean"] for k, _, _ in order]
    ref = [diag[k]["init"]["dense_ref_mean"] for k, _, _ in order]
    grad_series = {}
    for k, _, _ in order:
        g = diag[k]["grad_groups_l2"]
        if "bank_A" in g:
            grad_series[k] = (g.get("bank_A", 0.0), g.get("bank_B", 0.0))
        elif "lowrank_U" in g:
            grad_series[k] = (g.get("lowrank_U", 0.0), g.get("lowrank_V", 0.0))
    xs = list(range(len(order)))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ax = axes[0]
    bar_colors = []
    for k, _, kind in order:
        ffn = diag[k]["config"]["ffn"]
        bar_colors.append(COLORS.get(ffn, "#777777"))
    ax.bar(xs, ratios, color=bar_colors, alpha=0.85, edgecolor="white")
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.003, 3)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel("Init RMS ratio (Kronecker / dense), log")
    ax.set_title("Init scale gap (ratio to dense default)")
    for i, r in enumerate(ratios):
        ax.text(i, r * 1.25, f"{r:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.grid(axis="y", alpha=0.25, which="both")

    ax = axes[1]
    width = 0.36
    for off, which in [(-width / 2, 0), (width / 2, 1)]:
        vals = [grad_series[k][which] if k in grad_series else 0.0
                for k, _, _ in order]
        ax.bar([x + off for x in xs], vals, width=width,
               color="#4C78A8" if which == 0 else "#F58518",
               label="leading factor (A / U)" if which == 0
               else "trailing factor (B / V)")
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel("Step-0 gradient L2 (symlog)")
    ax.set_title("Step-0 gradient norms by factor group")
    ax.legend(frameon=False, fontsize=6.6, loc="upper right")
    ax.grid(axis="y", alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_svg)
    plt.close(fig)


def init_birthscale_figure(diag: dict, out_png: str, out_svg: str) -> None:
    """Paper figure: asymmetric initialization vs dense reference (no calibrated/control configs)."""
    order = [
        ("dense_66", "Dense\nref (66)", "dense"),
        ("dense_704", "Dense\nref (704)", "dense"),
        ("kronecker_r2", "Kron r2\nasymmetric init", "kron"),
        ("kronecker_r6", "Kron r6\nasymmetric init", "kron"),
    ]
    xs = list(range(len(order)))
    ratios = [diag[k]["init"]["ratio_mean"] for k, _, _ in order]
    colors = ["#777777" if kind == "dense" else "#0072B2"
              for _, _, kind in order]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3))
    ax = axes[0]
    ax.bar(xs, ratios, color=colors, alpha=0.88, edgecolor="white")
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.004, 2.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab, _ in order], fontsize=6.8)
    ax.set_ylabel("Effective product RMS / dense default (log)")
    ax.set_title("Initialization scale relative to dense default")
    for i, r in enumerate(ratios):
        ax.text(i, min(r * 1.25, 1.8), f"{r:.3f}", ha="center",
                va="bottom", fontsize=6.8)
    ax.grid(axis="y", alpha=0.25, which="both")

    ax = axes[1]
    labels = ["Dense 66", "Dense 704", "Kron r2", "Kron r6"]
    dense_vals = [diag["dense_66"]["grad_groups_l2"].get("ffn_other", 0.0),
                  diag["dense_704"]["grad_groups_l2"].get("ffn_other", 0.0)]
    a_vals = [diag["kronecker_r2"]["grad_groups_l2"].get("bank_A", 0.0),
              diag["kronecker_r6"]["grad_groups_l2"].get("bank_A", 0.0)]
    b_vals = [diag["kronecker_r2"]["grad_groups_l2"].get("bank_B", 0.0),
              diag["kronecker_r6"]["grad_groups_l2"].get("bank_B", 0.0)]
    xpos = [0, 1, 2.7, 3.7]
    width = 0.72
    ax.bar(xpos[:2], dense_vals, width=width, color="#777777",
           label="dense FFN weights")
    ax.bar([xpos[2] - width / 2], [a_vals[0]], width=width, color="#56B4E9",
           label="Kron bank A")
    ax.bar([xpos[3] - width / 2], [a_vals[1]], width=width, color="#56B4E9")
    ax.bar([xpos[2] + width / 2], [b_vals[0]], width=width, color="#0072B2",
           label="Kron bank B")
    ax.bar([xpos[3] + width / 2], [b_vals[1]], width=width, color="#0072B2")
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 2.0)
    ax.set_xticks([0.5, 3.2])
    ax.set_xticklabels(["Dense references", "Kronecker (asymmetric init)"],
                       fontsize=7.2)
    ax.set_ylabel("Step-0 gradient L2 norm (log)")
    ax.set_title("Step-0 FFN gradient norms")
    for x, v in zip(xpos[:2], dense_vals):
        ax.text(x, v * 1.35, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4)
    for xo, av, bv in [(xpos[2], a_vals[0], b_vals[0]),
                       (xpos[3], a_vals[1], b_vals[1])]:
        ax.text(xo - width / 2, av * 1.35, f"{av:.1e}", ha="center",
                va="bottom", fontsize=5.8)
        ax.text(xo + width / 2, bv * 1.35, f"{bv:.1e}", ha="center",
                va="bottom", fontsize=5.8)
    ax.legend(frameon=False, fontsize=6.4, loc="upper right", ncol=1)
    ax.grid(axis="y", alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)


def kronecker_overview_figure(out_png: str, out_svg: str) -> None:
    """Paper figure: factored forward pass + stored-FFN parameter accounting."""
    from kronecker import profile
    d_model, d_ff, n_experts = 128, 352, 8
    prof2 = profile(d_model, d_ff, n_experts, rank=2, r_shared=1, top_k=2)
    prof6 = profile(d_model, d_ff, n_experts, rank=6, r_shared=1, top_k=2)
    router = d_model * n_experts
    dense_moe_params = prof2["dense_moe_ffn_params"] + router
    kron_r2_params = prof2["kronecker_ffn_params"]
    kron_r6_params = prof6["kronecker_ffn_params"]
    bank_r2_excl_router = prof2["bank_params"] + prof2["shared_params"]
    ratio_excl = prof2["dense_moe_ffn_params"] / bank_r2_excl_router
    ratio_incl = dense_moe_params / kron_r2_params
    ratio_r6_incl = dense_moe_params / kron_r6_params

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.55),
                             gridspec_kw={"width_ratios": [1.68, 1.0]})
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_title("(a) Factored forward pass (no materialization)",
                 fontsize=9.2, fontweight="bold", loc="left")

    def box(x, y, w, h, title, body, edge, face="#ffffff"):
        patch = FancyBboxPatch((x, y), w, h,
                               boxstyle="round,pad=0.03,rounding_size=0.08",
                               linewidth=1.25, edgecolor=edge, facecolor=face)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="center",
                fontsize=7.7, fontweight="bold", color=edge)
        ax.text(x + w / 2, y + (h - 0.28) / 2, body, ha="center",
                va="center", fontsize=6.9, linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>", mutation_scale=10,
                                     linewidth=1.1, color="#555555"))

    box(0.08, 2.42, 1.50, 1.38, "$x$",
        "input vector\n$n_1 n_2$ entries", "#333333", "#f7f7f7")
    box(2.08, 2.42, 1.90, 1.38, "reshape",
        "row-major $X$\n$n_1 \\times n_2$", "#0072B2", "#eef6fc")
    box(4.48, 2.42, 2.62, 1.38, "$Y_r = A_r X B_r^{\\top}$",
        "$A_r$: $m_1\\times n_1$\n$B_r$: $m_2\\times n_2$\nper rank $r=1,\\ldots,R$",
        "#009E73", "#ecf8f4")
    box(7.60, 2.42, 2.32, 1.38, "flatten + sum",
        "$y = \\sum_r \\mathrm{vec}(Y_r)$\n$m_1 m_2$ entries",
        "#0072B2", "#eef6fc")
    arrow(1.58, 3.11, 2.08, 3.11)
    arrow(3.98, 3.11, 4.48, 3.11)
    arrow(7.10, 3.11, 7.60, 3.11)
    ax.text(4.25, 3.95, "$B_r^{\\top}$ then $A_r$", ha="center",
            fontsize=6.5, color="#444444")
    ax.text(7.65, 3.95, "sum over $r$", ha="center",
            fontsize=6.5, color="#444444")
    ax.add_patch(FancyBboxPatch((0.55, 0.35), 9.10, 1.30,
                                boxstyle="round,pad=0.03,rounding_size=0.08",
                                linewidth=1.1, linestyle="--",
                                edgecolor="#777777", facecolor="#fafafa"))
    ax.text(5.10, 1.25,
            "$W = \\sum_{r=1}^{R} A_r \\otimes B_r$   "
            "(effective matrix: $(m_1m_2)\\times(n_1n_2)$)",
            ha="center", va="center", fontsize=7.5, color="#333333")
    ax.text(5.10, 0.70,
            "never materialized; each token applies two small contractions per rank",
            ha="center", va="center", fontsize=6.8, color="#555555",
            style="italic")

    ax = axes[1]
    bars = [
        ("Dense-MoE\n($E=8$, $d_{ff}=352$)", dense_moe_params, "#D55E00"),
        ("Kron $r=2$\n(benchmark)", kron_r2_params, "#0072B2"),
        ("Kron $r=6$\n(locked active)", kron_r6_params, "#56B4E9"),
    ]
    xs = list(range(len(bars)))
    vals = [b[1] for b in bars]
    ax.bar(xs, vals, color=[b[2] for b in bars], alpha=0.9,
           edgecolor="white", width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(6e3, 4.5e6)
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars], fontsize=6.9)
    ax.set_ylabel("Stored FFN parameters per layer (log)")
    ax.set_title("(b) Stored FFN parameters (incl. router)",
                 fontsize=9.2, fontweight="bold", loc="left")
    for x, (_, v, _) in zip(xs, bars):
        ax.text(x, v * 1.35, f"{v:,}", ha="center", va="bottom", fontsize=6.8)
    ax.annotate(f"{ratio_incl:.0f}$\\times$ fewer\n({ratio_excl:.0f}$\\times$ excl. router)",
                xy=(1, kron_r2_params * 1.10),
                xytext=(0.35, 5.5e5), fontsize=6.5, color="#0072B2",
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.9,
                                shrinkB=2))
    ax.annotate(f"{ratio_r6_incl:.1f}$\\times$ fewer",
                xy=(2.06, kron_r6_params * 1.10),
                xytext=(1.90, 4.5e5), fontsize=6.5, color="#0b5f8a",
                arrowprops=dict(arrowstyle="->", color="#0b5f8a", lw=0.9,
                                shrinkB=2))
    ax.set_xlim(-0.55, 2.55)
    ax.grid(axis="y", alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)


def lineage_figure(out_png: str, out_svg: str) -> None:
    """Paper-safe variant overview: CORE/V1/V2 + baselines (no V3)."""
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    boxes = [
        (0.3, 4.15, 2.15, 1.60, "CORE (V0)",
         "W = $\\Sigma_r$ A$_r\\otimes$B$_r$\nflat top-k over $E$\n2 blocks / rank",
         "#0072B2"),
        (2.70, 4.15, 2.15, 1.60, "V1 flat 3-factor",
         "W = $\\Sigma_r$ A$_r\\otimes$B$_r\\otimes$C$_r$\nflat top-k over $E$\n3 blocks / rank",
         "#56B4E9"),
        (5.10, 4.15, 2.15, 1.60, "V2 hierarchical",
         "W$_{i,j}$ = A$\\otimes$B$_i\\otimes$C$_{i,j}$\ndomain $\\rightarrow$ specialist\n3 blocks / rank",
         "#009E73"),
        (7.50, 4.15, 2.15, 1.60, "Baselines",
         "Dense-MoE / Dense\nunfactored FFN\nmatched budgets",
         "#D55E00"),
    ]
    for x, y, w, h, title, body, color in boxes:
        patch = FancyBboxPatch((x, y), w, h,
                               boxstyle="round,pad=0.04,rounding_size=0.08",
                               linewidth=1.6, edgecolor=color,
                               facecolor=color + "14")
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
                fontsize=8.4, fontweight="bold", color=color)
        ax.text(x + w / 2, y + h / 2 - 0.22, body, ha="center", va="center",
                fontsize=7.1, linespacing=1.45)
    ax.text(0.3, 6.02,
            "Kronecker-MoE variants and baselines in the locked sweep",
            fontsize=10.2, fontweight="bold")
    ax.text(4.75, 3.55,
            "All Kronecker variants use the same routing interface; V1 adds a third factor and V2 adds a domain-specialist tree.",
            ha="center", fontsize=7.4, style="italic", color="#444444")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>", mutation_scale=11,
                                     linewidth=1.2, color="#777777",
                                     connectionstyle="arc3,rad=0.0"))
    arrow(2.45, 4.95, 2.70, 4.95)
    arrow(4.85, 4.95, 5.10, 4.95)

    ax.add_patch(FancyBboxPatch((0.3, 0.30), 9.35, 2.70,
                                boxstyle="round,pad=0.04,rounding_size=0.08",
                                linewidth=0.8, edgecolor="#bbbbbb",
                                facecolor="#fafafa"))
    ax.text(0.55, 2.62,
            "Locked TinyStories outcome (5,000 steps, 4 seeds)",
            fontsize=8.4, fontweight="bold")
    rows = [
        ("Equal total (~632K)",
         "Kron 27.17$\\pm$0.19  |  Kron3 27.25$\\pm$0.33  |  Dense 27.25$\\pm$0.18  |  Dense-MoE 27.99$\\pm$0.29  |  Hier 29.53$\\pm$0.43"),
        ("Equal active (~271K MACs)",
         "Dense-MoE 22.16$\\pm$0.25  |  Dense 23.87$\\pm$0.14  |  Kron 25.46$\\pm$0.21  |  Kron3 26.74$\\pm$0.16  |  Hier 29.53$\\pm$0.18"),
        ("Initialization diagnostic",
         "asymmetric initialization: effective RMS 1.0% (r2) / 1.8% (r6) of dense; bank gradients near zero"),
    ]
    y = 2.07
    for k, v in rows:
        ax.text(0.55, y, k, fontsize=7.3, fontweight="bold", color="#333333")
        ax.text(2.62, y, v, fontsize=6.9, color="#333333")
        y -= 0.62
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_svg)
    plt.close(fig)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnostics",
                    default="results/diagnostics/slow_learning_init.json")
    ap.add_argument("--fig-dir", default="paper/figures")
    ap.add_argument("--diag-fig-dir", default="analysis/research")
    args = ap.parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)
    os.makedirs(args.diag_fig_dir, exist_ok=True)
    if os.path.exists(args.diagnostics):
        diag = load_diag(args.diagnostics)
        init_figure(diag,
                    os.path.join(args.diag_fig_dir, "init_diagnostics.png"),
                    os.path.join(args.diag_fig_dir, "init_diagnostics.svg"))
        init_birthscale_figure(
            diag,
            os.path.join(args.fig_dir, "init_birthscale.png"),
            os.path.join(args.fig_dir, "init_birthscale.svg"))
    lineage_figure(os.path.join(args.fig_dir, "lineage.png"),
                   os.path.join(args.fig_dir, "lineage.svg"))
    kronecker_overview_figure(
        os.path.join(args.fig_dir, "kronecker_overview.png"),
        os.path.join(args.fig_dir, "kronecker_overview.svg"))
    print("wrote diagnostic figures to", args.fig_dir)


if __name__ == "__main__":
    raise SystemExit(main())
