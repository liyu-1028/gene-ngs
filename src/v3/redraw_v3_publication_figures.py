#!/usr/bin/env python3
"""Redraw V3 publication figures (Figures 2–6 in manuscript; Fig. 1 is authored in Figma)
using a unified Nature Medicine / Scientific Data semantic palette and soft charcoal chrome.

Outputs:
  - tex/fig2.png  (GRCh38 Liftover Funnel & SV Breakend Distance)
  - tex/fig3.png  (Blind-Test Tabular Fidelity, Pathway Biology & 2x2 Attribution)
  - tex/fig4.png  (Non-Circular Utility, 3-Space Memorization Audit & U4 Domain Shift)
  - tex/fig5.png  (Multi-Caller Physical NGS Validation, RealPaired Equivalence & Stratified Recall)
  - tex/fig6.png  (Controllable Purity-Depth LoD Stress Grid & Operating-Point Trade-Off)

Diagnostic vector PDFs are written only to the temporary QA folder (not tex/) so tex/
stays strictly PNG-only for figures.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL_PILOT = ROOT / "evaluation/v3_pilot"
EVAL_REL = ROOT / "evaluation/v3_release"
TEX_DIR = ROOT / "tex"

# =============================================================================
# 1. GLOBAL SEMANTIC COLOR DICTIONARY (Nature Medicine / Scientific Data Style)
# =============================================================================
PAL = {
    # Primary semantic anchors
    "real": "#3B4956",        # Deep slate charcoal (Blind Real / TRTR)
    "v3": "#2B6CB0",          # Calm steel blue (V3 Full Latent / V3 Main hero)
    "v3_npg": "#3C5488",      # NPG deep steel blue (short variants / dual-metric cool)
    "v3_light": "#90B8DC",    # Soft misty blue (Blind split in Fig 2 / secondary short vars)
    "v3_sub": "#8FAADC",      # Soft periwinkle blue (de novo / constituent MNV)
    "real_schema": "#94A3B8", # Cool light slate (homologous pair for Real V3Schema)
    "w0": "#D9A05B",          # Desaturated warm sand / ochre (W0 CondIndep)
    "burden": "#7FA6C9",      # Misty light blue (Burden Only ablation)
    "burden_edge": "#4E78A0", # Subtle darker border for Burden Only markers
    "v2": "#C85A53",          # Muted brick / terracotta red (V2 Decoupled — consistent!)
    "boot": "#8E7DBE",        # Morandi muted violet (Stratified Bootstrap — consistent!)
    # Auxiliary medical cold-warm pair & modality accents
    "teal": "#2A9D8F",        # Medical teal (CNA primary / Fig 3d / Fig 6c p=0.25)
    "teal_light": "#84C7BE",  # Soft medical teal (CNA secondary subclasses)
    "coral": "#D97757",       # Warm terracotta coral (dual-metric warm / Fig 6c p=0.10)
    "sv_rose": "#C86D63",     # Muted coral-rose (SV DNA fusions — replaces harsh magenta)
    "navy": "#1D3557",        # Deep navy (ordered high-end ramp / Fig 6c p=0.60)
    # Ordered monochromatic ramp for Fig 2c distance bins (softened dark end for smoother progression)
    "dist_ramp": ["#C6DBEF", "#6BAED6", "#2B6CB0", "#24476E"],
    # Soft charcoal chrome
    "ink": "#2D3748",
    "ink_strong": "#1A202C",
    "spine": "#4A5568",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "bg_white": "#FFFFFF",
}

# Unified smooth sequential colormap for Fig 4d and Fig 6a/b (#F4F8FB -> #4EA3A8 -> #1D3557)
_BASE_SEQ = mcolors.LinearSegmentedColormap.from_list(
    "v3_crest_seq",
    [
        (0.00, "#F4F8FB"),
        (0.28, "#BCE0E1"),
        (0.55, "#4EA3A8"),
        (0.80, "#2B6A8B"),
        (1.00, "#1D3557"),
    ],
)
# Truncate top 6% slightly so 95-97% cells retain crisp nuance without crushing to black
SEQ_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "v3_crest_trunc",
    _BASE_SEQ(np.linspace(0.0, 0.94, 256)),
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.titlepad": 9.0,
    "axes.labelsize": 9.2,
    "axes.labelcolor": PAL["ink"],
    "axes.edgecolor": PAL["spine"],
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": PAL["ink"],
    "xtick.color": PAL["ink"],
    "ytick.color": PAL["ink"],
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "legend.fontsize": 8.0,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "figure.dpi": 300,
})


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply soft charcoal chrome and subtle background gridlines."""
    ax.set_axisbelow(True)
    if grid_axis in ("y", "x", "both"):
        ax.grid(axis=grid_axis, color=PAL["grid"], linewidth=0.6, linestyle="-", zorder=0)
    else:
        ax.grid(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(PAL["spine"])
        ax.spines[side].set_linewidth(0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.11, y: float = 1.07) -> None:
    """Add Nature / Scientific Data style lowercase bold panel label at top-left."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        color=PAL["ink_strong"],
        va="bottom",
        ha="left",
    )


def save_outputs(fig: plt.Figure, tex_name: str, qa_dir: Path | None = None, pad_inches: float = 0.12) -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    png_path = TEX_DIR / f"{tex_name}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    if qa_dir is not None:
        qa_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(qa_dir / f"{tex_name}.pdf", bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"  Saved {png_path}", flush=True)


# =============================================================================
# FIGURE 2: GRCh38 Liftover Funnel & SV Breakend Distance (tex/fig2.png)
# =============================================================================
def draw_fig2_liftover(blind_rep: dict, p4_rep: dict, s1a_rep: dict, qa_dir: Path | None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.35), gridspec_kw={"wspace": 0.28})

    # Panel a: Mutation Liftover Funnel (unified Train+Val #2B6CB0 & Blind #90B8DC)
    ax = axes[0]
    style_axes(ax, "y")
    classes = ["SNV", "DEL_1_5bp", "INS_1_5bp", "DEL_gt5bp", "MNV", "INS_gt5bp"]
    dev_sub = s1a_rep["mutations_funnel_train_val"]["by_variant_subclass"]
    bl_sub = blind_rep["blind_liftover_funnel"]["mutations"]["by_subclass"]
    dev_vals = [dev_sub[c]["mapped"] for c in classes]
    bl_vals = [bl_sub[c]["mapped"] for c in classes]
    x = np.arange(len(classes))
    bw = 0.64
    ax.bar(x, dev_vals, bw, color=PAL["v3"], alpha=0.92, edgecolor="white", linewidth=0.6,
           label="Train+Val (62,669 / 100%)", zorder=3)
    ax.bar(x, bl_vals, bw, bottom=dev_vals, color=PAL["v3_light"], alpha=0.92, edgecolor="white", linewidth=0.6,
           label="Blind Test (15,473 / 100%)", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(100, 2.2e5)
    ax.set_xticks(x)
    ax.set_xticklabels(["SNV", "DEL\n1–5 bp", "INS\n1–5 bp", "DEL\n>5 bp", "MNV", "INS\n>5 bp"])
    ax.set_ylabel("Mapped & REF-verified variants (log scale)")
    ax.set_title("hg19 → GRCh38 mutation funnel\n(78,142 / 78,142; 0 excl., 0 REF=ALT)")
    for i, (d, b) in enumerate(zip(dev_vals, bl_vals)):
        ax.text(i, (d + b) * 1.18, f"{d+b:,}", ha="center", va="bottom", fontsize=7.6, color=PAL["ink"])
    ax.legend(loc="upper right", fontsize=7.8)
    add_panel_label(ax, "a", x=-0.14, y=1.06)

    # Panel b: SV Liftover by Orientation (SAME Train+Val / Blind Test palette — no neon green!)
    ax = axes[1]
    style_axes(ax, "y")
    orients = ["3to5", "5to3", "3to3", "5to5"]
    dev_sv = p4_rep["sv_funnel"]["by_connection_type"]
    bl_sv = blind_rep["blind_liftover_funnel"]["svs"]["by_conn_type"]
    d_sv = [dev_sv[o]["mapped"] for o in orients]
    b_sv = [bl_sv.get(o, 0) for o in orients]
    xo = np.arange(len(orients))
    ax.bar(xo, d_sv, 0.58, color=PAL["v3"], alpha=0.92, edgecolor="white", linewidth=0.6,
           label="Train+Val (1,537 / 1,542)", zorder=3)
    ax.bar(xo, b_sv, 0.58, bottom=d_sv, color=PAL["v3_light"], alpha=0.92, edgecolor="white", linewidth=0.6,
           label="Blind Test (398 / 399)", zorder=3)
    ax.set_ylim(0, 1180)
    ax.set_xticks(xo)
    ax.set_xticklabels(orients)
    ax.set_ylabel("Lifted genomic DNA fusions")
    ax.set_title("DNA fusion liftover by orientation\n(99.69% mapped; 6 excl. missing/NA)")
    for i, (d, b) in enumerate(zip(d_sv, b_sv)):
        ax.text(i, d + b + 20, f"{d+b}", ha="center", va="bottom", fontsize=8.0, color=PAL["ink"])
    ax.legend(loc="upper right", fontsize=7.8)
    add_panel_label(ax, "b", x=-0.14, y=1.06)

    # Panel c: Ordered monochromatic ramp for increasing distance to exons
    ax = axes[2]
    style_axes(ax, "y")
    prox = p4_rep["sv_funnel"]["breakpoint_proximity_to_compact_exon_bed_2N"]
    p_labels = ["Exon\n(0 bp)", "Flank\n(1–500 bp)", "Intronic\n(0.5–10 kb)", "Distal\n(>10 kb)"]
    p_vals = [
        prox.get("in_exon_target_0bp", 0),
        prox.get("flanking_1_500bp", 0),
        prox.get("intronic_501_10000bp", 0),
        prox.get("distal_gt_10kb", 0),
    ]
    xp = np.arange(len(p_labels))
    bars = ax.bar(xp, p_vals, 0.60, color=PAL["dist_ramp"], alpha=0.92, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_ylim(0, 1480)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_labels)
    ax.set_ylabel("Train+Val SV breakends (2N = 3,074)")
    im3_on = blind_rep["blind_liftover_funnel"]["mutations"]["unseen_blind_ontarget_im3"] * 100
    im5_on = blind_rep["blind_liftover_funnel"]["mutations"]["unseen_blind_ontarget_im5"] * 100
    ax.set_title(f"Dev SV breakend distance to exons\n(Blind on-target: IM3 {im3_on:.2f}%, IM5 {im5_on:.2f}%)")
    for bar, v in zip(bars, p_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 25, f"{v:,}", ha="center", va="bottom", fontsize=8.0, color=PAL["ink"])
    add_panel_label(ax, "c", x=-0.14, y=1.06)

    save_outputs(fig, "sfig1", qa_dir)


# =============================================================================
# FIGURE 2 (Main): Blind-Test Tabular Fidelity & 2x2 Attribution (tex/fig2.png)
# =============================================================================
def draw_fig3_tabular_fidelity(blind_rep: dict, p2_rep: dict, qa_dir: Path | None) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), gridspec_kw={"wspace": 0.24, "hspace": 0.34})
    fid = blind_rep["fidelity_blind"]

    # Panel a: Mechanistic TMB Distribution (Global Color Dictionary)
    ax = axes[0, 0]
    style_axes(ax, "y")
    bins = ["0", "(0,2]", "(2,5]", "(5,10]", "(10,20]", "(20,50]", ">50"]
    xb = np.arange(len(bins))
    w = 0.26
    y_real = [fid["V3_Full_Latent"]["tmb_bins_blind"][b] * 100 for b in bins]
    y_v3 = [fid["V3_Full_Latent"]["tmb_bins_syn"][b] * 100 for b in bins]
    y_w0 = [fid["W0_Pure_CondIndep"]["tmb_bins_syn"][b] * 100 for b in bins]
    ax.bar(xb - w, y_real, w, color=PAL["real"], alpha=0.92, edgecolor="white", linewidth=0.6,
           label="Locked Blind Real (n = 2,204)", zorder=3)
    ax.bar(xb, y_v3, w, color=PAL["v3"], alpha=0.92, edgecolor="white", linewidth=0.6,
           label=f"V3 Full Latent (KS = {fid['V3_Full_Latent']['tmb_same_formula_mech_ks']:.3f})", zorder=3)
    ax.bar(xb + w, y_w0, w, color=PAL["w0"], alpha=0.90, edgecolor="white", linewidth=0.6,
           label=f"W0 CondIndep (KS = {fid['W0_Pure_CondIndep']['tmb_same_formula_mech_ks']:.3f})", zorder=3)
    ax.set_xticks(xb)
    ax.set_xticklabels(bins)
    ax.set_ylim(0, 44)
    ax.set_ylabel("Cohort percentage (%)")
    ax.set_xlabel("Mechanistic TMB (mut / Mb)")
    ax.set_title("Blind-test mechanistic TMB distribution")
    ax.legend(loc="upper right", fontsize=7.9)
    add_panel_label(ax, "a", x=-0.12, y=1.05)

    # Panel b: Co-Mutation vs Discriminator (low-saturation cool-warm dual-metric pair)
    ax = axes[0, 1]
    style_axes(ax, "y")
    arm_order = ["V2_Decoupled", "W0_Pure_CondIndep", "Burden_Only_NoPathway", "V3_Full_Latent", "Stratified_Bootstrap"]
    arm_labels = ["V2\nDecoupled", "W0\nCondIndep", "Burden\nOnly", "V3 Full\nLatent", "Stratified\nBootstrap"]
    xa = np.arange(len(arm_order))
    co_r = [fid[a]["comutation_rho"] for a in arm_order]
    audit = json.loads((EVAL_REL / "p0_audit_report.json").read_text())
    feature_count = audit["P0-5"]["feature_count"]["full_no_purity"]
    disc_metrics = [audit["P0-5"]["arms"][a]["full_no_purity"]["HGB"] for a in arm_order]
    disc = np.array([m["oof_auroc"] for m in disc_metrics])
    disc_ci = np.array([m["ci95"] for m in disc_metrics])
    disc_err = [disc - disc_ci[:, 0], disc_ci[:, 1] - disc]

    ax.bar(xa - 0.18, co_r, 0.34, color=PAL["v3_npg"], alpha=0.90, edgecolor="white", linewidth=0.6,
           label="Co-mutation Spearman ρ (higher = better)", zorder=3)
    ax.bar(xa + 0.18, disc, 0.34, yerr=disc_err, capsize=2.2, color=PAL["coral"], alpha=0.90,
           edgecolor="white", linewidth=0.6, error_kw={"lw": 0.9, "ecolor": PAL["spine"]},
           label=f"5-fold CV discriminator HGB ({feature_count:,} feat.; lower = closer)", zorder=3)
    ax.axhline(0.70, color=PAL["v3_npg"], ls="--", lw=0.9, alpha=0.55, zorder=2)
    ax.axhline(0.50, color=PAL["muted"], ls=":", lw=0.9, alpha=0.75, zorder=2)
    ax.set_xticks(xa)
    ax.set_xticklabels(arm_labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Co-mutation recovery vs. multivariate distinguishability")
    for i, (c, d) in enumerate(zip(co_r, disc)):
        ax.text(i - 0.18, c + 0.02, f"{c:.2f}", ha="center", va="bottom", fontsize=7.5, color=PAL["ink"])
        ax.text(i + 0.18, disc_ci[i, 1] + 0.02, f"{d:.3f}", ha="center", va="bottom", fontsize=7.5, color=PAL["ink"])
    ax.legend(loc="upper right", fontsize=7.6)
    add_panel_label(ax, "b", x=-0.11, y=1.05)

    # Panel c: 12 Canonical Within-Cancer Pairs (Global Color Dictionary + subtle row guides)
    ax = axes[1, 0]
    style_axes(ax, "x")
    pairs = blind_rep["within_cancer_12_pairs_blind"]["pairs"]
    short_ct = lambda s: "NSCLC" if s.startswith("Non-Small") else s.split()[0]
    p_lbls = [f"{short_ct(r['cancer_type'])}: {r['pair']}" for r in pairs]
    y_idx = np.arange(len(pairs))
    v_real = [r["Blind_Real"] for r in pairs]
    v_v3 = [r["V3_Full_Latent"] for r in pairs]
    v_bo = [r["Burden_Only_NoPathway"] for r in pairs]
    for yi in y_idx:
        ax.axhline(yi, color="#F1F5F9", lw=0.8, zorder=0)
    ax.axvline(0, color=PAL["spine"], lw=0.9, ls="-", zorder=1)
    ax.scatter(v_real, y_idx, color=PAL["real"], edgecolor="white", linewidths=0.5, s=50, zorder=4, label="Blind Real")
    ax.scatter(v_v3, y_idx, color=PAL["v3"], edgecolor="white", linewidths=0.5, marker="s", s=44, zorder=3,
               label="V3 Full Latent (12/12 sign, ρ = 0.80)")
    ax.scatter(v_bo, y_idx, color=PAL["burden"], edgecolor=PAL["burden_edge"], linewidths=0.7, marker="^", s=44, zorder=2,
               label="Burden Only (6/12 sign, ρ = 0.30)")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(p_lbls, fontsize=7.8)
    ax.set_xlim(-3.85, 5.25)
    ax.set_ylim(-0.7, 11.7)
    ax.set_xlabel("Within-cancer pairwise log-odds ratio")
    ax.set_title("Within-cancer mutual exclusivity & co-mutation")
    ax.legend(
        loc="lower right", bbox_to_anchor=(0.99, 0.28), ncol=1,
        fontsize=7.2, handletextpad=0.35,
        frameon=True, facecolor="white", edgecolor=PAL["grid"], framealpha=0.96,
    )
    add_panel_label(ax, "c", x=-0.12, y=1.05)

    # Panel d: 2x2 Generator x Rules Attribution (medical teal + warm sand gold — no traffic light!)
    ax = axes[1, 1]
    style_axes(ax, "y")
    fac = p2_rep["orthogonal_2x2_generator_vs_rules"]
    cells = [
        ("V2 +\nOld Rules", "V2_Decoupled__Old_V2_Rules"),
        ("V2 +\nV3 Rules", "V2_Decoupled__Clean_V3_Rules"),
        ("V3 +\nOld Rules", "V3_Full_Latent__Old_V2_Rules"),
        ("V3 +\nV3 Rules", "V3_Full_Latent__Clean_V3_Rules"),
    ]
    xc = np.arange(len(cells))
    u2_v = [fac[k]["U2_cancer_type_auroc"] for _, k in cells]
    mae_v = [fac[k]["top30_gene_mae"] * 10 for _, k in cells]
    ax.bar(xc - 0.18, u2_v, 0.34, color=PAL["teal"], alpha=0.90, edgecolor="white", linewidth=0.6,
           label="U2 cancer-type AUROC", zorder=3)
    ax.bar(xc + 0.18, mae_v, 0.34, color=PAL["w0"], alpha=0.90, edgecolor="white", linewidth=0.6,
           label="Top-30 gene MAE (plotted ×10; raw labeled)", zorder=3)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for lbl, _ in cells], fontsize=8.2)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Metric value")
    ax.set_title("2×2 generator × rules orthogonal attribution")
    for i, (u, m) in enumerate(zip(u2_v, mae_v)):
        ax.text(i - 0.18, u + 0.02, f"{u:.3f}", ha="center", va="bottom", fontsize=7.7, color=PAL["ink"])
        ax.text(i + 0.18, m + 0.02, f"{m/10:.3f}", ha="center", va="bottom", fontsize=7.7, color=PAL["ink"])
    ax.legend(loc="upper left", fontsize=7.9)
    add_panel_label(ax, "d", x=-0.11, y=1.05)

    save_outputs(fig, "fig2", qa_dir)


# =============================================================================
# FIGURE 3 (Main, 1x3 compact): Utility, 3-Space Memorization & U4 (tex/fig3.png)
# + SUPPLEMENTARY FIGURE 2: Per-Driver U1 AUROC (tex/sfig2.png)
# =============================================================================
def draw_fig4_utility_and_mia(blind_rep: dict, ngs_rep: dict, qa_dir: Path | None) -> None:
    p2_boot_path = EVAL_REL / "p2_statistical_audit_2000boot_groupkfold.json"
    if p2_boot_path.exists():
        util = json.loads(p2_boot_path.read_text())["u1_u3_2000"]
        boot_label = "2,000-draw bootstrap"
    else:
        util = blind_rep["utility_blind"]
        boot_label = "400-draw bootstrap"

    # --- Main Figure 3 (1x3 horizontal layout: a U1-U3, b 3-space MIA, c U4 2x2) ---
    fig = plt.figure(figsize=(15.4, 4.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.18, 0.88], wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel a: Hierarchical Focus (V3 Full #2B6CB0 & TRTR #3B4956 solid prominent)
    ax = ax_a
    style_axes(ax, "y")
    arm_specs = [
        ("V2_Decoupled",         "V2 Decoupled", PAL["v2"],     0.58, PAL["v2"]),
        ("W0_Pure_CondIndep",    "W0 CondIndep", PAL["w0"],     0.60, PAL["w0"]),
        ("Burden_Only_NoPathway","Burden Only",  PAL["burden"], 0.62, PAL["burden_edge"]),
        ("V3_Full_Latent",       "V3 Full Latent", PAL["v3"],   0.96, "white"),
        ("Stratified_Bootstrap", "Bootstrap",    PAL["boot"],   0.58, PAL["boot"]),
        ("TRTR_RealTrain",       "TRTR (Real)",  PAL["real"],   0.96, "white"),
    ]
    tasks = ["U1", "U2", "U3"]
    xt = np.arange(len(tasks))
    bw = 0.13
    for j, (ak, an, col, alp, ec) in enumerate(arm_specs):
        vals = [util[t]["arms"][ak]["auroc"] for t in tasks]
        lo = [util[t]["arms"][ak]["auroc"] - util[t]["arms"][ak]["ci95"][0] for t in tasks]
        hi = [util[t]["arms"][ak]["ci95"][1] - util[t]["arms"][ak]["auroc"] for t in tasks]
        is_hero = ak in ("V3_Full_Latent", "TRTR_RealTrain")
        ax.bar(
            xt + (j - 2.5) * bw, vals, bw,
            yerr=[lo, hi], capsize=1.8,
            color=col, alpha=alp,
            edgecolor=ec, linewidth=0.75 if is_hero else 0.6,
            error_kw={"lw": 0.82, "ecolor": PAL["spine"]},
            label=an, zorder=4 if is_hero else 3,
        )
    ax.set_xticks(xt)
    ax.set_xticklabels([
        "U1: Drivers\n(Δ = −0.058)",
        "U2: Cancer type\n(0.837 vs. 0.475)",
        "U3: Resid. TMB ≥ 10\n(0.914 vs. 0.919)",
    ], fontsize=7.8)
    ax.set_ylim(0.40, 1.15)
    ax.set_ylabel("Macro AUROC (locked blind test)")
    ax.set_title(f"Downstream utility ({boot_label})", fontsize=9.6)
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], ncol=3, loc="upper left",
              fontsize=6.9, columnspacing=0.7, handletextpad=0.35)
    add_panel_label(ax, "a", x=-0.12, y=1.06)

    # Panel b: 3-Space Memorization Audit (consistent V3=#2B6CB0, V2=#C85A53, Bootstrap=#8E7DBE)
    ax = ax_b
    style_axes(ax, "y")
    mia = blind_rep["mia_three_spaces_blind"]
    spaces = [
        ("S1: 1,640\nManh.", lambda m: m["S1_Full_1640_Somatic"]["manhattan"]["dcr_mia_auroc"]),
        ("S1: 1,640\nJacc.", lambda m: m["S1_Full_1640_Somatic"]["jaccard"]["dcr_mia_auroc"]),
        ("S2: Clin.\n+ Som.", lambda m: m["S2_Joint_Clinical_Somatic"]["weighted_euclidean"]["dcr_mia_auroc"]),
        ("S3: Dense\nEuclid.", lambda m: m["S3_Dense_Driver_Burden"]["standardized_euclidean"]["dcr_mia_auroc"]),
        ("S3: Dense\nCosine", lambda m: m["S3_Dense_Driver_Burden"]["cosine"]["dcr_mia_auroc"]),
    ]
    xs = np.arange(len(spaces))
    w = 0.25
    ax.bar(xs - w, [fn(mia["V3_Full_Latent"]) for _, fn in spaces], w,
           color=PAL["v3"], alpha=0.94, edgecolor="white", linewidth=0.6,
           label="V3 Full Latent (max 0.522)", zorder=4)
    ax.bar(xs, [fn(mia["V2_Decoupled"]) for _, fn in spaces], w,
           color=PAL["v2"], alpha=0.88, edgecolor="white", linewidth=0.6,
           label="V2 Decoupled", zorder=3)
    ax.bar(xs + w, [fn(mia["Stratified_Bootstrap"]) for _, fn in spaces], w,
           color=PAL["boot"], alpha=0.88, edgecolor="white", linewidth=0.6,
           label="Bootstrap (pos. ctrl)", zorder=3)
    ax.axhline(0.55, color=PAL["muted"], ls="--", lw=1.0, label="Reference (0.55)", zorder=2)
    ax.axhline(0.50, color=PAL["spine"], ls=":", lw=0.85, alpha=0.75, zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for lbl, _ in spaces], fontsize=7.6)
    ax.set_ylim(0.40, 0.96)
    ax.set_ylabel("DCR MIA AUROC (Train vs. Blind)")
    ax.set_title("Three-space memorization audit (not formal DP)", fontsize=9.6)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", edgecolor=PAL["grid"], framealpha=0.95)
    add_panel_label(ax, "b", x=-0.12, y=1.06)

    # Panel c: U4 2x2 Heatmap
    ax = ax_c
    u4 = ngs_rep["u4_read_vs_table_2x2"]
    mat = np.array([
        [u4["Train_V3_Table__to__Test_Blind_Table"]["auroc"], u4["Train_V3_Table__to__Test_Blind_CalledReads"]["auroc"]],
        [u4["Train_V3_CalledReads__to__Test_Blind_Table"]["auroc"], u4["Train_V3_CalledReads__to__Test_Blind_CalledReads"]["auroc"]],
    ], dtype=float)
    im = ax.imshow(mat, cmap=SEQ_CMAP, vmin=0.55, vmax=0.92, aspect="equal")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Test: Blind\ntruth table", "Test: Blind\ncalled reads"], fontsize=8.0)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Train: V3\ntruth table", "Train: V3\ncalled reads"], fontsize=8.0)
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for r in range(2):
        for c in range(2):
            val = mat[r, c]
            ax.text(c, r, f"{val:.3f}", ha="center", va="center",
                    color="white", fontsize=11.0, fontweight="bold")
    ax.set_title("U4: 2×2 read-vs.-table transfer\n(500 V3 → 100 Blind; P = 0.12)", fontsize=9.4)
    cbar = fig.colorbar(im, ax=ax, fraction=0.052, pad=0.05)
    cbar.set_label("AUROC", color=PAL["ink"], fontsize=8.4, labelpad=7)
    cbar.outline.set_edgecolor(PAL["spine"])
    cbar.outline.set_linewidth(0.7)
    cbar.ax.tick_params(colors=PAL["ink"], labelsize=7.8)
    add_panel_label(ax, "c", x=-0.30, y=1.24)

    save_outputs(fig, "fig3", qa_dir, pad_inches=0.16)

    # --- Supplementary Figure 2: Per-Driver U1 AUROC (extracted cleanly for SI) ---
    fig_s2, ax_s2 = plt.subplots(figsize=(7.4, 4.1))
    style_axes(ax_s2, "y")
    pg = blind_rep["per_gene_u1_blind"]
    drivers = list(pg.keys())
    xg = np.arange(len(drivers))
    ax_s2.plot(xg, [pg[g]["TRTR_RealTrain"] for g in drivers], "o-", color=PAL["real"], lw=2.0,
               markersize=6.0, markeredgecolor="white", markeredgewidth=0.6, label="TRTR (RealTrain)", zorder=4)
    ax_s2.plot(xg, [pg[g]["V3_Full_Latent"] for g in drivers], "s-", color=PAL["v3"], lw=2.0,
               markersize=5.6, markeredgecolor="white", markeredgewidth=0.6, label="V3 Full Latent", zorder=3)
    ax_s2.plot(xg, [pg[g]["W0_Pure_CondIndep"] for g in drivers], "^--", color=PAL["w0"], lw=1.5,
               markersize=5.5, markeredgecolor="white", markeredgewidth=0.5, label="W0 CondIndep", zorder=2)
    ax_s2.set_xticks(xg)
    ax_s2.set_xticklabels(drivers, rotation=30, ha="right", fontsize=8.6)
    ax_s2.set_ylim(0.55, 0.88)
    ax_s2.set_ylabel("AUROC on locked blind test (n = 2,204)")
    ax_s2.set_title("Per-driver U1 transfer AUROC across 10 held-out recurrent drivers")
    ax_s2.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", edgecolor=PAL["grid"])
    save_outputs(fig_s2, "sfig2", qa_dir, pad_inches=0.12)


# =============================================================================
# FIGURE 5: Multi-Caller Physical NGS, RealPaired & Stratified Recall (tex/fig5.png)
# =============================================================================
def draw_bracket(ax: plt.Axes, x0: float, x1: float, y: float, h: float, text: str, color: str) -> None:
    """Draw a minimal horizontal grouping bracket above bar clusters."""
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color=color, lw=0.95, clip_on=False)
    ax.text((x0 + x1) / 2.0, y + 0.015, text, ha="center", va="bottom",
            fontsize=7.6, fontweight="bold", color=color)


def draw_fig5_physical_ngs(ngs_rep: dict, qa_dir: Path | None) -> None:
    fig, axes = plt.subplots(
        1, 3, figsize=(15.4, 5.25),
        gridspec_kw={"width_ratios": [1.45, 0.96, 1.0], "wspace": 0.25},
    )
    fig.subplots_adjust(bottom=0.22)
    lf_a = ngs_rep["lofreq_summary"]["OP_A"]
    v3_m = lf_a["V3_Main_120x"]
    cnv_m = ngs_rep["cnvkit_summary"]["V3_Main_120x"]["by_cna_class"]

    audit = json.loads((EVAL_REL / "p0_audit_report.json").read_text())
    cna_audit = audit["P0-1"]["V3_Main_120x"]["recall"]
    mnv_audit = audit["P0-4"]["V3_Main_120x"]["OP_A"]
    mnv_constit = mnv_audit["Constituent-inclusive SNV recovery (LoFreq)"]
    mnv_cis = mnv_audit["Physical BAM read-level cis-phasing verification"]
    homdel_all = cna_audit["HOMDEL_CN0"]["overall"]
    homdel_ge3 = cna_audit["HOMDEL_CN0"]["exons_ge3"]
    loh = cna_audit["HEMDEL_CN1_LOH"]["overall"]

    # Panel a: Clean 3-modality medical palette + top grouping brackets
    ax = axes[0]
    style_axes(ax, "y")
    items = [
        ("SNV",             v3_m["by_fine_class"]["SNV"]["exact_recall"],       v3_m["by_fine_class"]["SNV"]["exact_ci95"],       PAL["v3_npg"]),
        ("de novo SNV",     v3_m["de_novo_snv_recall"],                         None,                                             PAL["v3_sub"]),
        ("MNV (constit.*)", mnv_constit["recall"],                              mnv_constit["ci95"],                              PAL["v3_sub"]),
        ("MNV (BAM cis)",   mnv_cis["recall"],                                  mnv_cis["ci95"],                                  PAL["v3_npg"]),
        ("DEL 1–5 bp",      v3_m["by_fine_class"]["DEL_1_5bp"]["exact_recall"], v3_m["by_fine_class"]["DEL_1_5bp"]["exact_ci95"], PAL["v3_npg"]),
        ("DEL >5 bp",       v3_m["by_fine_class"]["DEL_gt5bp"]["exact_recall"], v3_m["by_fine_class"]["DEL_gt5bp"]["exact_ci95"], PAL["v3_npg"]),
        ("INS 1–5 bp",      v3_m["by_fine_class"]["INS_1_5bp"]["exact_recall"], v3_m["by_fine_class"]["INS_1_5bp"]["exact_ci95"], PAL["v3_npg"]),
        ("INS >5 bp",       v3_m["by_fine_class"]["INS_gt5bp"]["exact_recall"], v3_m["by_fine_class"]["INS_gt5bp"]["exact_ci95"], PAL["v3_npg"]),
        ("AMP CN6",         cnv_m["AMP_CN6"]["recall"],                         cnv_m["AMP_CN6"]["ci95"],                         PAL["teal"]),
        ("HOMDEL (all)",    homdel_all["recall"],                               homdel_all["ci95"],                               PAL["teal_light"]),
        ("HOMDEL (≥3 ex)",  homdel_ge3["recall"],                               homdel_ge3["ci95"],                               PAL["teal"]),
        ("CN1† (n=9)",      loh["recall"],                                      loh["ci95"],                                      PAL["teal_light"]),
        ("Delly sr",        ngs_rep["delly_summary"]["V3_Main_120x"]["recall_pass"], ngs_rep["delly_summary"]["V3_Main_120x"]["ci95_pass"], PAL["sv_rose"]),
    ]
    xi = np.arange(len(items))
    vals = [x[1] or 0.0 for x in items]
    lo = [(x[1] - x[2][0]) if (x[1] is not None and x[2]) else 0.0 for x in items]
    hi = [(x[2][1] - x[1]) if (x[1] is not None and x[2]) else 0.0 for x in items]
    ax.bar(xi, vals, width=0.72, yerr=[lo, hi], capsize=1.8, color=[x[3] for x in items],
           alpha=0.92, edgecolor="white", linewidth=0.6,
           error_kw={"lw": 0.85, "ecolor": PAL["spine"]}, zorder=3)
    ax.set_xticks(xi)
    ax.set_xticklabels([x[0] for x in items], fontsize=7.3, rotation=40, ha="right")
    ax.set_ylim(0, 1.35)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Recall / verification rate")
    ax.set_title("V3 Main cohort (500 tumours, 120×)\nacross short-variant, CNA & SV modalities")
    for i, (v, h) in enumerate(zip(vals, hi)):
        ax.text(i, v + h + 0.032, f"{v*100:.1f}%", ha="center", va="bottom",
                fontsize=6.4, rotation=90, color=PAL["ink"])
    # Grouping brackets cleanly positioned above rotated % labels
    draw_bracket(ax, -0.35, 7.35, 1.24, 0.022, "Short variants", PAL["v3_npg"])
    draw_bracket(ax, 7.65, 11.35, 1.24, 0.022, "CNA", PAL["teal"])
    draw_bracket(ax, 11.65, 12.35, 1.24, 0.022, "SV", PAL["sv_rose"])
    ax.text(0.0, -0.27, "*LoFreq exact MNV = 0% (splits to SNVs); †HEMDEL_CN1_LOH: depth-only CN=1, exploratory (n = 9).",
            transform=ax.transAxes, fontsize=6.9, color=PAL["muted"], ha="left", va="top")
    add_panel_label(ax, "a", x=-0.10, y=1.06)

    # Panel b: RealPaired Equivalence (homologous slate pair #3B4956 + #94A3B8; V3 Main #2B6CB0)
    ax = axes[1]
    style_axes(ax, "y")
    rd = lf_a["RealPaired_Direct"]
    rv = lf_a["RealPaired_V3Schema"]
    tost = ngs_rep["paired_real_call_tost"]["OP_A"]
    metrics_b = [
        ("Recall",        [rd["constituent_recall"], rv["constituent_recall"], v3_m["constituent_recall"]]),
        ("Precision",     [rd["precision"],          rv["precision"],          v3_m["precision"]]),
        ("VAF Pearson r", [rd["vaf_pearson_r"] or 0, rv["vaf_pearson_r"] or 0, v3_m["vaf_pearson_r"] or 0]),
    ]
    xb = np.arange(len(metrics_b))
    w = 0.25
    ax.bar(xb - w, [m[1][0] for m in metrics_b], w, color=PAL["real"], alpha=0.94, edgecolor="white", linewidth=0.6,
           label="Blind Real Direct (n = 100)", zorder=3)
    ax.bar(xb,     [m[1][1] for m in metrics_b], w, color=PAL["real_schema"], alpha=0.92, edgecolor="white", linewidth=0.6,
           label="Blind Real V3Schema (n = 100)", zorder=3)
    ax.bar(xb + w, [m[1][2] for m in metrics_b], w, color=PAL["v3"], alpha=0.94, edgecolor="white", linewidth=0.6,
           label="V3 Synthetic Main (n = 500)", zorder=3)
    for i, m in enumerate(metrics_b):
        for off, val in zip((-w, 0.0, w), m[1]):
            ax.text(i + off, val + 0.008, f"{val:.4f}", ha="center", va="bottom",
                    fontsize=6.3, rotation=90, color=PAL["ink"])
    ax.set_xticks(xb)
    ax.set_xticklabels([m[0] for m in metrics_b], fontsize=8.3)
    ax.set_ylim(0.70, 1.17)
    ax.set_ylabel("Score")
    ax.set_title(f"Paired real-call equivalence\n({tost['exact_identical_pairs_out_of_100']}/100 identical; mean diff 0, SE 0)")
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], loc="upper left", fontsize=7.3)
    add_panel_label(ax, "b", x=-0.15, y=1.06)

    # Panel c: Difficulty-Stratified Recall (Blind Real #3B4956 vs V3 Main #2B6CB0)
    ax = axes[2]
    style_axes(ax, "y")
    cats = ["SNV", "DEL\n1–5 bp", "INS\n1–5 bp", "Repeat /\nhomopol.", "Non-\nrepeat"]
    def _cat_vals(d):
        return [
            d["by_fine_class"]["SNV"]["exact_recall"] or 0,
            d["by_fine_class"]["DEL_1_5bp"]["exact_recall"] or 0,
            d["by_fine_class"]["INS_1_5bp"]["exact_recall"] or 0,
            d["repeat_ctx_recall"] or 0,
            d["nonrepeat_ctx_recall"] or 0,
        ]
    xc = np.arange(len(cats))
    vr = _cat_vals(rd)
    vv = _cat_vals(v3_m)
    ax.bar(xc - 0.18, vr, 0.34, color=PAL["real"], alpha=0.94, edgecolor="white", linewidth=0.6,
           label="Blind Real Direct (n = 100)", zorder=3)
    ax.bar(xc + 0.18, vv, 0.34, color=PAL["v3"], alpha=0.94, edgecolor="white", linewidth=0.6,
           label="V3 Synthetic Main (n = 500)", zorder=3)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0.70, 1.11)
    ax.set_ylabel("Unadjusted recall (LoFreq OP_A)")
    ax.set_title("Difficulty-stratified recall\n(unadjusted; V3 std. → 96.22% vs. 95.15%)")
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], loc="upper right", fontsize=7.3)
    add_panel_label(ax, "c", x=-0.14, y=1.06)

    save_outputs(fig, "fig4", qa_dir, pad_inches=0.16)


# =============================================================================
# FIGURE 6: LoD Stress Grid & Operating-Point Trade-Off (tex/fig6.png)
# =============================================================================
def draw_fig6_stress_grid(ngs_rep: dict, qa_dir: Path | None) -> None:
    fig = plt.figure(figsize=(15.0, 4.55))
    # Two separate GridSpec blocks: generous clean gutter between colorbar and Panel c!
    gs_left = fig.add_gridspec(1, 3, left=0.06, right=0.57, bottom=0.14, top=0.84,
                               width_ratios=[1.0, 1.0, 0.065], wspace=0.14)
    gs_right = fig.add_gridspec(1, 1, left=0.68, right=0.98, bottom=0.14, top=0.84)
    ax_a = fig.add_subplot(gs_left[0, 0])
    ax_b = fig.add_subplot(gs_left[0, 1])
    cax = fig.add_subplot(gs_left[0, 2])
    ax_c = fig.add_subplot(gs_right[0, 0])

    purities = [0.10, 0.25, 0.60]
    depths = [30, 80, 180]
    im_ref = None

    for ax, op, letter in ((ax_a, "OP_A", "a"), (ax_b, "OP_B", "b")):
        lf = ngs_rep["lofreq_summary"][op]
        mat = np.zeros((len(purities), len(depths)))
        for r, p in enumerate(purities):
            for c, d in enumerate(depths):
                mat[r, c] = (lf[f"StressGrid_p{p:.2f}_d{d}x"]["constituent_recall"] or 0.0) * 100
        im_ref = ax.imshow(mat, cmap=SEQ_CMAP, vmin=0, vmax=100, aspect="equal")
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{d}×" for d in depths])
        ax.set_yticks(range(3))
        if op == "OP_A":
            ax.set_yticklabels([f"p = {p:.2f}" for p in purities])
            ax.set_ylabel("Tumour purity")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Target sequencing depth")
        thr_txt = "QUAL ≥ 20, AF ≥ 4%" if op == "OP_A" else "QUAL ≥ 15, AF ≥ 2%"
        ax.set_title(f"LoD heatmap — {op}\n({thr_txt}; 60 templates/cell)", fontsize=9.6)
        # Crisp 1.6 pt white cell gridlines
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for r in range(3):
            for c in range(3):
                v = mat[r, c]
                ax.text(c, r, f"{v:.1f}%", ha="center", va="center",
                        color="white" if v >= 52 else PAL["ink_strong"],
                        fontsize=9.8, fontweight="bold")
        add_panel_label(ax, letter, x=-0.16 if op == "OP_A" else -0.08, y=1.08)

    # Single shared colorbar cleanly aligned with Panels a & b
    cbar = fig.colorbar(im_ref, cax=cax)
    cbar.set_label("Variant recall (%)", color=PAL["ink"], fontsize=8.8, labelpad=6)
    cbar.outline.set_edgecolor(PAL["spine"])
    cbar.outline.set_linewidth(0.7)
    cbar.ax.tick_params(colors=PAL["ink"], labelsize=8.2)

    # Panel c: Ordered 3-step purity progression (#D97757 -> #2A9D8F -> #1D3557)
    style_axes(ax_c, "y")
    styles = [
        (0.10, PAL["coral"]),  # low purity (hard)
        (0.25, PAL["teal"]),   # intermediate purity
        (0.60, PAL["navy"]),   # high purity
    ]
    for p, col in styles:
        ya = [(ngs_rep["lofreq_summary"]["OP_A"][f"StressGrid_p{p:.2f}_d{d}x"]["constituent_recall"] or 0) * 100 for d in depths]
        yb = [(ngs_rep["lofreq_summary"]["OP_B"][f"StressGrid_p{p:.2f}_d{d}x"]["constituent_recall"] or 0) * 100 for d in depths]
        ax_c.plot(depths, ya, "o-", color=col, lw=2.0, markersize=5.8,
                  markeredgecolor="white", markeredgewidth=0.6,
                  label=f"p = {p:.2f} OP_A (AF ≥ 4%)", zorder=4)
        ax_c.plot(depths, yb, "s--", color=col, lw=1.6, alpha=0.88, markersize=5.2,
                  markeredgecolor="white", markeredgewidth=0.5,
                  label=f"p = {p:.2f} OP_B (AF ≥ 2%)", zorder=3)
    ax_c.set_xticks(depths)
    ax_c.set_xticklabels([f"{d}×" for d in depths])
    ax_c.set_xlim(18, 192)
    ax_c.set_ylim(0, 106)
    ax_c.set_xlabel("Sequencing depth")
    ax_c.set_ylabel("Variant recall (%)")
    ax_c.set_title("Operating-point LoD trade-off\n(540 FASTQs incl. 54 zero-mut controls)", fontsize=9.6)
    ax_c.legend(frameon=True, facecolor="white", edgecolor=PAL["grid"], fontsize=7.4, loc="lower right")
    add_panel_label(ax_c, "c", x=-0.16, y=1.08)

    save_outputs(fig, "fig5", qa_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Redraw V3 publication figures (Fig. 2–6) in unified Nature style.")
    parser.add_argument("--qa-pdf-dir", type=Path, default=None, help="Optional scratch dir for QA PDF copies")
    args = parser.parse_args()

    blind_rep = json.loads((EVAL_REL / "single_shot_blind_tabular_report.json").read_text())
    ngs_rep = json.loads((EVAL_REL / "full_ngs_and_u4_report.json").read_text())
    p2_rep = json.loads((EVAL_PILOT / "patch2_v2_archive_and_2x2_factorial.json").read_text())
    p4_rep = json.loads((EVAL_PILOT / "patch4_sv_cna_funnel.json").read_text())
    s1a_rep = json.loads((EVAL_PILOT / "stage1a_liftover_bed_report.json").read_text())

    print("Redrawing publication figures Fig. 2–6 ...", flush=True)
    draw_fig2_liftover(blind_rep, p4_rep, s1a_rep, args.qa_pdf_dir)
    draw_fig3_tabular_fidelity(blind_rep, p2_rep, args.qa_pdf_dir)
    draw_fig4_utility_and_mia(blind_rep, ngs_rep, args.qa_pdf_dir)
    draw_fig5_physical_ngs(ngs_rep, args.qa_pdf_dir)
    draw_fig6_stress_grid(ngs_rep, args.qa_pdf_dir)
    print("All 5 code-generated figures (tex/fig2.png..fig6.png) redrawn cleanly!", flush=True)


if __name__ == "__main__":
    main()
