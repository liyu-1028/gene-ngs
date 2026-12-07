#!/usr/bin/env python3
"""Full V3 Stage 4: Publication-Grade Figures (PDF + 300-DPI PNG), ScienceDB V3
Release Manifest (`MANIFEST_V3_SHA256.txt`), and Release Documentation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EVAL_PILOT = ROOT / "evaluation/v3_pilot"
EVAL_REL = ROOT / "evaluation/v3_release"
FIG_DIR = EVAL_REL / "figures"
RELEASE_DIR = ROOT / "data/v3_release"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6E6E6E"
C_DARK = "#222222"


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig1_liftover_and_funnels(blind_rep: dict, p4_rep: dict, s1a_rep: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: Mutation Liftover Funnel (Train+Val + Blind = 78,142)
    ax = axes[0]
    classes = ["SNV", "DEL_1_5bp", "INS_1_5bp", "DEL_gt5bp", "MNV", "INS_gt5bp"]
    dev_sub = s1a_rep["mutations_funnel_train_val"]["by_variant_subclass"]
    bl_sub = blind_rep["blind_liftover_funnel"]["mutations"]["by_subclass"]
    dev_vals = [dev_sub[c]["mapped"] for c in classes]
    bl_vals = [bl_sub[c]["mapped"] for c in classes]
    x = np.arange(len(classes))
    ax.bar(x, dev_vals, color=C_BLUE, label="Train+Val (62,669 / 100%)")
    ax.bar(x, bl_vals, bottom=dev_vals, color=C_SKY, label="Blind Test (15,473 / 100%)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["SNV", "DEL\n1-5bp", "INS\n1-5bp", "DEL\n>5bp", "MNV", "INS\n>5bp"])
    ax.set_ylabel("Mapped & REF-Verified Variants (log scale)")
    ax.set_title("A. hg19->GRCh38 Mutation Funnel\n(78,142/78,142; 0 excl, 0 REF=ALT)")
    for i, (d, b) in enumerate(zip(dev_vals, bl_vals)):
        ax.text(i, (d + b) * 1.15, f"{d+b:,}", ha="center", va="bottom", fontsize=7.5)
    ax.legend(frameon=False, loc="upper right")

    # Panel B: SV Liftover by Orientation & Breakpoint Proximity
    ax = axes[1]
    orients = ["3to5", "5to3", "3to3", "5to5"]
    dev_sv = p4_rep["sv_funnel"]["by_connection_type"]
    bl_sv = blind_rep["blind_liftover_funnel"]["svs"]["by_conn_type"]
    d_sv = [dev_sv[o]["mapped"] for o in orients]
    b_sv = [bl_sv.get(o, 0) for o in orients]
    xo = np.arange(len(orients))
    ax.bar(xo, d_sv, color=C_GREEN, label="Train+Val (1,537/1,542)")
    ax.bar(xo, b_sv, bottom=d_sv, color="#7AD151", label="Blind Test (398/399)")
    ax.set_xticks(xo)
    ax.set_xticklabels(orients)
    ax.set_ylabel("Lifted Genomic DNA Fusions")
    ax.set_title("B. DNA SV/Fusion Funnel by Orientation\n(99.69% mapped; 6 excl all missing/NA)")
    for i, (d, b) in enumerate(zip(d_sv, b_sv)):
        ax.text(i, d + b + 18, f"{d+b}", ha="center", va="bottom", fontsize=8)
    ax.legend(frameon=False, loc="upper right")

    # Panel C: Breakpoint Proximity to Compact Exon BED & Unseen Blind On-Target
    ax = axes[2]
    prox = p4_rep["sv_funnel"]["breakpoint_proximity_to_compact_exon_bed_2N"]
    p_labels = ["Exon\n(0 bp)", "Flank\n(1-500 bp)", "Intronic\n(0.5-10 kb)", "Distal\n(>10 kb)"]
    p_vals = [
        prox.get("in_exon_target_0bp", 0),
        prox.get("flanking_1_500bp", 0),
        prox.get("intronic_501_10000bp", 0),
        prox.get("distal_gt_10kb", 0),
    ]
    xp = np.arange(len(p_labels))
    bars = ax.bar(xp, p_vals, color=[C_BLUE, C_SKY, C_ORANGE, C_VERM])
    ax.set_xticks(xp)
    ax.set_xticklabels(p_labels)
    ax.set_ylabel("SV Breakends (2N = 3,074)")
    im3_on = blind_rep["blind_liftover_funnel"]["mutations"]["unseen_blind_ontarget_im3"] * 100
    im5_on = blind_rep["blind_liftover_funnel"]["mutations"]["unseen_blind_ontarget_im5"] * 100
    ax.set_title(f"C. SV Breakend Distance to Exons\n(Blind Mut On-Target: IM3 {im3_on:.2f}%, IM5 {im5_on:.2f}%)")
    for bar, v in zip(bars, p_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 22, f"{v}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    save_fig(fig, "fig1_liftover_and_bed_funnels")


def make_fig2_tabular_fidelity(blind_rep: dict, p2_rep: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    fid = blind_rep["fidelity_blind"]

    # Panel A: 7-Bin Mechanistic TMB Distribution on Locked Blind Test
    ax = axes[0, 0]
    bins = ["0", "(0,2]", "(2,5]", "(5,10]", "(10,20]", "(20,50]", ">50"]
    xb = np.arange(len(bins))
    w = 0.26
    y_real = [fid["V3_Full_Latent"]["tmb_bins_blind"][b] * 100 for b in bins]
    y_v3 = [fid["V3_Full_Latent"]["tmb_bins_syn"][b] * 100 for b in bins]
    y_w0 = [fid["W0_Pure_CondIndep"]["tmb_bins_syn"][b] * 100 for b in bins]
    ax.bar(xb - w, y_real, w, color=C_DARK, label="Locked Blind Real (n=2,204)")
    ax.bar(xb, y_v3, w, color=C_BLUE, label=f"V3 Full Latent (KS={fid['V3_Full_Latent']['tmb_same_formula_mech_ks']:.3f})")
    ax.bar(xb + w, y_w0, w, color=C_ORANGE, label=f"W0 CondIndep (KS={fid['W0_Pure_CondIndep']['tmb_same_formula_mech_ks']:.3f})")
    ax.set_xticks(xb)
    ax.set_xticklabels(bins)
    ax.set_ylabel("Cohort Percentage (%)")
    ax.set_xlabel("Mechanistic TMB (mut / Mb)")
    ax.set_title("A. Blind-Test Mechanistic TMB Distribution")
    ax.legend(frameon=False)

    # Panel B: 5-Arm Fidelity Comparison
    ax = axes[0, 1]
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
    ax.bar(xa - 0.18, co_r, 0.35, color=C_BLUE, label="Co-Mutation Spearman rho (higher=better)")
    ax.bar(xa + 0.18, disc, 0.35, yerr=disc_err, capsize=2, color=C_VERM, label=f"Full-Feature 5-Fold CV Discriminator (HGB, {feature_count:,} feat)")
    ax.axhline(0.70, color=C_BLUE, ls="--", lw=1, alpha=0.6)
    ax.axhline(0.50, color=C_GRAY, ls=":", lw=1)
    ax.set_xticks(xa)
    ax.set_xticklabels(arm_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("B. Co-Mutation Recovery vs Distinguishability (Blind Test)")
    for i, (c, d) in enumerate(zip(co_r, disc)):
        ax.text(i - 0.18, c + 0.02, f"{c:.2f}", ha="center", fontsize=7.5)
        ax.text(i + 0.18, disc_ci[i, 1] + 0.02, f"{d:.3f}", ha="center", fontsize=7.5)
    ax.legend(frameon=False, loc="upper right")

    # Panel C: 12 Canonical Within-Cancer Pairs (Zero Pan-Cancer Confounding)
    ax = axes[1, 0]
    pairs = blind_rep["within_cancer_12_pairs_blind"]["pairs"]
    short_ct = lambda s: "NSCLC" if s.startswith("Non-Small") else s.split()[0]
    p_lbls = [f"{short_ct(r['cancer_type'])}: {r['pair']}" for r in pairs]
    y_idx = np.arange(len(pairs))
    v_real = [r["Blind_Real"] for r in pairs]
    v_v3 = [r["V3_Full_Latent"] for r in pairs]
    v_bo = [r["Burden_Only_NoPathway"] for r in pairs]
    ax.axvline(0, color=C_GRAY, lw=1)
    ax.scatter(v_real, y_idx, color=C_DARK, s=45, zorder=4, label="Blind Real")
    ax.scatter(v_v3, y_idx, color=C_BLUE, marker="s", s=38, zorder=3, label="V3 Full Latent (12/12 sign, rho=0.80)")
    ax.scatter(v_bo, y_idx, color=C_VERM, marker="^", s=38, zorder=2, label="Burden Only (6/12 sign, rho=0.30)")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(p_lbls, fontsize=7.8)
    ax.set_xlabel("Within-Cancer Pairwise Log-Odds Ratio")
    ax.set_title("C. Within-Cancer Mutual Exclusivity & Co-Mutation")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)

    # Panel D: 2x2 Generator x Rules Attribution
    ax = axes[1, 1]
    fac = p2_rep["orthogonal_2x2_generator_vs_rules"]
    cells = [
        ("V2 + Old Rules", "V2_Decoupled__Old_V2_Rules"),
        ("V2 + V3 Rules", "V2_Decoupled__Clean_V3_Rules"),
        ("V3 + Old Rules", "V3_Full_Latent__Old_V2_Rules"),
        ("V3 + V3 Rules", "V3_Full_Latent__Clean_V3_Rules"),
    ]
    xc = np.arange(len(cells))
    u2_v = [fac[k]["U2_cancer_type_auroc"] for _, k in cells]
    mae_v = [fac[k]["top30_gene_mae"] * 10 for _, k in cells]  # scaled x10 for visibility
    ax.bar(xc - 0.18, u2_v, 0.35, color=C_GREEN, label="U2 Cancer-Type AUROC")
    ax.bar(xc + 0.18, mae_v, 0.35, color=C_ORANGE, label="Top-30 Gene MAE (x10)")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for lbl, _ in cells], fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Metric Value")
    ax.set_title("D. 2x2 Generator x Rules Orthogonal Attribution")
    for i, (u, m) in enumerate(zip(u2_v, mae_v)):
        ax.text(i - 0.18, u + 0.02, f"{u:.3f}", ha="center", fontsize=7.5)
        ax.text(i + 0.18, m + 0.02, f"{m/10:.3f}", ha="center", fontsize=7.5)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig2_tabular_fidelity_and_biology")


def make_fig3_utility_and_mia(blind_rep: dict, ngs_rep: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))
    util = blind_rep["utility_blind"]

    # Panel A: U1 / U2 / U3 across 6 arms with 95% CIs
    ax = axes[0, 0]
    arm_keys = ["V2_Decoupled", "W0_Pure_CondIndep", "Burden_Only_NoPathway", "V3_Full_Latent", "Stratified_Bootstrap", "TRTR_RealTrain"]
    arm_names = ["V2", "W0", "BurdenOnly", "V3 Full", "Bootstrap", "TRTR"]
    colors = [C_VERM, C_ORANGE, C_SKY, C_BLUE, C_PURPLE, C_DARK]
    tasks = ["U1", "U2", "U3"]
    xt = np.arange(len(tasks))
    bw = 0.13
    for j, (ak, an, col) in enumerate(zip(arm_keys, arm_names, colors)):
        vals = [util[t]["arms"][ak]["auroc"] for t in tasks]
        lo = [util[t]["arms"][ak]["auroc"] - util[t]["arms"][ak]["ci95"][0] for t in tasks]
        hi = [util[t]["arms"][ak]["ci95"][1] - util[t]["arms"][ak]["auroc"] for t in tasks]
        ax.bar(xt + (j - 2.5) * bw, vals, bw, yerr=[lo, hi], capsize=2, color=col, label=an, error_kw={"lw": 0.9})
    ax.set_xticks(xt)
    ax.set_xticklabels(["U1: Held-Out Driver\n(PARTIAL: -0.058 vs TRTR)", "U2: Top-10 Cancer Type\n(V3 0.837 vs V2 0.475)", "U3: Residual TMB>=10\n(V3 0.914 vs TRTR 0.919)"])
    ax.set_ylim(0.4, 1.12)
    ax.set_ylabel("Macro AUROC (Locked Blind Test)")
    ax.set_title("A. Non-Circular Downstream Utility (400-draw Patient Bootstrap)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", ncol=3, loc="upper left", fontsize=7.5)

    # Panel B: Per-gene U1 AUROC
    ax = axes[0, 1]
    pg = blind_rep["per_gene_u1_blind"]
    drivers = list(pg.keys())
    xg = np.arange(len(drivers))
    ax.plot(xg, [pg[g]["TRTR_RealTrain"] for g in drivers], "o-", color=C_DARK, lw=1.8, label="TRTR RealTrain")
    ax.plot(xg, [pg[g]["V3_Full_Latent"] for g in drivers], "s-", color=C_BLUE, lw=1.8, label="V3 Full Latent")
    ax.plot(xg, [pg[g]["W0_Pure_CondIndep"] for g in drivers], "^--", color=C_ORANGE, lw=1.3, label="W0 CondIndep")
    ax.set_xticks(xg)
    ax.set_xticklabels(drivers, rotation=35, ha="right")
    ax.set_ylim(0.55, 0.88)
    ax.set_ylabel("AUROC on Blind Test")
    ax.set_title("B. Per-Driver U1 AUROC (Honest Gap vs TRTR)")
    ax.legend(frameon=False)

    # Panel C: 3-Space Memorization Audit (Train vs Locked Blind Test)
    ax = axes[1, 0]
    mia = blind_rep["mia_three_spaces_blind"]
    spaces = [
        ("S1: 1,640\nManhattan", lambda m: m["S1_Full_1640_Somatic"]["manhattan"]["dcr_mia_auroc"]),
        ("S1: 1,640\nJaccard", lambda m: m["S1_Full_1640_Somatic"]["jaccard"]["dcr_mia_auroc"]),
        ("S2: Clinical\n+Somatic", lambda m: m["S2_Joint_Clinical_Somatic"]["weighted_euclidean"]["dcr_mia_auroc"]),
        ("S3: Dense\nEuclidean", lambda m: m["S3_Dense_Driver_Burden"]["standardized_euclidean"]["dcr_mia_auroc"]),
        ("S3: Dense\nCosine", lambda m: m["S3_Dense_Driver_Burden"]["cosine"]["dcr_mia_auroc"]),
    ]
    xs = np.arange(len(spaces))
    w = 0.25
    ax.bar(xs - w, [fn(mia["V3_Full_Latent"]) for _, fn in spaces], w, color=C_BLUE, label="V3 Full Latent (max=0.522)")
    ax.bar(xs, [fn(mia["V2_Decoupled"]) for _, fn in spaces], w, color=C_ORANGE, label="V2 Decoupled")
    ax.bar(xs + w, [fn(mia["Stratified_Bootstrap"]) for _, fn in spaces], w, color=C_VERM, label="Stratified Bootstrap (pos. ctrl)")
    ax.axhline(0.55, color=C_GRAY, ls="--", lw=1, label="Memorization threshold (0.55)")
    ax.axhline(0.50, color=C_DARK, ls=":", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for lbl, _ in spaces])
    ax.set_ylim(0.4, 0.90)
    ax.set_ylabel("DCR MIA AUROC (Train vs Blind)")
    ax.set_title("C. 3-Space Memorization Audit (Not DP/Privacy Claim)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # Panel D: U4 2x2 Read-vs-Table Domain Shift
    ax = axes[1, 1]
    u4 = ngs_rep["u4_read_vs_table_2x2"]
    mat = np.array([
        [u4["Train_V3_Table__to__Test_Blind_Table"]["auroc"], u4["Train_V3_Table__to__Test_Blind_CalledReads"]["auroc"]],
        [u4["Train_V3_CalledReads__to__Test_Blind_Table"]["auroc"], u4["Train_V3_CalledReads__to__Test_Blind_CalledReads"]["auroc"]],
    ], dtype=float)
    im = ax.imshow(mat, cmap="Blues", vmin=0.5, vmax=1.0)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Test: Blind\nTruth Table", "Test: Blind\nCalled Reads"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Train: V3\nTruth Table", "Train: V3\nCalled Reads"])
    for r in range(2):
        for c in range(2):
            val = mat[r, c]
            ax.text(c, r, f"{val:.3f}" if not np.isnan(val) else "N/A", ha="center", va="center",
                    color="white" if val > 0.78 else "black", fontsize=11, fontweight="bold")
    ax.set_title("D. U4: 2x2 Read-vs-Table Domain Shift\n(500 Main V3 -> 100 Blind Real-Call)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="AUROC")

    fig.tight_layout()
    save_fig(fig, "fig3_utility_and_3space_memorization")


def make_fig4_physical_ngs(ngs_rep: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    lf_a = ngs_rep["lofreq_summary"]["OP_A"]
    v3_m = lf_a["V3_Main_120x"]
    cnv_m = ngs_rep["cnvkit_summary"]["V3_Main_120x"]["by_cna_class"]
    del_m = ngs_rep["delly_summary"]["V3_Main_120x"]["by_orientation"]

    audit = json.loads((EVAL_REL / "p0_audit_report.json").read_text())
    cna_audit = audit["P0-1"]["V3_Main_120x"]["recall"]
    mnv_audit = audit["P0-4"]["V3_Main_120x"]["OP_A"]
    mnv_constit = mnv_audit["Constituent-inclusive SNV recovery (LoFreq)"]
    mnv_cis = mnv_audit["Physical BAM read-level cis-phasing verification"]
    homdel_all = cna_audit["HOMDEL_CN0"]["overall"]
    homdel_ge3 = cna_audit["HOMDEL_CN0"]["exons_ge3"]
    loh = cna_audit["HEMDEL_CN1_LOH"]["overall"]

    # Panel A: V3_Main_120x (n=500) Recall Across ALL Physical Variant Classes
    ax = axes[0]
    items = [
        ("SNV", v3_m["by_fine_class"]["SNV"]["exact_recall"], v3_m["by_fine_class"]["SNV"]["exact_ci95"], C_BLUE),
        ("de novo\nSNV", v3_m["de_novo_snv_recall"], None, C_SKY),
        ("MNV\n(LoFreq\nconstit.*)", mnv_constit["recall"], mnv_constit["ci95"], C_SKY),
        ("MNV\n(BAM cis)", mnv_cis["recall"], mnv_cis["ci95"], C_BLUE),
        ("DEL\n1-5bp", v3_m["by_fine_class"]["DEL_1_5bp"]["exact_recall"], v3_m["by_fine_class"]["DEL_1_5bp"]["exact_ci95"], C_BLUE),
        ("DEL\n>5bp", v3_m["by_fine_class"]["DEL_gt5bp"]["exact_recall"], v3_m["by_fine_class"]["DEL_gt5bp"]["exact_ci95"], C_BLUE),
        ("INS\n1-5bp", v3_m["by_fine_class"]["INS_1_5bp"]["exact_recall"], v3_m["by_fine_class"]["INS_1_5bp"]["exact_ci95"], C_BLUE),
        ("INS\n>5bp", v3_m["by_fine_class"]["INS_gt5bp"]["exact_recall"], v3_m["by_fine_class"]["INS_gt5bp"]["exact_ci95"], C_BLUE),
        ("CNA\nAMP CN6", cnv_m["AMP_CN6"]["recall"], cnv_m["AMP_CN6"]["ci95"], C_GREEN),
        ("CNA\nHOMDEL\n(all)", homdel_all["recall"], homdel_all["ci95"], C_GREEN),
        ("CNA\nHOMDEL\n(>=3 ex)", homdel_ge3["recall"], homdel_ge3["ci95"], C_GREEN),
        ("CNA\nLOH CN1\n(n=9*)", loh["recall"], loh["ci95"], C_GREEN),
        ("SV\nDelly sr", ngs_rep["delly_summary"]["V3_Main_120x"]["recall_pass"], ngs_rep["delly_summary"]["V3_Main_120x"]["ci95_pass"], C_PURPLE),
    ]
    xi = np.arange(len(items))
    vals = [x[1] or 0.0 for x in items]
    lo = [(x[1] - x[2][0]) if (x[1] is not None and x[2]) else 0.0 for x in items]
    hi = [(x[2][1] - x[1]) if (x[1] is not None and x[2]) else 0.0 for x in items]
    ax.bar(xi, vals, yerr=[lo, hi], capsize=2, color=[x[3] for x in items], error_kw={"lw": 0.9})
    ax.set_xticks(xi)
    ax.set_xticklabels([x[0] for x in items], fontsize=7.0, rotation=40, ha="right")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Recall / Verification Rate")
    ax.set_title("A. V3 Main Cohort (500 Samples, 120x)\nAcross All Short, CNA & SV Classes\n*LoFreq exact MNV = 0% (splits to SNVs)\n*LOH CN1: exploratory (n=9)")
    for i, (v, h) in enumerate(zip(vals, hi)):
        ax.text(i, v + h + 0.02, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=6.5, rotation=90)

    # Panel B: Paired Blind Real-Call Equivalence (100 Direct vs 100 V3Schema) & V3_Main
    ax = axes[1]
    rd = lf_a["RealPaired_Direct"]
    rv = lf_a["RealPaired_V3Schema"]
    tost = ngs_rep["paired_real_call_tost"]["OP_A"]
    metrics_b = [
        ("Recall", [rd["constituent_recall"], rv["constituent_recall"], v3_m["constituent_recall"]]),
        ("Precision", [rd["precision"], rv["precision"], v3_m["precision"]]),
        ("VAF Pearson r", [rd["vaf_pearson_r"] or 0, rv["vaf_pearson_r"] or 0, v3_m["vaf_pearson_r"] or 0]),
    ]
    xb = np.arange(len(metrics_b))
    w = 0.25
    ax.bar(xb - w, [m[1][0] for m in metrics_b], w, color=C_DARK, label="Blind Real Direct (n=100)")
    ax.bar(xb, [m[1][1] for m in metrics_b], w, color=C_ORANGE, label="Blind Real V3Schema (n=100)")
    ax.bar(xb + w, [m[1][2] for m in metrics_b], w, color=C_BLUE, label="V3 Synthetic Main (n=500)")
    ax.set_xticks(xb); ax.set_xticklabels([m[0] for m in metrics_b])
    ax.set_ylim(0.7, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"B. Paired Real-Call Equivalence\n(Matched Seeds: {tost['exact_identical_pairs_out_of_100']}/100 identical, TOST p={tost['tost_margin_0.01_pvalue']:.1e})")
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper left", fontsize=7.5)

    # Panel C: Difficulty-Stratified Recall (Repeat vs Non-Repeat, SNV vs Indel)
    ax = axes[2]
    cats = ["SNV", "DEL 1-5bp", "INS 1-5bp", "Repeat/\nHomopol.", "Non-Repeat"]
    def _cat_vals(d):
        return [
            d["by_fine_class"]["SNV"]["exact_recall"] or 0,
            d["by_fine_class"]["DEL_1_5bp"]["exact_recall"] or 0,
            d["by_fine_class"]["INS_1_5bp"]["exact_recall"] or 0,
            d["repeat_ctx_recall"] or 0,
            d["nonrepeat_ctx_recall"] or 0,
        ]
    xc = np.arange(len(cats))
    ax.bar(xc - 0.18, _cat_vals(rd), 0.35, color=C_DARK, label="Blind Real Direct (n=100)")
    ax.bar(xc + 0.18, _cat_vals(v3_m), 0.35, color=C_BLUE, label="V3 Synthetic Main (n=500)")
    ax.set_xticks(xc); ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0.7, 1.09)
    ax.set_ylabel("Recall (LoFreq OP_A)")
    ax.set_title("C. Difficulty-Stratified Recall\n(V3 Synthetic vs Blind Real-Call)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper right", fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig4_physical_ngs_and_realpaired")


def make_fig5_stress_grid_lod(ngs_rep: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))
    purities = [0.10, 0.25, 0.60]
    depths = [30, 80, 180]

    for ax_i, op in enumerate(("OP_A", "OP_B")):
        ax = axes[ax_i]
        lf = ngs_rep["lofreq_summary"][op]
        mat = np.zeros((len(purities), len(depths)))
        for r, p in enumerate(purities):
            for c, d in enumerate(depths):
                mat[r, c] = (lf[f"StressGrid_p{p:.2f}_d{d}x"]["constituent_recall"] or 0.0) * 100
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{d}x" for d in depths])
        ax.set_yticks(range(3)); ax.set_yticklabels([f"p={p:.2f}" for p in purities])
        ax.set_xlabel("Target Sequencing Depth")
        ax.set_ylabel("Tumor Purity")
        thr_txt = "QUAL>=20, AF>=4%" if op == "OP_A" else "QUAL>=15, AF>=2%"
        ax.set_title(f"{'A' if op=='OP_A' else 'B'}. LoD Heatmap — {op}\n({thr_txt}; 60 templates/cell)")
        for r in range(3):
            for c in range(3):
                v = mat[r, c]
                ax.text(c, r, f"{v:.1f}%", ha="center", va="center",
                        color="white" if v > 55 else "black", fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (%)")

    # Panel C: Operating-Point Recall Curves vs Depth & Zero-Mutation FPR/Mb
    ax = axes[2]
    styles = [(0.10, C_VERM), (0.25, C_ORANGE), (0.60, C_BLUE)]
    for p, col in styles:
        ya = [(ngs_rep["lofreq_summary"]["OP_A"][f"StressGrid_p{p:.2f}_d{d}x"]["constituent_recall"] or 0) * 100 for d in depths]
        yb = [(ngs_rep["lofreq_summary"]["OP_B"][f"StressGrid_p{p:.2f}_d{d}x"]["constituent_recall"] or 0) * 100 for d in depths]
        ax.plot(depths, ya, "o-", color=col, lw=1.8, label=f"p={p:.2f} OP_A (AF>=4%)")
        ax.plot(depths, yb, "s--", color=col, lw=1.4, alpha=0.8, label=f"p={p:.2f} OP_B (AF>=2%)")
    ax.set_xticks(depths); ax.set_xticklabels([f"{d}x" for d in depths])
    ax.set_ylim(0, 105)
    ax.set_xlabel("Sequencing Depth")
    ax.set_ylabel("Variant Recall (%)")
    ax.set_title("C. Operating-Point LoD Trade-Off\n(540 Grid FASTQs incl. 54 Zero-Mut Neg Ctrls)")
    ax.legend(frameon=False, fontsize=7.2, loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig5_stress_grid_lod")


def build_release_manifest() -> dict:
    files = []
    for sub in ("model", "beds", "tabular", "manifests", "fastq"):
        base = RELEASE_DIR / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file():
                h = hashlib.sha256()
                with p.open("rb") as f:
                    for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
                        h.update(ch)
                rel = str(p.relative_to(RELEASE_DIR))
                files.append((h.hexdigest(), p.stat().st_size, rel))
    manifest_p = RELEASE_DIR / "MANIFEST_V3_SHA256.txt"
    manifest_p.write_text("".join(f"{sha}  {rel}\n" for sha, _, rel in files))
    tot_gb = sum(sz for _, sz, _ in files) / 1e9
    return {"n_files": len(files), "total_size_gb": round(tot_gb, 3), "manifest_path": str(manifest_p)}


def main() -> None:
    import sys
    figs_only = "--figures-only" in sys.argv
    blind_rep = json.loads((EVAL_REL / "single_shot_blind_tabular_report.json").read_text())
    ngs_rep = json.loads((EVAL_REL / "full_ngs_and_u4_report.json").read_text())
    p2_rep = json.loads((EVAL_PILOT / "patch2_v2_archive_and_2x2_factorial.json").read_text())
    p4_rep = json.loads((EVAL_PILOT / "patch4_sv_cna_funnel.json").read_text())
    s1a_rep = json.loads((EVAL_PILOT / "stage1a_liftover_bed_report.json").read_text())

    make_fig1_liftover_and_funnels(blind_rep, p4_rep, s1a_rep)
    make_fig2_tabular_fidelity(blind_rep, p2_rep)
    make_fig3_utility_and_mia(blind_rep, ngs_rep)
    make_fig4_physical_ngs(ngs_rep)
    make_fig5_stress_grid_lod(ngs_rep)
    man = None if figs_only else build_release_manifest()
    print(json.dumps({"figures_dir": str(FIG_DIR), "figures": sorted(p.name for p in FIG_DIR.iterdir()), "manifest": man}, indent=2))


if __name__ == "__main__":
    main()
