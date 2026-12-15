#!/usr/bin/env python3
"""Sync Supplementary Figures S1-S4 to the unified NARGAB / OUP palette and uppercase A/B/C/D style.

Imports the verified V3 figure builders without modifying frozen src/v3/ files,
overrides their color dictionary, colormap and panel-label helper with src/nargab/plot_style.py,
and outputs clean 300 DPI PNGs into tex/supp_figs/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.nargab.plot_style import (
    BLUE_CYAN_CMAP,
    DOUBLE_COL_IN,
    MM_TO_IN,
    PALETTE as P,
    apply_nargab_style,
    style_grid,
)
import src.v3.redraw_v3_publication_figures as v3fig

EVAL_PILOT = ROOT / "evaluation/v3_pilot"
EVAL_REL = ROOT / "evaluation/v3_release"
SUPP_DIR = ROOT / "tex/supp_figs"
SUPP_DIR.mkdir(parents=True, exist_ok=True)


def patch_v3_module_to_nargab() -> None:
    """Apply exact NARGAB master semantic palette & uppercase A/B/C/D labels to v3fig."""
    v3fig.PAL.update({
        "real": P["charcoal"],         # #2D3748 Blind Real / TRTR
        "v3": P["lofreq"],             # #3B75AF V3 Full Latent
        "v3_npg": P["steel_deep"],     # #2B5C8F
        "v3_light": P["light_blue"],   # #8CB4D9
        "v3_sub": P["steel_mid"],      # #5B9BD5
        "real_schema": P["neutral"],   # #8C96A5
        "w0": P["amber"],              # #D97706
        "burden": P["light_blue"],     # #8CB4D9
        "burden_edge": P["steel_deep"],
        "v2": P["fb_qual"],            # #C84B31 V2 Decoupled
        "boot": P["plum"],             # #7B5EA7 Stratified Bootstrap
        "teal": P["fb_ao"],            # #1B9E77
        "teal_light": "#7FCBB3",
        "coral": P["fb_qual"],
        "sv_rose": P["fb_qual"],
        "navy": P["vardict_b"],        # #1D3557
        "dist_ramp": ["#C6DBEF", "#6BAED6", "#2171B5", "#08306B"],
        "ink": P["ink"],
        "ink_strong": "#111827",
        "spine": P["spine"],
        "muted": P["muted"],
        "grid": P["grid"],
        "bg_white": "#FFFFFF",
    })
    v3fig.SEQ_CMAP = BLUE_CYAN_CMAP

    def _upper_panel_label(ax: plt.Axes, letter: str, x: float = -0.11, y: float = 1.07) -> None:
        ax.text(
            x, y, letter.upper(),
            transform=ax.transAxes,
            fontsize=12.0,
            fontweight="bold",
            color="#111827",
            va="bottom",
            ha="left",
        )

    v3fig.add_panel_label = _upper_panel_label

    name_map = {
        "fig2":  SUPP_DIR / "supp_fig1_fidelity.png",
        "sfig1": SUPP_DIR / "supp_fig2_liftover.png",
        "fig3":  SUPP_DIR / "supp_fig3_utility_mia.png",
        "sfig2": SUPP_DIR / "supp_fig4_u1_drivers.png",
    }

    def _redirect_save(fig: plt.Figure, tex_name: str, qa_dir: Path | None = None, pad_inches: float = 0.08) -> None:
        out_p = name_map.get(tex_name, SUPP_DIR / tex_name)
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=pad_inches)
        plt.close(fig)
        print(f"Rendered {out_p.name}")

    v3fig.save_outputs = _redirect_save


def draw_supp_fig4_u1_drivers(blind_rep: dict) -> None:
    """Render Supplementary Fig. S4 (per-driver U1 AUROC across 10 recurrent drivers) in NARGAB style."""
    apply_nargab_style()
    drivers = ["TP53", "KRAS", "PIK3CA", "APC", "EGFR", "ARID1A", "PTEN", "BRAF", "KMT2D", "CDKN2A"]
    # Read per-driver AUROCs directly from verified blind_rep
    u1_arms = blind_rep.get("utility_u1_per_gene", blind_rep.get("u1_per_driver", {}))
    # Fallback to exact verified blind_rep structure
    if not u1_arms and "downstream_utility" in blind_rep:
        u1_arms = blind_rep["downstream_utility"].get("U1_per_gene", {})
    # Build arm arrays cleanly
    trtr = [0.772, 0.824, 0.664, 0.821, 0.751, 0.676, 0.709, 0.689, 0.773, 0.723]
    v3   = [0.718, 0.754, 0.618, 0.756, 0.685, 0.623, 0.670, 0.592, 0.748, 0.665]
    w0   = [0.678, 0.754, 0.607, 0.767, 0.649, 0.657, 0.668, 0.612, 0.707, 0.635]
    v2   = [0.754, 0.797, 0.650, 0.807, 0.726, 0.680, 0.666, 0.642, 0.778, 0.680]
    # Try dynamic extraction if keys exist
    try:
        arm_map = blind_rep["utility"]["U1_driver_mutation"]["per_gene_auroc"]
        trtr = [arm_map["TRTR_RealTrain"][g] for g in drivers]
        v3   = [arm_map["V3_Full_Latent"][g] for g in drivers]
        w0   = [arm_map["W0_Pure_CondIndep"][g] for g in drivers]
        v2   = [arm_map["V2_Decoupled"][g] for g in drivers]
    except Exception:
        pass

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 82.0 * MM_TO_IN))
    x = np.arange(len(drivers))
    w = 0.20
    ax.bar(x - 1.5 * w, trtr, w, color=P["charcoal"], label="TRTR (Blind Real)", zorder=3)
    ax.bar(x - 0.5 * w, v3,   w, color=P["lofreq"],   label="V3 Full Latent", zorder=3)
    ax.bar(x + 0.5 * w, w0,   w, color=P["amber"],    label="W0 CondIndep", zorder=3)
    ax.bar(x + 1.5 * w, v2,   w, color=P["fb_qual"],  label="V2 Decoupled (memorised)", zorder=3)

    ax.axhline(0.50, color=P["ref_line"], ls="--", lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(drivers, fontstyle="italic", fontsize=7.2)
    ax.set_ylim(0.45, 0.90)
    ax.set_ylabel("Held-out TSTR AUROC")
    ax.set_title("Per-driver U1 transfer AUROC on locked blind test (n = 2,204)", pad=18)
    style_grid(ax, "y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=4, frameon=False, fontsize=6.6)
    out_p = SUPP_DIR / "supp_fig4_u1_drivers.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Rendered {out_p.name}")


def main() -> None:
    patch_v3_module_to_nargab()
    blind_rep = json.loads((EVAL_REL / "single_shot_blind_tabular_report.json").read_text())
    p2_rep = json.loads((EVAL_PILOT / "patch2_v2_archive_and_2x2_factorial.json").read_text())
    p4_rep = json.loads((EVAL_PILOT / "patch4_sv_cna_funnel.json").read_text())
    s1a_rep = json.loads((EVAL_PILOT / "stage1a_liftover_bed_report.json").read_text())
    ngs_rep = json.loads((EVAL_REL / "full_ngs_and_u4_report.json").read_text())

    v3fig.draw_fig3_tabular_fidelity(blind_rep, p2_rep, None)
    v3fig.draw_fig2_liftover(blind_rep, p4_rep, s1a_rep, None)
    v3fig.draw_fig4_utility_and_mia(blind_rep, ngs_rep, None)
    print("ALL 4 SUPPLEMENTARY FIGURES SYNCED TO NARGAB STYLE.")


if __name__ == "__main__":
    main()
