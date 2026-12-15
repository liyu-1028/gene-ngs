#!/usr/bin/env python3
"""Global publication styling and colorblind-safe semantic palette for NARGAB (OUP).

Canvas standards:
  - Double-column width: 178 mm (7.008 in)
  - Single-column width:  86 mm (3.386 in)
  - Panel labels: uppercase bold sans-serif A, B, C, D (10.5 pt)
  - Editable TrueType vector PDF fonts (pdf.fonttype = 42)
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

MM_TO_IN = 1.0 / 25.4
DOUBLE_COL_IN = 178.0 * MM_TO_IN  # 7.008 in
SINGLE_COL_IN = 86.0 * MM_TO_IN   # 3.386 in

NARGAB_RCPARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 7.4,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.titlepad": 6.0,
    "axes.labelsize": 7.9,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#1F2937",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "grid.color": "#E6E8EC",
    "grid.linewidth": 0.45,
    "grid.linestyle": "-",
    "legend.fontsize": 6.7,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.columnspacing": 1.0,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
}

# Master semantic palette (Okabe-Ito colorblind-safe + OUP/NARGAB restrained tones)
PALETTE = {
    "lofreq":      "#3B75AF",  # Steel Blue
    "fb_qual":     "#C84B31",  # Muted Vermilion (mismatch / collapse)
    "fb_ao":       "#1B9E77",  # Deep Teal (calibrated / rescued)
    "vardict_a":   "#5C6BC0",  # Slate Indigo
    "vardict_b":   "#1D3557",  # Midnight Navy (top local realignment)
    "amber":       "#D97706",  # Amber (PAR1 / auxiliary highlight)
    "amber_soft":  "#E6A15C",  # Soft Amber (Exact Precision bar)
    "plum":        "#7B5EA7",  # Plum (MIA / paired VarDict)
    "charcoal":    "#2D3748",  # Charcoal (real data / baseline)
    "neutral":     "#8C96A5",  # Slate Gray (Unknown / auxiliary)
    "steel_deep":  "#2B5C8F",  # Deep Steel Blue (Exact-set acc / E2E recall)
    "steel_mid":   "#5B9BD5",  # Mid Steel Blue (ploidy=10)
    "light_blue":  "#8CB4D9",  # Light Blue (bin-covered / 95% CI)
    "ci95_blue":   "#7FA6CC",  # 95% CI line in TOST
    "ink":         "#1F2937",
    "muted":       "#526072",
    "spine":       "#333333",
    "grid":        "#E6E8EC",
    "ref_line":    "#64748B",
    "band_soft":   "#F1F5F9",
    "tost_bg":     "#ECF7F4",
    # Architecture boxes (Fig. 1A)
    "l1_navy":     "#1E3A5F",
    "l2_blue":     "#2B6CB0",
    "l3a_teal":    "#1B9E77",
    "l3b_amber":   "#D97706",
    "l4_red":      "#C84B31",
    "phys_bg":     "#F2F7FB",
    "phys_edge":   "#93B8D8",
    "diag_bg":     "#FDF8F2",
    "diag_edge":   "#E6B88A",
    # Colorblind-safe status tiles (Fig. 6A)
    "ok_bg":       "#D8F0EA",
    "ok_fg":       "#0F5C4A",
    "fail_bg":     "#FBE4DF",
    "fail_fg":     "#9B2C1A",
    "nt_bg":       "#F1F3F5",
    "nt_fg":       "#6B7280",
}

# Locked triple-encoding (color + linestyle + marker) for short-variant callers
CALLER_STYLE = {
    "lofreq":    dict(color=PALETTE["lofreq"],    linestyle="--", marker="^"),
    "fb_qual":   dict(color=PALETTE["fb_qual"],   linestyle="-",  marker="o"),
    "fb_ao":     dict(color=PALETTE["fb_ao"],     linestyle="-",  marker="s"),
    "vardict_a": dict(color=PALETTE["vardict_a"], linestyle="-.", marker="D"),
    "vardict_b": dict(color=PALETTE["vardict_b"], linestyle=":",  marker="D"),
}

# Custom continuous blue-cyan colormap matching NARGAB spec
BLUE_CYAN_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "nargab_blue_cyan",
    [
        (0.00, "#F7FBFF"),
        (0.25, "#C6DBEF"),
        (0.55, "#6BAED6"),
        (0.80, "#2171B5"),
        (1.00, "#08306B"),
    ],
)


def apply_nargab_style() -> None:
    mpl.rcParams.update(NARGAB_RCPARAMS)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.13, y: float = 1.07) -> None:
    """Add NARGAB-style uppercase bold panel letter (A, B, C, D) outside top-left."""
    ax.text(
        x, y, label.upper(),
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color="#111827",
        va="bottom",
        ha="left",
    )


def heatmap_text_color(val: float, vmin: float = 0.0, vmax: float = 100.0, cmap=BLUE_CYAN_CMAP) -> str:
    """Select white or dark charcoal text automatically based on perceived RGB luminance."""
    norm = float(np.clip((val - vmin) / max(1e-9, vmax - vmin), 0.0, 1.0))
    r, g, b, _ = cmap(norm)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "#FFFFFF" if lum < 0.55 else "#1F2937"


def style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.grid(axis=axis, color=PALETTE["grid"], linewidth=0.45, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
