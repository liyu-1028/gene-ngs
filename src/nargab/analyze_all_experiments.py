#!/usr/bin/env python3
"""Comprehensive Statistical & Event-Level Aggregation for NARGAB Experiments A, B, and C.

Produces:
  - evaluation/nargab/exp_a_short_variant_benchmark.json
  - evaluation/nargab/exp_a_mnv_event_level_comparison.tsv
  - evaluation/nargab/exp_a_pr_curves.json
  - evaluation/nargab/exp_b_cnvkit_causal_intervention.json
  - evaluation/nargab/exp_b_cnvkit_stratified_table.tsv
  - evaluation/nargab/exp_c_aligner_and_delly_2x2.json
  - evaluation/nargab/EXPERIMENT_SUMMARY.md

Strictly read-only on data/v3_release/ and evaluation/v3_release/.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam
from scipy.stats import chi2, norm, pearsonr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.nargab.common import (
    EVAL_DIR,
    FREEBAYES_MAX_COMPLEX_GAP,
    REF_DIR,
    RELEASE_DIR,
    WORK_DIR,
    atomize_variant_py,
    build_full_1248_tasks,
    left_normalize_variant,
)

V3_CKPT_DIR = RELEASE_DIR / "checkpoints"
P0_03_TSV = ROOT / "evaluation/v3_release/p0_03_event_level_physical_audit.tsv.gz"

CKPT_MM2_FB = WORK_DIR / "ckpt_mm2_freebayes"
CKPT_MM2_VD = WORK_DIR / "ckpt_mm2_vardict"
CKPT_MM2_CNV = WORK_DIR / "ckpt_mm2_cnvkit"
CKPT_MM2_DELLY = WORK_DIR / "ckpt_mm2_delly"

CKPT_BWA_LF = WORK_DIR / "ckpt_bwa_lofreq"
CKPT_BWA_FB = WORK_DIR / "ckpt_bwa_freebayes"
CKPT_BWA_DELLY = WORK_DIR / "ckpt_bwa_delly"


def wilson_ci(tp: int, n: int) -> dict[str, Any]:
    if n <= 0:
        return {"tp": 0, "n": 0, "rate": None, "ci95": [None, None]}
    p = tp / n
    z = float(norm.ppf(0.975))
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return {
        "tp": int(tp),
        "n": int(n),
        "rate": round(p, 5),
        "ci95": [round(max(0.0, c - h), 5), round(min(1.0, c + h), 5)],
    }


def poisson_bounds(k: int, total_bp: int) -> dict[str, Any]:
    mb = total_bp / 1e6
    if mb <= 0:
        return {"fp": int(k), "mb": 0.0, "fpr_per_mb": None}
    return {
        "fp": int(k),
        "total_bp": int(total_bp),
        "total_mb": round(mb, 3),
        "fpr_per_mb": round(k / mb, 5),
        "poisson_one_sided95_upper_per_mb": round(float(chi2.ppf(0.95, 2 * (k + 1)) / 2.0 / mb), 5),
        "garwood_two_sided95_upper_per_mb": round(float(chi2.ppf(0.975, 2 * (k + 1)) / 2.0 / mb), 5),
    }


def load_truth_normalized(tasks: list[dict]) -> dict[str, list[dict[str, Any]]]:
    """Normalize every sample's truth short variants identically to VCF left-normalization."""
    out: dict[str, list[dict[str, Any]]] = {}
    with pysam.FastaFile(str(REF_DIR / "hg38.fa")) as fa:
        for t in tasks:
            sid = t["sample_id"]
            if sid in out:
                continue
            rows = []
            for idx, m in enumerate(t["mutations"]):
                c, p, r_n, a_n = left_normalize_variant(fa, m["chrom"], int(m["pos"]), m["ref"], m["alt"])
                atoms = atomize_variant_py(c, p, r_n, a_n)
                rows.append({
                    "truth_index": idx,
                    "key": (c, p, r_n, a_n),
                    "atoms": atoms,
                    "chrom": c,
                    "pos": p,
                    "raw_pos": int(m["pos"]),
                    "ref": r_n,
                    "alt": a_n,
                    "gene": m["gene"],
                    "fine_class": m["fine_class"],
                    "repeat_ctx": bool(m.get("repeat_ctx", False)),
                    "is_de_novo": bool(m.get("is_de_novo", False)),
                    "expected_vaf": float(m["expected_vaf"]),
                })
            out[sid] = rows
    return out


def load_p0_03_fastq_support() -> dict[tuple[str, str, int, str], dict[str, Any]]:
    """Load Layer 3a raw-FASTQ read support (>=2) from frozen P0-03 event audit table."""
    df = pd.read_csv(P0_03_TSV, sep="\t", low_memory=False)
    out: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    sv_df = df[df["modality"].isin(["SNV", "DEL_1_5bp", "DEL_gt5bp", "INS_1_5bp", "INS_gt5bp", "MNV"])]
    for _, r in sv_df.iterrows():
        key = (
            str(r["sequencing_sample_id"]),
            str(r["chrom"]),
            int(r["pos"]),
            str(r["modality"]),
        )
        out[key] = {
            "fastq_alt_reads": int(r["fastq_support_reads"]) if pd.notna(r.get("fastq_support_reads")) else None,
            "fastq_total_depth": int(r["fastq_total_depth"]) if pd.notna(r.get("fastq_total_depth")) else None,
            "rs_ge2": bool(r["read_supported_ge2"]) if pd.notna(r.get("read_supported_ge2")) else None,
            "rs_ge1": bool(r["read_supported_ge1"]) if pd.notna(r.get("read_supported_ge1")) else None,
        }
    return out


def score_calls_sample(
    calls: list[dict[str, Any]],
    truths: list[dict[str, Any]],
    pred_filter,
) -> dict[str, Any]:
    """Score filtered candidate calls against sample truth using BOTH Exact Haplotype & Atomized Constituent matching."""
    kept = [c for c in calls if pred_filter(c)]
    exact_map: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    atom_map: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    for c in kept:
        k = (c["chrom"], int(c["pos"]), c["ref"].upper(), c["alt"].upper())
        if k not in exact_map or c["qual"] > exact_map[k]["qual"]:
            exact_map[k] = c
        for ak in atomize_variant_py(*k):
            if ak not in atom_map or c["qual"] > atom_map[ak]["qual"]:
                atom_map[ak] = c

    used_exact: set[tuple[str, int, str, str]] = set()
    used_atom: set[tuple[str, int, str, str]] = set()
    truth_rows = []
    for tr in truths:
        tk = tr["key"]
        hit_exact = exact_map.get(tk)
        exact_ok = hit_exact is not None
        if exact_ok:
            used_exact.add(tk)
            for ak in tr["atoms"]:
                used_atom.add(ak)
            obs_af = float(hit_exact["af"])
            obs_qual = float(hit_exact["qual"])
            atom_ok = True
        else:
            # Check atomized constituent recovery (all constituent SNVs present in atom_map)
            atom_hits = [atom_map.get(ak) for ak in tr["atoms"]]
            if atom_hits and all(h is not None for h in atom_hits):
                atom_ok = True
                for ak in tr["atoms"]:
                    used_atom.add(ak)
                obs_af = float(np.mean([h["af"] for h in atom_hits]))
                obs_qual = float(min(h["qual"] for h in atom_hits))
            else:
                atom_ok = False
                obs_af = None
                obs_qual = None

        truth_rows.append({
            **tr,
            "exact": exact_ok,
            "atomized": atom_ok,
            "obs_vaf": obs_af,
            "obs_qual": obs_qual,
        })

    # Count FPs cleanly: calls whose exact key was not used AND whose atoms are not subset of used_atom
    fp_exact = 0
    fp_atom = 0
    for k, c in exact_map.items():
        if k not in used_exact:
            fp_exact += 1
            atoms_k = atomize_variant_py(*k)
            if not (atoms_k and all(ak in used_atom for ak in atoms_k)):
                fp_atom += 1

    return {
        "n_calls": len(exact_map),
        "fp_exact": fp_exact,
        "fp_atom": fp_atom,
        "rows": truth_rows,
    }


def compute_pr_curve(
    sample_ids: list[str],
    ckpt_dir: Path,
    truth_map: dict[str, list[dict[str, Any]]],
    base_filter=None,
    mode: str = "exact",
) -> dict[str, Any]:
    """Compute exact global Precision-Recall curve & AUPRC by ranking all candidate calls by QUAL.

    In `atomized` mode, each truth MNV is credited at most once when all its constituent SNVs
    have been observed (at the minimum QUAL among its constituent SNVs), while individual
    constituent calls of a truth MNV are never penalized as FPs.
    """
    events: list[tuple[float, int, int]] = []  # (score, delta_tp, delta_fp)
    n_pos_total = 0
    n_candidates = 0

    for sid in sample_ids:
        p = ckpt_dir / f"{sid}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        truths = truth_map[sid]
        n_pos_total += len(truths)
        t_exact_set = {t["key"] for t in truths}
        all_t_atoms = set()
        for t in truths:
            all_t_atoms.update(t["atoms"])

        calls = d["calls"]
        if base_filter is not None:
            calls = [c for c in calls if base_filter(c)]

        best_by_k: dict[tuple[str, int, str, str], float] = {}
        best_atom_q: dict[tuple[str, int, str, str], float] = {}
        for c in calls:
            k = (c["chrom"], int(c["pos"]), c["ref"].upper(), c["alt"].upper())
            q = float(c["qual"])
            if k not in best_by_k or q > best_by_k[k]:
                best_by_k[k] = q
            for ak in atomize_variant_py(*k):
                if ak not in best_atom_q or q > best_atom_q[ak]:
                    best_atom_q[ak] = q

        n_candidates += len(best_by_k)
        if mode == "exact":
            for k, q in best_by_k.items():
                if k in t_exact_set:
                    events.append((q, 1, 0))
                else:
                    events.append((q, 0, 1))
        else:
            # Credit each truth once at max(exact_qual, min_constituent_qual)
            for t in truths:
                q_ex = best_by_k.get(t["key"])
                a_qs = [best_atom_q.get(ak) for ak in t["atoms"]]
                q_at = min(a_qs) if (a_qs and all(x is not None for x in a_qs)) else None
                best_q = max(x for x in (q_ex, q_at) if x is not None) if (q_ex is not None or q_at is not None) else None
                if best_q is not None:
                    events.append((best_q, 1, 0))
            # Add FPs: calls whose exact key is not truth AND whose atoms are not subset of all_t_atoms
            for k, q in best_by_k.items():
                if k in t_exact_set:
                    continue
                aks = atomize_variant_py(*k)
                if aks and all(ak in all_t_atoms for ak in aks):
                    continue
                events.append((q, 0, 1))

    if not events or n_pos_total == 0:
        return {"n_truth": n_pos_total, "auprc": 0.0, "max_recall": 0.0, "curve": []}

    events.sort(key=lambda x: -x[0])
    sc_arr = np.asarray([e[0] for e in events], dtype=float)
    tp_cum = np.cumsum([e[1] for e in events], dtype=int)
    fp_cum = np.cumsum([e[2] for e in events], dtype=int)

    tie_ends = np.r_[np.where(np.diff(sc_arr) != 0)[0], len(sc_arr) - 1]
    tp_u = tp_cum[tie_ends]
    fp_u = fp_cum[tie_ends]
    sc_u = sc_arr[tie_ends]

    recalls = tp_u / n_pos_total
    precisions = tp_u / np.maximum(1, tp_u + fp_u)

    rec_ext = np.r_[0.0, recalls]
    prec_ext = np.r_[1.0, precisions]
    auprc = float(np.sum((rec_ext[1:] - rec_ext[:-1]) * prec_ext[1:]))

    idxs = sorted(set(np.linspace(0, len(sc_u) - 1, min(60, len(sc_u)), dtype=int).tolist()))
    curve_pts = [
        {
            "qual_thr": round(float(sc_u[i]), 3),
            "tp": int(tp_u[i]),
            "fp": int(fp_u[i]),
            "recall": round(float(recalls[i]), 5),
            "precision": round(float(precisions[i]), 5),
        }
        for i in idxs
    ]
    return {
        "n_truth": int(n_pos_total),
        "n_candidates": int(n_candidates),
        "auprc": round(auprc, 5),
        "max_recall": round(float(recalls[-1]), 5),
        "curve": curve_pts,
    }


def calibrate_negative_controls(
    neg_tasks: list[dict],
    ckpt_dir: Path,
    base_filter,
    target_fpr_list: list[float] = [0.0, 0.05],
) -> dict[str, Any]:
    """Scan QUAL thresholds on negative controls across 3 independence scopes to lock specificity-matched OPs."""
    # Partition negative controls into the 3 independence scopes:
    # 1) All available runs (129 for 1148-sample callers; 75 for 608-sample callers)
    # 2) Unique templates (81 for 1148-sample callers: 75 non-grid + 6 grid p60_d180; 75 for 608-sample)
    # 3) Non-grid 120x independent templates (75: 8 PoN + 62 V3_Main + 5 RealPaired_Direct)
    avail_tasks = [t for t in neg_tasks if (ckpt_dir / f"{t['sample_id']}.json").exists()]
    non_grid_75 = [t for t in avail_tasks if not t["group"].startswith("StressGrid_")]
    grid_neg = [t for t in avail_tasks if t["group"].startswith("StressGrid_")]
    # One representative run per unique StressGrid template (highest depth 180x, p=0.60)
    grid_unique_rep = {}
    for t in grid_neg:
        bid = t.get("grid_base_id", t["sample_id"])
        if bid not in grid_unique_rep or (t["target_depth"], t["purity"]) > (grid_unique_rep[bid]["target_depth"], grid_unique_rep[bid]["purity"]):
            grid_unique_rep[bid] = t
    unique_templates = non_grid_75 + list(grid_unique_rep.values())

    # Collect all candidate FP quals per sample under base_filter
    fp_quals_by_sid: dict[str, list[float]] = {}
    for t in avail_tasks:
        sid = t["sample_id"]
        d = json.loads((ckpt_dir / f"{sid}.json").read_text())
        fp_quals_by_sid[sid] = [float(c["qual"]) for c in d["calls"] if base_filter(c)]

    def _scope_eval(scope_tasks: list[dict], q_thr: float) -> dict[str, Any]:
        tot_bp = sum(int(t["core_bp"]) for t in scope_tasks)
        k = sum(sum(1 for q in fp_quals_by_sid[t["sample_id"]] if q >= q_thr) for t in scope_tasks)
        return {"n_runs": len(scope_tasks), **poisson_bounds(k, tot_bp)}

    # Find minimum QUAL threshold achieving <= target_fpr on avail_tasks
    all_fp_quals = sorted([q for sid in fp_quals_by_sid for q in fp_quals_by_sid[sid]], reverse=True)
    tot_mb_all = sum(int(t["core_bp"]) for t in avail_tasks) / 1e6

    matched_ops = {}
    for tfpr in target_fpr_list:
        max_allowed_fp = int(math.floor(tfpr * tot_mb_all))
        if len(all_fp_quals) <= max_allowed_fp:
            q_thr = 0.0001
        else:
            # Smallest threshold strictly above the (max_allowed_fp)-th highest FP qual
            q_thr = round(all_fp_quals[max_allowed_fp] + 0.01, 4)
        key = f"target_fpr_{tfpr:.2f}"
        matched_ops[key] = {
            "calibrated_qual_thr": q_thr,
            "scope_all_runs": _scope_eval(avail_tasks, q_thr),
            "scope_unique_templates": _scope_eval(unique_templates, q_thr),
            "scope_non_grid_75": _scope_eval(non_grid_75, q_thr),
        }

    # Also report fixed QUAL thresholds (0.01, 10, 15, 20, 30, 50)
    fixed_sweep = {}
    for q_thr in (0.01, 10.0, 15.0, 20.0, 30.0, 50.0):
        fixed_sweep[f"qual_ge_{q_thr:g}"] = {
            "scope_all_runs": _scope_eval(avail_tasks, q_thr),
            "scope_unique_templates": _scope_eval(unique_templates, q_thr),
            "scope_non_grid_75": _scope_eval(non_grid_75, q_thr),
        }

    return {
        "n_avail_neg_runs": len(avail_tasks),
        "n_unique_templates": len(unique_templates),
        "n_non_grid_75": len(non_grid_75),
        "max_raw_fp_qual_on_neg": round(all_fp_quals[0], 4) if all_fp_quals else 0.0,
        "total_raw_fps_under_base_filter": len(all_fp_quals),
        "specificity_matched_ops": matched_ops,
        "fixed_qual_sweep": fixed_sweep,
    }


def evaluate_cohort_short_variants(
    cohort_tasks: list[dict],
    ckpt_dir: Path,
    truth_map: dict[str, list[dict[str, Any]]],
    p0_03_map: dict[tuple[str, str, int, str, str], dict[str, Any]],
    pred_filter,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate a caller + operating point on a cohort, returning full subclass/VAF/conditional metrics + event df."""
    all_rows = []
    tot_calls = 0
    tot_fp_exact = 0
    tot_fp_atom = 0
    vaf_diffs_ro = []
    wall_secs = []

    for t in cohort_tasks:
        sid = t["sample_id"]
        p = ckpt_dir / f"{sid}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        if "max_abs_vaf_dp_vs_ro_diff" in d:
            vaf_diffs_ro.append(float(d["max_abs_vaf_dp_vs_ro_diff"]))
        if "wall_seconds" in d:
            wall_secs.append(float(d["wall_seconds"]))
        sc = score_calls_sample(d["calls"], truth_map[sid], pred_filter)
        tot_calls += sc["n_calls"]
        tot_fp_exact += sc["fp_exact"]
        tot_fp_atom += sc["fp_atom"]
        for r in sc["rows"]:
            p3 = p0_03_map.get((sid, r["chrom"], r["raw_pos"], r["fine_class"]), {})
            all_rows.append({
                "sample_id": sid,
                "group": t["group"],
                "panel_id": t["panel_id"],
                "purity": float(t["purity"]),
                **r,
                "rs_ge2": p3.get("rs_ge2"),
                "fastq_alt_reads": p3.get("fastq_alt_reads"),
            })

    df = pd.DataFrame(all_rows)
    if df.empty:
        return {"n_truth": 0}, df

    df["VAF_bin"] = pd.cut(
        df["expected_vaf"], [-np.inf, 0.05, 0.10, 0.20, np.inf],
        right=False, labels=["<0.05", "0.05-0.10", "0.10-0.20", ">=0.20"],
    ).astype(str)

    def _agg(sub: pd.DataFrame) -> dict[str, Any]:
        n = len(sub)
        tp_ex = int(sub["exact"].sum())
        tp_at = int(sub["atomized"].sum())
        rs_sub = sub[sub["rs_ge2"] == True]  # noqa: E712
        cond_ex = wilson_ci(int(rs_sub["exact"].sum()), len(rs_sub)) if len(rs_sub) else None
        cond_at = wilson_ci(int(rs_sub["atomized"].sum()), len(rs_sub)) if len(rs_sub) else None
        det = sub[sub["obs_vaf"].notna()]
        vaf_r = round(float(pearsonr(det["expected_vaf"], det["obs_vaf"])[0]), 5) if len(det) >= 3 else None
        vaf_mae = round(float(np.mean(np.abs(det["expected_vaf"] - det["obs_vaf"]))), 5) if len(det) else None
        return {
            "exact": wilson_ci(tp_ex, n),
            "atomized": wilson_ci(tp_at, n),
            "cond_exact_given_rs_ge2": cond_ex,
            "cond_atomized_given_rs_ge2": cond_at,
            "vaf_pearson_r": vaf_r,
            "vaf_mae": vaf_mae,
        }

    overall = _agg(df)
    tp_ex_all = int(df["exact"].sum())
    tp_at_all = int(df["atomized"].sum())
    overall["precision_exact"] = round(tp_ex_all / max(1, tp_ex_all + tot_fp_exact), 5)
    overall["precision_atomized"] = round(tp_at_all / max(1, tp_at_all + tot_fp_atom), 5)
    overall["total_calls"] = int(tot_calls)
    overall["total_fp_exact"] = int(tot_fp_exact)
    overall["total_fp_atomized"] = int(tot_fp_atom)
    overall["vaf_ge10pct"] = _agg(df[df["expected_vaf"] >= 0.10])
    overall["mean_wall_seconds_per_sample"] = round(float(np.mean(wall_secs)), 2) if wall_secs else None
    if vaf_diffs_ro:
        overall["max_abs_vaf_dp_vs_ro_diff_cohort"] = round(max(vaf_diffs_ro), 6)

    by_class = {}
    for cls in ("SNV", "de_novo_SNV", "DEL_1_5bp", "DEL_gt5bp", "INS_1_5bp", "INS_gt5bp", "MNV"):
        sub = df[(df["fine_class"] == "SNV") & (df["is_de_novo"])] if cls == "de_novo_SNV" else df[df["fine_class"] == cls]
        by_class[cls] = _agg(sub)

    by_vaf = {vb: _agg(df[df["VAF_bin"] == vb]) for vb in ("<0.05", "0.05-0.10", "0.10-0.20", ">=0.20")}
    by_repeat = {
        "repeat_true": _agg(df[df["repeat_ctx"] == True]),  # noqa: E712
        "repeat_false": _agg(df[df["repeat_ctx"] == False]),  # noqa: E712
    }

    return {
        "overall": overall,
        "by_class": by_class,
        "by_vaf_bin": by_vaf,
        "by_repeat": by_repeat,
    }, df


def direct_standardize(df_v3: pd.DataFrame, df_real: pd.DataFrame, metric: str = "exact") -> dict[str, Any]:
    """Direct standardisation of V3_Main_120x onto RealPaired_Direct over fine_class x VAF_bin x repeat_ctx."""
    dims = ["fine_class", "VAF_bin", "repeat_ctx"]
    rates = df_v3.groupby(dims, observed=True)[metric].mean()
    target_tab = df_real.groupby(dims, observed=True)[metric].agg(["sum", "count"])
    joined = target_tab.join(rates.rename("source_rate"))
    present = joined["source_rate"].notna()
    n_tot = len(df_real)
    covered = int(joined.loc[present, "count"].sum())
    weighted = float((joined.loc[present, "count"] * joined.loc[present, "source_rate"]).sum())
    v3_raw = float(df_v3[metric].mean())
    real_raw = float(df_real[metric].mean())
    v3_std = weighted / covered if covered else None
    real_supp = float(joined.loc[present, "sum"].sum() / covered) if covered else None
    return {
        "metric": metric,
        "v3_raw_recall": round(v3_raw, 5),
        "real_raw_recall": round(real_raw, 5),
        "raw_gap_v3_minus_real": round(v3_raw - real_raw, 5),
        "target_support_n": covered,
        "target_total_n": n_tot,
        "target_support_share": round(covered / max(1, n_tot), 5),
        "v3_standardized_to_real": round(v3_std, 5) if v3_std is not None else None,
        "real_supported_recall": round(real_supp, 5) if real_supp is not None else None,
        "residual_gap_after_standardization": round(v3_std - real_supp, 5) if (v3_std is not None and real_supp is not None) else None,
    }


def evaluate_v3_lofreq_baseline(tasks: list[dict], p0_03_map: dict) -> dict[str, Any]:
    """Summarize frozen V3 LoFreq 2.1.5 baseline directly from data/v3_release/checkpoints/ (read-only)."""
    by_grp: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        if t["group"] == "RealPaired_V3Schema":
            continue
        p = V3_CKPT_DIR / f"{t['sample_id']}.json"
        d = json.loads(p.read_text())
        by_grp[t["group"]].append((t, d))

    out: dict[str, Any] = {}
    for op in ("OP_A", "OP_B"):
        out[op] = {}
        for grp in ("V3_Main_120x", "RealPaired_Direct"):
            rows = []
            tot_fp = 0
            for t, d in by_grp[grp]:
                tot_fp += int(d["lofreq"][op]["fp"])
                muts = t["mutations"]
                for r in d["lofreq"][op]["rows"]:
                    m = muts[r["truth_index"]]
                    p3 = p0_03_map.get((t["sample_id"], m["chrom"], int(m["pos"]), r["fine_class"]), {})
                    rows.append({**r, "sample_id": t["sample_id"], "rs_ge2": p3.get("rs_ge2")})
            df = pd.DataFrame(rows)
            tp_rec = int(df["recovered"].sum())
            tp_ex = int(df["exact"].sum())
            by_cls = {}
            for cls in ("SNV", "de_novo_SNV", "DEL_1_5bp", "DEL_gt5bp", "INS_1_5bp", "INS_gt5bp", "MNV"):
                sub = df[(df["fine_class"] == "SNV") & (df["is_de_novo"])] if cls == "de_novo_SNV" else df[df["fine_class"] == cls]
                rs_sub = sub[sub["rs_ge2"] == True]  # noqa: E712
                by_cls[cls] = {
                    "exact": wilson_ci(int(sub["exact"].sum()), len(sub)),
                    "constituent": wilson_ci(int(sub["recovered"].sum()), len(sub)),
                    "cond_exact_given_rs_ge2": wilson_ci(int(rs_sub["exact"].sum()), len(rs_sub)) if len(rs_sub) else None,
                    "cond_constit_given_rs_ge2": wilson_ci(int(rs_sub["recovered"].sum()), len(rs_sub)) if len(rs_sub) else None,
                }
            det = df[df["obs_vaf"].notna()]
            out[op][grp] = {
                "overall_exact": wilson_ci(tp_ex, len(df)),
                "overall_constituent": wilson_ci(tp_rec, len(df)),
                "precision": round(tp_rec / max(1, tp_rec + tot_fp), 5),
                "total_fp": tot_fp,
                "vaf_pearson_r": round(float(pearsonr(det["expected_vaf"], det["obs_vaf"])[0]), 5) if len(det) >= 3 else None,
                "vaf_mae": round(float(np.mean(np.abs(det["expected_vaf"] - det["obs_vaf"]))), 5) if len(det) else None,
                "by_class": by_cls,
            }
        # StressGrid 9 cells
        grid_cells = {}
        for pur in (0.10, 0.25, 0.60):
            for dep in (30, 80, 180):
                gk = f"StressGrid_p{pur:.2f}_d{dep}x"
                rows_g = [r for _, d in by_grp[gk] for r in d["lofreq"][op]["rows"]]
                fp_g = sum(int(d["lofreq"][op]["fp"]) for _, d in by_grp[gk])
                tp_g = sum(bool(r["recovered"]) for r in rows_g)
                tp_ex_g = sum(bool(r["exact"]) for r in rows_g)
                grid_cells[gk] = {
                    "exact": wilson_ci(tp_ex_g, len(rows_g)),
                    "constituent": wilson_ci(tp_g, len(rows_g)),
                    "fp": fp_g,
                    "precision": round(tp_g / max(1, tp_g + fp_g), 5),
                }
        out[op]["StressGrid"] = grid_cells
    return out


def analyze_exp_b_cnvkit(tasks: list[dict]) -> tuple[dict[str, Any], pd.DataFrame]:
    """Analyze Experiment B: 3-Arm CNVkit Causal Intervention across V3_Main_120x and RealPaired_Direct."""
    out: dict[str, Any] = {}
    tsv_rows = []
    cohorts = {
        "V3_Main_120x": [t for t in tasks if t["group"] == "V3_Main_120x"],
        "RealPaired_Direct": [t for t in tasks if t["group"] == "RealPaired_Direct"],
    }
    pon_tasks = [t for t in tasks if t["is_normal_pon"]]

    # Check 8 PoN normals false calls under nominal p=0.50 thresholds (for diagnostic completeness)
    pon_summary = {}
    for arm in ("b0", "b1", "b2"):
        n_chrx_del = n_auto_del = n_amp = 0
        for t in pon_tasks:
            d = json.loads((CKPT_MM2_CNV / f"{t['sample_id']}.json").read_text())
            for g, info in d["genes"].items():
                v = info.get(arm)
                if v is None:
                    continue
                if v <= -0.20:
                    if info["chrom"] == "chrX":
                        n_chrx_del += 1
                    else:
                        n_auto_del += 1
                if v >= 0.25:
                    n_amp += 1
        pon_summary[arm] = {"chrX_le_neg020": n_chrx_del, "auto_le_neg020": n_auto_del, "all_ge_pos025": n_amp}
    out["pon_8_normals_self_check"] = pon_summary

    for cname, ctasks in cohorts.items():
        out[cname] = {}
        # Track CRLF2 PAR1 chrY artifact explicitly
        crlf2_trap = {"n_diploid_crlf2": 0, "b1_with_chrY_amp_fp": 0, "b1_masked_chrY_amp_fp": 0, "b2_with_chrY_amp_fp": 0, "b2_masked_chrY_amp_fp": 0}
        for arm in ("b0", "b1", "b2"):
            events = []
            pairs = []
            for t in ctasks:
                d = json.loads((CKPT_MM2_CNV / f"{t['sample_id']}.json").read_text())
                pur = float(t["purity"])
                amp_thr = max(0.25, 0.5 * math.log2((pur * 6.0 + 2.0 * (1.0 - pur)) / 2.0))
                hom_thr = min(-0.20, 0.5 * math.log2(max(1e-3, (2.0 * (1.0 - pur)) / 2.0)))
                hem_thr = min(-0.12, 0.5 * math.log2((pur * 1.0 + 2.0 * (1.0 - pur)) / 2.0))

                truth_by_gene = {cm["gene"]: cm for cm in d["cna_truth"]}
                genes = d["genes"]

                if arm == "b1" and "CRLF2" in genes and "CRLF2" not in truth_by_gene:
                    crlf2_trap["n_diploid_crlf2"] += 1
                    ci = genes["CRLF2"]
                    if ci.get("b1_incl_chrY") is not None and ci["b1_incl_chrY"] >= amp_thr:
                        crlf2_trap["b1_with_chrY_amp_fp"] += 1
                    if ci.get("b1") is not None and ci["b1"] >= amp_thr:
                        crlf2_trap["b1_masked_chrY_amp_fp"] += 1
                    if ci.get("b2_incl_chrY") is not None and ci["b2_incl_chrY"] >= amp_thr:
                        crlf2_trap["b2_with_chrY_amp_fp"] += 1
                    if ci.get("b2") is not None and ci["b2"] >= amp_thr:
                        crlf2_trap["b2_masked_chrY_amp_fp"] += 1

                for cm in d["cna_truth"]:
                    g = cm["gene"]
                    gi = genes.get(g)
                    obs = gi.get(arm) if gi else None
                    cn_t = int(cm["cn_tumor"])
                    if obs is None:
                        det = False
                    elif cn_t == 6:
                        det = obs >= amp_thr
                    elif cn_t == 0:
                        det = obs <= hom_thr
                    else:
                        det = obs <= hem_thr
                    events.append({
                        "sample_id": t["sample_id"],
                        "gene": g,
                        "cna_class": cm["cna_class"],
                        "chrom": gi["chrom"] if gi else "MISSING",
                        "is_chrX": (gi["chrom"] == "chrX") if gi else False,
                        "exons": gi["n_bed_exons"] if gi else 0,
                        "purity": pur,
                        "expected_log2": float(cm["expected_log2"]),
                        "obs_log2": obs,
                        "detected": bool(det),
                    })

                for g, gi in genes.items():
                    obs = gi.get(arm)
                    t_cls = truth_by_gene[g]["cna_class"] if g in truth_by_gene else "DIPLOID"
                    pairs.append({
                        "gene": g,
                        "chrom": gi["chrom"],
                        "is_chrX": gi["chrom"] == "chrX",
                        "exons": gi["n_bed_exons"],
                        "purity": pur,
                        "truth": t_cls,
                        "amp_call": (obs is not None) and (obs >= amp_thr),
                        "del_call": (obs is not None) and (obs <= hom_thr),
                    })

            strata_defs = [
                ("overall", lambda r: True),
                ("autosome", lambda r: not r["is_chrX"]),
                ("chrX", lambda r: r["is_chrX"]),
                ("exons_lt3", lambda r: r["exons"] < 3),
                ("exons_ge3", lambda r: r["exons"] >= 3),
                ("purity_lt025", lambda r: r["purity"] < 0.25),
                ("purity_ge025", lambda r: r["purity"] >= 0.25),
                ("auto_exons_ge3_purity_ge025", lambda r: (not r["is_chrX"]) and r["exons"] >= 3 and r["purity"] >= 0.25),
            ]

            arm_res = {"recall": {}, "precision": {}}
            for cls in ("AMP_CN6", "HOMDEL_CN0", "HEMDEL_CN1_LOH"):
                cls_ev = [e for e in events if e["cna_class"] == cls]
                arm_res["recall"][cls] = {}
                for sname, sfn in strata_defs:
                    sub = [e for e in cls_ev if sfn(e)]
                    st = wilson_ci(sum(e["detected"] for e in sub), len(sub))
                    errs = [abs(e["obs_log2"] - e["expected_log2"]) for e in sub if e["obs_log2"] is not None]
                    st["log2_mae"] = round(float(np.mean(errs)), 5) if errs else None
                    arm_res["recall"][cls][sname] = st

            for cls, ckey, valid_t in (("AMP_CN6", "amp_call", {"AMP_CN6"}), ("HOMDEL_CN0", "del_call", {"HOMDEL_CN0", "HEMDEL_CN1_LOH"})):
                arm_res["precision"][cls] = {}
                for sname, sfn in strata_defs:
                    sub = [r for r in pairs if sfn(r)]
                    tp = sum(r[ckey] and r["truth"] == cls for r in sub)
                    fp = sum(r[ckey] and r["truth"] not in valid_t for r in sub)
                    dip_n = sum(r["truth"] == "DIPLOID" for r in sub)
                    dip_fp = sum(r[ckey] and r["truth"] == "DIPLOID" for r in sub)
                    ppv_st = wilson_ci(tp, tp + fp)
                    arm_res["precision"][cls][sname] = {
                        "TP": tp,
                        "FP": fp,
                        "PPV": ppv_st["rate"],
                        "PPV_ci95": ppv_st["ci95"],
                        "diploid_pairs": dip_n,
                        "diploid_FP": dip_fp,
                        "diploid_fpr": round(dip_fp / max(1, dip_n), 6),
                    }
                    rec_st = arm_res["recall"][cls][sname]
                    tsv_rows.append({
                        "cohort": cname,
                        "arm": arm,
                        "cna_class": cls,
                        "stratum": sname,
                        "truth_n": rec_st["n"],
                        "recall_tp": rec_st["tp"],
                        "recall": rec_st["rate"],
                        "log2_mae": rec_st["log2_mae"],
                        "ppv_tp": tp,
                        "ppv_fp": fp,
                        "ppv": ppv_st["rate"],
                        "diploid_pairs": dip_n,
                        "diploid_fp": dip_fp,
                    })

            out[cname][arm] = arm_res
        out[cname]["crlf2_par1_chrY_trap"] = crlf2_trap

    return out, pd.DataFrame(tsv_rows)


def analyze_delly_2x2(tasks: list[dict]) -> dict[str, Any]:
    """Build 2 aligners (minimap2 / BWA-MEM) x 2 Delly v2.8.2 sr modes (default / relaxed) fusion matrix."""
    out: dict[str, Any] = {}
    for aligner, cdir in (("minimap2", CKPT_MM2_DELLY), ("bwa_mem", CKPT_BWA_DELLY)):
        out[aligner] = {}
        for mode in ("delly_sr_default", "delly_sr_relaxed"):
            res_m = {}
            for grp in ("V3_Main_120x", "RealPaired_Direct"):
                sv_tasks = [t for t in tasks if t["group"] == grp and len(t["svs"]) > 0]
                tot_sv = 0
                det_pass = 0
                det_all = 0
                by_ct = defaultdict(lambda: [0, 0, 0])  # [pass, all, n]
                for t in sv_tasks:
                    p = cdir / f"{t['sample_id']}.json"
                    if not p.exists():
                        continue
                    md = json.loads(p.read_text())["modes"][mode]
                    for ev_p, ev_a in zip(md["pass_matched_strict_ct"], md["all_matched_strict_ct"]):
                        tot_sv += 1
                        ct = ev_p["conn_type"]
                        by_ct[ct][2] += 1
                        if ev_p["detected"]:
                            det_pass += 1
                            by_ct[ct][0] += 1
                        if ev_a["detected"]:
                            det_all += 1
                            by_ct[ct][1] += 1
                res_m[grp] = {
                    "PASS_strict_50bp": wilson_ci(det_pass, tot_sv),
                    "ALL_incl_LowQual_strict_50bp": wilson_ci(det_all, tot_sv),
                    "by_orientation": {
                        ct: {"pass": v[0], "all": v[1], "n": v[2], "pass_rate": round(v[0] / max(1, v[2]), 5)}
                        for ct, v in sorted(by_ct.items())
                    },
                }
            # PoN 8 normals FP check
            pon_tasks = [t for t in tasks if t["is_normal_pon"]]
            pon_pass_fp = 0
            pon_all_fp = 0
            pon_samples_with_pass = 0
            for t in pon_tasks:
                p = cdir / f"{t['sample_id']}.json"
                if not p.exists():
                    continue
                md = json.loads(p.read_text())["modes"][mode]
                pon_pass_fp += int(md["n_pass_calls"])
                pon_all_fp += int(md["n_total_calls"])
                if md["n_pass_calls"] > 0:
                    pon_samples_with_pass += 1
            res_m["Normal_PoN_8"] = {
                "n_normals": len(pon_tasks),
                "total_pass_fp_calls": pon_pass_fp,
                "total_all_fp_calls": pon_all_fp,
                "normals_with_ge1_pass_fp": pon_samples_with_pass,
                "one_sided95_upper_per_normal_if_0": round(1.0 - 0.05 ** (1.0 / len(pon_tasks)), 5) if pon_samples_with_pass == 0 else None,
            }
            out[aligner][mode] = res_m
    return out


def build_mnv_event_table(
    tasks: list[dict],
    truth_map: dict[str, list[dict[str, Any]]],
    p0_03_map: dict,
    fb_q_opa: float,
    fb_q_opb: float,
    vd_q_opa: float,
    vd_q_opb: float,
    bwa_fb_q_opa: float,
) -> pd.DataFrame:
    """Build complete event-level MNV comparison TSV across all 94 V3_Main + 18 RealPaired_Direct MNVs."""
    rows = []
    for grp in ("V3_Main_120x", "RealPaired_Direct"):
        gtasks = [t for t in tasks if t["group"] == grp]
        for t in gtasks:
            sid = t["sample_id"]
            mnv_truths = [tr for tr in truth_map[sid] if tr["fine_class"] == "MNV"]
            if not mnv_truths:
                continue
            v3_ck = json.loads((V3_CKPT_DIR / f"{sid}.json").read_text())
            lf_mm2_by_idx = {r["truth_index"]: r for r in v3_ck["lofreq"]["OP_A"]["rows"]}
            lf_mm2_b_by_idx = {r["truth_index"]: r for r in v3_ck["lofreq"]["OP_B"]["rows"]}

            def _load_sc(cdir: Path, pred):
                p = cdir / f"{sid}.json"
                if not p.exists():
                    return {}
                sc = score_calls_sample(json.loads(p.read_text())["calls"], mnv_truths, pred)
                return {r["truth_index"]: r for r in sc["rows"]}

            fb_mm2_a = _load_sc(CKPT_MM2_FB, lambda c: c["af"] >= 0.04 and c["qual"] >= fb_q_opa)
            fb_mm2_b = _load_sc(CKPT_MM2_FB, lambda c: c["af"] >= 0.02 and c["qual"] >= fb_q_opb)
            vd_mm2_a = _load_sc(CKPT_MM2_VD, lambda c: c["is_pass"] and c["af"] >= 0.04 and c["qual"] >= vd_q_opa)
            vd_mm2_b = _load_sc(CKPT_MM2_VD, lambda c: c["is_pass"] and c["af"] >= 0.02 and c["qual"] >= vd_q_opb)
            lf_bwa_a = _load_sc(CKPT_BWA_LF, lambda c: c["af"] >= 0.04 and c["qual"] >= 20.0)
            fb_bwa_a = _load_sc(CKPT_BWA_FB, lambda c: c["af"] >= 0.04 and c["qual"] >= bwa_fb_q_opa)

            for tr in mnv_truths:
                idx = tr["truth_index"]
                p3 = p0_03_map.get((sid, tr["chrom"], tr["raw_pos"], "MNV"), {})
                lfa = lf_mm2_by_idx.get(idx, {})
                lfb = lf_mm2_b_by_idx.get(idx, {})
                rows.append({
                    "cohort": grp,
                    "sample_id": sid,
                    "gene": tr["gene"],
                    "chrom": tr["chrom"],
                    "pos": tr["pos"],
                    "ref": tr["ref"],
                    "alt": tr["alt"],
                    "span_bp": max(len(tr["ref"]), len(tr["alt"])),
                    "expected_vaf": tr["expected_vaf"],
                    "fastq_alt_reads": p3.get("fastq_alt_reads"),
                    "layer3a_rs_ge2": p3.get("rs_ge2"),
                    "layer3b_bam_cis_verified": lfa.get("mnv_cis_verified"),
                    "mm2_lofreq_opA_exact": bool(lfa.get("exact", False)),
                    "mm2_lofreq_opA_constit": bool(lfa.get("recovered", False)),
                    "mm2_lofreq_opB_exact": bool(lfb.get("exact", False)),
                    "mm2_freebayes_opA_exact": bool(fb_mm2_a.get(idx, {}).get("exact", False)),
                    "mm2_freebayes_opA_atom": bool(fb_mm2_a.get(idx, {}).get("atomized", False)),
                    "mm2_freebayes_opB_exact": bool(fb_mm2_b.get(idx, {}).get("exact", False)),
                    "mm2_vardict_opA_exact": bool(vd_mm2_a.get(idx, {}).get("exact", False)),
                    "mm2_vardict_opA_atom": bool(vd_mm2_a.get(idx, {}).get("atomized", False)),
                    "mm2_vardict_opB_exact": bool(vd_mm2_b.get(idx, {}).get("exact", False)),
                    "bwa_lofreq_opA_exact": bool(lf_bwa_a.get(idx, {}).get("exact", False)),
                    "bwa_lofreq_opA_atom": bool(lf_bwa_a.get(idx, {}).get("atomized", False)),
                    "bwa_freebayes_opA_exact": bool(fb_bwa_a.get(idx, {}).get("exact", False)),
                    "bwa_freebayes_opA_atom": bool(fb_bwa_a.get(idx, {}).get("atomized", False)),
                })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_full_1248_tasks()
    truth_map = load_truth_normalized(tasks)
    p0_03_map = load_p0_03_fastq_support()

    v3_main_tasks = [t for t in tasks if t["group"] == "V3_Main_120x"]
    real_tasks = [t for t in tasks if t["group"] == "RealPaired_Direct"]
    neg_tasks_all = [t for t in tasks if t["group"] != "RealPaired_V3Schema" and len(t["mutations"]) == 0]
    assert len(neg_tasks_all) == 129, f"Expected 129 neg controls, got {len(neg_tasks_all)}"

    print("[Analyze] 1/4: Experiment A — Negative-control specificity calibration & multi-caller scoring...", flush=True)
    lf_v3_base = evaluate_v3_lofreq_baseline(tasks, p0_03_map)

    # Calibrate FreeBayes (minimap2, 129 neg controls) at AF>=4% (OP_A) and AF>=2% (OP_B)
    fb_cal_a = calibrate_negative_controls(neg_tasks_all, CKPT_MM2_FB, lambda c: c["af"] >= 0.04)
    fb_cal_b = calibrate_negative_controls(neg_tasks_all, CKPT_MM2_FB, lambda c: c["af"] >= 0.02)
    fb_q_opa = fb_cal_a["specificity_matched_ops"]["target_fpr_0.00"]["calibrated_qual_thr"]
    fb_q_opb = fb_cal_b["specificity_matched_ops"]["target_fpr_0.00"]["calibrated_qual_thr"]
    fb_q_005_b = fb_cal_b["specificity_matched_ops"]["target_fpr_0.05"]["calibrated_qual_thr"]

    # Calibrate VarDictJava (minimap2, 75 non-grid neg controls)
    vd_cal_a = calibrate_negative_controls(neg_tasks_all, CKPT_MM2_VD, lambda c: c["is_pass"] and c["af"] >= 0.04)
    vd_cal_b = calibrate_negative_controls(neg_tasks_all, CKPT_MM2_VD, lambda c: c["is_pass"] and c["af"] >= 0.02)
    vd_q_opa = vd_cal_a["specificity_matched_ops"]["target_fpr_0.00"]["calibrated_qual_thr"]
    vd_q_opb = vd_cal_b["specificity_matched_ops"]["target_fpr_0.00"]["calibrated_qual_thr"]

    print(f"  Calibrated 0.000 FP/Mb QUAL thresholds: FB_OP_A={fb_q_opa}, FB_OP_B={fb_q_opb} (0.05/Mb={fb_q_005_b}) | VD_PASS_OP_A={vd_q_opa}, VD_PASS_OP_B={vd_q_opb}", flush=True)

    # Evaluate FreeBayes & VarDictJava on V3_Main_120x and RealPaired_Direct across matched & fixed OPs
    fb_ops = {
        "ZeroFP_OP_A": lambda c: c["af"] >= 0.04 and c["qual"] >= fb_q_opa,
        "ZeroFP_OP_B": lambda c: c["af"] >= 0.02 and c["qual"] >= fb_q_opb,
        "FPR005_OP_B": lambda c: c["af"] >= 0.02 and c["qual"] >= fb_q_005_b,
        "Fixed_Q20_AF4": lambda c: c["af"] >= 0.04 and c["qual"] >= 20.0,
        "Fixed_Q15_AF2": lambda c: c["af"] >= 0.02 and c["qual"] >= 15.0,
    }
    vd_ops = {
        "PASS_OP_A": lambda c: c["is_pass"] and c["af"] >= 0.04,
        "PASS_OP_B": lambda c: c["is_pass"] and c["af"] >= 0.02,
        "ZeroFP_PASS_OP_A": lambda c: c["is_pass"] and c["af"] >= 0.04 and c["qual"] >= vd_q_opa,
        "ZeroFP_PASS_OP_B": lambda c: c["is_pass"] and c["af"] >= 0.02 and c["qual"] >= vd_q_opb,
    }

    fb_res = {}
    fb_std = {}
    for oname, pred in fb_ops.items():
        m_res, m_df = evaluate_cohort_short_variants(v3_main_tasks, CKPT_MM2_FB, truth_map, p0_03_map, pred)
        r_res, r_df = evaluate_cohort_short_variants(real_tasks, CKPT_MM2_FB, truth_map, p0_03_map, pred)
        fb_res[oname] = {"V3_Main_120x": m_res, "RealPaired_Direct": r_res}
        if oname in ("ZeroFP_OP_A", "ZeroFP_OP_B"):
            fb_std[oname] = {
                "exact": direct_standardize(m_df, r_df, "exact"),
                "atomized": direct_standardize(m_df, r_df, "atomized"),
            }

    vd_res = {}
    vd_std = {}
    for oname, pred in vd_ops.items():
        m_res, m_df = evaluate_cohort_short_variants(v3_main_tasks, CKPT_MM2_VD, truth_map, p0_03_map, pred)
        r_res, r_df = evaluate_cohort_short_variants(real_tasks, CKPT_MM2_VD, truth_map, p0_03_map, pred)
        vd_res[oname] = {"V3_Main_120x": m_res, "RealPaired_Direct": r_res}
        if oname in ("PASS_OP_A", "ZeroFP_PASS_OP_A", "ZeroFP_PASS_OP_B"):
            vd_std[oname] = {
                "exact": direct_standardize(m_df, r_df, "exact"),
                "atomized": direct_standardize(m_df, r_df, "atomized"),
            }

    # StressGrid 9-cell LoD for FreeBayes (ZeroFP_OP_A & ZeroFP_OP_B)
    fb_grid = {"ZeroFP_OP_A": {}, "ZeroFP_OP_B": {}}
    for oname, pred in (("ZeroFP_OP_A", fb_ops["ZeroFP_OP_A"]), ("ZeroFP_OP_B", fb_ops["ZeroFP_OP_B"])):
        for pur in (0.10, 0.25, 0.60):
            for dep in (30, 80, 180):
                gk = f"StressGrid_p{pur:.2f}_d{dep}x"
                gt = [t for t in tasks if t["group"] == gk]
                g_res, _ = evaluate_cohort_short_variants(gt, CKPT_MM2_FB, truth_map, p0_03_map, pred)
                fb_grid[oname][gk] = g_res["overall"]

    # PR curves & AUPRC
    print("[Analyze] 2/4: Computing full PR curves and AUPRC...", flush=True)
    v3_sids = [t["sample_id"] for t in v3_main_tasks]
    real_sids = [t["sample_id"] for t in real_tasks]
    pr_curves = {
        "mm2_freebayes_all": {
            "V3_Main_exact": compute_pr_curve(v3_sids, CKPT_MM2_FB, truth_map, None, "exact"),
            "V3_Main_atomized": compute_pr_curve(v3_sids, CKPT_MM2_FB, truth_map, None, "atomized"),
            "RealPaired_exact": compute_pr_curve(real_sids, CKPT_MM2_FB, truth_map, None, "exact"),
        },
        "mm2_vardict_pass": {
            "V3_Main_exact": compute_pr_curve(v3_sids, CKPT_MM2_VD, truth_map, lambda c: c["is_pass"], "exact"),
            "V3_Main_atomized": compute_pr_curve(v3_sids, CKPT_MM2_VD, truth_map, lambda c: c["is_pass"], "atomized"),
            "RealPaired_exact": compute_pr_curve(real_sids, CKPT_MM2_VD, truth_map, lambda c: c["is_pass"], "exact"),
        },
        "mm2_vardict_all": {
            "V3_Main_exact": compute_pr_curve(v3_sids, CKPT_MM2_VD, truth_map, None, "exact"),
            "RealPaired_exact": compute_pr_curve(real_sids, CKPT_MM2_VD, truth_map, None, "exact"),
        },
        "bwa_lofreq_all": {
            "V3_Main_exact": compute_pr_curve(v3_sids, CKPT_BWA_LF, truth_map, None, "exact"),
            "V3_Main_atomized": compute_pr_curve(v3_sids, CKPT_BWA_LF, truth_map, None, "atomized"),
            "RealPaired_exact": compute_pr_curve(real_sids, CKPT_BWA_LF, truth_map, None, "exact"),
        },
        "bwa_freebayes_all": {
            "V3_Main_exact": compute_pr_curve(v3_sids, CKPT_BWA_FB, truth_map, None, "exact"),
            "RealPaired_exact": compute_pr_curve(real_sids, CKPT_BWA_FB, truth_map, None, "exact"),
        },
    }
    (EVAL_DIR / "exp_a_pr_curves.json").write_text(json.dumps(pr_curves, indent=2) + "\n")

    exp_a_out = {
        "freebayes_max_complex_gap": FREEBAYES_MAX_COMPLEX_GAP,
        "lofreq_mm2_baseline": lf_v3_base,
        "freebayes_mm2_neg_calibration": {"AF_ge_4pct": fb_cal_a, "AF_ge_2pct": fb_cal_b},
        "vardict_mm2_neg_calibration": {"PASS_AF_ge_4pct": vd_cal_a, "PASS_AF_ge_2pct": vd_cal_b},
        "freebayes_mm2_results": fb_res,
        "freebayes_mm2_stress_grid": fb_grid,
        "freebayes_mm2_covariate_standardization": fb_std,
        "vardict_mm2_results": vd_res,
        "vardict_mm2_covariate_standardization": vd_std,
        "auprc_summary": {k: {sk: sv["auprc"] for sk, sv in v.items()} for k, v in pr_curves.items()},
    }
    (EVAL_DIR / "exp_a_short_variant_benchmark.json").write_text(json.dumps(exp_a_out, indent=2) + "\n")

    # Experiment B: CNVkit 3-arm
    print("[Analyze] 3/4: Experiment B — CNVkit 3-arm causal intervention...", flush=True)
    exp_b_out, exp_b_df = analyze_exp_b_cnvkit(tasks)
    (EVAL_DIR / "exp_b_cnvkit_causal_intervention.json").write_text(json.dumps(exp_b_out, indent=2) + "\n")
    exp_b_df.to_csv(EVAL_DIR / "exp_b_cnvkit_stratified_table.tsv", sep="\t", index=False)

    # Experiment C: BWA-MEM vs minimap2 + Delly 2x2
    print("[Analyze] 4/4: Experiment C — BWA-MEM short variants + 2x2 Delly matrix...", flush=True)
    bwa_lf_neg_a = calibrate_negative_controls(neg_tasks_all, CKPT_BWA_LF, lambda c: c["af"] >= 0.04)
    bwa_lf_neg_b = calibrate_negative_controls(neg_tasks_all, CKPT_BWA_LF, lambda c: c["af"] >= 0.02)
    bwa_fb_neg_a = calibrate_negative_controls(neg_tasks_all, CKPT_BWA_FB, lambda c: c["af"] >= 0.04)
    bwa_fb_neg_b = calibrate_negative_controls(neg_tasks_all, CKPT_BWA_FB, lambda c: c["af"] >= 0.02)
    bwa_fb_q_opa = bwa_fb_neg_a["specificity_matched_ops"]["target_fpr_0.00"]["calibrated_qual_thr"]
    bwa_fb_q_opb = bwa_fb_neg_b["specificity_matched_ops"]["target_fpr_0.00"]["calibrated_qual_thr"]

    # MNV event-level TSV (now using exact BWA-MEM FreeBayes calibrated threshold too!)
    mnv_df = build_mnv_event_table(tasks, truth_map, p0_03_map, fb_q_opa, fb_q_opb, vd_q_opa, vd_q_opb, bwa_fb_q_opa)
    mnv_df.to_csv(EVAL_DIR / "exp_a_mnv_event_level_comparison.tsv", sep="\t", index=False)

    bwa_short = {
        "bwa_lofreq_OP_A": {
            "V3_Main_120x": evaluate_cohort_short_variants(v3_main_tasks, CKPT_BWA_LF, truth_map, p0_03_map, lambda c: c["af"] >= 0.04 and c["qual"] >= 20.0)[0],
            "RealPaired_Direct": evaluate_cohort_short_variants(real_tasks, CKPT_BWA_LF, truth_map, p0_03_map, lambda c: c["af"] >= 0.04 and c["qual"] >= 20.0)[0],
        },
        "bwa_lofreq_OP_B": {
            "V3_Main_120x": evaluate_cohort_short_variants(v3_main_tasks, CKPT_BWA_LF, truth_map, p0_03_map, lambda c: c["af"] >= 0.02 and c["qual"] >= 15.0)[0],
            "RealPaired_Direct": evaluate_cohort_short_variants(real_tasks, CKPT_BWA_LF, truth_map, p0_03_map, lambda c: c["af"] >= 0.02 and c["qual"] >= 15.0)[0],
        },
        "bwa_freebayes_ZeroFP_OP_A": {
            "calibrated_qual_thr": bwa_fb_q_opa,
            "V3_Main_120x": evaluate_cohort_short_variants(v3_main_tasks, CKPT_BWA_FB, truth_map, p0_03_map, lambda c: c["af"] >= 0.04 and c["qual"] >= bwa_fb_q_opa)[0],
            "RealPaired_Direct": evaluate_cohort_short_variants(real_tasks, CKPT_BWA_FB, truth_map, p0_03_map, lambda c: c["af"] >= 0.04 and c["qual"] >= bwa_fb_q_opa)[0],
        },
        "bwa_freebayes_ZeroFP_OP_B": {
            "calibrated_qual_thr": bwa_fb_q_opb,
            "V3_Main_120x": evaluate_cohort_short_variants(v3_main_tasks, CKPT_BWA_FB, truth_map, p0_03_map, lambda c: c["af"] >= 0.02 and c["qual"] >= bwa_fb_q_opb)[0],
            "RealPaired_Direct": evaluate_cohort_short_variants(real_tasks, CKPT_BWA_FB, truth_map, p0_03_map, lambda c: c["af"] >= 0.02 and c["qual"] >= bwa_fb_q_opb)[0],
        },
    }
    delly_2x2 = analyze_delly_2x2(tasks)
    exp_c_out = {
        "bwa_lofreq_neg_calibration": {"AF_ge_4pct": bwa_lf_neg_a, "AF_ge_2pct": bwa_lf_neg_b},
        "bwa_freebayes_neg_calibration": {"AF_ge_4pct": bwa_fb_neg_a, "AF_ge_2pct": bwa_fb_neg_b},
        "bwa_short_variants": bwa_short,
        "delly_2x2_aligner_x_mode": delly_2x2,
    }
    (EVAL_DIR / "exp_c_aligner_and_delly_2x2.json").write_text(json.dumps(exp_c_out, indent=2) + "\n")

    print(f"[Analyze] All structured JSON/TSV outputs written to {EVAL_DIR} in {round(time.perf_counter() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
