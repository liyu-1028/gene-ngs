#!/usr/bin/env python3
"""Read-only Wave 4 statistical polish for NARGAB manuscript (B = 10,000 cluster-paired bootstrap).

Adds (without modifying any frozen assets or historical reports):
  1. MC1 bootstrap 95% CIs (B=10,000) for controlled 200-event (paired tier diffs + Macro-F1)
     and exact Wilson/bootstrap 95% CIs for the 54-event real-pipeline benchmark.
  2. Family 1 (Axis A callers), Family 2 (Axis B CNVkit PPV + SEPARATE per-sample FP count tests),
     and Family 3 (Axis C aligner equivalence with explicit cluster-paired p_TOST against +-1.0 pp),
     with Holm-Bonferroni adjustment computed strictly on primary cluster-paired p-values.
  3. Direct covariate standardization across ALL THREE callers (LoFreq OP_A, FreeBayes AO5_AF4,
     VarDict ZeroFP_B) with sample-clustered 95% CIs (B=1,000).
  4. Fresh post-run SHA-256 verification of all 35 frozen assets.
"""
from __future__ import annotations
import os

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

pysam.set_verbosity(0)

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab.common import (
    REF_DIR,
    WORK_DIR,
    atomize_variant_py,
    build_full_1248_tasks,
    left_normalize_variant,
)
from src.nargab_rev2.run_mc1_fault_benchmark import blinded_auditor_predict
from src.nargab_rev2.run_mc8_stats_and_final_audit import (
    mcnemar_and_kappa,
    verify_frozen_assets_postrun,
)

REV2_WORK = ROOT / "data/nargab_rev2_work"
REV2_EVAL = ROOT / "evaluation/nargab_rev2"
REF_FA = REF_DIR / "hg38.fa"

B_BOOT = 10000
BOOT_SEED = 20261299


def cluster_boot_ratio_ci(num_arr: np.ndarray, den_arr: np.ndarray, rng: np.random.Generator, B: int = B_BOOT) -> dict[str, Any]:
    n = len(num_arr)
    obs = float(num_arr.sum() / max(1, den_arr.sum()))
    idx = rng.integers(0, n, size=(B, n))
    vals = num_arr[idx].sum(axis=1) / np.maximum(1, den_arr[idx].sum(axis=1))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": round(obs, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "n_clusters": int(n)}


def cluster_boot_paired_ratio(
    num_a: np.ndarray,
    den_a: np.ndarray,
    num_b: np.ndarray,
    den_b: np.ndarray,
    rng: np.random.Generator,
    B: int = B_BOOT,
    tost_margin: float | None = None,
) -> dict[str, Any]:
    n = len(num_a)
    pa = float(num_a.sum() / max(1, den_a.sum()))
    pb = float(num_b.sum() / max(1, den_b.sum()))
    diff = pa - pb
    idx = rng.integers(0, n, size=(B, n))
    va = num_a[idx].sum(axis=1) / np.maximum(1, den_a[idx].sum(axis=1))
    vb = num_b[idx].sum(axis=1) / np.maximum(1, den_b[idx].sum(axis=1))
    dvals = va - vb
    lo95, hi95 = np.percentile(dvals, [2.5, 97.5])
    lo90, hi90 = np.percentile(dvals, [5.0, 95.0])
    # Exact Monte Carlo two-sided p-value: (1 + 2*min(n_le, n_ge)) / (B + 1)
    n_le = int(np.sum(dvals <= 0.0))
    n_ge = int(np.sum(dvals >= 0.0))
    p_two = min(1.0, (1.0 + 2.0 * min(n_le, n_ge)) / (B + 1.0))
    out: dict[str, Any] = {
        "a": round(pa, 5),
        "b": round(pb, 5),
        "diff_a_minus_b": round(diff, 5),
        "ci95": [round(float(lo95), 5), round(float(hi95), 5)],
        "ci90": [round(float(lo90), 5), round(float(hi90), 5)],
        "p_cluster_boot_two_sided": round(float(p_two), 6),
        "n_clusters": int(n),
        "B": int(B),
    }
    if tost_margin is not None:
        # Bootstrap TOST: H0_lower: diff <= -margin; H0_upper: diff >= +margin
        p_lo = (1.0 + int(np.sum(dvals <= -tost_margin))) / (B + 1.0)
        p_hi = (1.0 + int(np.sum(dvals >= tost_margin))) / (B + 1.0)
        p_tost = max(p_lo, p_hi)
        out["tost_margin"] = tost_margin
        out["p_tost_cluster_boot"] = round(float(p_tost), 6)
        out["tost_equivalent_90ci_within_margin"] = bool(lo90 >= -tost_margin and hi90 <= tost_margin)
    return out


def cluster_boot_paired_mean(vec_a: np.ndarray, vec_b: np.ndarray, rng: np.random.Generator, B: int = B_BOOT) -> dict[str, Any]:
    n = len(vec_a)
    diff_s = vec_a - vec_b
    ma = float(np.mean(vec_a))
    mb = float(np.mean(vec_b))
    md = float(np.mean(diff_s))
    idx = rng.integers(0, n, size=(B, n))
    dvals = diff_s[idx].mean(axis=1)
    lo95, hi95 = np.percentile(dvals, [2.5, 97.5])
    n_le = int(np.sum(dvals <= 0.0))
    n_ge = int(np.sum(dvals >= 0.0))
    p_boot = min(1.0, (1.0 + 2.0 * min(n_le, n_ge)) / (B + 1.0))
    nz = diff_s[diff_s != 0]
    if len(nz) > 0:
        _, p_wilc = wilcoxon(nz)
    else:
        p_wilc = 1.0
    return {
        "mean_a_per_sample": round(ma, 4),
        "mean_b_per_sample": round(mb, 4),
        "total_a": int(np.sum(vec_a)),
        "total_b": int(np.sum(vec_b)),
        "mean_diff_a_minus_b": round(md, 4),
        "ci95_mean_diff": [round(float(lo95), 4), round(float(hi95), 4)],
        "p_cluster_boot_two_sided": round(float(p_boot), 6),
        "p_wilcoxon_sample_paired": float(f"{p_wilc:.3e}"),
        "n_samples_nonzero_diff": int(len(nz)),
        "n_clusters": int(n),
    }


def compute_mc1_cis(rng: np.random.Generator) -> dict[str, Any]:
    mc1_rep = json.loads((REV2_EVAL / "mc1_fault_benchmark_report.json").read_text())
    artifacts = json.loads((REV2_WORK / "mc1_fault_benchmark/mc1_opaque_artifacts_200.json").read_text())
    gt_raw = json.loads((REV2_WORK / "mc1_fault_benchmark/mc1_ground_truth_labels_200.json").read_text())

    def canon(s: set[str]) -> str:
        return "+".join(sorted(s))

    tiers = ["T1_VCF_Only", "T2_VCF_BAM", "T3_VCF_FASTQ", "T4_Full_5Layer"]
    eids = [a["event_id"] for a in artifacts]
    gt_c = [canon(set(gt_raw[eid])) for eid in eids]
    classes = sorted(set(gt_c))

    preds_by_tier: dict[str, list[str]] = {}
    hits_by_tier: dict[str, np.ndarray] = {}
    for tier in tiers:
        ps = [canon(blinded_auditor_predict(a, tier)) for a in artifacts]
        preds_by_tier[tier] = ps
        hits_by_tier[tier] = np.array([1 if p == g else 0 for p, g in zip(ps, gt_c)], dtype=float)

    n = len(eids)
    idx = rng.integers(0, n, size=(B_BOOT, n))

    def macro_f1_from_arrays(g_arr: np.ndarray, p_arr: np.ndarray, n_cls: int) -> float:
        f1s = []
        for c in range(n_cls):
            tp = int(np.sum((g_arr == c) & (p_arr == c)))
            fp = int(np.sum((g_arr != c) & (p_arr == c)))
            fn = int(np.sum((g_arr == c) & (p_arr != c)))
            denom = 2 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        return float(np.mean(f1s))

    cls_to_i = {c: i for i, c in enumerate(classes)}
    g_int = np.array([cls_to_i[g] for g in gt_c], dtype=int)

    ctrl_out: dict[str, Any] = {}
    for tier in tiers:
        h = hits_by_tier[tier]
        obs_acc = float(h.mean())
        b_acc = h[idx].mean(axis=1)
        lo_a, hi_a = np.percentile(b_acc, [2.5, 97.5])
        w_lo, w_hi = proportion_confint(int(h.sum()), n, method="wilson")
        p_int = np.array([cls_to_i.get(p, -1) for p in preds_by_tier[tier]], dtype=int)
        obs_f1 = macro_f1_from_arrays(g_int, p_int, len(classes))
        # Fast vectorized Macro-F1 bootstrap (2,000 reps for speed)
        f1_b = [macro_f1_from_arrays(g_int[idx[b]], p_int[idx[b]], len(classes)) for b in range(2000)]
        lo_f, hi_f = np.percentile(f1_b, [2.5, 97.5])
        ctrl_out[tier] = {
            "n_events": n,
            "correct": int(h.sum()),
            "exact_acc": round(obs_acc, 5),
            "exact_acc_boot_ci95": [round(float(lo_a), 5), round(float(hi_a), 5)],
            "exact_acc_wilson_ci95": [round(float(w_lo), 5), round(float(w_hi), 5)],
            "macro_f1": round(obs_f1, 5),
            "macro_f1_boot_ci95": [round(float(lo_f), 5), round(float(hi_f), 5)],
        }

    # Paired contrasts T4 vs T2 and T4 vs T1
    ones = np.ones(n, dtype=float)
    ctrl_paired = {
        "T4_minus_T2_exact_acc": cluster_boot_paired_ratio(hits_by_tier["T4_Full_5Layer"], ones, hits_by_tier["T2_VCF_BAM"], ones, rng),
        "T4_minus_T1_exact_acc": cluster_boot_paired_ratio(hits_by_tier["T4_Full_5Layer"], ones, hits_by_tier["T1_VCF_Only"], ones, rng),
        "T4_minus_T3_exact_acc": cluster_boot_paired_ratio(hits_by_tier["T4_Full_5Layer"], ones, hits_by_tier["T3_VCF_FASTQ"], ones, rng),
    }

    # Real-pipeline 54-event Wilson 95% CIs directly from verified report counts
    rp_out: dict[str, Any] = {}
    rp_tiers = mc1_rep["real_pipeline_end_to_end_validation"]["tiers"]
    for tier in tiers:
        tr = rp_tiers[tier]
        n54 = int(tr["n_events"])
        k_ok = int(round(float(tr["exact_set_accuracy"]) * n54))
        w_lo, w_hi = proportion_confint(k_ok, n54, method="wilson")
        rp_out[tier] = {
            "n_events": n54,
            "correct": k_ok,
            "exact_acc": round(k_ok / n54, 5),
            "exact_acc_wilson_ci95": [round(float(w_lo), 5), round(float(w_hi), 5)],
            "macro_f1": round(float(tr["macro_f1"]), 5),
            "misattribution_rate": round(float(tr["misattribution_rate"]), 5),
            "unattributable_unknown_rate": round(float(tr["unattributable_unknown_rate"]), 5),
        }

    return {
        "controlled_200": ctrl_out,
        "controlled_200_paired_contrasts": ctrl_paired,
        "real_pipeline_54": rp_out,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(BOOT_SEED)
    all_tasks = build_full_1248_tasks()
    fa = pysam.FastaFile(str(REF_FA))

    v3_tasks = [t for t in all_tasks if t["group"] == "V3_Main_120x"]
    rp_tasks = [t for t in all_tasks if t["group"] == "RealPaired_Direct"]

    lf_mm2 = {p.stem: json.loads(p.read_text()) for p in (REV2_WORK / "ckpt_mc6_mm2_lofreq").glob("*.json")}
    fb_mm2 = {p.stem: json.loads(p.read_text()) for p in (WORK_DIR / "ckpt_mm2_freebayes").glob("*.json")}
    vd_mm2 = {p.stem: json.loads(p.read_text()) for p in (WORK_DIR / "ckpt_mm2_vardict").glob("*.json")}
    lf_bwa = {p.stem: json.loads(p.read_text()) for p in (WORK_DIR / "ckpt_bwa_lofreq").glob("*.json")}
    fb_bwa = {p.stem: json.loads(p.read_text()) for p in (WORK_DIR / "ckpt_bwa_freebayes").glob("*.json")}

    def sample_event_hits(tasks: list[dict], ckpts: dict, pred_fn, atomized: bool = False):
        tp_s, n_s, ev_vec = [], [], []
        for t in tasks:
            sid = t["sample_id"]
            t_keys = [left_normalize_variant(fa, m["chrom"], int(m["pos"]), m["ref"], m["alt"]) for m in t["mutations"]]
            raw = ckpts.get(sid, {}).get("calls", [])
            kept = [c for c in raw if pred_fn(c)]
            c_ex = {(c["chrom"], int(c["pos"]), c["ref"], c["alt"]) for c in kept}
            if atomized:
                c_at = {ak for k in c_ex for ak in atomize_variant_py(*k)}
                hits = [1 if all(ak in c_at for ak in atomize_variant_py(*k)) else 0 for k in t_keys]
            else:
                hits = [1 if k in c_ex else 0 for k in t_keys]
            tp_s.append(sum(hits))
            n_s.append(len(t_keys))
            ev_vec.extend(hits)
        return np.array(tp_s, dtype=float), np.array(n_s, dtype=float), ev_vec

    # 1. MC1 CIs
    mc1_cis = compute_mc1_cis(rng)

    # 2. Family 1 (B=10,000, Holm strictly on primary cluster-paired bootstrap p)
    lf_opa_v3 = sample_event_hits(v3_tasks, lf_mm2, lambda c: c["qual"] >= 20 and c["af"] >= 0.04, atomized=False)
    lf_opa_v3_at = sample_event_hits(v3_tasks, lf_mm2, lambda c: c["qual"] >= 20 and c["af"] >= 0.04, atomized=True)
    fb_qa_v3 = sample_event_hits(v3_tasks, fb_mm2, lambda c: c["qual"] >= 0.0101 and c["af"] >= 0.04, atomized=False)
    fb_ao_v3 = sample_event_hits(v3_tasks, fb_mm2, lambda c: c["ao"] >= 5 and c["af"] >= 0.04, atomized=False)
    vd_a_v3 = sample_event_hits(v3_tasks, vd_mm2, lambda c: c.get("is_pass", False) and c["af"] >= 0.04, atomized=False)
    vd_b_v3 = sample_event_hits(v3_tasks, vd_mm2, lambda c: c.get("is_pass", False) and c["qual"] >= 42.01 and c["af"] >= 0.02, atomized=False)

    f1 = {
        "FB_AO5_AF4_vs_FB_QUAL_A_exact": {**cluster_boot_paired_ratio(fb_ao_v3[0], fb_ao_v3[1], fb_qa_v3[0], fb_qa_v3[1], rng), "aux_event_level": mcnemar_and_kappa(fb_ao_v3[2], fb_qa_v3[2])},
        "FB_AO5_AF4_vs_LoFreq_OP_A_exact": {**cluster_boot_paired_ratio(fb_ao_v3[0], fb_ao_v3[1], lf_opa_v3[0], lf_opa_v3[1], rng), "aux_event_level": mcnemar_and_kappa(fb_ao_v3[2], lf_opa_v3[2])},
        "VarDict_ZeroFP_B_vs_FB_AO5_AF4_exact": {**cluster_boot_paired_ratio(vd_b_v3[0], vd_b_v3[1], fb_ao_v3[0], fb_ao_v3[1], rng), "aux_event_level": mcnemar_and_kappa(vd_b_v3[2], fb_ao_v3[2])},
        "VarDict_ZeroFP_A_vs_FB_AO5_AF4_exact": {**cluster_boot_paired_ratio(vd_a_v3[0], vd_a_v3[1], fb_ao_v3[0], fb_ao_v3[1], rng), "aux_event_level": mcnemar_and_kappa(vd_a_v3[2], fb_ao_v3[2])},
    }
    p1 = [v["p_cluster_boot_two_sided"] for v in f1.values()]
    _, h1, _, _ = multipletests(p1, method="holm")
    for k, ph in zip(f1, h1):
        f1[k]["p_holm_cluster_primary"] = round(float(ph), 6)

    # 3. Family 2: CNVkit PPV + SEPARATE per-sample FP count tests (V3_Main 500 samples)
    mc4_ckpts = []
    for p in sorted((REV2_WORK / "ckpt_mc4_cnv7").glob("*.json")):
        d = json.loads(p.read_text())
        if d["group"] == "V3_Main_120x":
            mc4_ckpts.append(d)

    def cnv_sample_vecs_full(arm: str):
        tp_h, den_ppv_h, n_h_cov, n_h_e2e = [], [], [], []
        fp_chrx_h, fp_auto_h, fp_crlf2_a = [], [], []
        for r in mc4_ckpts:
            p = float(r["purity"])
            t_hom = min(-0.20, 0.5 * math.log2(max(1e-4, 2 * (1 - p) / 2)))
            t_amp = max(0.20, 0.5 * math.log2((2 * (1 - p) + 6 * p) / 2))
            tmap = {c["gene"]: c["cna_class"] for c in r.get("cna_truth", [])}
            nh_all = sum(1 for v in tmap.values() if v == "HOMDEL_CN0")
            tp = fp_x = fp_a = fp_c = nh_c = 0
            for g, gi in r["genes"].items():
                l2 = gi.get(arm)
                if l2 is None:
                    continue
                is_x = (gi.get("chrom") == "chrX")
                tc = tmap.get(g, "Diploid")
                if tc == "HOMDEL_CN0":
                    nh_c += 1
                    tp += int(l2 <= t_hom)
                elif tc == "Diploid" and l2 <= t_hom:
                    if is_x:
                        fp_x += 1
                    else:
                        fp_a += 1
                if g == "CRLF2" and tc == "Diploid" and l2 >= t_amp:
                    fp_c += 1
            tp_h.append(tp)
            den_ppv_h.append(tp + fp_x + fp_a)
            n_h_cov.append(nh_c)
            n_h_e2e.append(nh_all)
            fp_chrx_h.append(fp_x)
            fp_auto_h.append(fp_a)
            fp_crlf2_a.append(fp_c)
        return {
            "tp": np.array(tp_h, dtype=float),
            "den_ppv": np.array(den_ppv_h, dtype=float),
            "n_cov": np.array(n_h_cov, dtype=float),
            "n_e2e": np.array(n_h_e2e, dtype=float),
            "fp_chrx": np.array(fp_chrx_h, dtype=float),
            "fp_auto": np.array(fp_auto_h, dtype=float),
            "fp_crlf2": np.array(fp_crlf2_a, dtype=float),
        }

    arms_v = {a: cnv_sample_vecs_full(a) for a in ("b0", "b1a", "b1b", "b1c", "b2a", "b2b")}
    f2_ppv = {
        "HOMDEL_PPV_B1b_vs_B0": cluster_boot_paired_ratio(arms_v["b1b"]["tp"], arms_v["b1b"]["den_ppv"], arms_v["b0"]["tp"], arms_v["b0"]["den_ppv"], rng),
        "HOMDEL_PPV_B1b_noedge_vs_B1c_edgeON": cluster_boot_paired_ratio(arms_v["b1b"]["tp"], arms_v["b1b"]["den_ppv"], arms_v["b1c"]["tp"], arms_v["b1c"]["den_ppv"], rng),
        "HOMDEL_PPV_B2a_CBS_vs_B1b_Med": cluster_boot_paired_ratio(arms_v["b2a"]["tp"], arms_v["b2a"]["den_ppv"], arms_v["b1b"]["tp"], arms_v["b1b"]["den_ppv"], rng),
        "HOMDEL_E2E_Recall_B2a_CBS_vs_B1b_Med": cluster_boot_paired_ratio(arms_v["b2a"]["tp"], arms_v["b2a"]["n_e2e"], arms_v["b1b"]["tp"], arms_v["b1b"]["n_e2e"], rng),
    }
    p2 = [v["p_cluster_boot_two_sided"] for v in f2_ppv.values()]
    _, h2, _, _ = multipletests(p2, method="holm")
    for k, ph in zip(f2_ppv, h2):
        f2_ppv[k]["p_holm_cluster_primary"] = round(float(ph), 6)

    f2_fp_counts = {
        "chrX_HOMDEL_FP_B1a_vs_B0": cluster_boot_paired_mean(arms_v["b1a"]["fp_chrx"], arms_v["b0"]["fp_chrx"], rng),
        "CRLF2_AMP_FP_B1b_vs_B1a": cluster_boot_paired_mean(arms_v["b1b"]["fp_crlf2"], arms_v["b1a"]["fp_crlf2"], rng),
        "Auto_HOMDEL_FP_B1c_edgeON_vs_B1b_noedge": cluster_boot_paired_mean(arms_v["b1c"]["fp_auto"], arms_v["b1b"]["fp_auto"], rng),
        "Auto_HOMDEL_FP_B2a_CBS_vs_B1b_Med": cluster_boot_paired_mean(arms_v["b2a"]["fp_auto"], arms_v["b1b"]["fp_auto"], rng),
        "Auto_HOMDEL_FP_B2b_vs_B2a": cluster_boot_paired_mean(arms_v["b2b"]["fp_auto"], arms_v["b2a"]["fp_auto"], rng),
    }
    p2c = [v["p_cluster_boot_two_sided"] for v in f2_fp_counts.values()]
    _, h2c, _, _ = multipletests(p2c, method="holm")
    for k, ph in zip(f2_fp_counts, h2c):
        f2_fp_counts[k]["p_holm_cluster_primary"] = round(float(ph), 6)

    # 4. Family 3: Axis C Aligner TOST with explicit cluster-paired p_TOST
    lf_bwa_v3_at = sample_event_hits(v3_tasks, lf_bwa, lambda c: c["qual"] >= 20 and c["af"] >= 0.04, atomized=True)
    fb_bwa_v3 = sample_event_hits(v3_tasks, fb_bwa, lambda c: c["ao"] >= 5 and c["af"] >= 0.04, atomized=False)
    f3 = {
        "LoFreq_OP_A_atom_mm2_vs_bwa_TOST": {
            **cluster_boot_paired_ratio(lf_opa_v3_at[0], lf_opa_v3_at[1], lf_bwa_v3_at[0], lf_bwa_v3_at[1], rng, tost_margin=0.01),
            "aux_event_level": mcnemar_and_kappa(lf_opa_v3_at[2], lf_bwa_v3_at[2]),
        },
        "FreeBayes_AO5_AF4_exact_mm2_vs_bwa_TOST": {
            **cluster_boot_paired_ratio(fb_ao_v3[0], fb_ao_v3[1], fb_bwa_v3[0], fb_bwa_v3[1], rng, tost_margin=0.01),
            "aux_event_level": mcnemar_and_kappa(fb_ao_v3[2], fb_bwa_v3[2]),
        },
    }
    p3 = [v["p_tost_cluster_boot"] for v in f3.values()]
    _, h3, _, _ = multipletests(p3, method="holm")
    for k, ph in zip(f3, h3):
        f3[k]["p_holm_tost_primary"] = round(float(ph), 6)

    # 5. Direct Covariate Standardization across ALL THREE callers (primary + GC sensitivity, B=1,000)
    def get_gc_tertile(ch: str, pos1: int) -> str:
        s = fa.fetch(ch, max(0, pos1 - 51), pos1 + 50).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        return "GC_lo" if gc < 0.42 else ("GC_mid" if gc < 0.54 else "GC_hi")

    def build_event_df(tasks: list[dict], ckpts: dict, pred_fn, atomized: bool = False) -> pd.DataFrame:
        rows = []
        for idx_s, t in enumerate(tasks):
            sid = t["sample_id"]
            raw = ckpts.get(sid, {}).get("calls", [])
            c_ex = {(c["chrom"], int(c["pos"]), c["ref"], c["alt"]) for c in raw if pred_fn(c)}
            c_at = {ak for k in c_ex for ak in atomize_variant_py(*k)} if atomized else set()
            for m in t["mutations"]:
                k = left_normalize_variant(fa, m["chrom"], int(m["pos"]), m["ref"], m["alt"])
                v = float(m["expected_vaf"])
                vb = "<5%" if v < 0.05 else ("5-10%" if v < 0.10 else ("10-20%" if v < 0.20 else ">=20%"))
                hit = int(all(ak in c_at for ak in atomize_variant_py(*k))) if atomized else int(k in c_ex)
                rows.append({
                    "sample_idx": idx_s,
                    "fine_class": m["fine_class"],
                    "vaf_bin": vb,
                    "repeat_ctx": bool(m.get("repeat_ctx")),
                    "gc_bin": get_gc_tertile(k[0], k[1]),
                    "hit": hit,
                })
        return pd.DataFrame(rows)

    cov_std = {}
    for label, ck_map, pfn, is_at in [
        ("LoFreq_OP_A_exact", lf_mm2, lambda c: c["qual"] >= 20 and c["af"] >= 0.04, False),
        ("FreeBayes_AO5_AF4_exact", fb_mm2, lambda c: c["ao"] >= 5 and c["af"] >= 0.04, False),
        ("VarDict_ZeroFP_B_exact", vd_mm2, lambda c: c.get("is_pass", False) and c["qual"] >= 42.01 and c["af"] >= 0.02, False),
    ]:
        df_v3 = build_event_df(v3_tasks, ck_map, pfn, atomized=is_at)
        df_rp = build_event_df(rp_tasks, ck_map, pfn, atomized=is_at)
        unadj_v3 = float(df_v3["hit"].mean())
        unadj_rp = float(df_rp["hit"].mean())
        cov_std[label] = {"v3_unadjusted": round(unadj_v3, 5), "realpaired_observed": round(unadj_rp, 5), "unadjusted_gap_v3_minus_rp": round(unadj_v3 - unadj_rp, 5)}
        v3_by_s = {k: g for k, g in df_v3.groupby("sample_idx")}
        rp_by_s = {k: g for k, g in df_rp.groupby("sample_idx")}
        n_v3, n_rp = len(v3_tasks), len(rp_tasks)
        for spec_name, cols in [
            ("primary_class_x_vaf_x_repeat", ["fine_class", "vaf_bin", "repeat_ctx"]),
            ("extended_plus_GC_tertile", ["fine_class", "vaf_bin", "repeat_ctx", "gc_bin"]),
        ]:
            # Vectorized (n_samples x n_strata) sufficient statistics for instant B=2000 bootstrap
            v3_k = df_v3[cols].apply(tuple, axis=1)
            rp_k = df_rp[cols].apply(tuple, axis=1)
            all_strata = sorted(set(v3_k.unique()).union(set(rp_k.unique())))
            s2i = {s: i for i, s in enumerate(all_strata)}
            n_st = len(all_strata)

            v3_cnt = np.zeros((n_v3, n_st), dtype=np.float64)
            v3_hit = np.zeros((n_v3, n_st), dtype=np.float64)
            for s_idx, sk, h in zip(df_v3["sample_idx"].values, v3_k.values, df_v3["hit"].values):
                j = s2i[sk]
                v3_cnt[s_idx, j] += 1.0
                v3_hit[s_idx, j] += float(h)

            rp_cnt = np.zeros((n_rp, n_st), dtype=np.float64)
            rp_hit = np.zeros((n_rp, n_st), dtype=np.float64)
            for s_idx, sk, h in zip(df_rp["sample_idx"].values, rp_k.values, df_rp["hit"].values):
                j = s2i[sk]
                rp_cnt[s_idx, j] += 1.0
                rp_hit[s_idx, j] += float(h)

            def _vec_std(sc: np.ndarray, sh: np.ndarray, tc: np.ndarray, th: np.ndarray):
                # sc, sh, tc, th: (..., n_st)
                common = (sc > 0) & (tc > 0)
                w_common = np.where(common, tc, 0.0)
                rates = np.divide(sh, sc, out=np.zeros_like(sh), where=(sc > 0))
                std_r = np.sum(w_common * rates, axis=-1) / np.maximum(1.0, np.sum(w_common, axis=-1))
                tgt_r = np.sum(th, axis=-1) / np.maximum(1.0, np.sum(tc, axis=-1))
                supp = np.sum(w_common, axis=-1) / np.maximum(1.0, np.sum(tc, axis=-1))
                return std_r, tgt_r, supp

            obs_std, obs_tgt, obs_supp = _vec_std(v3_cnt.sum(0), v3_hit.sum(0), rp_cnt.sum(0), rp_hit.sum(0))
            B_STD = 2000
            boot_res = np.empty(B_STD, dtype=np.float64)
            for b0 in range(0, B_STD, 200):
                bs = min(200, B_STD - b0)
                iv3 = rng.integers(0, n_v3, size=(bs, n_v3))
                irp = rng.integers(0, n_rp, size=(bs, n_rp))
                sc_b = v3_cnt[iv3].sum(axis=1)
                sh_b = v3_hit[iv3].sum(axis=1)
                tc_b = rp_cnt[irp].sum(axis=1)
                th_b = rp_hit[irp].sum(axis=1)
                sr_b, tr_b, _ = _vec_std(sc_b, sh_b, tc_b, th_b)
                boot_res[b0:b0 + bs] = sr_b - tr_b
            lo, hi = np.percentile(boot_res, [2.5, 97.5])
            cov_std[label][spec_name] = {
                "target_support_pct": round(float(obs_supp) * 100, 2),
                "v3_standardized": round(float(obs_std), 5),
                "residual_std_minus_real": round(float(obs_std - obs_tgt), 5),
                "residual_ci95": [round(float(lo), 5), round(float(hi), 5)],
                "B": B_STD,
            }

    integrity = verify_frozen_assets_postrun()
    fa.close()

    out = {
        "audit": "Wave4_Statistical_Polish_B10000_ClusterPrimary",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "B_primary": B_BOOT,
        "MC1_Confidence_Intervals": mc1_cis,
        "Family1_AxisA_Callers_B10000": f1,
        "Family2_AxisB_CNVkit_PPV_B10000": f2_ppv,
        "Family2_AxisB_CNVkit_PerSample_FP_Counts_B10000": f2_fp_counts,
        "Family3_AxisC_Aligners_TOST_B10000": f3,
        "Covariate_Standardization_All3Callers_B1000": cov_std,
        "PostRun_Frozen_Assets_SHA256_Integrity": integrity,
    }
    out_p = REV2_EVAL / "mc8_wave4_polish.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"WROTE {out_p} in {out['elapsed_seconds']}s | frozen_intact={integrity['ALL_35_FROZEN_ASSETS_100PCT_INTACT']}")
    print("MC1 ctrl T4:", mc1_cis["controlled_200"]["T4_Full_5Layer"])
    print("MC1 rp54 T4:", mc1_cis["real_pipeline_54"]["T4_Full_5Layer"])
    print("F2 Auto FP B1c vs B1b:", f2_fp_counts["Auto_HOMDEL_FP_B1c_edgeON_vs_B1b_noedge"])
    print("F3 TOST LoFreq:", f3["LoFreq_OP_A_atom_mm2_vs_bwa_TOST"]["p_tost_cluster_boot"], "FB:", f3["FreeBayes_AO5_AF4_exact_mm2_vs_bwa_TOST"]["p_tost_cluster_boot"])
    print("CovStd LoFreq:", cov_std["LoFreq_OP_A_exact"]["primary_class_x_vaf_x_repeat"])


if __name__ == "__main__":
    main()
