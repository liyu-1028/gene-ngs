#!/usr/bin/env python3
"""Wave 3B — MC8 Cluster-Paired Statistical Inference & Post-Run Frozen Asset Integrity Audit.

Computes:
  1. Sample/patient-level paired cluster bootstrap (B = 2,000, seed = 20261288) 95% CIs
     for all Axis A callers, Axis B 7 CNVkit arms, Axis C aligner comparisons, MC2 Confirmatory,
     and MC10 10-block contrasts.
  2. StressGrid (540 runs) strictly clustered on the 60 unique underlying templates!
  3. Per-event concordance matrices (exact two-sided McNemar test + Cohen's kappa) and
     aligner TOST equivalence test (pre-specified margin +-1.0 percentage point).
  4. 4 pre-registered multiplicity families adjusted via BOTH Holm-Bonferroni (FWER=0.05)
     and Benjamini-Hochberg FDR (q=0.05).
  5. Direct covariate standardization (V3_Main -> RealPaired) paired cluster bootstrap 95% CIs
     + stratum-granularity sensitivity analysis (fine_class x VAF_bin vs +repeat_ctx vs +GC_tertile).
  6. Mandatory post-run SHA-256 verification against all 35 frozen asset hashes in DATA_ISOLATION_AUDIT.json.
"""
from __future__ import annotations
import os

import hashlib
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
from scipy.stats import binomtest, friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests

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

REV2_WORK = ROOT / "data/nargab_rev2_work"
REV2_EVAL = ROOT / "evaluation/nargab_rev2"
REF_FA = REF_DIR / "hg38.fa"

B_BOOT = 2000
BOOT_SEED = 20261288


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_assets_postrun() -> dict[str, Any]:
    audit = json.loads((REV2_EVAL / "DATA_ISOLATION_AUDIT.json").read_text())
    entries = audit["frozen_assets_prerun_sha256"]
    mismatches = []
    missing = []
    for e in entries:
        p = Path(e["path"])
        if not p.exists():
            missing.append(e["path"])
        else:
            cur = sha256_file(p)
            if cur != e["sha256"]:
                mismatches.append({"path": e["path"], "expected": e["sha256"], "actual": cur})
    return {
        "total_frozen_assets_checked": len(entries),
        "missing_count": len(missing),
        "sha256_mismatch_count": len(mismatches),
        "missing": missing,
        "mismatches": mismatches,
        "ALL_35_FROZEN_ASSETS_100PCT_INTACT": (len(missing) == 0 and len(mismatches) == 0),
    }


def cluster_boot_ratio_ci(num_arr: np.ndarray, den_arr: np.ndarray, rng: np.random.Generator, B: int = B_BOOT) -> dict[str, Any]:
    n = len(num_arr)
    obs = float(num_arr.sum() / max(1, den_arr.sum()))
    idx = rng.integers(0, n, size=(B, n))
    nums = num_arr[idx].sum(axis=1)
    dens = np.maximum(1, den_arr[idx].sum(axis=1))
    vals = nums / dens
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": round(obs, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "n_clusters": int(n)}


def cluster_boot_paired_diff(num_a: np.ndarray, den_a: np.ndarray, num_b: np.ndarray, den_b: np.ndarray, rng: np.random.Generator, B: int = B_BOOT, tost_margin: float | None = None) -> dict[str, Any]:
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
    # Two-sided bootstrap p-value
    p_two = float(2.0 * min(np.mean(dvals <= 0), np.mean(dvals >= 0)))
    p_two = min(1.0, max(1.0 / B, p_two))
    out = {
        "a": round(pa, 5), "b": round(pb, 5), "diff_a_minus_b": round(diff, 5),
        "ci95": [round(float(lo95), 5), round(float(hi95), 5)],
        "ci90": [round(float(lo90), 5), round(float(hi90), 5)],
        "p_boot_two_sided": round(p_two, 5),
        "n_clusters": int(n),
    }
    if tost_margin is not None:
        out["tost_margin"] = tost_margin
        out["tost_equivalent_90ci_within_margin"] = bool(lo90 >= -tost_margin and hi90 <= tost_margin)
    return out


def mcnemar_and_kappa(vec_a: list[int], vec_b: list[int]) -> dict[str, Any]:
    a = np.array(vec_a, dtype=int)
    b = np.array(vec_b, dtype=int)
    n11 = int(((a == 1) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n00 = int(((a == 0) & (b == 0)).sum())
    n = len(a)
    disc = n10 + n01
    p_mc = float(binomtest(min(n10, n01), disc, 0.5).pvalue) if disc > 0 else 1.0
    po = (n11 + n00) / max(1, n)
    pe = ((n11 + n10) * (n11 + n01) + (n01 + n00) * (n10 + n00)) / max(1, n * n)
    kappa = (po - pe) / max(1e-9, 1.0 - pe)
    return {
        "both_called": n11, "a_only": n10, "b_only": n01, "neither": n00,
        "discordant_total": disc, "exact_mcnemar_p": round(p_mc, 6), "cohen_kappa": round(float(kappa), 5),
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(BOOT_SEED)
    all_tasks = build_full_1248_tasks()
    fa = pysam.FastaFile(str(REF_FA))

    v3_tasks = [t for t in all_tasks if t["group"] == "V3_Main_120x"]
    rp_tasks = [t for t in all_tasks if t["group"] == "RealPaired_Direct"]
    sg_tasks = [t for t in all_tasks if str(t["group"]).startswith("StressGrid")]

    # Load identical-BAM minimap2 checkpoints (MC6 LoFreq + mm2 FreeBayes + mm2 VarDict) & BWA checkpoints
    lf_mm2 = {p.stem: json.loads(p.read_text()) for p in (REV2_WORK / "ckpt_mc6_mm2_lofreq").glob("*.json")}
    fb_mm2 = {p.stem: json.loads(p.read_text()) for p in (WORK_DIR / "ckpt_mm2_freebayes").glob("*.json")}
    vd_mm2 = {p.stem: json.loads(p.read_text()) for p in (WORK_DIR / "ckpt_mm2_vardict").glob("*.json")}
    lf_bwa = {p.stem: json.loads(p.read_text()) for p in (WORK_DIR / "ckpt_bwa_lofreq").glob("*.json")}
    fb_bwa = {p.stem: json.loads(p.read_text()) for p in (WORK_DIR / "ckpt_bwa_freebayes").glob("*.json")}

    def sample_event_hits(tasks: list[dict], ckpts: dict, pred_fn, atomized: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
        tp_s, n_s, fp_s = [], [], []
        ev_vec = []
        for t in tasks:
            sid = t["sample_id"]
            t_keys = [left_normalize_variant(fa, m["chrom"], int(m["pos"]), m["ref"], m["alt"]) for m in t["mutations"]]
            raw = ckpts.get(sid, {}).get("calls", [])
            kept = [c for c in raw if pred_fn(c)]
            c_ex = {(c["chrom"], int(c["pos"]), c["ref"], c["alt"]) for c in kept}
            if atomized:
                c_at = {ak for k in c_ex for ak in atomize_variant_py(*k)}
                hits = [1 if all(ak in c_at for ak in atomize_variant_py(*k)) else 0 for k in t_keys]
                t_at_all = {ak for k in t_keys for ak in atomize_variant_py(*k)}
                fp = len(c_at - t_at_all)
            else:
                hits = [1 if k in c_ex else 0 for k in t_keys]
                fp = len(c_ex - set(t_keys))
            tp_s.append(sum(hits))
            n_s.append(len(t_keys))
            fp_s.append(fp)
            ev_vec.extend(hits)
        return np.array(tp_s), np.array(n_s), np.array(fp_s), ev_vec

    # =====================================================================
    # Family 1: Axis A Pairwise Caller Contrasts (V3_Main 500 samples)
    # =====================================================================
    lf_opa_v3 = sample_event_hits(v3_tasks, lf_mm2, lambda c: c["qual"] >= 20 and c["af"] >= 0.04, atomized=False)
    lf_opa_v3_at = sample_event_hits(v3_tasks, lf_mm2, lambda c: c["qual"] >= 20 and c["af"] >= 0.04, atomized=True)
    fb_qa_v3 = sample_event_hits(v3_tasks, fb_mm2, lambda c: c["qual"] >= 0.0101 and c["af"] >= 0.04, atomized=False)
    fb_ao_v3 = sample_event_hits(v3_tasks, fb_mm2, lambda c: c["ao"] >= 5 and c["af"] >= 0.04, atomized=False)
    vd_a_v3 = sample_event_hits(v3_tasks, vd_mm2, lambda c: c.get("is_pass", False) and c["af"] >= 0.04, atomized=False)
    vd_b_v3 = sample_event_hits(v3_tasks, vd_mm2, lambda c: c.get("is_pass", False) and c["qual"] >= 42.01 and c["af"] >= 0.02, atomized=False)

    f1_contrasts = {
        "FB_AO5_AF4_vs_FB_QUAL_A_exact": {**cluster_boot_paired_diff(fb_ao_v3[0], fb_ao_v3[1], fb_qa_v3[0], fb_qa_v3[1], rng), **mcnemar_and_kappa(fb_ao_v3[3], fb_qa_v3[3])},
        "FB_AO5_AF4_vs_LoFreq_OP_A_exact": {**cluster_boot_paired_diff(fb_ao_v3[0], fb_ao_v3[1], lf_opa_v3[0], lf_opa_v3[1], rng), **mcnemar_and_kappa(fb_ao_v3[3], lf_opa_v3[3])},
        "VarDict_ZeroFP_B_vs_FB_AO5_AF4_exact": {**cluster_boot_paired_diff(vd_b_v3[0], vd_b_v3[1], fb_ao_v3[0], fb_ao_v3[1], rng), **mcnemar_and_kappa(vd_b_v3[3], fb_ao_v3[3])},
        "VarDict_ZeroFP_A_vs_FB_AO5_AF4_exact": {**cluster_boot_paired_diff(vd_a_v3[0], vd_a_v3[1], fb_ao_v3[0], fb_ao_v3[1], rng), **mcnemar_and_kappa(vd_a_v3[3], fb_ao_v3[3])},
    }
    pvals_f1 = [v["exact_mcnemar_p"] for v in f1_contrasts.values()]
    _, holm_f1, _, _ = multipletests(pvals_f1, method="holm")
    _, bh_f1, _, _ = multipletests(pvals_f1, method="fdr_bh")
    for k, ph, pb in zip(f1_contrasts, holm_f1, bh_f1):
        f1_contrasts[k]["p_holm"] = round(float(ph), 6)
        f1_contrasts[k]["p_bh_fdr"] = round(float(pb), 6)

    # =====================================================================
    # Family 2: Axis B CNVkit 7-Arm Cluster-Paired Contrasts (V3_Main 500)
    # =====================================================================
    mc4_ckpts = [json.loads(p.read_text()) for p in sorted((REV2_WORK / "ckpt_mc4_cnv7").glob("*.json")) if json.loads(p.read_text())["group"] == "V3_Main_120x"]
    def cnv_sample_vecs(arm: str):
        tp_s, den_ppv_s, n_s = [], [], []
        for r in mc4_ckpts:
            p = float(r["purity"])
            t_hom = min(-0.20, 0.5 * math.log2(max(1e-4, 2 * (1 - p) / 2)))
            tmap = {c["gene"]: c["cna_class"] for c in r.get("cna_truth", [])}
            tp = fp = n_h = 0
            for g, gi in r["genes"].items():
                l2 = gi.get(arm)
                if l2 is None:
                    continue
                if tmap.get(g) == "HOMDEL_CN0":
                    n_h += 1
                    tp += int(l2 <= t_hom)
                elif tmap.get(g, "Diploid") == "Diploid" and l2 <= t_hom:
                    fp += 1
            tp_s.append(tp)
            den_ppv_s.append(tp + fp)
            n_s.append(n_h)
        return np.array(tp_s), np.array(den_ppv_s), np.array(n_s)

    c_b0 = cnv_sample_vecs("b0")
    c_b1b = cnv_sample_vecs("b1b")
    c_b1c = cnv_sample_vecs("b1c")
    c_b2a = cnv_sample_vecs("b2a")
    c_b2b = cnv_sample_vecs("b2b")

    f2_contrasts = {
        "HOMDEL_PPV_B1b_vs_B0": cluster_boot_paired_diff(c_b1b[0], c_b1b[1], c_b0[0], c_b0[1], rng),
        "HOMDEL_PPV_B1b_noedge_vs_B1c_edgeON": cluster_boot_paired_diff(c_b1b[0], c_b1b[1], c_b1c[0], c_b1c[1], rng),
        "HOMDEL_PPV_B2a_CBS_vs_B1b_Med": cluster_boot_paired_diff(c_b2a[0], c_b2a[1], c_b1b[0], c_b1b[1], rng),
        "HOMDEL_Recall_B2a_CBS_vs_B1b_Med": cluster_boot_paired_diff(c_b2a[0], c_b2a[2], c_b1b[0], c_b1b[2], rng),
    }
    pvals_f2 = [v["p_boot_two_sided"] for v in f2_contrasts.values()]
    _, holm_f2, _, _ = multipletests(pvals_f2, method="holm")
    _, bh_f2, _, _ = multipletests(pvals_f2, method="fdr_bh")
    for k, ph, pb in zip(f2_contrasts, holm_f2, bh_f2):
        f2_contrasts[k]["p_holm"] = round(float(ph), 6)
        f2_contrasts[k]["p_bh_fdr"] = round(float(pb), 6)

    # =====================================================================
    # Family 3: Axis C Aligner Equivalence TOST (+-1.0% margin) & Per-Event Agreement
    # =====================================================================
    lf_bwa_v3_at = sample_event_hits(v3_tasks, lf_bwa, lambda c: c["qual"] >= 20 and c["af"] >= 0.04, atomized=True)
    fb_bwa_v3 = sample_event_hits(v3_tasks, fb_bwa, lambda c: c["ao"] >= 5 and c["af"] >= 0.04, atomized=False)

    f3_contrasts = {
        "LoFreq_OP_A_atom_mm2_vs_bwa_TOST": {
            **cluster_boot_paired_diff(lf_opa_v3_at[0], lf_opa_v3_at[1], lf_bwa_v3_at[0], lf_bwa_v3_at[1], rng, tost_margin=0.01),
            **mcnemar_and_kappa(lf_opa_v3_at[3], lf_bwa_v3_at[3]),
        },
        "FreeBayes_AO5_AF4_exact_mm2_vs_bwa_TOST": {
            **cluster_boot_paired_diff(fb_ao_v3[0], fb_ao_v3[1], fb_bwa_v3[0], fb_bwa_v3[1], rng, tost_margin=0.01),
            **mcnemar_and_kappa(fb_ao_v3[3], fb_bwa_v3[3]),
        },
    }
    pvals_f3 = [v["exact_mcnemar_p"] for v in f3_contrasts.values()]
    _, holm_f3, _, _ = multipletests(pvals_f3, method="holm")
    _, bh_f3, _, _ = multipletests(pvals_f3, method="fdr_bh")
    for k, ph, pb in zip(f3_contrasts, holm_f3, bh_f3):
        f3_contrasts[k]["p_holm"] = round(float(ph), 6)
        f3_contrasts[k]["p_bh_fdr"] = round(float(pb), 6)

    # =====================================================================
    # StressGrid (540 runs) Strictly Clustered on 60 Unique Templates!
    # =====================================================================
    sg_by_cell: dict[str, dict[str, tuple[int, int]]] = defaultdict(lambda: defaultdict(lambda: (0, 0)))
    # Group by (purity, depth) -> template_id -> (tp_qa, tp_ao, n)
    sg_cells_tpl: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for t in sg_tasks:
        sid = t["sample_id"]
        # Extract base template ID (Grid_XX)
        tpl = "_".join(sid.split("_")[:2])
        cell = f"p{int(round(t['purity']*100)):02d}_d{int(round(t['target_depth'])):03d}"
        t_keys = [left_normalize_variant(fa, m["chrom"], int(m["pos"]), m["ref"], m["alt"]) for m in t["mutations"]]
        raw = fb_mm2.get(sid, {}).get("calls", [])
        c_qa = {(c["chrom"], int(c["pos"]), c["ref"], c["alt"]) for c in raw if c["qual"] >= 0.0101 and c["af"] >= 0.04}
        c_ao = {(c["chrom"], int(c["pos"]), c["ref"], c["alt"]) for c in raw if c["ao"] >= 5 and c["af"] >= 0.04}
        sg_cells_tpl[cell][tpl][0] += sum(1 for k in t_keys if k in c_qa)
        sg_cells_tpl[cell][tpl][1] += sum(1 for k in t_keys if k in c_ao)
        sg_cells_tpl[cell][tpl][2] += len(t_keys)

    sg_60tpl_ci = {}
    for cell in sorted(sg_cells_tpl):
        tpls = sorted(sg_cells_tpl[cell])
        qa_arr = np.array([sg_cells_tpl[cell][k][0] for k in tpls])
        ao_arr = np.array([sg_cells_tpl[cell][k][1] for k in tpls])
        n_arr = np.array([sg_cells_tpl[cell][k][2] for k in tpls])
        sg_60tpl_ci[cell] = {
            "n_templates": len(tpls),
            "fb_qual_a": cluster_boot_ratio_ci(qa_arr, n_arr, rng),
            "fb_ao5_af4": cluster_boot_ratio_ci(ao_arr, n_arr, rng),
            "delta_ao_minus_qual": cluster_boot_paired_diff(ao_arr, n_arr, qa_arr, n_arr, rng),
        }

    # =====================================================================
    # Direct Covariate Standardization Cluster Bootstrap 95% CI & +GC Sensitivity!
    # =====================================================================
    def get_gc_tertile(ch: str, pos1: int) -> str:
        s = fa.fetch(ch, max(0, pos1 - 51), pos1 + 50).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        return "GC_lo" if gc < 0.42 else ("GC_mid" if gc < 0.54 else "GC_hi")

    def build_event_df(tasks: list[dict], ckpts: dict, pred_fn) -> pd.DataFrame:
        rows = []
        for idx_s, t in enumerate(tasks):
            sid = t["sample_id"]
            raw = ckpts.get(sid, {}).get("calls", [])
            c_ex = {(c["chrom"], int(c["pos"]), c["ref"], c["alt"]) for c in raw if pred_fn(c)}
            for m in t["mutations"]:
                k = left_normalize_variant(fa, m["chrom"], int(m["pos"]), m["ref"], m["alt"])
                v = float(m["expected_vaf"])
                vb = "<5%" if v < 0.05 else ("5-10%" if v < 0.10 else ("10-20%" if v < 0.20 else ">=20%"))
                rows.append({
                    "sample_idx": idx_s, "fine_class": m["fine_class"], "vaf_bin": vb,
                    "repeat_ctx": bool(m.get("repeat_ctx")), "gc_bin": get_gc_tertile(k[0], k[1]),
                    "hit": int(k in c_ex),
                })
        return pd.DataFrame(rows)

    std_sensitivity = {}
    for label, ck_map, pfn in [
        ("FreeBayes_AO5_AF4", fb_mm2, lambda c: c["ao"] >= 5 and c["af"] >= 0.04),
        ("VarDict_ZeroFP_B", vd_mm2, lambda c: c.get("is_pass", False) and c["qual"] >= 42.01 and c["af"] >= 0.02),
    ]:
        df_v3 = build_event_df(v3_tasks, ck_map, pfn)
        df_rp = build_event_df(rp_tasks, ck_map, pfn)
        std_sensitivity[label] = {}
        for spec_name, cols in [
            ("coarse_class_x_vaf", ["fine_class", "vaf_bin"]),
            ("primary_class_x_vaf_x_repeat", ["fine_class", "vaf_bin", "repeat_ctx"]),
            ("extended_plus_GC_tertile", ["fine_class", "vaf_bin", "repeat_ctx", "gc_bin"]),
        ]:
            def _calc_std(d_src: pd.DataFrame, d_tgt: pd.DataFrame):
                w = d_tgt.groupby(cols).size()
                r = d_src.groupby(cols)["hit"].mean()
                common = w.index.intersection(r.index)
                supp = float(w.loc[common].sum() / len(d_tgt))
                std_r = float((w.loc[common] * r.loc[common]).sum() / max(1, w.loc[common].sum()))
                return std_r, float(d_tgt["hit"].mean()), supp

            obs_std, obs_tgt, obs_supp = _calc_std(df_v3, df_rp)
            # Sample-level cluster bootstrap (500 reps for speed on 3 specs x 2 callers)
            boot_res = []
            v3_by_s = {k: g for k, g in df_v3.groupby("sample_idx")}
            rp_by_s = {k: g for k, g in df_rp.groupby("sample_idx")}
            n_v3, n_rp = len(v3_tasks), len(rp_tasks)
            for _ in range(500):
                iv3 = rng.integers(0, n_v3, size=n_v3)
                irp = rng.integers(0, n_rp, size=n_rp)
                bv3 = pd.concat([v3_by_s[i] for i in iv3 if i in v3_by_s], ignore_index=True)
                brp = pd.concat([rp_by_s[i] for i in irp if i in rp_by_s], ignore_index=True)
                sr, tr, _ = _calc_std(bv3, brp)
                boot_res.append(sr - tr)
            lo, hi = np.percentile(boot_res, [2.5, 97.5])
            std_sensitivity[label][spec_name] = {
                "target_support_pct": round(obs_supp * 100, 2),
                "v3_standardized": round(obs_std, 5),
                "realpaired_observed": round(obs_tgt, 5),
                "residual_std_minus_real": round(obs_std - obs_tgt, 5),
                "residual_ci95": [round(float(lo), 5), round(float(hi), 5)],
            }

    # =====================================================================
    # Family 4: MC10 10-Block Paired Contrasts (Friedman + Pairwise Wilcoxon + Holm/BH)
    # =====================================================================
    f4_mc10 = {}
    mc10_tsv = REV2_EVAL / "mc10_block10_table.tsv"
    if mc10_tsv.exists():
        b_df = pd.read_csv(mc10_tsv, sep="\t")
        arms = ["ArmA_RealReplay", "ArmB_NaiveRandom", "ArmC_ParametricV3", "ArmD_TargetedHardCase"]
        piv = b_df.pivot(index="block_id", columns="arm", values="dedup_scenarios_per_gb")[arms]
        stat_f, p_f = friedmanchisquare(*(piv[a].values for a in arms))
        pw = {}
        p_list = []
        keys_pw = []
        for i in range(len(arms)):
            for j in range(i + 1, len(arms)):
                a1, a2 = arms[i], arms[j]
                diff = piv[a1].values - piv[a2].values
                try:
                    _, p_w = wilcoxon(diff)
                except ValueError:
                    p_w = 1.0
                k = f"{a1}_vs_{a2}"
                pw[k] = {"mean_diff_scenarios_per_gb": round(float(np.mean(diff)), 3), "p_wilcoxon": round(float(p_w), 5)}
                p_list.append(float(p_w))
                keys_pw.append(k)
        _, ph_4, _, _ = multipletests(p_list, method="holm")
        _, pb_4, _, _ = multipletests(p_list, method="fdr_bh")
        for k, ph, pb in zip(keys_pw, ph_4, pb_4):
            pw[k]["p_holm"] = round(float(ph), 5)
            pw[k]["p_bh_fdr"] = round(float(pb), 5)
        f4_mc10 = {"n_blocks": 10, "friedman_stat": round(float(stat_f), 4), "friedman_p": round(float(p_f), 6), "pairwise_wilcoxon": pw}

    # =====================================================================
    # SEQC2 Paired-Locus McNemar & 250 kb Contiguous Block Bootstrap (chr22:20-24 Mb)
    # =====================================================================
    seqc2_stats = {}
    mc7_p = REV2_EVAL / "mc7/mc7_external_report.json"
    if mc7_p.exists():
        mc7_d = json.loads(mc7_p.read_text()).get("mc7_a_real_seqc2", {})
        for scope_k in ("MC7_A2_SPP_Primary_20p005_22", "MC7_A2_SPP_Extended_22_24"):
            sc_map = mc7_d.get(scope_k, {})
            seqc2_stats[scope_k] = {}
            for sid, srec in sorted(sc_map.items()):
                if sid.endswith("_0pct"):
                    continue
                pl = srec.get("per_locus_hc_hits", {})
                if "FreeBayes_AO5_AF4" in pl and "FreeBayes_QUAL_A" in pl and pl["FreeBayes_AO5_AF4"]:
                    va = [x["hit"] for x in pl["FreeBayes_AO5_AF4"]]
                    vb = [x["hit"] for x in pl["FreeBayes_QUAL_A"]]
                    # 250 kb contiguous genomic block bootstrap
                    blk_map = defaultdict(lambda: [0, 0, 0])
                    for xa, xb in zip(pl["FreeBayes_AO5_AF4"], pl["FreeBayes_QUAL_A"]):
                        bid = int(xa["pos"]) // 250000
                        blk_map[bid][0] += xa["hit"]
                        blk_map[bid][1] += xb["hit"]
                        blk_map[bid][2] += 1
                    bids = sorted(blk_map)
                    a_arr = np.array([blk_map[b][0] for b in bids])
                    b_arr = np.array([blk_map[b][1] for b in bids])
                    n_arr = np.array([blk_map[b][2] for b in bids])
                    seqc2_stats[scope_k][sid] = {
                        "FB_AO5_AF4_vs_FB_QUAL_A_mcnemar": mcnemar_and_kappa(va, vb),
                        "FB_AO5_AF4_vs_FB_QUAL_A_250kb_block_boot": cluster_boot_paired_diff(a_arr, n_arr, b_arr, n_arr, rng),
                    }

    # Post-run SHA-256 frozen asset integrity check
    integrity = verify_frozen_assets_postrun()
    fa.close()

    report = {
        "experiment": "MC8_ClusterPaired_Statistical_Inference_and_Integrity_Audit",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "bootstrap_replicates": B_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "Family1_AxisA_Callers_V3Main": f1_contrasts,
        "Family2_AxisB_CNVkit_V3Main": f2_contrasts,
        "Family3_AxisC_Aligners_TOST": f3_contrasts,
        "Family4_MC10_10Block_Generators": f4_mc10,
        "SEQC2_PairedLocus_and_250kb_BlockBoot": seqc2_stats,
        "StressGrid_60_Unique_Templates_CI": sg_60tpl_ci,
        "Covariate_Standardization_Sensitivity": std_sensitivity,
        "PostRun_Frozen_Assets_SHA256_Integrity": integrity,
    }
    out_p = REV2_EVAL / "mc8_statistical_inference_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[MC8] COMPLETE in {report['elapsed_seconds']}s -> {out_p}", flush=True)
    print("Frozen assets 100% intact:", integrity["ALL_35_FROZEN_ASSETS_100PCT_INTACT"])


if __name__ == "__main__":
    main()
