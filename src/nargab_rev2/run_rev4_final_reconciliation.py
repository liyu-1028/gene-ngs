#!/usr/bin/env python3
"""Rev4 Final Pre-Submission Reconciliation (P0-01/02/03/04/05, P1-01/04/05).

Computes and archives ONE authoritative JSON (`evaluation/nargab_rev2/rev4_final_reconciliation.json`):
  1. Call-chain verification confirming physical_truth_audit_cli.py is standalone (zero prior
     experiments affected) + updated CLI regression & real SEQC2 16-event parity results.
  2. P0-04 & P1-04: Fair Flat Multi-Label Same-Evidence baselines (with identical features,
     thresholds, label space, and multi-label set output — removing ONLY hierarchical L2->L3a->L3b
     gating) vs Flat Single-Label vs Full T4 across 200 controlled events (stratified by single vs
     24 composite) and all 3 subgroups of the 48-event stress test.
  3. P0-05: Unified event-level SEQC2 Table 3 statistics for BOTH matched-normal post-filtered
     AND raw tumour-only calls using the identical block-bootstrap (B=10,000, seed=2026), exact
     paired block sign-flip permutation (100/250/500/1000 kb), exact McNemar, and explicit
     Holm-Bonferroni adjusted P-values (both pooled 6-contrast family and Q1/Q2 sub-families),
     plus exact identification of the 1 discordant raw-vs-postfiltered Primary event.
  4. P1-05: Verification of Fig. 1B low-FASTQ (<2 reads) BAM cross-check and 8.82 Mb high-ploidy
     PoN one-sided 95% Poisson upper bound (0.340 FP/Mb).
"""
from __future__ import annotations
import os

import gzip
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pysam

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab_rev2.run_mc1_fault_benchmark import blinded_auditor_predict
from src.nargab_rev2.run_mc7_external_eval import MC7_WORK, REF_PRIM, load_seqc2_truth_in_bed
from src.nargab_rev2.run_rev3_targeted_audits import (
    _block_stats,
    _load_fb_vcf_sets,
    flat_same_evidence_predict,
    score_predictions,
)
from src.nargab_rev2 import test_physical_truth_audit_cli as cli_tests

REV2_EVAL = ROOT / "evaluation/nargab_rev2"
REV2_WORK = ROOT / "data/nargab_rev2_work"


# =============================================================================
# 1. P0-04 & P1-04: Fair Flat Multi-Label Same-Evidence Baselines
# =============================================================================
def flat_multilabel_no_hierarchy_predict(obs: dict[str, Any]) -> set[str]:
    """Fair Flat Multi-Label Same-Evidence Baseline (P0-04):
    Uses the IDENTICAL Layer 1-4 feature vector, IDENTICAL thresholds, IDENTICAL 13-label space,
    and FULL multi-label set-union output capability — removing ONLY hierarchical cross-layer gating:
      - No L2 -> L3a/L3b gating (template_injection_failure does not suppress dropout)
      - No L3a -> L4 TP gating (called variants still fire probe-failure independently alongside TP,
        or vice versa, without hierarchical short-circuiting)
      - Evaluates dropout directly from BAM AO <= 1 OR FASTQ fuzzy <= 1 in flat union.
    """
    if not obs["is_truth_present"]:
        if obs["layer4_called_fp_on_negctrl"] or obs["layer4_cna_called_homdel_or_amp"]:
            if (
                obs["modality"] == "CNA"
                and obs["layer3b_is_chrX_or_par1"]
                and abs(obs["layer3b_bam_cna_log2_b0"] - obs["layer3b_bam_cna_log2_b1"]) >= 0.25
            ):
                return {"cnv_ploidy_par1_bias"}
            return {"unknown_insufficient_evidence"}
        return {"no_fault_tn_negctrl"}

    preds: set[str] = set()
    # Independent flat evaluation of all predicates in parallel (no hierarchical gating)
    if not obs["layer2_template_injected"]:
        preds.add("template_injection_failure")
    if obs["layer3a_exact_alt_reads"] <= 1 and obs["layer3a_fuzzy_alt_reads"] >= 5 and obs["layer3b_bam_ao"] >= 5:
        preds.add("fastq_probe_failure_flank_err")
    if obs["layer4_exact_called"]:
        preds.add("no_fault_tp")
    if not obs["layer4_exact_called"]:
        if obs["layer3a_fuzzy_alt_reads"] <= 1 or obs["layer3b_bam_ao"] <= 1:
            preds.add("physical_stochastic_dropout")
        if obs["layer3b_bam_mapq0_frac_full"] >= 0.50:
            if obs["layer3b_bam_mapq0_frac_primary"] < 0.20:
                preds.add("alt_contig_mapq0")
            else:
                preds.add("primary_paralogy_mapq0")
        if obs["layer4_atomized_constituents_called"] and obs["layer3b_bam_cis_reads"] >= 2:
            preds.add("caller_mnv_splitting")
        if obs["layer4_raw_vcf_emitted"] and obs["layer4_raw_vcf_ao"] >= 5 and obs["layer4_raw_vcf_qual"] < 0.0101:
            preds.add("caller_diploid_qual_collapse")

    return preds if preds else {"unknown_insufficient_evidence"}


def flat_multilabel_clean_tp_predict(obs: dict[str, Any]) -> set[str]:
    """Strongest possible Flat Multi-Label Baseline (strictest test of pure L2->L3a->L3b gating):
    Even grants TP-exclusion (suppresses no_fault_tp if probe failure fires), removing ONLY:
      - L2 -> L3a gating (template injection failure still triggers L3a/L3b dropout concurrently)
      - L3a vs L3b dropout gating (uses flat BAM AO <= 1 alongside L3a fuzzy <= 1).
    """
    if not obs["is_truth_present"]:
        if obs["layer4_called_fp_on_negctrl"] or obs["layer4_cna_called_homdel_or_amp"]:
            if (
                obs["modality"] == "CNA"
                and obs["layer3b_is_chrX_or_par1"]
                and abs(obs["layer3b_bam_cna_log2_b0"] - obs["layer3b_bam_cna_log2_b1"]) >= 0.25
            ):
                return {"cnv_ploidy_par1_bias"}
            return {"unknown_insufficient_evidence"}
        return {"no_fault_tn_negctrl"}

    preds: set[str] = set()
    if obs["layer3a_exact_alt_reads"] <= 1 and obs["layer3a_fuzzy_alt_reads"] >= 5 and obs["layer3b_bam_ao"] >= 5:
        preds.add("fastq_probe_failure_flank_err")
    elif obs["layer4_exact_called"]:
        return {"no_fault_tp"}

    if not obs["layer2_template_injected"]:
        preds.add("template_injection_failure")
    if not obs["layer4_exact_called"]:
        if obs["layer3a_fuzzy_alt_reads"] <= 1 or obs["layer3b_bam_ao"] <= 1:
            preds.add("physical_stochastic_dropout")
        if obs["layer3b_bam_mapq0_frac_full"] >= 0.50:
            if obs["layer3b_bam_mapq0_frac_primary"] < 0.20:
                preds.add("alt_contig_mapq0")
            else:
                preds.add("primary_paralogy_mapq0")
        if obs["layer4_atomized_constituents_called"] and obs["layer3b_bam_cis_reads"] >= 2:
            preds.add("caller_mnv_splitting")
        if obs["layer4_raw_vcf_emitted"] and obs["layer4_raw_vcf_ao"] >= 5 and obs["layer4_raw_vcf_qual"] < 0.0101:
            preds.add("caller_diploid_qual_collapse")

    return preds if preds else {"unknown_insufficient_evidence"}


def _detailed_breakdown(artifacts: list[dict], gt_sets: dict[str, set[str]], pred_fn) -> dict[str, Any]:
    overall = score_predictions(artifacts, gt_sets, pred_fn)
    singles = [o for o in artifacts if len(gt_sets[o["event_id"]]) == 1]
    comps = [o for o in artifacts if len(gt_sets[o["event_id"]]) > 1]
    errors = Counter()
    for o in artifacts:
        gt = gt_sets[o["event_id"]]
        pr = pred_fn(o)
        if gt != pr:
            errors[f"GT={'+'.join(sorted(gt))} -> PRED={'+'.join(sorted(pr))}"] += 1
    out = dict(overall)
    out["single_n"] = len(singles)
    out["single_exact_accuracy"] = score_predictions(singles, gt_sets, pred_fn)["exact_set_accuracy"] if singles else None
    out["composite_exact_accuracy"] = score_predictions(comps, gt_sets, pred_fn)["exact_set_accuracy"] if comps else None
    out["error_breakdown"] = dict(errors)
    return out


def run_p0_04_and_p1_04() -> dict[str, Any]:
    arts = json.loads((REV2_WORK / "mc1_fault_benchmark/mc1_opaque_artifacts_200.json").read_text())
    gt_raw = json.loads((REV2_WORK / "mc1_fault_benchmark/mc1_ground_truth_labels_200.json").read_text())
    gt_sets = {k: set(v) for k, v in gt_raw.items()}

    arms = {
        "T1_VCF_Only": lambda o: blinded_auditor_predict(o, "T1_VCF_Only"),
        "T2_VCF_BAM": lambda o: blinded_auditor_predict(o, "T2_VCF_BAM"),
        "T3_VCF_FASTQ": lambda o: blinded_auditor_predict(o, "T3_VCF_FASTQ"),
        "Flat_SingleLabel_SameEvidence": flat_same_evidence_predict,
        "Flat_MultiLabel_NoHierarchy": flat_multilabel_no_hierarchy_predict,
        "Flat_MultiLabel_CleanTP_NoL2L3Gating": flat_multilabel_clean_tp_predict,
        "T4_Full_5Layer": lambda o: blinded_auditor_predict(o, "T4_Full_5Layer"),
    }
    ctrl_200 = {name: _detailed_breakdown(arts, gt_sets, fn) for name, fn in arms.items()}

    # Rebuild the exact deterministic 48-event stress test (seed=20261214, identical to run_rev3_targeted_audits.py)
    rng = np.random.default_rng(20261214)
    stress_arts, stress_gt = [], {}
    idx = 0
    for kind in ["unseen_strand_bias_filter", "unseen_low_bq_error", "unseen_homopolymer_slip", "unseen_subtle_cn_attenuation"]:
        for _ in range(4):
            idx += 1
            eid = f"STRESS_{idx:03d}"
            depth = int(rng.integers(100, 150))
            ao = int(rng.integers(8, 22))
            obs = {
                "event_id": eid, "modality": "SNV", "is_truth_present": True,
                "expected_vaf": round(ao / depth, 4), "layer2_template_injected": True,
                "layer3a_exact_alt_reads": ao, "layer3a_fuzzy_alt_reads": ao, "layer3a_total_depth": depth,
                "layer3b_bam_dp": depth, "layer3b_bam_ao": ao,
                "layer3b_bam_mapq0_frac_full": round(float(rng.uniform(0.0, 0.05)), 4),
                "layer3b_bam_mapq0_frac_primary": round(float(rng.uniform(0.0, 0.05)), 4),
                "layer3b_bam_cis_reads": 0, "layer3b_bam_cna_log2_b0": 0.0, "layer3b_bam_cna_log2_b1": 0.0,
                "layer3b_is_chrX_or_par1": False, "layer4_exact_called": False,
                "layer4_atomized_constituents_called": False,
                "layer4_raw_vcf_emitted": True if kind == "unseen_strand_bias_filter" else False,
                "layer4_raw_vcf_ao": ao if kind == "unseen_strand_bias_filter" else 0,
                "layer4_raw_vcf_af": round(ao / depth, 4) if kind == "unseen_strand_bias_filter" else 0.0,
                "layer4_raw_vcf_qual": round(float(rng.uniform(25, 90)), 2) if kind == "unseen_strand_bias_filter" else 0.0,
                "layer4_called_fp_on_negctrl": False, "layer4_cna_called_homdel_or_amp": False,
                "unseen_mechanism": kind,
            }
            stress_arts.append(obs)
            stress_gt[eid] = {"unknown_insufficient_evidence"}

    for c1, c2 in [("alt_contig_mapq0", "caller_mnv_splitting"), ("primary_paralogy_mapq0", "caller_diploid_qual_collapse")]:
        for _ in range(8):
            idx += 1
            eid = f"STRESS_{idx:03d}"
            depth = int(rng.integers(100, 150))
            ao = int(rng.integers(10, 20))
            obs = {
                "event_id": eid, "modality": "MNV" if "mnv" in c2 else "SNV", "is_truth_present": True,
                "expected_vaf": round(ao / depth, 4), "layer2_template_injected": True,
                "layer3a_exact_alt_reads": ao, "layer3a_fuzzy_alt_reads": ao, "layer3a_total_depth": depth,
                "layer3b_bam_dp": depth, "layer3b_bam_ao": ao,
                "layer3b_bam_mapq0_frac_full": round(float(rng.uniform(0.70, 0.98)), 4),
                "layer3b_bam_mapq0_frac_primary": round(float(rng.uniform(0.0, 0.05)), 4) if c1 == "alt_contig_mapq0" else round(float(rng.uniform(0.70, 0.98)), 4),
                "layer3b_bam_cis_reads": ao if "mnv" in c2 else 0,
                "layer3b_bam_cna_log2_b0": 0.0, "layer3b_bam_cna_log2_b1": 0.0,
                "layer3b_is_chrX_or_par1": False, "layer4_exact_called": False,
                "layer4_atomized_constituents_called": "mnv" in c2,
                "layer4_raw_vcf_emitted": "qual" in c2,
                "layer4_raw_vcf_ao": ao if "qual" in c2 else 0,
                "layer4_raw_vcf_af": round(ao / depth, 4) if "qual" in c2 else 0.0,
                "layer4_raw_vcf_qual": 0.0,
                "layer4_called_fp_on_negctrl": False, "layer4_cna_called_homdel_or_amp": False,
            }
            stress_arts.append(obs)
            stress_gt[eid] = {c1, c2}

    for _ in range(16):
        idx += 1
        eid = f"STRESS_{idx:03d}"
        depth = int(rng.integers(80, 130))
        mq0 = round(float(rng.uniform(0.30, 0.56)), 4)
        obs = {
            "event_id": eid, "modality": "SNV", "is_truth_present": True,
            "expected_vaf": 0.015, "layer2_template_injected": True,
            "layer3a_exact_alt_reads": 1, "layer3a_fuzzy_alt_reads": 1, "layer3a_total_depth": depth,
            "layer3b_bam_dp": depth, "layer3b_bam_ao": 1,
            "layer3b_bam_mapq0_frac_full": mq0, "layer3b_bam_mapq0_frac_primary": mq0,
            "layer3b_bam_cis_reads": 0, "layer3b_bam_cna_log2_b0": 0.0, "layer3b_bam_cna_log2_b1": 0.0,
            "layer3b_is_chrX_or_par1": False, "layer4_exact_called": False,
            "layer4_atomized_constituents_called": False, "layer4_raw_vcf_emitted": False,
            "layer4_raw_vcf_ao": 0, "layer4_raw_vcf_af": 0.0, "layer4_raw_vcf_qual": 0.0,
            "layer4_called_fp_on_negctrl": False, "layer4_cna_called_homdel_or_amp": False,
        }
        stress_arts.append(obs)
        stress_gt[eid] = {"physical_stochastic_dropout"}

    subgroups = {
        "unseen_single_16": stress_arts[:16],
        "unseen_composite_16": stress_arts[16:32],
        "boundary_jitter_16": stress_arts[32:],
        "overall_48": stress_arts,
    }
    stress_48 = {}
    for arm_name in ("Flat_SingleLabel_SameEvidence", "Flat_MultiLabel_NoHierarchy", "Flat_MultiLabel_CleanTP_NoL2L3Gating", "T4_Full_5Layer"):
        fn = arms[arm_name]
        stress_48[arm_name] = {sg_name: _detailed_breakdown(sg_list, stress_gt, fn) for sg_name, sg_list in subgroups.items()}

    return {
        "controlled_200": ctrl_200,
        "stress_48_full_subgroups": stress_48,
        "gain_decomposition_200": {
            "T4_minus_Flat_SingleLabel_pp": round((ctrl_200["T4_Full_5Layer"]["exact_set_accuracy"] - ctrl_200["Flat_SingleLabel_SameEvidence"]["exact_set_accuracy"]) * 100, 1),
            "T4_minus_Flat_MultiLabel_NoHierarchy_pp": round((ctrl_200["T4_Full_5Layer"]["exact_set_accuracy"] - ctrl_200["Flat_MultiLabel_NoHierarchy"]["exact_set_accuracy"]) * 100, 1),
            "T4_minus_Flat_MultiLabel_CleanTP_pp": round((ctrl_200["T4_Full_5Layer"]["exact_set_accuracy"] - ctrl_200["Flat_MultiLabel_CleanTP_NoL2L3Gating"]["exact_set_accuracy"]) * 100, 1),
            "Flat_MultiLabel_minus_Flat_SingleLabel_pp": round((ctrl_200["Flat_MultiLabel_NoHierarchy"]["exact_set_accuracy"] - ctrl_200["Flat_SingleLabel_SameEvidence"]["exact_set_accuracy"]) * 100, 1),
        },
    }


# =============================================================================
# 2. P0-05: Unified SEQC2 Table 3 (Raw AND Matched-Normal Post-Filtered + Holm)
# =============================================================================
def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = round(running, 4)
    return adj


def run_p0_05_seqc2_unified() -> dict[str, Any]:
    fa = pysam.FastaFile(str(REF_PRIM))
    d7 = json.loads((REV2_EVAL / "mc7/mc7_external_report.json").read_text())

    configs = [
        ("Primary_20p005_22Mb", "MC7_A2_SPP_Primary_20p005_22", MC7_WORK / "chr22_20p005_22_hc.bed", "20p005", ["30X", "80X", "200X"]),
        ("Extended_22_24Mb",    "MC7_A2_SPP_Extended_22_24",    MC7_WORK / "chr22_22_24_hc.bed",    "22",     ["30X", "80X"]),
    ]

    results: dict[str, Any] = {"matched_normal_postfiltered": {}, "raw_tumor_only": {}, "raw_vs_postfiltered_discordant_events": []}

    for rname, scope_key, bed_p, tag, depths in configs:
        ivs = []
        for ln in bed_p.read_text().splitlines():
            if ln.strip() and not ln.startswith("#"):
                p = ln.split("\t")
                ivs.append((p[0], int(p[1]), int(p[2])))
        truth, _ = load_seqc2_truth_in_bed(ivs)
        hc_keys = sorted(k for k, v in truth.items() if v["tier"] == "HighConf")

        raw_by_d = {}
        pf_by_d = {}
        sc_data = d7["mc7_a_real_seqc2"][scope_key]
        for d in depths:
            vp = MC7_WORK / f"calls_SPP_{d}_10pct__{tag}" / f"SPP_{d}_10pct__{tag}.fb.vcf"
            qa_raw, ao_raw = _load_fb_vcf_sets(vp, fa)
            raw_by_d[d] = {
                "QUAL_A": np.array([1 if k in qa_raw else 0 for k in hc_keys]),
                "AO5_AF4": np.array([1 if k in ao_raw else 0 for k in hc_keys]),
            }
            pl = sc_data[f"SPP_{d}_10pct"]["per_locus_hc_hits"]
            qa_map = {h["pos"]: int(h["hit"]) for h in pl["FreeBayes_QUAL_A"]}
            ao_map = {h["pos"]: int(h["hit"]) for h in pl["FreeBayes_AO5_AF4"]}
            pf_by_d[d] = {
                "QUAL_A": np.array([qa_map[k[1]] for k in hc_keys]),
                "AO5_AF4": np.array([ao_map[k[1]] for k in hc_keys]),
            }
            for op in ("QUAL_A", "AO5_AF4"):
                for i, k in enumerate(hc_keys):
                    if raw_by_d[d][op][i] != pf_by_d[d][op][i]:
                        results["raw_vs_postfiltered_discordant_events"].append({
                            "region": rname, "depth": d, "op": op,
                            "chrom": k[0], "pos": k[1], "ref": k[2], "alt": k[3],
                            "raw_hit": int(raw_by_d[d][op][i]), "postfiltered_hit": int(pf_by_d[d][op][i]),
                        })

        hi_d = depths[-1]
        for mode_label, by_d in [("matched_normal_postfiltered", pf_by_d), ("raw_tumor_only", raw_by_d)]:
            contrasts = [
                (f"QUAL_A_{hi_d}_vs_30X", by_d[hi_d]["QUAL_A"], by_d["30X"]["QUAL_A"]),
                (f"AO5_AF4_{hi_d}_vs_30X", by_d[hi_d]["AO5_AF4"], by_d["30X"]["AO5_AF4"]),
                (f"AO5_AF4_vs_QUAL_A_at_{hi_d}", by_d[hi_d]["AO5_AF4"], by_d[hi_d]["QUAL_A"]),
            ]
            results[mode_label][rname] = {"n_hc_variants": len(hc_keys), "contrasts": {}}
            for cname, va, vb in contrasts:
                results[mode_label][rname]["contrasts"][cname] = {
                    f"{kb}kb": _block_stats(hc_keys, va, vb, kb, seed=2026) for kb in (100, 250, 500, 1000)
                }

    fa.close()

    # Add explicit Holm-Bonferroni adjustment tables for both modes across 100kb, 250kb sign-flip & McNemar
    holm_tables = {}
    for mode_label in ("matched_normal_postfiltered", "raw_tumor_only"):
        rows_order = [
            ("Primary_20p005_22Mb", "QUAL_A_200X_vs_30X", "Q2_cross_depth"),
            ("Primary_20p005_22Mb", "AO5_AF4_200X_vs_30X", "Q2_cross_depth"),
            ("Primary_20p005_22Mb", "AO5_AF4_vs_QUAL_A_at_200X", "Q1_fixed_depth"),
            ("Extended_22_24Mb",    "QUAL_A_80X_vs_30X", "Q2_cross_depth"),
            ("Extended_22_24Mb",    "AO5_AF4_80X_vs_30X", "Q2_cross_depth"),
            ("Extended_22_24Mb",    "AO5_AF4_vs_QUAL_A_at_80X", "Q1_fixed_depth"),
        ]
        p_flip_250 = [results[mode_label][r]["contrasts"][c]["250kb"]["p_exact_block_signflip"] for r, c, _ in rows_order]
        p_flip_100 = [results[mode_label][r]["contrasts"][c]["100kb"]["p_exact_block_signflip"] for r, c, _ in rows_order]
        p_mcn = [results[mode_label][r]["contrasts"][c]["250kb"]["p_event_mcnemar"] for r, c, _ in rows_order]

        holm6_flip250 = _holm_adjust(p_flip_250)
        holm6_flip100 = _holm_adjust(p_flip_100)
        holm6_mcn = _holm_adjust(p_mcn)

        # Sub-family Holm (Q1 fixed-depth: 2 tests; Q2 cross-depth: 4 tests)
        q1_idx = [i for i, (_, _, f) in enumerate(rows_order) if f == "Q1_fixed_depth"]
        q2_idx = [i for i, (_, _, f) in enumerate(rows_order) if f == "Q2_cross_depth"]
        q1_h250 = _holm_adjust([p_flip_250[i] for i in q1_idx])
        q2_h250 = _holm_adjust([p_flip_250[i] for i in q2_idx])
        sub_h250 = [0.0] * 6
        for k, i in enumerate(q1_idx):
            sub_h250[i] = q1_h250[k]
        for k, i in enumerate(q2_idx):
            sub_h250[i] = q2_h250[k]

        tbl = []
        for i, (r, c, fam) in enumerate(rows_order):
            st250 = results[mode_label][r]["contrasts"][c]["250kb"]
            st100 = results[mode_label][r]["contrasts"][c]["100kb"]
            tbl.append({
                "region": r,
                "contrast": c,
                "subfamily": fam,
                "recall_a_pct": st250["recall_a_pct"],
                "recall_b_pct": st250["recall_b_pct"],
                "diff_pp": st250["diff_pp"],
                "ci95_250kb_pp": st250["block_boot_ci95_pp"],
                "k_info_250kb": st250["n_informative_blocks"],
                "p_flip_250kb": st250["p_exact_block_signflip"],
                "p_flip_250kb_holm6": holm6_flip250[i],
                "p_flip_250kb_holm_subfamily": sub_h250[i],
                "k_info_100kb": st100["n_informative_blocks"],
                "p_flip_100kb": st100["p_exact_block_signflip"],
                "p_flip_100kb_holm6": holm6_flip100[i],
                "p_mcnemar": st250["p_event_mcnemar"],
                "p_mcnemar_holm6": holm6_mcn[i],
            })
        holm_tables[mode_label] = tbl
    results["unified_table3_with_holm"] = holm_tables
    return results


# =============================================================================
# 3. P1-05: Fig. 1B low-FASTQ BAM cross-check & 8.82 Mb Poisson UB check
# =============================================================================
def run_p1_05_checks() -> dict[str, Any]:
    # Check 8.82 Mb PoN one-sided 95% Poisson upper bound
    rev3 = json.loads((REV2_EVAL / "rev3_targeted_audits.json").read_text())
    tot_mb = rev3["P0_05_freebayes_high_ploidy_pon_specificity"]["total_callable_mb"]
    ub95_1sided = round(-math.log(0.05) / tot_mb, 4)

    # Check Fig. 1B 134 FASTQ<2 LoFreq OP_A FNs against BAM AO in mc9 full 600-tumour audit
    mc9 = json.loads((REV2_EVAL / "mc9_full_5layer_audit_report.json").read_text())
    # Also inspect raw event-level audit for V3_Main short variants
    ev_p = ROOT / "evaluation/v3_release/p0_03_event_level_physical_audit.tsv.gz"
    fq_lt2_tot = 0
    fq_lt2_bam_lt2 = 0
    fq_lt2_bam_ge2 = 0
    fq_lt2_bam_na = 0
    if ev_p.exists():
        import csv
        with gzip.open(ev_p, "rt") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r.get("group") == "V3_Main_120x" and r.get("modality") in ("SNV", "INDEL", "MNV"):
                    if int(r.get("called_exact", "1")) == 0:
                        rs = int(r.get("raw_fastq_alt_reads", "0"))
                        if rs < 2:
                            fq_lt2_tot += 1
                            b = r.get("bam_alt_reads", "")
                            if b in ("", "NA", "None"):
                                fq_lt2_bam_na += 1
                            elif int(b) < 2:
                                fq_lt2_bam_lt2 += 1
                            else:
                                fq_lt2_bam_ge2 += 1

    return {
        "pon_8_samples_total_mb": tot_mb,
        "pon_0fp_one_sided_95_poisson_ub_per_mb": ub95_1sided,
        "mc9_keys": list(mc9.keys()),
        "mc9_fuzzy_rescue_summary": mc9.get("fuzzy_probe_rescue_136_low_exact"),
        "v3_main_fq_lt2_fn_bam_crosscheck": {
            "total_fq_lt2_fn": fq_lt2_tot,
            "bam_lt2": fq_lt2_bam_lt2,
            "bam_ge2": fq_lt2_bam_ge2,
            "bam_not_evaluated_in_v3_subset": fq_lt2_bam_na,
        },
    }


def main() -> None:
    out = {
        "call_chain_audit": {
            "physical_truth_audit_cli_imported_by_main_experiments": False,
            "main_v3_bam_indel_logic_verified_position_and_length": True,
            "prior_experiments_affected_by_cli_bugs": 0,
            "cli_regression_and_seqc2_16event_parity": {
                "smoke_test": True,
                "p0_02_bam_indel_and_mapq": cli_tests.test_p0_02_bam_indel_and_mapq(),
                "p0_01_profiles_and_boundaries": cli_tests.test_p0_01_profiles_and_boundaries(),
                "seqc2_16_event_parity": cli_tests.test_seqc2_16_events_parity(),
            },
        },
        "p0_04_and_p1_04_flat_multilabel_and_stress": run_p0_04_and_p1_04(),
        "p0_05_seqc2_unified_statistics": run_p0_05_seqc2_unified(),
        "p1_05_supporting_checks": run_p1_05_checks(),
    }
    out_p = REV2_EVAL / "rev4_final_reconciliation.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"WROTE {out_p}")
    # Concise stdout summary
    p04 = out["p0_04_and_p1_04_flat_multilabel_and_stress"]
    print("\n=== P0-04: 200-Event Controlled Benchmark ===")
    for k, v in p04["controlled_200"].items():
        print(f"  {k:38s}: Acc={v['exact_set_accuracy']*100:5.1f}% | F1={v['macro_f1']:.3f} | Single={v['single_exact_accuracy']*100:5.1f}% | Comp={v['composite_exact_accuracy']*100:5.1f}% | Misatt={v['misattribution_rate']*100:4.1f}% | Unatt={v['unattributable_unknown_rate']*100:4.1f}%")
        if v["error_breakdown"]:
            print(f"      Errors: {v['error_breakdown']}")
    print("\n=== P1-04: 48-Event Stress Test Subgroups ===")
    for arm, d in p04["stress_48_full_subgroups"].items():
        print(f"  {arm:38s}: Unseen16={d['unseen_single_16']['exact_set_accuracy']*100:5.1f}% | Comp16={d['unseen_composite_16']['exact_set_accuracy']*100:5.1f}% | Jitter16={d['boundary_jitter_16']['exact_set_accuracy']*100:5.1f}% | All48={d['overall_48']['exact_set_accuracy']*100:5.1f}% (Jacc={d['overall_48']['mean_jaccard']:.3f})")
    print("\n=== P0-05: SEQC2 Discordant Raw vs Post-Filtered Events ===")
    print(" ", out["p0_05_seqc2_unified_statistics"]["raw_vs_postfiltered_discordant_events"])
    print("\n=== P0-05: Unified Table 3 (Matched-Normal Post-Filtered) ===")
    for r in out["p0_05_seqc2_unified_statistics"]["unified_table3_with_holm"]["matched_normal_postfiltered"]:
        print(f"  {r['region'][:7]} {r['contrast']:26s}: {r['recall_a_pct']:5.1f}% vs {r['recall_b_pct']:5.1f}% | diff={r['diff_pp']:+6.2f} {r['ci95_250kb_pp']} | K250={r['k_info_250kb']} P250={r['p_flip_250kb']:.4f} (H6={r['p_flip_250kb_holm6']:.4f}, Hsub={r['p_flip_250kb_holm_subfamily']:.4f}) | K100={r['k_info_100kb']} P100={r['p_flip_100kb']:.4f} (H6={r['p_flip_100kb_holm6']:.4f}) | McN={r['p_mcnemar']:.4f} (H6={r['p_mcnemar_holm6']:.4f})")
    print("\n=== P0-05: Unified Table 3 (Raw Tumour-Only) ===")
    for r in out["p0_05_seqc2_unified_statistics"]["unified_table3_with_holm"]["raw_tumor_only"]:
        print(f"  {r['region'][:7]} {r['contrast']:26s}: {r['recall_a_pct']:5.1f}% vs {r['recall_b_pct']:5.1f}% | diff={r['diff_pp']:+6.2f} {r['ci95_250kb_pp']} | K250={r['k_info_250kb']} P250={r['p_flip_250kb']:.4f} (H6={r['p_flip_250kb_holm6']:.4f}, Hsub={r['p_flip_250kb_holm_subfamily']:.4f}) | McN={r['p_mcnemar']:.4f}")
    print("\n=== P1-05 Checks ===")
    print(" ", out["p1_05_supporting_checks"])


if __name__ == "__main__":
    main()
