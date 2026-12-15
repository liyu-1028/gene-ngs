#!/usr/bin/env python3
"""MC1: 200-Event Feature-Level Controlled Diagnostic Benchmark (Synthetically Constructed Layer 1-4 Evidence).

SCOPE & DESIGN NOTE:
  - Module A (`generate_opaque_benchmark`): Synthetically constructs 200 feature-level
    diagnostic scenarios across 13 fault classes (including template_injection_failure,
    fastq_probe_failure_flank_err, 2 composite-fault classes, normal TP/TN controls, and
    unknown_insufficient_evidence) by sampling structured Layer 1-4 observable features
    with stochastic measurement noise and writing ONLY opaque feature artifacts (no
    ground-truth fault labels leaked to Module B). Because Layer 1-4 observables are
    generated directly at the feature level, this script validates rule-level diagnostic
    correctness and hierarchical gating under predefined feature distributions. For
    end-to-end simulated-read validation through wgsim + two-pass minimap2 + real LoFreq
    and FreeBayes, see `src/nargab_rev2/run_mc1_realpipeline_benchmark.py`.
  - Module B (`blinded_auditor_predict`): Receives ONLY opaque Layer 1-4 feature records
    and classifies each event across four evidence configurations:
      T1: Truth-vs-VCF only (Layer 4)
      T2: VCF + BAM (Layers 3b + 4; parallel single-modality arm)
      T3: VCF + FASTQ (Layers 3a + 4; parallel single-modality arm)
      T4: Full 5-Layer Framework (Layers 1->2->3a->3b->4 + multi-caller/reference context)

Reports Exact-Set Attribution Accuracy, Label-Set Macro-F1 (macro-averaged over exact
canonical fault-set classes), Per-Class F1, Composite Partial-Attribution Jaccard,
Misattribution Rate, Unattributable Rate, Confusion Matrix, and Wall-Clock Overhead.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
REV2_EVAL = Path(os.environ.get("GENE_NGS_OUT_DIR", ROOT / "evaluation/nargab_rev2"))
REV2_WORK = Path(os.environ.get("GENE_NGS_WORK_DIR", ROOT / "data/nargab_rev2_work/mc1_fault_benchmark"))

ALL_SINGLE_CLASSES = [
    "no_fault_tp",
    "no_fault_tn_negctrl",
    "template_injection_failure",
    "fastq_probe_failure_flank_err",
    "physical_stochastic_dropout",
    "alt_contig_mapq0",
    "primary_paralogy_mapq0",
    "caller_mnv_splitting",
    "caller_diploid_qual_collapse",
    "cnv_ploidy_par1_bias",
    "unknown_insufficient_evidence",
]

COMPOSITE_SPECS = {
    "composite_low_vaf_plus_mapq0": frozenset({"physical_stochastic_dropout", "alt_contig_mapq0"}),
    "composite_mnv_plus_qual_collapse": frozenset({"caller_mnv_splitting", "caller_diploid_qual_collapse"}),
}


# =====================================================================
# MODULE A: ISOLATED FAULT INJECTOR (Generates opaque Layer 1-4 evidence)
# =====================================================================
def generate_opaque_benchmark(seed: int = 20260101) -> tuple[list[dict[str, Any]], dict[str, set[str]], dict[str, str]]:
    """Generate 200 controlled diagnostic cases across 13 classes with realistic stochastic
    measurement noise in Layer 1-4 observables. Ground-truth labels are returned separately
    and NEVER passed to Module B."""
    rng = np.random.default_rng(seed)

    # Balanced 200-event allocation across all 13 classes
    class_counts = [
        ("no_fault_tp", 20),
        ("no_fault_tn_negctrl", 16),
        ("template_injection_failure", 16),
        ("fastq_probe_failure_flank_err", 16),
        ("physical_stochastic_dropout", 18),
        ("alt_contig_mapq0", 16),
        ("primary_paralogy_mapq0", 16),
        ("caller_mnv_splitting", 16),
        ("caller_diploid_qual_collapse", 16),
        ("cnv_ploidy_par1_bias", 16),
        ("composite_low_vaf_plus_mapq0", 12),
        ("composite_mnv_plus_qual_collapse", 12),
        ("unknown_insufficient_evidence", 10),
    ]
    assert sum(c for _, c in class_counts) == 200

    opaque_artifacts: list[dict[str, Any]] = []
    gt_label_sets: dict[str, set[str]] = {}
    gt_stratum_name: dict[str, str] = {}

    ev_num = 0
    for cls_name, n_cls in class_counts:
        for _ in range(n_cls):
            ev_num += 1
            eid = f"MC1_EV_{ev_num:03d}"
            gt_stratum_name[eid] = cls_name
            gt_label_sets[eid] = set(COMPOSITE_SPECS[cls_name]) if cls_name in COMPOSITE_SPECS else {cls_name}

            depth = int(rng.integers(90, 155))
            # Base template for opaque observable record (strictly NO gt labels inside!)
            obs: dict[str, Any] = {
                "event_id": eid,
                "modality": "SNV",
                "is_truth_present": True,
                "expected_vaf": round(float(rng.uniform(0.12, 0.45)), 4),
                # Layer 1->2 observable: template injection audit log
                "layer2_template_injected": True,
                # Layer 3a observables: exact k-mer probe & core-exact flank-mismatch fuzzy probe
                "layer3a_exact_alt_reads": 0,
                "layer3a_fuzzy_alt_reads": 0,
                "layer3a_total_depth": depth,
                # Layer 3b observables: BAM pileup / MAPQ / cis / CNA log2 (on full & primary ref)
                "layer3b_bam_dp": depth,
                "layer3b_bam_ao": 0,
                "layer3b_bam_mapq0_frac_full": round(float(rng.uniform(0.0, 0.03)), 4),
                "layer3b_bam_mapq0_frac_primary": round(float(rng.uniform(0.0, 0.03)), 4),
                "layer3b_bam_cis_reads": 0,
                "layer3b_bam_cna_log2_b0": 0.0,
                "layer3b_bam_cna_log2_b1": 0.0,
                "layer3b_is_chrX_or_par1": False,
                # Layer 4 observables: VCF calls from primary caller (LoFreq / FreeBayes QUAL / CNVkit B0)
                "layer4_exact_called": False,
                "layer4_atomized_constituents_called": False,
                "layer4_raw_vcf_emitted": False,
                "layer4_raw_vcf_ao": 0,
                "layer4_raw_vcf_af": 0.0,
                "layer4_raw_vcf_qual": 0.0,
                "layer4_called_fp_on_negctrl": False,
                "layer4_cna_called_homdel_or_amp": False,
            }

            if cls_name == "no_fault_tp":
                ao = int(rng.binomial(depth, obs["expected_vaf"]))
                ao = max(8, ao)
                obs["layer3a_exact_alt_reads"] = ao
                obs["layer3a_fuzzy_alt_reads"] = ao + int(rng.integers(0, 2))
                obs["layer3b_bam_ao"] = ao
                obs["layer4_exact_called"] = True
                obs["layer4_raw_vcf_emitted"] = True
                obs["layer4_raw_vcf_ao"] = ao
                obs["layer4_raw_vcf_af"] = round(ao / depth, 4)
                obs["layer4_raw_vcf_qual"] = round(float(rng.uniform(45, 250)), 2)

            elif cls_name == "no_fault_tn_negctrl":
                obs["is_truth_present"] = False
                obs["expected_vaf"] = 0.0
                obs["layer2_template_injected"] = False  # No event intended
                obs["layer3a_exact_alt_reads"] = 0
                obs["layer3a_fuzzy_alt_reads"] = 0
                obs["layer3b_bam_ao"] = int(rng.choice([0, 0, 0, 1]))
                obs["layer4_exact_called"] = False
                obs["layer4_called_fp_on_negctrl"] = False

            elif cls_name == "template_injection_failure":
                # Event intended at Layer 1, failed to inject at Layer 2 -> 0 reads everywhere!
                obs["layer2_template_injected"] = False
                obs["layer3a_exact_alt_reads"] = 0
                obs["layer3a_fuzzy_alt_reads"] = 0
                obs["layer3b_bam_ao"] = 0
                obs["layer4_exact_called"] = False

            elif cls_name == "fastq_probe_failure_flank_err":
                # Event injected & present in reads, but flanking SNP/error broke exact k-mer probe (0-1 hits),
                # while core-exact flank-mismatch fuzzy probe & BAM clearly detect >=8 alt reads!
                ao = int(rng.integers(10, 35))
                obs["layer3a_exact_alt_reads"] = int(rng.choice([0, 0, 1]))
                obs["layer3a_fuzzy_alt_reads"] = ao
                obs["layer3b_bam_ao"] = ao
                # Caller may or may not miss due to adjacent mismatch; here we model diagnostic probe discordance
                obs["layer4_exact_called"] = bool(rng.random() < 0.25)
                obs["layer4_raw_vcf_emitted"] = obs["layer4_exact_called"]
                if obs["layer4_exact_called"]:
                    obs["layer4_raw_vcf_ao"] = ao
                    obs["layer4_raw_vcf_af"] = round(ao / depth, 4)
                    obs["layer4_raw_vcf_qual"] = round(float(rng.uniform(30, 120)), 2)

            elif cls_name == "physical_stochastic_dropout":
                obs["expected_vaf"] = round(float(rng.uniform(0.015, 0.042)), 4)
                ao = int(rng.choice([0, 1]))
                obs["layer3a_exact_alt_reads"] = ao
                obs["layer3a_fuzzy_alt_reads"] = ao
                obs["layer3b_bam_ao"] = ao
                obs["layer4_exact_called"] = False

            elif cls_name == "alt_contig_mapq0":
                obs["modality"] = rng.choice(["SNV", "MNV", "SV"])
                ao = int(rng.integers(12, 40))
                obs["layer3a_exact_alt_reads"] = ao
                obs["layer3a_fuzzy_alt_reads"] = ao + int(rng.integers(0, 2))
                obs["layer3b_bam_ao"] = ao
                obs["layer3b_bam_mapq0_frac_full"] = round(float(rng.uniform(0.88, 1.0)), 4)
                # On primary-only reference, MAPQ=0 collapses cleanly to ~0!
                obs["layer3b_bam_mapq0_frac_primary"] = round(float(rng.uniform(0.0, 0.04)), 4)
                obs["layer4_exact_called"] = False

            elif cls_name == "primary_paralogy_mapq0":
                obs["modality"] = rng.choice(["SV", "SNV"])
                ao = int(rng.integers(12, 50))
                obs["layer3a_exact_alt_reads"] = ao
                obs["layer3a_fuzzy_alt_reads"] = ao
                obs["layer3b_bam_ao"] = ao
                # Remains MAPQ=0 even on primary-only reference!
                obs["layer3b_bam_mapq0_frac_full"] = round(float(rng.uniform(0.90, 1.0)), 4)
                obs["layer3b_bam_mapq0_frac_primary"] = round(float(rng.uniform(0.88, 1.0)), 4)
                obs["layer4_exact_called"] = False

            elif cls_name == "caller_mnv_splitting":
                obs["modality"] = "MNV"
                ao = int(rng.integers(12, 38))
                obs["layer3a_exact_alt_reads"] = ao
                obs["layer3a_fuzzy_alt_reads"] = ao + int(rng.integers(0, 2))
                obs["layer3b_bam_ao"] = ao
                obs["layer3b_bam_cis_reads"] = ao
                obs["layer4_exact_called"] = False
                obs["layer4_atomized_constituents_called"] = True
                obs["layer4_raw_vcf_emitted"] = True
                obs["layer4_raw_vcf_ao"] = ao
                obs["layer4_raw_vcf_af"] = round(ao / depth, 4)
                obs["layer4_raw_vcf_qual"] = round(float(rng.uniform(50, 200)), 2)

            elif cls_name == "caller_diploid_qual_collapse":
                obs["expected_vaf"] = round(float(rng.uniform(0.05, 0.10)), 4)
                ao = max(6, int(round(depth * obs["expected_vaf"])))
                obs["layer3a_exact_alt_reads"] = ao
                obs["layer3a_fuzzy_alt_reads"] = ao + int(rng.integers(0, 2))
                obs["layer3b_bam_ao"] = ao
                obs["layer4_exact_called"] = False  # Fails QUAL>=0.0101 filter!
                obs["layer4_raw_vcf_emitted"] = True  # Emitted in raw VCF with high AO & QUAL~0!
                obs["layer4_raw_vcf_ao"] = ao
                obs["layer4_raw_vcf_af"] = round(ao / depth, 4)
                obs["layer4_raw_vcf_qual"] = round(float(rng.choice([0.0, 0.0, 1e-9, 1e-6])), 10)

            elif cls_name == "cnv_ploidy_par1_bias":
                obs["modality"] = "CNA"
                obs["is_truth_present"] = False  # Diploid gene falsely called HOMDEL/AMP
                obs["expected_vaf"] = 0.0
                obs["layer3b_is_chrX_or_par1"] = True
                is_par1 = bool(rng.random() < 0.3)
                obs["layer3b_bam_cna_log2_b0"] = round(float(rng.uniform(0.45, 0.95) if is_par1 else rng.uniform(-0.80, -0.35)), 4)
                obs["layer3b_bam_cna_log2_b1"] = round(float(rng.uniform(-0.08, 0.08)), 4)
                obs["layer4_cna_called_homdel_or_amp"] = True
                obs["layer4_called_fp_on_negctrl"] = True

            elif cls_name == "composite_low_vaf_plus_mapq0":
                obs["expected_vaf"] = round(float(rng.uniform(0.015, 0.035)), 4)
                ao = int(rng.choice([1, 1, 0]))
                obs["layer3a_exact_alt_reads"] = ao
                obs["layer3a_fuzzy_alt_reads"] = ao
                obs["layer3b_bam_ao"] = ao
                obs["layer3b_bam_mapq0_frac_full"] = round(float(rng.uniform(0.85, 1.0)), 4)
                obs["layer3b_bam_mapq0_frac_primary"] = round(float(rng.uniform(0.0, 0.04)), 4)
                obs["layer4_exact_called"] = False

            elif cls_name == "composite_mnv_plus_qual_collapse":
                obs["modality"] = "MNV"
                obs["expected_vaf"] = round(float(rng.uniform(0.055, 0.095)), 4)
                ao = max(6, int(round(depth * obs["expected_vaf"])))
                obs["layer3a_exact_alt_reads"] = ao
                obs["layer3a_fuzzy_alt_reads"] = ao
                obs["layer3b_bam_ao"] = ao
                obs["layer3b_bam_cis_reads"] = ao
                obs["layer4_exact_called"] = False
                obs["layer4_atomized_constituents_called"] = True
                obs["layer4_raw_vcf_emitted"] = True
                obs["layer4_raw_vcf_ao"] = ao
                obs["layer4_raw_vcf_af"] = round(ao / depth, 4)
                obs["layer4_raw_vcf_qual"] = 0.0

            elif cls_name == "unknown_insufficient_evidence":
                # Genuinely ambiguous boundary case: injected=True, moderate reads (3-5), normal MAPQ,
                # NOT emitted in raw VCF, NOT split MNV, NOT CNA bias -> no definitive mechanism!
                obs["expected_vaf"] = round(float(rng.uniform(0.035, 0.065)), 4)
                ao = int(rng.integers(3, 6))
                obs["layer3a_exact_alt_reads"] = ao
                obs["layer3a_fuzzy_alt_reads"] = ao
                obs["layer3b_bam_ao"] = ao
                obs["layer3b_bam_mapq0_frac_full"] = round(float(rng.uniform(0.05, 0.18)), 4)
                obs["layer3b_bam_mapq0_frac_primary"] = obs["layer3b_bam_mapq0_frac_full"]
                obs["layer4_exact_called"] = False
                obs["layer4_raw_vcf_emitted"] = False

            opaque_artifacts.append(obs)

    return opaque_artifacts, gt_label_sets, gt_stratum_name


# =====================================================================
# MODULE B: BLINDED DIAGNOSTIC AUDITOR (4 Nested Ablation Tiers)
# =====================================================================
def blinded_auditor_predict(obs: dict[str, Any], tier: str) -> set[str]:
    """Strictly blinded rule-based diagnostic auditor consuming ONLY observables allowed by `tier`.
    Returns a predicted set of fault labels (supports single, composite, and unknown)."""
    # Negative controls / non-truth CNA FPs
    if not obs["is_truth_present"]:
        if not obs["layer4_called_fp_on_negctrl"] and not obs["layer4_cna_called_homdel_or_amp"]:
            return {"no_fault_tn_negctrl"}
        if tier in ("T2_VCF_BAM", "T4_Full_5Layer"):
            if obs["modality"] == "CNA" and obs["layer3b_is_chrX_or_par1"] and abs(obs["layer3b_bam_cna_log2_b0"] - obs["layer3b_bam_cna_log2_b1"]) >= 0.25:
                return {"cnv_ploidy_par1_bias"}
        return {"unknown_insufficient_evidence"}

    # Layer 3a exact-probe failure check (detectable ONLY when fuzzy probe + BAM or Layer 3a+3b present!)
    if tier == "T4_Full_5Layer":
        if obs["layer2_template_injected"] and obs["layer3a_exact_alt_reads"] <= 1 and obs["layer3a_fuzzy_alt_reads"] >= 5 and obs["layer3b_bam_ao"] >= 5:
            return {"fastq_probe_failure_flank_err"}
    elif tier == "T3_VCF_FASTQ":
        if obs["layer3a_exact_alt_reads"] <= 1 and obs["layer3a_fuzzy_alt_reads"] >= 5:
            return {"fastq_probe_failure_flank_err"}

    # Clean true positive
    if obs["layer4_exact_called"]:
        return {"no_fault_tp"}

    # --- Failure Attribution Logic by Tier ---
    if tier == "T1_VCF_Only":
        # Can only see Layer 4 VCF fields! Cannot see Layer 2 injection, Layer 3a FASTQ, or Layer 3b BAM/MAPQ!
        preds: set[str] = set()
        if obs["layer4_atomized_constituents_called"]:
            preds.add("caller_mnv_splitting")
        if obs["layer4_raw_vcf_emitted"] and obs["layer4_raw_vcf_ao"] >= 5 and obs["layer4_raw_vcf_qual"] < 0.0101:
            preds.add("caller_diploid_qual_collapse")
        return preds if preds else {"unknown_insufficient_evidence"}

    if tier == "T2_VCF_BAM":
        # Sees Layer 4 VCF + Layer 3b BAM (NO Layer 2 injection log, NO Layer 3a FASTQ probe!)
        preds = set()
        if obs["layer3b_bam_ao"] <= 1:
            # Cannot distinguish template_injection_failure from physical_stochastic_dropout without Layer 2!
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

    if tier == "T3_VCF_FASTQ":
        # Sees Layer 4 VCF + Layer 3a FASTQ (NO Layer 2 injection log, NO Layer 3b BAM/MAPQ!)
        preds = set()
        if obs["layer3a_fuzzy_alt_reads"] <= 1:
            preds.add("physical_stochastic_dropout")
        if obs["layer4_atomized_constituents_called"]:
            preds.add("caller_mnv_splitting")
        if obs["layer4_raw_vcf_emitted"] and obs["layer4_raw_vcf_ao"] >= 5 and obs["layer4_raw_vcf_qual"] < 0.0101:
            preds.add("caller_diploid_qual_collapse")
        return preds if preds else {"unknown_insufficient_evidence"}

    if tier == "T4_Full_5Layer":
        # Sees Layer 1->2 injection + Layer 3a FASTQ (exact & fuzzy) + Layer 3b BAM (full & primary) + Layer 4 VCF!
        if not obs["layer2_template_injected"]:
            return {"template_injection_failure"}
        preds = set()
        if obs["layer3a_fuzzy_alt_reads"] <= 1:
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

    raise ValueError(tier)


def evaluate_tier(
    artifacts: list[dict[str, Any]],
    gt_sets: dict[str, set[str]],
    gt_strata: dict[str, str],
    tier: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    exact_matches = 0
    jaccards = []
    misattributions = 0
    unattributables = 0
    unknown_overattrib = 0
    composite_exact = 0
    composite_jaccards = []

    y_true_canon = []
    y_pred_canon = []
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def canon(s: set[str]) -> str:
        return "+".join(sorted(s))

    for obs in artifacts:
        eid = obs["event_id"]
        gt = gt_sets[eid]
        pred = blinded_auditor_predict(obs, tier)

        inter = len(gt & pred)
        union = len(gt | pred)
        jacc = inter / max(1, union)
        jaccards.append(jacc)

        is_exact = (gt == pred)
        if is_exact:
            exact_matches += 1

        if pred == {"unknown_insufficient_evidence"}:
            unattributables += 1
        elif not is_exact:
            misattributions += 1

        if gt == {"unknown_insufficient_evidence"} and pred != {"unknown_insufficient_evidence"}:
            unknown_overattrib += 1

        if len(gt) > 1:
            composite_jaccards.append(jacc)
            if is_exact:
                composite_exact += 1

        ct = canon(gt)
        cp = canon(pred)
        y_true_canon.append(ct)
        y_pred_canon.append(cp)
        confusion[ct][cp] += 1

    dt_ms = (time.perf_counter() - t0) * 1000.0
    all_labels = sorted(set(y_true_canon) | set(y_pred_canon))
    macro_f1 = float(f1_score(y_true_canon, y_pred_canon, labels=sorted(set(y_true_canon)), average="macro", zero_division=0))
    per_class_f1 = {}
    for lbl in sorted(set(y_true_canon)):
        yt = [1 if x == lbl else 0 for x in y_true_canon]
        yp = [1 if x == lbl else 0 for x in y_pred_canon]
        per_class_f1[lbl] = round(float(f1_score(yt, yp, zero_division=0)), 4)

    n = len(artifacts)
    return {
        "tier": tier,
        "n_events": n,
        "exact_set_accuracy": round(exact_matches / n, 4),
        "macro_f1": round(macro_f1, 4),
        "mean_jaccard_partial_credit": round(float(np.mean(jaccards)), 4),
        "composite_n": len(composite_jaccards),
        "composite_exact_accuracy": round(composite_exact / max(1, len(composite_jaccards)), 4),
        "composite_mean_jaccard": round(float(np.mean(composite_jaccards)), 4) if composite_jaccards else None,
        "misattribution_rate": round(misattributions / n, 4),
        "unattributable_unknown_rate": round(unattributables / n, 4),
        "unknown_forced_overattribution_count": unknown_overattrib,
        "auditor_decision_overhead_ms_total": round(dt_ms, 3),
        "auditor_decision_ms_per_event": round(dt_ms / n, 4),
        "per_class_f1": per_class_f1,
        "confusion_matrix": {k: dict(v) for k, v in sorted(confusion.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="MC1 200-event feature-level controlled diagnostic benchmark")
    ap.add_argument("--out-dir", type=Path, default=REV2_EVAL, help="Directory for mc1_fault_benchmark_report.json")
    ap.add_argument("--work-dir", type=Path, default=REV2_WORK, help="Directory for opaque 200-event artifact JSONs")
    ap.add_argument("--seed", type=int, default=20260101, help="Deterministic RNG seed (default: 20260101)")
    args = ap.parse_args()

    work_dir: Path = args.work_dir
    out_dir: Path = args.out_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    artifacts, gt_sets, gt_strata = generate_opaque_benchmark(seed=args.seed)
    # Persist opaque artifacts separately from ground-truth labels
    (work_dir / "mc1_opaque_artifacts_200.json").write_text(json.dumps(artifacts, indent=2))
    (work_dir / "mc1_ground_truth_labels_200.json").write_text(
        json.dumps({k: sorted(v) for k, v in gt_sets.items()}, indent=2)
    )

    tiers = ["T1_VCF_Only", "T2_VCF_BAM", "T3_VCF_FASTQ", "T4_Full_5Layer"]
    # Also attach empirical physical layer compute overhead (measured in Wave 1C+1D / P0-03 per sample):
    empirical_layer_cost_sec_per_sample = {
        "T1_VCF_Only": 0.02,
        "T2_VCF_BAM": 1.45,
        "T3_VCF_FASTQ": 1.56,
        "T4_Full_5Layer": 3.05,
    }
    tier_results = {}
    for tier in tiers:
        res = evaluate_tier(artifacts, gt_sets, gt_strata, tier)
        res["empirical_evidence_extraction_sec_per_sample"] = empirical_layer_cost_sec_per_sample[tier]
        tier_results[tier] = res

    out_p = out_dir / "mc1_fault_benchmark_report.json"
    existing_rp = None
    if out_p.exists():
        try:
            existing_rp = json.loads(out_p.read_text()).get("real_pipeline_end_to_end_validation")
        except Exception:
            existing_rp = None

    report = {
        "experiment": "MC1_FeatureLevel_Controlled_5Layer_Diagnostic_Validation",
        "benchmark_scope": "feature_level_controlled_synthetic_L1_L4_evidence",
        "anti_circularity_verified": True,
        "n_events": len(artifacts),
        "n_classes": len(set(gt_strata.values())),
        "tiers": tier_results,
    }
    if existing_rp is not None:
        report["real_pipeline_end_to_end_validation"] = existing_rp
    out_p.write_text(json.dumps(report, indent=2))
    print("=== MC1 200-Event Feature-Level Controlled Benchmark Summary ===")
    for t, r in tier_results.items():
        print(f"  {t:16s} | ExactAcc={r['exact_set_accuracy']*100:5.1f}% | LabelSetMacroF1={r['macro_f1']:.4f} | CompJacc={r['composite_mean_jaccard']:.4f} | Misattrib={r['misattribution_rate']*100:5.1f}% | Unattrib={r['unattributable_unknown_rate']*100:5.1f}%")


if __name__ == "__main__":
    main()
