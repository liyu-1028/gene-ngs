#!/usr/bin/env python3
"""Post-hoc diagnostic: FreeBayes --pooled-continuous Diploid-QUAL Paradox vs AO/AF calibration.

Directly audits whether low-VAF somatic variants (and exact MNVs) are physically emitted
by FreeBayes --pooled-continuous with QUAL=0.0, and computes AO+AF specificity-matched
operating points + AO-ranked PR curve on existing checkpoints (zero re-calling).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.nargab.analyze_all_experiments import (
    CKPT_MM2_FB,
    EVAL_DIR,
    build_full_1248_tasks,
    direct_standardize,
    evaluate_cohort_short_variants,
    load_p0_03_fastq_support,
    load_truth_normalized,
    poisson_bounds,
)


def main() -> None:
    tasks = build_full_1248_tasks()
    truth_map = load_truth_normalized(tasks)
    p0_03_map = load_p0_03_fastq_support()

    v3_main = [t for t in tasks if t["group"] == "V3_Main_120x"]
    real_dir = [t for t in tasks if t["group"] == "RealPaired_Direct"]
    neg_all = [t for t in tasks if t["group"] != "RealPaired_V3Schema" and len(t["mutations"]) == 0]
    neg_75 = [t for t in neg_all if not t["group"].startswith("StressGrid_")]
    grid_neg_rep = {}
    for t in neg_all:
        if t["group"].startswith("StressGrid_"):
            bid = t.get("grid_base_id", t["sample_id"])
            if bid not in grid_neg_rep or (t["target_depth"], t["purity"]) > (grid_neg_rep[bid]["target_depth"], grid_neg_rep[bid]["purity"]):
                grid_neg_rep[bid] = t
    neg_81 = neg_75 + list(grid_neg_rep.values())

    # 1. Sweep AO thresholds on the 129 negative controls at AF>=4% and AF>=2% (ignoring diploid QUAL!)
    neg_calls_by_sid = {
        t["sample_id"]: json.loads((CKPT_MM2_FB / f"{t['sample_id']}.json").read_text())["calls"]
        for t in neg_all
    }
    ao_sweep = {}
    for af_lbl, af_min in (("AF_ge_4pct", 0.04), ("AF_ge_2pct", 0.02)):
        ao_sweep[af_lbl] = {}
        for ao_min in (2, 3, 4, 5, 6, 7):
            def _eval(scope):
                bp = sum(int(t["core_bp"]) for t in scope)
                k = sum(sum(1 for c in neg_calls_by_sid[t["sample_id"]] if c["af"] >= af_min and c["ao"] >= ao_min) for t in scope)
                return {"n_runs": len(scope), **poisson_bounds(k, bp)}
            ao_sweep[af_lbl][f"AO_ge_{ao_min}"] = {
                "all_129": _eval(neg_all),
                "unique_81": _eval(neg_81),
                "non_grid_75": _eval(neg_75),
            }

    print("=== FreeBayes --pooled-continuous AO+AF Negative-Control Sweep (QUAL ignored) ===")
    for af_lbl, d in ao_sweep.items():
        print(f"  {af_lbl}:")
        for k, v in d.items():
            s129 = v["all_129"]
            s75 = v["non_grid_75"]
            print(f"    {k}: 129-run FP={s129['fp']} ({s129['fpr_per_mb']}/Mb, 2s-U95={s129['garwood_two_sided95_upper_per_mb']}) | 75-run FP={s75['fp']} ({s75['fpr_per_mb']}/Mb)")

    # 2. Evaluate FreeBayes under AO-calibrated somatic rules (e.g., AO>=4 AF>=4%, AO>=5 AF>=2%, and AO>=4 AF>=2%)
    ao_ops = {
        "AO4_AF4": lambda c: c["ao"] >= 4 and c["af"] >= 0.04,
        "AO5_AF4": lambda c: c["ao"] >= 5 and c["af"] >= 0.04,
        "AO4_AF2": lambda c: c["ao"] >= 4 and c["af"] >= 0.02,
        "AO5_AF2": lambda c: c["ao"] >= 5 and c["af"] >= 0.02,
        "AO6_AF2": lambda c: c["ao"] >= 6 and c["af"] >= 0.02,
        "QUAL_gt0_or_AO5_AF4": lambda c: (c["qual"] >= 0.0101 or c["ao"] >= 5) and c["af"] >= 0.04,
        "QUAL_gt0_or_AO6_AF2": lambda c: (c["qual"] >= 0.0101 or c["ao"] >= 6) and c["af"] >= 0.02,
    }
    res_ops = {}
    std_ops = {}
    print("\n=== FreeBayes --pooled-continuous AO+AF Performance on V3_Main_120x & RealPaired_Direct ===")
    for oname, pred in ao_ops.items():
        m_res, m_df = evaluate_cohort_short_variants(v3_main, CKPT_MM2_FB, truth_map, p0_03_map, pred)
        r_res, r_df = evaluate_cohort_short_variants(real_dir, CKPT_MM2_FB, truth_map, p0_03_map, pred)
        res_ops[oname] = {"V3_Main_120x": m_res, "RealPaired_Direct": r_res}
        std_ops[oname] = direct_standardize(m_df, r_df, "exact")
        mov = m_res["overall"]
        rov = r_res["overall"]
        mbc = m_res["by_class"]
        print(
            f"  {oname:20s} | V3: ex={mov['exact']['rate']:.4f} prec={mov['precision_exact']:.5f} fp={mov['total_fp_exact']:3d} "
            f"MNV_ex={mbc['MNV']['exact']['tp']}/{mbc['MNV']['exact']['n']}({mbc['MNV']['exact']['rate']:.4f}) "
            f"SNV={mbc['SNV']['exact']['rate']:.4f} DEL>5={mbc['DEL_gt5bp']['exact']['rate']:.4f} INS<=5={mbc['INS_1_5bp']['exact']['rate']:.4f} "
            f"| Real: ex={rov['exact']['rate']:.4f} prec={rov['precision_exact']:.5f} | Std V3->Real={std_ops[oname]['v3_standardized_to_real']:.4f}"
        )

    # 3. StressGrid under AO5_AF4 & AO6_AF2 vs QUAL-based (proves Diploid-QUAL paradox!)
    grid_ao = {}
    print("\n=== FreeBayes StressGrid: AO5_AF4 vs AO6_AF2 (vs QUAL-based depth inversion) ===")
    for oname in ("QUAL_gt0_or_AO5_AF4", "QUAL_gt0_or_AO6_AF2", "AO5_AF4", "AO5_AF2"):
        grid_ao[oname] = {}
        pred = ao_ops[oname]
        for pur in (0.10, 0.25, 0.60):
            for dep in (30, 80, 180):
                gk = f"StressGrid_p{pur:.2f}_d{dep}x"
                gt = [t for t in tasks if t["group"] == gk]
                g_res, _ = evaluate_cohort_short_variants(gt, CKPT_MM2_FB, truth_map, p0_03_map, pred)
                grid_ao[oname][gk] = g_res["overall"]
    for pur in (0.10, 0.25, 0.60):
        for dep in (30, 80, 180):
            gk = f"StressGrid_p{pur:.2f}_d{dep}x"
            a = grid_ao["QUAL_gt0_or_AO5_AF4"][gk]
            b = grid_ao["QUAL_gt0_or_AO6_AF2"][gk]
            c = grid_ao["AO5_AF2"][gk]
            print(f"  {gk:22s} | Q|AO5_AF4={a['exact']['rate']:.4f}(p={a['precision_exact']:.4f}) | Q|AO6_AF2={b['exact']['rate']:.4f}(p={b['precision_exact']:.4f}) | AO5_AF2={c['exact']['rate']:.4f}(p={c['precision_exact']:.4f})")

    out = {
        "note": "Post-hoc audit of FreeBayes v1.3.10 --pooled-continuous Diploid-QUAL Paradox vs AO+AF somatic calibration.",
        "neg_control_ao_sweep": ao_sweep,
        "ao_calibrated_results": res_ops,
        "ao_covariate_standardization": std_ops,
        "ao_stress_grid": grid_ao,
    }
    out_p = EVAL_DIR / "exp_a_freebayes_qual_vs_ao_audit.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
