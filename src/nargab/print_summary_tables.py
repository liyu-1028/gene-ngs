#!/usr/bin/env python3
"""Print comprehensive diagnostic summaries of Experiments A, B, and C from evaluation/nargab/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

EVAL_DIR = Path(__file__).resolve().parents[2] / "evaluation/nargab"


def main() -> None:
    ea = json.loads((EVAL_DIR / "exp_a_short_variant_benchmark.json").read_text())
    eb = json.loads((EVAL_DIR / "exp_b_cnvkit_causal_intervention.json").read_text())
    ec = json.loads((EVAL_DIR / "exp_c_aligner_and_delly_2x2.json").read_text())
    mnv_df = pd.read_csv(EVAL_DIR / "exp_a_mnv_event_level_comparison.tsv", sep="\t")

    print("=" * 80)
    print("EXP A: V3_Main_120x (n=500, 3,712 variants) & RealPaired_Direct (n=100, 948 variants)")
    print("=" * 80)
    for coh in ("V3_Main_120x", "RealPaired_Direct"):
        print(f"\n--- {coh} ---")
        for op in ("OP_A", "OP_B"):
            d = ea["lofreq_mm2_baseline"][op][coh]
            print(f"LoFreq_mm2   {op:16s} | ex={d['overall_exact']['rate']:.4f} ({d['overall_exact']['tp']}/{d['overall_exact']['n']}) | at={d['overall_constituent']['rate']:.4f} | prec={d['precision']:.5f} fp={d['total_fp']} | r={d['vaf_pearson_r']} mae={d['vaf_mae']}")
        for op in ("ZeroFP_OP_A", "ZeroFP_OP_B", "FPR005_OP_B", "Fixed_Q20_AF4", "Fixed_Q15_AF2"):
            ov = ea["freebayes_mm2_results"][op][coh]["overall"]
            print(f"FreeBayes_mm {op:16s} | ex={ov['exact']['rate']:.4f} ({ov['exact']['tp']}/{ov['exact']['n']}) | at={ov['atomized']['rate']:.4f} | prec_ex={ov['precision_exact']:.5f} fp_ex={ov['total_fp_exact']} | r={ov['vaf_pearson_r']} mae={ov['vaf_mae']}")
        for op in ("PASS_OP_A", "PASS_OP_B", "ZeroFP_PASS_OP_A", "ZeroFP_PASS_OP_B"):
            ov = ea["vardict_mm2_results"][op][coh]["overall"]
            print(f"VarDict_mm2  {op:16s} | ex={ov['exact']['rate']:.4f} ({ov['exact']['tp']}/{ov['exact']['n']}) | at={ov['atomized']['rate']:.4f} | prec_ex={ov['precision_exact']:.5f} fp_ex={ov['total_fp_exact']} | r={ov['vaf_pearson_r']} mae={ov['vaf_mae']}")

    print("\n--- EXP A V3_Main_120x BY SUBCLASS (EXACT RECALL / COND RECALL | RS>=2) ---")
    for cls in ("SNV", "de_novo_SNV", "DEL_1_5bp", "DEL_gt5bp", "INS_1_5bp", "INS_gt5bp", "MNV"):
        lf_a = ea["lofreq_mm2_baseline"]["OP_A"]["V3_Main_120x"]["by_class"][cls]
        lf_b = ea["lofreq_mm2_baseline"]["OP_B"]["V3_Main_120x"]["by_class"][cls]
        fb_a = ea["freebayes_mm2_results"]["ZeroFP_OP_A"]["V3_Main_120x"]["by_class"][cls]
        fb_b = ea["freebayes_mm2_results"]["ZeroFP_OP_B"]["V3_Main_120x"]["by_class"][cls]
        vd_a = ea["vardict_mm2_results"]["ZeroFP_PASS_OP_A"]["V3_Main_120x"]["by_class"][cls]
        vd_b = ea["vardict_mm2_results"]["ZeroFP_PASS_OP_B"]["V3_Main_120x"]["by_class"][cls]
        vd_pb = ea["vardict_mm2_results"]["PASS_OP_B"]["V3_Main_120x"]["by_class"][cls]
        print(
            f"{cls:12s} (n={lf_a['exact']['n']:4d}) | "
            f"LF_A={lf_a['exact']['rate']:.4f}({lf_a['cond_exact_given_rs_ge2']['rate']:.4f}) "
            f"LF_B={lf_b['exact']['rate']:.4f} | "
            f"FB_A={fb_a['exact']['rate']:.4f}({fb_a['cond_exact_given_rs_ge2']['rate']:.4f}) "
            f"FB_B={fb_b['exact']['rate']:.4f} | "
            f"VD_A={vd_a['exact']['rate']:.4f}({vd_a['cond_exact_given_rs_ge2']['rate']:.4f}) "
            f"VD_PB={vd_pb['exact']['rate']:.4f} VD_ZB={vd_b['exact']['rate']:.4f}"
        )

    print("\n--- EXP A V3_Main_120x BY VAF BIN (EXACT) ---")
    for vb in ("<0.05", "0.05-0.10", "0.10-0.20", ">=0.20"):
        fb_a = ea["freebayes_mm2_results"]["ZeroFP_OP_A"]["V3_Main_120x"]["by_vaf_bin"][vb]["exact"]
        fb_b = ea["freebayes_mm2_results"]["ZeroFP_OP_B"]["V3_Main_120x"]["by_vaf_bin"][vb]["exact"]
        vd_a = ea["vardict_mm2_results"]["ZeroFP_PASS_OP_A"]["V3_Main_120x"]["by_vaf_bin"][vb]["exact"]
        vd_pb = ea["vardict_mm2_results"]["PASS_OP_B"]["V3_Main_120x"]["by_vaf_bin"][vb]["exact"]
        print(f"VAF {vb:8s} (n={fb_a['n']:4d}) | FB_A={fb_a['rate']:.4f} FB_B={fb_b['rate']:.4f} | VD_A={vd_a['rate']:.4f} VD_PB={vd_pb['rate']:.4f}")

    print("\n--- EXP A MNV EVENT-LEVEL SUMMARY ---")
    for coh, grp in mnv_df.groupby("cohort"):
        print(f"MNV {coh} (n={len(grp)}, RS>=2={int(grp['layer3a_rs_ge2'].sum())}, BAM_cis={int(grp['layer3b_bam_cis_verified'].fillna(False).sum())}):")
        for col in [c for c in grp.columns if c.startswith(("mm2_", "bwa_"))]:
            print(f"   {col:28s}: {int(grp[col].sum()):3d}/{len(grp)} ({grp[col].mean():.4f})")

    print("\n--- EXP A COVARIATE STANDARDIZATION (V3_Main -> RealPaired_Direct) ---")
    print("FreeBayes:", json.dumps(ea["freebayes_mm2_covariate_standardization"], indent=2))
    print("VarDict:  ", json.dumps(ea["vardict_mm2_covariate_standardization"], indent=2))

    print("\n--- EXP A STRESS GRID 3x3 (LoFreq vs FreeBayes ZeroFP) ---")
    for pur in (0.10, 0.25, 0.60):
        for dep in (30, 80, 180):
            gk = f"StressGrid_p{pur:.2f}_d{dep}x"
            lfa = ea["lofreq_mm2_baseline"]["OP_A"]["StressGrid"][gk]
            lfb = ea["lofreq_mm2_baseline"]["OP_B"]["StressGrid"][gk]
            fba = ea["freebayes_mm2_stress_grid"]["ZeroFP_OP_A"][gk]
            fbb = ea["freebayes_mm2_stress_grid"]["ZeroFP_OP_B"][gk]
            print(
                f"{gk:22s} | LF_A={lfa['constituent']['rate']:.4f}(prec={lfa['precision']:.4f}) LF_B={lfb['constituent']['rate']:.4f} | "
                f"FB_A={fba['exact']['rate']:.4f}(prec={fba['precision_exact']:.4f}) FB_B={fbb['exact']['rate']:.4f}(prec={fbb['precision_exact']:.4f})"
            )

    print("\n" + "=" * 80)
    print("EXP B: CNVkit 3-ARM CAUSAL INTERVENTION")
    print("=" * 80)
    print("PoN 8 normals:", json.dumps(eb["pon_8_normals_self_check"]))
    for coh in ("V3_Main_120x", "RealPaired_Direct"):
        print(f"\n--- {coh} --- CRLF2 PAR1 trap: {eb[coh]['crlf2_par1_chrY_trap']}")
        for arm in ("b0", "b1", "b2"):
            for cls in ("AMP_CN6", "HOMDEL_CN0", "HEMDEL_CN1_LOH"):
                ra = eb[coh][arm]["recall"][cls]["overall"]
                r3 = eb[coh][arm]["recall"][cls]["exons_ge3"]
                rl3 = eb[coh][arm]["recall"][cls]["exons_lt3"]
                rhp = eb[coh][arm]["recall"][cls]["purity_ge025"]
                rlp = eb[coh][arm]["recall"][cls]["purity_lt025"]
                rx = eb[coh][arm]["recall"][cls]["chrX"]
                if cls in eb[coh][arm]["precision"]:
                    pa = eb[coh][arm]["precision"][cls]["overall"]
                    pau = eb[coh][arm]["precision"][cls]["autosome"]
                    px = eb[coh][arm]["precision"][cls]["chrX"]
                    pge3 = eb[coh][arm]["precision"][cls]["exons_ge3"]
                    plt3 = eb[coh][arm]["precision"][cls]["exons_lt3"]
                    pbest = eb[coh][arm]["precision"][cls]["auto_exons_ge3_purity_ge025"]
                    print(
                        f"  {arm} {cls:14s} | Rec={ra['tp']:4d}/{ra['n']:4d}({ra['rate']}) [>=3ex:{r3['rate']} <3ex:{rl3['rate']} p>=.25:{rhp['rate']} p<.25:{rlp['rate']} chrX:{rx['tp']}/{rx['n']}] "
                        f"| PPV_all={pa['PPV']} (dipFP={pa['diploid_FP']}) | PPV_auto={pau['PPV']} (dipFP={pau['diploid_FP']}) | chrX_dipFP={px['diploid_FP']} | PPV_>=3ex={pge3['PPV']} <3ex={plt3['PPV']} best={pbest['PPV']}"
                    )
                else:
                    print(f"  {arm} {cls:14s} | Rec={ra['tp']:4d}/{ra['n']:4d}({ra['rate']}) mae={ra['log2_mae']}")

    print("\n" + "=" * 80)
    print("EXP C: BWA-MEM vs minimap2 SHORT VARIANTS (V3_Main_120x & RealPaired_Direct)")
    print("=" * 80)
    for k in ("bwa_lofreq_OP_A", "bwa_lofreq_OP_B", "bwa_freebayes_ZeroFP_OP_A", "bwa_freebayes_ZeroFP_OP_B"):
        d = ec["bwa_short_variants"][k]
        for coh in ("V3_Main_120x", "RealPaired_Direct"):
            ov = d[coh]["overall"]
            bc = d[coh]["by_class"]
            print(
                f"{k:26s} {coh:17s} | ex={ov['exact']['rate']:.4f} at={ov['atomized']['rate']:.4f} prec_ex={ov['precision_exact']:.5f} fp={ov['total_fp_exact']} | "
                f"SNV={bc['SNV']['exact']['rate']:.4f} DEL<=5={bc['DEL_1_5bp']['exact']['rate']:.4f} DEL>5={bc['DEL_gt5bp']['exact']['rate']:.4f} "
                f"INS<=5={bc['INS_1_5bp']['exact']['rate']:.4f} INS>5={bc['INS_gt5bp']['exact']['rate']:.4f} MNV_ex={bc['MNV']['exact']['rate']:.4f}"
            )
    print("\nBWA Neg Controls (75 non-grid 120x):")
    for lbl, cal in (("BWA_LoFreq_AF4", ec["bwa_lofreq_neg_calibration"]["AF_ge_4pct"]), ("BWA_LoFreq_AF2", ec["bwa_lofreq_neg_calibration"]["AF_ge_2pct"]), ("BWA_FreeBayes_AF4", ec["bwa_freebayes_neg_calibration"]["AF_ge_4pct"]), ("BWA_FreeBayes_AF2", ec["bwa_freebayes_neg_calibration"]["AF_ge_2pct"])):
        print(f"  {lbl}: max_raw_fp_qual={cal['max_raw_fp_qual_on_neg']} total_raw_fps={cal['total_raw_fps_under_base_filter']} fixed_Q20={cal['fixed_qual_sweep']['qual_ge_20']['scope_non_grid_75']} fixed_Q15={cal['fixed_qual_sweep']['qual_ge_15']['scope_non_grid_75']}")


if __name__ == "__main__":
    main()
