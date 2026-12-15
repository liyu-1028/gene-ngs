#!/usr/bin/env python3
"""Programmatically generate the NARGAB macro block in tex/numbers.tex from evaluation/nargab/*.json.

Preserves all frozen V3 macros verbatim above the NARGAB sentinel marker so zero legacy
macros break, and appends 100% JSON/TSV-derived macros for Gate 0 and Experiments A, B, and C.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EVAL_NARGAB = ROOT / "evaluation/nargab"
NUMBERS_TEX = ROOT / "tex/numbers.tex"

SENTINEL = "% ========== NARGAB THREE-AXIS CONTROLLED BENCHMARK MACROS (AUTO-GENERATED) =========="


def pct(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}\\%"


def pct_tn(obj: dict, d: int = 2) -> str:
    """Compute exact percentage from integer tp/n (eliminates double-rounding on 5-dec rate)."""
    return f"{(obj['tp'] / max(1, obj['n'])) * 100.0:.{d}f}\\%"


def dec(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}"


def signed_pct(x: float, d: int = 2) -> str:
    sign = "+" if x >= 0 else "-"
    return f"${sign}{abs(x) * 100:.{d}f}\\%$"


def comma(n: int) -> str:
    s = f"{int(n):,}"
    return s.replace(",", "{,}")


def main() -> None:
    g0 = json.loads((EVAL_NARGAB / "gate0_preflight_report.json").read_text())
    exp_a = json.loads((EVAL_NARGAB / "exp_a_short_variant_benchmark.json").read_text())
    fb_ao = json.loads((EVAL_NARGAB / "exp_a_freebayes_qual_vs_ao_audit.json").read_text())
    pr = json.loads((EVAL_NARGAB / "exp_a_pr_curves.json").read_text())
    mnv_df = pd.read_csv(EVAL_NARGAB / "exp_a_mnv_event_level_comparison.tsv", sep="\t")
    exp_b = json.loads((EVAL_NARGAB / "exp_b_cnvkit_causal_intervention.json").read_text())
    exp_c = json.loads((EVAL_NARGAB / "exp_c_aligner_and_delly_2x2.json").read_text())
    fus4 = json.loads((EVAL_NARGAB / "exp_c_missed_4_fusions_anatomy.json").read_text())

    macros: list[tuple[str, str]] = []
    def add(name: str, val: str) -> None:
        macros.append((name, val))

    # --- Gate 0 ---
    add("NgFbMaxComplexGap", str(exp_a["freebayes_max_complex_gap"]))
    pon_g0 = g0["gate0_3_cnvkit_diploid_pon"]["panels"]
    add("NgPonBaseChrXImThree", f"$+{pon_g0['IM3']['baseline_v3_pon_stats']['chrX_median_log2']:.3f}$")
    add("NgPonBaseChrXImFive", f"$+{pon_g0['IM5']['baseline_v3_pon_stats']['chrX_median_log2']:.3f}$")
    add("NgPonDipChrXImThree", f"$+{pon_g0['IM3']['new_diploid_pon_stats']['chrX_median_log2']:.3f}$")
    add("NgPonDipChrXImFive", f"$+{pon_g0['IM5']['new_diploid_pon_stats']['chrX_median_log2']:.3f}$")

    # --- Exp A: LoFreq exact vs constituent ---
    lf_m_a = exp_a["lofreq_mm2_baseline"]["OP_A"]["V3_Main_120x"]
    lf_m_b = exp_a["lofreq_mm2_baseline"]["OP_B"]["V3_Main_120x"]
    lf_r_a = exp_a["lofreq_mm2_baseline"]["OP_A"]["RealPaired_Direct"]
    lf_r_b = exp_a["lofreq_mm2_baseline"]["OP_B"]["RealPaired_Direct"]
    add("NgLfMainExactOpA", pct_tn(lf_m_a["overall_exact"]))
    add("NgLfMainExactOpB", pct_tn(lf_m_b["overall_exact"]))
    add("NgLfMainVafROpB", dec(lf_m_b["vaf_pearson_r"], 4))
    add("NgLfRealExactOpA", pct_tn(lf_r_a["overall_exact"]))
    add("NgLfRealExactOpB", pct_tn(lf_r_b["overall_exact"]))

    # --- Exp A: FreeBayes QUAL-based (Diploid-QUAL paradox) ---
    fbq_m = exp_a["freebayes_mm2_results"]["ZeroFP_OP_A"]["V3_Main_120x"]
    fbq_r = exp_a["freebayes_mm2_results"]["ZeroFP_OP_A"]["RealPaired_Direct"]
    add("NgFbQualMainExact", pct(fbq_m["overall"]["exact"]["rate"]))
    add("NgFbQualMainPrec", pct(fbq_m["overall"]["precision_exact"]))
    add("NgFbQualMainFp", str(fbq_m["overall"]["total_fp_exact"]))
    add("NgFbQualMainMnvTp", str(fbq_m["by_class"]["MNV"]["exact"]["tp"]))
    add("NgFbQualMainMnvRate", pct(fbq_m["by_class"]["MNV"]["exact"]["rate"]))
    add("NgFbQualMainMnvCond", pct(fbq_m["by_class"]["MNV"]["cond_exact_given_rs_ge2"]["rate"]))
    add("NgFbQualMainVafLtFive", pct(fbq_m["by_vaf_bin"]["<0.05"]["exact"]["rate"]))
    add("NgFbQualMainVafFiveTen", pct(fbq_m["by_vaf_bin"]["0.05-0.10"]["exact"]["rate"]))
    add("NgFbQualMainSnv", pct_tn(fbq_m["by_class"]["SNV"]["exact"]))
    add("NgFbQualMainDelLong", pct_tn(fbq_m["by_class"]["DEL_gt5bp"]["exact"]))
    add("NgFbQualMainInsShort", pct_tn(fbq_m["by_class"]["INS_1_5bp"]["exact"]))
    add("NgFbQualMainVafR", dec(fbq_m["overall"]["vaf_pearson_r"], 4))
    add("NgFbQualRealExact", pct(fbq_r["overall"]["exact"]["rate"]))
    add("NgFbQualRealMnvTp", str(fbq_r["by_class"]["MNV"]["exact"]["tp"]))
    add("NgFbQualMainAuprc", dec(pr["mm2_freebayes_all"]["V3_Main_exact"]["auprc"], 4))
    add("NgFbQualRealAuprc", dec(pr["mm2_freebayes_all"]["RealPaired_exact"]["auprc"], 4))
    # FreeBayes VAF max |AO/DP - AO/(RO+AO)|
    add("NgFbMaxVafDiffMain", dec(fbq_m["overall"]["max_abs_vaf_dp_vs_ro_diff_cohort"], 4))
    add("NgFbMaxVafDiffReal", dec(fbq_r["overall"]["max_abs_vaf_dp_vs_ro_diff_cohort"], 4))

    # --- Exp A: FreeBayes AO+AF calibrated (Zero-FP & near-zero-FP) ---
    fb54_m = fb_ao["ao_calibrated_results"]["AO5_AF4"]["V3_Main_120x"]
    fb54_r = fb_ao["ao_calibrated_results"]["AO5_AF4"]["RealPaired_Direct"]
    fb62_m = fb_ao["ao_calibrated_results"]["AO6_AF2"]["V3_Main_120x"]
    fb52_m = fb_ao["ao_calibrated_results"]["AO5_AF2"]["V3_Main_120x"]
    fb52_r = fb_ao["ao_calibrated_results"]["AO5_AF2"]["RealPaired_Direct"]
    add("NgFbAoFiveAfFourMainExact", pct(fb54_m["overall"]["exact"]["rate"]))
    add("NgFbAoFiveAfFourMainPrec", pct(fb54_m["overall"]["precision_exact"]))
    add("NgFbAoFiveAfFourMainFp", str(fb54_m["overall"]["total_fp_exact"]))
    add("NgFbAoFiveAfFourMainMnvTp", str(fb54_m["by_class"]["MNV"]["exact"]["tp"]))
    add("NgFbAoFiveAfFourMainMnvRate", pct(fb54_m["by_class"]["MNV"]["exact"]["rate"]))
    add("NgFbAoFiveAfFourMainMnvCond", pct(fb54_m["by_class"]["MNV"]["cond_exact_given_rs_ge2"]["rate"]))
    add("NgFbAoFiveAfFourMainSnv", pct(fb54_m["by_class"]["SNV"]["exact"]["rate"]))
    add("NgFbAoFiveAfFourMainDelLong", pct(fb54_m["by_class"]["DEL_gt5bp"]["exact"]["rate"]))
    add("NgFbAoFiveAfFourMainInsShort", pct(fb54_m["by_class"]["INS_1_5bp"]["exact"]["rate"]))
    add("NgFbAoFiveAfFourMainVafR", dec(fb54_m["overall"]["vaf_pearson_r"], 4))
    add("NgFbAoFiveAfFourMainVafMae", dec(fb54_m["overall"]["vaf_mae"], 4))
    add("NgFbAoFiveAfFourRealExact", pct(fb54_r["overall"]["exact"]["rate"]))
    add("NgFbAoFiveAfFourRealPrec", pct(fb54_r["overall"]["precision_exact"]))
    add("NgFbAoFiveAfFourStdVThreeToReal", pct(fb_ao["ao_covariate_standardization"]["AO5_AF4"]["v3_standardized_to_real"]))
    add("NgFbAoFiveAfFourStdResidual", signed_pct(fb_ao["ao_covariate_standardization"]["AO5_AF4"]["residual_gap_after_standardization"]))
    add("NgFbAoFiveAfFourRawGap", signed_pct(fb_ao["ao_covariate_standardization"]["AO5_AF4"]["raw_gap_v3_minus_real"]))
    fb62_r = fb_ao["ao_calibrated_results"]["AO6_AF2"]["RealPaired_Direct"]
    add("NgFbAoSixAfTwoMainExact", pct_tn(fb62_m["overall"]["exact"]))
    add("NgFbAoSixAfTwoMainPrec", pct(fb62_m["overall"]["precision_exact"]))
    add("NgFbAoSixAfTwoMainFp", str(fb62_m["overall"]["total_fp_exact"]))
    add("NgFbAoSixAfTwoMainSnv", pct_tn(fb62_m["by_class"]["SNV"]["exact"]))
    add("NgFbAoSixAfTwoMainDelLong", pct_tn(fb62_m["by_class"]["DEL_gt5bp"]["exact"]))
    add("NgFbAoSixAfTwoMainInsShort", pct_tn(fb62_m["by_class"]["INS_1_5bp"]["exact"]))
    add("NgFbAoSixAfTwoMainMnvTp", str(fb62_m["by_class"]["MNV"]["exact"]["tp"]))
    add("NgFbAoSixAfTwoMainMnvRate", pct_tn(fb62_m["by_class"]["MNV"]["exact"]))
    add("NgFbAoSixAfTwoMainVafR", dec(fb62_m["overall"]["vaf_pearson_r"], 4))
    add("NgFbAoSixAfTwoRealExact", pct_tn(fb62_r["overall"]["exact"]))
    add("NgFbAoFiveAfTwoMainExact", pct_tn(fb52_m["overall"]["exact"]))
    add("NgFbAoFiveAfTwoMainPrec", pct(fb52_m["overall"]["precision_exact"]))
    add("NgFbAoFiveAfTwoMainFp", str(fb52_m["overall"]["total_fp_exact"]))
    add("NgFbAoFiveAfTwoMainSnv", pct_tn(fb52_m["by_class"]["SNV"]["exact"]))
    add("NgFbAoFiveAfTwoMainDelLong", pct_tn(fb52_m["by_class"]["DEL_gt5bp"]["exact"]))
    add("NgFbAoFiveAfTwoMainInsShort", pct_tn(fb52_m["by_class"]["INS_1_5bp"]["exact"]))
    add("NgFbAoFiveAfTwoMainVafR", dec(fb52_m["overall"]["vaf_pearson_r"], 4))
    add("NgFbAoFiveAfTwoRealExact", pct_tn(fb52_r["overall"]["exact"]))
    # Neg control for AO5_AF2 (1 FP in 129 runs)
    s52 = fb_ao["neg_control_ao_sweep"]["AF_ge_2pct"]["AO_ge_5"]["all_129"]
    add("NgFbAoFiveAfTwoNegFp", str(s52["fp"]))
    add("NgFbAoFiveAfTwoNegFpr", dec(s52["fpr_per_mb"], 4))
    add("NgFbAoFiveAfTwoNegUpperTwo", dec(s52["garwood_two_sided95_upper_per_mb"], 4))

    # --- Exp A: StressGrid FreeBayes QUAL vs AO+AF ---
    fbq_grid = exp_a["freebayes_mm2_stress_grid"]["ZeroFP_OP_A"]
    add("NgFbQualGridPTwentyFiveDThirty", pct(fbq_grid["StressGrid_p0.25_d30x"]["exact"]["rate"]))
    add("NgFbQualGridPTwentyFiveDEighty", pct(fbq_grid["StressGrid_p0.25_d80x"]["exact"]["rate"]))
    add("NgFbQualGridPTwentyFiveDHundredEighty", pct(fbq_grid["StressGrid_p0.25_d180x"]["exact"]["rate"]))
    add("NgFbQualGridPTenDHundredEighty", pct(fbq_grid["StressGrid_p0.10_d180x"]["exact"]["rate"]))

    g_ao54 = fb_ao["ao_stress_grid"]["AO5_AF4"]
    g_ao62 = fb_ao["ao_stress_grid"]["AO6_AF2"]
    g_ao52 = fb_ao["ao_stress_grid"]["AO5_AF2"]
    # Emit complete 9-cell pure StressGrid macros for AO5_AF4, AO6_AF2, AO5_AF2, and QUAL_A
    cell_names = [
        ("StressGrid_p0.10_d30x", "PTenDThirty"),
        ("StressGrid_p0.10_d80x", "PTenDEighty"),
        ("StressGrid_p0.10_d180x", "PTenDHundredEighty"),
        ("StressGrid_p0.25_d30x", "PTwentyFiveDThirty"),
        ("StressGrid_p0.25_d80x", "PTwentyFiveDEighty"),
        ("StressGrid_p0.25_d180x", "PTwentyFiveDHundredEighty"),
        ("StressGrid_p0.60_d30x", "PSixtyDThirty"),
        ("StressGrid_p0.60_d80x", "PSixtyDEighty"),
        ("StressGrid_p0.60_d180x", "PSixtyDHundredEighty"),
    ]
    for gk, cname in cell_names:
        add(f"NgFbAoFiveAfFourGrid{cname}", pct_tn(g_ao54[gk]["exact"]))
        add(f"NgFbAoSixAfTwoGrid{cname}", pct_tn(g_ao62[gk]["exact"]))
        add(f"NgFbAoFiveAfTwoGrid{cname}", pct_tn(g_ao52[gk]["exact"]))
        add(f"NgFbQualAllGrid{cname}", pct_tn(fbq_grid[gk]["exact"]))

    # --- Exp A: VarDictJava 1.8.4 ---
    vda_m = exp_a["vardict_mm2_results"]["ZeroFP_PASS_OP_A"]["V3_Main_120x"]
    vda_r = exp_a["vardict_mm2_results"]["ZeroFP_PASS_OP_A"]["RealPaired_Direct"]
    vdb_m = exp_a["vardict_mm2_results"]["ZeroFP_PASS_OP_B"]["V3_Main_120x"]
    vdb_r = exp_a["vardict_mm2_results"]["ZeroFP_PASS_OP_B"]["RealPaired_Direct"]
    vdb_uncal = exp_a["vardict_mm2_results"]["PASS_OP_B"]["V3_Main_120x"]
    vd_cal_q = exp_a["vardict_mm2_neg_calibration"]["PASS_AF_ge_2pct"]["specificity_matched_ops"]["target_fpr_0.00"]["calibrated_qual_thr"]

    add("NgVdCalibQualOpB", dec(vd_cal_q, 2))
    add("NgVdUncalOpBMainExact", pct(vdb_uncal["overall"]["exact"]["rate"]))
    add("NgVdUncalOpBMainPrec", pct(vdb_uncal["overall"]["precision_exact"]))
    add("NgVdUncalOpBMainFp", str(vdb_uncal["overall"]["total_fp_exact"]))
    add("NgVdOpAMainExact", pct(vda_m["overall"]["exact"]["rate"]))
    add("NgVdOpAMainPrec", pct(vda_m["overall"]["precision_exact"]))
    add("NgVdOpAMainFp", str(vda_m["overall"]["total_fp_exact"]))
    add("NgVdOpAMainMnvTp", str(vda_m["by_class"]["MNV"]["exact"]["tp"]))
    add("NgVdOpAMainMnvRate", pct(vda_m["by_class"]["MNV"]["exact"]["rate"]))
    add("NgVdOpAMainMnvCondExact", pct(vda_m["by_class"]["MNV"]["cond_exact_given_rs_ge2"]["rate"]))
    add("NgVdOpAMainSnv", pct_tn(vda_m["by_class"]["SNV"]["exact"]))
    add("NgVdOpAMainDelLong", pct_tn(vda_m["by_class"]["DEL_gt5bp"]["exact"]))
    add("NgVdOpAMainInsShort", pct_tn(vda_m["by_class"]["INS_1_5bp"]["exact"]))
    add("NgVdOpAMainInsLong", pct_tn(vda_m["by_class"]["INS_gt5bp"]["exact"]))
    add("NgVdOpAMainVafR", dec(vda_m["overall"]["vaf_pearson_r"], 4))
    add("NgVdOpARealExact", pct_tn(vda_r["overall"]["exact"]))
    add("NgVdOpARealPrec", pct(vda_r["overall"]["precision_exact"]))

    add("NgVdOpBMainExact", pct_tn(vdb_m["overall"]["exact"]))
    add("NgVdOpBMainTp", comma(vdb_m["overall"]["exact"]["tp"]))
    add("NgVdOpBMainPrec", pct(vdb_m["overall"]["precision_exact"]))
    add("NgVdOpBMainFp", str(vdb_m["overall"]["total_fp_exact"]))
    add("NgVdOpBMainSnv", pct_tn(vdb_m["by_class"]["SNV"]["exact"]))
    add("NgVdOpBMainDeNovo", pct_tn(vdb_m["by_class"]["de_novo_SNV"]["exact"]))
    add("NgVdOpBMainDelShort", pct_tn(vdb_m["by_class"]["DEL_1_5bp"]["exact"]))
    add("NgVdOpBMainDelLong", pct_tn(vdb_m["by_class"]["DEL_gt5bp"]["exact"]))
    add("NgVdOpBMainInsShort", pct_tn(vdb_m["by_class"]["INS_1_5bp"]["exact"]))
    add("NgVdOpBMainInsLong", pct_tn(vdb_m["by_class"]["INS_gt5bp"]["exact"]))
    add("NgVdOpBMainMnvTp", str(vdb_m["by_class"]["MNV"]["exact"]["tp"]))
    add("NgVdOpBMainMnvRate", pct(vdb_m["by_class"]["MNV"]["exact"]["rate"]))
    add("NgVdOpBMainMnvCondExactTp", str(vdb_m["by_class"]["MNV"]["cond_exact_given_rs_ge2"]["tp"]))
    add("NgVdOpBMainMnvCondExactRate", pct(vdb_m["by_class"]["MNV"]["cond_exact_given_rs_ge2"]["rate"]))
    add("NgVdOpBMainMnvCondAtomTp", str(vdb_m["by_class"]["MNV"]["cond_atomized_given_rs_ge2"]["tp"]))
    add("NgVdOpBMainMnvCondAtomRate", pct(vdb_m["by_class"]["MNV"]["cond_atomized_given_rs_ge2"]["rate"]))
    add("NgVdOpBMainVafR", dec(vdb_m["overall"]["vaf_pearson_r"], 4))
    add("NgVdOpBMainVafMae", dec(vdb_m["overall"]["vaf_mae"], 4))
    add("NgVdOpBRealExact", pct(vdb_r["overall"]["exact"]["rate"]))
    add("NgVdOpBRealPrec", pct(vdb_r["overall"]["precision_exact"]))
    add("NgVdOpBRealMnvTp", str(vdb_r["by_class"]["MNV"]["exact"]["tp"]))

    add("NgVdPassMainAuprc", dec(pr["mm2_vardict_pass"]["V3_Main_exact"]["auprc"], 4))
    add("NgVdAllMainAuprc", dec(pr["mm2_vardict_all"]["V3_Main_exact"]["auprc"], 4))
    add("NgVdPassRealAuprc", dec(pr["mm2_vardict_pass"]["RealPaired_exact"]["auprc"], 4))
    add("NgVdAllRealAuprc", dec(pr["mm2_vardict_all"]["RealPaired_exact"]["auprc"], 4))
    add("NgBwaLfMainExactAuprc", dec(pr["bwa_lofreq_all"]["V3_Main_exact"]["auprc"], 4))
    add("NgBwaLfMainAtomAuprc", dec(pr["bwa_lofreq_all"]["V3_Main_atomized"]["auprc"], 4))
    add("NgBwaLfRealExactAuprc", dec(pr["bwa_lofreq_all"]["RealPaired_exact"]["auprc"], 4))

    vd_std_a = exp_a["vardict_mm2_covariate_standardization"]["ZeroFP_PASS_OP_A"]["exact"]
    vd_std_b = exp_a["vardict_mm2_covariate_standardization"]["ZeroFP_PASS_OP_B"]["exact"]
    add("NgVdOpARawGap", signed_pct(vd_std_a["raw_gap_v3_minus_real"]))
    add("NgVdOpAStdVThreeToReal", pct(vd_std_a["v3_standardized_to_real"]))
    add("NgVdOpAStdResidual", signed_pct(vd_std_a["residual_gap_after_standardization"]))
    add("NgVdOpBRawGap", signed_pct(vd_std_b["raw_gap_v3_minus_real"]))
    add("NgVdOpBStdVThreeToReal", pct(vd_std_b["v3_standardized_to_real"]))
    add("NgVdOpBStdResidual", signed_pct(vd_std_b["residual_gap_after_standardization"]))

    # --- Exp B: CNVkit 3-Arm Causal Intervention ---
    for cname, pref in (("V3_Main_120x", "Main"), ("RealPaired_Direct", "Real")):
        cb = exp_b[cname]
        crlf = cb["crlf2_par1_chrY_trap"]
        add(f"NgCnv{pref}CrlfN", str(crlf["n_diploid_crlf2"]))
        add(f"NgCnv{pref}CrlfBOneWithChrY", str(crlf["b1_with_chrY_amp_fp"]))
        add(f"NgCnv{pref}CrlfBOneWithChrYPct", pct(crlf["b1_with_chrY_amp_fp"] / max(1, crlf["n_diploid_crlf2"]), 1))
        add(f"NgCnv{pref}CrlfBOneMasked", str(crlf["b1_masked_chrY_amp_fp"]))

        for arm, apref in (("b0", "BZero"), ("b1", "BOne"), ("b2", "BTwo")):
            ar = cb[arm]
            # HOMDEL_CN0
            h_ov_r = ar["recall"]["HOMDEL_CN0"]["overall"]
            h_lt3_r = ar["recall"]["HOMDEL_CN0"]["exons_lt3"]
            h_ge3_r = ar["recall"]["HOMDEL_CN0"]["exons_ge3"]
            h_plt_r = ar["recall"]["HOMDEL_CN0"]["purity_lt025"]
            h_pge_r = ar["recall"]["HOMDEL_CN0"]["purity_ge025"]
            h_ov_p = ar["precision"]["HOMDEL_CN0"]["overall"]
            h_x_p = ar["precision"]["HOMDEL_CN0"]["chrX"]
            h_a_p = ar["precision"]["HOMDEL_CN0"]["autosome"]
            add(f"NgCnv{pref}{apref}HomRec", pct(h_ov_r["rate"]))
            add(f"NgCnv{pref}{apref}HomTp", str(h_ov_r["tp"]))
            add(f"NgCnv{pref}{apref}HomN", str(h_ov_r["n"]))
            add(f"NgCnv{pref}{apref}HomRecLtThree", pct(h_lt3_r["rate"]))
            add(f"NgCnv{pref}{apref}HomRecGeThree", pct(h_ge3_r["rate"]))
            add(f"NgCnv{pref}{apref}HomRecPurLt", pct(h_plt_r["rate"]))
            add(f"NgCnv{pref}{apref}HomRecPurGe", pct(h_pge_r["rate"]))
            add(f"NgCnv{pref}{apref}HomPpv", pct(h_ov_p["PPV"]))
            add(f"NgCnv{pref}{apref}HomDipFp", comma(h_ov_p["diploid_FP"]))
            add(f"NgCnv{pref}{apref}HomChrXFp", comma(h_x_p["diploid_FP"]))
            add(f"NgCnv{pref}{apref}HomAutoFp", comma(h_a_p["diploid_FP"]))
            add(f"NgCnv{pref}{apref}HomAutoPpv", pct(h_a_p["PPV"]))
            # AMP_CN6
            a_ov_r = ar["recall"]["AMP_CN6"]["overall"]
            a_x_r = ar["recall"]["AMP_CN6"]["chrX"]
            a_lt3_r = ar["recall"]["AMP_CN6"]["exons_lt3"]
            a_ov_p = ar["precision"]["AMP_CN6"]["overall"]
            add(f"NgCnv{pref}{apref}AmpRec", pct(a_ov_r["rate"]))
            add(f"NgCnv{pref}{apref}AmpTp", comma(a_ov_r["tp"]))
            add(f"NgCnv{pref}{apref}AmpN", comma(a_ov_r["n"]))
            add(f"NgCnv{pref}{apref}AmpChrXTp", str(a_x_r["tp"]))
            add(f"NgCnv{pref}{apref}AmpChrXN", str(a_x_r["n"]))
            add(f"NgCnv{pref}{apref}AmpChrXRec", pct(a_x_r["rate"]))
            add(f"NgCnv{pref}{apref}AmpRecLtThree", pct(a_lt3_r["rate"]))
            add(f"NgCnv{pref}{apref}AmpPpv", pct(a_ov_p["PPV"]))
            add(f"NgCnv{pref}{apref}AmpDipFp", comma(a_ov_p["diploid_FP"]))

        # Patch 2 autosomal dispersion diagnosis
        diag = exp_b["autosomal_b0_to_b1_fp_shift_diagnosis"][cname]
        add(f"NgCnv{pref}AutoBZeroSdLtThree", dec(diag["autosomal_diploid_log2"]["b0_std_lt3_exons"], 4))
        add(f"NgCnv{pref}AutoBOneSdLtThree", dec(diag["autosomal_diploid_log2"]["b1_std_lt3_exons"], 4))
        add(f"NgCnv{pref}AutoNewBOneCount", str(diag["new_in_b1_autosomal_fps_breakdown"]["count"]))
        add(f"NgCnv{pref}AutoNewBOneEitherPct", pct(diag["new_in_b1_autosomal_fps_breakdown"]["either_share"], 1))
        add(f"NgCnv{pref}AutoNewBOneLtThreePct", pct(diag["new_in_b1_autosomal_fps_breakdown"]["exons_lt3_share"], 1))

    # --- Exp C: BWA-MEM vs minimap2 & Delly 2x2 ---
    bwa_lf_m = exp_c["bwa_short_variants"]["bwa_lofreq_OP_A"]["V3_Main_120x"]
    bwa_lf_r = exp_c["bwa_short_variants"]["bwa_lofreq_OP_A"]["RealPaired_Direct"]
    bwa_fb54_m = exp_c["bwa_freebayes_ao_calibrated"]["AO5_AF4"]["V3_Main_120x"]
    bwa_fb54_r = exp_c["bwa_freebayes_ao_calibrated"]["AO5_AF4"]["RealPaired_Direct"]
    bwa_fb52_m = exp_c["bwa_freebayes_ao_calibrated"]["AO5_AF2"]["V3_Main_120x"]

    add("NgBwaLfMainExactOpA", pct(bwa_lf_m["overall"]["exact"]["rate"]))
    add("NgBwaLfMainAtomOpA", pct(bwa_lf_m["overall"]["atomized"]["rate"]))
    add("NgBwaLfMainAtomPrecOpA", pct(bwa_lf_m["overall"]["precision_atomized"]))
    add("NgBwaLfMainAtomFpOpA", str(bwa_lf_m["overall"]["total_fp_atomized"]))
    add("NgBwaLfMainExactFpOpA", str(bwa_lf_m["overall"]["total_fp_exact"]))
    add("NgBwaLfMainDelLongOpA", pct(bwa_lf_m["by_class"]["DEL_gt5bp"]["exact"]["rate"]))
    add("NgBwaLfMainInsLongOpA", pct(bwa_lf_m["by_class"]["INS_gt5bp"]["exact"]["rate"]))
    add("NgBwaLfRealAtomOpA", pct(bwa_lf_r["overall"]["atomized"]["rate"]))

    add("NgBwaFbAoFiveAfFourMainExact", pct(bwa_fb54_m["overall"]["exact"]["rate"]))
    add("NgBwaFbAoFiveAfFourMainPrec", pct(bwa_fb54_m["overall"]["precision_exact"]))
    add("NgBwaFbAoFiveAfFourMainFp", str(bwa_fb54_m["overall"]["total_fp_exact"]))
    add("NgBwaFbAoFiveAfFourMainMnvTp", str(bwa_fb54_m["by_class"]["MNV"]["exact"]["tp"]))
    add("NgBwaFbAoFiveAfFourRealExact", pct(bwa_fb54_r["overall"]["exact"]["rate"]))
    add("NgBwaFbAoFiveAfFourRealPrec", pct(bwa_fb54_r["overall"]["precision_exact"]))
    add("NgBwaFbAoFiveAfTwoMainExact", pct(bwa_fb52_m["overall"]["exact"]["rate"]))

    # --- Patch 3: 2 missed high-FASTQ-support MNVs (if present) ---
    if "missed_high_support_mnv_anatomy" in exp_a:
        for rec in exp_a["missed_high_support_mnv_anatomy"]:
            key = "NotchFour" if rec["gene"] == "NOTCH4" else "AktThree"
            add(f"NgMnvMiss{key}MmTwoMapqZeroPct", pct(rec["minimap2_bam"]["share_all_reads_mapq0"], 1))
            add(f"NgMnvMiss{key}BwaMapqZeroPct", pct(rec["bwa_mem_bam"]["share_all_reads_mapq0"], 1))
            add(f"NgMnvMiss{key}MmTwoAlt", str(rec["minimap2_bam"]["alt_reads_all_mapq"]))
            add(f"NgMnvMiss{key}BwaAlt", str(rec["bwa_mem_bam"]["alt_reads_all_mapq"]))

    # Write updated tex/numbers.tex idempotently
    orig = NUMBERS_TEX.read_text()
    if SENTINEL in orig:
        base = orig.split(SENTINEL)[0].rstrip() + "\n"
    else:
        base = orig.rstrip() + "\n"

    lines = [
        "",
        SENTINEL,
        "% Auto-generated by src/nargab/generate_nargab_numbers_tex.py from evaluation/nargab/*.json",
    ]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    lines.append("")

    NUMBERS_TEX.write_text(base + "\n".join(lines))
    print(f"Wrote {len(macros)} auto-generated NARGAB macros into {NUMBERS_TEX}")


if __name__ == "__main__":
    main()
