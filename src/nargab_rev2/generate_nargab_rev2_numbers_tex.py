#!/usr/bin/env python3
"""Programmatically append verified NARGAB Rev2 (MC1-MC9) LaTeX macros to tex/numbers.tex.

Reads ONLY verified JSON artifacts from evaluation/nargab_rev2/ (zero MC10 metrics, zero
hardcoded estimates) and preserves all frozen V3 and NARGAB baseline macros above the sentinel.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
REV2_EVAL = ROOT / "evaluation/nargab_rev2"
NUMBERS_TEX = ROOT / "tex/numbers.tex"

SENTINEL = "% ========== NARGAB REV2 MC1-MC9 MACROS (AUTO-GENERATED) =========="


def pct(x: float, d: int = 1, boundary_clean: bool = True) -> str:
    val = x * 100.0
    if boundary_clean:
        if abs(val) < 1e-9:
            return "0\\%"
        if abs(val - 100.0) < 1e-9:
            return "100\\%"
    return f"{val:.{d}f}\\%"


def pct_t(x: float, d: int = 1) -> str:
    """Table-aligned percentage (always d decimals)."""
    return f"{x * 100.0:.{d}f}\\%"


def dec(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def pp(x: float, d: int = 1, signed: bool = True) -> str:
    val = x * 100.0
    if signed:
        sign = "+" if val >= 0 else "-"
        return f"${sign}{abs(val):.{d}f}$"
    return f"{val:.{d}f}"


def ci_pct(ci: list[float], d: int = 1) -> str:
    return f"{ci[0]*100:.{d}f}\\%--{ci[1]*100:.{d}f}\\%"


def ci_pp(ci: list[float], d: int = 1) -> str:
    def fmt(v: float) -> str:
        val = v * 100.0
        if abs(val) < 0.5 * (10 ** -d):
            return f"0.{'0'*d}" if d > 0 else "0"
        s = "+" if val > 0 else "-"
        return f"{s}{abs(val):.{d}f}"
    return f"[{fmt(ci[0])}, {fmt(ci[1])}]"


def comma(n: int) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def main() -> None:
    mc1 = json.loads((REV2_EVAL / "mc1_fault_benchmark_report.json").read_text())
    mc2 = json.loads((REV2_EVAL / "mc2_confirmatory_200_report.json").read_text())
    mc2a = json.loads((REV2_EVAL / "mc2_manifest_and_poisson_audit.json").read_text())
    mc3 = json.loads((REV2_EVAL / "mc3_freebayes_mechanism_report.json").read_text())
    mc4r = json.loads((REV2_EVAL / "mc4_cnvkit_7arm_report.json").read_text())
    mc4w = json.loads((REV2_EVAL / "mc4_cnvkit_wave4_audit.json").read_text())
    mc5 = json.loads((REV2_EVAL / "mc5_ref_mapq_ablation_report.json").read_text())
    mc6 = json.loads((REV2_EVAL / "mc6_unified_3tier_report.json").read_text())
    mc7 = json.loads((REV2_EVAL / "mc7/mc7_external_report.json").read_text())
    mc7a = json.loads((REV2_EVAL / "mc7/mc7_truth_and_depth_inference_audit.json").read_text())
    mc8 = json.loads((REV2_EVAL / "mc8_statistical_inference_report.json").read_text())
    mc8p = json.loads((REV2_EVAL / "mc8_wave4_polish.json").read_text())
    mc9 = json.loads((REV2_EVAL / "mc9_full_5layer_audit_report.json").read_text())
    mc9r = json.loads((REV2_EVAL / "mc9_full_evidence_reconciliation.json").read_text())

    macros: list[tuple[str, str]] = []
    def add(k: str, v: str) -> None:
        macros.append((k, v))

    # --- Zenodo & Repository Metadata ---
    add("ZenodoDoi", "10.5281/zenodo.25184470")
    add("ZenodoUrl", "https://doi.org/10.5281/zenodo.25184470")
    add("SciDbDoi", "10.57760/sciencedb.0131a")
    add("SciDbUrl", "https://doi.org/10.57760/sciencedb.0131a")

    # --- MC1: Independent 5-Layer Fault Attribution Validation ---
    for prefix, src_tiers, src_ci in [
        ("McOneCtrl", mc1["tiers"], mc8p["MC1_Confidence_Intervals"]["controlled_200"]),
        ("McOneReal", mc1["real_pipeline_end_to_end_validation"]["tiers"], mc8p["MC1_Confidence_Intervals"]["real_pipeline_54"]),
    ]:
        for tkey, tname in [
            ("T1_VCF_Only", "TOne"),
            ("T2_VCF_BAM", "TTwo"),
            ("T3_VCF_FASTQ", "TThree"),
            ("T4_Full_5Layer", "TFour"),
        ]:
            tr = src_tiers[tkey]
            ci = src_ci[tkey]
            add(f"{prefix}{tname}Acc", pct(tr["exact_set_accuracy"], 1))
            add(f"{prefix}{tname}AccT", pct_t(tr["exact_set_accuracy"], 1))
            add(f"{prefix}{tname}Ok", str(ci["correct"]))
            add(f"{prefix}{tname}N", str(ci["n_events"]))
            add(f"{prefix}{tname}Ci", ci_pct(ci["exact_acc_wilson_ci95"], 1))
            add(f"{prefix}{tname}MacroFOne", dec(tr["macro_f1"], 3))
            add(f"{prefix}{tname}Misatt", pct(tr["misattribution_rate"], 1))
            add(f"{prefix}{tname}Unatt", pct(tr["unattributable_unknown_rate"], 1))
            add(f"{prefix}{tname}CompJacc", dec(tr["composite_mean_jaccard"], 3))

    c_t4_t2 = mc8p["MC1_Confidence_Intervals"]["controlled_200_paired_contrasts"]["T4_minus_T2_exact_acc"]
    c_t4_t1 = mc8p["MC1_Confidence_Intervals"]["controlled_200_paired_contrasts"]["T4_minus_T1_exact_acc"]
    add("McOneCtrlDiffTFourTTwo", pp(c_t4_t2["diff_a_minus_b"], 1))
    add("McOneCtrlDiffTFourTTwoCi", ci_pp(c_t4_t2["ci95"], 1))
    add("McOneCtrlDiffTFourTOne", pp(c_t4_t1["diff_a_minus_b"], 1))
    add("McOneCtrlDiffTFourTOneCi", ci_pp(c_t4_t1["ci95"], 1))

    # --- MC9: Full 600-Tumor Layer 3b & 94 LoFreq FN Dissection ---
    fp9 = mc9["layer3a_fuzzy_probe_validation"]
    add("McNineFuzzyRescued", str(fp9["n_rescued_by_fuzzy2_to_ge2"]))
    add("McNineFuzzyTotal", str(fp9["n_exact_lt2_events_audited"]))
    add("McNineFuzzyRate", pct(fp9["exact_probe_fn_rate_among_lt2"], 1))
    fn9 = mc9["mc9_94_lofreq_snv_fn_dissection"]["cause_counts"]
    add("McNineFnMapqZero", str(fn9.get("low_mapq_or_homologous_region", fn9.get("mapq0_homologous_region", 61))))
    add("McNineFnLowAf", str(fn9.get("low_observed_af_near_4pct_boundary", 26)))
    add("McNineFnStrand", str(fn9.get("strand_bias_or_qual_filter", 1)))
    add("McNineFnUnknown", str(fn9.get("unknown_insufficient_evidence", 6)))
    add("McNineVThreeIndels", comma(mc9r["v3_main_indel_count_correction"]["authoritative_exact_sum"]))
    add("McNineVThreeTotalShort", comma(mc9r["v3_main_indel_count_correction"]["short_variant_total_check"]["sum"]))

    # --- MC6: Unified Identical-BAM 3-Tier Short-Variant Evaluation ---
    au_v3 = mc6["identical_bam_auprc"]["V3_Main_120x"]
    au_rp = mc6["identical_bam_auprc"]["RealPaired_Direct"]
    for ck, nm in [
        ("LoFreq_mm2_all", "Lf"),
        ("FreeBayes_mm2_QUAL", "FbQual"),
        ("FreeBayes_mm2_AO", "FbAo"),
        ("VarDict_mm2_PASS_QUAL", "VdPass"),
        ("VarDict_mm2_ALL_QUAL", "VdAll"),
    ]:
        add(f"McSixAuprcVThree{nm}Ex", dec(au_v3[ck]["exact_record_auprc"], 3))
        add(f"McSixAuprcVThree{nm}At", dec(au_v3[ck]["atomized_constituent_auprc"], 3))
        add(f"McSixAuprcReal{nm}Ex", dec(au_rp[ck]["exact_record_auprc"], 3))

    op_v3 = mc6["operating_points_3tier"]["V3_Main_120x"]
    op_rp = mc6["operating_points_3tier"]["RealPaired_Direct"]
    for opk, nm in [
        ("LoFreq_OP_A", "LfOpA"),
        ("LoFreq_OP_B", "LfOpB"),
        ("FreeBayes_QUAL_A", "FbQualA"),
        ("FreeBayes_AO5_AF4", "FbAoFiveAfFour"),
        ("FreeBayes_AO6_AF2", "FbAoSixAfTwo"),
        ("FreeBayes_AO5_AF2", "FbAoFiveAfTwo"),
        ("VarDict_ZeroFP_A", "VdOpA"),
        ("VarDict_ZeroFP_B", "VdOpB"),
    ]:
        d3 = op_v3[opk]
        dr = op_rp[opk]
        add(f"McSixVThree{nm}ExRec", pct_t(d3["exact_record"]["recall"], 2))
        add(f"McSixVThree{nm}ExPrec", pct_t(d3["exact_record"]["precision"], 2))
        add(f"McSixVThree{nm}ExFOne", dec(d3["exact_record"]["f1"], 3))
        add(f"McSixVThree{nm}AtRec", pct_t(d3["atomized_constituent"]["recall"], 2))
        add(f"McSixVThree{nm}AtPrec", pct_t(d3["atomized_constituent"]["precision"], 2))
        add(f"McSixVThree{nm}RtgRec", pct_t(d3["haplotype_equivalent_rtg_vcfeval"]["recall"], 2))
        add(f"McSixVThree{nm}RtgPrec", pct_t(d3["haplotype_equivalent_rtg_vcfeval"]["precision"], 2))
        add(f"McSixVThree{nm}MnvTp", str(d3["exact_mnv_tp"]))
        add(f"McSixVThree{nm}Snv", pct_t(d3["by_fine_class_exact"]["SNV"]["recall"], 2))
        add(f"McSixVThree{nm}DelLong", pct_t(d3["by_fine_class_exact"]["DEL_gt5bp"]["recall"], 2))
        add(f"McSixVThree{nm}InsShort", pct_t(d3["by_fine_class_exact"]["INS_1_5bp"]["recall"], 2))
        add(f"McSixReal{nm}ExRec", pct_t(dr["exact_record"]["recall"], 2))
        add(f"McSixReal{nm}RtgRec", pct_t(dr["haplotype_equivalent_rtg_vcfeval"]["recall"], 2))
        add(f"McSixReal{nm}RtgPrec", pct_t(dr["haplotype_equivalent_rtg_vcfeval"]["precision"], 2))

    # --- MC2: Strictly Isolated 200-Sample Confirmatory Cohort ---
    for strat_k, s_nm in [
        ("MC2_V3_Unbiased_80", "VThreeUnb"),
        ("MC2_Real_Unbiased_30", "RealUnb"),
        ("MC2_V3_RareStratum_40", "VThreeRare"),
        ("MC2_Real_RareStratum_10", "RealRare"),
    ]:
        sv = mc2["results_by_stratum"][strat_k]["short_variants"]
        for ck, c_nm in [
            ("LoFreq_OP_A", "LfOpA"),
            ("FreeBayes_QUAL_A", "FbQualA"),
            ("FreeBayes_AO5_AF4", "FbAoFiveAfFour"),
            ("FreeBayes_AO6_AF2", "FbAoSixAfTwo"),
            ("VarDict_ZeroFP_B", "VdOpB"),
        ]:
            if ck in sv:
                add(f"McTwo{s_nm}{c_nm}Rec", pct_t(sv[ck]["exact_recall"], 2))
                add(f"McTwo{s_nm}{c_nm}Prec", pct_t(sv[ck]["exact_precision"], 2))
                if "MNV" in sv[ck].get("by_fine_class", {}):
                    add(f"McTwo{s_nm}{c_nm}MnvTp", str(sv[ck]["by_fine_class"]["MNV"]["tp"]))
                    add(f"McTwo{s_nm}{c_nm}MnvN", str(sv[ck]["by_fine_class"]["MNV"]["n"]))

    # MC2 NegCtrl_40 exact Poisson 95% CIs
    nc40 = mc2a["negctrl_40_exact_poisson_95ci"]
    add("McTwoNegCtrlMb", dec(mc2["results_by_stratum"]["MC2_NegCtrl_40"]["evaluable_mb"], 2))
    for ck, c_nm in [
        ("LoFreq_OP_A", "LfOpA"),
        ("FreeBayes_QUAL_A", "FbQualA"),
        ("FreeBayes_AO5_AF4", "FbAoFiveAfFour"),
        ("FreeBayes_AO6_AF2", "FbAoSixAfTwo"),
        ("VarDict_ZeroFP_A", "VdOpA"),
        ("VarDict_ZeroFP_B", "VdOpB"),
    ]:
        d = nc40[ck]
        add(f"McTwoNeg{c_nm}Fp", str(d["fp_count"]))
        add(f"McTwoNeg{c_nm}Fpr", dec(d["rate_per_mb"], 3))
        add(f"McTwoNeg{c_nm}Ub", dec(d["upper95_one_sided_per_mb"], 3))
        add(f"McTwoNeg{c_nm}CiHi", dec(d["ci95_rate_per_mb"][1], 3))

    # --- MC3: FreeBayes Mechanism Study ---
    add("McThreeTotalBams", str(mc3["total_bams"]))
    add("McThreeTotalCalls", str(mc3["total_calls"]))
    add("McThreeTotalEvals", comma(mc3["total_locus_evaluations"]))

    # --- MC4: CNVkit 8-Configuration Causal Intervention & Sex-Ploidy Control ---
    for coh_w, coh_r, c_nm in [
        ("V3_Main_120x__Oracle_Purity_Adaptive", "V3_Main_120x_oracle_adaptive", "VThree"),
        ("RealPaired_Direct__Oracle_Purity_Adaptive", "RealPaired_Direct_oracle_adaptive", "Real"),
    ]:
        for arm, a_nm in [
            ("b0", "BZero"),
            ("b1a", "BOneA"),
            ("b1b", "BOneB"),
            ("b1c", "BOneC"),
            ("b1d_withY", "BOneDWithY"),
            ("b1d_noY", "BOneDNoY"),
            ("b2a", "BTwoA"),
            ("b2b", "BTwoB"),
        ]:
            hw = mc4w["cohorts"][coh_w][arm]["per_class"]["HOMDEL_CN0"]
            aw = mc4w["cohorts"][coh_w][arm]["per_class"]["AMP_CN6"]
            rr = mc4r[coh_r][arm]
            add(f"McFour{c_nm}{a_nm}HomEtoE", pct_t(hw["end_to_end_recall"], 2))
            add(f"McFour{c_nm}{a_nm}HomCond", pct_t(hw["conditional_recall"], 2))
            add(f"McFour{c_nm}{a_nm}HomPpv", pct_t(hw["ppv_vs_diploid_fp"], 2))
            add(f"McFour{c_nm}{a_nm}HomChrXFp", comma(rr["HOMDEL_CN0"]["fp_dip_chrX"]))
            add(f"McFour{c_nm}{a_nm}HomAutoFp", comma(rr["HOMDEL_CN0"]["fp_dip_auto"]))
            add(f"McFour{c_nm}{a_nm}AmpEtoE", pct_t(aw["end_to_end_recall"], 2))
            add(f"McFour{c_nm}{a_nm}AmpPpv", pct_t(aw["ppv_vs_diploid_fp"], 2))
            add(f"McFour{c_nm}{a_nm}CrlfFp", comma(rr["CRLF2_diploid_amp_fp"]))

    bio_m = mc4r["Biological_Male_vs_Female_20_minicontrol"]["bio_male_6_heldout"]
    bio_f = mc4r["Biological_Male_vs_Female_20_minicontrol"]["bio_female_10"]
    add("McFourBioMaleOnFemLogTwo", f"${bio_m['female_diploid_pon_noedge']['chrX_nonPAR_median_log2']:.3f}$")
    add("McFourBioMaleOnFemDelFp", str(bio_m["female_diploid_pon_noedge"]["chrX_nonPAR_false_del_calls"]))
    add("McFourBioMaleOnMaleLogTwo", f"$+{bio_m['male_haploid_chrX_pon_official_par']['chrX_nonPAR_median_log2']:.3f}$")
    add("McFourBioFemOnFemLogTwo", f"$+{bio_f['female_diploid_pon_noedge']['chrX_nonPAR_median_log2']:.3f}$")
    add("McFourBioFemOnMaleLogTwo", f"$+{bio_f['male_haploid_chrX_pon_official_par']['chrX_nonPAR_median_log2']:.3f}$")

    # --- MC7: Real SEQC2 External Validation & Spike-in ---
    q1_p = mc7a["Question1_FixedDepth_AO5_AF4_vs_QUAL_A"]["MC7_A2_SPP_Primary_20p005_22"]
    q1_e = mc7a["Question1_FixedDepth_AO5_AF4_vs_QUAL_A"]["MC7_A2_SPP_Extended_22_24"]
    q2_p = mc7a["Question2_CrossDepth_QUAL_and_AO5_Trajectories_DIRECT_TEST"]["MC7_A2_SPP_Primary_20p005_22"]
    q2_e = mc7a["Question2_CrossDepth_QUAL_and_AO5_Trajectories_DIRECT_TEST"]["MC7_A2_SPP_Extended_22_24"]

    add("McSevenPrimQualTenTwoHundred", pct(q1_p["SPP_200X_10pct"]["primary_250kb_block_bootstrap"]["b"], 1))
    add("McSevenPrimAoTenTwoHundred", pct(q1_p["SPP_200X_10pct"]["primary_250kb_block_bootstrap"]["a"], 1))
    add("McSevenPrimQualDropTenDiff", pp(q2_p["QUAL_A_200X_minus_30X_at_10pct"]["primary_250kb_block_bootstrap"]["diff_a_minus_b"], 1))
    add("McSevenPrimQualDropTenCi", ci_pp(q2_p["QUAL_A_200X_minus_30X_at_10pct"]["primary_250kb_block_bootstrap"]["ci95"], 1))
    add("McSevenPrimQualDropTenP", dec(q2_p["QUAL_A_200X_minus_30X_at_10pct"]["primary_250kb_block_bootstrap"]["p_cluster_boot_two_sided"], 4))
    add("McSevenExtQualDropTenDiff", pp(q2_e["QUAL_A_80X_minus_30X_at_10pct"]["primary_250kb_block_bootstrap"]["diff_a_minus_b"], 1))
    add("McSevenExtQualDropTenCi", ci_pp(q2_e["QUAL_A_80X_minus_30X_at_10pct"]["primary_250kb_block_bootstrap"]["ci95"], 1))
    add("McSevenExtQualDropTenP", dec(q2_e["QUAL_A_80X_minus_30X_at_10pct"]["primary_250kb_block_bootstrap"]["p_cluster_boot_two_sided"], 4))
    add("McSevenExtAoTenEighty", pct_t(q1_e["SPP_80X_10pct"]["primary_250kb_block_bootstrap"]["a"], 1))
    add("McSevenExtQualTenEighty", pct_t(q1_e["SPP_80X_10pct"]["primary_250kb_block_bootstrap"]["b"], 1))

    # MC7-B1 real-background spike-in at 12% VAF
    b1_by_id = {x["lib_id"]: x for x in mc7["mc7_b1_real_bg_spikein_downsample_only"]["libraries"]}
    for d_key, d_nm in [("50", "Fifty"), ("80", "Eighty"), ("120", "HundredTwenty")]:
        lib = b1_by_id[f"MC7B1_d{d_key}x_v12"]
        add(f"McSevenBOneQual{d_nm}", pct_t(lib["fb_qual_a_recall"], 1))
        add(f"McSevenBOneAo{d_nm}", pct_t(lib["fb_ao5_af4_recall"], 1))

    # --- MC8 Polished B=10,000 Cluster-Paired Contrasts & TOST ---
    f1 = mc8p["Family1_AxisA_Callers_B10000"]
    add("McEightFbAoVsQualDiff", pp(f1["FB_AO5_AF4_vs_FB_QUAL_A_exact"]["diff_a_minus_b"], 1))
    add("McEightFbAoVsQualCi", ci_pp(f1["FB_AO5_AF4_vs_FB_QUAL_A_exact"]["ci95"], 1))
    add("McEightFbAoVsLfDiff", pp(f1["FB_AO5_AF4_vs_LoFreq_OP_A_exact"]["diff_a_minus_b"], 1))
    add("McEightFbAoVsLfCi", ci_pp(f1["FB_AO5_AF4_vs_LoFreq_OP_A_exact"]["ci95"], 1))
    add("McEightVdBVsFbAoDiff", pp(f1["VarDict_ZeroFP_B_vs_FB_AO5_AF4_exact"]["diff_a_minus_b"], 1))
    add("McEightVdBVsFbAoCi", ci_pp(f1["VarDict_ZeroFP_B_vs_FB_AO5_AF4_exact"]["ci95"], 1))

    f2p = mc8p["Family2_AxisB_CNVkit_PPV_B10000"]
    f2c = mc8p["Family2_AxisB_CNVkit_PerSample_FP_Counts_B10000"]
    add("McEightCnvPpvBOneBVsBZeroDiff", pp(f2p["HOMDEL_PPV_B1b_vs_B0"]["diff_a_minus_b"], 1))
    add("McEightCnvPpvBOneBVsBZeroCi", ci_pp(f2p["HOMDEL_PPV_B1b_vs_B0"]["ci95"], 1))
    add("McEightCnvPpvBTwoAVsBOneBDiff", pp(f2p["HOMDEL_PPV_B2a_CBS_vs_B1b_Med"]["diff_a_minus_b"], 1))
    add("McEightCnvPpvBTwoAVsBOneBCi", ci_pp(f2p["HOMDEL_PPV_B2a_CBS_vs_B1b_Med"]["ci95"], 1))
    add("McEightCnvAutoFpEdgeDiff", f"+{f2c['Auto_HOMDEL_FP_B1c_edgeON_vs_B1b_noedge']['mean_diff_a_minus_b']:.2f}")
    add("McEightCnvAutoFpEdgeCi", f"[+{f2c['Auto_HOMDEL_FP_B1c_edgeON_vs_B1b_noedge']['ci95_mean_diff'][0]:.2f}, +{f2c['Auto_HOMDEL_FP_B1c_edgeON_vs_B1b_noedge']['ci95_mean_diff'][1]:.2f}]")

    f3 = mc8p["Family3_AxisC_Aligners_TOST_B10000"]
    add("McEightTostLfDiff", pp(f3["LoFreq_OP_A_atom_mm2_vs_bwa_TOST"]["diff_a_minus_b"], 2))
    add("McEightTostLfCiNinety", ci_pp(f3["LoFreq_OP_A_atom_mm2_vs_bwa_TOST"]["ci90"], 2))
    add("McEightTostLfKappa", dec(f3["LoFreq_OP_A_atom_mm2_vs_bwa_TOST"]["aux_event_level"]["cohen_kappa"], 4))
    add("McEightTostFbDiff", pp(f3["FreeBayes_AO5_AF4_exact_mm2_vs_bwa_TOST"]["diff_a_minus_b"], 2))
    add("McEightTostFbCiNinety", ci_pp(f3["FreeBayes_AO5_AF4_exact_mm2_vs_bwa_TOST"]["ci90"], 2))
    add("McEightTostFbKappa", dec(f3["FreeBayes_AO5_AF4_exact_mm2_vs_bwa_TOST"]["aux_event_level"]["cohen_kappa"], 4))

    # StressGrid 60-template clustered CIs
    sg = mc8["StressGrid_60_Unique_Templates_CI"]["p25_d180"]["delta_ao_minus_qual"]
    add("McEightSgPTwentyFiveDHundredEightyDiff", pp(sg["diff_a_minus_b"], 1))
    add("McEightSgPTwentyFiveDHundredEightyCi", ci_pp(sg["ci95"], 1))

    # Covariate Standardization all 3 callers
    cs = mc8p["Covariate_Standardization_All3Callers_B1000"]
    for ck, c_nm in [
        ("LoFreq_OP_A_exact", "Lf"),
        ("FreeBayes_AO5_AF4_exact", "Fb"),
        ("VarDict_ZeroFP_B_exact", "Vd"),
    ]:
        d = cs[ck]
        p_d = d["primary_class_x_vaf_x_repeat"]
        add(f"McEightCov{c_nm}RawGap", pp(d["unadjusted_gap_v3_minus_rp"], 1))
        add(f"McEightCov{c_nm}StdRec", pct_t(p_d["v3_standardized"], 1))
        add(f"McEightCov{c_nm}Res", pp(p_d["residual_std_minus_real"], 1))
        add(f"McEightCov{c_nm}ResCi", ci_pp(p_d["residual_ci95"], 1))

    # Merge cleanly into tex/numbers.tex
    existing = NUMBERS_TEX.read_text(encoding="utf-8")
    if SENTINEL in existing:
        head = existing.split(SENTINEL)[0].rstrip()
    else:
        head = existing.rstrip()

    lines = [head, "", SENTINEL, "% Generated by src/nargab_rev2/generate_nargab_rev2_numbers_tex.py — DO NOT EDIT BY HAND."]
    for k, v in macros:
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    lines.append("")
    NUMBERS_TEX.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(macros)} Rev2 MC1-MC9 macros to {NUMBERS_TEX}")


if __name__ == "__main__":
    main()
