#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 0b Preflight & Audit:
1. Deterministic 60% Train / 20% Val / 20% Locked Blind Test split at PATIENT_ID level.
2. Runtime guard preventing pilot scripts from reading Locked Blind Test.
3. Empirical MSK-IMPACT 2017 TMB denominator & Variant_Classification audit (on Train/Val only).
4. Unconfounded decomposition of V2's 2-pathway screening (`2,000 sampled` vs `8,945 HardRuleOnly`,
   and `1,383 LLM-Pass` vs `608 LLM-Reject` within the `1,991` valid API responses).
"""
from __future__ import annotations

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, ks_2samp
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
SRC_2017 = ROOT / "data" / "msk_impact_2017"
CH04_DIR = ROOT / "data" / "synthetic_ch04"
SPLIT_DIR = ROOT / "data" / "v3_pilot" / "splits"
EVAL_DIR = ROOT / "evaluation" / "v3_pilot"

SPLIT_SEED = 20261205

NONSYNONYMOUS_VC = {
    "Missense_Mutation",
    "Nonsense_Mutation",
    "Frame_Shift_Del",
    "Frame_Shift_Ins",
    "In_Frame_Del",
    "In_Frame_Ins",
    "Splice_Site",
    "Translation_Start_Site",
    "Nonstop_Mutation",
}

FEMALE_ONLY_KEYWORDS = (
    "ovarian", "ovary", "uterine", "endometrial", "cervical", "cervix",
    "vulva", "vagina", "fallopian", "gestational", "choriocarcinoma",
)
MALE_ONLY_KEYWORDS = (
    "prostate", "prostatic", "testicular", "testis", "seminoma", "non-seminomatous", "penile", "penis",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_tvd(s1: pd.Series, s2: pd.Series) -> float:
    p = s1.fillna("<NA>").astype(str).value_counts(normalize=True)
    q = s2.fillna("<NA>").astype(str).value_counts(normalize=True)
    keys = set(p.index) | set(q.index)
    return 0.5 * float(sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys))


def create_and_lock_patient_splits() -> dict:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    pat = pd.read_csv(SRC_2017 / "data_clinical_patient.txt", sep="\t", skiprows=4)
    sam = pd.read_csv(SRC_2017 / "data_clinical_sample.txt", sep="\t", skiprows=4)
    sam["PANEL_ID"] = sam["SAMPLE_ID"].str.extract(r"-(IM\d+)$")[0].fillna("OTHER")

    merged = sam.merge(pat, on="PATIENT_ID", how="left")
    # Build deterministic patient-level summary for stratification
    merged_sorted = merged.sort_values(["PATIENT_ID", "SAMPLE_ID"]).reset_index(drop=True)
    first_per_pat = merged_sorted.groupby("PATIENT_ID", sort=True).first().reset_index()
    sample_counts = merged_sorted.groupby("PATIENT_ID").size().rename("n_samples")
    first_per_pat = first_per_pat.merge(sample_counts, on="PATIENT_ID")

    ct_counts = first_per_pat["CANCER_TYPE"].fillna("UNKNOWN").value_counts()
    major_ct = set(ct_counts[ct_counts >= 15].index)
    first_per_pat["ct_stratum"] = first_per_pat["CANCER_TYPE"].fillna("UNKNOWN").map(
        lambda c: c if c in major_ct else "RARE_CANCER_STRATUM"
    )
    first_per_pat["sex_stratum"] = first_per_pat["SEX"].fillna("UNKNOWN").astype(str)
    first_per_pat["panel_stratum"] = first_per_pat["PANEL_ID"].astype(str)

    # Combine key; collapse any stratum < 5 into coarse fallback so StratifiedShuffleSplit never fails
    raw_key = (
        first_per_pat["ct_stratum"]
        + "|"
        + first_per_pat["sex_stratum"]
        + "|"
        + first_per_pat["panel_stratum"]
    )
    key_counts = raw_key.value_counts()
    strat_key = raw_key.map(lambda k: k if key_counts[k] >= 5 else "SMALL_CELL_POOL")

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=SPLIT_SEED)
    train_idx, temp_idx = next(sss1.split(first_per_pat, strat_key))

    temp_df = first_per_pat.iloc[temp_idx].reset_index(drop=True)
    temp_key = strat_key.iloc[temp_idx].reset_index(drop=True)
    temp_kc = temp_key.value_counts()
    temp_key_safe = temp_key.map(lambda k: k if temp_kc[k] >= 2 else "SMALL_CELL_POOL")

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SPLIT_SEED + 1)
    val_rel_idx, test_rel_idx = next(sss2.split(temp_df, temp_key_safe))

    split_labels = pd.Series(index=first_per_pat["PATIENT_ID"], dtype="object")
    split_labels.iloc[train_idx] = "train"
    split_labels.loc[temp_df.iloc[val_rel_idx]["PATIENT_ID"].values] = "val"
    split_labels.loc[temp_df.iloc[test_rel_idx]["PATIENT_ID"].values] = "locked_blind_test"

    assert split_labels.isna().sum() == 0, "Unassigned patients found"

    out_pat = first_per_pat[["PATIENT_ID", "SEX", "CANCER_TYPE", "PANEL_ID", "n_samples"]].copy()
    out_pat["split"] = out_pat["PATIENT_ID"].map(split_labels)
    out_pat = out_pat.sort_values("PATIENT_ID").reset_index(drop=True)

    split_file = SPLIT_DIR / "patient_splits_60_20_20.tsv"
    if split_file.exists():
        existing_sha = sha256_file(split_file)
        tmp_file = SPLIT_DIR / "patient_splits_60_20_20.tsv.check"
        out_pat.to_csv(tmp_file, sep="\t", index=False)
        new_sha = sha256_file(tmp_file)
        tmp_file.unlink()
        if existing_sha != new_sha:
            raise RuntimeError("Locked split file already exists with a different SHA-256!")
    else:
        out_pat.to_csv(split_file, sep="\t", index=False)

    merged_sorted["split"] = merged_sorted["PATIENT_ID"].map(split_labels)
    sample_split_file = SPLIT_DIR / "sample_splits_60_20_20.tsv"
    merged_sorted[["SAMPLE_ID", "PATIENT_ID", "PANEL_ID", "split"]].to_csv(
        sample_split_file, sep="\t", index=False
    )

    # Verify zero patient overlap across splits
    sets = {
        sp: set(out_pat.loc[out_pat["split"] == sp, "PATIENT_ID"])
        for sp in ("train", "val", "locked_blind_test")
    }
    assert len(sets["train"] & sets["val"]) == 0
    assert len(sets["train"] & sets["locked_blind_test"]) == 0
    assert len(sets["val"] & sets["locked_blind_test"]) == 0

    guard = {
        "split_seed": SPLIT_SEED,
        "patient_splits_sha256": sha256_file(split_file),
        "sample_splits_sha256": sha256_file(sample_split_file),
        "patients_per_split": out_pat["split"].value_counts().to_dict(),
        "samples_per_split": merged_sorted["split"].value_counts().to_dict(),
        "multi_sample_patients_total": int((out_pat["n_samples"] > 1).sum()),
        "zero_cross_split_patient_leakage": True,
        "blind_test_policy": "LOCKED during Stage 0 and Stage 1 pilot; pilot scripts must pass allow_blind_test=False",
    }
    (SPLIT_DIR / "LOCKED_BLIND_TEST_GUARD.json").write_text(
        json.dumps(guard, indent=2) + "\n", encoding="utf-8"
    )
    return guard


def load_allowed_samples(allow_blind_test: bool = False) -> pd.DataFrame:
    sample_splits = pd.read_csv(SPLIT_DIR / "sample_splits_60_20_20.tsv", sep="\t")
    if not allow_blind_test:
        sample_splits = sample_splits[sample_splits["split"].isin(["train", "val"])].copy()
    return sample_splits


def audit_source_tmb_and_provenance() -> dict:
    allowed = load_allowed_samples(allow_blind_test=False)
    allowed_set = set(allowed["SAMPLE_ID"])
    split_map = dict(zip(allowed["SAMPLE_ID"], allowed["split"]))

    sam = pd.read_csv(SRC_2017 / "data_clinical_sample.txt", sep="\t", skiprows=4)
    sam = sam[sam["SAMPLE_ID"].isin(allowed_set)].copy()
    sam["split"] = sam["SAMPLE_ID"].map(split_map)
    sam["PANEL_ID"] = sam["SAMPLE_ID"].str.extract(r"-(IM\d+)$")[0].fillna("OTHER")

    with (SRC_2017 / "data_mutations.txt").open("r", encoding="utf-8") as f:
        header_comments = [f.readline().strip(), f.readline().strip()]

    mut = pd.read_csv(SRC_2017 / "data_mutations.txt", sep="\t", skiprows=2, low_memory=False)
    mut_allowed = mut[mut["Tumor_Sample_Barcode"].isin(allowed_set)].copy()

    # Compare Candidate Rule A (strict 9 coding/splice nonsynonymous classes) vs Rule B (+ 5'Flank/Splice_Region)
    ns_strict = (
        mut_allowed[mut_allowed["Variant_Classification"].isin(NONSYNONYMOUS_VC)]
        .groupby("Tumor_Sample_Barcode")
        .size()
    )
    ns_all = mut_allowed.groupby("Tumor_Sample_Barcode").size()

    sam["ns_strict"] = sam["SAMPLE_ID"].map(ns_strict).fillna(0).astype(int)
    sam["ns_all"] = sam["SAMPLE_ID"].map(ns_all).fillna(0).astype(int)

    # Estimate coding footprint strictly on TRAIN split where ns_strict > 0 and TMB > 0
    train_pos = sam[(sam["split"] == "train") & (sam["ns_strict"] > 0) & (sam["TMB_NONSYNONYMOUS"] > 0)].copy()
    train_pos["implied_mb_strict"] = train_pos["ns_strict"] / train_pos["TMB_NONSYNONYMOUS"]
    train_pos["implied_mb_all"] = train_pos["ns_all"] / train_pos["TMB_NONSYNONYMOUS"]

    panel_mb_strict = train_pos.groupby("PANEL_ID")["implied_mb_strict"].median().to_dict()
    panel_mb_all = train_pos.groupby("PANEL_ID")["implied_mb_all"].median().to_dict()

    # Evaluate both rules on VAL split
    val = sam[sam["split"] == "val"].copy()
    val["pred_tmb_strict"] = val["ns_strict"] / val["PANEL_ID"].map(panel_mb_strict)
    val["pred_tmb_all"] = val["ns_all"] / val["PANEL_ID"].map(panel_mb_all)

    err_strict = np.abs(val["pred_tmb_strict"] - val["TMB_NONSYNONYMOUS"])
    err_all = np.abs(val["pred_tmb_all"] - val["TMB_NONSYNONYMOUS"])

    ss_res_strict = float(np.sum((val["TMB_NONSYNONYMOUS"] - val["pred_tmb_strict"]) ** 2))
    ss_tot = float(np.sum((val["TMB_NONSYNONYMOUS"] - val["TMB_NONSYNONYMOUS"].mean()) ** 2))
    r2_strict = 1.0 - ss_res_strict / ss_tot

    ss_res_all = float(np.sum((val["TMB_NONSYNONYMOUS"] - val["pred_tmb_all"]) ** 2))
    r2_all = 1.0 - ss_res_all / ss_tot

    # Inspect residual discrepancies > 0.05 on Val under strict rule
    disc = val[err_strict > 0.05].copy()
    disc_Flank_explain = int((np.abs(val["pred_tmb_all"] - val["TMB_NONSYNONYMOUS"]) <= 0.05).sum() - (err_strict <= 0.05).sum())

    return {
        "mutations_file_provenance_headers": header_comments,
        "mutations_file_sha256": sha256_file(SRC_2017 / "data_mutations.txt"),
        "train_val_sample_count": int(len(sam)),
        "panels_in_train_val": sam["PANEL_ID"].value_counts().to_dict(),
        "estimated_coding_mb_from_train": {
            "strict_9_nonsynonymous_classes": {k: round(float(v), 6) for k, v in panel_mb_strict.items()},
            "all_maf_rows_including_5flank_spliceregion": {k: round(float(v), 6) for k, v in panel_mb_all.items()},
        },
        "validation_split_tmb_reproduction": {
            "n_val_samples": int(len(val)),
            "rule_A_strict_9_classes": {
                "r2": round(r2_strict, 6),
                "mae": round(float(err_strict.mean()), 6),
                "max_abs_err": round(float(err_strict.max()), 6),
                "within_0.05_mut_per_mb_rate": round(float((err_strict <= 0.05).mean()), 6),
                "n_discrepant_gt_0.05": int(len(disc)),
            },
            "rule_B_all_maf_classes_incl_promoter_5flank": {
                "r2": round(r2_all, 6),
                "mae": round(float(err_all.mean()), 6),
                "max_abs_err": round(float(err_all.max()), 6),
                "within_0.05_mut_per_mb_rate": round(float((err_all <= 0.05).mean()), 6),
                "n_discrepant_gt_0.05": int((err_all > 0.05).sum()),
            },
            "discrepancies_explained_by_5flank_or_spliceregion": disc_Flank_explain,
        },
    }


def parse_variants_safe(val: object) -> list[dict]:
    if isinstance(val, list):
        return val
    if pd.isna(val) or not str(val).strip():
        return []
    try:
        out = ast.literal_eval(str(val))
        return [x for x in out if isinstance(x, dict)] if isinstance(out, list) else []
    except Exception:
        return []


def has_anatomical_sex_conflict(gender: str, diag: str) -> bool:
    g = str(gender).strip()
    d = str(diag).lower()
    if g in ("男", "Male", "M"):
        return any(kw in d for kw in FEMALE_ONLY_KEYWORDS)
    if g in ("女", "Female", "F"):
        return any(kw in d for kw in MALE_ONLY_KEYWORDS)
    return False


def audit_v2_two_pathway_selection_bias() -> dict:
    raw_csv = CH04_DIR / "raw_synthetic_data.csv"
    aud_csv = CH04_DIR / "audited_synthetic_data.csv"
    log_json = CH04_DIR / "audit_log.json"
    if not (raw_csv.exists() and aud_csv.exists() and log_json.exists()):
        return {"status": "missing_local_v2_ch04_files"}

    raw_df = pd.read_csv(raw_csv)
    aud_df = pd.read_csv(aud_csv)
    logs = json.loads(log_json.read_text(encoding="utf-8"))

    aud_md5 = md5_file(aud_csv)
    raw_df["_variants"] = raw_df["somatic_variants"].map(parse_variants_safe)
    raw_df["_n_var"] = raw_df["_variants"].map(len)
    raw_df["_genes"] = raw_df["_variants"].map(lambda vs: {str(v.get("gene")) for v in vs if v.get("gene")})
    raw_df["_tmb"] = pd.to_numeric(raw_df["biomarkers.tmb"], errors="coerce").fillna(0.0)
    raw_df["_anat_conflict"] = [
        has_anatomical_sex_conflict(g, d)
        for g, d in zip(raw_df["patient_info.gender"], raw_df["patient_info.pathological_diagnosis"])
    ]
    raw_df["_high_tmb_low_var"] = (raw_df["_tmb"] >= 20.0) & (raw_df["_n_var"] <= 2)
    raw_df["_zero_tmb_high_var"] = (raw_df["_tmb"] < 0.5) & (raw_df["_n_var"] >= 8)

    status_by_id = {}
    stage_by_id = {}
    reason_by_id = {}
    for entry in logs:
        rid = int(entry["record_id"])
        status_by_id[rid] = entry["status"]
        stage_by_id[rid] = entry["stage"]
        reason_by_id[rid] = str(entry.get("reason", ""))

    raw_df["log_status"] = raw_df.index.map(status_by_id)
    raw_df["log_stage"] = raw_df.index.map(stage_by_id)
    raw_df["log_reason"] = raw_df.index.map(reason_by_id)
    raw_df["is_api_error"] = raw_df["log_reason"].str.contains("LLM Error:", na=False)

    sampled_2000 = raw_df[raw_df["log_stage"] == "LLM"].copy()
    unsampled_8945 = raw_df[raw_df["log_stage"] == "HardRuleOnly"].copy()
    valid_api = sampled_2000[~sampled_2000["is_api_error"]].copy()
    llm_pass = valid_api[valid_api["log_status"] == "PASS"].copy()
    llm_reject = valid_api[valid_api["log_status"] == "REJECT"].copy()
    api_err = sampled_2000[sampled_2000["is_api_error"]].copy()

    # Top-30 genes from full raw pool for consistent comparison
    gene_counts = Counter(g for gs in raw_df["_genes"] for g in gs)
    top30 = [g for g, _ in gene_counts.most_common(30)]

    def compare_groups(a: pd.DataFrame, b: pd.DataFrame) -> dict:
        if len(a) == 0 or len(b) == 0:
            return {"n_group_a": int(len(a)), "n_group_b": int(len(b)), "status": "skipped_empty_group"}
        ks_tmb = ks_2samp(a["_tmb"], b["_tmb"])
        ks_nvar = ks_2samp(a["_n_var"], b["_n_var"])
        gene_diffs = [
            abs(a["_genes"].map(lambda gs, g=g: g in gs).mean() - b["_genes"].map(lambda gs, g=g: g in gs).mean())
            for g in top30
        ]
        return {
            "n_group_a": int(len(a)),
            "n_group_b": int(len(b)),
            "gender_tvd": round(compute_tvd(a["patient_info.gender"], b["patient_info.gender"]), 5),
            "female_rate_a": round(float((a["patient_info.gender"] == "女").mean()), 5),
            "female_rate_b": round(float((b["patient_info.gender"] == "女").mean()), 5),
            "diagnosis_tvd": round(
                compute_tvd(a["patient_info.pathological_diagnosis"], b["patient_info.pathological_diagnosis"]), 5
            ),
            "tmb_ks_stat": round(float(ks_tmb.statistic), 5),
            "tmb_ks_pvalue": round(float(ks_tmb.pvalue), 6),
            "tmb_median_a": round(float(a["_tmb"].median()), 4),
            "tmb_median_b": round(float(b["_tmb"].median()), 4),
            "tmb_ge10_rate_a": round(float((a["_tmb"] >= 10).mean()), 5),
            "tmb_ge10_rate_b": round(float((b["_tmb"] >= 10).mean()), 5),
            "variant_count_ks_stat": round(float(ks_nvar.statistic), 5),
            "variant_count_ks_pvalue": round(float(ks_nvar.pvalue), 6),
            "variant_count_mean_a": round(float(a["_n_var"].mean()), 4),
            "variant_count_mean_b": round(float(b["_n_var"].mean()), 4),
            "top30_gene_mae": round(float(np.mean(gene_diffs)), 5),
            "top30_gene_max_diff": round(float(np.max(gene_diffs)), 5),
            "anatomical_sex_conflict_rate_a": round(float(a["_anat_conflict"].mean()), 5),
            "anatomical_sex_conflict_rate_b": round(float(b["_anat_conflict"].mean()), 5),
            "high_tmb_low_var_rate_a": round(float(a["_high_tmb_low_var"].mean()), 5),
            "high_tmb_low_var_rate_b": round(float(b["_high_tmb_low_var"].mean()), 5),
        }

    # Objective predicate enrichment in LLM-Reject vs LLM-Pass (Fisher exact)
    def predicate_enrichment(col: str) -> dict:
        if len(llm_reject) == 0 or len(llm_pass) == 0:
            return {
                "unsampled_hardrule_positive": int(unsampled_8945[col].sum()),
                "unsampled_hardrule_rate": round(float(unsampled_8945[col].mean()), 5) if len(unsampled_8945) else 0.0,
                "status": "no_llm_split_in_this_file",
            }
        rej_pos = int(llm_reject[col].sum())
        rej_neg = int(len(llm_reject) - rej_pos)
        pas_pos = int(llm_pass[col].sum())
        pas_neg = int(len(llm_pass) - pas_pos)
        odds, pval = fisher_exact([[rej_pos, rej_neg], [pas_pos, pas_neg]])
        return {
            "reject_positive": rej_pos,
            "reject_rate": round(rej_pos / max(1, len(llm_reject)), 5),
            "pass_positive": pas_pos,
            "pass_rate": round(pas_pos / max(1, len(llm_pass)), 5),
            "unsampled_hardrule_positive": int(unsampled_8945[col].sum()),
            "unsampled_hardrule_rate": round(float(unsampled_8945[col].mean()), 5),
            "fisher_odds_ratio": None if not np.isfinite(odds) else round(float(odds), 4),
            "fisher_pvalue": float(pval),
        }

    return {
        "audited_csv_md5": aud_md5,
        "matches_published_v1_md5": aud_md5 == "293b7374de1d02aebdc09bf88b2874f2",
        "counts": {
            "raw_total": int(len(raw_df)),
            "sampled_for_llm": int(len(sampled_2000)),
            "unsampled_hardrule_only": int(len(unsampled_8945)),
            "llm_pass": int(len(llm_pass)),
            "llm_content_reject": int(len(llm_reject)),
            "llm_api_402_error_excluded": int(len(api_err)),
            "released_total": int(len(aud_df)),
        },
        "check_1_randomization_balance_sampled2000_vs_unsampled8945": compare_groups(
            sampled_2000, unsampled_8945
        ),
        "check_2_causal_filter_shift_llmpass1383_vs_prefilter1991": compare_groups(
            llm_pass, valid_api
        ),
        "check_3_rejected608_vs_passed1383": compare_groups(
            llm_reject, llm_pass
        ),
        "check_4_published_two_pathways_llmpass1383_vs_hardrule8945": compare_groups(
            llm_pass, unsampled_8945
        ),
        "objective_input_predicate_audit": {
            "anatomical_sex_organ_conflict": predicate_enrichment("_anat_conflict"),
            "tmb_ge20_with_le2_variants": predicate_enrichment("_high_tmb_low_var"),
            "tmb_lt0.5_with_ge8_variants": predicate_enrichment("_zero_tmb_high_var"),
        },
    }


def main() -> None:
    guard = create_and_lock_patient_splits()
    tmb_audit = audit_source_tmb_and_provenance()
    v2_bias_audit = audit_v2_two_pathway_selection_bias()

    report = {
        "stage": "Stage_0b_Preflight_Split_TMB_and_V2_Pathway_Audit",
        "patient_split_guard": guard,
        "source_tmb_and_provenance_audit": tmb_audit,
        "v2_two_pathway_selection_bias_audit": v2_bias_audit,
    }
    out_file = EVAL_DIR / "stage0b_audit_report.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
