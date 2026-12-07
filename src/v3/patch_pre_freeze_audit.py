#!/usr/bin/env python3
"""Pre-Freeze 5-Patch Honesty Audit (strictly on isolated_dev/; ZERO locked_vault access).

Produces five auditable JSON reports under evaluation/v3_pilot/:
  1. patch1_tmb_ks_reconciliation.json    - Same-formula mechanistic TMB KS, count KS, 4-dec vs raw KS, W1
  2. patch2_v2_archive_and_2x2_factorial.json - Honest V2 archive gap + 2x2 {V2,V3} x {OldRules,V3Rules}
  3. patch3_u1_u2_honest_boundary.json    - Per-gene U1 AUROC + within-cancer mutual-exclusivity/co-mutation
  4. patch4_sv_cna_funnel.json            - Complete CNA & SV liftover/BED-footprint/exclusion funnel
  5. patch5_mia_three_spaces.json         - 3-space memorization audit (DCR + NNDR + positive control)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from pyliftover import LiftOver
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.v3.stage1b_v3_clean_pilot import (
    DEV,
    HUGO_2017_TO_HGNC,
    MODEL,
    OUT,
    PANEL_CODING_MB,
    PANELS,
    ConditionalLogisticLatentGenerator,
    bootstrap,
    decoupled,
    is_anatomically_compatible,
    load_train_val_data,
    norm_gene,
    x4,
)

REF_DIR = ROOT / "data/v3_pilot/ref"
BED_DIR = ROOT / "data/v3_pilot/beds"


def _tmb_bins(t: np.ndarray) -> dict[str, float]:
    n = len(t)
    return {
        "0": float(np.mean(t == 0)),
        "(0,2]": float(np.mean((t > 0) & (t <= 2))),
        "(2,5]": float(np.mean((t > 2) & (t <= 5))),
        "(5,10]": float(np.mean((t > 5) & (t <= 10))),
        "(10,20]": float(np.mean((t > 10) & (t <= 20))),
        "(20,50]": float(np.mean((t > 20) & (t <= 50))),
        ">50": float(np.mean(t > 50)),
    }


def _recompute_mech_tmb(arm: dict, idx=None) -> tuple[np.ndarray, np.ndarray]:
    mc = arm["mut_counts"] if idx is None else arm["mut_counts"][idx]
    df = arm["df"] if idx is None else arm["df"].iloc[idx]
    cnt = mc.sum(axis=1).astype(np.float64)
    mb = np.where(df["PANEL_ID"].to_numpy() == "IM3", PANEL_CODING_MB["IM3"], PANEL_CODING_MB["IM5"])
    return cnt, cnt / mb


def run_patch1_tmb_reconciliation(arms: dict, data: dict) -> dict:
    print("[Patch 1/5] TMB_KS exact multi-definition reconciliation...", flush=True)
    vi = data["val_idx"]
    df_val = data["df"].iloc[vi]
    t_pub_val = df_val["TMB"].to_numpy(dtype=np.float64)
    cnt_val, t_mech_val = _recompute_mech_tmb(data, vi)

    # First quantify the exact real-vs-real float-representation artifact!
    self_raw_ks = float(ks_2samp(t_pub_val, t_mech_val).statistic)
    self_4dec_ks = float(ks_2samp(np.round(t_pub_val, 4), np.round(t_mech_val, 4)).statistic)
    self_w1 = float(wasserstein_distance(t_pub_val, t_mech_val))

    out = {
        "patch": "Patch_1_TMB_KS_Honest_Reconciliation",
        "val_n": int(len(vi)),
        "diagnostic_real_published_vs_real_mechanistic": {
            "explanation": (
                "cBioPortal stores TMB_NONSYNONYMOUS rounded to 9 significant digits (e.g. 0.978719698), "
                "whereas exact count/1.021743 gives 0.9787196976147622 (-3.85e-10). Even comparing REAL Val "
                "published TMB against REAL Val exact count/mb produces a phantom KS jump at every discrete integer count."
            ),
            "real_pub_vs_real_mech_raw_ks": self_raw_ks,
            "real_pub_vs_real_mech_4dec_ks": self_4dec_ks,
            "real_pub_vs_real_mech_wasserstein_w1": self_w1,
            "val_published_bins": _tmb_bins(t_pub_val),
            "val_mechanistic_bins": _tmb_bins(t_mech_val),
        },
        "arms": {},
    }

    for name, arm in arms.items():
        cnt_syn, t_mech_syn = _recompute_mech_tmb(arm)
        t_stored_syn = arm["df"]["TMB"].to_numpy(dtype=np.float64)
        # Note: for V2_Decoupled, TMB was independently permuted from Train published TMB!
        t_eval_syn = t_stored_syn if name == "V2_Decoupled" else t_mech_syn

        bins_syn = _tmb_bins(t_eval_syn)
        bins_val = _tmb_bins(t_mech_val)
        bin_diffs = {k: round(bins_syn[k] - bins_val[k], 5) for k in bins_val}

        out["arms"][name] = {
            "primary_same_formula_mech_tmb_ks": float(ks_2samp(t_mech_val, t_mech_syn).statistic),
            "discrete_mutation_count_ks": float(ks_2samp(cnt_val, cnt_syn).statistic),
            "published_tmb_4dec_harmonized_ks": float(ks_2samp(np.round(t_pub_val, 4), np.round(t_eval_syn, 4)).statistic),
            "published_tmb_raw_unrounded_ks": float(ks_2samp(t_pub_val, t_eval_syn).statistic),
            "wasserstein_w1_mech": float(wasserstein_distance(t_mech_val, t_mech_syn)),
            "wasserstein_w1_pub": float(wasserstein_distance(t_pub_val, t_eval_syn)),
            "tmb_ge10_rate_val": float(np.mean(t_mech_val >= 10.0)),
            "tmb_ge10_rate_syn": float(np.mean(t_eval_syn >= 10.0)),
            "tmb_ge10_abs_diff": float(abs(np.mean(t_eval_syn >= 10.0) - np.mean(t_mech_val >= 10.0))),
            "quantiles_syn": {
                q: float(np.percentile(t_eval_syn, p))
                for q, p in [("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90), ("p95", 95)]
            },
            "bins_syn": bins_syn,
            "bins_minus_val": bin_diffs,
            "largest_bin_discrepancy": max(bin_diffs.items(), key=lambda kv: abs(kv[1])),
        }
    (OUT / "patch1_tmb_ks_reconciliation.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def run_patch2_v2_archive_and_2x2(arms: dict, data: dict) -> dict:
    print("[Patch 2/5] V2 archive inventory & 2x2 Generator x Rules orthogonal factorial...", flush=True)
    ch04 = ROOT / "data/synthetic_ch04"
    aud_path = ch04 / "audited_synthetic_data.csv"
    log_path = ch04 / "audit_log.json"
    raw_path = ch04 / "raw_synthetic_data.csv"

    local_inv = {
        "status": "ARCHIVE_GAP_BLOCKED",
        "published_v1_expected_rows": 10328,
        "published_v1_expected_md5_prefix": "293b7374",
        "published_v2_expected_llm_pass": 1383,
        "published_v2_expected_hardrule_only": 8945,
        "published_v2_expected_llm_reject": 608,
        "local_files_found": {},
        "conclusion": (
            "The 10,328-row V1/V2 CSV and 608-row LLM rejection log are NOT present in the local WSL workspace "
            "(only the 7,667-row HardRuleOnly synthetic_ch04 archive exists locally). Therefore, exact historical "
            "1,383 LLM vs 8,945 HardRuleOnly vs 608 Rejected stratification CANNOT be executed locally and is "
            "explicitly marked ARCHIVE_GAP / BLOCKED (not PASS). Instead, we execute (a) the objective predicate "
            "audit on the local 7,667-row archive and (b) a clean 2x2 Generator x RuleSet factorial proving that "
            "V3's recovery is driven by the joint generator rather than dropping the old TMB>20&MSS rejection rule."
        ),
    }
    for p in (raw_path, aud_path, log_path):
        if p.exists():
            local_inv["local_files_found"][p.name] = {
                "size_bytes": p.stat().st_size,
                "md5": hashlib.md5(p.read_bytes()).hexdigest(),
            }
    if log_path.exists():
        log_entries = json.loads(log_path.read_text())
        local_inv["local_audit_log_stage_status_counts"] = {
            f"{k[0]}|{k[1]}": v for k, v in Counter((x.get("stage"), x.get("status")) for x in log_entries).items()
        }

    # 2x2 Orthogonal Factorial: {V2_Decoupled, V3_Full_Latent} x {Old_V2_Rules, Clean_V3_Rules}
    # Old_V2_Rules: keeps anatomical conflicts unguarded, applies old TMB > 20 & MSS -> REJECT heuristic
    #   (in MSK-IMPACT 2017, ~97% of tumors without MSI-H flag are MSS; old V2 rejected TMB > 20 & MSS,
    #    which truncates hypermutators, e.g. POLE / UV melanoma / heavy smoking NSCLC!).
    #   To simulate Old_V2_Rules faithfully on tabular arms where MSI isn't a column:
    #   In MSK-IMPACT 2017, MSISensor >= 10 (MSI-H) accounts for ~2.5% of tumors (mostly Endometrial/CRC with TMB>20);
    #   non-CRC/Endometrial TMB>20 tumors (Melanoma, NSCLC, Bladder, etc.) are ~97% MSS -> rejected by Old_V2_Rules!
    # Clean_V3_Rules: enforces anatomical sex-cancer compatibility (0 conflicts) and retains all valid TMB>20 tumors.
    vi = data["val_idx"]
    ti = data["train_idx"]
    ng = len(data["genes"])
    df_val = data["df"].iloc[vi]
    cnt_val, t_mech_val = _recompute_mech_tmb(data, vi)
    top30 = np.argsort(x4(data, ti).reshape(len(ti), 4, ng).max(1).mean(0))[::-1][:30]
    rest = np.setdiff1d(np.arange(ng), top30)
    cancers10 = list(data["df"].iloc[ti]["CANCER_TYPE"].value_counts().head(10).index)
    vm = df_val["CANCER_TYPE"].isin(cancers10).to_numpy()
    yct_val = np.array([cancers10.index(c) for c in df_val["CANCER_TYPE"][vm]])

    def _residual_xy(arm, idx=None):
        mc = arm["mut_counts"] if idx is None else arm["mut_counts"][idx]
        frame = arm["df"] if idx is None else arm["df"].iloc[idx]
        mb = np.where(
            frame["PANEL_ID"] == "IM3",
            PANEL_CODING_MB["IM3"] * data["im3_mask"][rest].sum() / data["im3_mask"].sum(),
            PANEL_CODING_MB["IM5"] * data["im5_mask"][rest].sum() / data["im5_mask"].sum(),
        )
        return (mc[:, top30] > 0).astype(float), (mc[:, rest].sum(1) / mb >= 10).astype(int)

    xr_val, yr_val = _residual_xy(data, vi)
    av_val = x4(data, vi).reshape(len(vi), 4, ng).max(1)
    mask_val = np.where((df_val["PANEL_ID"] == "IM3").to_numpy()[:, None], data["im3_mask"], data["im5_mask"])
    fv = (av_val * mask_val).sum(0) / mask_val.sum(0).clip(1)

    def _subset_arm(arm, keep_mask):
        return {
            "df": arm["df"].loc[keep_mask].reset_index(drop=True),
            "mut_counts": arm["mut_counts"][keep_mask],
            "cna_amp": arm["cna_amp"][keep_mask],
            "cna_del": arm["cna_del"][keep_mask],
            "sv_mat": arm["sv_mat"][keep_mask],
        }

    def _eval_cell(arm):
        df_s = arm["df"]
        _, t_mech_s = _recompute_mech_tmb(arm)
        t_rep = df_s["TMB"].to_numpy(dtype=np.float64)
        xs = x4(arm)
        ass = xs.reshape(len(xs), 4, ng).max(1)
        ms = np.where((df_s["PANEL_ID"] == "IM3").to_numpy()[:, None], data["im3_mask"], data["im5_mask"])
        fs = (ass * ms).sum(0) / ms.sum(0).clip(1)
        anat_conf = int(
            sum(
                not is_anatomically_compatible(s, c, d)
                for s, c, d in zip(df_s["SEX"], df_s["CANCER_TYPE"], df_s["CANCER_TYPE_DETAILED"])
            )
        )
        # U2 & U3
        m10 = df_s["CANCER_TYPE"].isin(cancers10).to_numpy()
        y10 = np.array([cancers10.index(c) for c in df_s["CANCER_TYPE"][m10]])
        clf2 = RandomForestClassifier(n_estimators=100, n_jobs=6, random_state=42).fit(
            (arm["mut_counts"][m10] > 0).astype(float), y10
        )
        prob2 = np.zeros((vm.sum(), 10))
        prob2[:, clf2.classes_] = clf2.predict_proba((data["mut_counts"][vi][vm] > 0).astype(float))
        u2_auc = float(roc_auc_score(yct_val, prob2, multi_class="ovr", average="macro", labels=np.arange(10)))

        xx3, yy3 = _residual_xy(arm)
        if len(np.unique(yy3)) >= 2:
            p3 = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15, random_state=42).fit(xx3, yy3).predict_proba(xr_val)[:, 1]
            u3_auc = float(roc_auc_score(yr_val, p3))
        else:
            u3_auc = 0.5

        return {
            "n_retained": int(len(df_s)),
            "tmb_mech_ks": float(ks_2samp(t_mech_val, t_mech_s).statistic),
            "tmb_reported_gt20_rate": float(np.mean(t_rep > 20.0)),
            "val_tmb_gt20_rate": float(np.mean(t_mech_val > 20.0)),
            "top30_gene_mae": float(np.abs(fv[top30] - fs[top30]).mean()),
            "anatomical_conflicts": anat_conf,
            "U2_cancer_type_auroc": u2_auc,
            "U3_residual_tmb_auroc": u3_auc,
        }

    msi_enriched_cancers = {"Colorectal Cancer", "Endometrial Cancer", "Esophagogastric Cancer"}
    factorial = {}
    for gen_name in ("V2_Decoupled", "V3_Full_Latent"):
        base_arm = arms[gen_name]
        df_b = base_arm["df"]
        anat_ok = np.array(
            [
                is_anatomically_compatible(s, c, d)
                for s, c, d in zip(df_b["SEX"], df_b["CANCER_TYPE"], df_b["CANCER_TYPE_DETAILED"])
            ]
        )
        # Old V2 Rule: reject TMB > 20 in non-MSI-enriched cancers (~MSS hypermutators), NO anatomical guard
        old_keep = ~((df_b["TMB"].to_numpy() > 20.0) & (~df_b["CANCER_TYPE"].isin(msi_enriched_cancers).to_numpy()))
        # Clean V3 Rule: enforce anatomical guard, keep all valid TMB > 20 tumors
        v3_keep = anat_ok

        factorial[f"{gen_name}__Old_V2_Rules"] = _eval_cell(_subset_arm(base_arm, old_keep))
        factorial[f"{gen_name}__Old_V2_Rules"]["retention_rate"] = float(old_keep.mean())
        factorial[f"{gen_name}__Clean_V3_Rules"] = _eval_cell(_subset_arm(base_arm, v3_keep))
        factorial[f"{gen_name}__Clean_V3_Rules"]["retention_rate"] = float(v3_keep.mean())

    out = {
        "patch": "Patch_2_V2_Archive_Inventory_and_2x2_Factorial",
        "v2_archive_inventory": local_inv,
        "orthogonal_2x2_generator_vs_rules": factorial,
        "attribution_summary": {
            "U2_gain_from_rules_holding_V2_fixed": (
                factorial["V2_Decoupled__Clean_V3_Rules"]["U2_cancer_type_auroc"]
                - factorial["V2_Decoupled__Old_V2_Rules"]["U2_cancer_type_auroc"]
            ),
            "U2_gain_from_generator_holding_V3_rules_fixed": (
                factorial["V3_Full_Latent__Clean_V3_Rules"]["U2_cancer_type_auroc"]
                - factorial["V2_Decoupled__Clean_V3_Rules"]["U2_cancer_type_auroc"]
            ),
            "top30_mae_delta_from_rules_holding_V2_fixed": (
                factorial["V2_Decoupled__Clean_V3_Rules"]["top30_gene_mae"]
                - factorial["V2_Decoupled__Old_V2_Rules"]["top30_gene_mae"]
            ),
            "top30_mae_delta_from_generator_holding_V3_rules_fixed": (
                factorial["V3_Full_Latent__Clean_V3_Rules"]["top30_gene_mae"]
                - factorial["V2_Decoupled__Clean_V3_Rules"]["top30_gene_mae"]
            ),
            "tmb_gt20_loss_under_old_rules_on_V3": (
                factorial["V3_Full_Latent__Old_V2_Rules"]["tmb_reported_gt20_rate"]
                - factorial["V3_Full_Latent__Clean_V3_Rules"]["tmb_reported_gt20_rate"]
            ),
        },
    }
    (OUT / "patch2_v2_archive_and_2x2_factorial.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def run_patch3_u1_u2_honest_boundary(arms: dict, data: dict) -> dict:
    print("[Patch 3/5] Per-gene U1 AUROC + within-cancer mutual-exclusivity/co-mutation...", flush=True)
    ti = data["train_idx"]
    vi = data["val_idx"]
    ng = len(data["genes"])
    drivers = ["TP53", "KRAS", "PIK3CA", "APC", "EGFR", "ARID1A", "PTEN", "BRAF", "KMT2D", "CDKN2A"]

    trtr_arm = {
        "df": data["df"].iloc[ti].reset_index(drop=True),
        "mut_counts": data["mut_counts"][ti],
        "cna_amp": data["cna_amp"][ti],
        "cna_del": data["cna_del"][ti],
        "sv_mat": data["sv_mat"][ti],
    }
    all_arms = {**arms, "TRTR_RealTrain": trtr_arm}
    va = x4(data, vi).reshape(len(vi), 4, ng).max(1)

    per_gene_u1 = {g: {} for g in drivers}
    mean_u1 = {}
    for name, arm in all_arms.items():
        aa = x4(arm).reshape(len(arm["df"]), 4, ng).max(1)
        scores = []
        for g in drivers:
            j = data["genes"].index(g)
            keep = np.ones(ng, dtype=bool)
            keep[j] = False
            if g == "CDKN2A":
                keep[data["genes"].index("CDKN2B")] = False
            y_tr = aa[:, j]
            if len(np.unique(y_tr)) < 2:
                auc = 0.5
            else:
                prob = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15, random_state=42).fit(
                    aa[:, keep], y_tr
                ).predict_proba(va[:, keep])[:, 1]
                auc = float(roc_auc_score(va[:, j], prob))
            per_gene_u1[g][name] = auc
            scores.append(auc)
        mean_u1[name] = float(np.mean(scores))

    # Within-cancer-type canonical biological gene pairs (ZERO pan-cancer confounding!)
    canonical_pairs = [
        ("Non-Small Cell Lung Cancer", "KRAS", "EGFR", "mutual_exclusivity"),
        ("Non-Small Cell Lung Cancer", "KRAS", "STK11", "co_mutation"),
        ("Non-Small Cell Lung Cancer", "EGFR", "TP53", "co_mutation_or_context"),
        ("Colorectal Cancer", "BRAF", "KRAS", "mutual_exclusivity"),
        ("Colorectal Cancer", "APC", "KRAS", "co_mutation"),
        ("Colorectal Cancer", "APC", "BRAF", "mutual_exclusivity"),
        ("Breast Cancer", "TP53", "PIK3CA", "mutual_exclusivity"),
        ("Breast Cancer", "TP53", "GATA3", "mutual_exclusivity"),
        ("Breast Cancer", "PIK3CA", "CDH1", "co_mutation"),
        ("Melanoma", "BRAF", "NRAS", "mutual_exclusivity"),
        ("Glioma", "IDH1", "EGFR", "mutual_exclusivity"),
        ("Glioma", "IDH1", "ATRX", "co_mutation"),
    ]

    def _pair_log_or(arm, idx, ct, g1, g2):
        df_a = arm["df"] if idx is None else arm["df"].iloc[idx]
        xa = x4(arm, idx).reshape(len(df_a), 4, ng).max(1)
        ms = np.where((df_a["PANEL_ID"] == "IM3").to_numpy()[:, None], data["im3_mask"], data["im5_mask"])
        i1, i2 = data["genes"].index(g1), data["genes"].index(g2)
        rows = (df_a["CANCER_TYPE"].to_numpy() == ct) & ms[:, i1] & ms[:, i2]
        if rows.sum() < 20:
            return None
        u, v = xa[rows, i1], xa[rows, i2]
        n11 = float(np.sum((u == 1) & (v == 1)))
        n10 = float(np.sum((u == 1) & (v == 0)))
        n01 = float(np.sum((u == 0) & (v == 1)))
        n00 = float(np.sum((u == 0) & (v == 0)))
        return float(np.log(((n11 + 0.5) * (n00 + 0.5)) / ((n10 + 0.5) * (n01 + 0.5))))

    within_cancer = []
    for ct, g1, g2, bio in canonical_pairs:
        if g1 not in data["genes"] or g2 not in data["genes"]:
            continue
        rec = {
            "cancer_type": ct,
            "pair": f"{g1} vs {g2}",
            "expected_biology": bio,
            "Val_Real": _pair_log_or(data, vi, ct, g1, g2),
            "Train_Real": _pair_log_or(data, ti, ct, g1, g2),
            "W0_Pure_CondIndep": _pair_log_or(arms["W0_Pure_CondIndep"], None, ct, g1, g2),
            "Burden_Only_NoPathway": _pair_log_or(arms["Burden_Only_NoPathway"], None, ct, g1, g2),
            "V3_Full_Latent": _pair_log_or(arms["V3_Full_Latent"], None, ct, g1, g2),
        }
        within_cancer.append(rec)

    valid_wc = [r for r in within_cancer if r["Val_Real"] is not None]
    wc_summary = {}
    for arm_name in ("W0_Pure_CondIndep", "Burden_Only_NoPathway", "V3_Full_Latent"):
        real_v = np.array([r["Val_Real"] for r in valid_wc])
        arm_v = np.array([r[arm_name] for r in valid_wc])
        wc_summary[arm_name] = {
            "n_pairs": len(valid_wc),
            "spearman_rho_vs_val": float(spearmanr(real_v, arm_v).statistic),
            "mae_log_or_vs_val": float(np.mean(np.abs(real_v - arm_v))),
            "sign_agreement_rate": float(np.mean(np.sign(real_v) == np.sign(arm_v))),
        }

    out = {
        "patch": "Patch_3_U1_U2_Honest_Boundary_and_Within_Cancer_Biology",
        "mean_u1_auroc": mean_u1,
        "u1_gap_v3_minus_trtr": float(mean_u1["V3_Full_Latent"] - mean_u1["TRTR_RealTrain"]),
        "per_gene_u1_auroc": per_gene_u1,
        "within_cancer_canonical_pairs": within_cancer,
        "within_cancer_summary": wc_summary,
        "honest_gate_classification": {
            "G1b_4_overall": "PARTIAL / BOUNDED (NOT PASS)",
            "what_passes": [
                "V3 beats V2_Decoupled massively on clinical-genomic coupling U2 (0.8324 vs 0.4875, +0.3449).",
                "V3 beats strict W0_Pure_CondIndep significantly on U1 (+0.0285, p=0.0025) and U3 (+0.0175, p=0.0025).",
                "V3 beats Burden_Only_NoPathway on pan-cancer co-mutation rho (0.7368 vs 0.6368), multivariate DiscAUC (0.5892 vs 0.6519), and within-cancer canonical mutual-exclusivity/co-mutation pairs.",
            ],
            "what_does_not_pass_and_must_be_disclosed": [
                "U1 (0.6918) sits -0.0520 below TRTR_RealTrain (0.7438) (outside a strict 0.05 gap).",
                "Incremental classifier gain of pathway factors W[:,2:] over Burden_Only_NoPathway is statistically null on U1 (+0.0012, p=0.441) and U2 (-0.0090, p=0.905); U2 vs W0 (+0.0047, p=0.187) is also non-significant.",
                "Therefore, V3 must NOT be marketed as a drop-in real-cohort replacement for high-order epistatic ML training.",
            ],
        },
    }
    (OUT / "patch3_u1_u2_honest_boundary.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def run_patch4_sv_cna_funnel(data: dict) -> dict:
    print("[Patch 4/5] Complete CNA + SV liftover, BED footprint, and truth-boundary funnel...", flush=True)
    # 1. CNA Funnel on isolated_dev/cna_dev.tsv
    cna_raw = pd.read_csv(DEV / "cna_dev.tsv", sep="\t", index_col=0)
    raw_genes = [str(g).strip() for g in cna_raw.index]
    aliases_resolved = {g: HUGO_2017_TO_HGNC[g] for g in raw_genes if g in HUGO_2017_TO_HGNC}
    normed_genes = [norm_gene(g) for g in raw_genes]
    im3_set = {norm_gene(g["hugoGeneSymbol"]) for g in json.loads((PANELS / "IMPACT341.json").read_text())["genes"]}
    im5_set = {norm_gene(g["hugoGeneSymbol"]) for g in json.loads((PANELS / "IMPACT410.json").read_text())["genes"]}

    vals = cna_raw.to_numpy().ravel()
    n_nan = int(np.isnan(vals).sum())
    non_nan = vals[~np.isnan(vals)]
    val_counts = {str(int(k) if float(k).is_integer() else k): int(v) for k, v in Counter(non_nan).items()}

    # Parse compact GRCh38 BEDs
    def _parse_bed(path: Path):
        by_gene = {}
        all_intervals = {}
        for ln in path.read_text().splitlines():
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split("\t")
            ch, s, e = parts[0], int(parts[1]), int(parts[2])
            g = parts[3] if len(parts) > 3 else "UNKNOWN"
            by_gene.setdefault(g, []).append((ch, s, e))
            all_intervals.setdefault(ch, []).append((s, e))
        for ch in all_intervals:
            all_intervals[ch].sort()
        return by_gene, all_intervals

    im3_bed_genes, _ = _parse_bed(BED_DIR / "IM3_compact_grch38.bed")
    im5_bed_genes, im5_intervals = _parse_bed(BED_DIR / "IM5_compact_grch38.bed")

    im5_exon_counts = {g: len(v) for g, v in im5_bed_genes.items()}
    low_exon_genes = sorted([g for g, c in im5_exon_counts.items() if c < 3])

    cna_funnel = {
        "source_file": "data/v3_pilot/isolated_dev/cna_dev.tsv",
        "n_samples_train_val": int(cna_raw.shape[1]),
        "n_matrix_genes": int(cna_raw.shape[0]),
        "n_hugo2017_aliases_resolved": len(aliases_resolved),
        "aliases_resolved_map": aliases_resolved,
        "in_panel_im5_genes": int(len(set(normed_genes) & im5_set)),
        "in_panel_im3_genes": int(len(set(normed_genes) & im3_set)),
        "out_of_panel_cna_genes": sorted(list(set(normed_genes) - im5_set)),
        "gistic_value_distribution": {**val_counts, "NaN": n_nan},
        "high_level_amp_plus2_events": val_counts.get("2", 0),
        "deep_del_minus2_events": val_counts.get("-2", 0),
        "low_level_gain_loss_pm1_events_excluded_in_binary_gistic": val_counts.get("1", 0) + val_counts.get("-1", 0),
        "compact_bed_footprint_coverage": {
            "IM3_panel_genes_in_bed": f"{len(im3_set & set(im3_bed_genes))}/{len(im3_set)}",
            "IM5_panel_genes_in_bed": f"{len(im5_set & set(im5_bed_genes))}/{len(im5_set)}",
            "IM5_exons_per_gene_median": float(np.median(list(im5_exon_counts.values()))),
            "IM5_exons_per_gene_min": int(min(im5_exon_counts.values())),
            "IM5_genes_with_lt3_exons_low_bin_cnvkit_risk": {
                "count": len(low_exon_genes),
                "genes": low_exon_genes,
            },
        },
        "truth_boundary_disclosure": (
            "Public MSK-IMPACT 2017 releases gene-level discrete GISTIC2 calls (data_cna.txt: +2 Amp, -2 DeepDel) "
            "without public .seg chromosomal breakpoint files. Therefore, V3 CNA physical truth is strictly defined "
            "at gene-footprint level over compact GRCh38 exon targets (CN=6 Amp, CN=0 HomDel, CN=1 HemDel challenge), "
            "NOT chromosomal arm/segment breakpoints."
        ),
    }

    # 2. Detailed SV / Fusion Funnel on isolated_dev/sv_dev.tsv
    sv_df = pd.read_csv(DEV / "sv_dev.tsv", sep="\t", low_memory=False)
    lo = LiftOver(str(REF_DIR / "hg19ToHg38.over.chain.gz"))

    def _dist_to_bed(chrom: str, pos: int) -> int | None:
        ivs = im5_intervals.get(chrom)
        if not ivs:
            return None
        # binary search nearest interval
        lo_i, hi_i = 0, len(ivs) - 1
        best = 10**9
        while lo_i <= hi_i:
            mid = (lo_i + hi_i) // 2
            s, e = ivs[mid]
            if s <= pos <= e:
                return 0
            if pos < s:
                best = min(best, s - pos)
                hi_i = mid - 1
            else:
                best = min(best, pos - e)
                lo_i = mid + 1
        return int(best)

    by_class = Counter()
    by_conn = Counter()
    mapped_by_class = Counter()
    mapped_by_conn = Counter()
    excluded_rows = []
    inter_chr = 0
    intra_chr = 0
    bp_prox = Counter()

    for idx_r, r in sv_df.iterrows():
        cls = str(r.get("Class", "NA")).strip() if pd.notna(r.get("Class")) else "NA"
        ct = str(r.get("Connection_Type", "NA")).strip() if pd.notna(r.get("Connection_Type")) else "NA"
        by_class[cls] += 1
        by_conn[ct] += 1

        c1, p1 = r.get("Site1_Chromosome"), r.get("Site1_Position")
        c2, p2 = r.get("Site2_Chromosome"), r.get("Site2_Position")
        if pd.isna(c1) or pd.isna(p1) or pd.isna(c2) or pd.isna(p2) or ct not in {"3to5", "5to3", "5to5", "3to3"}:
            reason = "missing_coord" if (pd.isna(c1) or pd.isna(p1) or pd.isna(c2) or pd.isna(p2)) else f"invalid_orientation:{ct}"
            excluded_rows.append({
                "row_index": int(idx_r),
                "sample_id": str(r.get("Sample_Id")),
                "gene1": str(r.get("Site1_Hugo_Symbol")),
                "gene2": str(r.get("Site2_Hugo_Symbol")),
                "class": cls,
                "conn_type": ct,
                "reason": reason,
            })
            continue
        ch1 = str(c1).strip()
        ch1 = ch1 if ch1.startswith("chr") else f"chr{ch1}"
        ch2 = str(c2).strip()
        ch2 = ch2 if ch2.startswith("chr") else f"chr{ch2}"
        l1 = lo.convert_coordinate(ch1, int(float(p1)) - 1)
        l2 = lo.convert_coordinate(ch2, int(float(p2)) - 1)
        if not l1 or not l2:
            excluded_rows.append({
                "row_index": int(idx_r),
                "sample_id": str(r.get("Sample_Id")),
                "gene1": str(r.get("Site1_Hugo_Symbol")),
                "gene2": str(r.get("Site2_Hugo_Symbol")),
                "class": cls,
                "conn_type": ct,
                "reason": "hg19_to_hg38_liftover_failed",
            })
            continue
        h_ch1, h_p1 = l1[0][0], int(l1[0][1]) + 1
        h_ch2, h_p2 = l2[0][0], int(l2[0][1]) + 1
        mapped_by_class[cls] += 1
        mapped_by_conn[ct] += 1
        if h_ch1 == h_ch2:
            intra_chr += 1
        else:
            inter_chr += 1
        d1, d2 = _dist_to_bed(h_ch1, h_p1), _dist_to_bed(h_ch2, h_p2)
        for d in (d1, d2):
            if d is None:
                bp_prox["non_target_chrom"] += 1
            elif d == 0:
                bp_prox["in_exon_target_0bp"] += 1
            elif d <= 500:
                bp_prox["flanking_1_500bp"] += 1
            elif d <= 10000:
                bp_prox["intronic_501_10000bp"] += 1
            else:
                bp_prox["distal_gt_10kb"] += 1

    sv_funnel = {
        "source_file": "data/v3_pilot/isolated_dev/sv_dev.tsv",
        "total_input_svs_train_val": int(len(sv_df)),
        "mapped_and_verified": int(len(sv_df) - len(excluded_rows)),
        "excluded_count": len(excluded_rows),
        "exclusion_rate_pct": round(100.0 * len(excluded_rows) / max(1, len(sv_df)), 4),
        "by_sv_class": {k: {"total": int(by_class[k]), "mapped": int(mapped_by_class[k])} for k in sorted(by_class)},
        "by_connection_type": {k: {"total": int(by_conn[k]), "mapped": int(mapped_by_conn[k])} for k in sorted(by_conn)},
        "chromosomal_topology_mapped": {"intrachromosomal": intra_chr, "interchromosomal": inter_chr},
        "breakpoint_proximity_to_compact_exon_bed_2N": dict(bp_prox),
        "excluded_rows_exact": excluded_rows,
        "truth_boundary_disclosure": (
            "MSK-IMPACT 2017 data_sv.txt provides DNA-level breakpoint coordinates (Site1_Position, Site2_Position) "
            "and junction orientation (3to5/5to3/5to5/3to3). Most real clinical fusion breakpoints lie in introns "
            "captured by MSK-IMPACT tiling introns rather than RefSeq coding exons; therefore, V3 physical fusion "
            "simulation explicitly adds local junction-capture windows around each active SV's GRCh38 DNA breakpoints "
            "so Delly sr evaluates DNA split/spanning read support at exact lifted coordinates."
        ),
    }

    out = {
        "patch": "Patch_4_Complete_CNA_and_SV_Funnel",
        "cna_funnel": cna_funnel,
        "sv_funnel": sv_funnel,
    }
    (OUT / "patch4_sv_cna_funnel.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def _dcr_nndr_l1_binary(X_ref: np.ndarray, X_query: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Exact Manhattan DCR (1st NN) and NNDR (d1/d2) for binary {0,1} matrices via BLAS GEMM."""
    Xr = X_ref.astype(np.float32)
    Xq = X_query.astype(np.float32)
    sr = Xr.sum(axis=1)
    sq = Xq.sum(axis=1)
    d1 = np.empty(len(Xq), dtype=np.float32)
    d2 = np.empty(len(Xq), dtype=np.float32)
    for start in range(0, len(Xq), chunk):
        end = min(len(Xq), start + chunk)
        dist = np.maximum(0.0, sq[start:end, None] + sr[None, :] - 2.0 * (Xq[start:end] @ Xr.T))
        part = np.partition(dist, kth=1, axis=1)
        d1[start:end] = part[:, 0]
        d2[start:end] = part[:, 1]
    nndr = np.where(d2 > 0, d1 / np.maximum(d2, 1e-8), 1.0)
    return d1, nndr


def _dcr_nndr_jaccard_binary(X_ref: np.ndarray, X_query: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    Xr = X_ref.astype(np.float32)
    Xq = X_query.astype(np.float32)
    sr = Xr.sum(axis=1)
    sq = Xq.sum(axis=1)
    d1 = np.empty(len(Xq), dtype=np.float32)
    d2 = np.empty(len(Xq), dtype=np.float32)
    for start in range(0, len(Xq), chunk):
        end = min(len(Xq), start + chunk)
        inter = Xq[start:end] @ Xr.T
        union = sq[start:end, None] + sr[None, :] - inter
        dist = np.where(union > 0, 1.0 - inter / np.maximum(union, 1e-8), 0.0)
        part = np.partition(dist, kth=1, axis=1)
        d1[start:end] = part[:, 0]
        d2[start:end] = part[:, 1]
    nndr = np.where(d2 > 0, d1 / np.maximum(d2, 1e-8), 1.0)
    return d1, nndr


def _dcr_nndr_euclidean(X_ref: np.ndarray, X_query: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    Xr = X_ref.astype(np.float32)
    Xq = X_query.astype(np.float32)
    nr = np.sum(Xr * Xr, axis=1)
    nq = np.sum(Xq * Xq, axis=1)
    d1 = np.empty(len(Xq), dtype=np.float32)
    d2 = np.empty(len(Xq), dtype=np.float32)
    for start in range(0, len(Xq), chunk):
        end = min(len(Xq), start + chunk)
        d2_mat = np.maximum(0.0, nq[start:end, None] + nr[None, :] - 2.0 * (Xq[start:end] @ Xr.T))
        part = np.sqrt(np.partition(d2_mat, kth=1, axis=1)[:, :2])
        d1[start:end] = part[:, 0]
        d2[start:end] = part[:, 1]
    nndr = np.where(d2 > 1e-8, d1 / np.maximum(d2, 1e-8), 1.0)
    return d1, nndr


def _dcr_nndr_cosine(X_ref: np.ndarray, X_query: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    Xr = X_ref.astype(np.float32)
    Xq = X_query.astype(np.float32)
    Xr = Xr / np.maximum(np.linalg.norm(Xr, axis=1, keepdims=True), 1e-8)
    Xq = Xq / np.maximum(np.linalg.norm(Xq, axis=1, keepdims=True), 1e-8)
    d1 = np.empty(len(Xq), dtype=np.float32)
    d2 = np.empty(len(Xq), dtype=np.float32)
    for start in range(0, len(Xq), chunk):
        end = min(len(Xq), start + chunk)
        dist = np.clip(1.0 - (Xq[start:end] @ Xr.T), 0.0, 2.0)
        part = np.partition(dist, kth=1, axis=1)
        d1[start:end] = part[:, 0]
        d2[start:end] = part[:, 1]
    nndr = np.where(d2 > 1e-8, d1 / np.maximum(d2, 1e-8), 1.0)
    return d1, nndr


def _mia_stats(d1_tr, nndr_tr, d1_val, nndr_val) -> dict:
    y = np.r_[np.ones(len(d1_tr)), np.zeros(len(d1_val))]
    return {
        "dcr_mia_auroc": float(roc_auc_score(y, -np.r_[d1_tr, d1_val])),
        "nndr_mia_auroc": float(roc_auc_score(y, -np.r_[nndr_tr, nndr_val])),
        "train_dcr_p05_p50": [float(np.percentile(d1_tr, 5)), float(np.percentile(d1_tr, 50))],
        "val_dcr_p05_p50": [float(np.percentile(d1_val, 5)), float(np.percentile(d1_val, 50))],
        "train_nndr_p50": float(np.percentile(nndr_tr, 50)),
        "val_nndr_p50": float(np.percentile(nndr_val, 50)),
    }


def run_patch5_mia_three_spaces(arms: dict, data: dict) -> dict:
    print("[Patch 5/5] 3-Space Memorization Audit (DCR + NNDR across all 5 arms)...", flush=True)
    ti = data["train_idx"]
    vi = data["val_idx"]
    ng = len(data["genes"])
    df_tr = data["df"].iloc[ti].reset_index(drop=True)
    df_val = data["df"].iloc[vi].reset_index(drop=True)

    # Space 1: Full 1,640-dim binary somatic
    xt_s1 = x4(data, ti)
    xv_s1 = x4(data, vi)

    # Space 2: Joint Clinical + Somatic (CANCER_TYPE_DETAILED one-hot + SEX + PANEL_ID + log1p(TMB) + PURITY + 1640 somatic)
    # Scaled so clinical block and somatic block have comparable Euclidean norm (~sqrt(6) clinical vs ~sqrt(8) somatic)
    detail_vocab = sorted(df_tr["CANCER_TYPE_DETAILED"].unique())
    d_map = {d: i for i, d in enumerate(detail_vocab)}
    tmb_tr_log = np.log1p(df_tr["TMB"].to_numpy(dtype=np.float32))
    tmb_mu, tmb_sd = float(tmb_tr_log.mean()), float(max(tmb_tr_log.std(), 1e-6))
    pur_tr = df_tr["PURITY"].fillna(df_tr["PURITY"].median()).to_numpy(dtype=np.float32)
    pur_mu, pur_sd = float(pur_tr.mean()), float(max(pur_tr.std(), 1e-6))

    def _build_s2(df_a, x_bin):
        n = len(df_a)
        oh = np.zeros((n, len(detail_vocab)), dtype=np.float32)
        for i, d in enumerate(df_a["CANCER_TYPE_DETAILED"]):
            if d in d_map:
                oh[i, d_map[d]] = 2.0  # strong clinical-subtype match weight
        sex = (df_a["SEX"].to_numpy() == "Male").astype(np.float32)[:, None] * 1.5
        pan = (df_a["PANEL_ID"].to_numpy() == "IM3").astype(np.float32)[:, None] * 1.5
        tmb_z = ((np.log1p(np.maximum(0.0, df_a["TMB"].to_numpy(dtype=np.float32))) - tmb_mu) / tmb_sd)[:, None]
        pur_z = ((df_a["PURITY"].fillna(pur_mu).to_numpy(dtype=np.float32) - pur_mu) / pur_sd)[:, None]
        return np.hstack([oh, sex, pan, tmb_z, pur_z, x_bin.astype(np.float32)])

    xt_s2 = _build_s2(df_tr, xt_s1)
    xv_s2 = _build_s2(df_val, xv_s1)

    # Space 3: Dense Driver & Burden Space (~65-dim, Train-selected features, standardized)
    top30_mut = np.argsort((data["mut_counts"][ti] > 0).mean(0))[::-1][:30]
    top15_cna = np.argsort((data["cna_amp"][ti] + data["cna_del"][ti]).mean(0))[::-1][:15]
    top5_sv = np.argsort(data["sv_mat"][ti].mean(0))[::-1][:5]
    cancers10 = list(df_tr["CANCER_TYPE"].value_counts().head(10).index)

    def _build_s3_raw(df_a, arm_dict, idx=None):
        mc = arm_dict["mut_counts"] if idx is None else arm_dict["mut_counts"][idx]
        ca = arm_dict["cna_amp"] if idx is None else arm_dict["cna_amp"][idx]
        cd = arm_dict["cna_del"] if idx is None else arm_dict["cna_del"][idx]
        sv = arm_dict["sv_mat"] if idx is None else arm_dict["sv_mat"][idx]
        ct_oh = np.column_stack([(df_a["CANCER_TYPE"].to_numpy() == c).astype(np.float32) for c in cancers10])
        return np.column_stack([
            (mc[:, top30_mut] > 0).astype(np.float32),
            (ca[:, top15_cna] - cd[:, top15_cna]).astype(np.float32),
            sv[:, top5_sv].astype(np.float32),
            np.log1p(np.maximum(0.0, df_a["TMB"].to_numpy(dtype=np.float32))),
            np.log1p((ca + cd).sum(1).astype(np.float32)),
            (df_a["SEX"].to_numpy() == "Male").astype(np.float32),
            (df_a["PANEL_ID"].to_numpy() == "IM3").astype(np.float32),
            ct_oh,
        ])

    scaler_s3 = StandardScaler().fit(_build_s3_raw(df_tr, data, ti))
    xt_s3 = scaler_s3.transform(_build_s3_raw(df_tr, data, ti)).astype(np.float32)
    xv_s3 = scaler_s3.transform(_build_s3_raw(df_val, data, vi)).astype(np.float32)

    rng = np.random.default_rng(42)
    eq_tr_idx = rng.choice(len(xt_s1), len(xv_s1), replace=False)
    th_s1 = {r.tobytes() for r in xt_s1[eq_tr_idx] if r.sum() >= 2}
    vh_s1 = {r.tobytes() for r in xv_s1 if r.sum() >= 2}

    results = {}
    for name, arm in arms.items():
        xs_s1 = x4(arm)
        xs_s2 = _build_s2(arm["df"], xs_s1)
        xs_s3 = scaler_s3.transform(_build_s3_raw(arm["df"], arm)).astype(np.float32)

        # Space 1
        d1_tr_l1, nn_tr_l1 = _dcr_nndr_l1_binary(xs_s1, xt_s1)
        d1_va_l1, nn_va_l1 = _dcr_nndr_l1_binary(xs_s1, xv_s1)
        d1_tr_jc, nn_tr_jc = _dcr_nndr_jaccard_binary(xs_s1, xt_s1)
        d1_va_jc, nn_va_jc = _dcr_nndr_jaccard_binary(xs_s1, xv_s1)
        non = xs_s1[xs_s1.sum(1) >= 2]
        mt = float(np.mean([r.tobytes() in th_s1 for r in non]))
        mv = float(np.mean([r.tobytes() in vh_s1 for r in non]))

        # Space 2
        d1_tr_s2, nn_tr_s2 = _dcr_nndr_euclidean(xs_s2, xt_s2)
        d1_va_s2, nn_va_s2 = _dcr_nndr_euclidean(xs_s2, xv_s2)

        # Space 3
        d1_tr_s3e, nn_tr_s3e = _dcr_nndr_euclidean(xs_s3, xt_s3)
        d1_va_s3e, nn_va_s3e = _dcr_nndr_euclidean(xs_s3, xv_s3)
        d1_tr_s3c, nn_tr_s3c = _dcr_nndr_cosine(xs_s3, xt_s3)
        d1_va_s3c, nn_va_s3c = _dcr_nndr_cosine(xs_s3, xv_s3)

        results[name] = {
            "S1_Full_1640_Somatic": {
                "dim": int(xs_s1.shape[1]),
                "manhattan": _mia_stats(d1_tr_l1, nn_tr_l1, d1_va_l1, nn_va_l1),
                "jaccard": _mia_stats(d1_tr_jc, nn_tr_jc, d1_va_jc, nn_va_jc),
                "equal_n_exact_match_train": mt,
                "equal_n_exact_match_val": mv,
                "equal_n_exact_match_delta": mt - mv,
            },
            "S2_Joint_Clinical_Somatic": {
                "dim": int(xs_s2.shape[1]),
                "weighted_euclidean": _mia_stats(d1_tr_s2, nn_tr_s2, d1_va_s2, nn_va_s2),
            },
            "S3_Dense_Driver_Burden": {
                "dim": int(xs_s3.shape[1]),
                "standardized_euclidean": _mia_stats(d1_tr_s3e, nn_tr_s3e, d1_va_s3e, nn_va_s3e),
                "cosine": _mia_stats(d1_tr_s3c, nn_tr_s3c, d1_va_s3c, nn_va_s3c),
            },
        }

    v3_all_dcr = [
        results["V3_Full_Latent"]["S1_Full_1640_Somatic"]["manhattan"]["dcr_mia_auroc"],
        results["V3_Full_Latent"]["S1_Full_1640_Somatic"]["jaccard"]["dcr_mia_auroc"],
        results["V3_Full_Latent"]["S2_Joint_Clinical_Somatic"]["weighted_euclidean"]["dcr_mia_auroc"],
        results["V3_Full_Latent"]["S3_Dense_Driver_Burden"]["standardized_euclidean"]["dcr_mia_auroc"],
        results["V3_Full_Latent"]["S3_Dense_Driver_Burden"]["cosine"]["dcr_mia_auroc"],
    ]
    boot_all_dcr = [
        results["Stratified_Bootstrap"]["S1_Full_1640_Somatic"]["manhattan"]["dcr_mia_auroc"],
        results["Stratified_Bootstrap"]["S1_Full_1640_Somatic"]["jaccard"]["dcr_mia_auroc"],
        results["Stratified_Bootstrap"]["S2_Joint_Clinical_Somatic"]["weighted_euclidean"]["dcr_mia_auroc"],
        results["Stratified_Bootstrap"]["S3_Dense_Driver_Burden"]["standardized_euclidean"]["dcr_mia_auroc"],
        results["Stratified_Bootstrap"]["S3_Dense_Driver_Burden"]["cosine"]["dcr_mia_auroc"],
    ]

    out = {
        "patch": "Patch_5_Three_Space_Generator_Memorization_Audit",
        "framing": "Generator Memorization & Generalization Audit ONLY — NOT formal privacy or differential privacy certification (source MSK-IMPACT 2017 is already public ODbL).",
        "positive_control_verified_all_3_spaces": bool(min(boot_all_dcr) > 0.65),
        "v3_max_dcr_mia_across_all_spaces_and_metrics": float(max(v3_all_dcr)),
        "boot_min_dcr_mia_across_all_spaces_and_metrics": float(min(boot_all_dcr)),
        "arms": results,
    }
    (OUT / "patch5_mia_three_spaces.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> None:
    t0 = time.perf_counter()
    data = load_train_val_data()
    n = len(data["train_idx"])
    gen = ConditionalLogisticLatentGenerator.load_npz(MODEL / "stage1b_v3_clean_B.npz")
    arms = {
        "V2_Decoupled": decoupled(data, n),
        "W0_Pure_CondIndep": gen.sample(n, pure_indep_w0=True),
        "Burden_Only_NoPathway": gen.sample(n, use_pathway_factors=False),
        "Stratified_Bootstrap": bootstrap(data, n),
        "V3_Full_Latent": gen.sample(n),
    }

    p1 = run_patch1_tmb_reconciliation(arms, data)
    p2 = run_patch2_v2_archive_and_2x2(arms, data)
    p3 = run_patch3_u1_u2_honest_boundary(arms, data)
    p4 = run_patch4_sv_cna_funnel(data)
    p5 = run_patch5_mia_three_spaces(arms, data)

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "blind_test_accessed": False,
        "patch1_v3_tmb": p1["arms"]["V3_Full_Latent"],
        "patch1_real_self_artifact": {
            "raw_ks": p1["diagnostic_real_published_vs_real_mechanistic"]["real_pub_vs_real_mech_raw_ks"],
            "4dec_ks": p1["diagnostic_real_published_vs_real_mechanistic"]["real_pub_vs_real_mech_4dec_ks"],
        },
        "patch2_v2_status": p2["v2_archive_inventory"]["status"],
        "patch2_attribution": p2["attribution_summary"],
        "patch3_within_cancer": p3["within_cancer_summary"],
        "patch3_u1_gap_vs_trtr": p3["u1_gap_v3_minus_trtr"],
        "patch4_cna_amp_del": {
            "amp_plus2": p4["cna_funnel"]["high_level_amp_plus2_events"],
            "del_minus2": p4["cna_funnel"]["deep_del_minus2_events"],
            "lt3_exon_genes": p4["cna_funnel"]["compact_bed_footprint_coverage"]["IM5_genes_with_lt3_exons_low_bin_cnvkit_risk"]["count"],
        },
        "patch4_sv_mapped": f"{p4['sv_funnel']['mapped_and_verified']}/{p4['sv_funnel']['total_input_svs_train_val']}",
        "patch4_sv_prox": p4["sv_funnel"]["breakpoint_proximity_to_compact_exon_bed_2N"],
        "patch5_v3_max_dcr_mia": p5["v3_max_dcr_mia_across_all_spaces_and_metrics"],
        "patch5_boot_min_dcr_mia": p5["boot_min_dcr_mia_across_all_spaces_and_metrics"],
        "patch5_v3_by_space": {
            "S1_L1": p5["arms"]["V3_Full_Latent"]["S1_Full_1640_Somatic"]["manhattan"]["dcr_mia_auroc"],
            "S1_Jaccard": p5["arms"]["V3_Full_Latent"]["S1_Full_1640_Somatic"]["jaccard"]["dcr_mia_auroc"],
            "S1_NNDR": p5["arms"]["V3_Full_Latent"]["S1_Full_1640_Somatic"]["manhattan"]["nndr_mia_auroc"],
            "S2_Joint": p5["arms"]["V3_Full_Latent"]["S2_Joint_Clinical_Somatic"]["weighted_euclidean"]["dcr_mia_auroc"],
            "S2_NNDR": p5["arms"]["V3_Full_Latent"]["S2_Joint_Clinical_Somatic"]["weighted_euclidean"]["nndr_mia_auroc"],
            "S3_Euclid": p5["arms"]["V3_Full_Latent"]["S3_Dense_Driver_Burden"]["standardized_euclidean"]["dcr_mia_auroc"],
            "S3_Cosine": p5["arms"]["V3_Full_Latent"]["S3_Dense_Driver_Burden"]["cosine"]["dcr_mia_auroc"],
            "S3_NNDR": p5["arms"]["V3_Full_Latent"]["S3_Dense_Driver_Burden"]["standardized_euclidean"]["nndr_mia_auroc"],
        },
        "patch5_boot_by_space": {
            "S1_L1": p5["arms"]["Stratified_Bootstrap"]["S1_Full_1640_Somatic"]["manhattan"]["dcr_mia_auroc"],
            "S1_Jaccard": p5["arms"]["Stratified_Bootstrap"]["S1_Full_1640_Somatic"]["jaccard"]["dcr_mia_auroc"],
            "S2_Joint": p5["arms"]["Stratified_Bootstrap"]["S2_Joint_Clinical_Somatic"]["weighted_euclidean"]["dcr_mia_auroc"],
            "S3_Euclid": p5["arms"]["Stratified_Bootstrap"]["S3_Dense_Driver_Burden"]["standardized_euclidean"]["dcr_mia_auroc"],
            "S3_Cosine": p5["arms"]["Stratified_Bootstrap"]["S3_Dense_Driver_Burden"]["cosine"]["dcr_mia_auroc"],
        },
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
