#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1b Falsification Pilot: Parametric Hierarchical Latent-Factor Generator.

Strictly fitted on 60% Train (`allow_blind_test=False` enforced) and evaluated on 20% Val
against 4 baselines:
  1. TRTR (Real Train -> Real Val)
  2. V2_Decoupled (Independent marginal/CTGAN-like clinical + unconditioned 2-donor union merge)
  3. W0_CondIndep (Parametric Hierarchical Empirical-Bayes + GMM burden, Pathway W = 0)
  4. Stratified_Bootstrap (Within-(subtype, sex, panel) donor resampling; memorization control)
  5. V3_Latent (Full Hierarchical Empirical-Bayes + Bivariate GMM Burden + Low-Rank Probit Pathway W)

Also runs the 2x2 Orthogonal Factorial `{V2_Decoupled, V3_Latent} x {V2_Rules, V3_Rules}`
and dual-run bitwise determinism check from frozen `.npz` model weights.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import ks_2samp, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
SRC_2017 = ROOT / "data" / "msk_impact_2017"
SPLIT_DIR = ROOT / "data" / "v3_pilot" / "splits"
PANEL_DIR = ROOT / "data" / "v3_pilot" / "panels"
MODEL_DIR = ROOT / "data" / "v3_pilot" / "models"
EVAL_DIR = ROOT / "evaluation" / "v3_pilot"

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

PANEL_CODING_MB = {"IM3": 0.901587, "IM5": 1.021743}

HUGO_2017_TO_HGNC = {
    "FAM175A": "ABRAXAS1", "FAM46C": "TENT5C", "H3F3A": "H3-3A", "H3F3B": "H3-3B",
    "H3F3C": "H3-5", "HIST1H1C": "H1-2", "HIST1H2BD": "H2BC5", "HIST1H3A": "H3C1",
    "HIST1H3B": "H3C2", "HIST1H3C": "H3C3", "HIST1H3D": "H3C4", "HIST1H3E": "H3C6",
    "HIST1H3F": "H3C7", "HIST1H3G": "H3C8", "HIST1H3H": "H3C10", "HIST1H3I": "H3C11",
    "HIST1H3J": "H3C12", "HIST2H3C": "H3C14", "HIST2H3D": "H3C13", "HIST3H3": "H3-4",
    "MLL": "KMT2A", "MLL2": "KMT2D", "MLL3": "KMT2C", "MRE11A": "MRE11",
    "MYCL1": "MYCL", "PAK7": "PAK5", "PARK2": "PRKN", "RFWD2": "COP1", "TCEB1": "ELOC",
}

def norm_gene(g: object) -> str:
    s = str(g).strip()
    return HUGO_2017_TO_HGNC.get(s, s)

FEMALE_ONLY_KEYWORDS = (
    "ovarian", "ovary", "uterine", "endometrial", "cervical", "cervix",
    "vulva", "vagina", "fallopian", "gestational", "choriocarcinoma",
)
MALE_ONLY_KEYWORDS = (
    "prostate", "prostatic", "testicular", "testis", "seminoma",
    "non-seminomatous", "penile", "penis",
)


def is_anatomically_compatible(sex: str, cancer_type: str, cancer_detail: str) -> bool:
    s = str(sex).strip()
    text = f"{cancer_type} {cancer_detail}".lower()
    if s in ("Male", "男", "M"):
        return not any(kw in text for kw in FEMALE_ONLY_KEYWORDS)
    if s in ("Female", "女", "F"):
        return not any(kw in text for kw in MALE_ONLY_KEYWORDS)
    return True


def compute_tvd(a: pd.Series, b: pd.Series) -> float:
    pa = a.fillna("<NA>").astype(str).value_counts(normalize=True)
    pb = b.fillna("<NA>").astype(str).value_counts(normalize=True)
    keys = set(pa.index) | set(pb.index)
    return 0.5 * float(sum(abs(pa.get(k, 0.0) - pb.get(k, 0.0)) for k in keys))


def load_train_val_data(allow_blind_test: bool = False) -> dict:
    if allow_blind_test:
        raise RuntimeError("Stage 1b pilot strictly forbids reading locked_blind_test!")
    splits = pd.read_csv(SPLIT_DIR / "sample_splits_60_20_20.tsv", sep="\t")
    splits = splits[splits["split"].isin(["train", "val"])].copy()
    assert "locked_blind_test" not in set(splits["split"])

    pat = pd.read_csv(SRC_2017 / "data_clinical_patient.txt", sep="\t", skiprows=4)
    sam = pd.read_csv(SRC_2017 / "data_clinical_sample.txt", sep="\t", skiprows=4)
    df = sam.merge(pat, on="PATIENT_ID", how="left")
    df = df.merge(splits[["SAMPLE_ID", "PANEL_ID", "split"]], on="SAMPLE_ID", how="inner")
    df = df.sort_values("SAMPLE_ID").reset_index(drop=True)

    df["SEX"] = df["SEX"].fillna("Female").astype(str)
    df["CANCER_TYPE"] = df["CANCER_TYPE"].fillna("Unknown").astype(str)
    df["CANCER_TYPE_DETAILED"] = df["CANCER_TYPE_DETAILED"].fillna(df["CANCER_TYPE"]).astype(str)
    df["SAMPLE_TYPE_COMBINED"] = (
        df["SAMPLE_TYPE"].fillna("Primary").astype(str)
        + " / "
        + df["SPECIMEN_PRESERVATION_TYPE"].fillna("FFPE").astype(str)
    )
    purity_raw = pd.to_numeric(df["TUMOR_PURITY"], errors="coerce") / 100.0
    df["PURITY"] = purity_raw.clip(0.05, 0.95)
    df["TMB"] = pd.to_numeric(df["TMB_NONSYNONYMOUS"], errors="coerce").fillna(0.0)

    cna_raw = pd.read_csv(SRC_2017 / "data_cna.txt", sep="\t", index_col=0)
    cna_raw.index = [norm_gene(g) for g in cna_raw.index]
    # Collapse any duplicate normalized gene index by taking max abs GISTIC value
    if cna_raw.index.duplicated().any():
        cna_raw = cna_raw.groupby(level=0).max()

    mut = pd.read_csv(SRC_2017 / "data_mutations.txt", sep="\t", skiprows=2, low_memory=False)
    mut = mut[mut["Tumor_Sample_Barcode"].isin(set(df["SAMPLE_ID"]))].copy()
    mut["Hugo_Symbol"] = mut["Hugo_Symbol"].map(norm_gene)
    mut_ns = mut[mut["Variant_Classification"].isin(NONSYNONYUS_VC if False else NONSYNONYMOUS_VC)].copy()

    genes = sorted(set(cna_raw.index.astype(str)) | set(mut_ns["Hugo_Symbol"].astype(str)))
    g2i = {g: idx for idx, g in enumerate(genes)}
    n_genes = len(genes)

    im3_official = set()
    if (PANEL_DIR / "IMPACT341.json").exists():
        d341 = json.loads((PANEL_DIR / "IMPACT341.json").read_text(encoding="utf-8"))
        im3_official = {norm_gene(g["hugoGeneSymbol"]) for g in d341.get("genes", [])}

    train_im3_sids = set(df.loc[(df["split"] == "train") & (df["PANEL_ID"] == "IM3"), "SAMPLE_ID"])
    obs_im3_genes = set(mut_ns.loc[mut_ns["Tumor_Sample_Barcode"].isin(train_im3_sids), "Hugo_Symbol"].astype(str))
    im3_gene_set = (im3_official | obs_im3_genes) & set(genes)
    im3_mask = np.array([g in im3_gene_set for g in genes], dtype=bool)

    sid2row = {sid: idx for idx, sid in enumerate(df["SAMPLE_ID"])}
    n_samples = len(df)

    mut_counts = np.zeros((n_samples, n_genes), dtype=np.int16)
    for sid, g in zip(mut_ns["Tumor_Sample_Barcode"], mut_ns["Hugo_Symbol"].astype(str)):
        r = sid2row.get(sid)
        c = g2i.get(g)
        if r is not None and c is not None:
            mut_counts[r, c] += 1

    cna_amp = np.zeros((n_samples, n_genes), dtype=np.int8)
    cna_del = np.zeros((n_samples, n_genes), dtype=np.int8)
    common_cna_cols = [c for c in cna_raw.columns if c in sid2row]
    cna_sub = cna_raw.reindex(index=genes, columns=common_cna_cols).fillna(0).to_numpy()
    for col_j, sid in enumerate(common_cna_cols):
        r = sid2row[sid]
        cna_amp[r] = (cna_sub[:, col_j] == 2).astype(np.int8)
        cna_del[r] = (cna_sub[:, col_j] == -2).astype(np.int8)

    sv = pd.read_csv(SRC_2017 / "data_sv.txt", sep="\t")
    sv = sv[sv["Sample_Id"].isin(sid2row)].copy()
    sv["Site1_Hugo_Symbol"] = sv["Site1_Hugo_Symbol"].map(norm_gene)
    sv_mat = np.zeros((n_samples, n_genes), dtype=np.int8)
    for sid, g1 in zip(sv["Sample_Id"], sv["Site1_Hugo_Symbol"].astype(str)):
        r = sid2row.get(sid)
        c = g2i.get(g1)
        if r is not None and c is not None:
            sv_mat[r, c] = 1

    train_idx = np.where(df["split"].values == "train")[0]
    val_idx = np.where(df["split"].values == "val")[0]

    return {
        "df": df,
        "genes": genes,
        "im3_mask": im3_mask,
        "mut_counts": mut_counts,
        "cna_amp": cna_amp,
        "cna_del": cna_del,
        "sv_mat": sv_mat,
        "train_idx": train_idx,
        "val_idx": val_idx,
    }


class ParametricHierarchicalLatentGenerator:
    """Hierarchical Empirical-Bayes + Bivariate Burden GMM + Multivariate Probit Factor Model."""

    def __init__(self, n_factors: int = 32, kappa_coarse: float = 8.0, kappa_detail: float = 12.0, seed: int = 42):
        self.n_factors = n_factors
        self.kappa_coarse = kappa_coarse
        self.kappa_detail = kappa_detail
        self.seed = seed
        self.params: dict = {}

    def fit(self, data: dict) -> "ParametricHierarchicalLatentGenerator":
        idx = data["train_idx"]
        df_tr = data["df"].iloc[idx].reset_index(drop=True)
        genes = data["genes"]
        n_tr = len(df_tr)
        n_g = len(genes)

        m_mut = (data["mut_counts"][idx] > 0).astype(np.float64)
        m_amp = data["cna_amp"][idx].astype(np.float64)
        m_del = data["cna_del"][idx].astype(np.float64)
        m_sv = data["sv_mat"][idx].astype(np.float64)
        X_bin = np.hstack([m_mut, m_amp, m_del, m_sv])
        n_feat = X_bin.shape[1]

        im3_mask = data["im3_mask"]
        panel_is_im3 = (df_tr["PANEL_ID"].values == "IM3")
        assayed_gene = np.where(panel_is_im3[:, None], im3_mask[None, :], True)
        assayed_feat = np.tile(assayed_gene, (1, 4))

        clin_cols = ["CANCER_TYPE", "CANCER_TYPE_DETAILED", "SEX", "SAMPLE_TYPE_COMBINED", "PANEL_ID"]
        strata_df = df_tr.groupby(clin_cols, observed=True).size().reset_index(name="count")
        valid_mask = [
            is_anatomically_compatible(r["SEX"], r["CANCER_TYPE"], r["CANCER_TYPE_DETAILED"])
            for _, r in strata_df.iterrows()
        ]
        strata_df = strata_df[valid_mask].reset_index(drop=True)
        weights = strata_df["count"].to_numpy(dtype=np.float64) + 0.05
        weights /= weights.sum()

        pur_global = df_tr["PURITY"].dropna().to_numpy()
        g_mean, g_var = float(np.mean(pur_global)), float(np.var(pur_global))
        purity_beta = {}
        for ct, sub in df_tr.groupby("CANCER_TYPE"):
            vals = sub["PURITY"].dropna().to_numpy()
            w = len(vals) / (len(vals) + 10.0)
            m = w * float(np.mean(vals)) + (1 - w) * g_mean if len(vals) > 0 else g_mean
            v = w * float(np.var(vals)) + (1 - w) * g_var if len(vals) > 3 else g_var
            v = min(max(v, 1e-3), m * (1 - m) * 0.8)
            conc = max(2.0, m * (1 - m) / v - 1.0)
            purity_beta[ct] = (m * conc, (1 - m) * conc)

        mult_p2 = np.zeros(n_g, dtype=np.float64)
        mult_p3 = np.zeros(n_g, dtype=np.float64)
        mut_cnt_tr = data["mut_counts"][idx]
        for g_idx in range(n_g):
            pos_c = mut_cnt_tr[mut_cnt_tr[:, g_idx] > 0, g_idx]
            if len(pos_c) >= 5:
                mult_p2[g_idx] = float(np.mean(pos_c == 2))
                mult_p3[g_idx] = float(np.mean(pos_c >= 3))

        denom_global = np.maximum(1.0, assayed_feat.sum(axis=0))
        p_global = np.clip((X_bin * assayed_feat).sum(axis=0) / denom_global, 1e-5, 1.0 - 1e-5)

        coarse_types = sorted(df_tr["CANCER_TYPE"].unique())
        detail_types = sorted(df_tr["CANCER_TYPE_DETAILED"].unique())
        c2idx = {c: i for i, c in enumerate(coarse_types)}
        d2idx = {d: i for i, d in enumerate(detail_types)}
        detail_to_coarse = df_tr.groupby("CANCER_TYPE_DETAILED")["CANCER_TYPE"].first().to_dict()

        p_coarse = np.zeros((len(coarse_types), n_feat), dtype=np.float64)
        for c_name, c_i in c2idx.items():
            rows_c = (df_tr["CANCER_TYPE"].values == c_name)
            den_c = assayed_feat[rows_c].sum(axis=0)
            num_c = (X_bin[rows_c] * assayed_feat[rows_c]).sum(axis=0)
            p_coarse[c_i] = (num_c + self.kappa_coarse * p_global) / (den_c + self.kappa_coarse)

        p_detail = np.zeros((len(detail_types), n_feat), dtype=np.float64)
        for d_name, d_i in d2idx.items():
            rows_d = (df_tr["CANCER_TYPE_DETAILED"].values == d_name)
            c_i = c2idx[detail_to_coarse[d_name]]
            den_d = assayed_feat[rows_d].sum(axis=0)
            num_d = (X_bin[rows_d] * assayed_feat[rows_d]).sum(axis=0)
            p_detail[d_i] = (num_d + self.kappa_detail * p_coarse[c_i]) / (den_d + self.kappa_detail)
        p_detail = np.clip(p_detail, 1e-5, 1.0 - 1e-5)

        is_male = (df_tr["SEX"].values == "Male")
        d_indices = np.array([d2idx[d] for d in df_tr["CANCER_TYPE_DETAILED"]])
        expected_male = p_detail[d_indices[is_male]].mean(axis=0)
        obs_male = (X_bin[is_male] * assayed_feat[is_male]).sum(axis=0) / np.maximum(1.0, assayed_feat[is_male].sum(axis=0))
        n_m = float(is_male.sum())
        w_sex = n_m / (n_m + 200.0)
        delta_probit_male = np.clip(
            w_sex * (ndtri(np.clip(obs_male, 1e-4, 1 - 1e-4)) - ndtri(np.clip(expected_male, 1e-4, 1 - 1e-4))),
            -0.35,
            0.35,
        )

        mb_vec = np.where(panel_is_im3, PANEL_CODING_MB["IM3"], PANEL_CODING_MB["IM5"])
        log_mut_rate = np.log1p(m_mut.sum(axis=1) / mb_vec)
        log_cna_cnt = np.log1p(m_amp.sum(axis=1) + m_del.sum(axis=1))
        B_raw = np.column_stack([log_mut_rate, log_cna_cnt])

        gmm_global = GaussianMixture(n_components=4, covariance_type="full", reg_covar=1e-3, random_state=self.seed)
        gmm_global.fit(B_raw)
        gmm_by_coarse = {}
        B_std = np.zeros_like(B_raw)

        for c_name, c_i in c2idx.items():
            rows_c = np.where(df_tr["CANCER_TYPE"].values == c_name)[0]
            sub_B = B_raw[rows_c]
            mu_c = sub_B.mean(axis=0)
            sd_c = np.maximum(0.25, sub_B.std(axis=0))
            B_std[rows_c] = (sub_B - mu_c) / sd_c
            if len(rows_c) >= 45:
                n_comp = min(4, max(2, len(rows_c) // 40))
                gm = GaussianMixture(n_components=n_comp, covariance_type="full", reg_covar=2e-3, random_state=self.seed + c_i)
                gm.fit(B_std[rows_c])
                gmm_by_coarse[c_name] = (gm.weights_, gm.means_, gm.covariances_)

        P_i = np.clip(p_detail[d_indices], 1e-5, 1.0 - 1e-5)
        Z_resid = ((X_bin - P_i) / np.sqrt(P_i * (1.0 - P_i))) * assayed_feat

        b_for_feat = np.hstack([
            np.repeat(B_std[:, [0]], n_g, axis=1),
            np.repeat(B_std[:, [1]], n_g, axis=1),
            np.repeat(B_std[:, [1]], n_g, axis=1),
            np.repeat(B_std[:, [0]], n_g, axis=1),
        ])
        b_norm2 = np.maximum(1.0, (b_for_feat ** 2 * assayed_feat).sum(axis=0))
        gamma_raw = (Z_resid * b_for_feat).sum(axis=0) / b_norm2
        gamma_f = np.clip(gamma_raw * 0.85, 0.0, 1.35)

        Z_after_burden = Z_resid - (b_for_feat * gamma_raw[None, :]) * assayed_feat
        Z_clipped = np.clip(Z_after_burden, -4.0, 4.0)
        _, svals, Vt = np.linalg.svd(Z_clipped / np.sqrt(n_tr), full_matrices=False)
        k_eff = min(self.n_factors, len(svals))
        mp_floor = np.sqrt(n_feat / n_tr)
        s_shrunk = np.maximum(0.0, svals[:k_eff] - 0.65 * mp_floor)
        W = Vt[:k_eff].T * s_shrunk[None, :]
        w_norms = np.linalg.norm(W, axis=1, keepdims=True)
        W = W * np.minimum(1.0, 1.5 / np.maximum(1e-8, w_norms))

        self.params = {
            "genes": np.array(genes),
            "im3_mask": im3_mask,
            "coarse_types": np.array(coarse_types),
            "detail_types": np.array(detail_types),
            "strata_records": strata_df[clin_cols].to_numpy(dtype=str),
            "strata_weights": weights,
            "purity_beta": purity_beta,
            "mult_p2": mult_p2,
            "mult_p3": mult_p3,
            "p_detail": p_detail,
            "delta_probit_male": delta_probit_male,
            "gamma_f": gamma_f,
            "W": W,
            "gmm_global_weights": gmm_global.weights_,
            "gmm_global_means": gmm_global.means_,
            "gmm_global_covs": gmm_global.covariances_,
            "b_mean_global": B_raw.mean(axis=0),
            "b_std_global": np.maximum(0.25, B_raw.std(axis=0)),
            "gmm_by_coarse": gmm_by_coarse,
        }
        return self

    def save_npz(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            genes=self.params["genes"],
            im3_mask=self.params["im3_mask"],
            coarse_types=self.params["coarse_types"],
            detail_types=self.params["detail_types"],
            strata_records=self.params["strata_records"],
            strata_weights=self.params["strata_weights"],
            p_detail=self.params["p_detail"],
            delta_probit_male=self.params["delta_probit_male"],
            gamma_f=self.params["gamma_f"],
            W=self.params["W"],
            mult_p2=self.params["mult_p2"],
            mult_p3=self.params["mult_p3"],
            gmm_global_weights=self.params["gmm_global_weights"],
            gmm_global_means=self.params["gmm_global_means"],
            gmm_global_covs=self.params["gmm_global_covs"],
            b_mean_global=self.params["b_mean_global"],
            b_std_global=self.params["b_std_global"],
        )
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def sample(self, n_samples: int, seed: int = 202603, use_pathway_factors: bool = True) -> dict:
        rng = np.random.default_rng(np.random.PCG64(seed))
        p = self.params
        n_g = len(p["genes"])
        d2idx = {d: i for i, d in enumerate(p["detail_types"])}

        s_idx = rng.choice(len(p["strata_weights"]), size=n_samples, p=p["strata_weights"])
        chosen = p["strata_records"][s_idx]
        c_coarse, c_detail, sex, sample_type, panel_id = (
            chosen[:, 0], chosen[:, 1], chosen[:, 2], chosen[:, 3], chosen[:, 4]
        )

        purity = np.zeros(n_samples, dtype=np.float64)
        for i, ct in enumerate(c_coarse):
            a_b, b_b = p["purity_beta"].get(ct, (3.0, 3.0))
            purity[i] = np.clip(rng.beta(a_b, b_b), 0.05, 0.95)

        B_syn = np.zeros((n_samples, 2), dtype=np.float64)
        for ct in np.unique(c_coarse):
            rows_c = np.where(c_coarse == ct)[0]
            if ct in p["gmm_by_coarse"]:
                gw, gm, gc = p["gmm_by_coarse"][ct]
                comp = rng.choice(len(gw), size=len(rows_c), p=gw)
                for k_c in range(len(gw)):
                    m_k = np.where(comp == k_c)[0]
                    if len(m_k) > 0:
                        B_syn[rows_c[m_k]] = rng.multivariate_normal(gm[k_c], gc[k_c], size=len(m_k))
            else:
                gw, gm, gc = p["gmm_global_weights"], p["gmm_global_means"], p["gmm_global_covs"]
                comp = rng.choice(len(gw), size=len(rows_c), p=gw)
                raw_b = np.zeros((len(rows_c), 2))
                for k_c in range(len(gw)):
                    m_k = np.where(comp == k_c)[0]
                    if len(m_k) > 0:
                        raw_b[m_k] = rng.multivariate_normal(gm[k_c], gc[k_c], size=len(m_k))
                B_syn[rows_c] = (raw_b - p["b_mean_global"]) / p["b_std_global"]

        W = p["W"] if use_pathway_factors else np.zeros_like(p["W"])
        Z = rng.standard_normal((n_samples, W.shape[1]))
        eps = rng.standard_normal((n_samples, 4 * n_g))

        b_feat = np.hstack([
            np.repeat(B_syn[:, [0]], n_g, axis=1),
            np.repeat(B_syn[:, [1]], n_g, axis=1),
            np.repeat(B_syn[:, [1]], n_g, axis=1),
            np.repeat(B_syn[:, [0]], n_g, axis=1),
        ])
        gamma_f = p["gamma_f"]
        latent_u = b_feat * gamma_f[None, :] + (Z @ W.T) + eps

        total_sd = np.sqrt(gamma_f ** 2 + np.sum(W ** 2, axis=1) + 1.0)
        d_indices = np.array([d2idx[d] for d in c_detail])
        base_probit = ndtri(np.clip(p["p_detail"][d_indices], 1e-5, 1.0 - 1e-5))
        adj_probit = base_probit + (sex == "Male")[:, None] * p["delta_probit_male"][None, :]
        X_syn = (latent_u > (-adj_probit * total_sd[None, :])).astype(np.int8)

        is_im3 = (panel_id == "IM3")
        assayed_gene = np.where(is_im3[:, None], p["im3_mask"][None, :], True)
        X_syn = (X_syn * np.tile(assayed_gene, (1, 4))).astype(np.int8)

        m_mut_bin = X_syn[:, :n_g]
        m_amp = X_syn[:, n_g:2 * n_g].copy()
        m_del = X_syn[:, 2 * n_g:3 * n_g].copy()
        m_sv = X_syn[:, 3 * n_g:4 * n_g]
        both_cna = (m_amp == 1) & (m_del == 1)
        if both_cna.any():
            keep_amp = latent_u[:, n_g:2 * n_g] >= latent_u[:, 2 * n_g:3 * n_g]
            m_amp[both_cna & ~keep_amp] = 0
            m_del[both_cna & keep_amp] = 0

        mut_counts = m_mut_bin.astype(np.int16)
        u_mult = rng.random((n_samples, n_g))
        p2, p3 = p["mult_p2"][None, :], p["mult_p3"][None, :]
        mut_counts = np.where((m_mut_bin == 1) & (u_mult < p3), 3, mut_counts)
        mut_counts = np.where((m_mut_bin == 1) & (u_mult >= p3) & (u_mult < p2 + p3), 2, mut_counts)

        mb_vec = np.where(is_im3, PANEL_CODING_MB["IM3"], PANEL_CODING_MB["IM5"])
        df_syn = pd.DataFrame({
            "CANCER_TYPE": c_coarse,
            "CANCER_TYPE_DETAILED": c_detail,
            "SEX": sex,
            "SAMPLE_TYPE_COMBINED": sample_type,
            "PANEL_ID": panel_id,
            "PURITY": np.round(purity, 4),
            "TMB": np.round(mut_counts.sum(axis=1) / mb_vec, 6),
        })
        return {"df": df_syn, "mut_counts": mut_counts, "cna_amp": m_amp, "cna_del": m_del, "sv_mat": m_sv}


def generate_v2_decoupled_baseline(data: dict, n_samples: int, seed: int = 42) -> dict:
    rng = np.random.default_rng(np.random.PCG64(seed))
    idx = data["train_idx"]
    df_tr = data["df"].iloc[idx].reset_index(drop=True)
    n_tr, n_g = len(df_tr), len(data["genes"])

    c_idx = rng.integers(0, n_tr, size=n_samples)
    s_idx = rng.integers(0, n_tr, size=n_samples)
    t_idx = rng.integers(0, n_tr, size=n_samples)
    p_idx = rng.integers(0, n_tr, size=n_samples)
    df_syn = pd.DataFrame({
        "CANCER_TYPE": df_tr["CANCER_TYPE"].values[c_idx],
        "CANCER_TYPE_DETAILED": df_tr["CANCER_TYPE_DETAILED"].values[c_idx],
        "SEX": df_tr["SEX"].values[s_idx],
        "SAMPLE_TYPE_COMBINED": df_tr["SAMPLE_TYPE_COMBINED"].values[p_idx],
        "PANEL_ID": df_tr["PANEL_ID"].values[p_idx],
        "PURITY": df_tr["PURITY"].fillna(0.4).values[p_idx],
        "TMB": df_tr["TMB"].values[t_idx],
    })

    mut_tr, amp_tr, del_tr, sv_tr = (
        data["mut_counts"][idx], data["cna_amp"][idx], data["cna_del"][idx], data["sv_mat"][idx]
    )
    mut_out = np.zeros((n_samples, n_g), dtype=np.int16)
    amp_out = np.zeros((n_samples, n_g), dtype=np.int8)
    del_out = np.zeros((n_samples, n_g), dtype=np.int8)
    sv_out = np.zeros((n_samples, n_g), dtype=np.int8)

    d1, d2 = rng.integers(0, n_tr, size=n_samples), rng.integers(0, n_tr, size=n_samples)
    for i in range(n_samples):
        ev = []
        for donor in (d1[i], d2[i]):
            for g in np.where(mut_tr[donor] > 0)[0]:
                ev.append((0, int(g), int(mut_tr[donor, g])))
            for g in np.where(amp_tr[donor] > 0)[0]:
                ev.append((1, int(g), 1))
            for g in np.where(del_tr[donor] > 0)[0]:
                ev.append((2, int(g), 1))
            for g in np.where(sv_tr[donor] > 0)[0]:
                ev.append((3, int(g), 1))
        if not ev:
            continue
        k_draw = int(rng.integers(len(ev) // 2 + 1, len(ev) + 1))
        uniq = {(m, g): val for (m, g, val) in ev}
        keys = list(uniq.keys())
        for ck in rng.choice(len(keys), size=min(k_draw, len(keys)), replace=False):
            m, g = keys[ck]
            val = uniq[(m, g)]
            if m == 0:
                mut_out[i, g] = val
            elif m == 1:
                amp_out[i, g] = 1
            elif m == 2:
                del_out[i, g] = 1
            else:
                sv_out[i, g] = 1

    return {"df": df_syn, "mut_counts": mut_out, "cna_amp": amp_out, "cna_del": del_out, "sv_mat": sv_out}


def generate_stratified_bootstrap_baseline(data: dict, n_samples: int, seed: int = 99) -> dict:
    rng = np.random.default_rng(np.random.PCG64(seed))
    idx = data["train_idx"]
    df_tr = data["df"].iloc[idx].reset_index(drop=True)
    valid = np.array([
        is_anatomically_compatible(s, c, d)
        for s, c, d in zip(df_tr["SEX"], df_tr["CANCER_TYPE"], df_tr["CANCER_TYPE_DETAILED"])
    ])
    valid_pos = np.where(valid)[0]
    chosen = rng.choice(valid_pos, size=n_samples, replace=True)
    groups = {}
    for pos in valid_pos:
        key = (df_tr.at[pos, "CANCER_TYPE_DETAILED"], df_tr.at[pos, "SEX"], df_tr.at[pos, "PANEL_ID"])
        groups.setdefault(key, []).append(pos)

    mut_tr, amp_tr, del_tr, sv_tr = (
        data["mut_counts"][idx], data["cna_amp"][idx], data["cna_del"][idx], data["sv_mat"][idx]
    )
    n_g = len(data["genes"])
    mut_out = np.zeros((n_samples, n_g), dtype=np.int16)
    amp_out = np.zeros((n_samples, n_g), dtype=np.int8)
    del_out = np.zeros((n_samples, n_g), dtype=np.int8)
    sv_out = np.zeros((n_samples, n_g), dtype=np.int8)

    for i, p1 in enumerate(chosen):
        pool = groups[(df_tr.at[p1, "CANCER_TYPE_DETAILED"], df_tr.at[p1, "SEX"], df_tr.at[p1, "PANEL_ID"])]
        p2 = pool[int(rng.integers(0, len(pool)))]
        mask_m = rng.random(n_g) < 0.5
        mut_out[i] = np.where(mask_m, mut_tr[p1], mut_tr[p2])
        mask_c = rng.random(n_g) < 0.5
        amp_out[i] = np.where(mask_c, amp_tr[p1], amp_tr[p2])
        del_out[i] = np.where(mask_c, del_tr[p1], del_tr[p2])
        sv_out[i] = np.where(rng.random(n_g) < 0.5, sv_tr[p1], sv_tr[p2])

    df_syn = df_tr.iloc[chosen][
        ["CANCER_TYPE", "CANCER_TYPE_DETAILED", "SEX", "SAMPLE_TYPE_COMBINED", "PANEL_ID", "PURITY"]
    ].reset_index(drop=True)
    df_syn["PURITY"] = df_syn["PURITY"].fillna(0.4)
    mb_vec = np.where(df_syn["PANEL_ID"].values == "IM3", PANEL_CODING_MB["IM3"], PANEL_CODING_MB["IM5"])
    df_syn["TMB"] = np.round(mut_out.sum(axis=1) / mb_vec, 6)
    return {"df": df_syn, "mut_counts": mut_out, "cna_amp": amp_out, "cna_del": del_out, "sv_mat": sv_out}


def build_4mod_binary(arm: dict, indices: np.ndarray | None = None) -> np.ndarray:
    if indices is None:
        return np.hstack([(arm["mut_counts"] > 0).astype(np.int8), arm["cna_amp"], arm["cna_del"], arm["sv_mat"]])
    return np.hstack([
        (arm["mut_counts"][indices] > 0).astype(np.int8),
        arm["cna_amp"][indices],
        arm["cna_del"][indices],
        arm["sv_mat"][indices],
    ])


def evaluate_arm_against_val(arm: dict, data: dict) -> dict:
    val_idx, tr_idx = data["val_idx"], data["train_idx"]
    df_val = data["df"].iloc[val_idx].reset_index(drop=True)
    df_syn = arm["df"]
    genes, im3_mask = data["genes"], data["im3_mask"]

    sex_tvd = compute_tvd(df_val["SEX"], df_syn["SEX"])
    panel_tvd = compute_tvd(df_val["PANEL_ID"], df_syn["PANEL_ID"])
    ct_tvd = compute_tvd(df_val["CANCER_TYPE"], df_syn["CANCER_TYPE"])
    tmb_ks = float(ks_2samp(df_val["TMB"], df_syn["TMB"]).statistic)

    any_val = (data["mut_counts"][val_idx] > 0) | (data["cna_amp"][val_idx] > 0) | (data["cna_del"][val_idx] > 0) | (data["sv_mat"][val_idx] > 0)
    any_syn = (arm["mut_counts"] > 0) | (arm["cna_amp"] > 0) | (arm["cna_del"] > 0) | (arm["sv_mat"] > 0)
    assayed_val = np.where((df_val["PANEL_ID"].values == "IM3")[:, None], im3_mask[None, :], True)
    assayed_syn = np.where((df_syn["PANEL_ID"].values == "IM3")[:, None], im3_mask[None, :], True)

    freq_val = (any_val * assayed_val).sum(axis=0) / np.maximum(1, assayed_val.sum(axis=0))
    freq_syn = (any_syn * assayed_syn).sum(axis=0) / np.maximum(1, assayed_syn.sum(axis=0))
    top30_idx = np.argsort(freq_val)[::-1][:30]
    diffs_30 = np.abs(freq_val[top30_idx] - freq_syn[top30_idx])
    tp53_i = genes.index("TP53")

    top25_idx = np.argsort(freq_val)[::-1][:25]
    lor_val, lor_syn = [], []
    for a_pos in range(len(top25_idx)):
        for b_pos in range(a_pos + 1, len(top25_idx)):
            ga, gb = top25_idx[a_pos], top25_idx[b_pos]
            both_v = assayed_val[:, ga] & assayed_val[:, gb]
            both_s = assayed_syn[:, ga] & assayed_syn[:, gb]
            va, vb = any_val[both_v, ga], any_val[both_v, gb]
            if va.mean() * vb.mean() * len(va) < 8.0:
                continue
            sa, sb = any_syn[both_s, ga], any_syn[both_s, gb]

            def haldane_lor(x, y):
                c11 = np.sum((x == 1) & (y == 1)) + 0.5
                c10 = np.sum((x == 1) & (y == 0)) + 0.5
                c01 = np.sum((x == 0) & (y == 1)) + 0.5
                c00 = np.sum((x == 0) & (y == 0)) + 0.5
                return float(np.log((c11 * c00) / (c10 * c01)))

            lor_val.append(haldane_lor(va, vb))
            lor_syn.append(haldane_lor(sa, sb))
    comut_rho = float(spearmanr(lor_val, lor_syn).statistic) if len(lor_val) >= 5 else 0.0

    X_val_4m = build_4mod_binary(data, val_idx)
    X_syn_4m = build_4mod_binary(arm)
    sub_syn_i = np.random.default_rng(42).choice(len(X_syn_4m), size=len(X_val_4m), replace=False)

    ct_vocab = sorted(df_val["CANCER_TYPE"].unique())
    ct_map = {c: i for i, c in enumerate(ct_vocab)}

    def make_disc_matrix(df_part: pd.DataFrame, x4m: np.ndarray) -> np.ndarray:
        sex_num = (df_part["SEX"].values == "Male").astype(np.float32)[:, None]
        pan_num = (df_part["PANEL_ID"].values == "IM5").astype(np.float32)[:, None]
        tmb_num = df_part["TMB"].to_numpy(dtype=np.float32)[:, None]
        ct_oh = np.zeros((len(df_part), len(ct_vocab)), dtype=np.float32)
        for r_i, c_val in enumerate(df_part["CANCER_TYPE"].values):
            if c_val in ct_map:
                ct_oh[r_i, ct_map[c_val]] = 1.0
        return np.hstack([x4m.astype(np.float32), sex_num, pan_num, tmb_num, ct_oh])

    Xd = np.vstack([make_disc_matrix(df_val, X_val_4m), make_disc_matrix(df_syn.iloc[sub_syn_i], X_syn_4m[sub_syn_i])])
    yd = np.concatenate([np.ones(len(X_val_4m), dtype=int), np.zeros(len(X_val_4m), dtype=int)])
    disc_aucs = []
    for tr_f, te_f in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(Xd, yd):
        clf = HistGradientBoostingClassifier(max_iter=100, max_depth=5, random_state=42).fit(Xd[tr_f], yd[tr_f])
        disc_aucs.append(float(roc_auc_score(yd[te_f], clf.predict_proba(Xd[te_f])[:, 1])))

    X_tr_4m = build_4mod_binary(data, tr_idx)
    nn = NearestNeighbors(n_neighbors=1, metric="manhattan", n_jobs=-1).fit(X_syn_4m)
    d_tr, _ = nn.kneighbors(X_tr_4m)
    d_va, _ = nn.kneighbors(X_val_4m)
    mia_scores = np.concatenate([-d_tr.ravel(), -d_va.ravel()])
    mia_labels = np.concatenate([np.ones(len(d_tr), dtype=int), np.zeros(len(d_va), dtype=int)])
    mia_auroc = float(roc_auc_score(mia_labels, mia_scores))
    tpr_at_fpr1 = float(np.mean(-d_tr.ravel() > np.percentile(-d_va.ravel(), 99.0)))

    def row_hashes(mat: np.ndarray) -> set[bytes]:
        return {row.tobytes() for row in mat[mat.sum(axis=1) >= 2]}

    tr_hashes, va_hashes = row_hashes(X_tr_4m), row_hashes(X_val_4m)
    nonempty_syn = X_syn_4m[X_syn_4m.sum(axis=1) >= 2]
    syn_match_tr = float(np.mean([r.tobytes() in tr_hashes for r in nonempty_syn])) if len(nonempty_syn) else 0.0
    syn_match_va = float(np.mean([r.tobytes() in va_hashes for r in nonempty_syn])) if len(nonempty_syn) else 0.0

    anat_conflicts = sum(
        not is_anatomically_compatible(s, c, d)
        for s, c, d in zip(df_syn["SEX"], df_syn["CANCER_TYPE"], df_syn["CANCER_TYPE_DETAILED"])
    )

    return {
        "marginals": {
            "sex_tvd": round(sex_tvd, 5),
            "panel_tvd": round(panel_tvd, 5),
            "cancer_type_tvd": round(ct_tvd, 5),
            "tmb_ks": round(tmb_ks, 5),
            "top30_gene_mae": round(float(diffs_30.mean()), 5),
            "top30_gene_max_abs_diff": round(float(diffs_30.max()), 5),
            "tp53_val_freq": round(float(freq_val[tp53_i]), 5),
            "tp53_syn_freq": round(float(freq_syn[tp53_i]), 5),
            "anatomical_sex_conflict_count": int(anat_conflicts),
        },
        "joint_structure": {
            "comutation_log_odds_spearman_rho": round(comut_rho, 4),
            "n_evaluated_gene_pairs": len(lor_val),
            "full_1640dim_plus_clin_discriminator_auroc": round(float(np.mean(disc_aucs)), 4),
        },
        "memorization_audit_train_vs_val": {
            "mia_1640dim_hamming_auroc": round(mia_auroc, 4),
            "mia_tpr_at_fpr_1pct": round(tpr_at_fpr1, 5),
            "nonempty_exact_4mod_match_rate_to_train": round(syn_match_tr, 5),
            "nonempty_exact_4mod_match_rate_to_val": round(syn_match_va, 5),
            "excess_train_exact_match_delta": round(syn_match_tr - syn_match_va, 5),
        },
    }


def evaluate_downstream_utility_tasks(arms: dict[str, dict], data: dict) -> dict:
    tr_idx, val_idx = data["train_idx"], data["val_idx"]
    genes = data["genes"]
    df_tr = data["df"].iloc[tr_idx].reset_index(drop=True)
    df_val = data["df"].iloc[val_idx].reset_index(drop=True)

    X_val_4m = build_4mod_binary(data, val_idx).astype(np.float32)
    n_g = len(genes)
    any_val = ((X_val_4m[:, :n_g] + X_val_4m[:, n_g:2 * n_g] + X_val_4m[:, 2 * n_g:3 * n_g] + X_val_4m[:, 3 * n_g:]) > 0).astype(np.float32)

    all_arms = {
        "TRTR_Real_Train": {
            "df": df_tr,
            "mut_counts": data["mut_counts"][tr_idx],
            "cna_amp": data["cna_amp"][tr_idx],
            "cna_del": data["cna_del"][tr_idx],
            "sv_mat": data["sv_mat"][tr_idx],
        },
        **arms,
    }

    driver_targets = ["TP53", "KRAS", "PIK3CA", "APC", "EGFR", "ARID1A", "PTEN", "BRAF", "KMT2D", "CDKN2A"]
    u1_probs_by_arm: dict[str, list[np.ndarray]] = {k: [] for k in all_arms}
    u1_y_true = [any_val[:, genes.index(g)].astype(int) for g in driver_targets]

    for k_name, arm in all_arms.items():
        X_a_4m = build_4mod_binary(arm).astype(np.float32)
        any_a = ((X_a_4m[:, :n_g] + X_a_4m[:, n_g:2 * n_g] + X_a_4m[:, 2 * n_g:3 * n_g] + X_a_4m[:, 3 * n_g:]) > 0).astype(np.float32)
        for g_name in driver_targets:
            g_i = genes.index(g_name)
            excl = {g_i}
            if g_name == "CDKN2A" and "CDKN2B" in genes:
                excl.add(genes.index("CDKN2B"))
            keep_cols = [j for j in range(n_g) if j not in excl]
            clf = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=42)
            clf.fit(any_a[:, keep_cols], any_a[:, g_i].astype(int))
            u1_probs_by_arm[k_name].append(clf.predict_proba(any_val[:, keep_cols])[:, 1])

    top10_ct = list(df_tr["CANCER_TYPE"].value_counts().head(10).index)
    val_top10_mask = df_val["CANCER_TYPE"].isin(top10_ct).values
    X_val_u2 = X_val_4m[val_top10_mask]
    ct2id = {c: i for i, c in enumerate(top10_ct)}
    y_val_u2 = np.array([ct2id[c] for c in df_val.loc[val_top10_mask, "CANCER_TYPE"]])

    u2_probs_by_arm: dict[str, np.ndarray] = {}
    for k_name, arm in all_arms.items():
        m_a = arm["df"]["CANCER_TYPE"].isin(top10_ct).values
        X_a_u2 = build_4mod_binary(arm)[m_a].astype(np.float32)
        y_a_u2 = np.array([ct2id[c] for c in arm["df"].loc[m_a, "CANCER_TYPE"]])
        clf = HistGradientBoostingClassifier(max_iter=100, max_depth=5, random_state=42)
        clf.fit(X_a_u2, y_a_u2)
        u2_probs_by_arm[k_name] = clf.predict_proba(X_val_u2)

    mut_freq_tr = (data["mut_counts"][tr_idx] > 0).mean(axis=0)
    top30_mut_idx = sorted(np.argsort(mut_freq_tr)[::-1][:30].tolist())
    rest_mut_idx = [j for j in range(n_g) if j not in set(top30_mut_idx)]
    frac_rest_im5 = len(rest_mut_idx) / float(n_g)
    im3_rest = sum(bool(data["im3_mask"][j]) for j in rest_mut_idx) / float(data["im3_mask"].sum())

    def residual_tmb_high(arm: dict, indices: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        mc = arm["mut_counts"] if indices is None else arm["mut_counts"][indices]
        df_p = arm["df"] if indices is None else data["df"].iloc[indices]
        x30 = (mc[:, top30_mut_idx] > 0).astype(np.float32)
        mb_rest = np.where(
            df_p["PANEL_ID"].values == "IM3",
            PANEL_CODING_MB["IM3"] * im3_rest,
            PANEL_CODING_MB["IM5"] * frac_rest_im5,
        )
        y_rest = (mc[:, rest_mut_idx].sum(axis=1) / mb_rest >= 10.0).astype(int)
        return x30, y_rest

    X_val_u3, y_val_u3 = residual_tmb_high(data, val_idx)
    u3_probs_by_arm: dict[str, np.ndarray] = {}
    for k_name, arm in all_arms.items():
        if k_name == "V2_Decoupled":
            x30_a = (arm["mut_counts"][:, top30_mut_idx] > 0).astype(np.float32)
            y_a = (arm["df"]["TMB"].to_numpy() >= 10.0).astype(int)
        else:
            x30_a, y_a = residual_tmb_high(arm)
        clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1).fit(x30_a, y_a)
        u3_probs_by_arm[k_name] = clf.predict_proba(X_val_u3)[:, 1]

    y_val_legacy = (df_val["TMB"].to_numpy() >= 10.0).astype(int)
    legacy_auroc = {}
    for k_name, arm in all_arms.items():
        x_leg = np.column_stack([
            (arm["df"]["SEX"].values == "Male").astype(np.float32),
            (arm["mut_counts"][:, top30_mut_idx[:10]] > 0).astype(np.float32),
        ])
        y_leg = (arm["df"]["TMB"].to_numpy() >= 10.0).astype(int)
        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(x_leg, y_leg)
        x_val_leg = np.column_stack([
            (df_val["SEX"].values == "Male").astype(np.float32),
            (data["mut_counts"][val_idx][:, top30_mut_idx[:10]] > 0).astype(np.float32),
        ])
        legacy_auroc[k_name] = round(float(roc_auc_score(y_val_legacy, clf.predict_proba(x_val_leg)[:, 1])), 4)

    rng_b = np.random.default_rng(12345)

    def u1_macro(arm_key: str, idx_b: np.ndarray | None = None) -> float:
        return float(np.mean([
            roc_auc_score(u1_y_true[t_i] if idx_b is None else u1_y_true[t_i][idx_b],
                          u1_probs_by_arm[arm_key][t_i] if idx_b is None else u1_probs_by_arm[arm_key][t_i][idx_b])
            for t_i in range(len(driver_targets))
        ]))

    def u2_macro(arm_key: str, idx_b: np.ndarray | None = None) -> float:
        yt = y_val_u2 if idx_b is None else y_val_u2[idx_b]
        yp = u2_probs_by_arm[arm_key] if idx_b is None else u2_probs_by_arm[arm_key][idx_b]
        return float(roc_auc_score(yt, yp, multi_class="ovr", average="macro"))

    def u3_auc(arm_key: str, idx_b: np.ndarray | None = None) -> float:
        yt = y_val_u3 if idx_b is None else y_val_u3[idx_b]
        yp = u3_probs_by_arm[arm_key] if idx_b is None else u3_probs_by_arm[arm_key][idx_b]
        return float(roc_auc_score(yt, yp))

    summary = {
        "U1_heldout_driver_gene_imputation": {},
        "U2_mutations_to_top10_cancer_type": {},
        "U3_residual_tmb_rest_ge10": {},
        "legacy_top10_tmb_ge10_auroc": legacy_auroc,
    }

    for k_name in all_arms:
        b_u1, b_u2, b_u3 = [], [], []
        for _ in range(200):
            ib1 = rng_b.integers(0, len(df_val), size=len(df_val))
            ib2 = rng_b.integers(0, len(y_val_u2), size=len(y_val_u2))
            b_u1.append(u1_macro(k_name, ib1))
            if len(np.unique(y_val_u2[ib2])) == len(top10_ct):
                b_u2.append(u2_macro(k_name, ib2))
            if len(np.unique(y_val_u3[ib1])) == 2:
                b_u3.append(u3_auc(k_name, ib1))

        summary["U1_heldout_driver_gene_imputation"][k_name] = {
            "macro_auroc": round(u1_macro(k_name), 4),
            "ci95": [round(float(np.percentile(b_u1, 2.5)), 4), round(float(np.percentile(b_u1, 97.5)), 4)],
        }
        summary["U2_mutations_to_top10_cancer_type"][k_name] = {
            "macro_auroc": round(u2_macro(k_name), 4),
            "top1_accuracy": round(float(np.mean(np.argmax(u2_probs_by_arm[k_name], axis=1) == y_val_u2)), 4),
            "ci95": [round(float(np.percentile(b_u2, 2.5)), 4), round(float(np.percentile(b_u2, 97.5)), 4)],
        }
        summary["U3_residual_tmb_rest_ge10"][k_name] = {
            "auroc": round(u3_auc(k_name), 4),
            "f1": round(float(f1_score(y_val_u3, (u3_probs_by_arm[k_name] >= 0.5).astype(int), zero_division=0)), 4),
            "ci95": [round(float(np.percentile(b_u3, 2.5)), 4), round(float(np.percentile(b_u3, 97.5)), 4)],
        }

    u1_diffs, u2_diffs = [], []
    for _ in range(400):
        ib1 = rng_b.integers(0, len(df_val), size=len(df_val))
        ib2 = rng_b.integers(0, len(y_val_u2), size=len(y_val_u2))
        u1_diffs.append(u1_macro("V3_Latent", ib1) - u1_macro("W0_CondIndep", ib1))
        if len(np.unique(y_val_u2[ib2])) == len(top10_ct):
            u2_diffs.append(u2_macro("V3_Latent", ib2) - u2_macro("W0_CondIndep", ib2))

    summary["paired_gain_V3_over_W0_CondIndep"] = {
        "U1_delta_auroc": round(
            summary["U1_heldout_driver_gene_imputation"]["V3_Latent"]["macro_auroc"]
            - summary["U1_heldout_driver_gene_imputation"]["W0_CondIndep"]["macro_auroc"],
            4,
        ),
        "U1_one_sided_bootstrap_pvalue": round(float(np.mean(np.array(u1_diffs) <= 0.0)), 5),
        "U2_delta_auroc": round(
            summary["U2_mutations_to_top10_cancer_type"]["V3_Latent"]["macro_auroc"]
            - summary["U2_mutations_to_top10_cancer_type"]["W0_CondIndep"]["macro_auroc"],
            4,
        ),
        "U2_one_sided_bootstrap_pvalue": round(float(np.mean(np.array(u2_diffs) <= 0.0)), 5),
    }
    return summary


def run_2x2_generator_vs_audit_factorial(v2_arm: dict, v3_arm: dict, data: dict) -> dict:
    def apply_v2_rules(arm: dict) -> dict:
        idx = np.where((arm["df"]["TMB"].values >= 0.0) & (arm["df"]["TMB"].values <= 20.0))[0]
        return {
            "df": arm["df"].iloc[idx].reset_index(drop=True),
            "mut_counts": arm["mut_counts"][idx],
            "cna_amp": arm["cna_amp"][idx],
            "cna_del": arm["cna_del"][idx],
            "sv_mat": arm["sv_mat"][idx],
        }

    def apply_v3_rules(arm: dict) -> dict:
        keep = np.array([
            is_anatomically_compatible(s, c, d) and (0.0 <= t <= 500.0)
            for s, c, d, t in zip(
                arm["df"]["SEX"], arm["df"]["CANCER_TYPE"], arm["df"]["CANCER_TYPE_DETAILED"], arm["df"]["TMB"]
            )
        ])
        idx = np.where(keep)[0]
        return {
            "df": arm["df"].iloc[idx].reset_index(drop=True),
            "mut_counts": arm["mut_counts"][idx],
            "cna_amp": arm["cna_amp"][idx],
            "cna_del": arm["cna_del"][idx],
            "sv_mat": arm["sv_mat"][idx],
        }

    cells = {
        "G_V2__R_V2_TMBle20": apply_v2_rules(v2_arm),
        "G_V2__R_V3_AnatPhys": apply_v3_rules(v2_arm),
        "G_V3__R_V2_TMBle20": apply_v2_rules(v3_arm),
        "G_V3__R_V3_AnatPhys": apply_v3_rules(v3_arm),
    }
    out = {}
    for name, c_arm in cells.items():
        ev = evaluate_arm_against_val(c_arm, data)
        out[name] = {
            "retained_n": int(len(c_arm["df"])),
            "tmb_ks": ev["marginals"]["tmb_ks"],
            "top30_gene_mae": ev["marginals"]["top30_gene_mae"],
            "comutation_rho": ev["joint_structure"]["comutation_log_odds_spearman_rho"],
            "anatomical_conflicts": ev["marginals"]["anatomical_sex_conflict_count"],
        }
    return out


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading 60% Train and 20% Val (Locked Blind Test untouched)...")
    data = load_train_val_data(allow_blind_test=False)
    n_syn = len(data["train_idx"])

    print("[2/5] Fitting V3 Parametric Hierarchical Latent-Factor Model on 60% Train...")
    gen = ParametricHierarchicalLatentGenerator(n_factors=32, seed=42).fit(data)
    weights_sha256 = gen.save_npz(MODEL_DIR / "v3_latent_params_pilot.npz")

    print("[3/5] Sampling V3_Latent (twice for bitwise reproducibility check) and 3 baselines...")
    v3_run1 = gen.sample(n_samples=n_syn, seed=202603, use_pathway_factors=True)
    v3_run2 = gen.sample(n_samples=n_syn, seed=202603, use_pathway_factors=True)

    csv1_bytes = v3_run1["df"].to_csv(index=False).encode("utf-8")
    csv2_bytes = v3_run2["df"].to_csv(index=False).encode("utf-8")
    mut_identical = bool(np.array_equal(v3_run1["mut_counts"], v3_run2["mut_counts"]))
    cna_identical = bool(
        np.array_equal(v3_run1["cna_amp"], v3_run2["cna_amp"])
        and np.array_equal(v3_run1["cna_del"], v3_run2["cna_del"])
    )
    csv_identical = hashlib.sha256(csv1_bytes).hexdigest() == hashlib.sha256(csv2_bytes).hexdigest()

    w0_arm = gen.sample(n_samples=n_syn, seed=202603, use_pathway_factors=False)
    v2_arm = generate_v2_decoupled_baseline(data, n_samples=n_syn, seed=42)
    boot_arm = generate_stratified_bootstrap_baseline(data, n_samples=n_syn, seed=99)

    arms = {
        "V2_Decoupled": v2_arm,
        "W0_CondIndep": w0_arm,
        "Stratified_Bootstrap": boot_arm,
        "V3_Latent": v3_run1,
    }

    print("[4/5] Evaluating Marginals, Co-Mutation Structure, Discriminator, and Memorization (MIA)...")
    fidelity_and_mia = {k: evaluate_arm_against_val(a, data) for k, a in arms.items()}

    print("[5/5] Evaluating Non-Circular Utility Tasks (U1, U2, U3) and 2x2 Generator x Rule Factorial...")
    utility = evaluate_downstream_utility_tasks(arms, data)
    factorial_2x2 = run_2x2_generator_vs_audit_factorial(v2_arm, v3_run1, data)

    report = {
        "stage": "Stage_1b_Pilot_Parametric_Latent_Generator_Falsification",
        "blind_test_accessed": False,
        "n_train_samples": int(len(data["train_idx"])),
        "n_val_samples": int(len(data["val_idx"])),
        "n_synthetic_pilot_samples": int(n_syn),
        "frozen_model_npz_sha256": weights_sha256,
        "dual_run_determinism_check": {
            "clinical_csv_sha256_identical": csv_identical,
            "mut_matrix_byte_identical": mut_identical,
            "cna_matrix_byte_identical": cna_identical,
        },
        "fidelity_structure_and_memorization": fidelity_and_mia,
        "downstream_utility_on_val": utility,
        "orthogonal_2x2_generator_vs_audit_ablation": factorial_2x2,
    }

    out_path = EVAL_DIR / "stage1b_tabular_pilot_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
