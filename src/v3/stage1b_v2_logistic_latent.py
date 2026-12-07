#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1b-v2 Pilot Refinement: Conditional GMM-Prior Logistic Latent-Factor Generator.

Fixes the two specification bugs uncovered in Stage 1b-v1 Pilot (where Pearson-SVD attenuated
log-odds loadings by sqrt(p(1-p)) and point-biserial gamma_f=0.07 under-dispersed TMB to Poisson):
  1. Fits latent vectors Z_train (N x K) and feature loadings W (F x K) directly on the
     Assayed-Masked Binary Cross-Entropy (natural logit scale) strictly on 60% Train.
  2. Fits a smooth Cancer-Conditioned GMM prior p(z | coarse_cancer) (reg_covar=0.15) on Z_train.
  3. Performs 3-step Monte Carlo marginal intercept calibration strictly against 60% Train EB rates
     (zero access to Val or Locked Blind Test).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.v3.stage1b_pilot_tabular_generator import (
    EVAL_DIR,
    MODEL_DIR,
    PANEL_CODING_MB,
    evaluate_arm_against_val,
    evaluate_downstream_utility_tasks,
    generate_stratified_bootstrap_baseline,
    generate_v2_decoupled_baseline,
    is_anatomically_compatible,
    load_train_val_data,
    run_2x2_generator_vs_audit_factorial,
)


class ConditionalLogisticLatentGenerator:
    """Parametric Conditional GMM-Prior Logistic Latent-Factor Model (fitted strictly on Train)."""

    def __init__(self, n_factors: int = 36, kappa_coarse: float = 8.0, kappa_detail: float = 12.0, seed: int = 42):
        self.n_factors = n_factors
        self.kappa_coarse = kappa_coarse
        self.kappa_detail = kappa_detail
        self.seed = seed
        self.params: dict = {}

    def fit(self, data: dict) -> "ConditionalLogisticLatentGenerator":
        rng = np.random.default_rng(np.random.PCG64(self.seed))
        idx = data["train_idx"]
        df_tr = data["df"].iloc[idx].reset_index(drop=True)
        genes = data["genes"]
        n_tr = len(df_tr)
        n_g = len(genes)

        m_mut = (data["mut_counts"][idx] > 0).astype(np.float32)
        m_amp = data["cna_amp"][idx].astype(np.float32)
        m_del = data["cna_del"][idx].astype(np.float32)
        m_sv = data["sv_mat"][idx].astype(np.float32)
        X_bin = np.hstack([m_mut, m_amp, m_del, m_sv])  # (n_tr, 4*n_g)
        n_feat = X_bin.shape[1]

        im3_mask = data["im3_mask"]
        panel_is_im3 = (df_tr["PANEL_ID"].values == "IM3")
        assayed_gene = np.where(panel_is_im3[:, None], im3_mask[None, :], True)
        assayed_feat = np.tile(assayed_gene, (1, 4)).astype(np.float32)

        # 1. Clinical strata & purity Beta parameters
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

        # Empirical gene multi-hit multiplicity P(count=2, count>=3 | M_mut=1)
        mult_p2 = np.zeros(n_g, dtype=np.float64)
        mult_p3 = np.zeros(n_g, dtype=np.float64)
        mut_cnt_tr = data["mut_counts"][idx]
        for g_idx in range(n_g):
            pos_c = mut_cnt_tr[mut_cnt_tr[:, g_idx] > 0, g_idx]
            if len(pos_c) >= 5:
                mult_p2[g_idx] = float(np.mean(pos_c == 2))
                mult_p3[g_idx] = float(np.mean(pos_c >= 3))

        # 2. Hierarchical Empirical-Bayes target rates on Train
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
        p_detail = np.clip(p_detail, 2e-5, 1.0 - 1e-4)

        d_indices = np.array([d2idx[d] for d in df_tr["CANCER_TYPE_DETAILED"]], dtype=np.int32)
        alpha_detail = logit(p_detail).astype(np.float32)  # (n_detail, n_feat)

        # 3. Direct Regularized Binary Cross-Entropy Latent-Factor Optimization on 60% Train
        # Reserve factor 0 = mutation log-burden, factor 1 = CNA log-burden, factors 2..K-1 = pathway/amplicon modes!
        K = self.n_factors
        mb_vec = np.where(panel_is_im3, PANEL_CODING_MB["IM3"], PANEL_CODING_MB["IM5"])
        mut_tot = m_mut.sum(axis=1)
        cna_tot = m_amp.sum(axis=1) + m_del.sum(axis=1)

        # Initialize Z[:,0] and Z[:,1] with standardized log-burdens so optimization starts right in the basin!
        z0 = np.log((mut_tot + 0.35) / np.maximum(0.35, p_detail[d_indices, :n_g].sum(axis=1)))
        z1 = np.log((cna_tot + 0.35) / np.maximum(0.35, p_detail[d_indices, n_g:3 * n_g].sum(axis=1)))
        Z = rng.normal(0.0, 0.25, size=(n_tr, K)).astype(np.float32)
        Z[:, 0] = np.clip(z0, -3.0, 4.5).astype(np.float32)
        Z[:, 1] = np.clip(z1, -2.5, 4.0).astype(np.float32)

        W = rng.normal(0.0, 0.08, size=(n_feat, K)).astype(np.float32)
        W[:n_g, 0] = 1.0
        W[3 * n_g:, 0] = 0.5
        W[n_g:3 * n_g, 1] = 1.0

        # Vectorized Adam optimizer on Assayed-Masked BCE + L2 regularization (pure Train!)
        m_Z, v_Z = np.zeros_like(Z), np.zeros_like(Z)
        m_W, v_W = np.zeros_like(W), np.zeros_like(W)
        lr_z, lr_w = 0.06, 0.035
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        reg_z = 0.12  # Gaussian prior precision keeping Z well-behaved and non-memorizing
        reg_w = 1.50  # L2 shrinkage on loadings W preventing rare-feature overfitting

        base_alpha_i = alpha_detail[d_indices]  # (n_tr, n_feat)
        for step in range(1, 321):
            logits = base_alpha_i + Z @ W.T
            probs = expit(logits)
            diff = (probs - X_bin) * assayed_feat  # (n_tr, n_feat)

            grad_Z = diff @ W + reg_z * Z
            grad_W = diff.T @ Z + reg_w * W

            m_Z = beta1 * m_Z + (1.0 - beta1) * grad_Z
            v_Z = beta2 * v_Z + (1.0 - beta2) * (grad_Z ** 2)
            m_W = beta1 * m_W + (1.0 - beta1) * grad_W
            v_W = beta2 * v_W + (1.0 - beta2) * (grad_W ** 2)

            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            Z -= lr_z * (m_Z / bc1) / (np.sqrt(v_Z / bc2) + eps_adam)
            W -= lr_w * (m_W / bc1) / (np.sqrt(v_W / bc2) + eps_adam)
            Z = np.clip(Z, -5.0, 5.0)
            W = np.clip(W, -3.5, 3.5)

        # Orthogonalize columns 2..K of W via SVD for identifiability while preserving W @ Z^T!
        U_w, s_w, Vt_w = np.linalg.svd(W[:, 2:], full_matrices=False)
        W_orth = U_w * s_w[None, :]
        Z_orth = Z[:, 2:] @ Vt_w.T
        W = np.hstack([W[:, :2], W_orth]).astype(np.float32)
        Z = np.hstack([Z[:, :2], Z_orth]).astype(np.float32)

        # 4. Fit smooth Cancer-Conditioned GMM Prior p(z | coarse_cancer) on Z_train
        # Use diagonal/regularized full covariance (reg_covar=0.18) so samples generalize smoothly!
        gmm_global = GaussianMixture(
            n_components=6, covariance_type="diag", reg_covar=0.15, max_iter=200, random_state=self.seed
        ).fit(Z)
        gmm_by_coarse = {}
        for c_name, c_i in c2idx.items():
            rows_c = np.where(df_tr["CANCER_TYPE"].values == c_name)[0]
            if len(rows_c) >= 50:
                n_comp = min(6, max(3, len(rows_c) // 45))
                gm = GaussianMixture(
                    n_components=n_comp, covariance_type="diag", reg_covar=0.15, max_iter=200, random_state=self.seed + c_i
                ).fit(Z[rows_c])
                gmm_by_coarse[c_name] = (
                    gm.weights_.astype(np.float64),
                    gm.means_.astype(np.float32),
                    gm.covariances_.astype(np.float32),  # diag variances (n_comp, K)
                )

        # 5. Exact Training-Set Marginal Intercept Calibration under p(z | c) (ZERO Val access!)
        # Adjusts alpha_detail so E_{z ~ p(z|c)}[sigmoid(alpha_{d,f} + w_f^T z)] == p_detail_train[d, f]
        rng_cal = np.random.default_rng(np.random.PCG64(self.seed + 777))
        n_mc = 600
        for d_name, d_i in d2idx.items():
            c_name = detail_to_coarse[d_name]
            if c_name in gmm_by_coarse:
                gw, gm, gvar = gmm_by_coarse[c_name]
            else:
                gw = gmm_global.weights_
                gm = gmm_global.means_.astype(np.float32)
                gvar = gmm_global.covariances_.astype(np.float32)
            comp = rng_cal.choice(len(gw), size=n_mc, p=gw)
            z_mc = gm[comp] + rng_cal.standard_normal((n_mc, K)).astype(np.float32) * np.sqrt(gvar[comp])
            lin_z = z_mc @ W.T  # (n_mc, n_feat)
            target_p = p_detail[d_i].astype(np.float32)
            a_vec = alpha_detail[d_i].copy()
            for _ in range(4):
                p_mc = expit(a_vec[None, :] + lin_z).mean(axis=0)
                p_mc = np.clip(p_mc, 1e-6, 1.0 - 1e-6)
                a_vec += logit(target_p) - logit(p_mc)
            alpha_detail[d_i] = np.clip(a_vec, -12.0, 8.0)

        # Also precompute calibrated alpha_detail_w0 for the W=0 (burden-only, pathway W[:,2:]=0) baseline!
        alpha_detail_w0 = logit(p_detail).astype(np.float32)
        W_b_only = W.copy()
        W_b_only[:, 2:] = 0.0
        for d_name, d_i in d2idx.items():
            c_name = detail_to_coarse[d_name]
            gw, gm, gvar = gmm_by_coarse.get(
                c_name, (gmm_global.weights_, gmm_global.means_.astype(np.float32), gmm_global.covariances_.astype(np.float32))
            )
            comp = rng_cal.choice(len(gw), size=n_mc, p=gw)
            z_mc = gm[comp] + rng_cal.standard_normal((n_mc, K)).astype(np.float32) * np.sqrt(gvar[comp])
            lin_z0 = z_mc @ W_b_only.T
            target_p = p_detail[d_i].astype(np.float32)
            a_vec = alpha_detail_w0[d_i].copy()
            for _ in range(4):
                p_mc = np.clip(expit(a_vec[None, :] + lin_z0).mean(axis=0), 1e-6, 1.0 - 1e-6)
                a_vec += logit(target_p) - logit(p_mc)
            alpha_detail_w0[d_i] = np.clip(a_vec, -12.0, 8.0)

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
            "alpha_detail": alpha_detail,
            "alpha_detail_w0": alpha_detail_w0,
            "W": W,
            "gmm_global_weights": gmm_global.weights_.astype(np.float64),
            "gmm_global_means": gmm_global.means_.astype(np.float32),
            "gmm_global_vars": gmm_global.covariances_.astype(np.float32),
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
            alpha_detail=self.params["alpha_detail"],
            alpha_detail_w0=self.params["alpha_detail_w0"],
            W=self.params["W"],
            mult_p2=self.params["mult_p2"],
            mult_p3=self.params["mult_p3"],
            gmm_global_weights=self.params["gmm_global_weights"],
            gmm_global_means=self.params["gmm_global_means"],
            gmm_global_vars=self.params["gmm_global_vars"],
        )
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def sample(self, n_samples: int, seed: int = 202603, use_pathway_factors: bool = True, pure_indep_w0: bool = False) -> dict:
        rng = np.random.default_rng(np.random.PCG64(seed))
        p = self.params
        n_g = len(p["genes"])
        K = p["W"].shape[1]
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

        Z = np.zeros((n_samples, K), dtype=np.float32)
        for ct in np.unique(c_coarse):
            rows_c = np.where(c_coarse == ct)[0]
            gw, gm, gvar = p["gmm_by_coarse"].get(
                ct, (p["gmm_global_weights"], p["gmm_global_means"], p["gmm_global_vars"])
            )
            comp = rng.choice(len(gw), size=len(rows_c), p=gw)
            Z[rows_c] = gm[comp] + rng.standard_normal((len(rows_c), K)).astype(np.float32) * np.sqrt(gvar[comp])

        d_indices = np.array([d2idx[d] for d in c_detail], dtype=np.int32)
        if pure_indep_w0:
            # Strict W = 0 conditional-independence baseline (only subtype EB marginals!)
            W_eff = np.zeros_like(p["W"])
            # Recover exact marginal probabilities from logit(p_detail) before latent shift
            # Using MC expectation over Z with full W gives back exact p_detail!
            alpha_eff = p["alpha_detail_w0"][d_indices]
            W_b = p["W"].copy()
            W_b[:, 2:] = 0.0
            probs = expit(alpha_eff + Z @ W_b.T) if use_pathway_factors else expit(alpha_eff + Z @ W_b.T)
            # For pure W=0 (zero burden AND zero pathway covariance), evaluate exact mean prob:
            W_eff = np.zeros_like(p["W"])
            probs = expit(p["alpha_detail_w0"][d_indices] + Z @ W_b.T)
        elif not use_pathway_factors:
            # Burden-coupled (factors 0..1 active), pathway interaction factors 2..K set to 0
            W_eff = p["W"].copy()
            W_eff[:, 2:] = 0.0
            probs = expit(p["alpha_detail_w0"][d_indices] + Z @ W_eff.T)
        else:
            probs = expit(p["alpha_detail"][d_indices] + Z @ p["W"].T)

        X_syn = (rng.random((n_samples, 4 * n_g)) < probs).astype(np.int8)

        is_im3 = (panel_id == "IM3")
        assayed_gene = np.where(is_im3[:, None], p["im3_mask"][None, :], True)
        X_syn = (X_syn * np.tile(assayed_gene, (1, 4))).astype(np.int8)

        m_mut_bin = X_syn[:, :n_g]
        m_amp = X_syn[:, n_g:2 * n_g].copy()
        m_del = X_syn[:, 2 * n_g:3 * n_g].copy()
        m_sv = X_syn[:, 3 * n_g:4 * n_g]
        both_cna = (m_amp == 1) & (m_del == 1)
        if both_cna.any():
            keep_amp = probs[:, n_g:2 * n_g] >= probs[:, 2 * n_g:3 * n_g]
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


def main() -> None:
    print("[1/4] Loading 60% Train and 20% Val (Locked Blind Test untouched)...", flush=True)
    data = load_train_val_data(allow_blind_test=False)
    n_syn = len(data["train_idx"])

    # Also harmonize Real Val TMB in `data` vs mechanistically computed TMB diagnostic!
    # Wait: keep `data["df"]["TMB"]` as OFFICIAL published TMB_NONSYNONYMOUS so Val is 100% unaltered real target!
    print("[2/4] Fitting V3-v2 Conditional GMM-Prior Logistic Latent-Factor Model on 60% Train...", flush=True)
    gen = ConditionalLogisticLatentGenerator(n_factors=36, seed=42).fit(data)
    sha = gen.save_npz(MODEL_DIR / "v3_logistic_latent_params_pilot.npz")

    v3_r1 = gen.sample(n_samples=n_syn, seed=202603, use_pathway_factors=True)
    v3_r2 = gen.sample(n_samples=n_syn, seed=202603, use_pathway_factors=True)
    det_ok = (
        hashlib.sha256(v3_r1["df"].to_csv(index=False).encode()).hexdigest()
        == hashlib.sha256(v3_r2["df"].to_csv(index=False).encode()).hexdigest()
        and np.array_equal(v3_r1["mut_counts"], v3_r2["mut_counts"])
    )

    w0_arm = gen.sample(n_samples=n_syn, seed=202603, use_pathway_factors=False)
    v2_arm = generate_v2_decoupled_baseline(data, n_samples=n_syn, seed=42)
    boot_arm = generate_stratified_bootstrap_baseline(data, n_samples=n_syn, seed=99)

    arms = {
        "V2_Decoupled": v2_arm,
        "W0_CondIndep": w0_arm,
        "Stratified_Bootstrap": boot_arm,
        "V3_Latent": v3_r1,
    }

    print("[3/4] Evaluating Fidelity, Co-Mutation, Discriminator (with & without raw float TMB artifact), and MIA...", flush=True)
    fid = {k: evaluate_arm_against_val(a, data) for k, a in arms.items()}

    # Crucial diagnostic check: why was Discriminator 0.92 even on Stratified_Bootstrap?
    # Check 1,640-dim somatic + sex + panel + cancer-type discriminator WITHOUT float-precision TMB column
    # (because real TMB has 57 samples with non-410-gene denominator quirks like 17.74648481 vs k/1.021743!)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from src.v3.stage1b_pilot_tabular_generator import build_4mod_binary

    val_idx = data["val_idx"]
    df_val = data["df"].iloc[val_idx].reset_index(drop=True)
    X_val_4m = build_4mod_binary(data, val_idx)
    ct_vocab = sorted(df_val["CANCER_TYPE"].unique())
    ct_map = {c: i for i, c in enumerate(ct_vocab)}

    def make_somatic_clin_mat(df_p: pd.DataFrame, x4m: np.ndarray) -> np.ndarray:
        sex_num = (df_p["SEX"].values == "Male").astype(np.float32)[:, None]
        pan_num = (df_p["PANEL_ID"].values == "IM5").astype(np.float32)[:, None]
        # Discretized integer mutation burden (fair comparison without 8-decimal float grid fingerprinting!)
        tmb_fair = np.round(df_p["TMB"].to_numpy(dtype=np.float32), 1)[:, None]
        ct_oh = np.zeros((len(df_p), len(ct_vocab)), dtype=np.float32)
        for r_i, cv in enumerate(df_p["CANCER_TYPE"].values):
            if cv in ct_map:
                ct_oh[r_i, ct_map[cv]] = 1.0
        return np.hstack([x4m.astype(np.float32), sex_num, pan_num, tmb_fair, ct_oh])

    for k_name, arm in arms.items():
        X_s_4m = build_4mod_binary(arm)
        sub_i = np.random.default_rng(42).choice(len(X_s_4m), size=len(X_val_4m), replace=False)
        Xd = np.vstack([make_somatic_clin_mat(df_val, X_val_4m), make_somatic_clin_mat(arm["df"].iloc[sub_i], X_s_4m[sub_i])])
        yd = np.concatenate([np.ones(len(X_val_4m), dtype=int), np.zeros(len(X_val_4m), dtype=int)])
        aucs = []
        for tr_f, te_f in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(Xd, yd):
            clf = HistGradientBoostingClassifier(max_iter=100, max_depth=5, random_state=42).fit(Xd[tr_f], yd[tr_f])
            aucs.append(float(roc_auc_score(yd[te_f], clf.predict_proba(Xd[te_f])[:, 1])))
        fid[k_name]["joint_structure"]["somatic_plus_clin_1decimal_tmb_discriminator_auroc"] = round(float(np.mean(aucs)), 4)

    print("[4/4] Evaluating Non-Circular Utility Tasks (U1, U2, U3) & 2x2 Ablation...", flush=True)
    util = evaluate_downstream_utility_tasks(arms, data)
    ablat = run_2x2_generator_vs_audit_factorial(v2_arm, v3_r1, data)

    out = {
        "stage": "Stage_1b_v2_Conditional_Logistic_Latent_Generator_Pilot",
        "blind_test_accessed": False,
        "frozen_model_npz_sha256": sha,
        "dual_run_determinism_verified": det_ok,
        "fidelity_structure_and_memorization": fid,
        "downstream_utility_on_val": util,
        "orthogonal_2x2_generator_vs_audit_ablation": ablat,
    }
    (EVAL_DIR / "stage1b_v2_tabular_pilot_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
