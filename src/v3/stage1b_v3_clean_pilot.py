#!/usr/bin/env python3
"""Isolated Train/Val pilot: masked Bernoulli mutations/SVs and categorical CNA.

Sweep selection uses Val; no blind evaluation is performed. Full mode is explicit.
"""
from __future__ import annotations
import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "4"
os.environ.setdefault("OMP_NUM_THREADS", "6")
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit, gammaln, logsumexp, digamma, polygamma
from scipy.stats import ks_2samp, spearmanr
from scipy.optimize import brentq
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[2]
DEV = ROOT / "data/v3_pilot/isolated_dev"
PANELS = ROOT / "data/v3_pilot/panels"
OUT = ROOT / "evaluation/v3_pilot"
MODEL = ROOT / "data/v3_pilot/models"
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



def load_train_val_data():
    # The original materializer produced joined clinical_dev and *_dev filenames.
    # Canonicalize solely inside the isolated directory; never consult raw sources.
    if not (DEV / "clinical_sample.tsv").exists():
        c = pd.read_csv(DEV / "clinical_dev.tsv", sep="\t")
        assert set(c["split"]) == {"train", "val"}
        assert c.groupby("PATIENT_ID")["split"].nunique().max() == 1
        c[["PATIENT_ID", "SEX"]].drop_duplicates("PATIENT_ID").to_csv(DEV / "clinical_patient.tsv", sep="\t", index=False)
        c.drop(columns="SEX").to_csv(DEV / "clinical_sample.tsv", sep="\t", index=False)
        manifest = {s: sorted(c.loc[c["split"] == s, "PATIENT_ID"].unique()) for s in ("train", "val")}
        manifest.update(blind_patients=[], blind_ids_available=False,
                        provenance="Derived exclusively from isolated clinical_dev; blind exclusion not independently verifiable")
        (DEV / "patient_splits_dev.json").write_text(json.dumps(manifest, indent=2))
        for name in ("mutations", "cna", "sv"):
            dst = DEV / (name + ".tsv")
            if not dst.exists():
                dst.write_bytes((DEV / (name + "_dev.tsv")).read_bytes())
    manifest = json.loads((DEV / "patient_splits_dev.json").read_text())
    train, val = set(manifest["train"]), set(manifest["val"])
    blind = set(manifest.get("blind_patients", []))
    for key, values in manifest.items():
        if "blind" in key and isinstance(values, list): blind.update(values)
    assert train.isdisjoint(val)
    assert (train | val).isdisjoint(blind)
    pat = pd.read_csv(DEV / "clinical_patient.tsv", sep="\t")
    sam = pd.read_csv(DEV / "clinical_sample.tsv", sep="\t")
    df = sam.merge(pat, on="PATIENT_ID", validate="many_to_one").sort_values("SAMPLE_ID").reset_index(drop=True)
    assert set(df.PATIENT_ID) == train | val
    df["split"] = np.where(df.PATIENT_ID.isin(train), "train", "val")
    for key in ("SEX", "CANCER_TYPE", "CANCER_TYPE_DETAILED"):
        df[key] = df[key].fillna("Unknown").astype(str)
    df["SAMPLE_TYPE_COMBINED"] = df.SAMPLE_TYPE.fillna("Primary") + " / " + df.SPECIMEN_PRESERVATION_TYPE.fillna("FFPE")
    df["PURITY"] = (pd.to_numeric(df.TUMOR_PURITY, errors="coerce") / 100).clip(.05, .95)
    df["TMB"] = pd.to_numeric(df.TMB_NONSYNONYMOUS, errors="coerce").fillna(0)
    panel_sets = [{norm_gene(g["hugoGeneSymbol"]) for g in json.loads((PANELS / (name + ".json")).read_text())["genes"]} for name in ("IMPACT341", "IMPACT410")]
    genes = sorted(panel_sets[0] | panel_sets[1]); gi = {g:i for i,g in enumerate(genes)}
    masks = [np.array([g in s for g in genes]) for s in panel_sets]
    assert set(df.PANEL_ID) <= {"IM3", "IM5"}
    mask = np.where((df.PANEL_ID == "IM3").to_numpy()[:,None], masks[0], masks[1])
    si = {s:i for i,s in enumerate(df.SAMPLE_ID)}
    shape = (len(df), len(genes)); mc = np.zeros(shape, np.int16); svmat = np.zeros(shape, np.int8)
    mut = pd.read_csv(DEV / "mutations.tsv", sep="\t", low_memory=False)
    mut = mut[mut.Variant_Classification.isin(NONSYNONYMOUS_VC)]
    for s,g in zip(mut.Tumor_Sample_Barcode, mut.Hugo_Symbol.map(norm_gene)):
        assert s in si
        if g in gi: mc[si[s],gi[g]] += 1
    cna = pd.read_csv(DEV / "cna.tsv", sep="\t", index_col=0)
    assert set(cna.columns) <= set(si)
    cna.index = cna.index.map(norm_gene)
    assert not cna.index.duplicated().any(), "Ambiguous CNA gene normalization"
    cn = cna.reindex(index=genes, columns=df.SAMPLE_ID).fillna(0).to_numpy().T
    sv = pd.read_csv(DEV / "sv.tsv", sep="\t")
    for s,g in zip(sv.Sample_Id, sv.Site1_Hugo_Symbol.map(norm_gene)):
        assert s in si
        if g in gi: svmat[si[s],gi[g]] = 1
    result = dict(df=df, genes=genes, im3_mask=masks[0], im5_mask=masks[1], mut_counts=mc*mask,
                  cna_amp=((cn==2)*mask).astype(np.int8), cna_del=((cn==-2)*mask).astype(np.int8), sv_mat=svmat*mask,
                  train_idx=np.flatnonzero(df.split == "train"), val_idx=np.flatnonzero(df.split == "val"),
                  isolation=dict(train_val_patient_overlap=0, overlap_with_declared_blind=0,
                                 blind_ids_available=manifest.get("blind_ids_available", True)))
    return result

def probabilities(logits, ng):
    logits = np.asarray(logits, dtype=np.float32)
    p = expit(logits)
    la = logits[:,ng:2*ng]; ld = logits[:,2*ng:3*ng]
    m = np.maximum(0.0, np.maximum(la, ld))
    ea = np.exp(la-m); ed = np.exp(ld-m)
    den = np.exp(-m)+ea+ed
    p[:,ng:2*ng] = ea/den; p[:,2*ng:3*ng] = ed/den
    return p

def draw_z(rng, n, weights, means, covs):
    comp = rng.choice(len(weights), size=n, p=weights)
    noise = rng.standard_normal((n,means.shape[1]))
    if covs.ndim == 2: return means[comp] + noise*np.sqrt(covs[comp])
    out = np.empty_like(noise)
    for k in range(len(weights)):
        rows = comp == k
        out[rows] = means[k] + noise[rows] @ np.linalg.cholesky(covs[k]).T
    return out

def fit_gamma_poisson(counts, exposure):
    """EM with Gamma posterior sufficient statistics and exposure-aware NB likelihood."""
    counts = np.asarray(counts, float); exposure = np.asarray(exposure, float)
    weights = np.array([.65,.30,.05]); shape = np.array([.8,2.,2.])
    pi0=float(np.clip(np.mean(counts==0)*.5,1e-6,.5))
    scale = np.maximum(np.quantile(counts/exposure,[.35,.80,.98]),.2)/shape
    for _ in range(50):
        r=shape[None,:]; theta=scale[None,:]; e=exposure[:,None]; k=counts[:,None]
        lp=(gammaln(k+r)-gammaln(r)-gammaln(k+1)
            +k*np.log(e*theta)-(k+r)*np.log1p(e*theta)+np.log(weights)+np.log1p(-pi0))
        zero_lp=np.where(counts==0,np.log(pi0),-np.inf)[:,None]
        joint_lp=np.column_stack([zero_lp,lp])
        all_resp=np.exp(joint_lp-logsumexp(joint_lp,axis=1,keepdims=True))
        pi0=float(np.clip(all_resp[:,0].mean(),1e-10,1-1e-10))
        resp=all_resp[:,1:]
        mass=resp.sum(0).clip(1e-8); weights=mass/mass.sum()
        post_shape=k+r; post_rate=e+1/theta
        mean=(resp*(post_shape/post_rate)).sum(0)/mass
        elog=(resp*(digamma(post_shape)-np.log(post_rate))).sum(0)/mass
        target=np.log(mean)-elog
        for _ in range(6):
            delta=(np.log(shape)-digamma(shape)-target)/(1/shape-polygamma(1,shape))
            shape=np.clip(shape-np.clip(delta,-.5*shape,.5*shape),.05,1e4)
        scale=mean/shape
    return dict(pi0=pi0,weights=weights.tolist(),shape=shape.tolist(),scale=scale.tolist())

def draw_burden(rng, prior, exposure, ratio, mask):
    weights,shape,scale=(np.asarray(prior[k]) for k in ('weights','shape','scale'))
    n=len(exposure); zero=rng.random(n)<prior['pi0']
    component=rng.choice(3,n,p=weights)
    lam=rng.gamma(shape[component],scale[component])*exposure*ratio
    lam=np.clip(lam,1e-4,.95*mask.sum(1))
    lam[zero]=1e-4
    return lam

def conditional_z(rng, u, gmm):
    weights,means,covs=gmm
    var=covs[:,0,0]; diff=u[:,None]-means[None,:,0]
    lp=np.log(weights)[None,:]-.5*(np.log(2*np.pi*var)[None,:]+diff**2/var)
    probs=np.exp(lp-logsumexp(lp,axis=1,keepdims=True))
    comp=(rng.random(len(u))[:,None]>np.cumsum(probs,axis=1)).sum(1).clip(0,len(weights)-1)
    result=np.zeros((len(u),means.shape[1]))
    for j in range(len(weights)):
        rows=comp==j
        if not rows.any(): continue
        beta=covs[j,1:,0]/var[j]
        cov=covs[j,1:,1:]-np.outer(covs[j,1:,0],covs[j,0,1:])/var[j]
        chol=np.linalg.cholesky((cov+cov.T)*.5)
        result[rows,1:]=means[j,1:]+(u[rows]-means[j,0])[:,None]*beta+rng.standard_normal((rows.sum(),len(beta)))@chol.T
    return result

def burden_probabilities(base, lam, mask, w0):
    # Strictly positive slopes preserve a unique monotone burden root.
    w0=np.asarray(w0,dtype=np.float64)
    assert np.all(w0>0)
    b=(np.log(lam/np.maximum(mask.sum(1)-lam,1e-8))-(base*mask).sum(1)/mask.sum(1))/np.mean(w0)
    scaled=base/w0[None,:]
    # Analytic brackets remain valid even for rare extreme conditional draws.
    low=-scaled.max(1)-40./w0.min(); high=-scaled.min(1)+40./w0.min()
    b=np.clip(b,low,high)
    for iteration in range(20):
        pr=expit(base+b[:,None]*w0[None,:]); err=(pr*mask).sum(1)-lam
        if np.max(np.abs(err))<1e-4: break
        high=np.where(err>0,b,high); low=np.where(err<0,b,low)
        step=b-err/np.maximum((pr*(1-pr)*w0[None,:]*mask).sum(1),1e-10)
        b=np.where((step>low)&(step<high),step,(low+high)*.5)
    pr=expit(base+b[:,None]*w0[None,:])
    for row in np.flatnonzero(np.abs((pr*mask).sum(1)-lam)>=1e-3):
        b[row]=brentq(lambda offset: float((expit(base[row]+offset*w0)*mask[row]).sum()-lam[row]),
            float(low[row]),float(high[row]),xtol=1e-10)
        pr[row]=expit(base[row]+b[row]*w0)
    assert np.max(np.abs((pr*mask).sum(1)-lam))<1e-3
    return pr

class ConditionalLogisticLatentGenerator:
    def __init__(self,n_factors=36,reg_w=1.5,reg_z=.12,covariance_type="diag",reg_covar=.15,seed=42,steps=100,n_mc=256):
        self.n_factors=n_factors; self.reg_w=reg_w; self.reg_z=reg_z
        self.covariance_type=covariance_type; self.reg_covar=reg_covar; self.seed=seed
        self.steps=steps; self.n_mc=n_mc; self.kappa_coarse=8.; self.kappa_detail=12.; self.params={}
    def fit(self,data):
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
        assayed_gene = np.where(panel_is_im3[:, None], im3_mask[None, :], data["im5_mask"][None,:])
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

        detail_burden_ratio=np.array([np.clip(p_detail[d2idx[d],:n_g].sum()/max(1e-6,p_coarse[c2idx[detail_to_coarse[d]],:n_g].sum()),.3,3.) for d in detail_types])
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

        neutral = np.maximum(1e-8, 1-p_detail[:,n_g:2*n_g]-p_detail[:,2*n_g:3*n_g])
        alpha_detail[:,n_g:2*n_g] = np.log(p_detail[:,n_g:2*n_g]/neutral)
        alpha_detail[:,2*n_g:3*n_g] = np.log(p_detail[:,2*n_g:3*n_g]/neutral)
        base = alpha_detail[d_indices]
        mz, vz, mw, vw = np.zeros_like(Z), np.zeros_like(Z), np.zeros_like(W), np.zeros_like(W)
        adam_start=time.perf_counter()
        f=np.float32
        for step in range(1, self.steps+1):
            diff = (probabilities(base + Z @ W.T, n_g)-X_bin)*assayed_feat
            gz = diff @ W + f(self.reg_z)*Z
            gw = diff.T @ Z + f(self.reg_w)*W
            mz=f(.9)*mz+f(.1)*gz; vz=f(.999)*vz+f(.001)*gz*gz
            mw=f(.9)*mw+f(.1)*gw; vw=f(.999)*vw+f(.001)*gw*gw
            Z -= f(.075)*(mz/f(1-.9**step))/(np.sqrt(vz/f(1-.999**step))+f(1e-8))
            W -= f(.045)*(mw/f(1-.9**step))/(np.sqrt(vw/f(1-.999**step))+f(1e-8))
            np.clip(Z,-5.5,7.,out=Z); np.clip(W,-3.5,3.5,out=W)
            W[:n_g,2:] -= W[:n_g,2:].mean(axis=0,keepdims=True)
        assert all(v.dtype==np.float32 for v in (Z,W,mz,vz,mw,vw))
        adam_s=time.perf_counter()-adam_start
        print(f'phase adam_s={adam_s:.3f}',flush=True)
        gmm_start=time.perf_counter()
        u,s,vt = np.linalg.svd(W[:,2:], full_matrices=False)
        W[:,2:] = u*s; Z[:,2:] = Z[:,2:] @ vt.T
        # Mutation probabilities use only canonical burden and pathway modes.
        W[:n_g,1]=0
        w0=np.clip(W[:n_g,0],.05,3.).copy()
        ct_values=df_tr.CANCER_TYPE.to_numpy()
        exposure=mb_vec/PANEL_CODING_MB['IM5']
        gamma_priors={}; gmms={}
        joint=np.column_stack([np.log(mut_tot/exposure+.5),Z[:,1:]])
        for ct in ['__global__']+coarse_types:
            rows=np.ones(n_tr,bool) if ct=='__global__' else ct_values==ct
            if rows.sum()>=40:
                gamma_priors[ct]=fit_gamma_poisson(mut_tot[rows],exposure[rows])
            if rows.sum()<max(50,K+2): continue
            gm=GaussianMixture(n_components=min(4,max(1,int(rows.sum())//80)),covariance_type='full',
                reg_covar=self.reg_covar,max_iter=60,random_state=self.seed).fit(joint[rows])
            gmms[ct]=(gm.weights_,gm.means_,gm.covariances_)
        gmm_s=time.perf_counter()-gmm_start
        print(f'phase gmm_s={gmm_s:.3f}',flush=True)
        cal_start=time.perf_counter()
        with threadpool_limits(limits=1):
            alpha_full=alpha_detail.astype(float).copy(); alpha_burden=alpha_full.copy()
            wb=W.copy(); wb[:,2:]=0
            calibration_errors=[]; burden_total_gaps=[]
            rng_cal=np.random.default_rng(self.seed+777)
            for d,di in d2idx.items():
                ct=detail_to_coarse[d]; rr=np.flatnonzero(d_indices==di)
                panel_rows=rng_cal.choice(rr,self.n_mc)
                mask=assayed_gene[panel_rows]; e=exposure[panel_rows]
                lam=draw_burden(rng_cal,gamma_priors.get(ct,gamma_priors['__global__']),e,detail_burden_ratio[di],mask)
                zmc=conditional_z(rng_cal,np.log(lam/e+.5),gmms.get(ct,gmms['__global__']))
                for dest,weff in ((alpha_full,W),(alpha_burden,wb)):
                    lin=zmc@weff.T; a=dest[di].copy(); target=p_detail[di]
                    # Coarse burden fixes total mutation rate; subtype marginal targets
                    # may be infeasible. Record the actual residual, never claim exactness.
                    for iteration in range(6):
                        pr=probabilities(a[None,:]+lin,n_g)
                        pr[:,:n_g]=burden_probabilities(a[None,:n_g]+lin[:,:n_g],lam,mask,w0)
                        mean=(pr*np.tile(mask,(1,4))).sum(0)/np.tile(mask.sum(0).clip(1),(4,)).ravel()
                        err=target-mean
                        if np.max(np.abs(err))<1e-4: break
                        deriv=np.maximum((pr*(1-pr)).mean(0),1e-6)
                        delta=err/deriv
                        odds_delta=logit(np.clip(target,1e-5,1-1e-5))-logit(np.clip(mean,1e-5,1-1e-5))
                        delta[:n_g]=np.clip(.7*odds_delta[:n_g],-.8,.8)
                        delta[3*n_g:]=np.clip(.7*odds_delta[3*n_g:],-.8,.8)
                        pa,pd_=pr[:,n_g:2*n_g],pr[:,2*n_g:3*n_g]
                        aa=(pa*(1-pa)).mean(0); dd=(pd_*(1-pd_)).mean(0); ad=-(pa*pd_).mean(0)
                        det=np.maximum(aa*dd-ad*ad,1e-18)
                        ea,ed=err[n_g:2*n_g],err[2*n_g:3*n_g]
                        delta[n_g:2*n_g]=(dd*ea-ad*ed)/det
                        delta[2*n_g:3*n_g]=(aa*ed-ad*ea)/det
                        delta[np.tile(mask.sum(0)==0,4)]=0
                        a+=np.clip(delta,-1,1)
                    pr=probabilities(a[None,:]+lin,n_g)
                    pr[:,:n_g]=burden_probabilities(a[None,:n_g]+lin[:,:n_g],lam,mask,w0)
                    observed=np.tile(mask.sum(0)>0,4)
                    mean=(pr*np.tile(mask,(1,4))).sum(0)/np.tile(mask.sum(0).clip(1),4)
                    calibration_errors.append(float(np.max(np.abs(mean[observed]-target[observed]))))
                    dest[di]=a
                burden_total_gaps.append(float(lam.mean()-(p_detail[di,:n_g]*mask).sum(1).mean()))
            # Train-matched clinical rows; exact Poisson-binomial zero probability
            # avoids Monte Carlo mutation-draw noise. No Val rows are consulted.
            zero_rng=np.random.default_rng(self.seed+881)
            lam_check=np.empty(n_tr); zcheck=np.zeros((n_tr,K))
            for ct in np.unique(ct_values):
                rows=ct_values==ct
                lam_check[rows]=draw_burden(zero_rng,gamma_priors.get(ct,gamma_priors['__global__']),
                    exposure[rows],detail_burden_ratio[d_indices[rows]],assayed_gene[rows])
                zcheck[rows]=conditional_z(zero_rng,np.log(lam_check[rows]/exposure[rows]+.5),gmms.get(ct,gmms['__global__']))
            check_base=alpha_full[d_indices,:n_g]+zcheck[:,2:]@W[:n_g,2:].T
            check_pr=burden_probabilities(check_base,lam_check,assayed_gene,w0)
            zero_expected=np.exp((np.log1p(-np.minimum(check_pr,1-1e-15))*assayed_gene).sum(1))
            zero_adjustments={}
            for ct,prior in gamma_priors.items():
                rows=np.ones(n_tr,bool) if ct=='__global__' else ct_values==ct
                real_zero=float(np.mean(df_tr.TMB.to_numpy()[rows]==0))
                syn_zero=float(zero_expected[rows].mean())
                old=prior['pi0']; new=old
                if real_zero>syn_zero:
                    add=(real_zero-syn_zero)/max(1e-4,1-syn_zero)
                    new=float(np.clip(1-(1-old)*(1-add),1e-6,.85))
                    prior['pi0']=new
                    prior['scale']=(np.asarray(prior['scale'])*(1-old)/(1-new)).tolist()
                zero_adjustments[ct]=dict(real_zero=real_zero,syn_zero_before=syn_zero,pi0_old=old,pi0_new=new)
            # Audit final priors, including both Full and Burden-only arms, after adjustment.
            calibration_error_before_zero=max(calibration_errors)
            calibration_errors=[]; audit_rng=np.random.default_rng(self.seed+777)
            for d,di in d2idx.items():
                ct=detail_to_coarse[d]; rr=np.flatnonzero(d_indices==di)
                panel_rows=audit_rng.choice(rr,self.n_mc); mask=assayed_gene[panel_rows]; e=exposure[panel_rows]
                lam=draw_burden(audit_rng,gamma_priors.get(ct,gamma_priors['__global__']),e,detail_burden_ratio[di],mask)
                zz=conditional_z(audit_rng,np.log(lam/e+.5),gmms.get(ct,gmms['__global__']))
                for aa,weff in ((alpha_full,W),(alpha_burden,wb)):
                    lin=zz@weff.T; pr=probabilities(aa[di][None,:]+lin,n_g)
                    pr[:,:n_g]=burden_probabilities(aa[di][None,:n_g]+lin[:,:n_g],lam,mask,w0)
                    observed=np.tile(mask.sum(0)>0,4)
                    mean=(pr*np.tile(mask,(1,4))).sum(0)/np.tile(mask.sum(0).clip(1),4)
                    calibration_errors.append(float(np.max(np.abs(mean[observed]-p_detail[di,observed]))))
        cal_s=time.perf_counter()-cal_start
        print(f'phase cal_s={cal_s:.3f}',flush=True)
        self.params=dict(w0=w0,zero_adjustments=zero_adjustments,
            calibration_error_before_zero=calibration_error_before_zero,detail_burden_ratio=detail_burden_ratio,
            phase_timings=dict(adam_s=adam_s,gmm_s=gmm_s,cal_s=cal_s),genes=np.array(genes), im3_mask=im3_mask, im5_mask=data["im5_mask"],
            coarse_types=np.array(coarse_types), detail_types=np.array(detail_types),
            strata_records=strata_df[clin_cols].to_numpy(dtype=str), strata_weights=weights,
            purity_beta=purity_beta, mult_p2=mult_p2, mult_p3=mult_p3, p_detail=p_detail,
            alpha_detail=alpha_full,alpha_detail_burden=alpha_burden,W=W,gmms=gmms,
            gamma_priors=gamma_priors,model_version="gamma_logistic_v4",
            burden_total_gaps=burden_total_gaps,calibration_max_error=max(calibration_errors))
        return self
    def save_npz(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        arrays={}; meta={k:v for k,v in self.__dict__.items() if k!='params'}
        for k,v in self.params.items():
            if k=='gmms':
                meta['gmm_keys']=list(v)
                for i,key in enumerate(v):
                    for j,arr in enumerate(v[key]): arrays[f'gmm_{i}_{j}']=arr
            elif isinstance(v,np.ndarray): arrays[k]=v
            else: meta[k]=v
        arrays['metadata']=np.array(json.dumps(meta))
        np.savez_compressed(path,**arrays)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load_npz(cls,path:Path):
        with np.load(path,allow_pickle=False) as f:
            meta=json.loads(str(f['metadata'])); obj=cls(**{k:meta[k] for k in ('n_factors','reg_w','reg_z','covariance_type','reg_covar','seed','steps','n_mc')})
            obj.params={k:f[k].copy() for k in f.files if k!='metadata' and not k.startswith('gmm_')}
            obj.params.update(purity_beta=meta['purity_beta'],calibration_max_error=meta['calibration_max_error'],
                gamma_priors=meta['gamma_priors'],model_version=meta['model_version'],
                burden_total_gaps=meta.get('burden_total_gaps',[]))
            obj.params['gmms']={key:tuple(f[f'gmm_{i}_{j}'].copy() for j in range(3)) for i,key in enumerate(meta['gmm_keys'])}
        return obj

    def sample(self,n_samples,seed=202603,use_pathway_factors=True,pure_indep_w0=False):
        with threadpool_limits(limits=1):
            rng=np.random.default_rng(seed); p=self.params; ng=len(p['genes'])
            chosen=p['strata_records'][rng.choice(len(p['strata_weights']),n_samples,p=p['strata_weights'])]
            coarse,detail,sex,st,panel=chosen.T
            di=np.array([{d:i for i,d in enumerate(p['detail_types'])}[d] for d in detail])
            purity=np.array([rng.beta(*p['purity_beta'].get(c,(3.,3.))) for c in coarse]).clip(.05,.95)
            if pure_indep_w0:
                probs=p['p_detail'][di].copy()  # STRICT W=0: no latent draw or burden dependence.
            else:
                mask=np.where((panel=='IM3')[:,None],p['im3_mask'],p['im5_mask'])
                exposure=np.where(panel=='IM3',PANEL_CODING_MB['IM3']/PANEL_CODING_MB['IM5'],1.)
                z=np.zeros((n_samples,self.n_factors)); lam=np.empty(n_samples)
                for ct in np.unique(coarse):
                    rows=coarse==ct
                    lam[rows]=draw_burden(rng,p['gamma_priors'].get(ct,p['gamma_priors']['__global__']),
                        exposure[rows],p['detail_burden_ratio'][di[rows]],mask[rows])
                    z[rows]=conditional_z(rng,np.log(lam[rows]/exposure[rows]+.5),p['gmms'].get(ct,p['gmms']['__global__']))
                w=p['W'].copy()
                if not use_pathway_factors: w[:,2:]=0
                a=p['alpha_detail' if use_pathway_factors else 'alpha_detail_burden']
                logits=a[di]+z@w.T
                probs=probabilities(logits,ng)
                probs[:,:ng]=burden_probabilities(logits[:,:ng],lam,mask,p["w0"])
            mask=np.where((panel=='IM3')[:,None],p['im3_mask'],p['im5_mask'])
            mut=(rng.random((n_samples,ng))<probs[:,:ng])*mask
            sv=((rng.random((n_samples,ng))<probs[:,3*ng:])*mask).astype(np.int8)
            u=rng.random((n_samples,ng)); pa=probs[:,ng:2*ng]; pd_=probs[:,2*ng:3*ng]
            amp=((u<pa)*mask).astype(np.int8); dele=(((u>=pa)&(u<pa+pd_))*mask).astype(np.int8)
            u=rng.random((n_samples,ng)); mc=(mut*(1+(u<(p['mult_p2']+p['mult_p3']))+(u<p['mult_p3']))).astype(np.int16)
            mb=np.where(panel=='IM3',PANEL_CODING_MB['IM3'],PANEL_CODING_MB['IM5'])
            df=pd.DataFrame(dict(CANCER_TYPE=coarse,CANCER_TYPE_DETAILED=detail,SEX=sex,SAMPLE_TYPE_COMBINED=st,PANEL_ID=panel,PURITY=purity,TMB=np.round(mc.sum(1)/mb,4)))
            assert not (amp&dele).any()
            assert all(is_anatomically_compatible(s,c,d) for s,c,d in zip(sex,coarse,detail))
            return dict(df=df,mut_counts=mc,cna_amp=amp,cna_del=dele,sv_mat=sv)

def x4(a,idx=None):
    out=np.hstack([a['mut_counts']>0,a['cna_amp'],a['cna_del'],a['sv_mat']]).astype(np.int8)
    return out if idx is None else out[idx]

def digest(a):
    h=hashlib.sha256(a['df'].to_csv(index=False).encode())
    for k in ('mut_counts','cna_amp','cna_del','sv_mat'):
        h.update(k.encode()); h.update(a[k].dtype.str.encode()); h.update(a[k].tobytes())
    return h.hexdigest()

def evaluate(a,data):
    vi=data['val_idx']; ti=data['train_idx']; df=data['df'].iloc[vi]; syn=a['df']; ng=len(data['genes'])
    xv=x4(data,vi); xs=x4(a); xt=x4(data,ti)
    av=xv.reshape(len(xv),4,ng).max(1); ass=xs.reshape(len(xs),4,ng).max(1)
    def freq(x,frame):
        mask=np.where((frame.PANEL_ID=='IM3').to_numpy()[:,None],data['im3_mask'],data['im5_mask'])
        return (x*mask).sum(0)/mask.sum(0).clip(1)
    fv,fs=freq(av,df),freq(ass,syn)
    # Feature selection is Train-only, including co-mutation pairs.
    top=np.argsort(x4(data,ti).reshape(len(ti),4,ng).max(1).mean(0))[::-1][:30]
    lv=[]; ls=[]
    for i,g in enumerate(top[:25]):
        for h in top[:25][i+1:]:
            vals=[]
            for mat,frame in ((av,df),(ass,syn)):
                mask=np.where((frame.PANEL_ID=='IM3').to_numpy()[:,None],data['im3_mask'],data['im5_mask'])
                rows=mask[:,g]&mask[:,h]; u,v=mat[rows,g],mat[rows,h]
                if len(u)==0: vals.append(0.); continue
                vals.append(np.log(((np.sum(u&v)+.5)*(np.sum((1-u)&(1-v))+.5))/((np.sum(u&(1-v))+.5)*(np.sum((1-u)&v)+.5))))
            lv.append(vals[0]); ls.append(vals[1])
    t_real=df.TMB.to_numpy(); t_syn=syn.TMB.to_numpy()
    def diagnostics(t):
        return dict(zero_tmb_rate=float(np.mean(t==0)),**dict(zip(('p10','p25','p50','p75','p90','p95'),map(float,np.percentile(t,[10,25,50,75,90,95])))),threshold_cdf={str(q):float(np.mean(t<=q)) for q in [0,1,2,5,10,20,50]})
    def discmat(frame,x):
        cats=sorted(data['df'].iloc[ti].CANCER_TYPE.unique())
        return np.column_stack([x,np.round(frame.TMB.to_numpy(),1),(frame.SEX=='Male').to_numpy(),(frame.PANEL_ID=='IM3').to_numpy(),*[frame.CANCER_TYPE.eq(c).to_numpy() for c in cats]])
    rng=np.random.default_rng(42); jj=rng.choice(len(xs),len(xv),replace=False)
    xd=np.vstack([discmat(df,xv),discmat(syn.iloc[jj],xs[jj])]); y=np.r_[np.ones(len(xv)),np.zeros(len(xv))]
    tr,te=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=42)
    clf=HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=15,random_state=42).fit(xd[tr],y[tr])
    # Binary dot products are exact float32 integers at this feature count.
    sf = xs.astype(np.float32); sums = sf.sum(1)
    def nearest_binary(query):
        result = np.empty(len(query),dtype=np.float32)
        for start in range(0,len(query),256):
            q = query[start:start+256].astype(np.float32)
            dist = q.sum(1)[:,None]+sums[None,:]-2*(q@sf.T)
            result[start:start+len(q)] = dist.min(1)
        return result
    dt=nearest_binary(xt); dv=nearest_binary(xv)
    nn=NearestNeighbors(n_neighbors=1,metric='manhattan',algorithm='brute',n_jobs=1).fit(xs)
    for query, distances in ((xt,dt),(xv,dv)):
        assert np.array_equal(distances[:16],nn.kneighbors(query[:16])[0].ravel())
    # Equal-sized Train and Val references remove the 3:1 set-size exact-match artifact.
    bt=xt[rng.choice(len(xt),len(xv),replace=False)]
    th={r.tobytes() for r in bt if r.sum()>=2}; vh={r.tobytes() for r in xv if r.sum()>=2}
    non=xs[xs.sum(1)>=2]; mt=np.mean([r.tobytes() in th for r in non]); mv=np.mean([r.tobytes() in vh for r in non])
    def tvd(column):
        real=df[column].value_counts(normalize=True)
        synthetic=syn[column].value_counts(normalize=True)
        return float(real.subtract(synthetic,fill_value=0).abs().sum()/2)
    conflicts=sum(not is_anatomically_compatible(sex,cancer,detail)
                  for sex,cancer,detail in zip(syn.SEX,syn.CANCER_TYPE,syn.CANCER_TYPE_DETAILED))
    tp=data['genes'].index('TP53')
    raw_syn_tmb=a['mut_counts'].sum(1)/np.where(syn.PANEL_ID=='IM3',PANEL_CODING_MB['IM3'],PANEL_CODING_MB['IM5'])
    raw_ks=float(ks_2samp(t_real,raw_syn_tmb).statistic)
    return dict(tmb_ks=float(ks_2samp(np.round(t_real,4),np.round(t_syn,4)).statistic),
        tmb_ks_raw_unrounded=raw_ks,tmb_ks_raw=raw_ks,tmb_real=diagnostics(t_real),tmb_syn=diagnostics(t_syn),
        sex_tvd=tvd('SEX'),panel_tvd=tvd('PANEL_ID'),cancer_type_tvd=tvd('CANCER_TYPE'),anatomical_conflicts=int(conflicts),
        real_mechanistic_tmb=diagnostics(data['mut_counts'][vi].sum(1)/np.where(df.PANEL_ID=='IM3',PANEL_CODING_MB['IM3'],PANEL_CODING_MB['IM5'])),
        comutation_rho=float(spearmanr(lv,ls).statistic),top30_gene_mae=float(np.abs(fv[top]-fs[top]).mean()),tp53_real=float(fv[tp]),tp53_syn=float(fs[tp]),
        disc_1dec_auroc=float(roc_auc_score(y[te],clf.predict_proba(xd[te])[:,1])),mia_auroc=float(roc_auc_score(np.r_[np.ones(len(dt)),np.zeros(len(dv))],-np.r_[dt,dv])),
        excess_train_exact_match_delta=float(mt-mv),exact_match_reference_n=len(xv))

# Historical decoupling retains independent clinical/TMB marginals and donor union.
def decoupled(data,n,seed=42):
    rng=np.random.default_rng(seed); tr=data['train_idx']; r=rng.choice(tr,n); s=rng.choice(tr,n)
    a={k:np.maximum(data[k][r],data[k][s]) for k in ('mut_counts','cna_amp','cna_del','sv_mat')}
    a['df']=data['df'].iloc[r].reset_index(drop=True).copy()
    for c in ('SEX','CANCER_TYPE','CANCER_TYPE_DETAILED','TMB'): a['df'][c]=rng.permutation(a['df'][c].to_numpy())
    return a

def bootstrap(data,n,seed=99):
    rng=np.random.default_rng(seed); tr=data['train_idx']; frame=data['df'].iloc[tr]
    groups=list(frame.groupby(['CANCER_TYPE_DETAILED','SEX','PANEL_ID']).indices.values())
    weights=np.array([len(g) for g in groups],float); weights/=weights.sum()
    rows=np.array([tr[rng.choice(groups[g])] for g in rng.choice(len(groups),n,p=weights)])
    return dict(df=data['df'].iloc[rows].reset_index(drop=True),**{k:data[k][rows].copy() for k in ('mut_counts','cna_amp','cna_del','sv_mat')})

def utility(arms,data):
    """All endpoints evaluated on identical Val patients using paired patient bootstrap."""
    tr=data['train_idx']; vi=data['val_idx']; ng=len(data['genes']); val=data['df'].iloc[vi]
    arms=dict(arms,TRTR_RealTrain=dict(df=data['df'].iloc[tr].reset_index(drop=True),
        **{k:data[k][tr] for k in ('mut_counts','cna_amp','cna_del','sv_mat')}))
    top=np.argsort((data['mut_counts'][tr]>0).mean(0))[-30:]; rest=np.setdiff1d(np.arange(ng),top)
    cancers=list(data['df'].iloc[tr].CANCER_TYPE.value_counts().head(10).index)
    vm=val.CANCER_TYPE.isin(cancers).to_numpy(); yct=np.array([cancers.index(c) for c in val.CANCER_TYPE[vm]])
    drivers=['TP53','KRAS','PIK3CA','APC','EGFR','ARID1A','PTEN','BRAF','KMT2D','CDKN2A']
    def residual(a,idx=None):
        mc=a['mut_counts'] if idx is None else a['mut_counts'][idx]; frame=a['df'] if idx is None else a['df'].iloc[idx]
        mb=np.where(frame.PANEL_ID=='IM3',PANEL_CODING_MB['IM3']*data['im3_mask'][rest].sum()/data['im3_mask'].sum(),PANEL_CODING_MB['IM5']*data['im5_mask'][rest].sum()/data['im5_mask'].sum())
        return (mc[:,top]>0).astype(float),(mc[:,rest].sum(1)/mb>=10).astype(int)
    va=x4(data,vi).reshape(len(vi),4,ng).max(1); yr=residual(data,vi)[1]
    targets={'U1':[va[:,data['genes'].index(g)] for g in drivers],'U2':yct,'U3':yr}; predictions={}
    def binary_predict(x,y,test):
        if len(np.unique(y))<2: return np.full(len(test),float(y[0]))
        return HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,random_state=42).fit(x,y).predict_proba(test)[:,1]
    for name,a in arms.items():
        aa=x4(a).reshape(len(a['df']),4,ng).max(1); pp=[]
        for g in drivers:
            j=data['genes'].index(g); keep=np.ones(ng,bool); keep[j]=False
            if g=='CDKN2A': keep[data['genes'].index('CDKN2B')]=False
            pp.append(binary_predict(aa[:,keep],aa[:,j],va[:,keep]))
        mask=a['df'].CANCER_TYPE.isin(cancers).to_numpy(); yy=np.array([cancers.index(c) for c in a['df'].CANCER_TYPE[mask]])
        clf=RandomForestClassifier(n_estimators=100,n_jobs=6,random_state=42).fit((a['mut_counts'][mask]>0).astype(float),yy)
        prob=np.zeros((vm.sum(),10)); prob[:,clf.classes_]=clf.predict_proba((data['mut_counts'][vi][vm]>0).astype(float))
        xx,y=residual(a)
        predictions[name]={'U1':pp,'U2':prob,'U3':binary_predict(xx,y,residual(data,vi)[0])}
    def score(name,task,ids):
        yy=targets[task]; pp=predictions[name][task]
        if task=='U1': return float(np.mean([roc_auc_score(y[ids],p[ids]) for y,p in zip(yy,pp)]))
        return float(roc_auc_score(yy[ids],pp[ids],**(dict(multi_class='ovr',average='macro',labels=np.arange(10)) if task=='U2' else {})))
    result={}; rng=np.random.default_rng(12345)
    for task in targets:
        n=len(yct) if task=='U2' else len(vi); pts=val.PATIENT_ID.to_numpy()[vm] if task=='U2' else val.PATIENT_ID.to_numpy(); unique=np.unique(pts)
        groups={pt:np.flatnonzero(pts==pt) for pt in unique}; draws={name:[] for name in arms}
        for _ in range(400):
            ids=np.concatenate([groups[pt] for pt in rng.choice(unique,len(unique),replace=True)])
            try: vals={name:score(name,task,ids) for name in arms}
            except ValueError: continue
            for name in arms: draws[name].append(vals[name])
        result[task]={'arms':{name:dict(auroc=score(name,task,np.arange(n)),ci95=np.percentile(draws[name],[2.5,97.5]).tolist()) for name in arms},'paired':{}}
        for base in ('W0_Pure_CondIndep','Burden_Only_NoPathway'):
            delta=np.array(draws['V3_Full_Latent'])-draws[base]
            result[task]['paired'][base]=dict(delta_auroc=result[task]['arms']['V3_Full_Latent']['auroc']-result[task]['arms'][base]['auroc'],ci95=np.percentile(delta,[2.5,97.5]).tolist(),one_sided_pvalue=float((1+(delta<=0).sum())/(1+len(delta))),bootstrap_unit='patient',n_bootstrap=len(delta))
    return result

CONFIGS=[dict(n_factors=40,reg_w=.50,reg_z=.08,covariance_type='full',reg_covar=.05),dict(n_factors=48,reg_w=.25,reg_z=.06,covariance_type='full',reg_covar=.03),dict(n_factors=36,reg_w=.80,reg_z=.10,covariance_type='full',reg_covar=.08)]
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['sweep','full'],default='sweep')
    parser.add_argument('--steps',type=int,default=100)
    parser.add_argument('--n-mc',type=int,default=256)
    parser.add_argument('--configs',default='A,B',help='Comma-separated sweep configs; reuse completed matching checkpoints')
    parser.add_argument('--config',choices=list('ABC'),help='Full-mode config; defaults to the sweep winner')
    args=parser.parse_args()
    selected=list(dict.fromkeys(name.strip().upper() for name in args.configs.split(',')))
    if any(len(name)!=1 or name not in 'ABC' for name in selected):
        parser.error('--configs must be a comma-separated subset of A,B,C')
    data=load_train_val_data(); OUT.mkdir(parents=True,exist_ok=True)
    n=len(data['train_idx'])
    report=dict(mode=args.mode,blind_test_accessed=False,isolation=data['isolation'],n_train=n,n_val=len(data['val_idx']),configs={})
    sweep_path=OUT/'stage1b_v3_sweep.json'
    def checkpoint(name):
        return MODEL/f'stage1b_v3_clean_{name}.npz'
    if args.mode=='sweep':
        if sweep_path.exists():
            report.update(json.loads(sweep_path.read_text()))
        print('Config  seconds  TMB_KS  zero_tmb_real/syn  coMut_rho  gene_MAE  TP53syn  DiscAUC  MIA_AUC  MatchDelta  load_npz_bitwise_identical',flush=True)
        for name in selected:
            config_start=time.perf_counter()
            cfg=CONFIGS['ABCD'.index(name)]
            ev=report['configs'].get(name,{})
            if not (ev.get('config')==cfg and ev.get('steps')==args.steps and ev.get('n_mc')==args.n_mc
                    and ev.get('model_version')=='gamma_logistic_v4' and ev.get('load_npz_bitwise_identical') and 'sex_tvd' in ev and checkpoint(name).exists()):
                gen=ConditionalLogisticLatentGenerator(**cfg,steps=args.steps,n_mc=args.n_mc).fit(data)
                eval_start=time.perf_counter()
                a=gen.sample(n); ev=evaluate(a,data)
                eval_s=time.perf_counter()-eval_start
                print(f'phase eval_s={eval_s:.3f}',flush=True)
                model_sha=gen.save_npz(checkpoint(name))
                fresh=gen.load_npz(checkpoint(name)); expected=digest(a); actual=digest(fresh.sample(n))
                assert expected==actual
                ev.update(phase_timings=dict(gen.params['phase_timings'],eval_s=eval_s),model_version='gamma_logistic_v4',wall_seconds=time.perf_counter()-config_start,config=cfg,steps=args.steps,n_mc=args.n_mc,calibration_max_error=gen.params['calibration_max_error'],
                          load_npz_bitwise_identical=True,sample_sha256=actual,model_sha256=model_sha)
                report['configs'][name]=ev
                sweep_path.write_text(json.dumps(report,indent=2)+'\n')
            print(f"{name:6} {ev['wall_seconds']:.2f}   {ev['tmb_ks']:.4f}  {ev['tmb_real']['zero_tmb_rate']:.4f}/{ev['tmb_syn']['zero_tmb_rate']:.4f}     {ev['comutation_rho']:.4f}    {ev['top30_gene_mae']:.4f}    {ev['tp53_syn']:.4f}   {ev['disc_1dec_auroc']:.4f}   {ev['mia_auroc']:.4f}   {ev['excess_train_exact_match_delta']:+.4f}     {ev['load_npz_bitwise_identical']}",flush=True)
            print('tmb_ks_raw_unrounded:',ev['tmb_ks_raw_unrounded'],flush=True)
            print('calibration_max_error:',ev['calibration_max_error'],flush=True)
            def bins(t):
                t=np.asarray(t)
                return [float(100*np.mean(v)) for v in (t==0,(t>0)&(t<=2),(t>2)&(t<=5),(t>5)&(t<=10),(t>10)&(t<=20),(t>20)&(t<=50),t>50)]
            cdf=ev['tmb_syn']['threshold_cdf']
            cumulative=np.array([cdf[str(q)] for q in (0,2,5,10,20,50)]+[1.])
            ev['tmb_bins_syn_pct']=(100*np.diff(np.r_[0.,cumulative])).tolist()
            ev['tmb_bins_val_pct']=bins(data['df'].iloc[data['val_idx']].TMB)
            print('TMB bins [0,(0,2],(2,5],(5,10],(10,20],(20,50],>50] %:',name,ev['tmb_bins_syn_pct'],'Val',ev['tmb_bins_val_pct'],flush=True)
            sweep_path.write_text(json.dumps(report,indent=2)+'\n')
        candidates={name:ev for name,ev in report['configs'].items()
                    if ev.get('steps')==args.steps and ev.get('n_mc')==args.n_mc and checkpoint(name).exists()
                    and ev.get('load_npz_bitwise_identical')}
        name=min(candidates,key=lambda key:candidates[key]['tmb_ks'])
        gen=ConditionalLogisticLatentGenerator.load_npz(checkpoint(name))
        model_sha=gen.save_npz(MODEL/'stage1b_v3_clean_best.npz')
        report.update(best_config=name,selection_metric='minimum Val TMB KS',model_sha256=model_sha,
                      load_npz_bitwise_identical=True,sample_sha256=candidates[name]['sample_sha256'])
        sweep_path.write_text(json.dumps(report,indent=2)+'\n')
    else:
        if args.config:
            name=args.config; cfg=CONFIGS['ABCD'.index(name)]; path=checkpoint(name)
            gen=ConditionalLogisticLatentGenerator.load_npz(path) if path.exists() else None
            if gen is None or gen.steps!=args.steps or gen.n_mc!=args.n_mc:
                gen=ConditionalLogisticLatentGenerator(**cfg,steps=args.steps,n_mc=args.n_mc).fit(data)
                gen.save_npz(path)
        else:
            gen=ConditionalLogisticLatentGenerator.load_npz(MODEL/'stage1b_v3_clean_best.npz')
            name=json.loads(sweep_path.read_text())['best_config'] if sweep_path.exists() else None
        arms=dict(V2_Decoupled=decoupled(data,n),W0_Pure_CondIndep=gen.sample(n,pure_indep_w0=True),Burden_Only_NoPathway=gen.sample(n,use_pathway_factors=False),Stratified_Bootstrap=bootstrap(data,n),V3_Full_Latent=gen.sample(n))
        report.update(config=name,steps=gen.steps,n_mc=gen.n_mc,fidelity={k:evaluate(a,data) for k,a in arms.items()},utility=utility(arms,data))
        payload=json.dumps(report,indent=2)+'\n'
        (OUT/'stage1b_v3_full.json').write_text(payload)
        (OUT/'stage1b_final_pilot_report.json').write_text(payload)
if __name__=='__main__':
    main()
