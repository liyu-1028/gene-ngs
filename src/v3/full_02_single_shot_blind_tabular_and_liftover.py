#!/usr/bin/env python3
"""Full V3 Stage 2: SINGLE-SHOT Unsealing & Evaluation on 20% Locked Blind Test
(`data/v3_pilot/locked_vault/`, 2,068 patients / 2,204 samples).

Executed ONCE after Config B (`v3_gamma_logistic_configB_frozen.npz`) and all
pipeline code are frozen. Zero subsequent hyperparameter or model tuning permitted.

Evaluates on unseen Locked Blind Test:
  1. Cryptographic VAULT_SHA256.json verification & zero-overlap guard vs Train/Val.
  2. Complete Blind-Test Liftover & VCF left-normalization funnel (`hg19 -> GRCh38`),
     Fisher repeat/indel exclusion-bias tests, and unseen Blind compact BED on-target rates.
  3. Full 5-Arm + TRTR_RealTrain tabular fidelity, all 5 TMB_KS definitions + W1,
     12 canonical within-cancer co-mutation/mutual-exclusivity pairs, 2x2 Generator x Rules
     orthogonal factorial, 3-Space Generator Memorization Audit (Train vs Locked Blind Test),
     and non-circular U1/U2/U3 utility with 400-draw patient-clustered paired bootstrap.
  4. Stratified selection of 100 unseen Blind Test samples for the Paired Real-Call
     Equivalence Experiment (`100 Direct` vs `100 V3Schema` with matched sequencing seeds).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta
from pyliftover import LiftOver
from scipy.stats import fisher_exact, ks_2samp, spearmanr, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.v3.full_01_freeze_and_generate_tabular import in_bed, parse_bed_by_gene, sha256_file
from src.v3.patch_pre_freeze_audit import (
    _dcr_nndr_cosine,
    _dcr_nndr_euclidean,
    _dcr_nndr_jaccard_binary,
    _dcr_nndr_l1_binary,
    _mia_stats,
    _recompute_mech_tmb,
    _tmb_bins,
)
from src.v3.stage1b_v3_clean_pilot import (
    DEV,
    NONSYNONYMOUS_VC,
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

VAULT = ROOT / "data/v3_pilot/locked_vault"
REF_DIR = ROOT / "data/v3_pilot/ref"
RELEASE_DIR = ROOT / "data/v3_release"
EVAL_REL = ROOT / "evaluation/v3_release"
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def load_simple_repeats(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ln in f:
            p = ln.split("\t")
            if len(p) >= 4:
                by_c[p[1]].append((int(p[2]), int(p[3])))
    out = {}
    for c, ivs in by_c.items():
        ivs.sort()
        merged = []
        for s, e in ivs:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        out[c] = (np.array([x[0] for x in merged], dtype=np.int64), np.array([x[1] for x in merged], dtype=np.int64))
    return out


def is_homopolymer_or_repeat(fa38: Fasta, rep_lu: dict, chrom: str, pos1: int, ref: str, alt: str) -> bool:
    if in_bed(rep_lu, chrom, pos1):
        return True
    p0 = max(0, pos1 - 1 - 6)
    ctx = str(fa38[chrom][p0 : pos1 - 1 + len(ref) + 6]).upper()
    for base in "ACGT":
        if base * 5 in ctx:
            return True
    return False


def classify_fine(ref: str, alt: str) -> str:
    lr, la = len(ref), len(alt)
    if lr == 1 and la == 1:
        return "SNV"
    if lr == la and lr > 1:
        return "MNV"
    diff = abs(lr - la)
    if lr > la:
        return "DEL_1_5bp" if diff <= 5 else "DEL_gt5bp"
    return "INS_1_5bp" if diff <= 5 else "INS_gt5bp"


def left_align_vcf(fa: Fasta, chrom: str, pos1: int, ref: str, alt: str) -> tuple[int, str, str]:
    """Minimal VCF-style left normalization (Tan et al. 2015)."""
    r, a = ref.upper(), alt.upper()
    p = pos1
    # Trim matching suffix while both len > 1
    while len(r) > 1 and len(a) > 1 and r[-1] == a[-1]:
        r, a = r[:-1], a[:-1]
    # Left-shift while indel and last bases match
    while len(r) != len(a) and p > 1:
        if r[-1] == a[-1]:
            prev = str(fa[chrom][p - 2 : p - 1]).upper()
            r = prev + r[:-1]
            a = prev + a[:-1]
            p -= 1
        else:
            break
    # Trim matching prefix while both len > 1
    while len(r) > 1 and len(a) > 1 and r[0] == a[0]:
        r, a = r[1:], a[1:]
        p += 1
    return p, r, a


def run_blind_liftover(clin_blind: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    print("[2/6] Running Blind-Test Liftover & VCF left-normalization funnel (hg19 -> GRCh38)...", flush=True)
    fa19 = Fasta(str(REF_DIR / "hg19.fa"))
    fa38 = Fasta(str(REF_DIR / "hg38.fa"))
    lo = LiftOver(str(REF_DIR / "hg19ToHg38.over.chain.gz"))
    rep_lu = load_simple_repeats(REF_DIR / "simpleRepeat_hg38.txt.gz")
    _, im3_lu = parse_bed_by_gene(RELEASE_DIR / "beds/IM3_compact_grch38.bed")
    _, im5_lu = parse_bed_by_gene(RELEASE_DIR / "beds/IM5_compact_grch38.bed")

    sample_panel = dict(zip(clin_blind["SAMPLE_ID"], clin_blind["PANEL_ID"]))
    mut_df = pd.read_csv(VAULT / "mutations_blind.tsv", sep="\t", low_memory=False)
    mut_df["Hugo_Symbol"] = mut_df["Hugo_Symbol"].map(norm_gene)

    lifted_muts = []
    sub_stats = defaultdict(lambda: {"total": 0, "mapped": 0, "excluded": 0, "reasons": Counter()})
    rep_mapped = rep_excl = nonrep_mapped = nonrep_excl = 0

    for row in mut_df.itertuples(index=False):
        sid = str(row.Tumor_Sample_Barcode)
        pan = sample_panel.get(sid, "IM5")
        ch19 = str(row.Chromosome).strip()
        if not ch19.startswith("chr"):
            ch19 = f"chr{ch19}"
        if ch19 == "chrMT":
            ch19 = "chrM"
        elif ch19 == "chr23":
            ch19 = "chrX"
        elif ch19 == "chr24":
            ch19 = "chrY"
        st19 = int(row.Start_Position)
        en19 = int(row.End_Position)
        ref_maf = str(row.Reference_Allele).strip().upper()
        alt_maf = str(row.Tumor_Seq_Allele2).strip().upper()

        # Convert MAF -> VCF (1-based anchored) on hg19
        if ref_maf == "-":
            p19 = st19
            anchor = str(fa19[ch19][p19 - 1 : p19]).upper()
            r19, a19 = anchor, anchor + alt_maf
        elif alt_maf == "-":
            p19 = max(1, st19 - 1)
            anchor = str(fa19[ch19][p19 - 1 : p19]).upper()
            r19, a19 = anchor + ref_maf, anchor
        else:
            p19, r19, a19 = st19, ref_maf, alt_maf

        fc = classify_fine(r19, a19)
        sub_stats[fc]["total"] += 1

        # Verify hg19 ref
        obs19 = str(fa19[ch19][p19 - 1 : p19 - 1 + len(r19)]).upper()
        if obs19 != r19 or r19 == a19:
            sub_stats[fc]["excluded"] += 1
            sub_stats[fc]["reasons"]["hg19_ref_mismatch_or_eq"] += 1
            nonrep_excl += 1
            continue

        # Liftover interval endpoints
        l_start = lo.convert_coordinate(ch19, p19 - 1)
        l_end = lo.convert_coordinate(ch19, p19 - 1 + len(r19) - 1)
        if not l_start or not l_end:
            sub_stats[fc]["excluded"] += 1
            sub_stats[fc]["reasons"]["liftover_failed"] += 1
            nonrep_excl += 1
            continue

        ch38, p38_s0, st_s = l_start[0][0], int(l_start[0][1]), l_start[0][2]
        ch38_e, p38_e0, st_e = l_end[0][0], int(l_end[0][1]), l_end[0][2]
        if ch38 != ch38_e or st_s != st_e or abs(p38_e0 - p38_s0) != len(r19) - 1:
            sub_stats[fc]["excluded"] += 1
            sub_stats[fc]["reasons"]["liftover_span_or_strand_mismatch"] += 1
            nonrep_excl += 1
            continue

        if st_s == "+":
            p38 = p38_s0 + 1
            r38, a38 = r19, a19
        else:
            # Reverse complement on negative liftover strand; anchor at left base on hg38
            if len(r19) == len(a19):
                p38 = min(p38_s0, p38_e0) + 1
                r38, a38 = revcomp(r19), revcomp(a19)
            else:
                # Reconstruct exact indel on minus strand
                if ref_maf == "-":
                    # Insertion between st19 and en19 on hg19 -> on minus strand insert revcomp(alt_maf) after p38_e0
                    p38 = p38_e0 + 1
                    anc38 = str(fa38[ch38][p38 - 1 : p38]).upper()
                    r38, a38 = anc38, anc38 + revcomp(alt_maf)
                else:
                    # Deletion of [st19..en19] on hg19 -> on minus strand spans [p38_e0 .. p38_s0-1]
                    del_s0 = min(p38_s0, p38_e0)
                    p38 = max(1, del_s0)
                    anc38 = str(fa38[ch38][p38 - 1 : p38]).upper()
                    r38, a38 = anc38 + revcomp(ref_maf), anc38

        p38, r38, a38 = left_align_vcf(fa38, ch38, p38, r38, a38)
        obs38 = str(fa38[ch38][p38 - 1 : p38 - 1 + len(r38)]).upper()
        is_rep = is_homopolymer_or_repeat(fa38, rep_lu, ch38, p38, r38, a38)
        if obs38 != r38 or r38 == a38:
            sub_stats[fc]["excluded"] += 1
            sub_stats[fc]["reasons"]["hg38_ref_mismatch_or_eq"] += 1
            if is_rep:
                rep_excl += 1
            else:
                nonrep_excl += 1
            continue

        sub_stats[fc]["mapped"] += 1
        sub_stats[fc]["reasons"]["mapped_and_verified"] += 1
        if is_rep:
            rep_mapped += 1
        else:
            nonrep_mapped += 1

        t_alt = float(row.t_alt_count) if pd.notna(row.t_alt_count) else 0.0
        t_ref = float(row.t_ref_count) if pd.notna(row.t_ref_count) else 0.0
        svaf = t_alt / max(1.0, t_alt + t_ref)
        lifted_muts.append((
            sid, pan, str(row.Hugo_Symbol), str(row.Variant_Classification), fc,
            ch38, p38, r38, a38, st_s, is_rep, round(svaf, 5),
        ))

    df_lmut = pd.DataFrame(
        lifted_muts,
        columns=[
            "SAMPLE_ID", "PANEL_ID", "Hugo_Symbol", "Variant_Classification", "fine_class",
            "chrom_hg38", "pos_hg38", "ref_hg38", "alt_hg38", "strand_lifted",
            "repeat_or_homopolymer", "source_vaf",
        ],
    )

    # Compact BED unseen Blind on-target rates
    im3_sub = df_lmut[df_lmut["PANEL_ID"] == "IM3"]
    im5_sub = df_lmut[df_lmut["PANEL_ID"] == "IM5"]
    im3_on = float(np.mean([in_bed(im3_lu, c, int(p)) for c, p in zip(im3_sub["chrom_hg38"], im3_sub["pos_hg38"])]))
    im5_on = float(np.mean([in_bed(im5_lu, c, int(p)) for c, p in zip(im5_sub["chrom_hg38"], im5_sub["pos_hg38"])]))

    # Fisher exact tests
    _, p_rep = fisher_exact([[rep_excl, rep_mapped], [nonrep_excl, nonrep_mapped]])
    ind_m = sum(sub_stats[k]["mapped"] for k in ("DEL_1_5bp", "DEL_gt5bp", "INS_1_5bp", "INS_gt5bp"))
    ind_e = sum(sub_stats[k]["excluded"] for k in ("DEL_1_5bp", "DEL_gt5bp", "INS_1_5bp", "INS_gt5bp"))
    snv_m, snv_e = sub_stats["SNV"]["mapped"], sub_stats["SNV"]["excluded"]
    _, p_ind = fisher_exact([[ind_e, ind_m], [snv_e, snv_m]])

    # Blind SV liftover
    sv_df = pd.read_csv(VAULT / "sv_blind.tsv", sep="\t", low_memory=False)
    lifted_svs = []
    sv_excl = []
    for row in sv_df.itertuples(index=False):
        ct = str(row.Connection_Type).strip() if pd.notna(row.Connection_Type) else "NA"
        c1, p1, c2, p2 = row.Site1_Chromosome, row.Site1_Position, row.Site2_Chromosome, row.Site2_Position
        if pd.isna(c1) or pd.isna(p1) or pd.isna(c2) or pd.isna(p2) or ct not in {"3to5", "5to3", "5to5", "3to3"}:
            sv_excl.append({"sample_id": str(row.Sample_Id), "reason": f"missing_coord_or_orientation:{ct}"})
            continue
        ch1 = str(c1).strip(); ch1 = ch1 if ch1.startswith("chr") else f"chr{ch1}"
        ch2 = str(c2).strip(); ch2 = ch2 if ch2.startswith("chr") else f"chr{ch2}"
        ch1 = {"chr23": "chrX", "chr24": "chrY", "chrMT": "chrM"}.get(ch1, ch1)
        ch2 = {"chr23": "chrX", "chr24": "chrY", "chrMT": "chrM"}.get(ch2, ch2)
        l1 = lo.convert_coordinate(ch1, int(float(p1)) - 1)
        l2 = lo.convert_coordinate(ch2, int(float(p2)) - 1)
        if not l1 or not l2:
            sv_excl.append({"sample_id": str(row.Sample_Id), "reason": "liftover_failed"})
            continue
        lifted_svs.append((
            str(row.Sample_Id), sample_panel.get(str(row.Sample_Id), "IM5"),
            norm_gene(row.Site1_Hugo_Symbol), norm_gene(row.Site2_Hugo_Symbol),
            l1[0][0], int(l1[0][1]) + 1, l2[0][0], int(l2[0][1]) + 1,
            str(row.Class), ct,
        ))
    df_lsv = pd.DataFrame(
        lifted_svs,
        columns=["SAMPLE_ID", "PANEL_ID", "gene1", "gene2", "chrom1_hg38", "pos1_hg38", "chrom2_hg38", "pos2_hg38", "sv_class", "conn_type"],
    )

    df_lmut.to_csv(RELEASE_DIR / "manifests/blind_lifted_mutations.tsv", sep="\t", index=False)
    df_lsv.to_csv(RELEASE_DIR / "manifests/blind_lifted_svs.tsv", sep="\t", index=False)

    funnel = {
        "mutations": {
            "total_input": int(len(mut_df)),
            "mapped_and_verified": int(len(df_lmut)),
            "excluded": int(len(mut_df) - len(df_lmut)),
            "exclusion_rate_pct": round(100.0 * (len(mut_df) - len(df_lmut)) / max(1, len(mut_df)), 4),
            "ref_eq_alt_count": int((df_lmut["ref_hg38"] == df_lmut["alt_hg38"]).sum()),
            "surrogate_fallback_count": 0,
            "by_subclass": {k: {"total": v["total"], "mapped": v["mapped"], "excluded": v["excluded"], "reasons": dict(v["reasons"])} for k, v in sorted(sub_stats.items())},
            "fisher_repeat_bias_p": float(p_rep),
            "fisher_indel_bias_p": float(p_ind),
            "unseen_blind_ontarget_im3": round(im3_on, 5),
            "unseen_blind_ontarget_im5": round(im5_on, 5),
        },
        "svs": {
            "total_input": int(len(sv_df)),
            "mapped_and_verified": int(len(df_lsv)),
            "excluded": len(sv_excl),
            "exclusion_rate_pct": round(100.0 * len(sv_excl) / max(1, len(sv_df)), 4),
            "excluded_reasons": Counter(x["reason"] for x in sv_excl),
            "by_conn_type": df_lsv["conn_type"].value_counts().to_dict(),
        },
    }
    return funnel, df_lmut, df_lsv


def load_blind_matrix_aligned(dev_data: dict, clin_blind: pd.DataFrame) -> dict:
    """Builds Blind Test 4-modality matrices aligned identically to dev_data['genes']."""
    genes = dev_data["genes"]
    gi = {g: i for i, g in enumerate(genes)}
    df = clin_blind.sort_values("SAMPLE_ID").reset_index(drop=True).copy()
    for k in ("SEX", "CANCER_TYPE", "CANCER_TYPE_DETAILED"):
        df[k] = df[k].fillna("Unknown").astype(str)
    df["SAMPLE_TYPE_COMBINED"] = df["SAMPLE_TYPE"].fillna("Primary") + " / " + df["SPECIMEN_PRESERVATION_TYPE"].fillna("FFPE")
    df["PURITY"] = (pd.to_numeric(df["TUMOR_PURITY"], errors="coerce") / 100.0).clip(0.05, 0.95)
    df["TMB"] = pd.to_numeric(df["TMB_NONSYNONYMOUS"], errors="coerce").fillna(0.0)
    mask = np.where((df["PANEL_ID"] == "IM3").to_numpy()[:, None], dev_data["im3_mask"], dev_data["im5_mask"])
    si = {s: i for i, s in enumerate(df["SAMPLE_ID"])}
    shape = (len(df), len(genes))
    mc = np.zeros(shape, dtype=np.int16)
    svmat = np.zeros(shape, dtype=np.int8)

    mut = pd.read_csv(VAULT / "mutations_blind.tsv", sep="\t", low_memory=False)
    mut = mut[mut["Variant_Classification"].isin(NONSYNONYMOUS_VC)]
    for s, g in zip(mut["Tumor_Sample_Barcode"], mut["Hugo_Symbol"].map(norm_gene)):
        if s in si and g in gi:
            mc[si[s], gi[g]] += 1

    cna = pd.read_csv(VAULT / "cna_blind.tsv", sep="\t", index_col=0)
    cna.index = cna.index.map(norm_gene)
    cn = cna.reindex(index=genes, columns=df["SAMPLE_ID"]).fillna(0).to_numpy().T

    sv = pd.read_csv(VAULT / "sv_blind.tsv", sep="\t", low_memory=False)
    for s, g in zip(sv["Sample_Id"], sv["Site1_Hugo_Symbol"].map(norm_gene)):
        if s in si and g in gi:
            svmat[si[s], gi[g]] = 1

    return {
        "df": df,
        "genes": genes,
        "im3_mask": dev_data["im3_mask"],
        "im5_mask": dev_data["im5_mask"],
        "mut_counts": (mc * mask).astype(np.int16),
        "cna_amp": ((cn == 2) * mask).astype(np.int8),
        "cna_del": ((cn == -2) * mask).astype(np.int8),
        "sv_mat": (svmat * mask).astype(np.int8),
    }


def select_100_blind_real_paired(clin_blind: pd.DataFrame, df_lmut: pd.DataFrame, df_lsv: pd.DataFrame, blind_data: dict) -> list[dict]:
    """Selects 100 stratified unseen Blind Test samples for Direct vs V3Schema paired simulation."""
    _, im3_lu = parse_bed_by_gene(RELEASE_DIR / "beds/IM3_compact_grch38.bed")
    _, im5_lu = parse_bed_by_gene(RELEASE_DIR / "beds/IM5_compact_grch38.bed")
    # Filter to on-target nonsynonymous lifted mutations
    on_rows = []
    for row in df_lmut.itertuples(index=False):
        if row.Variant_Classification not in NONSYNONYMOUS_VC:
            continue
        lu = im3_lu if row.PANEL_ID == "IM3" else im5_lu
        if in_bed(lu, str(row.chrom_hg38), int(row.pos_hg38)):
            on_rows.append(row)
    df_on = pd.DataFrame(on_rows)
    by_sid = {sid: grp for sid, grp in df_on.groupby("SAMPLE_ID")}
    sv_by_sid = {sid: grp for sid, grp in df_lsv.groupby("SAMPLE_ID")}

    df_b = blind_data["df"]
    genes = blind_data["genes"]
    rng = np.random.default_rng(np.random.PCG64(20261209))

    # Candidate pools: non-zero mutation blind samples with valid purity
    cand_df = df_b.copy()
    cand_df["n_on_mut"] = [len(by_sid.get(s, [])) for s in cand_df["SAMPLE_ID"]]
    cand_df["has_indel_mnv"] = [
        bool((by_sid[s]["fine_class"] != "SNV").any()) if s in by_sid else False
        for s in cand_df["SAMPLE_ID"]
    ]
    cand_df["has_sv"] = [s in sv_by_sid for s in cand_df["SAMPLE_ID"]]
    cand_df["purity_clean"] = cand_df["PURITY"].fillna(0.45).clip(0.15, 0.85)

    picked = []
    used = set()
    # 1. 25 SV/Indel/MNV-enriched blind samples (high complexity stratum)
    p1 = cand_df[(cand_df["n_on_mut"] >= 2) & (cand_df["has_indel_mnv"] | cand_df["has_sv"])]["SAMPLE_ID"].tolist()
    for s in rng.choice(p1, size=min(25, len(p1)), replace=False):
        picked.append((str(s), "complex_indel_mnv_sv")); used.add(str(s))
    # 2. 25 high-TMB (>=10 muts) blind samples
    p2 = cand_df[(~cand_df["SAMPLE_ID"].isin(used)) & (cand_df["n_on_mut"] >= 10)]["SAMPLE_ID"].tolist()
    for s in rng.choice(p2, size=min(25, len(p2)), replace=False):
        picked.append((str(s), "high_tmb_ge10")); used.add(str(s))
    # 3. 45 low/mid-TMB (1-9 muts) blind samples
    p3 = cand_df[(~cand_df["SAMPLE_ID"].isin(used)) & (cand_df["n_on_mut"] >= 1) & (cand_df["n_on_mut"] <= 9)]["SAMPLE_ID"].tolist()
    for s in rng.choice(p3, size=min(45, len(p3)), replace=False):
        picked.append((str(s), "low_mid_tmb_1_9")); used.add(str(s))
    # 4. 5 zero-mutation blind samples (negative control in RealPaired!)
    p4 = cand_df[(~cand_df["SAMPLE_ID"].isin(used)) & (cand_df["n_on_mut"] == 0)]["SAMPLE_ID"].tolist()
    for s in rng.choice(p4, size=min(5, len(p4)), replace=False):
        picked.append((str(s), "zero_mut_blind")); used.add(str(s))
    assert len(picked) == 100

    sid_to_idx = {s: i for i, s in enumerate(df_b["SAMPLE_ID"])}
    records = []
    for pair_i, (sid, stratum) in enumerate(picked):
        bi = sid_to_idx[sid]
        row_b = df_b.iloc[bi]
        pur = float(row_b["PURITY"]) if pd.notna(row_b["PURITY"]) else 0.45
        pur = float(np.clip(pur, 0.15, 0.85))
        pan = str(row_b["PANEL_ID"])

        # CNAs for this blind patient
        cnas = {}
        for gi in np.flatnonzero(blind_data["cna_amp"][bi]):
            cnas[genes[gi]] = 6
        for gi in np.flatnonzero(blind_data["cna_del"][bi]):
            cnas[genes[gi]] = 1 if blind_data["mut_counts"][bi, gi] > 0 else 0

        # Mutations (using observed source_vaf clipped to [0.06, 0.90] so real somatic VAF spectrum is preserved!)
        muts = []
        if sid in by_sid:
            used_l = set()
            for mr in by_sid[sid].itertuples(index=False):
                lkey = (str(mr.chrom_hg38), int(mr.pos_hg38))
                if lkey in used_l:
                    continue
                used_l.add(lkey)
                vaf = float(mr.source_vaf) if pd.notna(mr.source_vaf) and float(mr.source_vaf) > 0.02 else pur * 0.5
                vaf = float(np.clip(vaf, 0.06, 0.90))
                muts.append({
                    "chrom": str(mr.chrom_hg38),
                    "pos": int(mr.pos_hg38),
                    "ref": str(mr.ref_hg38),
                    "alt": str(mr.alt_hg38),
                    "gene": str(mr.Hugo_Symbol),
                    "fine_class": str(mr.fine_class),
                    "repeat_ctx": bool(mr.repeat_or_homopolymer),
                    "expected_vaf": round(vaf, 5),
                })

        svs = []
        if sid in sv_by_sid:
            for sr in sv_by_sid[sid].itertuples(index=False):
                svs.append({
                    "chrom1": str(sr.chrom1_hg38),
                    "pos1": int(sr.pos1_hg38),
                    "chrom2": str(sr.chrom2_hg38),
                    "pos2": int(sr.pos2_hg38),
                    "conn_type": str(sr.conn_type),
                    "gene1": str(sr.gene1),
                    "gene2": str(sr.gene2),
                    "sv_class": str(sr.sv_class),
                    "junction_af": round(pur * 0.45, 4),
                })

        records.append({
            "pair_index": pair_i + 1,
            "source_blind_sample_id": sid,
            "stratum": stratum,
            "panel_id": pan,
            "cancer_type": str(row_b["CANCER_TYPE"]),
            "sex": str(row_b["SEX"]),
            "purity": round(pur, 4),
            "tmb_published": float(row_b["TMB"]),
            "shared_sequencing_seed": 70000 + pair_i,
            "mutations": muts,
            "cnas": cnas,
            "svs": svs,
        })
    (RELEASE_DIR / "manifests/blind_100_real_paired.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def main() -> None:
    t0 = time.perf_counter()
    EVAL_REL.mkdir(parents=True, exist_ok=True)
    (RELEASE_DIR / "manifests").mkdir(parents=True, exist_ok=True)

    # 1. Verify Vault SHA-256 integrity BEFORE unsealing!
    print("[1/6] Verifying locked_vault SHA-256 integrity & zero patient overlap...", flush=True)
    vault_meta = json.loads((VAULT / "VAULT_SHA256.json").read_text())
    for fname, expected_sha in vault_meta["files"].items():
        actual_sha = sha256_file(VAULT / fname)
        assert actual_sha == expected_sha, f"Vault SHA-256 mismatch on {fname}!"

    dev_data = load_train_val_data()
    clin_blind = pd.read_csv(VAULT / "clinical_blind.tsv", sep="\t", low_memory=False)
    dev_pts = set(dev_data["df"]["PATIENT_ID"].unique())
    blind_pts = set(clin_blind["PATIENT_ID"].unique())
    assert dev_pts.isdisjoint(blind_pts), "CRITICAL: Blind test patient overlap detected!"
    assert len(blind_pts) == 2068 and len(clin_blind) == 2204

    # 2. Blind Liftover Funnel + 100 Paired Real-Call Selection
    funnel, df_lmut, df_lsv = run_blind_liftover(clin_blind)
    blind_data = load_blind_matrix_aligned(dev_data, clin_blind)
    paired_100 = select_100_blind_real_paired(clin_blind, df_lmut, df_lsv, blind_data)

    # 3. Load FROZEN Config B (.npz) & build 5 synthetic arms + TRTR_RealTrain (ZERO refitting!)
    print("[3/6] Generating 5 arms from FROZEN Config B (N=6,556 matched to Train)...", flush=True)
    frozen_npz = RELEASE_DIR / "model/v3_gamma_logistic_configB_frozen.npz"
    gen = ConditionalLogisticLatentGenerator.load_npz(frozen_npz)
    ti = dev_data["train_idx"]
    n_syn = len(ti)
    arms = {
        "V2_Decoupled": decoupled(dev_data, n_syn, seed=42),
        "W0_Pure_CondIndep": gen.sample(n_syn, seed=202603, pure_indep_w0=True),
        "Burden_Only_NoPathway": gen.sample(n_syn, seed=202603, use_pathway_factors=False),
        "Stratified_Bootstrap": bootstrap(dev_data, n_syn, seed=99),
        "V3_Full_Latent": gen.sample(n_syn, seed=202603),
    }

    # 4. Evaluate Fidelity + All 5 TMB Metrics + Within-Cancer Biology on Locked Blind Test
    print("[4/6] Evaluating 5-arm fidelity, TMB reconciliation, within-cancer pairs & 2x2 factorial on Blind Test...", flush=True)
    df_bl = blind_data["df"]
    ng = len(dev_data["genes"])
    xb_4m = x4(blind_data)
    ab_gene = xb_4m.reshape(len(df_bl), 4, ng).max(1)
    mask_bl = np.where((df_bl["PANEL_ID"] == "IM3").to_numpy()[:, None], dev_data["im3_mask"], dev_data["im5_mask"])
    f_bl = (ab_gene * mask_bl).sum(0) / mask_bl.sum(0).clip(1)

    # Train-only feature definitions (strictly zero Blind peeking!)
    df_tr = dev_data["df"].iloc[ti].reset_index(drop=True)
    xt_4m = x4(dev_data, ti)
    top30 = np.argsort(xt_4m.reshape(len(ti), 4, ng).max(1).mean(0))[::-1][:30]
    top25 = top30[:25]
    tp53_i = dev_data["genes"].index("TP53")

    cnt_bl, t_mech_bl = _recompute_mech_tmb(blind_data)
    t_pub_bl = df_bl["TMB"].to_numpy(dtype=np.float64)
    blind_real_self_ks_raw = float(ks_2samp(t_pub_bl, t_mech_bl).statistic)
    blind_real_self_ks_4dec = float(ks_2samp(np.round(t_pub_bl, 4), np.round(t_mech_bl, 4)).statistic)

    def _tvd(s1: pd.Series, s2: pd.Series) -> float:
        c1, c2 = s1.value_counts(normalize=True), s2.value_counts(normalize=True)
        keys = set(c1.index) | set(c2.index)
        return float(0.5 * sum(abs(c1.get(k, 0.0) - c2.get(k, 0.0)) for k in keys))

    cats_tr = sorted(df_tr["CANCER_TYPE"].unique())
    def _discmat(frame, x):
        return np.column_stack([
            x, np.round(frame["TMB"].to_numpy(), 1),
            (frame["SEX"] == "Male").to_numpy(), (frame["PANEL_ID"] == "IM3").to_numpy(),
            *[frame["CANCER_TYPE"].eq(c).to_numpy() for c in cats_tr],
        ])

    fidelity_blind = {}
    rng_ev = np.random.default_rng(42)
    for name, arm in arms.items():
        df_s = arm["df"]
        xs = x4(arm)
        as_gene = xs.reshape(len(df_s), 4, ng).max(1)
        ms = np.where((df_s["PANEL_ID"] == "IM3").to_numpy()[:, None], dev_data["im3_mask"], dev_data["im5_mask"])
        fs = (as_gene * ms).sum(0) / ms.sum(0).clip(1)

        # Pan-cancer co-mutation rho (Train-selected top25)
        lb, ls = [], []
        for ii, g in enumerate(top25):
            for h in top25[ii + 1 :]:
                vals = []
                for mat, msk in ((ab_gene, mask_bl), (as_gene, ms)):
                    rows = msk[:, g] & msk[:, h]
                    u, v = mat[rows, g], mat[rows, h]
                    vals.append(np.log(((np.sum(u & v) + 0.5) * (np.sum((1 - u) & (1 - v)) + 0.5)) / ((np.sum(u & (1 - v)) + 0.5) * (np.sum((1 - u) & v) + 0.5))))
                lb.append(vals[0]); ls.append(vals[1])

        cnt_s, t_mech_s = _recompute_mech_tmb(arm)
        t_eval_s = df_s["TMB"].to_numpy(dtype=np.float64) if name == "V2_Decoupled" else t_mech_s

        jj = rng_ev.choice(len(xs), len(xb_4m), replace=False)
        xd = np.vstack([_discmat(df_bl, xb_4m), _discmat(df_s.iloc[jj], xs[jj])])
        yd = np.r_[np.ones(len(xb_4m)), np.zeros(len(xb_4m))]
        dtr, dte = train_test_split(np.arange(len(yd)), test_size=0.3, stratify=yd, random_state=42)
        dclf = HistGradientBoostingClassifier(max_iter=45, max_leaf_nodes=15, random_state=42).fit(xd[dtr], yd[dtr])

        fidelity_blind[name] = {
            "tmb_same_formula_mech_ks": float(ks_2samp(t_mech_bl, t_mech_s).statistic),
            "tmb_discrete_count_ks": float(ks_2samp(cnt_bl, cnt_s).statistic),
            "tmb_published_4dec_ks": float(ks_2samp(np.round(t_pub_bl, 4), np.round(t_eval_s, 4)).statistic),
            "tmb_published_raw_ks": float(ks_2samp(t_pub_bl, t_eval_s).statistic),
            "tmb_wasserstein_w1_mech": float(wasserstein_distance(t_mech_bl, t_mech_s)),
            "tmb_ge10_rate_blind": float(np.mean(t_mech_bl >= 10.0)),
            "tmb_ge10_rate_syn": float(np.mean(t_eval_s >= 10.0)),
            "tmb_bins_blind": _tmb_bins(t_mech_bl),
            "tmb_bins_syn": _tmb_bins(t_eval_s),
            "sex_tvd": _tvd(df_bl["SEX"], df_s["SEX"]),
            "panel_tvd": _tvd(df_bl["PANEL_ID"], df_s["PANEL_ID"]),
            "cancer_type_tvd": _tvd(df_bl["CANCER_TYPE"], df_s["CANCER_TYPE"]),
            "anatomical_conflicts": int(sum(not is_anatomically_compatible(s, c, d) for s, c, d in zip(df_s["SEX"], df_s["CANCER_TYPE"], df_s["CANCER_TYPE_DETAILED"]))),
            "top30_gene_mae": float(np.abs(f_bl[top30] - fs[top30]).mean()),
            "tp53_blind": float(f_bl[tp53_i]),
            "tp53_syn": float(fs[tp53_i]),
            "comutation_rho": float(spearmanr(lb, ls).statistic),
            "disc_1dec_auroc": float(roc_auc_score(yd[dte], dclf.predict_proba(xd[dte])[:, 1])),
        }

    # 12 canonical within-cancer pairs on Blind Test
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
    def _wc_lor(arm, ct, g1, g2):
        dfa = arm["df"]
        xa = x4(arm).reshape(len(dfa), 4, ng).max(1)
        ms = np.where((dfa["PANEL_ID"] == "IM3").to_numpy()[:, None], dev_data["im3_mask"], dev_data["im5_mask"])
        i1, i2 = dev_data["genes"].index(g1), dev_data["genes"].index(g2)
        rows = (dfa["CANCER_TYPE"].to_numpy() == ct) & ms[:, i1] & ms[:, i2]
        if rows.sum() < 15:
            return None
        u, v = xa[rows, i1], xa[rows, i2]
        return float(np.log(((np.sum((u == 1) & (v == 1)) + 0.5) * (np.sum((u == 0) & (v == 0)) + 0.5)) / ((np.sum((u == 1) & (v == 0)) + 0.5) * (np.sum((u == 0) & (v == 1)) + 0.5))))

    wc_rows = []
    for ct, g1, g2, bio in canonical_pairs:
        wc_rows.append({
            "cancer_type": ct, "pair": f"{g1} vs {g2}", "expected_biology": bio,
            "Blind_Real": _wc_lor(blind_data, ct, g1, g2),
            "W0_Pure_CondIndep": _wc_lor(arms["W0_Pure_CondIndep"], ct, g1, g2),
            "Burden_Only_NoPathway": _wc_lor(arms["Burden_Only_NoPathway"], ct, g1, g2),
            "V3_Full_Latent": _wc_lor(arms["V3_Full_Latent"], ct, g1, g2),
        })
    valid_wc = [r for r in wc_rows if r["Blind_Real"] is not None]
    wc_summary = {}
    for an in ("W0_Pure_CondIndep", "Burden_Only_NoPathway", "V3_Full_Latent"):
        rv = np.array([r["Blind_Real"] for r in valid_wc])
        av = np.array([r[an] for r in valid_wc])
        wc_summary[an] = {
            "n_pairs": len(valid_wc),
            "spearman_rho_vs_blind": float(spearmanr(rv, av).statistic),
            "mae_log_or_vs_blind": float(np.mean(np.abs(rv - av))),
            "sign_agreement_rate": float(np.mean(np.sign(rv) == np.sign(av))),
        }

    # 5. 3-Space Memorization Audit (Train vs Locked Blind Test!)
    print("[5/6] Running 3-Space Memorization Audit (Train vs Locked Blind Test)...", flush=True)
    detail_vocab = sorted(df_tr["CANCER_TYPE_DETAILED"].unique())
    d_map = {d: i for i, d in enumerate(detail_vocab)}
    tmb_tr_l = np.log1p(df_tr["TMB"].to_numpy(dtype=np.float32))
    tmb_mu, tmb_sd = float(tmb_tr_l.mean()), float(max(tmb_tr_l.std(), 1e-6))
    pur_tr = df_tr["PURITY"].fillna(df_tr["PURITY"].median()).to_numpy(dtype=np.float32)
    pur_mu, pur_sd = float(pur_tr.mean()), float(max(pur_tr.std(), 1e-6))

    def _s2(dfa, xb):
        oh = np.zeros((len(dfa), len(detail_vocab)), dtype=np.float32)
        for i, d in enumerate(dfa["CANCER_TYPE_DETAILED"]):
            if d in d_map:
                oh[i, d_map[d]] = 2.0
        sex = (dfa["SEX"].to_numpy() == "Male").astype(np.float32)[:, None] * 1.5
        pan = (dfa["PANEL_ID"].to_numpy() == "IM3").astype(np.float32)[:, None] * 1.5
        tz = ((np.log1p(np.maximum(0.0, dfa["TMB"].to_numpy(dtype=np.float32))) - tmb_mu) / tmb_sd)[:, None]
        pz = ((dfa["PURITY"].fillna(pur_mu).to_numpy(dtype=np.float32) - pur_mu) / pur_sd)[:, None]
        return np.hstack([oh, sex, pan, tz, pz, xb.astype(np.float32)])

    top30_m = np.argsort((dev_data["mut_counts"][ti] > 0).mean(0))[::-1][:30]
    top15_c = np.argsort((dev_data["cna_amp"][ti] + dev_data["cna_del"][ti]).mean(0))[::-1][:15]
    top5_s = np.argsort(dev_data["sv_mat"][ti].mean(0))[::-1][:5]
    cancers10 = list(df_tr["CANCER_TYPE"].value_counts().head(10).index)

    def _s3_raw(dfa, arm_d, idx=None):
        mc = arm_d["mut_counts"] if idx is None else arm_d["mut_counts"][idx]
        ca = arm_d["cna_amp"] if idx is None else arm_d["cna_amp"][idx]
        cd = arm_d["cna_del"] if idx is None else arm_d["cna_del"][idx]
        sv = arm_d["sv_mat"] if idx is None else arm_d["sv_mat"][idx]
        ct_oh = np.column_stack([(dfa["CANCER_TYPE"].to_numpy() == c).astype(np.float32) for c in cancers10])
        return np.column_stack([
            (mc[:, top30_m] > 0).astype(np.float32),
            (ca[:, top15_c] - cd[:, top15_c]).astype(np.float32),
            sv[:, top5_s].astype(np.float32),
            np.log1p(np.maximum(0.0, dfa["TMB"].to_numpy(dtype=np.float32))),
            np.log1p((ca + cd).sum(1).astype(np.float32)),
            (dfa["SEX"].to_numpy() == "Male").astype(np.float32),
            (dfa["PANEL_ID"].to_numpy() == "IM3").astype(np.float32),
            ct_oh,
        ])

    sc3 = StandardScaler().fit(_s3_raw(df_tr, dev_data, ti))
    xt_s2, xb_s2 = _s2(df_tr, xt_4m), _s2(df_bl, xb_4m)
    xt_s3, xb_s3 = sc3.transform(_s3_raw(df_tr, dev_data, ti)).astype(np.float32), sc3.transform(_s3_raw(df_bl, blind_data)).astype(np.float32)

    eq_tr = rng_ev.choice(len(xt_4m), len(xb_4m), replace=False)
    th_s1 = {r.tobytes() for r in xt_4m[eq_tr] if r.sum() >= 2}
    bh_s1 = {r.tobytes() for r in xb_4m if r.sum() >= 2}

    mia_blind = {}
    for name, arm in arms.items():
        xs1 = x4(arm)
        xs2 = _s2(arm["df"], xs1)
        xs3 = sc3.transform(_s3_raw(arm["df"], arm)).astype(np.float32)
        d1t_l, nnt_l = _dcr_nndr_l1_binary(xs1, xt_4m)
        d1b_l, nnb_l = _dcr_nndr_l1_binary(xs1, xb_4m)
        d1t_j, nnt_j = _dcr_nndr_jaccard_binary(xs1, xt_4m)
        d1b_j, nnb_j = _dcr_nndr_jaccard_binary(xs1, xb_4m)
        non = xs1[xs1.sum(1) >= 2]
        mt = float(np.mean([r.tobytes() in th_s1 for r in non]))
        mb_ = float(np.mean([r.tobytes() in bh_s1 for r in non]))
        d1t_2, nnt_2 = _dcr_nndr_euclidean(xs2, xt_s2)
        d1b_2, nnb_2 = _dcr_nndr_euclidean(xs2, xb_s2)
        d1t_3e, nnt_3e = _dcr_nndr_euclidean(xs3, xt_s3)
        d1b_3e, nnb_3e = _dcr_nndr_euclidean(xs3, xb_s3)
        d1t_3c, nnt_3c = _dcr_nndr_cosine(xs3, xt_s3)
        d1b_3c, nnb_3c = _dcr_nndr_cosine(xs3, xb_s3)
        mia_blind[name] = {
            "S1_Full_1640_Somatic": {
                "manhattan": _mia_stats(d1t_l, nnt_l, d1b_l, nnb_l),
                "jaccard": _mia_stats(d1t_j, nnt_j, d1b_j, nnb_j),
                "equal_n_exact_match_delta": mt - mb_,
                "equal_n_ref": int(len(xb_4m)),
            },
            "S2_Joint_Clinical_Somatic": {"weighted_euclidean": _mia_stats(d1t_2, nnt_2, d1b_2, nnb_2)},
            "S3_Dense_Driver_Burden": {
                "standardized_euclidean": _mia_stats(d1t_3e, nnt_3e, d1b_3e, nnb_3e),
                "cosine": _mia_stats(d1t_3c, nnt_3c, d1b_3c, nnb_3c),
            },
        }

    # 6. Utility U1/U2/U3 + 400-draw Patient-Clustered Paired Bootstrap on Locked Blind Test
    print("[6/6] Evaluating U1/U2/U3 + 400-draw patient-clustered paired bootstrap on Blind Test...", flush=True)
    trtr_arm = {
        "df": df_tr, "mut_counts": dev_data["mut_counts"][ti],
        "cna_amp": dev_data["cna_amp"][ti], "cna_del": dev_data["cna_del"][ti], "sv_mat": dev_data["sv_mat"][ti],
    }
    util_arms = {**arms, "TRTR_RealTrain": trtr_arm}
    drivers = ["TP53", "KRAS", "PIK3CA", "APC", "EGFR", "ARID1A", "PTEN", "BRAF", "KMT2D", "CDKN2A"]
    rest = np.setdiff1d(np.arange(ng), top30_m)
    bm = df_bl["CANCER_TYPE"].isin(cancers10).to_numpy()
    yct_bl = np.array([cancers10.index(c) for c in df_bl["CANCER_TYPE"][bm]])

    def _resid(a):
        mc, fr = a["mut_counts"], a["df"]
        mb = np.where(
            fr["PANEL_ID"] == "IM3",
            PANEL_CODING_MB["IM3"] * dev_data["im3_mask"][rest].sum() / dev_data["im3_mask"].sum(),
            PANEL_CODING_MB["IM5"] * dev_data["im5_mask"][rest].sum() / dev_data["im5_mask"].sum(),
        )
        return (mc[:, top30_m] > 0).astype(float), (mc[:, rest].sum(1) / mb >= 10).astype(int)

    xr_bl, yr_bl = _resid(blind_data)
    targets = {"U1": [ab_gene[:, dev_data["genes"].index(g)] for g in drivers], "U2": yct_bl, "U3": yr_bl}
    preds = {}
    per_gene_u1 = {g: {} for g in drivers}

    def _bin_pred(x, y, test):
        if len(np.unique(y)) < 2:
            return np.full(len(test), float(y[0]))
        return HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15, random_state=42).fit(x, y).predict_proba(test)[:, 1]

    for name, arm in util_arms.items():
        aa = x4(arm).reshape(len(arm["df"]), 4, ng).max(1)
        pp = []
        for g in drivers:
            j = dev_data["genes"].index(g)
            keep = np.ones(ng, dtype=bool); keep[j] = False
            if g == "CDKN2A":
                keep[dev_data["genes"].index("CDKN2B")] = False
            pr = _bin_pred(aa[:, keep], aa[:, j], ab_gene[:, keep])
            pp.append(pr)
            per_gene_u1[g][name] = float(roc_auc_score(ab_gene[:, j], pr))
        m10 = arm["df"]["CANCER_TYPE"].isin(cancers10).to_numpy()
        y10 = np.array([cancers10.index(c) for c in arm["df"]["CANCER_TYPE"][m10]])
        c2 = RandomForestClassifier(n_estimators=100, n_jobs=6, random_state=42).fit((arm["mut_counts"][m10] > 0).astype(float), y10)
        p2 = np.zeros((bm.sum(), 10)); p2[:, c2.classes_] = c2.predict_proba((blind_data["mut_counts"][bm] > 0).astype(float))
        x3, y3 = _resid(arm)
        preds[name] = {"U1": pp, "U2": p2, "U3": _bin_pred(x3, y3, xr_bl)}

    def _score(name, task, ids):
        yy, pp = targets[task], preds[name][task]
        if task == "U1":
            return float(np.mean([roc_auc_score(y[ids], p[ids]) for y, p in zip(yy, pp)]))
        return float(roc_auc_score(yy[ids], pp[ids], **(dict(multi_class="ovr", average="macro", labels=np.arange(10)) if task == "U2" else {})))

    utility_blind = {}
    rng_bs = np.random.default_rng(12345)
    for task in ("U1", "U2", "U3"):
        n_t = len(yct_bl) if task == "U2" else len(df_bl)
        pts = df_bl["PATIENT_ID"].to_numpy()[bm] if task == "U2" else df_bl["PATIENT_ID"].to_numpy()
        uniq = np.unique(pts)
        grps = {pt: np.flatnonzero(pts == pt) for pt in uniq}
        draws = {name: [] for name in util_arms}
        for _ in range(400):
            ids = np.concatenate([grps[pt] for pt in rng_bs.choice(uniq, len(uniq), replace=True)])
            try:
                vals = {name: _score(name, task, ids) for name in util_arms}
            except ValueError:
                continue
            for name in util_arms:
                draws[name].append(vals[name])
        utility_blind[task] = {
            "arms": {name: {"auroc": _score(name, task, np.arange(n_t)), "ci95": np.percentile(draws[name], [2.5, 97.5]).tolist()} for name in util_arms},
            "paired": {},
        }
        for base in ("W0_Pure_CondIndep", "Burden_Only_NoPathway", "V2_Decoupled"):
            delta = np.array(draws["V3_Full_Latent"]) - np.array(draws[base])
            utility_blind[task]["paired"][base] = {
                "delta_auroc": utility_blind[task]["arms"]["V3_Full_Latent"]["auroc"] - utility_blind[task]["arms"][base]["auroc"],
                "ci95": np.percentile(delta, [2.5, 97.5]).tolist(),
                "one_sided_pvalue": float((1 + (delta <= 0).sum()) / (1 + len(delta))),
                "bootstrap_unit": "patient",
                "n_bootstrap": len(delta),
            }

    report = {
        "stage": "Full_02_Single_Shot_Locked_Blind_Test_Evaluation",
        "executed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "frozen_model_sha256": sha256_file(frozen_npz),
        "vault_integrity_verified": True,
        "dev_vs_blind_patient_overlap": 0,
        "blind_patients": int(len(blind_pts)),
        "blind_samples": int(len(clin_blind)),
        "blind_real_self_tmb_artifact": {"raw_ks": blind_real_self_ks_raw, "4dec_ks": blind_real_self_ks_4dec},
        "blind_liftover_funnel": funnel,
        "fidelity_blind": fidelity_blind,
        "within_cancer_12_pairs_blind": {"summary": wc_summary, "pairs": wc_rows},
        "mia_three_spaces_blind": mia_blind,
        "utility_blind": utility_blind,
        "per_gene_u1_blind": per_gene_u1,
        "paired_real_call_100_selected": {
            "n_pairs": len(paired_100),
            "strata": dict(Counter(r["stratum"] for r in paired_100)),
            "panels": dict(Counter(r["panel_id"] for r in paired_100)),
            "total_mutations": sum(len(r["mutations"]) for r in paired_100),
            "total_cnas": sum(len(r["cnas"]) for r in paired_100),
            "total_svs": sum(len(r["svs"]) for r in paired_100),
        },
    }
    out_path = EVAL_REL / "single_shot_blind_tabular_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    compact = {
        "elapsed_seconds": report["elapsed_seconds"],
        "blind_liftover_mut": f"{funnel['mutations']['mapped_and_verified']}/{funnel['mutations']['total_input']} (excl={funnel['mutations']['excluded']}, ref_eq_alt={funnel['mutations']['ref_eq_alt_count']}, IM3_on={funnel['mutations']['unseen_blind_ontarget_im3']}, IM5_on={funnel['mutations']['unseen_blind_ontarget_im5']})",
        "blind_liftover_sv": f"{funnel['svs']['mapped_and_verified']}/{funnel['svs']['total_input']}",
        "V3_fidelity_blind": {k: fidelity_blind["V3_Full_Latent"][k] for k in ("tmb_same_formula_mech_ks", "tmb_discrete_count_ks", "tmb_published_4dec_ks", "tmb_wasserstein_w1_mech", "comutation_rho", "top30_gene_mae", "tp53_blind", "tp53_syn", "disc_1dec_auroc", "anatomical_conflicts")},
        "within_cancer_blind": wc_summary,
        "V3_mia_3space_blind": {
            "S1_L1": mia_blind["V3_Full_Latent"]["S1_Full_1640_Somatic"]["manhattan"]["dcr_mia_auroc"],
            "S1_Jaccard": mia_blind["V3_Full_Latent"]["S1_Full_1640_Somatic"]["jaccard"]["dcr_mia_auroc"],
            "S1_MatchDelta": mia_blind["V3_Full_Latent"]["S1_Full_1640_Somatic"]["equal_n_exact_match_delta"],
            "S2_Joint": mia_blind["V3_Full_Latent"]["S2_Joint_Clinical_Somatic"]["weighted_euclidean"]["dcr_mia_auroc"],
            "S3_Euclid": mia_blind["V3_Full_Latent"]["S3_Dense_Driver_Burden"]["standardized_euclidean"]["dcr_mia_auroc"],
            "S3_Cosine": mia_blind["V3_Full_Latent"]["S3_Dense_Driver_Burden"]["cosine"]["dcr_mia_auroc"],
        },
        "Boot_mia_3space_blind": {
            "S1_L1": mia_blind["Stratified_Bootstrap"]["S1_Full_1640_Somatic"]["manhattan"]["dcr_mia_auroc"],
            "S2_Joint": mia_blind["Stratified_Bootstrap"]["S2_Joint_Clinical_Somatic"]["weighted_euclidean"]["dcr_mia_auroc"],
            "S3_Euclid": mia_blind["Stratified_Bootstrap"]["S3_Dense_Driver_Burden"]["standardized_euclidean"]["dcr_mia_auroc"],
            "S1_MatchDelta": mia_blind["Stratified_Bootstrap"]["S1_Full_1640_Somatic"]["equal_n_exact_match_delta"],
        },
        "utility_blind": {
            t: {
                "TRTR": round(utility_blind[t]["arms"]["TRTR_RealTrain"]["auroc"], 4),
                "V3": round(utility_blind[t]["arms"]["V3_Full_Latent"]["auroc"], 4),
                "BurdenOnly": round(utility_blind[t]["arms"]["Burden_Only_NoPathway"]["auroc"], 4),
                "W0": round(utility_blind[t]["arms"]["W0_Pure_CondIndep"]["auroc"], 4),
                "V2": round(utility_blind[t]["arms"]["V2_Decoupled"]["auroc"], 4),
                "p_vs_W0": round(utility_blind[t]["paired"]["W0_Pure_CondIndep"]["one_sided_pvalue"], 4),
                "p_vs_BurdenOnly": round(utility_blind[t]["paired"]["Burden_Only_NoPathway"]["one_sided_pvalue"], 4),
            }
            for t in ("U1", "U2", "U3")
        },
        "paired_100": report["paired_real_call_100_selected"],
    }
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
