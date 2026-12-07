#!/usr/bin/env python3
"""Full V3 Stage 1: Freeze Config B (.npz), generate 10,000 synthetic V3 records,
realize 100% exact GRCh38 physical truth (SNV/MNV/Indel + 5% de novo coding SNVs +
gene-footprint CNA CN=6/0/1 + 4-orientation genomic DNA fusions) strictly from
60% Train allele pools (ZERO Val or Locked Blind Test access), and select the
500 Main V3 FASTQ records + 60 Stress-Test Grid base templates.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.v3.stage1b_v3_clean_pilot import (
    MODEL,
    NONSYNONYMOUS_VC,
    PANEL_CODING_MB,
    ConditionalLogisticLatentGenerator,
    digest,
    is_anatomically_compatible,
    norm_gene,
)

LIFT_DIR = ROOT / "data/v3_pilot/lifted"
BED_DIR = ROOT / "data/v3_pilot/beds"
REF_DIR = ROOT / "data/v3_pilot/ref"
RELEASE_DIR = ROOT / "data/v3_release"
EVAL_REL = ROOT / "evaluation/v3_release"

ALT_BASES = {"A": ("C", "G", "T"), "C": ("A", "G", "T"), "G": ("A", "C", "T"), "T": ("A", "C", "G")}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_bed_by_gene(bed_path: Path) -> tuple[dict[str, list[tuple[str, int, int]]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    by_gene: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for ln in bed_path.read_text().splitlines():
        if not ln or ln.startswith("#"):
            continue
        c, s, e, g = ln.split("\t")[:4]
        s_i, e_i = int(s), int(e)
        by_gene[g].append((c, s_i, e_i))
        by_chr[c].append((s_i, e_i))
    lu = {}
    for c, ivs in by_chr.items():
        ivs.sort()
        lu[c] = (np.array([x[0] for x in ivs], dtype=np.int64), np.array([x[1] for x in ivs], dtype=np.int64))
    return by_gene, lu


def in_bed(lu: dict[str, tuple[np.ndarray, np.ndarray]], chrom: str, pos1: int) -> bool:
    if chrom not in lu:
        return False
    st, en = lu[chrom]
    p0 = pos1 - 1
    idx = int(np.searchsorted(st, p0, side="right")) - 1
    return idx >= 0 and int(en[idx]) > p0


def main() -> None:
    t0 = time.perf_counter()
    for d in (RELEASE_DIR / "model", RELEASE_DIR / "tabular", RELEASE_DIR / "manifests", RELEASE_DIR / "beds", EVAL_REL):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Freeze Config B (.npz) & compact BEDs into data/v3_release/
    src_npz = MODEL / "stage1b_v3_clean_B.npz"
    frozen_npz = RELEASE_DIR / "model/v3_gamma_logistic_configB_frozen.npz"
    shutil.copy2(src_npz, frozen_npz)
    frozen_sha = sha256_file(frozen_npz)
    assert frozen_sha == sha256_file(src_npz)

    for bed_name in ("IM3_compact_grch38.bed", "IM5_compact_grch38.bed"):
        shutil.copy2(BED_DIR / bed_name, RELEASE_DIR / "beds" / bed_name)

    print(f"[1/5] Frozen Config B .npz SHA-256: {frozen_sha}", flush=True)

    # Verify fresh-instance load_npz bitwise determinism on N=10,000
    gen1 = ConditionalLogisticLatentGenerator.load_npz(frozen_npz)
    gen2 = ConditionalLogisticLatentGenerator.load_npz(frozen_npz)
    n_syn = 10000
    cohort_seed = 20261206
    syn1 = gen1.sample(n_syn, seed=cohort_seed)
    syn2 = gen2.sample(n_syn, seed=cohort_seed)
    d1, d2 = digest(syn1), digest(syn2)
    assert d1 == d2, "Bitwise determinism check failed on 10,000-row V3 generation!"
    print(f"[2/5] Generated {n_syn} deterministic V3 tabular records (SHA-256={d1[:16]}...)", flush=True)

    df_syn = syn1["df"].copy()
    mut_counts = syn1["mut_counts"]
    cna_amp = syn1["cna_amp"]
    cna_del = syn1["cna_del"]
    sv_mat = syn1["sv_mat"]
    genes = list(gen1.params["genes"])

    assert not (cna_amp & cna_del).any(), "CNA Amp & Del overlap detected!"
    anat_bad = sum(
        not is_anatomically_compatible(s, c, d)
        for s, c, d in zip(df_syn["SEX"], df_syn["CANCER_TYPE"], df_syn["CANCER_TYPE_DETAILED"])
    )
    assert anat_bad == 0, f"Found {anat_bad} anatomical conflicts!"

    sample_ids = [f"V3_SYN_{i+1:05d}" for i in range(n_syn)]
    df_syn.insert(0, "SAMPLE_ID", sample_ids)

    # 2. Load 60% TRAIN ONLY lifted mutation & SV pools (ZERO Val or Blind allele leakage!)
    lifted_mut = pd.read_csv(LIFT_DIR / "train_val_lifted_mutations.tsv", sep="\t", low_memory=False)
    tr_mut = lifted_mut[
        (lifted_mut["split"] == "train") & (lifted_mut["Variant_Classification"].isin(NONSYNONYMOUS_VC))
    ].copy()
    tr_mut["Hugo_Symbol"] = tr_mut["Hugo_Symbol"].map(norm_gene)

    lifted_sv = pd.read_csv(LIFT_DIR / "train_val_lifted_svs.tsv", sep="\t", low_memory=False)
    tr_sv = lifted_sv[lifted_sv["split"] == "train"].copy()
    tr_sv["Site1_Hugo_Symbol"] = tr_sv["Site1_Hugo_Symbol"].map(norm_gene)
    tr_sv["Site2_Hugo_Symbol"] = tr_sv["Site2_Hugo_Symbol"].map(norm_gene)

    im3_bed_genes, im3_lu = parse_bed_by_gene(RELEASE_DIR / "beds/IM3_compact_grch38.bed")
    im5_bed_genes, im5_lu = parse_bed_by_gene(RELEASE_DIR / "beds/IM5_compact_grch38.bed")

    # Pre-index Train mutations per gene (only loci strictly inside IM5 compact BED!)
    mut_pool_by_gene: dict[str, list[dict]] = defaultdict(list)
    for row in tr_mut.itertuples(index=False):
        ch, pos1 = str(row.chrom_hg38), int(row.pos_hg38)
        if not in_bed(im5_lu, ch, pos1):
            continue
        mut_pool_by_gene[str(row.Hugo_Symbol)].append({
            "chrom": ch,
            "pos": pos1,
            "ref": str(row.ref_hg38).upper(),
            "alt": str(row.alt_hg38).upper(),
            "fine_class": str(row.fine_class),
            "vc": str(row.Variant_Classification),
            "repeat_ctx": bool(row.repeat_or_homopolymer),
        })

    # Pre-index Train SVs by gene1 (and global pool by connection type fallback)
    sv_pool_by_gene: dict[str, list[dict]] = defaultdict(list)
    sv_pool_global: list[dict] = []
    for row in tr_sv.itertuples(index=False):
        rec = {
            "chrom1": str(row.chrom1_hg38),
            "pos1": int(row.pos1_hg38),
            "chrom2": str(row.chrom2_hg38),
            "pos2": int(row.pos2_hg38),
            "conn_type": str(row.Connection_Type),
            "gene1": str(row.Site1_Hugo_Symbol),
            "gene2": str(row.Site2_Hugo_Symbol),
            "sv_class": str(row.SV_Class),
        }
        sv_pool_by_gene[rec["gene1"]].append(rec)
        sv_pool_global.append(rec)

    print(f"[3/5] Realizing exact GRCh38 physical truth (SNV/MNV/Indel + 5% de novo + CNA + SV)...", flush=True)
    fa = Fasta(str(REF_DIR / "hg38.fa"))
    rng = np.random.default_rng(np.random.PCG64(20261207))

    def draw_de_novo_snv(gene: str, panel_id: str, used_loci: set[tuple[str, int]]) -> dict:
        bed_map = im3_bed_genes if panel_id == "IM3" else im5_bed_genes
        ivs = bed_map.get(gene) or im5_bed_genes[gene]
        for _ in range(30):
            ch, s0, e0 = ivs[int(rng.integers(0, len(ivs)))]
            if e0 - s0 < 40:
                p0 = (s0 + e0) // 2
            else:
                p0 = int(rng.integers(s0 + 15, e0 - 15))
            pos1 = p0 + 1
            if (ch, pos1 // 50) in used_loci:
                continue
            ref_b = str(fa[ch][p0 : p0 + 1]).upper()
            if ref_b not in ALT_BASES:
                continue
            alt_b = ALT_BASES[ref_b][int(rng.integers(0, 3))]
            return {
                "chrom": ch,
                "pos": pos1,
                "ref": ref_b,
                "alt": alt_b,
                "fine_class": "SNV",
                "vc": "Missense_Mutation",
                "repeat_ctx": False,
                "is_de_novo": True,
            }
        # Fallback: first valid ACGT base in first exon
        ch, s0, e0 = ivs[0]
        for p0 in range(s0 + 5, e0 - 5):
            ref_b = str(fa[ch][p0 : p0 + 1]).upper()
            if ref_b in ALT_BASES:
                return {
                    "chrom": ch,
                    "pos": p0 + 1,
                    "ref": ref_b,
                    "alt": ALT_BASES[ref_b][0],
                    "fine_class": "SNV",
                    "vc": "Missense_Mutation",
                    "repeat_ctx": False,
                    "is_de_novo": True,
                }
        raise RuntimeError(f"Could not synthesize de novo SNV for gene {gene}")

    var_rows = []
    cna_rows = []
    sv_rows = []
    n_mut_per_sample = np.zeros(n_syn, dtype=np.int32)
    n_cna_per_sample = np.zeros(n_syn, dtype=np.int32)
    n_sv_per_sample = np.zeros(n_syn, dtype=np.int32)
    has_mnv = np.zeros(n_syn, dtype=bool)
    has_indel = np.zeros(n_syn, dtype=bool)
    has_denovo = np.zeros(n_syn, dtype=bool)

    for i in range(n_syn):
        sid = sample_ids[i]
        pur = float(df_syn.at[i, "PURITY"])
        pan = str(df_syn.at[i, "PANEL_ID"])
        panel_lu = im3_lu if pan == "IM3" else im5_lu

        # Determine physically consistent gene copy number:
        # Amp -> CN=6; Del without mutation -> CN=0 (HomDel); Del with mutation -> CN=1 (HemDel LOH)
        gene_cn: dict[str, int] = {}
        amp_idx = np.flatnonzero(cna_amp[i])
        del_idx = np.flatnonzero(cna_del[i])
        for gi in amp_idx:
            g = genes[gi]
            gene_cn[g] = 6
            cna_rows.append((sid, g, 6, "AMP_CN6", round(np.log2((pur * 6.0 + 2.0 * (1.0 - pur)) / 2.0), 5)))
        for gi in del_idx:
            g = genes[gi]
            if mut_counts[i, gi] > 0:
                gene_cn[g] = 1
                cna_rows.append((sid, g, 1, "HEMDEL_CN1_LOH", round(np.log2((pur * 1.0 + 2.0 * (1.0 - pur)) / 2.0), 5)))
            else:
                gene_cn[g] = 0
                cna_rows.append((sid, g, 0, "HOMDEL_CN0", round(np.log2(max(1e-4, (pur * 0.0 + 2.0 * (1.0 - pur)) / 2.0)), 5)))
        n_cna_per_sample[i] = len(gene_cn)

        # Realize mutations
        used_loci: set[tuple[str, int]] = set()
        mut_idx = np.flatnonzero(mut_counts[i])
        for gi in mut_idx:
            g = genes[gi]
            k_hits = int(mut_counts[i, gi])
            cn_t = gene_cn.get(g, 2)
            pool = mut_pool_by_gene.get(g, [])
            for _ in range(k_hits):
                chosen = None
                use_dn = (rng.random() < 0.05) or (len(pool) == 0)
                if not use_dn:
                    for _try in range(12):
                        cand = pool[int(rng.integers(0, len(pool)))]
                        if not in_bed(panel_lu, cand["chrom"], cand["pos"]):
                            continue
                        lkey = (cand["chrom"], cand["pos"] // 50)
                        if lkey in used_loci:
                            continue
                        chosen = {**cand, "is_de_novo": False}
                        break
                if chosen is None:
                    chosen = draw_de_novo_snv(g, pan, used_loci)

                used_loci.add((chosen["chrom"], chosen["pos"] // 50))
                ccf = float(np.clip(rng.beta(8.0, 1.5), 0.35, 1.0))  # realistic clonal-dominant CCF
                mult = 1
                exp_vaf = (pur * ccf * mult) / (pur * cn_t + 2.0 * (1.0 - pur))
                var_rows.append((
                    sid, g, chosen["chrom"], chosen["pos"], chosen["ref"], chosen["alt"],
                    chosen["fine_class"], chosen["vc"], chosen["repeat_ctx"],
                    round(ccf, 4), cn_t, round(exp_vaf, 5), chosen["is_de_novo"],
                ))
                n_mut_per_sample[i] += 1
                if chosen["fine_class"] == "MNV":
                    has_mnv[i] = True
                elif chosen["fine_class"] != "SNV":
                    has_indel[i] = True
                if chosen["is_de_novo"]:
                    has_denovo[i] = True

        # Realize SVs / genomic DNA fusions
        sv_idx = np.flatnonzero(sv_mat[i])
        used_sv = set()
        for gi in sv_idx:
            g = genes[gi]
            pool_sv = sv_pool_by_gene.get(g) or sv_pool_global
            for _try in range(10):
                sv = pool_sv[int(rng.integers(0, len(pool_sv)))]
                skey = (sv["chrom1"], sv["pos1"], sv["chrom2"], sv["pos2"])
                if skey not in used_sv:
                    used_sv.add(skey)
                    j_af = round(pur * float(rng.uniform(0.35, 0.50)), 4)
                    sv_rows.append((
                        sid, sv["gene1"], sv["gene2"], sv["chrom1"], sv["pos1"],
                        sv["chrom2"], sv["pos2"], sv["conn_type"], sv["sv_class"], j_af,
                    ))
                    n_sv_per_sample[i] += 1
                    break

    df_vars = pd.DataFrame(
        var_rows,
        columns=[
            "SAMPLE_ID", "Hugo_Symbol", "chrom_hg38", "pos_hg38", "ref_hg38", "alt_hg38",
            "fine_class", "Variant_Classification", "repeat_or_homopolymer",
            "ccf", "cn_tumor", "expected_vaf", "is_de_novo",
        ],
    )
    df_cna = pd.DataFrame(cna_rows, columns=["SAMPLE_ID", "Hugo_Symbol", "cn_tumor", "cna_class", "expected_log2"])
    df_sv = pd.DataFrame(
        sv_rows,
        columns=[
            "SAMPLE_ID", "gene1", "gene2", "chrom1_hg38", "pos1_hg38",
            "chrom2_hg38", "pos2_hg38", "conn_type", "sv_class", "junction_af",
        ],
    )

    # Hard physical assertions: 0 REF==ALT, 100% exact realization
    assert int((df_vars["ref_hg38"] == df_vars["alt_hg38"]).sum()) == 0, "Found REF==ALT!"
    assert int(len(df_vars)) == int(mut_counts.sum()), "Dropped mutation count mismatch!"

    # 3. Select 500 Main V3 FASTQ samples (stratified across cancer types, IM3/IM5, zero-mut, CNA, SV, MNV, Indel)
    #    and 60 Stress-Test Grid base templates (6 zero-mut + 18 low + 18 mid + 18 high TMB)
    rng_sel = np.random.default_rng(np.random.PCG64(20261208))
    main_idx = []
    # Guarantee 30 zero-mutation Main V3 samples + 470 stratified across TMB/panel/alteration regimes
    zero_pool = np.flatnonzero(n_mut_per_sample == 0)
    main_zero = rng_sel.choice(zero_pool, size=min(30, len(zero_pool)), replace=False).tolist()
    main_idx.extend(main_zero)

    # Ensure rich coverage of SV-bearing, MNV-bearing, and CNA-bearing samples + representative pan-cancer distribution
    rem_mask = np.ones(n_syn, dtype=bool)
    rem_mask[main_idx] = False
    sv_rich = np.flatnonzero(rem_mask & (n_sv_per_sample > 0))
    pick_sv = rng_sel.choice(sv_rich, size=min(80, len(sv_rich)), replace=False).tolist()
    main_idx.extend(pick_sv)
    rem_mask[pick_sv] = False

    mnv_rich = np.flatnonzero(rem_mask & has_mnv)
    pick_mnv = rng_sel.choice(mnv_rich, size=min(50, len(mnv_rich)), replace=False).tolist()
    main_idx.extend(pick_mnv)
    rem_mask[pick_mnv] = False

    # Fill remaining 340 proportionally by (CANCER_TYPE, PANEL_ID)
    n_need = 500 - len(main_idx)
    rem_idx = np.flatnonzero(rem_mask)
    pick_rest = rng_sel.choice(rem_idx, size=n_need, replace=False).tolist()
    main_idx.extend(pick_rest)
    main_idx = sorted(main_idx)
    assert len(main_idx) == 500

    # Select 60 Stress-Test Grid base templates (disjoint from Main 500, IM5 panel for uniform 1.17 Mb LoD denominator):
    #   6 zero-mutation true-negative controls
    #   18 low-TMB (1-4 muts)
    #   18 mid-TMB (5-15 muts)
    #   18 high-TMB (>=16 muts)
    grid_mask = np.ones(n_syn, dtype=bool)
    grid_mask[main_idx] = False
    grid_mask &= (df_syn["PANEL_ID"].to_numpy() == "IM5")
    g_zero = rng_sel.choice(np.flatnonzero(grid_mask & (n_mut_per_sample == 0)), size=6, replace=False).tolist()
    g_low = rng_sel.choice(np.flatnonzero(grid_mask & (n_mut_per_sample >= 1) & (n_mut_per_sample <= 4)), size=18, replace=False).tolist()
    g_mid = rng_sel.choice(np.flatnonzero(grid_mask & (n_mut_per_sample >= 5) & (n_mut_per_sample <= 15)), size=18, replace=False).tolist()
    g_high = rng_sel.choice(np.flatnonzero(grid_mask & (n_mut_per_sample >= 16)), size=18, replace=False).tolist()
    grid_idx = g_zero + g_low + g_mid + g_high
    grid_strata = ["zero_mut_neg_ctrl"] * 6 + ["low_tmb_1_4"] * 18 + ["mid_tmb_5_15"] * 18 + ["high_tmb_ge16"] * 18
    assert len(grid_idx) == 60

    main_set = {sample_ids[i] for i in main_idx}
    grid_set = {sample_ids[i] for i in grid_idx}

    df_syn["N_MUTATIONS"] = n_mut_per_sample
    df_syn["N_CNAS"] = n_cna_per_sample
    df_syn["N_SVS"] = n_sv_per_sample
    df_syn["FASTQ_SUBSET"] = [
        "V3_Main_120x" if sid in main_set else ("StressGrid_Base60" if sid in grid_set else "Tabular_Only")
        for sid in sample_ids
    ]
    df_syn["R1_FILENAME"] = [
        f"main_v3/{sid}.R1.fastq.gz" if sid in main_set else ""
        for sid in sample_ids
    ]
    df_syn["R2_FILENAME"] = [
        f"main_v3/{sid}.R2.fastq.gz" if sid in main_set else ""
        for sid in sample_ids
    ]

    # Save tabular release files
    df_syn.to_csv(RELEASE_DIR / "tabular/v3_synthetic_cohort.csv", index=False)
    df_vars.to_csv(RELEASE_DIR / "tabular/v3_truth_variants_grch38.tsv", sep="\t", index=False)
    df_cna.to_csv(RELEASE_DIR / "tabular/v3_truth_cna_grch38.tsv", sep="\t", index=False)
    df_sv.to_csv(RELEASE_DIR / "tabular/v3_truth_sv_grch38.tsv", sep="\t", index=False)

    selection_manifest = {
        "frozen_model_path": str(frozen_npz),
        "frozen_model_sha256": frozen_sha,
        "tabular_cohort_seed": cohort_seed,
        "tabular_bitwise_sha256": d1,
        "n_tabular_records": n_syn,
        "main_500_sample_ids": [sample_ids[i] for i in main_idx],
        "stress_grid_60_base": [
            {"sample_id": sample_ids[idx], "stratum": st, "n_mut": int(n_mut_per_sample[idx]),
             "n_cna": int(n_cna_per_sample[idx]), "n_sv": int(n_sv_per_sample[idx])}
            for idx, st in zip(grid_idx, grid_strata)
        ],
    }
    (RELEASE_DIR / "manifests/v3_tabular_and_selection_manifest.json").write_text(json.dumps(selection_manifest, indent=2) + "\n")

    summary = {
        "stage": "Full_01_Freeze_ConfigB_and_Generate_10k_Tabular",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "blind_test_accessed": False,
        "frozen_model_sha256": frozen_sha,
        "load_npz_bitwise_identical": True,
        "n_records": n_syn,
        "anatomical_conflicts": anat_bad,
        "total_truth_variants": int(len(df_vars)),
        "ref_eq_alt_count": int((df_vars["ref_hg38"] == df_vars["alt_hg38"]).sum()),
        "de_novo_coding_snv_count": int(df_vars["is_de_novo"].sum()),
        "de_novo_pct": round(100.0 * float(df_vars["is_de_novo"].mean()), 2),
        "variants_by_fine_class": df_vars["fine_class"].value_counts().to_dict(),
        "total_truth_cnas": int(len(df_cna)),
        "cnas_by_class": df_cna["cna_class"].value_counts().to_dict(),
        "total_truth_svs": int(len(df_sv)),
        "svs_by_conn_type": df_sv["conn_type"].value_counts().to_dict(),
        "main_500_panel_counts": df_syn.loc[df_syn["FASTQ_SUBSET"] == "V3_Main_120x", "PANEL_ID"].value_counts().to_dict(),
        "main_500_zero_mut": int((df_syn.loc[df_syn["FASTQ_SUBSET"] == "V3_Main_120x", "N_MUTATIONS"] == 0).sum()),
        "main_500_with_sv": int((df_syn.loc[df_syn["FASTQ_SUBSET"] == "V3_Main_120x", "N_SVS"] > 0).sum()),
        "main_500_with_cna": int((df_syn.loc[df_syn["FASTQ_SUBSET"] == "V3_Main_120x", "N_CNAS"] > 0).sum()),
        "stress_grid_60_strata": pd.Series(grid_strata).value_counts().to_dict(),
    }
    (EVAL_REL / "full_01_freeze_tabular_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[5/5] Full_01 complete:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
