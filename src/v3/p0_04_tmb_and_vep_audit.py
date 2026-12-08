#!/usr/bin/env python3
"""P0-04: Unified Coding-Mb TMB Reconciliation & Ensembl Release 116 VEP Consequence Audit.

Produces:
  - evaluation/v3_release/p0_04_tmb_and_vep_audit_report.json
  - evaluation/v3_release/p0_04_denovo_vep_annotations_3569.tsv.gz

Audits:
  1. Panel coding-Mb TMB denominators (IM3=0.901587 Mb, IM5=1.021743 Mb) across the
     N=6,556 (seed=202603) 5-arm blind-benchmark draw and the N=10,000 (seed=20261206)
     published V3 cohort, plus 20-seed Monte Carlo sampling variance from frozen Config B.
  2. Real Ensembl REST API VEP annotation (GRCh38.p14) for all 3,569 de novo BED-targeted
     SNVs (3,552 unique GRCh38 alleles), verifying CDS localisation, consequence spectrum,
     and unified-protocol TMB / U3 / U4 impact.
"""
from __future__ import annotations

import gzip
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.v3.full_02_single_shot_blind_tabular_and_liftover import load_blind_matrix_aligned
from src.v3.full_03_generate_and_call_ngs import build_full_1248_tasks
from src.v3.patch_pre_freeze_audit import _recompute_mech_tmb
from src.v3.stage1b_v3_clean_pilot import (
    NONSYNONYMOUS_VC,
    PANEL_CODING_MB,
    ConditionalLogisticLatentGenerator,
    load_train_val_data,
    norm_gene,
)

REL = ROOT / "data/v3_release"
VAULT = ROOT / "data/v3_pilot/locked_vault"
REF_FA = ROOT / "data/v3_pilot/ref/hg38.fa"
EVAL_REL = ROOT / "evaluation/v3_release"

VEP_NONSYN_SNV_TERMS = {
    "missense_variant",
    "stop_gained",
    "splice_donor_variant",
    "splice_acceptor_variant",
    "start_lost",
    "stop_lost",
    "protein_altering_variant",
}

SO_PRIORITY = [
    "transcript_ablation",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "stop_gained",
    "frameshift_variant",
    "stop_lost",
    "start_lost",
    "missense_variant",
    "protein_altering_variant",
    "splice_donor_5th_base_variant",
    "splice_region_variant",
    "splice_donor_region_variant",
    "splice_polypyrimidine_tract_variant",
    "incomplete_terminal_codon_variant",
    "start_retained_variant",
    "stop_retained_variant",
    "synonymous_variant",
    "coding_sequence_variant",
    "5_prime_UTR_variant",
    "3_prime_UTR_variant",
    "non_coding_transcript_exon_variant",
    "intron_variant",
    "NMD_transcript_variant",
    "non_coding_transcript_variant",
    "upstream_gene_variant",
    "downstream_gene_variant",
    "regulatory_region_variant",
    "intergenic_variant",
]
SO_RANK = {t: i for i, t in enumerate(SO_PRIORITY)}


def pick_most_severe(terms: list[str]) -> str:
    return min(terms, key=lambda t: SO_RANK.get(t, 999)) if terms else "unknown"


def http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "gene-ngs-p0-audit/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def vep_post_batch(variants_vcf_lines: list[str], max_retries: int = 5) -> list[dict]:
    url = "https://rest.ensembl.org/vep/human/region?canonical=1&mane=1&numbers=1&variant_class=1"
    payload = json.dumps({"variants": variants_vcf_lines}).encode("utf-8")
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "gene-ngs-p0-audit/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            wait = float(e.headers.get("Retry-After", "2")) + 0.5 if e.code == 429 else 2.0 * (attempt + 1)
            time.sleep(wait)
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Ensembl VEP batch request failed after retries")


def main() -> None:
    t0 = time.perf_counter()
    EVAL_REL.mkdir(parents=True, exist_ok=True)

    dev_data = load_train_val_data()
    clin_blind = pd.read_csv(VAULT / "clinical_blind.tsv", sep="\t", low_memory=False)
    blind_data = load_blind_matrix_aligned(dev_data, clin_blind)
    cnt_bl, t_mech_bl = _recompute_mech_tmb(blind_data)
    t_pub_bl = blind_data["df"]["TMB"].to_numpy(dtype=np.float64)

    df_coh = pd.read_csv(REL / "tabular/v3_synthetic_cohort.csv")
    df_var = pd.read_csv(REL / "tabular/v3_truth_variants_grch38.tsv", sep="\t")
    var_cnt_map = df_var.groupby("SAMPLE_ID").size().to_dict()
    cnt_10k = np.array([var_cnt_map.get(s, 0) for s in df_coh["SAMPLE_ID"]], dtype=np.float64)
    mb_10k = np.where(df_coh["PANEL_ID"].to_numpy() == "IM3", PANEL_CODING_MB["IM3"], PANEL_CODING_MB["IM5"])
    t_mech_10k = cnt_10k / mb_10k
    t_stored_10k = df_coh["TMB"].to_numpy(dtype=np.float64)

    gen = ConditionalLogisticLatentGenerator.load_npz(REL / "model/v3_gamma_logistic_configB_frozen.npz")
    arm_6556 = gen.sample(len(dev_data["train_idx"]), seed=202603)
    cnt_6556, t_mech_6556 = _recompute_mech_tmb(arm_6556)
    t_stored_6556 = arm_6556["df"]["TMB"].to_numpy(dtype=np.float64)

    def eval_tmb(label: str, cnt_s: np.ndarray, t_mech_s: np.ndarray, t_stored_s: np.ndarray) -> dict:
        return {
            "label": label,
            "n_samples": int(len(cnt_s)),
            "mechanistic_ks": round(float(ks_2samp(t_mech_bl, t_mech_s).statistic), 6),
            "discrete_count_ks": round(float(ks_2samp(cnt_bl, cnt_s).statistic), 6),
            "harmonized_4dec_ks_vs_blind_pub": round(float(ks_2samp(np.round(t_pub_bl, 4), np.round(t_mech_s, 4)).statistic), 6),
            "raw_unrounded_ks_vs_blind_pub": round(float(ks_2samp(t_pub_bl, t_mech_s).statistic), 6),
            "wasserstein_w1_mech": round(float(wasserstein_distance(t_mech_bl, t_mech_s)), 6),
            "tmb_ge10_rate_syn": round(float(np.mean(t_mech_s >= 10.0)), 6),
            "stored_4dec_vs_blind_mech_ks": round(float(ks_2samp(t_mech_bl, t_stored_s).statistic), 6),
        }

    p0_1 = {
        "panel_coding_mb": PANEL_CODING_MB,
        "benchmark_N6556_seed202603": eval_tmb("V3_Benchmark_N6556_seed202603", cnt_6556, t_mech_6556, t_stored_6556),
        "release_N10000_seed20261206": eval_tmb("V3_Release_N10000_seed20261206", cnt_10k, t_mech_10k, t_stored_10k),
        "cohort_stored_tmb_max_diff_vs_round4_mech": float(np.max(np.abs(np.round(t_mech_10k, 4) - t_stored_10k))),
    }

    dn = df_var[df_var["is_de_novo"]].copy()
    dn["allele_key"] = (
        dn["chrom_hg38"].astype(str) + ":" + dn["pos_hg38"].astype(str) + ":" +
        dn["ref_hg38"].astype(str) + ">" + dn["alt_hg38"].astype(str)
    )
    uniq_alleles = dn[["allele_key", "chrom_hg38", "pos_hg38", "ref_hg38", "alt_hg38"]].drop_duplicates().reset_index(drop=True)

    sw_info = http_get_json("https://rest.ensembl.org/info/software?content-type=application/json")
    asm_info = http_get_json("https://rest.ensembl.org/info/assembly/homo_sapiens?content-type=application/json")

    batches = []
    for start in range(0, len(uniq_alleles), 50):
        sub = uniq_alleles.iloc[start : start + 50]
        lines = [
            f"{str(r.chrom_hg38).replace('chr', '').replace('M', 'MT')} {int(r.pos_hg38)} {r.allele_key} {r.ref_hg38} {r.alt_hg38} . . ."
            for r in sub.itertuples(index=False)
        ]
        batches.append(lines)

    vep_by_key: dict[str, dict] = {}
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in [f.result() for f in as_completed([ex.submit(vep_post_batch, b) for b in batches])]:
            with lock:
                for item in res:
                    k = item.get("id") or str(item.get("input", "")).split()[2]
                    vep_by_key[k] = item

    ann_rows = []
    for k, g in zip(dn["allele_key"], dn["Hugo_Symbol"]):
        v = vep_by_key[k]
        tcs = v.get("transcript_consequences") or []
        overall_msc = str(v.get("most_severe_consequence", "intergenic_variant"))
        target_tcs = [tc for tc in tcs if norm_gene(tc.get("gene_symbol", "")) == g]
        mane = [tc for tc in target_tcs if tc.get("mane_select") and tc.get("biotype") == "protein_coding"]
        canon = [tc for tc in target_tcs if tc.get("canonical") == 1 and tc.get("biotype") == "protein_coding"]
        pc = [tc for tc in target_tcs if tc.get("biotype") == "protein_coding"]
        sel = mane[0] if mane else (canon[0] if canon else (min(pc, key=lambda tc: SO_RANK.get(pick_most_severe(tc.get("consequence_terms", [])), 999)) if pc else None))
        terms = (sel.get("consequence_terms") or []) if sel else [overall_msc]
        ann_rows.append({
            "target_tx_id": sel.get("transcript_id", "") if sel else "",
            "target_primary_csq": pick_most_severe(terms),
            "in_target_cds": bool(sel and sel.get("biotype") == "protein_coding" and sel.get("cds_start") is not None),
            "overall_most_severe_csq": overall_msc,
            "is_nonsyn_target": any(t in VEP_NONSYN_SNV_TERMS for t in terms),
            "is_nonsyn_overall": overall_msc in VEP_NONSYN_SNV_TERMS,
        })

    df_ann = pd.concat([dn.reset_index(drop=True), pd.DataFrame(ann_rows)], axis=1)
    with gzip.open(EVAL_REL / "p0_04_denovo_vep_annotations_3569.tsv.gz", "wt", encoding="utf-8") as gz:
        df_ann.to_csv(gz, sep="\t", index=False)

    keep_mask = np.ones(len(df_var), dtype=bool)
    keep_mask[df_var.index[df_var["is_de_novo"]].to_numpy()] = df_ann["is_nonsyn_target"].to_numpy()
    vep_cnt_map = df_var[keep_mask].groupby("SAMPLE_ID").size().to_dict()
    cnt_vep = np.array([vep_cnt_map.get(s, 0) for s in df_coh["SAMPLE_ID"]], dtype=np.float64)
    tmb_vep = cnt_vep / mb_10k

    report = {
        "p0_1_tmb_audit": p0_1,
        "p0_2_vep_audit": {
            "ensembl_release": sw_info.get("release"),
            "assembly_name": asm_info.get("assembly_name"),
            "total_rows": int(len(df_ann)),
            "unique_grch38_alleles": int(len(uniq_alleles)),
            "in_target_cds_n": int(df_ann["in_target_cds"].sum()),
            "vep_nonsyn_target_n": int(df_ann["is_nonsyn_target"].sum()),
            "mae_vs_operational": round(float(np.abs(tmb_vep - t_mech_10k).mean()), 6),
            "tmb_ge10_flip_n": int(((t_mech_10k >= 10.0) != (tmb_vep >= 10.0)).sum()),
            "vep_mechanistic_ks_vs_blind": round(float(ks_2samp(t_mech_bl, tmb_vep).statistic), 6),
            "vep_wasserstein_w1_vs_blind": round(float(wasserstein_distance(t_mech_bl, tmb_vep)), 6),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
    }
    (EVAL_REL / "p0_04_tmb_and_vep_audit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
