#!/usr/bin/env python3
"""Wave 1C Post-608 MC4 Analyzer + Independent PoN Validation (10 Fresh Normals)
+ Biological Male vs Female Sex-Ploidy Mini-Control (20 Samples).

Outputs:
  - evaluation/nargab_rev2/mc4_cnvkit_7arm_report.json
  - evaluation/nargab_rev2/mc4_cnvkit_7arm_table.tsv
  - Full 4x4 confusion matrices (Diploid, AMP_CN6, HOMDEL_CN0, HEMDEL_CN1_LOH)
  - Both oracle-purity adaptive thresholds AND non-oracle fixed-threshold sensitivity
  - 10 independent held-out diploid normal controls (NEVER used to build PoN)
  - 20 biological male (1n non-PAR chrX, 1n non-PAR chrY, 2n PAR1 CRLF2) vs female controls
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab.common import BIO_BIN, BIO_ENV, PON_DIP_DIR, REF_DIR, RELEASE_DIR
from src.nargab_rev2.fast_align import fast_align_chunk_multiplexed
from src.v3.stage1c_pilot_reads_and_callers import simulate_sample_task

REV2_WORK = ROOT / "data/nargab_rev2_work"
REV2_EVAL = ROOT / "evaluation/nargab_rev2"
CKPT_MC4 = REV2_WORK / "ckpt_mc4_cnv7"
PON_REV2_DIR = REV2_WORK / "mc4_pon_refs"
ADDON_WORK = Path("/dev/shm/nargab_mc4_addons")
REF_FA = REF_DIR / "hg38.fa"

ARMS = ["b0", "b1a", "b1b", "b1c", "b1d_withY", "b1d_noY", "b2a", "b2b"]


def oracle_thresholds(p: float) -> tuple[float, float, float]:
    t_amp = max(0.25, 0.5 * math.log2(max(1e-4, (6.0 * p + 2.0 * (1.0 - p)) / 2.0)))
    t_hom = min(-0.20, 0.5 * math.log2(max(1e-4, (2.0 * (1.0 - p)) / 2.0)))
    t_hem = min(-0.12, 0.5 * math.log2(max(1e-4, (p + 2.0 * (1.0 - p)) / 2.0)))
    return t_amp, t_hom, t_hem


def classify_gene_call(l2: float | None, t_amp: float, t_hom: float, t_hem: float) -> str:
    if l2 is None or math.isnan(l2):
        return "Diploid"
    if l2 >= t_amp:
        return "AMP_CN6"
    if l2 <= t_hom:
        return "HOMDEL_CN0"
    if l2 <= t_hem:
        return "HEMDEL_CN1_LOH"
    return "Diploid"


def evaluate_cohort_arms(records: list[dict], threshold_mode: str = "oracle_adaptive") -> dict[str, Any]:
    out = {}
    classes = ["Diploid", "AMP_CN6", "HOMDEL_CN0", "HEMDEL_CN1_LOH"]
    for arm in ARMS:
        cm = {t: {p: 0 for p in classes} for t in classes}
        stats = {
            "AMP_CN6": {"tp": 0, "n": 0, "fp_dip": 0, "fp_dip_chrX": 0, "fp_dip_auto": 0, "tp_chrX": 0, "n_chrX": 0, "tp_lt3": 0, "n_lt3": 0, "tp_ge3": 0, "n_ge3": 0, "tp_plt": 0, "n_plt": 0, "tp_pge": 0, "n_pge": 0},
            "HOMDEL_CN0": {"tp": 0, "n": 0, "fp_dip": 0, "fp_dip_chrX": 0, "fp_dip_auto": 0, "tp_chrX": 0, "n_chrX": 0, "tp_lt3": 0, "n_lt3": 0, "tp_ge3": 0, "n_ge3": 0, "tp_plt": 0, "n_plt": 0, "tp_pge": 0, "n_pge": 0},
            "HEMDEL_CN1_LOH": {"tp": 0, "n": 0, "fp_dip": 0, "fp_dip_chrX": 0, "fp_dip_auto": 0},
            "CRLF2_dip_amp_fp": 0,
            "CRLF2_dip_n": 0,
        }
        auto_dip_l2 = []
        for rec in records:
            p = float(rec["purity"])
            if threshold_mode == "oracle_adaptive":
                t_amp, t_hom, t_hem = oracle_thresholds(p)
            else:
                # Non-oracle fixed clinical threshold sensitivity
                t_amp, t_hom, t_hem = 0.25, -0.35, -0.20

            truth_map = {c["gene"]: c["cna_class"] for c in rec.get("cna_truth", [])}
            for g, ginfo in rec["genes"].items():
                l2 = ginfo.get(arm)
                ch = ginfo.get("chrom", "")
                is_x = (ch == "chrX")
                nex = int(ginfo.get("n_bed_exons", 0))
                t_cls = truth_map.get(g, "Diploid")
                p_cls = classify_gene_call(l2, t_amp, t_hom, t_hem)
                cm[t_cls][p_cls] += 1

                if t_cls == "Diploid":
                    if not is_x and l2 is not None:
                        auto_dip_l2.append(l2)
                    if g == "CRLF2":
                        stats["CRLF2_dip_n"] += 1
                        if p_cls == "AMP_CN6":
                            stats["CRLF2_dip_amp_fp"] += 1
                    if p_cls in ("AMP_CN6", "HOMDEL_CN0", "HEMDEL_CN1_LOH"):
                        stats[p_cls]["fp_dip"] += 1
                        if is_x:
                            stats[p_cls]["fp_dip_chrX"] += 1
                        else:
                            stats[p_cls]["fp_dip_auto"] += 1
                elif t_cls in ("AMP_CN6", "HOMDEL_CN0"):
                    # Note: for HOMDEL_CN0 vs HEMDEL, calling <= t_hom counts as HOMDEL TP; calling >= t_amp is AMP TP
                    hit = (p_cls == t_cls)
                    st = stats[t_cls]
                    st["n"] += 1
                    st["tp"] += int(hit)
                    if is_x:
                        st["n_chrX"] += 1
                        st["tp_chrX"] += int(hit)
                    if nex < 3:
                        st["n_lt3"] += 1
                        st["tp_lt3"] += int(hit)
                    else:
                        st["n_ge3"] += 1
                        st["tp_ge3"] += int(hit)
                    if p < 0.25:
                        st["n_plt"] += 1
                        st["tp_plt"] += int(hit)
                    else:
                        st["n_pge"] += 1
                        st["tp_pge"] += int(hit)
                elif t_cls == "HEMDEL_CN1_LOH":
                    # Depth-only CN=1: count log2 <= t_hem (either HEMDEL or deeper HOMDEL)
                    hit = (l2 is not None and l2 <= t_hem)
                    stats[t_cls]["n"] += 1
                    stats[t_cls]["tp"] += int(hit)

        def _rate(a: int, b: int) -> float | None:
            return round(a / b, 5) if b > 0 else None

        arm_out = {
            "confusion_matrix_4x4": cm,
            "autosomal_diploid_median_log2": round(float(np.median(auto_dip_l2)), 5) if auto_dip_l2 else None,
            "autosomal_diploid_sd_log2": round(float(np.std(auto_dip_l2)), 5) if auto_dip_l2 else None,
            "CRLF2_diploid_amp_fp": stats["CRLF2_dip_amp_fp"],
            "CRLF2_diploid_n": stats["CRLF2_dip_n"],
            "CRLF2_diploid_amp_fp_rate": _rate(stats["CRLF2_dip_amp_fp"], stats["CRLF2_dip_n"]),
        }
        for cls in ("AMP_CN6", "HOMDEL_CN0", "HEMDEL_CN1_LOH"):
            st = stats[cls]
            tp, n, fp = st["tp"], st["n"], st["fp_dip"]
            arm_out[cls] = {
                **st,
                "recall": _rate(tp, n),
                "ppv_vs_diploid_fp": _rate(tp, tp + fp),
                "chrX_recall": _rate(st.get("tp_chrX", 0), st.get("n_chrX", 0)) if "n_chrX" in st else None,
                "lt3_exon_recall": _rate(st.get("tp_lt3", 0), st.get("n_lt3", 0)) if "n_lt3" in st else None,
                "ge3_exon_recall": _rate(st.get("tp_ge3", 0), st.get("n_ge3", 0)) if "n_ge3" in st else None,
                "purity_lt25_recall": _rate(st.get("tp_plt", 0), st.get("n_plt", 0)) if "n_plt" in st else None,
                "purity_ge25_recall": _rate(st.get("tp_pge", 0), st.get("n_pge", 0)) if "n_pge" in st else None,
            }
        out[arm] = arm_out
    return out


def run_independent_pon_and_sex_minicontrol() -> tuple[dict[str, Any], dict[str, Any]]:
    """(1) 10 independent held-out diploid normal controls (MC2_NegCtrl_001..010) evaluated on all 7 arms.
    (2) 20 biological Male (1n non-PAR chrX, 1n non-PAR chrY, 2n PAR1 CRLF2) vs Female controls."""
    from src.nargab_rev2.run_wave1cd_mm2_singlepass import _extract_gene_medians, _load_bed_gene_exons, _map_cbs_segments_to_genes

    ADDON_WORK.mkdir(parents=True, exist_ok=True)
    fq_dir = ADDON_WORK / "fastq"
    bam_dir = ADDON_WORK / "bams"
    fq_dir.mkdir(exist_ok=True)
    bam_dir.mkdir(exist_ok=True)

    im5_bed = RELEASE_DIR / "beds/IM5_compact_grch38.bed"
    im5_bed_rows = [
        (p[0], int(p[1]), int(p[2]), p[3])
        for ln in im5_bed.read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
        for p in [ln.split("\t")]
    ]
    gene_exons = _load_bed_gene_exons()["IM5"]
    chrx_nonpar_genes = [g for g, info in gene_exons.items() if info["chrom"] == "chrX" and g != "CRLF2"]

    # 1. Build 10 independent diploid normal tasks + 20 male/female sex-ploidy tasks (10M + 10F)
    tasks = []
    for i in range(1, 11):
        tasks.append({
            "sample_id": f"MC4_INDEP_NORM_{i:02d}",
            "group": "MC4_Indep_Diploid_Normal",
            "panel_id": "IM5",
            "is_normal_pon": True,
            "out_dir": str(fq_dir),
            "bed_path": str(im5_bed),
            "bed_rows": im5_bed_rows,
            "fastq_only": True,
            "core_bp": 1171030,
            "purity": 0.0,
            "target_depth": 120.0,
            "seed": 920000 + i,
            "mutations": [],
            "cnas": {},
            "cna_meta": [],
            "svs": [],
        })
    # Biological Male controls (1n non-PAR chrX -> cn_tumor=1 at purity=1.0; CRLF2 remains 2n PAR1!)
    for i in range(1, 11):
        male_cnas = {g: 1 for g in chrx_nonpar_genes}
        tasks.append({
            "sample_id": f"MC4_SEX_MALE_{i:02d}",
            "group": "MC4_Bio_Male_Control",
            "panel_id": "IM5",
            "is_normal_pon": False,
            "out_dir": str(fq_dir),
            "bed_path": str(im5_bed),
            "bed_rows": im5_bed_rows,
            "fastq_only": True,
            "core_bp": 1171030,
            "purity": 1.0,
            "target_depth": 120.0,
            "seed": 925000 + i,
            "mutations": [],
            "cnas": male_cnas,
            "cna_meta": [],
            "svs": [],
        })
    for i in range(1, 11):
        tasks.append({
            "sample_id": f"MC4_SEX_FEMALE_{i:02d}",
            "group": "MC4_Bio_Female_Control",
            "panel_id": "IM5",
            "is_normal_pon": False,
            "out_dir": str(fq_dir),
            "bed_path": str(im5_bed),
            "bed_rows": im5_bed_rows,
            "fastq_only": True,
            "core_bp": 1171030,
            "purity": 1.0,
            "target_depth": 120.0,
            "seed": 926000 + i,
            "mutations": [],
            "cnas": {},
            "cna_meta": [],
            "svs": [],
        })

    # Simulate FASTQs in parallel (skip cached in /dev/shm!)
    todo_sim = [t for t in tasks if not (fq_dir / f"{t['sample_id']}.R1.fastq.gz").exists()]
    if todo_sim:
        with cf.ProcessPoolExecutor(max_workers=10) as ex:
            list(ex.map(simulate_sample_task, todo_sim))
    for t in tasks:
        t["r1_path"] = str(fq_dir / f"{t['sample_id']}.R1.fastq.gz")
        t["r2_path"] = str(fq_dir / f"{t['sample_id']}.R2.fastq.gz")

    # Align all 30 addon samples in one pass with compiled C fast_sam_demux (skips cached BAMs)
    fast_align_chunk_multiplexed(tasks, bam_dir, aligner="minimap2", threads=10, sort_workers=10)

    # Evaluate 10 independent normals on all 7 arms (reusing existing PoNs built from the 8 Normal_PoN!)
    cnvkit = str(BIO_BIN / "cnvkit.py")
    t_bed = PON_DIP_DIR / "build_im5/IM5.target.bed"
    a_bed = PON_DIP_DIR / "build_im5/IM5.antitarget.bed"
    base_cnn = RELEASE_DIR / "pon/pon_im5.cnn"
    dip_noedge_cnn = PON_REV2_DIR / "pon_im5_diploid_noedge.cnn"
    dip_edge_cnn = PON_DIP_DIR / "pon_im5_diploid.cnn"
    par_noedge_cnn = PON_REV2_DIR / "pon_im5_official_par_noedge.cnn"

    # Also build a dedicated biological MALE PoN (CNVkit requires .targetcoverage.cnn & .antitargetcoverage.cnn suffixes!)
    def _cov_one(t: dict) -> None:
        sid = t["sample_id"]
        bam = bam_dir / f"{sid}.bam"
        tc = ADDON_WORK / f"{sid}.targetcoverage.cnn"
        ac = ADDON_WORK / f"{sid}.antitargetcoverage.cnn"
        old_tc = ADDON_WORK / f"{sid}.tc.cnn"
        old_ac = ADDON_WORK / f"{sid}.ac.cnn"
        if not tc.exists() and old_tc.exists():
            old_tc.replace(tc)
        if not ac.exists() and old_ac.exists():
            old_ac.replace(ac)
        if not tc.exists():
            subprocess.run([cnvkit, "coverage", str(bam), str(t_bed), "-p", "1", "-o", str(tc)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
        if not ac.exists():
            subprocess.run([cnvkit, "coverage", str(bam), str(a_bed), "-p", "1", "-o", str(ac)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)

    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        list(ex.map(_cov_one, tasks))

    male_cov_files = []
    for sid in ("MC4_SEX_MALE_01", "MC4_SEX_MALE_02", "MC4_SEX_MALE_03", "MC4_SEX_MALE_04"):
        male_cov_files.extend([str(ADDON_WORK / f"{sid}.targetcoverage.cnn"), str(ADDON_WORK / f"{sid}.antitargetcoverage.cnn")])

    male_pon_cnn = ADDON_WORK / "pon_im5_bio_male_ref.cnn"
    subprocess.run(
        [cnvkit, "reference", *male_cov_files, "-f", str(REF_FA), "-x", "male", "-y", "--diploid-parx-genome", "grch38", "--no-edge", "-o", str(male_pon_cnn)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV,
    )

    indep_norm_summary = {arm: {"chrX_homdel_fp": 0, "auto_homdel_fp": 0, "amp_fp": 0, "crlf2_amp_fp": 0} for arm in ARMS}
    for t in tasks[:10]:
        sid = t["sample_id"]
        tc = ADDON_WORK / f"{sid}.targetcoverage.cnn"
        ac = ADDON_WORK / f"{sid}.antitargetcoverage.cnn"
        cnrs = {}
        for tag, ref_cnn, extra in [
            ("b0", base_cnn, ["--no-edge"]),
            ("b1ab", dip_noedge_cnn, ["--no-edge"]),
            ("b1c", dip_edge_cnn, []),
            ("b1d", par_noedge_cnn, ["--no-edge", "--diploid-parx-genome", "grch38"]),
        ]:
            out_cnr = ADDON_WORK / f"{sid}_{tag}.cnr"
            subprocess.run([cnvkit, "fix", str(tc), str(ac), str(ref_cnn), *extra, "-o", str(out_cnr)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
            cnrs[tag] = pd.read_csv(out_cnr, sep="\t")

        # CBS on b1ab & b1c (chrY masked)
        cns_map = {}
        for tag in ("b1ab", "b1c"):
            in_noY = ADDON_WORK / f"{sid}_{tag}_noY.cnr"
            out_cns = ADDON_WORK / f"{sid}_{tag}.cns"
            cnrs[tag][cnrs[tag]["chromosome"].astype(str) != "chrY"].to_csv(in_noY, sep="\t", index=False)
            subprocess.run([cnvkit, "segment", str(in_noY), "-m", "cbs", "-p", "1", "-o", str(out_cns)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
            cns_map[tag] = pd.read_csv(out_cns, sep="\t")

        arm_genes = {
            "b0": _extract_gene_medians(cnrs["b0"], False),
            "b1a": _extract_gene_medians(cnrs["b1ab"], False),
            "b1b": _extract_gene_medians(cnrs["b1ab"], True),
            "b1c": _extract_gene_medians(cnrs["b1c"], True),
            "b1d_withY": _extract_gene_medians(cnrs["b1d"], False),
            "b1d_noY": _extract_gene_medians(cnrs["b1d"], True),
            "b2a": {g: (v, 1, cnrs["b1ab"].loc[cnrs["b1ab"]["gene"] == g, "chromosome"].iloc[0]) for g, v in _map_cbs_segments_to_genes(cnrs["b1ab"], cns_map["b1ab"], True).items()},
            "b2b": {g: (v, 1, cnrs["b1c"].loc[cnrs["b1c"]["gene"] == g, "chromosome"].iloc[0]) for g, v in _map_cbs_segments_to_genes(cnrs["b1c"], cns_map["b1c"], True).items()},
        }
        for arm, gmap in arm_genes.items():
            for g, (l2, _, ch) in gmap.items():
                if l2 <= -0.20:
                    if ch == "chrX":
                        indep_norm_summary[arm]["chrX_homdel_fp"] += 1
                    else:
                        indep_norm_summary[arm]["auto_homdel_fp"] += 1
                if l2 >= 0.25:
                    indep_norm_summary[arm]["amp_fp"] += 1
                    if g == "CRLF2":
                        indep_norm_summary[arm]["crlf2_amp_fp"] += 1

    # Sex-ploidy mini-control evaluation (6 held-out bio males + 10 bio females evaluated against female diploid PoN vs male -y PoN!)
    sex_summary = {}
    for cohort_lbl, sub_tasks in [("bio_male_6_heldout", tasks[14:20]), ("bio_female_10", tasks[20:30])]:
        sex_summary[cohort_lbl] = {}
        for ref_lbl, ref_cnn, extra in [
            ("female_diploid_pon_noedge", dip_noedge_cnn, ["--no-edge"]),
            ("female_official_par_pon", par_noedge_cnn, ["--no-edge", "--diploid-parx-genome", "grch38"]),
            ("male_haploid_chrX_pon_official_par", male_pon_cnn, ["--no-edge", "--diploid-parx-genome", "grch38"]),
        ]:
            chrx_meds = []
            crlf2_meds = []
            chrx_fp_del = crlf2_fp_amp = auto_fp = 0
            for t in sub_tasks:
                sid = t["sample_id"]
                tc = ADDON_WORK / f"{sid}.targetcoverage.cnn"
                ac = ADDON_WORK / f"{sid}.antitargetcoverage.cnn"
                out_cnr = ADDON_WORK / f"{sid}_{ref_lbl}.cnr"
                subprocess.run([cnvkit, "fix", str(tc), str(ac), str(ref_cnn), *extra, "-o", str(out_cnr)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
                df_c = pd.read_csv(out_cnr, sep="\t")
                gm = _extract_gene_medians(df_c, exclude_chrY=True)
                for g, (l2, _, ch) in gm.items():
                    if g == "CRLF2":
                        crlf2_meds.append(l2)
                        if l2 >= 0.25:
                            crlf2_fp_amp += 1
                    elif ch == "chrX":
                        chrx_meds.append(l2)
                        if l2 <= -0.20:
                            chrx_fp_del += 1
                    elif l2 <= -0.20 or l2 >= 0.25:
                        auto_fp += 1
            sex_summary[cohort_lbl][ref_lbl] = {
                "n_samples": len(sub_tasks),
                "chrX_nonPAR_median_log2": round(float(np.median(chrx_meds)), 4),
                "CRLF2_PAR1_median_log2": round(float(np.median(crlf2_meds)), 4),
                "chrX_nonPAR_false_del_calls": chrx_fp_del,
                "CRLF2_false_amp_calls": crlf2_fp_amp,
                "autosomal_false_calls": auto_fp,
            }

    shutil.rmtree(ADDON_WORK, ignore_errors=True)
    return indep_norm_summary, sex_summary


def main() -> None:
    t0 = time.perf_counter()
    ckpts = sorted(CKPT_MC4.glob("*.json"))
    recs = [json.loads(p.read_text()) for p in ckpts]
    v3_main = [r for r in recs if r["group"] == "V3_Main_120x"]
    real_p = [r for r in recs if r["group"] == "RealPaired_Direct"]
    pon_8 = [r for r in recs if r["is_normal_pon"]]
    print(f"[MC4 Analyze] Loaded {len(recs)} checkpoints (V3_Main={len(v3_main)}, RealPaired={len(real_p)}, PoN={len(pon_8)})", flush=True)

    res_v3_oracle = evaluate_cohort_arms(v3_main, "oracle_adaptive")
    res_v3_fixed = evaluate_cohort_arms(v3_main, "fixed_non_oracle")
    res_rp_oracle = evaluate_cohort_arms(real_p, "oracle_adaptive")
    res_rp_fixed = evaluate_cohort_arms(real_p, "fixed_non_oracle")

    # Self-check on the 8 PoN normals (for reference alongside independent 10 normals)
    pon_self = {arm: {"chrX_homdel_fp": 0, "auto_homdel_fp": 0, "amp_fp": 0, "crlf2_amp_fp": 0} for arm in ARMS}
    for r in pon_8:
        for arm in ARMS:
            for g, gi in r["genes"].items():
                l2 = gi.get(arm)
                if l2 is None:
                    continue
                if l2 <= -0.20:
                    if gi["chrom"] == "chrX":
                        pon_self[arm]["chrX_homdel_fp"] += 1
                    else:
                        pon_self[arm]["auto_homdel_fp"] += 1
                if l2 >= 0.25:
                    pon_self[arm]["amp_fp"] += 1
                    if g == "CRLF2":
                        pon_self[arm]["crlf2_amp_fp"] += 1

    print("[MC4 Addon] Running 10 independent held-out diploid normals + 20 biological male/female sex-ploidy controls...", flush=True)
    indep_10, sex_20 = run_independent_pon_and_sex_minicontrol()

    # Export clean summary TSV
    tsv_rows = []
    for coh_name, cdict in [("V3_Main_Oracle", res_v3_oracle), ("V3_Main_FixedNonOracle", res_v3_fixed), ("RealPaired_Oracle", res_rp_oracle), ("RealPaired_FixedNonOracle", res_rp_fixed)]:
        for arm in ARMS:
            a = cdict[arm]
            tsv_rows.append({
                "cohort_mode": coh_name,
                "arm": arm,
                "homdel_recall": a["HOMDEL_CN0"]["recall"],
                "homdel_ppv": a["HOMDEL_CN0"]["ppv_vs_diploid_fp"],
                "homdel_chrX_fp": a["HOMDEL_CN0"]["fp_dip_chrX"],
                "homdel_auto_fp": a["HOMDEL_CN0"]["fp_dip_auto"],
                "amp_recall": a["AMP_CN6"]["recall"],
                "amp_chrX_recall": a["AMP_CN6"]["chrX_recall"],
                "amp_ppv": a["AMP_CN6"]["ppv_vs_diploid_fp"],
                "amp_auto_fp": a["AMP_CN6"]["fp_dip_auto"],
                "crlf2_dip_amp_fp": a["CRLF2_diploid_amp_fp"],
                "auto_dip_sd_log2": a["autosomal_diploid_sd_log2"],
            })
    pd.DataFrame(tsv_rows).to_csv(REV2_EVAL / "mc4_cnvkit_7arm_table.tsv", sep="\t", index=False)

    report = {
        "experiment": "MC4_CNVkit_SelectedFactor_7Arm_IndepPoN_SexControl",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "design_note": "Selected-factor controlled intervention (NOT a full 2^4 factorial); oracle-purity adaptive thresholds reported alongside non-oracle fixed-threshold sensitivity.",
        "V3_Main_120x_oracle_adaptive": res_v3_oracle,
        "V3_Main_120x_fixed_non_oracle": res_v3_fixed,
        "RealPaired_Direct_oracle_adaptive": res_rp_oracle,
        "RealPaired_Direct_fixed_non_oracle": res_rp_fixed,
        "PoN_8_self_check": pon_self,
        "Independent_10_diploid_normals": indep_10,
        "Biological_Male_vs_Female_20_minicontrol": sex_20,
    }
    out_p = REV2_EVAL / "mc4_cnvkit_7arm_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[MC4] COMPLETE in {report['elapsed_seconds']}s -> {out_p}", flush=True)
    print("\n=== MC4 V3_Main Oracle Preview (HOMDEL Auto FP vs chrX FP vs CRLF2 Amp FP) ===")
    for arm in ARMS:
        a = res_v3_oracle[arm]
        print(f"  {arm:10s} | HOMDEL Rec={a['HOMDEL_CN0']['recall']*100:5.2f}% PPV={a['HOMDEL_CN0']['ppv_vs_diploid_fp']*100:5.2f}% (chrX FP={a['HOMDEL_CN0']['fp_dip_chrX']:4d}, Auto FP={a['HOMDEL_CN0']['fp_dip_auto']:3d}) | CRLF2 FP={a['CRLF2_diploid_amp_fp']:3d} | Auto SD={a['autosomal_diploid_sd_log2']}")


if __name__ == "__main__":
    main()
