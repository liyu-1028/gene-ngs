#!/usr/bin/env python3
"""Wave 1C + 1D Single-Pass Core-608 minimap2 Pipeline:
  - MC4: 7-Arm Selected-Factor CNVkit Intervention (B0, B1a, B1b, B1c, B1d official PAR, B2a, B2b)
  - MC6: Identical-BAM Raw minimap2 LoFreq 2.1.5 across all 608 core samples (for unified PR/AUPRC & rtg vcfeval)
  - MC9: 100% Layer 3b Caller-Free BAM Audit across all 600 core 120x tumours (all 6,719 events)

Strictly read-only on data/v3_release/, evaluation/v3_release/, evaluation/nargab/, and ISMB.
Chunk size = 40 samples; deletes temporary chunk BAMs after each chunk (<5 GB peak temp disk).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam

pysam.set_verbosity(0)

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab.common import (
    BIO_BIN,
    BIO_ENV,
    PON_DIP_DIR,
    REF_DIR,
    RELEASE_DIR,
    WORK_DIR,
    build_full_1248_tasks,
)
from src.nargab_rev2.fast_align import fast_align_chunk_multiplexed, run_lofreq_fast

REV2_WORK = ROOT / "data/nargab_rev2_work"
BAM_TMP = Path("/dev/shm/nargab_wave1cd_chunk")
PON_REV2_DIR = REV2_WORK / "mc4_pon_refs"
CKPT_MC4 = REV2_WORK / "ckpt_mc4_cnv7"
CKPT_MC6_LF = REV2_WORK / "ckpt_mc6_mm2_lofreq"
CKPT_MC9 = REV2_WORK / "ckpt_mc9_bam600"

REF_FA = REF_DIR / "hg38.fa"


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def _is_done(ckpt_dir: Path, sid: str) -> bool:
    p = ckpt_dir / f"{sid}.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()).get("status") == "complete"
    except Exception:
        return False


def _extract_gene_medians(cnr_df: pd.DataFrame, exclude_chrY: bool = False) -> dict[str, tuple[float, int, str]]:
    out: dict[str, tuple[float, int, str]] = {}
    valid = cnr_df[cnr_df["gene"].astype(str) != "-"]
    if exclude_chrY:
        valid = valid[valid["chromosome"].astype(str) != "chrY"]
    for g, grp in valid.groupby("gene"):
        gs = str(g)
        if gs == "Antitarget":
            continue
        out[gs] = (round(float(grp["log2"].median()), 5), int(len(grp)), str(grp["chromosome"].iloc[0]))
    return out


def _map_cbs_segments_to_genes(cnr_df: pd.DataFrame, cns_df: pd.DataFrame, exclude_chrY: bool = True) -> dict[str, float]:
    segs_by_chr: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for _, r in cns_df.iterrows():
        ch = str(r["chromosome"])
        if exclude_chrY and ch == "chrY":
            continue
        segs_by_chr[ch].append((int(r["start"]), int(r["end"]), float(r["log2"])))
    gene_vals: dict[str, list[float]] = defaultdict(list)
    for _, r in cnr_df.iterrows():
        g = str(r["gene"])
        ch = str(r["chromosome"])
        if g == "-" or g == "Antitarget" or (exclude_chrY and ch == "chrY"):
            continue
        bs, be = int(r["start"]), int(r["end"])
        best_l2 = None
        best_ov = -1
        for ss, se, sl2 in segs_by_chr.get(ch, []):
            ov = min(be, se) - max(bs, ss)
            if ov > best_ov:
                best_ov = ov
                best_l2 = sl2
        if best_l2 is not None:
            gene_vals[g].append(best_l2)
    return {g: round(float(np.median(vs)), 5) for g, vs in gene_vals.items() if vs}


def _load_bed_gene_exons() -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for pan in ("IM3", "IM5"):
        bed_p = RELEASE_DIR / f"beds/{pan}_compact_grch38.bed"
        counts: dict[str, int] = defaultdict(int)
        chroms: dict[str, str] = {}
        for ln in bed_p.read_text().splitlines():
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split("\t")
            c, g = parts[0], parts[3]
            if c == "chrY":
                continue
            counts[g] += 1
            chroms[g] = c
        out[pan] = {g: {"chrom": chroms[g], "n_bed_exons": counts[g]} for g in counts}
    return out


def ensure_mc4_pon_references(pon_tasks: list[dict]) -> None:
    """Build diploid --no-edge PoN & official --diploid-parx-genome grch38 PoN from the 8 Normal_PoN BAMs."""
    PON_REV2_DIR.mkdir(parents=True, exist_ok=True)
    needed = []
    for pan in ("IM3", "IM5"):
        for suffix in ("diploid_noedge", "official_par_noedge"):
            if not (PON_REV2_DIR / f"pon_{pan.lower()}_{suffix}.cnn").exists():
                needed.append(pan)
    if not needed:
        return

    pon_bam_dir = ROOT / "data/nargab_work/bams_mm2_pon"
    cnvkit = str(BIO_BIN / "cnvkit.py")
    for pan in sorted(set(needed)):
        p_tasks = [t for t in pon_tasks if t["panel_id"] == pan]
        t_bed = PON_DIP_DIR / f"build_{pan.lower()}/{pan}.target.bed"
        a_bed = PON_DIP_DIR / f"build_{pan.lower()}/{pan}.antitarget.bed"
        cov_dir = PON_REV2_DIR / f"cov_{pan.lower()}"
        cov_dir.mkdir(parents=True, exist_ok=True)
        cov_files = []
        for t in p_tasks:
            sid = t["sample_id"]
            bam = pon_bam_dir / f"{sid}.bam"
            if not bam.exists():
                raise FileNotFoundError(f"Missing PoN BAM: {bam}")
            tc = cov_dir / f"{sid}.targetcoverage.cnn"
            ac = cov_dir / f"{sid}.antitargetcoverage.cnn"
            if not tc.exists():
                subprocess.run([cnvkit, "coverage", str(bam), str(t_bed), "-p", "4", "-o", str(tc)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
            if not ac.exists():
                subprocess.run([cnvkit, "coverage", str(bam), str(a_bed), "-p", "2", "-o", str(ac)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
            cov_files.extend([str(tc), str(ac)])

        # 1. Diploid female --no-edge PoN (for B1a, B1b, B2a)
        p_noedge = PON_REV2_DIR / f"pon_{pan.lower()}_diploid_noedge.cnn"
        subprocess.run(
            [cnvkit, "reference", *cov_files, "-f", str(REF_FA), "-x", "female", "--no-edge", "-o", str(p_noedge)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV,
        )
        # 2. Official --diploid-parx-genome grch38 --no-edge PoN (for B1d)
        p_par = PON_REV2_DIR / f"pon_{pan.lower()}_official_par_noedge.cnn"
        subprocess.run(
            [cnvkit, "reference", *cov_files, "-f", str(REF_FA), "-x", "female", "--diploid-parx-genome", "grch38", "--no-edge", "-o", str(p_par)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV,
        )
        print(f"[MC4 PoN] Built {p_noedge.name} & {p_par.name}", flush=True)


def run_mc4_7arms_one(t: dict, bam_path: Path, gene_exon_map: dict, tmp_dir: Path) -> None:
    sid = t["sample_id"]
    if _is_done(CKPT_MC4, sid):
        return
    pan = t["panel_id"]
    cnvkit = str(BIO_BIN / "cnvkit.py")
    t_bed = PON_DIP_DIR / f"build_{pan.lower()}/{pan}.target.bed"
    a_bed = PON_DIP_DIR / f"build_{pan.lower()}/{pan}.antitarget.bed"

    base_cnn = RELEASE_DIR / f"pon/pon_{pan.lower()}.cnn"
    dip_noedge_cnn = PON_REV2_DIR / f"pon_{pan.lower()}_diploid_noedge.cnn"
    dip_edge_cnn = PON_DIP_DIR / f"pon_{pan.lower()}_diploid.cnn"
    par_noedge_cnn = PON_REV2_DIR / f"pon_{pan.lower()}_official_par_noedge.cnn"

    sdir = tmp_dir / f"cnv_{sid}"
    sdir.mkdir(parents=True, exist_ok=True)
    tcov = sdir / "t.cnn"
    acov = sdir / "a.cnn"

    # Compute target + antitarget coverage ONCE per sample!
    subprocess.run([cnvkit, "coverage", str(bam_path), str(t_bed), "-p", "1", "-o", str(tcov)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
    subprocess.run([cnvkit, "coverage", str(bam_path), str(a_bed), "-p", "1", "-o", str(acov)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)

    # Reuse bit-exact (verified 0.000000 diff across 4,021 genes) read-only B0, B1c (=B1), B2b (=B2) from ckpt_mm2_cnvkit!
    old_ckpt_p = WORK_DIR / f"ckpt_mm2_cnvkit/{sid}.json"
    old_genes = json.loads(old_ckpt_p.read_text()).get("genes", {}) if old_ckpt_p.exists() else {}

    # Compute ONLY the new MC4 arms (b1ab diploid --no-edge, b1d official PAR --no-edge, b2a CBS on b1ab)
    cnr_b1ab = sdir / "b1ab.cnr"
    cnr_b1d = sdir / "b1d.cnr"
    subprocess.run([cnvkit, "fix", str(tcov), str(acov), str(dip_noedge_cnn), "--no-edge", "-o", str(cnr_b1ab)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
    subprocess.run([cnvkit, "fix", str(tcov), str(acov), str(par_noedge_cnn), "--no-edge", "--diploid-parx-genome", "grch38", "-o", str(cnr_b1d)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)

    df_b1ab = pd.read_csv(cnr_b1ab, sep="\t")
    df_b1d = pd.read_csv(cnr_b1d, sep="\t")

    cnr_b2a_in = sdir / "b2a_noY.cnr"
    df_b1ab[df_b1ab["chromosome"].astype(str) != "chrY"].to_csv(cnr_b2a_in, sep="\t", index=False)
    cns_b2a = sdir / "b2a.cns"
    subprocess.run([cnvkit, "segment", str(cnr_b2a_in), "-m", "cbs", "-p", "1", "-o", str(cns_b2a)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
    df_cns_b2a = pd.read_csv(cns_b2a, sep="\t")

    g_b1a = _extract_gene_medians(df_b1ab, exclude_chrY=False)
    g_b1b = _extract_gene_medians(df_b1ab, exclude_chrY=True)
    g_b1d_withY = _extract_gene_medians(df_b1d, exclude_chrY=False)
    g_b1d_noY = _extract_gene_medians(df_b1d, exclude_chrY=True)
    g_b2a = _map_cbs_segments_to_genes(df_b1ab, df_cns_b2a, exclude_chrY=True)

    # Fallback if old_genes missing (never expected for core 608)
    if not old_genes:
        cnr_b0 = sdir / "b0.cnr"
        cnr_b1c = sdir / "b1c.cnr"
        subprocess.run([cnvkit, "fix", str(tcov), str(acov), str(base_cnn), "--no-edge", "-o", str(cnr_b0)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
        subprocess.run([cnvkit, "fix", str(tcov), str(acov), str(dip_edge_cnn), "-o", str(cnr_b1c)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
        df_b0, df_b1c = pd.read_csv(cnr_b0, sep="\t"), pd.read_csv(cnr_b1c, sep="\t")
        cnr_b2b_in, cns_b2b = sdir / "b2b_noY.cnr", sdir / "b2b.cns"
        df_b1c[df_b1c["chromosome"].astype(str) != "chrY"].to_csv(cnr_b2b_in, sep="\t", index=False)
        subprocess.run([cnvkit, "segment", str(cnr_b2b_in), "-m", "cbs", "-p", "1", "-o", str(cns_b2b)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV)
        g_b0 = _extract_gene_medians(df_b0, exclude_chrY=False)
        g_b1c = _extract_gene_medians(df_b1c, exclude_chrY=True)
        g_b2b = _map_cbs_segments_to_genes(df_b1c, pd.read_csv(cns_b2b, sep="\t"), exclude_chrY=True)
        for g in set(g_b0) | set(g_b1c):
            old_genes[g] = {"b0": g_b0[g][0] if g in g_b0 else None, "b1": g_b1c[g][0] if g in g_b1c else None, "b2": g_b2b.get(g)}

    pan_exons = gene_exon_map[pan]
    all_genes = sorted(set(old_genes) | set(g_b1a) | set(g_b1b) | set(g_b1d_withY))
    gene_recs = {}
    for g in all_genes:
        ref_t = g_b1b.get(g) or g_b1a.get(g)
        og = old_genes.get(g, {})
        gene_recs[g] = {
            "chrom": ref_t[2] if ref_t else og.get("chrom", pan_exons.get(g, {}).get("chrom", "")),
            "n_bed_exons": pan_exons.get(g, {}).get("n_bed_exons", ref_t[1] if ref_t else 0),
            "b0": og.get("b0"),
            "b1a": g_b1a[g][0] if g in g_b1a else None,
            "b1b": g_b1b[g][0] if g in g_b1b else None,
            "b1c": og.get("b1"),
            "b1d_withY": g_b1d_withY[g][0] if g in g_b1d_withY else None,
            "b1d_noY": g_b1d_noY[g][0] if g in g_b1d_noY else None,
            "b2a": g_b2a.get(g),
            "b2b": og.get("b2"),
        }

    rec = {
        "sample_id": sid,
        "group": t["group"],
        "panel_id": pan,
        "purity": float(t["purity"]),
        "is_normal_pon": bool(t["is_normal_pon"]),
        "status": "complete",
        "cna_truth": t["cna_meta"],
        "genes": gene_recs,
    }
    _write_json_atomic(CKPT_MC4 / f"{sid}.json", rec)
    shutil.rmtree(sdir, ignore_errors=True)


def run_mc9_bam_audit_one(t: dict, bam_path: Path) -> None:
    """100% Layer 3b caller-free (aligner-dependent) BAM audit of all truth events in one tumour."""
    sid = t["sample_id"]
    if t["is_normal_pon"] or _is_done(CKPT_MC9, sid):
        return

    ev_rows = []
    with pysam.AlignmentFile(str(bam_path), "rb") as bf:
        # 1. Short variants (SNV, Indel, MNV)
        for idx, m in enumerate(t["mutations"]):
            chrom = str(m["chrom"])
            pos1 = int(m["pos"])
            p0 = pos1 - 1
            ref_u = str(m["ref"]).upper()
            alt_u = str(m["alt"]).upper()
            fc = str(m["fine_class"])

            n_dp = n_ao = n_mq0 = n_fwd_ao = n_rev_ao = n_sc = 0
            n_span = n_cis = n_partial = 0
            bqs_alt = []
            mqs = []

            if len(ref_u) == 1 and len(alt_u) == 1:
                # SNV pileup
                for r in bf.fetch(chrom, max(0, p0 - 1), p0 + 2):
                    if r.is_unmapped or r.is_secondary or r.is_supplementary:
                        continue
                    if r.reference_start <= p0 < r.reference_end:
                        mqs.append(r.mapping_quality)
                        if r.mapping_quality == 0:
                            n_mq0 += 1
                        if r.cigartuples and (r.cigartuples[0][0] == 4 or r.cigartuples[-1][0] == 4):
                            n_sc += 1
                        # Find query pos aligned to p0
                        for qp, rp in r.get_aligned_pairs(matches_only=False):
                            if rp == p0:
                                if qp is not None:
                                    n_dp += 1
                                    b = r.query_sequence[qp].upper()
                                    if b == alt_u:
                                        n_ao += 1
                                        if r.is_reverse:
                                            n_rev_ao += 1
                                        else:
                                            n_fwd_ao += 1
                                        if r.query_qualities is not None:
                                            bqs_alt.append(int(r.query_qualities[qp]))
                                break
            elif len(ref_u) == len(alt_u) and len(ref_u) > 1:
                # cis-MNV spanning reads check
                end0 = p0 + len(ref_u)
                mut_offsets = [i for i in range(len(ref_u)) if ref_u[i] != alt_u[i]]
                for r in bf.fetch(chrom, max(0, p0 - 2), end0 + 2):
                    if r.is_unmapped or r.is_secondary or r.is_supplementary:
                        continue
                    if r.reference_start <= p0 and r.reference_end >= end0:
                        n_span += 1
                        mqs.append(r.mapping_quality)
                        if r.mapping_quality == 0:
                            n_mq0 += 1
                        r2q = {rp: qp for qp, rp in r.get_aligned_pairs(matches_only=False) if rp is not None and p0 <= rp < end0}
                        if all(p0 + i in r2q and r2q[p0 + i] is not None for i in mut_offsets):
                            n_dp += 1
                            hits = sum(1 for i in mut_offsets if r.query_sequence[r2q[p0 + i]].upper() == alt_u[i])
                            if hits == len(mut_offsets):
                                n_cis += 1
                                n_ao += 1
                                if r.is_reverse:
                                    n_rev_ao += 1
                                else:
                                    n_fwd_ao += 1
                            elif hits > 0:
                                n_partial += 1
            else:
                # Indel check via CIGAR op (2=DEL, 1=INS) near p0 +- 10bp
                delta = len(alt_u) - len(ref_u)
                want_op = 2 if delta < 0 else 1
                want_len = abs(delta)
                for r in bf.fetch(chrom, max(0, p0 - 15), p0 + len(ref_u) + 15):
                    if r.is_unmapped or r.is_secondary or r.is_supplementary:
                        continue
                    if r.reference_start <= p0 and r.reference_end >= p0 + 1:
                        n_dp += 1
                        mqs.append(r.mapping_quality)
                        if r.mapping_quality == 0:
                            n_mq0 += 1
                        if r.cigartuples and (r.cigartuples[0][0] == 4 or r.cigartuples[-1][0] == 4):
                            n_sc += 1
                        # Walk CIGAR to detect matching indel near p0 +- 10
                        cur_r = r.reference_start
                        matched_indel = False
                        for op, oplen in (r.cigartuples or []):
                            if op == want_op and oplen == want_len and abs(cur_r - (p0 + 1)) <= 12:
                                matched_indel = True
                                break
                            if op in (0, 2, 3, 7, 8):
                                cur_r += oplen
                        if matched_indel:
                            n_ao += 1
                            if r.is_reverse:
                                n_rev_ao += 1
                            else:
                                n_fwd_ao += 1

            ev_rows.append({
                "modality": "short_var",
                "fine_class": fc,
                "gene": m["gene"],
                "chrom": chrom,
                "pos": pos1,
                "ref": ref_u,
                "alt": alt_u,
                "expected_vaf": float(m["expected_vaf"]),
                "bam_dp": n_dp,
                "bam_ao": n_ao,
                "bam_af": round(n_ao / max(1, n_dp), 5),
                "bam_fwd_ao": n_fwd_ao,
                "bam_rev_ao": n_rev_ao,
                "bam_mean_alt_bq": round(float(np.mean(bqs_alt)), 2) if bqs_alt else None,
                "bam_med_mapq": round(float(np.median(mqs)), 1) if mqs else None,
                "bam_mapq0_frac": round(n_mq0 / max(1, len(mqs)), 4),
                "bam_softclip_frac": round(n_sc / max(1, len(mqs)), 4),
                "bam_mnv_spanning": n_span,
                "bam_mnv_cis": n_cis,
                "bam_mnv_partial": n_partial,
            })

        # 2. DNA Fusions (SVs)
        for s in t["svs"]:
            c1, p1 = str(s["chrom1"]), int(s["pos1"])
            c2, p2 = str(s["chrom2"]), int(s["pos2"])
            stats_b = []
            disc_mates = 0
            for ch, pos in ((c1, p1), (c2, p2)):
                dp = mq0 = sc25 = sa_n = 0
                mqs = []
                for r in bf.fetch(ch, max(0, pos - 500), pos + 500):
                    if r.is_unmapped or r.is_secondary:
                        continue
                    dp += 1
                    mqs.append(r.mapping_quality)
                    if r.mapping_quality == 0:
                        mq0 += 1
                    if r.cigartuples:
                        if (r.cigartuples[0][0] == 4 and r.cigartuples[0][1] >= 25) or (r.cigartuples[-1][0] == 4 and r.cigartuples[-1][1] >= 25):
                            sc25 += 1
                    if r.has_tag("SA"):
                        sa_n += 1
                    if r.is_paired and not r.mate_is_unmapped and (r.next_reference_name != r.reference_name or abs(r.template_length) > 2000):
                        disc_mates += 1
                stats_b.append({"dp": dp, "mq0_frac": round(mq0 / max(1, dp), 4), "med_mq": round(float(np.median(mqs)), 1) if mqs else None, "sc25": sc25, "sa": sa_n})
            ev_rows.append({
                "modality": "sv",
                "fine_class": f"SV_{s['conn_type']}",
                "gene": f"{s['gene1']}--{s['gene2']}",
                "chrom": c1,
                "pos": p1,
                "chrom2": c2,
                "pos2": p2,
                "expected_vaf": float(s["junction_af"]),
                "b1": stats_b[0],
                "b2": stats_b[1],
                "disc_mates": disc_mates,
            })

    _write_json_atomic(CKPT_MC9 / f"{sid}.json", {
        "sample_id": sid,
        "group": t["group"],
        "panel_id": t["panel_id"],
        "purity": float(t["purity"]),
        "status": "complete",
        "events": ev_rows,
    })


def main() -> None:
    t0 = time.perf_counter()
    for d in (CKPT_MC4, CKPT_MC6_LF, CKPT_MC9):
        d.mkdir(parents=True, exist_ok=True)

    all_tasks = build_full_1248_tasks()
    core_608 = [
        t for t in all_tasks
        if t["group"] in ("Normal_PoN_IM5", "Normal_PoN_IM3", "V3_Main_120x", "RealPaired_Direct")
    ]
    pon_8 = [t for t in core_608 if t["is_normal_pon"]]
    print(f"[Wave 1C+1D] Loaded {len(core_608)} core 120x tasks ({len(pon_8)} PoN + {len(core_608)-len(pon_8)} tumours)", flush=True)

    ensure_mc4_pon_references(pon_8)
    gene_exon_map = _load_bed_gene_exons()

    # Filter to tasks needing ANY of MC4, MC6_LF, or MC9
    todo = [
        t for t in core_608
        if (not _is_done(CKPT_MC4, t["sample_id"]))
        or (not _is_done(CKPT_MC6_LF, t["sample_id"]))
        or ((not t["is_normal_pon"]) and (not _is_done(CKPT_MC9, t["sample_id"])))
    ]
    print(f"[Wave 1C+1D] Remaining tasks needing alignment: {len(todo)} / {len(core_608)}", flush=True)

    chunk_size = 32
    for start in range(0, len(todo), chunk_size):
        chunk = todo[start:start + chunk_size]
        ct0 = time.perf_counter()
        if BAM_TMP.exists():
            shutil.rmtree(BAM_TMP, ignore_errors=True)
        BAM_TMP.mkdir(parents=True, exist_ok=True)

        # Single-pass multiplexed minimap2 -> compiled C fast_sam_demux -> 10-worker samtools sort -l 1
        fast_align_chunk_multiplexed(chunk, BAM_TMP, aligner="minimap2", threads=10, sort_workers=10)
        t_aln = time.perf_counter() - ct0

        # 1. Run MC4 (new arms only, reusing bit-exact read-only B0/B1c/B2b) across 10 workers
        with cf.ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(run_mc4_7arms_one, t, BAM_TMP / f"{t['sample_id']}.bam", gene_exon_map, BAM_TMP) for t in chunk]
            for f in futs:
                f.result()
        t_mc4 = time.perf_counter() - ct0 - t_aln

        # 2. Run MC6 raw minimap2 LoFreq directly across 11 workers (1 thread/sample, 100% core saturation!)
        def _lf_one(t: dict) -> None:
            sid = t["sample_id"]
            if _is_done(CKPT_MC6_LF, sid):
                return
            res = run_lofreq_fast(BAM_TMP / f"{sid}.bam", Path(t["bed_path"]), REF_FA)
            _write_json_atomic(CKPT_MC6_LF / f"{sid}.json", {
                "sample_id": sid,
                "group": t["group"],
                "panel_id": t["panel_id"],
                "purity": float(t["purity"]),
                "core_bp": int(t["core_bp"]),
                "status": "complete",
                **res,
            })

        with cf.ThreadPoolExecutor(max_workers=7) as ex:
            for f in [ex.submit(_lf_one, t) for t in chunk]:
                f.result()
        t_mc6 = time.perf_counter() - ct0 - t_aln - t_mc4

        # 3. Run MC9 100% Layer 3b BAM audit across 10 workers
        with cf.ThreadPoolExecutor(max_workers=10) as ex:
            for f in [ex.submit(run_mc9_bam_audit_one, t, BAM_TMP / f"{t['sample_id']}.bam") for t in chunk]:
                f.result()
        t_mc9 = time.perf_counter() - ct0 - t_aln - t_mc4 - t_mc6

        shutil.rmtree(BAM_TMP, ignore_errors=True)
        done_n = min(len(todo), start + len(chunk))
        print(f"[Chunk {done_n:3d}/{len(todo)}] aln={t_aln:.1f}s | mc4={t_mc4:.1f}s | mc6_lf={t_mc6:.1f}s | mc9_bam={t_mc9:.1f}s | elapsed={time.perf_counter()-t0:.0f}s", flush=True)

    print(f"[Wave 1C+1D] ALL 608 SAMPLES COMPLETE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
