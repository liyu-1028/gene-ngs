#!/usr/bin/env python3
"""Shared utilities, variant normalization, atomization, and caller wrappers for NARGAB experiments.

Strictly read-only with respect to data/v3_release/ and evaluation/v3_release/.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam

pysam.set_verbosity(0)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.v3.full_03_generate_and_call_ngs import (
    BIO_BIN,
    BIO_ENV,
    CALLER_BIN,
    CALLER_ENV,
    REF_DIR,
    RELEASE_DIR,
    build_full_1248_tasks,
)

WORK_DIR = ROOT / "data/nargab_work"
EVAL_DIR = ROOT / "evaluation/nargab"
PON_DIP_DIR = WORK_DIR / "pon_diploid"
BWA_IDX_PREFIX = WORK_DIR / "bwa_index/hg38"

import shutil as _shutil
VARDICT_BIN = Path(os.environ.get("GENE_NGS_VD_BIN", Path(_shutil.which("vardict-java") or sys.executable).resolve().parent))
VARDICT_ENV = {
    **os.environ,
    "PATH": f"{VARDICT_BIN}:{CALLER_BIN}:{BIO_BIN}:{os.environ.get('PATH', '')}",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "LC_ALL": "C",
}

# Derived empirically in Gate 0.1:
# Max internal unmodified reference gap across all 980 MNVs in 10k V3 = 4 bp
# (max across all 1,148 sequenced samples = 3 bp; closest unrelated distinct truth pair = 6 bp).
FREEBAYES_MAX_COMPLEX_GAP = 4

# The 4 missed Delly fusions in V3_Main_120x from P0-03
MISSED_FUSION_SAMPLES = {
    "V3_SYN_01632",  # B2M--TRIM69 (3to5)
    "V3_SYN_02371",  # CDKN2A--CDKN2A (3to5)
    "V3_SYN_03107",  # TERT--ZNF595 (3to3)
    "V3_SYN_09361",  # TERT--SLC6A3 (3to5)
}


def left_normalize_variant(
    fa: pysam.FastaFile, chrom: str, pos1: int, ref: str, alt: str
) -> tuple[str, int, str, str]:
    """Parsimonious VCF left-normalization (Tan et al., 2015) preserving MNVs intact.

    Matches `bcftools norm -m -any -f hg38.fa` (without --atomize).
    """
    ref_u = ref.upper()
    alt_u = alt.upper()
    p = int(pos1)
    if ref_u == alt_u:
        return (chrom, p, ref_u, alt_u)
    # Trim common suffix while both alleles have length > 1
    while len(ref_u) > 1 and len(alt_u) > 1 and ref_u[-1] == alt_u[-1]:
        ref_u = ref_u[:-1]
        alt_u = alt_u[:-1]
    # Left-extend if indel (one allele len == 1 and shares last base with other)
    while len(ref_u) != len(alt_u) and ref_u[-1] == alt_u[-1] and p > 1:
        p -= 1
        prev = fa.fetch(chrom, p - 1, p).upper()
        ref_u = prev + ref_u[:-1]
        alt_u = prev + alt_u[:-1]
    # Trim common prefix while both alleles have length > 1
    while len(ref_u) > 1 and len(alt_u) > 1 and ref_u[0] == alt_u[0]:
        ref_u = ref_u[1:]
        alt_u = alt_u[1:]
        p += 1
    # For equal-length substitutions (SNV/MNV), trim trailing shared bases too
    if len(ref_u) == len(alt_u):
        while len(ref_u) > 1 and ref_u[-1] == alt_u[-1]:
            ref_u = ref_u[:-1]
            alt_u = alt_u[:-1]
    return (chrom, p, ref_u, alt_u)


def atomize_variant_py(
    chrom: str, pos1: int, ref: str, alt: str
) -> list[tuple[str, int, str, str]]:
    """Decompose MNVs / equal-length complex substitutions into constituent SNVs.

    Leaves SNVs and pure indels intact (trimmed parsimoniously).
    """
    ref_u = ref.upper()
    alt_u = alt.upper()
    if ref_u == alt_u:
        return []
    if len(ref_u) == len(alt_u):
        if len(ref_u) == 1:
            return [(chrom, int(pos1), ref_u, alt_u)]
        return [
            (chrom, int(pos1) + i, r_b, a_b)
            for i, (r_b, a_b) in enumerate(zip(ref_u, alt_u))
            if r_b != a_b
        ]
    p = int(pos1)
    while len(ref_u) > 1 and len(alt_u) > 1 and ref_u[-1] == alt_u[-1]:
        ref_u = ref_u[:-1]
        alt_u = alt_u[:-1]
    while len(ref_u) > 1 and len(alt_u) > 1 and ref_u[0] == alt_u[0]:
        ref_u = ref_u[1:]
        alt_u = alt_u[1:]
        p += 1
    return [(chrom, p, ref_u, alt_u)]


def _parse_int_list(val: Any) -> list[int]:
    if val is None:
        return []
    if isinstance(val, (tuple, list)):
        return [int(x) for x in val]
    if isinstance(val, str):
        return [int(x) for x in val.split(",") if x and x != "."]
    return [int(val)]


def run_freebayes_one(
    bam_path: Path,
    bed_path: Path,
    ref_fa: Path,
    max_complex_gap: int = FREEBAYES_MAX_COMPLEX_GAP,
    min_af: float = 0.01,
    min_ao: int = 2,
    min_bq: int = 20,
    min_mq: int = 20,
) -> dict[str, Any]:
    """Run FreeBayes v1.3.10 in pooled-continuous somatic haplotype mode on one BAM.

    Explicitly splits comma-separated AO per ALT allele BEFORE normalization and computes
    both VAF = AO / DP and VAF_ro = AO / (RO + AO) for consistency verification.
    """
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="fb_") as td:
        raw_vcf = Path(td) / "fb.raw.vcf"
        cmd = [
            str(BIO_BIN / "freebayes"),
            "-f", str(ref_fa),
            "-t", str(bed_path),
            "--pooled-continuous",
            "--use-best-n-alleles", "4",
            "--min-alternate-fraction", str(min_af),
            "--min-alternate-count", str(min_ao),
            "--min-base-quality", str(min_bq),
            "--min-mapping-quality", str(min_mq),
            "--max-complex-gap", str(max_complex_gap),
            str(bam_path),
        ]
        with raw_vcf.open("wb") as out_f:
            subprocess.run(cmd, check=True, stdout=out_f, stderr=subprocess.DEVNULL, env=BIO_ENV)

        calls: list[dict[str, Any]] = []
        vaf_diffs: list[float] = []
        n_raw_total = 0
        n_dropped_q0_ao2_lt15 = 0
        with pysam.FastaFile(str(ref_fa)) as fa, pysam.VariantFile(str(raw_vcf)) as vf:
            for rec in vf:
                if not rec.alts:
                    continue
                dp = int(rec.info.get("DP", 0) or 0)
                ro = int(rec.info.get("RO", 0) or 0)
                ao_list = _parse_int_list(rec.info.get("AO"))
                qual = float(rec.qual) if rec.qual is not None else 0.0
                # Fallback to FORMAT sample fields if INFO missing
                if not ao_list and len(rec.samples) > 0:
                    s0 = rec.samples[0]
                    ao_list = _parse_int_list(s0.get("AO"))
                    if dp == 0:
                        dp = int(s0.get("DP", 0) or 0)
                    if ro == 0:
                        ro = int(s0.get("RO", 0) or 0)

                for alt_idx, alt_seq in enumerate(rec.alts):
                    if alt_seq is None or alt_seq == "*":
                        continue
                    ao = ao_list[alt_idx] if alt_idx < len(ao_list) else 0
                    vaf_dp = (ao / dp) if dp > 0 else 0.0
                    denom_ro = ro + ao
                    vaf_ro = (ao / denom_ro) if denom_ro > 0 else 0.0
                    vaf_diffs.append(abs(vaf_dp - vaf_ro))
                    c, p, r_n, a_n = left_normalize_variant(fa, rec.chrom, int(rec.pos), rec.ref, alt_seq)
                    if r_n == a_n:
                        continue
                    n_raw_total += 1
                    if qual <= 0.0 and ao <= 2 and vaf_dp < 0.015:
                        n_dropped_q0_ao2_lt15 += 1
                        continue
                    calls.append({
                        "chrom": c,
                        "pos": p,
                        "ref": r_n,
                        "alt": a_n,
                        "qual": round(qual, 4),
                        "af": round(vaf_dp, 6),
                        "af_ro": round(vaf_ro, 6),
                        "ao": int(ao),
                        "ro": int(ro),
                        "dp": int(dp),
                    })

        return {
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "n_calls_raw": n_raw_total,
            "n_calls_kept": len(calls),
            "n_dropped_q0_ao2_lt15pct": n_dropped_q0_ao2_lt15,
            "max_abs_vaf_dp_vs_ro_diff": round(max(vaf_diffs), 6) if vaf_diffs else 0.0,
            "mean_abs_vaf_dp_vs_ro_diff": round(float(np.mean(vaf_diffs)), 6) if vaf_diffs else 0.0,
            "calls": calls,
        }


def run_vardict_one(
    bam_path: Path,
    bed_path: Path,
    ref_fa: Path,
    sample_id: str,
    min_af: float = 0.01,
    min_ao: int = 2,
    threads: int = 1,
) -> dict[str, Any]:
    """Run VarDictJava 1.8.4 (-fisher -U) + var2vcf_valid.pl (-E -A) on one BAM."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="vd_") as td:
        raw_vcf = Path(td) / "vd.raw.vcf"
        cmd_vd = [
            str(VARDICT_BIN / "vardict-java"),
            "-G", str(ref_fa),
            "-f", str(min_af),
            "-r", str(min_ao),
            "-N", sample_id,
            "-b", str(bam_path),
            "-c", "1", "-S", "2", "-E", "3", "-g", "4",
            "-th", str(threads),
            "-fisher",
            "-U",
            str(bed_path),
        ]
        cmd_v2v = [
            str(VARDICT_BIN / "var2vcf_valid.pl"),
            "-N", sample_id,
            "-E",
            "-f", str(min_af),
            "-A",
        ]
        p1 = subprocess.Popen(cmd_vd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=VARDICT_ENV)
        with raw_vcf.open("wb") as out_f:
            p2 = subprocess.Popen(cmd_v2v, stdin=p1.stdout, stdout=out_f, stderr=subprocess.DEVNULL, env=VARDICT_ENV)
            assert p1.stdout is not None
            p1.stdout.close()
            r2 = p2.wait()
            r1 = p1.wait()
        if r1 != 0 or r2 != 0:
            raise RuntimeError(f"VarDictJava failed for {sample_id}: r1={r1}, r2={r2}")

        calls: list[dict[str, Any]] = []
        with pysam.FastaFile(str(ref_fa)) as fa, pysam.VariantFile(str(raw_vcf)) as vf:
            for rec in vf:
                if not rec.alts:
                    continue
                filt_keys = list(rec.filter.keys())
                is_pass = (len(filt_keys) == 0) or (filt_keys == ["PASS"])
                s0 = rec.samples[0] if len(rec.samples) > 0 else {}
                af_v = rec.info.get("AF")
                if af_v is None and "AF" in s0:
                    af_v = s0["AF"]
                if isinstance(af_v, tuple):
                    af_v = af_v[0]
                af_f = float(af_v) if af_v is not None else 0.0
                dp_v = rec.info.get("DP")
                if dp_v is None and "DP" in s0:
                    dp_v = s0["DP"]
                dp_i = int(dp_v or 0)
                vd_v = rec.info.get("VD")
                if vd_v is None and "VD" in s0:
                    vd_v = s0["VD"]
                vd_i = int(vd_v or 0)
                qual = float(rec.qual) if rec.qual is not None else 0.0
                mq_v = rec.info.get("MQ")
                mq_f = float(mq_v) if mq_v is not None else 0.0
                vtype = str(rec.info.get("TYPE", ""))

                for alt_seq in rec.alts:
                    if alt_seq is None or alt_seq.startswith("<"):
                        continue
                    c, p, r_n, a_n = left_normalize_variant(fa, rec.chrom, int(rec.pos), rec.ref, alt_seq)
                    if r_n == a_n:
                        continue
                    calls.append({
                        "chrom": c,
                        "pos": p,
                        "ref": r_n,
                        "alt": a_n,
                        "qual": round(qual, 4),
                        "af": round(af_f, 6),
                        "ao": vd_i,
                        "dp": dp_i,
                        "mq": round(mq_f, 2),
                        "is_pass": is_pass,
                        "filter": ";".join(filt_keys) if filt_keys else "PASS",
                        "vtype": vtype,
                    })

        return {
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "n_calls_raw": len(calls),
            "calls": calls,
        }


def run_lofreq_one(
    bam_path: Path,
    bed_path: Path,
    ref_fa: Path,
    threads: int = 2,
) -> dict[str, Any]:
    """Run LoFreq 2.1.5 (exact V3 parameters: indelqual --uniform 35, call-parallel -B --call-indels)."""
    t0 = time.perf_counter()
    ref_fai = Path(f"{ref_fa}.fai")
    with tempfile.TemporaryDirectory(prefix="lf_") as td:
        td_p = Path(td)
        iq_bam = td_p / "iq.bam"
        raw_vcf = td_p / "raw.vcf"
        reh_vcf = td_p / "reh.vcf"
        norm_vcf = td_p / "norm.vcf"
        subprocess.run(
            [str(CALLER_BIN / "lofreq"), "indelqual", "--uniform", "35", "-o", str(iq_bam), str(bam_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )
        subprocess.run(
            [str(CALLER_BIN / "samtools"), "index", str(iq_bam)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )
        subprocess.run(
            [
                str(CALLER_BIN / "lofreq"), "call-parallel", "--pp-threads", str(threads), "-B",
                "-f", str(ref_fa), "-l", str(bed_path), "--call-indels", "-o", str(raw_vcf), str(iq_bam),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )
        subprocess.run(
            [str(CALLER_BIN / "bcftools"), "reheader", "-f", str(ref_fai), "-o", str(reh_vcf), str(raw_vcf)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )
        subprocess.run(
            [str(CALLER_BIN / "bcftools"), "norm", "-m", "-any", "-f", str(ref_fa), "-Ov", "-o", str(norm_vcf), str(reh_vcf)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )
        calls = []
        with pysam.VariantFile(str(norm_vcf)) as vf:
            for r in vf:
                af = r.info.get("AF")
                af_v = float(af[0] if isinstance(af, tuple) else af) if af is not None else 0.0
                dp = int(r.info.get("DP", 0) or 0)
                calls.append({
                    "chrom": r.chrom,
                    "pos": int(r.pos),
                    "ref": r.ref.upper(),
                    "alt": r.alts[0].upper(),
                    "qual": round(float(r.qual or 0.0), 4),
                    "af": round(af_v, 6),
                    "dp": dp,
                })
        return {
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "n_calls_raw": len(calls),
            "calls": calls,
        }


def run_delly_modes_one(
    bam_path: Path,
    ref_fa: Path,
    truth_svs: list[dict],
) -> dict[str, Any]:
    """Run Delly v2.8.2 sr in BOTH default mode and relaxed mode (-r 1 -c 15), recording PASS and LowQual.

    Note: Delly v2.8.2 retired `delly call` in favor of `delly sr` (verified in Gate 0).
    """
    modes = {
        "delly_sr_default": [],
        "delly_sr_relaxed": ["-r", "1", "-c", "15"],
    }
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="dl_") as td:
        for mname, extra_args in modes.items():
            t0 = time.perf_counter()
            bcf_p = Path(td) / f"{mname}.bcf"
            subprocess.run(
                [str(CALLER_BIN / "delly"), "sr", *extra_args, "-g", str(ref_fa), "-o", str(bcf_p), str(bam_path)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
            )
            recs_all = []
            if bcf_p.exists() and bcf_p.stat().st_size > 0:
                with pysam.VariantFile(str(bcf_p)) as vf:
                    for r in vf:
                        filt = list(r.filter.keys())
                        is_pass = (len(filt) == 0) or (filt == ["PASS"])
                        chr2 = r.info.get("CHR2") or r.chrom
                        end_p = int(r.info.get("POS2") or r.stop or r.pos)
                        recs_all.append({
                            "chrom1": r.chrom,
                            "pos1": int(r.pos),
                            "chrom2": str(chr2),
                            "pos2": end_p,
                            "ct": str(r.info.get("CT", "")),
                            "svtype": str(r.info.get("SVTYPE", "")),
                            "is_pass": is_pass,
                            "filter": ";".join(filt) if filt else "PASS",
                            "pe": int(r.info.get("PE", 0) or 0),
                            "sr": int(r.info.get("SR", 0) or 0),
                            "mapq": int(r.info.get("MAPQ", 0) or 0),
                            "srq": round(float(r.info.get("SRQ", 0.0) or 0.0), 4),
                            "precise": bool("PRECISE" in r.info),
                        })

            def _match_truth(records: list[dict], check_ct: bool = True, tol_bp: int = 50) -> list[dict]:
                matched = []
                for sv in truth_svs:
                    c1, p1 = str(sv["chrom1"]), int(sv["pos1"])
                    c2, p2 = str(sv["chrom2"]), int(sv["pos2"])
                    ct = str(sv["conn_type"])
                    rev_ct = "to".join(ct.split("to")[::-1])
                    hit = None
                    for rc in records:
                        d_fwd = (rc["chrom1"] == c1 and rc["chrom2"] == c2 and abs(rc["pos1"] - p1) <= tol_bp and abs(rc["pos2"] - p2) <= tol_bp)
                        d_rev = (rc["chrom1"] == c2 and rc["chrom2"] == c1 and abs(rc["pos1"] - p2) <= tol_bp and abs(rc["pos2"] - p1) <= tol_bp)
                        if not (d_fwd or d_rev):
                            continue
                        if check_ct:
                            ct_ok = (rc["ct"] == ct) if d_fwd else (rc["ct"] == rev_ct)
                            if not ct_ok:
                                continue
                        hit = rc
                        break
                    matched.append({
                        "gene1": sv.get("gene1", ""),
                        "gene2": sv.get("gene2", ""),
                        "chrom1": c1,
                        "pos1": p1,
                        "chrom2": c2,
                        "pos2": p2,
                        "conn_type": ct,
                        "sv_class": sv.get("sv_class", ""),
                        "junction_af": sv.get("junction_af"),
                        "detected": hit is not None,
                        "matched_call": hit,
                    })
                return matched

            pass_recs = [r for r in recs_all if r["is_pass"]]
            out[mname] = {
                "wall_seconds": round(time.perf_counter() - t0, 2),
                "n_total_calls": len(recs_all),
                "n_pass_calls": len(pass_recs),
                "n_lowqual_calls": len(recs_all) - len(pass_recs),
                "pass_matched_strict_ct": _match_truth(pass_recs, check_ct=True, tol_bp=50),
                "all_matched_strict_ct": _match_truth(recs_all, check_ct=True, tol_bp=50),
                "all_matched_any_ct_250bp": _match_truth(recs_all, check_ct=False, tol_bp=250),
                "all_calls": recs_all[:100],
            }
    return out


def check_disk_guard(path: Path, min_free_gb: float = 25.0) -> None:
    """Enforce hard free-space floor on both WSL filesystem and Windows host E: drive."""
    path.mkdir(parents=True, exist_ok=True)
    for label, check_p in (("WSL_root", path), ("Host_E", Path("/mnt/e"))):
        if not check_p.exists():
            continue
        free_gb = shutil.disk_usage(check_p).free / (1024 ** 3)
        if free_gb < min_free_gb:
            raise RuntimeError(
                f"DISK GUARD TRIGGERED on {label} ({check_p}): "
                f"only {free_gb:.2f} GiB free < {min_free_gb:.1f} GiB floor. Aborting safely."
            )


def align_chunk_multiplexed_generic(
    chunk_tasks: list[dict],
    out_bam_dir: Path,
    aligner: str,
    threads: int = 8,
) -> float:
    """Single-pass multiplexed alignment (minimap2 or bwa-mem) + pysam demux + parallel sort/index."""
    out_bam_dir.mkdir(parents=True, exist_ok=True)
    needed = [t for t in chunk_tasks if not (out_bam_dir / f"{t['sample_id']}.bam.bai").exists()]
    if not needed:
        return 0.0
    check_disk_guard(out_bam_dir, min_free_gb=25.0)
    t0 = time.perf_counter()
    r1_cat = out_bam_dir / "_chunk_mux_R1.fastq.gz"
    r2_cat = out_bam_dir / "_chunk_mux_R2.fastq.gz"
    with r1_cat.open("wb") as f1, r2_cat.open("wb") as f2:
        for t in needed:
            sid = t["sample_id"]
            od = Path(t["out_dir"])
            with (od / f"{sid}.R1.fastq.gz").open("rb") as s1:
                shutil.copyfileobj(s1, f1, length=4 * 1024 * 1024)
            with (od / f"{sid}.R2.fastq.gz").open("rb") as s2:
                shutil.copyfileobj(s2, f2, length=4 * 1024 * 1024)

    if aligner == "minimap2":
        mmi = REF_DIR / "hg38_sr.mmi"
        cmd = [str(BIO_BIN / "minimap2"), "-ax", "sr", "-Y", "-t", str(threads), str(mmi), str(r1_cat), str(r2_cat)]
    elif aligner == "bwa_mem":
        cmd = [str(BIO_BIN / "bwa"), "mem", "-Y", "-t", str(threads), str(BWA_IDX_PREFIX), str(r1_cat), str(r2_cat)]
    else:
        raise ValueError(f"Unknown aligner: {aligner}")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=BIO_ENV)
    unsorted_handles: dict[str, pysam.AlignmentFile] = {}
    failed = False
    try:
        with pysam.AlignmentFile(proc.stdout, "r") as sam_in:
            hdr = sam_in.header.to_dict()
            for t in needed:
                sid = t["sample_id"]
                u_bam = out_bam_dir / f"{sid}.unsorted.bam"
                # Always use compressed BAM ('wb') to keep temp disk footprint <= 3 GB per 64-sample chunk
                unsorted_handles[sid] = pysam.AlignmentFile(str(u_bam), "wb", header=hdr)
            for rec in sam_in:
                sid = rec.query_name.rsplit("_", 1)[0]
                h = unsorted_handles.get(sid)
                if h is not None:
                    h.write(rec)
    except Exception:
        failed = True
        raise
    finally:
        for h in unsorted_handles.values():
            try:
                h.close()
            except Exception:
                pass
        ret = proc.wait()
        r1_cat.unlink(missing_ok=True)
        r2_cat.unlink(missing_ok=True)
        if failed or ret != 0:
            for t in needed:
                (out_bam_dir / f"{t['sample_id']}.unsorted.bam").unlink(missing_ok=True)
            if not failed and ret != 0:
                raise RuntimeError(f"{aligner} multiplexed pass exited {ret}")

    import concurrent.futures as cf

    def _sort_index(t: dict) -> None:
        sid = t["sample_id"]
        u_bam = out_bam_dir / f"{sid}.unsorted.bam"
        s_bam = out_bam_dir / f"{sid}.bam"
        subprocess.run([str(BIO_BIN / "samtools"), "sort", "-@", "2", "-o", str(s_bam), str(u_bam)], check=True, env=BIO_ENV)
        subprocess.run([str(BIO_BIN / "samtools"), "index", str(s_bam)], check=True, env=BIO_ENV)
        u_bam.unlink(missing_ok=True)

    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_sort_index, needed))
    return round(time.perf_counter() - t0, 2)
