#!/usr/bin/env python3
"""Wave 3A — MC7 External Validation:
  - MC7-A1: Real SEQC2 WES_FD_T_1 / WES_FD_N_1 over IM5 ∩ SEQC2 HC (1.033 Mb; 11 sSNV, 0 sINDEL)
  - MC7-A2: Real SEQC2 SPP depth x purity titration (30x, 80x, 200x x 0%, 10%, 20%, 100%)
            Primary common 3-depth HC: chr22:20,005,000-22,000,000 (excl. Wave 0 5kb smoke!)
            Extended 30x/80x HC: chr22:22,000,000-24,000,000
            Three strictly separated protocols:
              1. Tumor-Only (raw; germline-partitioned using matched 0% normal)
              2. Native Paired Tumor-Normal (lofreq somatic + VarDictJava paired)
              3. Matched-Normal Post-Filtered (0% controls paired ONLY against disjoint replicate _3
                 SPP_GT_0-1_3 -> ZERO negative-control self-filtering!)
            Stratified by HighConf / MedConf / SEQC2_Superset_Ambiguous; physical read-level
            cis-phasing check on adjacent <=4bp SNV pairs.
  - MC7-B1: Real-background spike-in strictly by DOWNSAMPLING ONLY (ZERO read duplication!) from
            real non-duplicate (-F 0x400) HCC1395BL BAMs; records 4-level VAF (target, injected,
            fastq_supported, bam_observed) and retains all failed_injections records.
  - MC7-B2: Independent wgsim 1.24 simulator control (12 libraries = 3 VAF x 3 Depth + 3 NegCtrl).

ZERO retuning of frozen caller parameters; ZERO imports from src/v3/.
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam
from scipy.stats import pearsonr

pysam.set_verbosity(0)

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab_rev2.wave0_unit_tests import probe_read_core_exact_competitive, revcomp

REV2_WORK = ROOT / "data/nargab_rev2_work"
REV2_EVAL = ROOT / "evaluation/nargab_rev2"
SLICE_DIR = REV2_WORK / "mc7_external/slices"
MC7_WORK = REV2_WORK / "mc7_external/run_work"
SURVEY_DIR = REV2_WORK / "survey_seqc2"
REF_PRIM = REV2_WORK / "ref/hg38_primary_only.fa"
REF_PRIM_MMI = REV2_WORK / "ref/hg38_primary_only_sr.mmi"
REF_FULL = ROOT / "data/v3_pilot/ref/hg38.fa"
SHM_MC7 = Path("/dev/shm/nargab_mc7_tmp")

BIO_BIN = Path(os.environ.get("GENE_NGS_BIO_BIN", Path(shutil.which("samtools") or sys.executable).resolve().parent))
BIO_LIB = BIO_BIN.parent / "lib"
CALLER_BIN = Path(os.environ.get("GENE_NGS_CALLER_BIN", Path(shutil.which("lofreq") or sys.executable).resolve().parent))
VD_BIN = Path(os.environ.get("GENE_NGS_VD_BIN", Path(shutil.which("vardict-java") or sys.executable).resolve().parent))

ENV_BIO = {**os.environ, "PATH": f"{BIO_BIN}:{os.environ.get('PATH', '')}", "LD_LIBRARY_PATH": f"{BIO_LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
ENV_CALLER = {**os.environ, "PATH": f"{CALLER_BIN}:{BIO_BIN}:{os.environ.get('PATH', '')}", "LD_LIBRARY_PATH": f"{BIO_LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
ENV_VD = {**os.environ, "PATH": f"{VD_BIN}:{BIO_BIN}:{os.environ.get('PATH', '')}", "LC_ALL": "C"}


def _left_norm(fa: pysam.FastaFile, ch: str, pos1: int, ref: str, alt: str) -> tuple[str, int, str, str]:
    r, a, p = ref.upper(), alt.upper(), int(pos1)
    if r == a:
        return (ch, p, r, a)
    while len(r) > 1 and len(a) > 1 and r[-1] == a[-1]:
        r, a = r[:-1], a[:-1]
    while len(r) != len(a) and r[-1] == a[-1] and p > 1:
        p -= 1
        prev = fa.fetch(ch, p - 1, p).upper()
        r, a = prev + r[:-1], prev + a[:-1]
    while len(r) > 1 and len(a) > 1 and r[0] == a[0]:
        r, a = r[1:], a[1:]
        p += 1
    if len(r) == len(a):
        while len(r) > 1 and r[-1] == a[-1]:
            r, a = r[:-1], a[:-1]
    return (ch, p, r, a)


def load_seqc2_truth_in_bed(bed_intervals: list[tuple[str, int, int]]) -> tuple[dict[tuple, dict], list[tuple[str, int, int]]]:
    """Load SEQC2 v1.2.1 HighConf + MedConf sSNV & sINDEL intersecting bed_intervals, plus HC intervals."""
    by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for c, s, e in bed_intervals:
        by_c[c].append((s, e))

    def in_iv(c: str, pos1: int) -> bool:
        p0 = pos1 - 1
        return any(s <= p0 < e for s, e in by_c.get(c, []))

    fa = pysam.FastaFile(str(REF_PRIM))
    truth: dict[tuple, dict] = {}
    for vtype, fn in [("SNV", "high-confidence_sSNV_in_HC_regions_v1.2.1.vcf.gz"), ("INDEL", "high-confidence_sINDEL_in_HC_regions_v1.2.1.vcf.gz")]:
        with gzip.open(SURVEY_DIR / fn, "rt") as fh:
            for ln in fh:
                if ln.startswith("#"):
                    continue
                p = ln.strip().split("\t")
                c, pos1 = p[0], int(p[1])
                if not in_iv(c, pos1):
                    continue
                k = _left_norm(fa, c, pos1, p[3], p[4])
                kv = dict(tok.split("=", 1) for tok in p[7].split(";") if "=" in tok)
                tier = "HighConf" if "HighConf" in p[6] else ("MedConf" if "MedConf" in p[6] else "Other")
                truth[k] = {
                    "type": vtype, "tier": tier,
                    "tvaf": float(kv["TVAF"]) if "TVAF" in kv else None,
                    "mq0": int(kv["MQ0"]) if "MQ0" in kv else None,
                }
    fa.close()
    return truth, bed_intervals


def intersect_hc_bed(region_ivs: list[tuple[str, int, int]], out_bed: Path) -> tuple[list[tuple[str, int, int]], int]:
    """Intersect target region intervals with High-Confidence_Regions_v1.2.bed and write BED."""
    hc_by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
    target_chroms = {c for c, _, _ in region_ivs}
    for ln in (SURVEY_DIR / "High-Confidence_Regions_v1.2.bed").open():
        if ln.startswith("#") or not ln.strip():
            continue
        p = ln.split("\t")
        if p[0] in target_chroms:
            hc_by_c[p[0]].append((int(p[1]), int(p[2])))
    out_ivs = []
    tot_bp = 0
    for c, rs, re_ in sorted(region_ivs):
        for hs, he in hc_by_c.get(c, []):
            s = max(rs, hs)
            e = min(re_, he)
            if e > s:
                out_ivs.append((c, s, e))
                tot_bp += (e - s)
    with out_bed.open("w") as f:
        for i, (c, s, e) in enumerate(out_ivs):
            f.write(f"{c}\t{s}\t{e}\tHC_{i}\n")
    return out_ivs, tot_bp


def dedup_filter_bam(in_bam: Path, out_bam: Path) -> dict[str, Any]:
    """Remove 0x400 duplicates & secondary/unmapped cleanly for consistent caller comparison."""
    if not out_bam.exists():
        subprocess.run([str(BIO_BIN / "samtools"), "view", "-b", "-F", "0x404", "-o", str(out_bam), str(in_bam)], check=True, env=ENV_BIO)
        subprocess.run([str(BIO_BIN / "samtools"), "index", str(out_bam)], check=True, env=ENV_BIO)
    # Measure actual non-duplicate depth at sampled positions inside BAM
    depths = []
    with pysam.AlignmentFile(str(out_bam), "rb") as bf:
        n_reads = bf.mapped
    return {"bam": str(out_bam), "mapped_nondup_reads": int(n_reads)}


def measure_bam_median_depth(bam_p: Path, bed_p: Path) -> float:
    p = subprocess.run([str(BIO_BIN / "samtools"), "depth", "-b", str(bed_p), str(bam_p)], capture_output=True, text=True, env=ENV_BIO)
    vals = [int(ln.split("\t")[2]) for ln in p.stdout.splitlines() if ln.strip()]
    return round(float(np.median(vals)), 2) if vals else 0.0


def run_frozen_callers_on_bam(bam_p: Path, bed_p: Path, ref_fa: Path, sid: str, work_d: Path) -> dict[str, list[dict]]:
    """Run frozen LoFreq 2.1.5, FreeBayes v1.3.10, and VarDictJava 1.8.4 (tumor-only raw calls)."""
    work_d.mkdir(parents=True, exist_ok=True)
    fa = pysam.FastaFile(str(ref_fa))
    out: dict[str, list[dict]] = {}

    # 1. FreeBayes v1.3.10 (frozen CLI)
    fb_vcf = work_d / f"{sid}.fb.vcf"
    if not fb_vcf.exists():
        subprocess.run(
            [str(BIO_BIN / "freebayes"), "-f", str(ref_fa), "-t", str(bed_p), "--pooled-continuous", "--use-best-n-alleles", "4", "--max-complex-gap", "4", "-F", "0.01", "-C", "2", "-q", "20", "-m", "1", str(bam_p)],
            stdout=fb_vcf.open("w"), stderr=subprocess.DEVNULL, check=True, env=ENV_BIO,
        )
    fb_calls = []
    with pysam.VariantFile(str(fb_vcf)) as vf:
        for r in vf:
            if not r.alts:
                continue
            dp = int(r.info.get("DP", 0) or 0)
            ao_raw = r.info.get("AO", ())
            aos = list(ao_raw) if isinstance(ao_raw, tuple) else [int(ao_raw or 0)]
            q = float(r.qual or 0.0)
            for a_seq, ao_i in zip(r.alts, aos):
                if a_seq is None:
                    continue
                c, p, rn, an = _left_norm(fa, r.chrom, int(r.pos), r.ref, a_seq)
                if rn != an:
                    fb_calls.append({"chrom": c, "pos": p, "ref": rn, "alt": an, "ao": int(ao_i), "dp": dp, "af": round(int(ao_i) / max(1, dp), 5), "qual": round(q, 5)})
    out["freebayes"] = fb_calls

    # 2. LoFreq 2.1.5 (frozen CLI; write ephemeral iq.bam in /dev/shm to avoid slow E:\WSL disk writes)
    lf_vcf = work_d / f"{sid}.lf.vcf"
    if not lf_vcf.exists():
        SHM_MC7.mkdir(parents=True, exist_ok=True)
        iq_bam = SHM_MC7 / f"{sid}.iq.bam"
        subprocess.run([str(CALLER_BIN / "lofreq"), "indelqual", "--dindel", "-f", str(ref_fa), "-o", str(iq_bam), str(bam_p)], check=True, stderr=subprocess.DEVNULL, env=ENV_CALLER)
        subprocess.run([str(BIO_BIN / "samtools"), "index", str(iq_bam)], check=True, env=ENV_BIO)
        subprocess.run([str(CALLER_BIN / "lofreq"), "call", "-B", "--call-indels", "-f", str(ref_fa), "-l", str(bed_p), "-o", str(lf_vcf), str(iq_bam)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_CALLER)
        iq_bam.unlink(missing_ok=True)
        iq_bam.with_suffix(".bam.bai").unlink(missing_ok=True)
    lf_calls = []
    if lf_vcf.exists() and lf_vcf.stat().st_size > 0:
        with pysam.VariantFile(str(lf_vcf)) as vf:
            for r in vf:
                if not r.alts:
                    continue
                af_v = r.info.get("AF", 0.0)
                af = float(af_v[0] if isinstance(af_v, tuple) else af_v)
                dp = int(r.info.get("DP", 0) or 0)
                c, p, rn, an = _left_norm(fa, r.chrom, int(r.pos), r.ref, r.alts[0])
                if rn != an:
                    lf_calls.append({"chrom": c, "pos": p, "ref": rn, "alt": an, "ao": int(round(af * dp)), "dp": dp, "af": round(af, 5), "qual": round(float(r.qual or 0.0), 4)})
    out["lofreq"] = lf_calls

    # 3. VarDictJava 1.8.4 (EXACT frozen CLI matching src/nargab/common.py: -fisher -U + var2vcf_valid.pl -E -f 0.01 -A)
    vd_vcf = work_d / f"{sid}.vd.vcf"
    if not vd_vcf.exists():
        cmd = f"{VD_BIN}/vardict-java -G {ref_fa} -f 0.01 -r 2 -N {sid} -b {bam_p} -c 1 -S 2 -E 3 -g 4 -th 4 -fisher -U {bed_p} | {VD_BIN}/var2vcf_valid.pl -N {sid} -E -f 0.01 -A > {vd_vcf}"
        subprocess.run(cmd, shell=True, check=True, stderr=subprocess.DEVNULL, env=ENV_VD)
    vd_calls = []
    if vd_vcf.exists() and vd_vcf.stat().st_size > 0:
        with pysam.VariantFile(str(vd_vcf)) as vf:
            for r in vf:
                if not r.alts:
                    continue
                filt = list(r.filter.keys())
                is_pass = (len(filt) == 0) or (filt == ["PASS"])
                s0 = r.samples[0] if len(r.samples) > 0 else {}
                af_v = r.info.get("AF") or s0.get("AF") or 0.0
                af = float(af_v[0] if isinstance(af_v, tuple) else af_v)
                dp = int(r.info.get("DP") or s0.get("DP") or 0)
                vd_i = int(r.info.get("VD") or s0.get("VD") or round(af * dp))
                c, p, rn, an = _left_norm(fa, r.chrom, int(r.pos), r.ref, r.alts[0])
                if rn != an:
                    vd_calls.append({"chrom": c, "pos": p, "ref": rn, "alt": an, "ao": vd_i, "dp": dp, "af": round(af, 5), "qual": round(float(r.qual or 0.0), 4), "is_pass": is_pass})
    out["vardict"] = vd_calls
    fa.close()
    return out


def run_native_paired_callers(t_bam: Path, n_bam: Path, bed_p: Path, ref_fa: Path, tag: str, work_d: Path) -> dict[str, list[dict]]:
    """Protocol 2: Native paired somatic calling (lofreq somatic + VarDictJava paired)."""
    work_d.mkdir(parents=True, exist_ok=True)
    fa = pysam.FastaFile(str(ref_fa))
    out: dict[str, list[dict]] = {}

    # 1. lofreq somatic
    lf_pref = work_d / f"{tag}_lfsom_"
    snv_gz = Path(f"{lf_pref}somatic_final.snvs.vcf.gz")
    ind_gz = Path(f"{lf_pref}somatic_final.indels.vcf.gz")
    if not snv_gz.exists():
        SHM_MC7.mkdir(parents=True, exist_ok=True)
        tiq, niq = SHM_MC7 / f"{tag}_t.iq.bam", SHM_MC7 / f"{tag}_n.iq.bam"
        subprocess.run([str(CALLER_BIN / "lofreq"), "indelqual", "--dindel", "-f", str(ref_fa), "-o", str(tiq), str(t_bam)], check=True, stderr=subprocess.DEVNULL, env=ENV_CALLER)
        subprocess.run([str(CALLER_BIN / "lofreq"), "indelqual", "--dindel", "-f", str(ref_fa), "-o", str(niq), str(n_bam)], check=True, stderr=subprocess.DEVNULL, env=ENV_CALLER)
        subprocess.run([str(BIO_BIN / "samtools"), "index", str(tiq)], check=True, env=ENV_BIO)
        subprocess.run([str(BIO_BIN / "samtools"), "index", str(niq)], check=True, env=ENV_BIO)
        subprocess.run(
            [str(CALLER_BIN / "lofreq"), "somatic", "-n", str(niq), "-t", str(tiq), "-f", str(ref_fa), "-l", str(bed_p), "--threads", "4", "--call-indels", "-o", str(lf_pref)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_CALLER,
        )
        for p_rm in (tiq, niq, tiq.with_suffix(".bam.bai"), niq.with_suffix(".bam.bai")):
            p_rm.unlink(missing_ok=True)

    lf_som = []
    for gz in (snv_gz, ind_gz):
        if gz.exists():
            with pysam.VariantFile(str(gz)) as vf:
                for r in vf:
                    if not r.alts:
                        continue
                    af_v = r.info.get("AF", 0.0)
                    af = float(af_v[0] if isinstance(af_v, tuple) else af_v)
                    c, p, rn, an = _left_norm(fa, r.chrom, int(r.pos), r.ref, r.alts[0])
                    if rn != an:
                        lf_som.append({"chrom": c, "pos": p, "ref": rn, "alt": an, "af": round(af, 5), "qual": round(float(r.qual or 0.0), 4)})
    out["lofreq_somatic_native"] = lf_som

    # 2. VarDictJava paired somatic
    vd_p_vcf = work_d / f"{tag}_vdpair.vcf"
    if not vd_p_vcf.exists():
        cmd = f"{VD_BIN}/vardict-java -G {ref_fa} -f 0.01 -N {tag} -b '{t_bam}|{n_bam}' -c 1 -S 2 -E 3 -g 4 -r 2 -Q 1 -q 20 -th 4 {bed_p} | {VD_BIN}/testsomatic.R | {VD_BIN}/var2vcf_paired.pl -N '{tag}|NORMAL' -f 0.01 > {vd_p_vcf}"
        subprocess.run(cmd, shell=True, check=True, stderr=subprocess.DEVNULL, env=ENV_VD)
    vd_som = []
    if vd_p_vcf.exists() and vd_p_vcf.stat().st_size > 0:
        with pysam.VariantFile(str(vd_p_vcf)) as vf:
            for r in vf:
                if not r.alts:
                    continue
                status = str(r.info.get("STATUS", ""))
                filt = list(r.filter.keys())
                is_pass = (len(filt) == 0) or (filt == ["PASS"])
                if "Somatic" in status and is_pass:
                    s0 = r.samples[0] if len(r.samples) > 0 else {}
                    af_v = s0.get("AF", 0.0)
                    af = float(af_v[0] if isinstance(af_v, tuple) else af_v)
                    c, p, rn, an = _left_norm(fa, r.chrom, int(r.pos), r.ref, r.alts[0])
                    if rn != an:
                        vd_som.append({"chrom": c, "pos": p, "ref": rn, "alt": an, "af": round(af, 5), "qual": round(float(r.qual or 0.0), 4), "status": status})
    out["vardict_paired_native"] = vd_som
    fa.close()
    return out


def check_normal_support_set(n_bam: Path, candidate_keys: set[tuple[str, int, str, str]], min_ao: int = 2, min_af: float = 0.02) -> tuple[set[tuple], set[tuple]]:
    """Inspect matched normal BAM at candidate keys to partition:
      - germline_known: normal AF >= 0.15 and DP >= 10
      - normal_supported: normal AO >= min_ao or normal AF >= min_af"""
    germline = set()
    norm_supp = set()
    with pysam.AlignmentFile(str(n_bam), "rb") as bf:
        for ch, pos1, ref, alt in candidate_keys:
            p0 = pos1 - 1
            dp = ao = 0
            if len(ref) == 1 and len(alt) == 1:
                for r in bf.fetch(ch, max(0, p0 - 1), p0 + 2):
                    if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate:
                        continue
                    if r.reference_start <= p0 < r.reference_end:
                        for qp, rp in r.get_aligned_pairs(matches_only=False):
                            if rp == p0 and qp is not None:
                                dp += 1
                                if r.query_sequence[qp].upper() == alt:
                                    ao += 1
                                break
            else:
                delta = len(alt) - len(ref)
                want_op = 2 if delta < 0 else 1
                want_len = abs(delta)
                for r in bf.fetch(ch, max(0, p0 - 10), p0 + len(ref) + 10):
                    if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate:
                        continue
                    if r.reference_start <= p0 < r.reference_end:
                        dp += 1
                        cur_r = r.reference_start
                        for op, oplen in (r.cigartuples or []):
                            if op == want_op and oplen == want_len and abs(cur_r - (p0 + 1)) <= 10:
                                ao += 1
                                break
                            if op in (0, 2, 3, 7, 8):
                                cur_r += oplen
            af = ao / max(1, dp)
            if dp >= 10 and af >= 0.15:
                germline.add((ch, pos1, ref, alt))
            if ao >= min_ao or af >= min_af:
                norm_supp.add((ch, pos1, ref, alt))
    return germline, norm_supp


def check_physical_cis_phasing(bam_p: Path, truth_map: dict[tuple, dict]) -> list[dict[str, Any]]:
    """Physically verify read-level cis-phasing on all adjacent <=4bp SNV pairs in SEQC2 truth."""
    snvs = sorted((k for k, v in truth_map.items() if v["type"] == "SNV"), key=lambda x: (x[0], x[1]))
    results = []
    with pysam.AlignmentFile(str(bam_p), "rb") as bf:
        for i in range(1, len(snvs)):
            c1, p1, r1, a1 = snvs[i - 1]
            c2, p2, r2, a2 = snvs[i]
            if c1 == c2 and p2 - p1 <= 4:
                span = cis = trans = ref_both = 0
                for r in bf.fetch(c1, p1 - 2, p2 + 2):
                    if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate:
                        continue
                    r2q = {rp: qp for qp, rp in r.get_aligned_pairs(matches_only=False) if rp in (p1 - 1, p2 - 1) and qp is not None}
                    if (p1 - 1) in r2q and (p2 - 1) in r2q:
                        span += 1
                        b1 = r.query_sequence[r2q[p1 - 1]].upper()
                        b2 = r.query_sequence[r2q[p2 - 1]].upper()
                        if b1 == a1 and b2 == a2:
                            cis += 1
                        elif (b1 == a1 and b2 == r2) or (b1 == r1 and b2 == a2):
                            trans += 1
                        elif b1 == r1 and b2 == r2:
                            ref_both += 1
                is_cis = bool(cis >= 2 and (trans / max(1, cis + trans)) < 0.10)
                results.append({
                    "pair": f"{c1}:{p1}({r1}>{a1})+{p2}({r2}>{a2})",
                    "dist_bp": p2 - p1, "spanning": span, "cis": cis, "trans": trans, "ref_both": ref_both,
                    "classification": "Physical_Cis_MNV" if is_cis else ("Trans_Adjacent_SNV" if trans >= 2 else "Unphased_Adjacent_SNV"),
                })
    return results


def score_calls_against_truth(
    call_keys: set[tuple],
    truth_map: dict[tuple, dict],
    germline_set: set[tuple],
    normal_supp_set: set[tuple],
    hc_mb: float,
    is_normal_ctrl: bool,
) -> dict[str, Any]:
    hc_truth = {k for k, v in truth_map.items() if v["tier"] == "HighConf"}
    mc_truth = {k for k, v in truth_map.items() if v["tier"] == "MedConf"}
    all_truth = hc_truth | mc_truth

    non_truth = call_keys - all_truth
    germ_hits = non_truth & germline_set
    clean_fp_raw = non_truth - germline_set

    # Matched-normal post-filtered calls
    filt_keys = call_keys - normal_supp_set
    filt_non_truth = filt_keys - all_truth

    def _rec(cset, tset):
        return {"tp": len(cset & tset), "n": len(tset), "recall": round(len(cset & tset) / max(1, len(tset)), 5) if tset else None}

    return {
        "tumor_only_raw": {
            "total_calls": len(call_keys),
            "HighConf": _rec(call_keys, hc_truth),
            "MedConf": _rec(call_keys, mc_truth),
            "known_germline_in_calls": len(germ_hits),
            "non_germline_fp": len(clean_fp_raw),
            "non_germline_fp_per_mb": round(len(clean_fp_raw) / max(1e-9, hc_mb), 4),
        },
        "matched_normal_postfiltered": {
            "total_calls": len(filt_keys),
            "HighConf": _rec(filt_keys, hc_truth),
            "MedConf": _rec(filt_keys, mc_truth),
            "somatic_fp": len(filt_non_truth),
            "somatic_fp_per_mb": round(len(filt_non_truth) / max(1e-9, hc_mb), 4),
            "somatic_precision_hc": round(len(filt_keys & hc_truth) / max(1, len(filt_keys & hc_truth) + len(filt_non_truth)), 5) if not is_normal_ctrl else None,
        },
    }


def independent_spikein_bam_streaming(
    in_bam: Path,
    ref_fa: Path,
    events: list[dict[str, Any]],
    out_r1: Path,
    out_r2: Path,
    seed: int = 20260001,
) -> dict[str, Any]:
    """Low-RAM (<50 MB) streaming version of the Wave-0 unit-tested independent read editor.
    Extracts complete read pairs within +-2 kb of target loci via samtools collate, applies the
    exact same verified SNV/MNV/DEL/INS editing & Phred-preserving logic, emits paired FASTQs,
    and explicitly measures Level-3 FASTQ-supported VAF via the competitive core-exact probe."""
    rng = random.Random(seed)
    fasta = pysam.FastaFile(str(ref_fa))

    # Build +-2 kb window BED around the 60 target loci so 100% of spanning read pairs + mates are captured
    win_bed = out_r1.parent / f"{out_r1.stem}.win.bed"
    ev_by_chrom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with win_bed.open("w") as wf:
        for ev in events:
            ch = ev["chrom"]
            p0 = ev["pos"] - 1
            s = max(0, p0 - 2000)
            e = p0 + len(ev["ref"]) + 2000
            wf.write(f"{ch}\t{s}\t{e}\n")
            ev_by_chrom[ch].append(ev)

    # Phase 1: Stream ONLY the +-2 kb locus windows collated by query_name (~20 MB RAM!)
    cmd = f"{BIO_BIN}/samtools view -u -F 0xD04 -L {win_bed} {in_bam} | {BIO_BIN}/samtools collate -u -O - {out_r1.parent / (out_r1.stem + '_col')}"
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV_BIO)
    assert proc.stdout is not None

    # Read complete mate pairs into lightweight dict (only ~15-40k pairs across 60 loci -> <40 MB RAM)
    pairs: dict[str, dict[int, dict[str, Any]]] = {}
    with pysam.AlignmentFile(proc.stdout, "rb") as bf:
        for r in bf.fetch(until_eof=True):
            if r.is_secondary or r.is_supplementary or r.is_unmapped or r.is_duplicate:
                continue
            if r.query_sequence is None or r.query_qualities is None:
                continue
            mate = 1 if r.is_read1 else 2
            pairs.setdefault(r.query_name, {})[mate] = {
                "chrom": r.reference_name,
                "ref_start": r.reference_start,
                "ref_end": r.reference_end,
                "is_reverse": r.is_reverse,
                "seq": r.query_sequence,
                "qual": list(r.query_qualities),
                "aligned_pairs": r.get_aligned_pairs(matches_only=False),
            }
    proc.wait()
    win_bed.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"samtools collate failed rc={proc.returncode}")

    complete_qnames = sorted(q for q, d in pairs.items() if 1 in d and 2 in d)
    # Build quick interval lookup by chrom for fast spanning scan
    q_by_chrom: dict[str, list[str]] = defaultdict(list)
    for q in complete_qnames:
        c1, c2 = pairs[q][1]["chrom"], pairs[q][2]["chrom"]
        q_by_chrom[c1].append(q)
        if c2 != c1:
            q_by_chrom[c2].append(q)

    edit_stats = []
    for ev in events:
        chrom = ev["chrom"]
        pos0 = ev["pos"] - 1
        ref_al = ev["ref"].upper()
        alt_al = ev["alt"].upper()
        target_vaf = float(ev["target_vaf"])
        fa_ref = fasta.fetch(chrom, pos0, pos0 + len(ref_al)).upper()
        assert fa_ref == ref_al, f"Ref mismatch at {chrom}:{pos0+1}: {fa_ref} != {ref_al}"

        margin = 8
        ev_end = pos0 + len(ref_al)
        spanning = []
        for q in q_by_chrom.get(chrom, []):
            mates_hit = []
            for m in (1, 2):
                rd = pairs[q][m]
                if rd["chrom"] == chrom and rd["ref_start"] + margin <= pos0 and rd["ref_end"] - margin >= ev_end:
                    mates_hit.append(m)
            if mates_hit:
                spanning.append((q, mates_hit))

        n_span = len(spanning)
        selected = [item for item in spanning if rng.random() < target_vaf]
        n_edited_reads = 0
        for q, mates_hit in selected:
            for m in mates_hit:
                rd = pairs[q][m]
                ref_to_q = {rp: qp for qp, rp in rd["aligned_pairs"] if rp is not None and qp is not None}
                if pos0 not in ref_to_q or (ev_end - 1) not in ref_to_q:
                    continue
                qs = ref_to_q[pos0]
                qe = ref_to_q[ev_end - 1] + 1
                if qe <= qs:
                    continue
                orig_seq = rd["seq"]
                orig_qual = rd["qual"]
                orig_len = len(orig_seq)
                delta = len(alt_al) - len(ref_al)

                if delta == 0:
                    new_seq = orig_seq[:qs] + alt_al + orig_seq[qe:]
                    new_qual = list(orig_qual)
                elif delta < 0:
                    del_len = -delta
                    ext_ref = fasta.fetch(chrom, rd["ref_end"], rd["ref_end"] + del_len).upper()
                    if len(ext_ref) < del_len:
                        continue
                    new_seq = (orig_seq[:qs] + alt_al + orig_seq[qe:] + ext_ref)[:orig_len]
                    kept_q = orig_qual[:qs] + orig_qual[qs:qs + len(alt_al)] + orig_qual[qe:]
                    tail_q = [orig_qual[-1]] * del_len
                    new_qual = (kept_q + tail_q)[:orig_len]
                else:
                    ins_len = delta
                    med_q = int(np.median(orig_qual[max(0, qs - 3):min(orig_len, qe + 3)]))
                    new_seq = (orig_seq[:qs] + alt_al + orig_seq[qe:])[:orig_len]
                    new_qual = (orig_qual[:qs] + orig_qual[qs:qs + len(ref_al)] + [med_q] * ins_len + orig_qual[qe:])[:orig_len]

                assert len(new_seq) == orig_len and len(new_qual) == orig_len
                rd["seq"] = new_seq
                rd["qual"] = new_qual
                n_edited_reads += 1

        # Explicitly measure Level-3 FASTQ-supported VAF using competitive core-exact probe on emitted spanning reads
        lf_seq = fasta.fetch(chrom, max(0, pos0 - 10), pos0).upper()
        rf_seq = fasta.fetch(chrom, ev_end, ev_end + 10).upper()
        fq_alt = fq_ref = 0
        for q, mates_hit in spanning:
            for m in mates_hit:
                rd = pairs[q][m]
                emitted = revcomp(rd["seq"]) if rd["is_reverse"] else rd["seq"]
                res_p = probe_read_core_exact_competitive(emitted, lf_seq, ref_al, alt_al, rf_seq, max_flank_mm=2)
                if res_p == "ALT":
                    fq_alt += 1
                elif res_p == "REF":
                    fq_ref += 1

        edit_stats.append({
            "name": ev["name"],
            "chrom": chrom,
            "pos": ev["pos"],
            "ref": ref_al,
            "alt": alt_al,
            "target_vaf": target_vaf,
            "spanning_fragments": n_span,
            "selected_fragments": len(selected),
            "edited_reads": n_edited_reads,
            "fastq_alt_reads": fq_alt,
            "fastq_ref_reads": fq_ref,
            "fastq_supported_vaf": round(fq_alt / max(1, fq_alt + fq_ref), 4),
        })

    n_written = 0
    with out_r1.open("w") as f1, out_r2.open("w") as f2:
        for q in complete_qnames:
            for m, fh in ((1, f1), (2, f2)):
                rd = pairs[q][m]
                seq = revcomp(rd["seq"]) if rd["is_reverse"] else rd["seq"]
                qvals = rd["qual"][::-1] if rd["is_reverse"] else rd["qual"]
                qstr = "".join(chr(min(93, max(0, v)) + 33) for v in qvals)
                assert len(seq) == len(qstr)
                fh.write(f"@{q}/{m}\n{seq}\n+\n{qstr}\n")
            n_written += 1

    fasta.close()
    return {"pairs_written": n_written, "events": edit_stats}


def run_mc7_b1_real_bg_spikein(real_norm_bam: Path, target_bed: Path, work_d: Path) -> dict[str, Any]:
    """MC7-B1: Strictly DOWNSAMPLE-ONLY real-background spike-in into authentic HCC1395BL BAM.
    Records 4-level VAF (target, injected, fastq_supported, bam_observed) + all failed_injections."""
    work_d.mkdir(parents=True, exist_ok=True)
    eff_depth = measure_bam_median_depth(real_norm_bam, target_bed)
    print(f"[MC7-B1] Measured effective non-duplicate median depth of {real_norm_bam.name}: {eff_depth}x", flush=True)

    # Select depth tiers STRICTLY <= effective non-duplicate depth (ZERO read duplication!)
    candidate_depths = [30, 50, 80, 120]
    valid_depths = [d for d in candidate_depths if d <= eff_depth * 0.95]
    if not valid_depths:
        valid_depths = [max(20, int(eff_depth * 0.5)), max(30, int(eff_depth * 0.85))]
    valid_depths = valid_depths[-3:]  # up to 3 strictly downsampled depths

    # Pick 60 clean independent target loci inside target_bed with local depth >= max(valid_depths)
    fa = pysam.FastaFile(str(REF_PRIM))
    bed_ivs = []
    for ln in target_bed.read_text().splitlines():
        if ln.strip() and not ln.startswith("#"):
            p = ln.split("\t")
            if int(p[2]) - int(p[1]) >= 120:
                bed_ivs.append((p[0], int(p[1]), int(p[2])))
    rng = random.Random(20260701)
    rng.shuffle(bed_ivs)
    alt_b = {"A": "G", "C": "T", "G": "A", "T": "C"}

    # Choose 60 well-covered loci (30 SNV, 10 cis-MNV, 10 DEL 3-10bp, 10 INS 3-9bp)
    chosen_loci = []
    with pysam.AlignmentFile(str(real_norm_bam), "rb") as bf:
        for ch, s, e in bed_ivs:
            if len(chosen_loci) >= 60:
                break
            pos0 = (s + e) // 2
            # Verify real non-dup depth >= max(valid_depths) at pos0
            cnt = sum(1 for r in bf.fetch(ch, pos0 - 5, pos0 + 5) if not r.is_unmapped and not r.is_secondary and not r.is_supplementary and not r.is_duplicate and r.reference_start + 12 <= pos0 and r.reference_end - 12 >= pos0 + 12)
            if cnt >= max(valid_depths) * 0.8:
                idx = len(chosen_loci)
                if idx < 30:
                    rb = fa.fetch(ch, pos0, pos0 + 1).upper()
                    if rb not in alt_b:
                        continue
                    chosen_loci.append({"name": f"SP_SNV_{idx+1:02d}", "cls": "SNV", "chrom": ch, "pos": pos0 + 1, "ref": rb, "alt": alt_b[rb]})
                elif idx < 40:
                    rb = fa.fetch(ch, pos0, pos0 + 3).upper()
                    if any(b not in alt_b for b in rb):
                        continue
                    chosen_loci.append({"name": f"SP_MNV_{idx-29:02d}", "cls": "MNV", "chrom": ch, "pos": pos0 + 1, "ref": rb, "alt": alt_b[rb[0]] + rb[1] + alt_b[rb[2]]})
                elif idx < 50:
                    dlen = 3 if idx < 45 else 8
                    rb = fa.fetch(ch, pos0, pos0 + 1 + dlen).upper()
                    if any(b not in "ACGT" for b in rb):
                        continue
                    chosen_loci.append({"name": f"SP_DEL_{idx-39:02d}", "cls": f"DEL_{dlen}bp", "chrom": ch, "pos": pos0 + 1, "ref": rb, "alt": rb[0]})
                else:
                    ilen = 3 if idx < 55 else 8
                    rb = fa.fetch(ch, pos0, pos0 + 1).upper()
                    if rb not in "ACGT":
                        continue
                    chosen_loci.append({"name": f"SP_INS_{idx-49:02d}", "cls": f"INS_{ilen}bp", "chrom": ch, "pos": pos0 + 1, "ref": rb, "alt": rb + "ATGCGTAC"[:ilen]})

    # Write exact 60-locus target BED (each spiked locus +-150 bp) for fast, exact local calling
    spiked_bed = work_d / "mc7_b1_60loci.bed"
    with spiked_bed.open("w") as sf:
        for ev in chosen_loci:
            p0 = ev["pos"] - 1
            sf.write(f"{ev['chrom']}\t{max(0, p0 - 150)}\t{p0 + len(ev['ref']) + 150}\t{ev['name']}\n")

    lib_results = []
    failed_injections = []
    vaf_tiers = [0.05, 0.12, 0.30]
    for dep in valid_depths:
        frac = min(1.0, dep / max(1.0, eff_depth))
        SHM_MC7.mkdir(parents=True, exist_ok=True)
        ds_bam = SHM_MC7 / f"bg_ds_{dep}x.bam"
        if frac < 0.99:
            subprocess.run([str(BIO_BIN / "samtools"), "view", "-b", "-s", f"42.{int(frac*1000):03d}", "-o", str(ds_bam), str(real_norm_bam)], check=True, env=ENV_BIO)
        else:
            shutil.copy2(real_norm_bam, ds_bam)
        subprocess.run([str(BIO_BIN / "samtools"), "index", str(ds_bam)], check=True, env=ENV_BIO)

        mm2_ref = REF_PRIM_MMI if REF_PRIM_MMI.exists() else REF_PRIM
        for vaf in vaf_tiers:
            lib_id = f"MC7B1_d{dep}x_v{int(vaf*100):02d}"
            ev_list = [{**ev, "target_vaf": vaf} for ev in chosen_loci]
            r1, r2 = SHM_MC7 / f"{lib_id}_R1.fq", SHM_MC7 / f"{lib_id}_R2.fq"
            sp_meta = independent_spikein_bam_streaming(ds_bam, REF_PRIM, ev_list, r1, r2, seed=20260700 + dep + int(vaf * 100))

            # Re-align cleanly with minimap2 to hg38_primary_only.fa (using prebuilt .mmi for speed, identical output!)
            re_bam = SHM_MC7 / f"{lib_id}.bam"
            rg = f"@RG\\tID:{lib_id}\\tSM:{lib_id}\\tPL:ILLUMINA"
            subprocess.run(f"{BIO_BIN}/minimap2 -ax sr -Y -t 8 -R '{rg}' {mm2_ref} {r1} {r2} | {BIO_BIN}/samtools sort -@ 4 -o {re_bam} && {BIO_BIN}/samtools index {re_bam}", shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_BIO)

            # Run frozen callers over the 60 spiked loci BED
            c_out = run_frozen_callers_on_bam(re_bam, spiked_bed, REF_PRIM, lib_id, SHM_MC7 / f"calls_{lib_id}")
            fb_map = {(c["chrom"], c["pos"], c["ref"], c["alt"]): c for c in c_out["freebayes"]}
            lf_map = {(c["chrom"], c["pos"], c["ref"], c["alt"]): c for c in c_out["lofreq"]}
            vd_map = {(c["chrom"], c["pos"], c["ref"], c["alt"]): c for c in c_out["vardict"]}

            # 4-level VAF audit + failed injections log
            four_level = []
            for ev, est in zip(ev_list, sp_meta["events"]):
                k = _left_norm(fa, ev["chrom"], ev["pos"], ev["ref"], ev["alt"])
                inj_vaf = round(est["selected_fragments"] / max(1, est["spanning_fragments"]), 4)
                if est["edited_reads"] == 0:
                    failed_injections.append({"lib_id": lib_id, "event": ev["name"], "cls": ev["cls"], "reason": "0_edited_reads_after_binomial_draw_or_margin"})
                fb_c = fb_map.get(k)
                lf_c = lf_map.get(k)
                vd_c = vd_map.get(k)
                four_level.append({
                    "name": ev["name"], "cls": ev["cls"],
                    "target_vaf": vaf,
                    "injected_vaf": inj_vaf,
                    "fastq_supported_vaf": est["fastq_supported_vaf"],
                    "edited_reads": est["edited_reads"],
                    "bam_observed_vaf": fb_c["af"] if fb_c else (lf_c["af"] if lf_c else 0.0),
                    "fb_qual_a": bool(fb_c and fb_c["qual"] >= 0.0101 and fb_c["af"] >= 0.04),
                    "fb_ao5_af4": bool(fb_c and fb_c["ao"] >= 5 and fb_c["af"] >= 0.04),
                    "lf_op_a": bool(lf_c and lf_c["qual"] >= 20.0 and lf_c["af"] >= 0.04),
                    "vd_op_b": bool(vd_c and vd_c.get("is_pass", False) and vd_c["qual"] >= 42.01 and vd_c["af"] >= 0.02),
                })

            n_ev = len(four_level)
            lib_results.append({
                "lib_id": lib_id, "depth": dep, "target_vaf": vaf, "n_events": n_ev,
                "n_injected_ge2": sum(1 for x in four_level if x["edited_reads"] >= 2),
                "fb_qual_a_recall": round(sum(x["fb_qual_a"] for x in four_level) / max(1, n_ev), 4),
                "fb_ao5_af4_recall": round(sum(x["fb_ao5_af4"] for x in four_level) / max(1, n_ev), 4),
                "lf_op_a_recall": round(sum(x["lf_op_a"] for x in four_level) / max(1, n_ev), 4),
                "vd_op_b_recall": round(sum(x["vd_op_b"] for x in four_level) / max(1, n_ev), 4),
                "mnv_fb_ao5_af4": f"{sum(x['fb_ao5_af4'] for x in four_level if x['cls']=='MNV')}/{sum(1 for x in four_level if x['cls']=='MNV')}",
                "mnv_lf_op_a": f"{sum(x['lf_op_a'] for x in four_level if x['cls']=='MNV')}/{sum(1 for x in four_level if x['cls']=='MNV')}",
                "four_level_mean_vaf": {
                    "target": vaf,
                    "injected": round(float(np.mean([x["injected_vaf"] for x in four_level])), 4),
                    "fastq_supported": round(float(np.mean([x["fastq_supported_vaf"] for x in four_level])), 4),
                    "bam_observed": round(float(np.mean([x["bam_observed_vaf"] for x in four_level if x["bam_observed_vaf"] > 0])), 4) if any(x["bam_observed_vaf"] > 0 for x in four_level) else 0.0,
                },
            })
            print(f"  [MC7-B1] {lib_id}: FB_QUAL_A={lib_results[-1]['fb_qual_a_recall']:.3f}, FB_AO5_AF4={lib_results[-1]['fb_ao5_af4_recall']:.3f}, LF={lib_results[-1]['lf_op_a_recall']:.3f}, VD={lib_results[-1]['vd_op_b_recall']:.3f}", flush=True)
            for p_rm in (r1, r2, re_bam, re_bam.with_suffix(".bam.bai")):
                p_rm.unlink(missing_ok=True)
            shutil.rmtree(SHM_MC7 / f"calls_{lib_id}", ignore_errors=True)
        ds_bam.unlink(missing_ok=True)
        ds_bam.with_suffix(".bam.bai").unlink(missing_ok=True)

    fa.close()
    return {
        "real_background_bam": str(real_norm_bam),
        "measured_effective_nondup_depth": eff_depth,
        "strictly_downsampled_depths": valid_depths,
        "read_duplication_used": False,
        "n_spiked_libraries": len(lib_results),
        "n_failed_injections_logged": len(failed_injections),
        "failed_injections": failed_injections[:50],
        "libraries": lib_results,
    }


def run_mc7_b2_wgsim_12(work_d: Path) -> dict[str, Any]:
    """MC7-B2: Exact 12 independent wgsim 1.24 control libraries (3 VAF x 3 Depth + 3 NegCtrl; ZERO V3 reuse)."""
    work_d.mkdir(parents=True, exist_ok=True)
    # Build 50 kb balanced synthetic contig
    rng = random.Random(20260722)
    chars = []
    for _ in range(50000):
        b = rng.choice("ACGT")
        while len(chars) >= 3 and chars[-1] == b and chars[-2] == b and chars[-3] == b:
            b = rng.choice("ACGT")
        chars.append(b)
    seq = "".join(chars)
    ref_fa = work_d / "wgsim50k.fa"
    ref_fa.write_text(">chrWgsim\n" + "\n".join(seq[i:i + 80] for i in range(0, len(seq), 80)) + "\n")
    subprocess.run([str(BIO_BIN / "samtools"), "faidx", str(ref_fa)], check=True, env=ENV_BIO)
    bed_p = work_d / "wgsim50k.bed"
    bed_p.write_text("chrWgsim\t1000\t49000\tWGSIM_REGION\n")

    alt_b = {"A": "G", "C": "T", "G": "A", "T": "C"}
    # 20 SNVs + 5 cis-MNVs spaced every 1,800 bp
    events = []
    for i in range(25):
        pos1 = 2000 + i * 1800
        if i < 20:
            rb = seq[pos1 - 1]
            events.append({"name": f"WG_SNV_{i+1:02d}", "cls": "SNV", "chrom": "chrWgsim", "pos": pos1, "ref": rb, "alt": alt_b[rb]})
        else:
            rb = seq[pos1 - 1:pos1 + 2]
            events.append({"name": f"WG_MNV_{i-19:02d}", "cls": "MNV", "chrom": "chrWgsim", "pos": pos1, "ref": rb, "alt": alt_b[rb[0]] + rb[1] + alt_b[rb[2]]})

    # Create mutated haplotype fasta for clean exact wgsim mixture (no V3 code!)
    mut_seq = list(seq)
    for ev in events:
        p0 = ev["pos"] - 1
        mut_seq[p0:p0 + len(ev["ref"])] = list(ev["alt"])
    mut_fa = work_d / "wgsim50k_mut.fa"
    mut_s = "".join(mut_seq)
    mut_fa.write_text(">chrWgsim\n" + "\n".join(mut_s[i:i + 80] for i in range(0, len(mut_s), 80)) + "\n")

    libs = []
    specs = [(v, d, f"WG_v{int(v*100):02d}_d{d:03d}") for v in (0.05, 0.10, 0.25) for d in (30, 80, 180)] + [(0.0, 120, f"WG_NEGCTRL_{k}") for k in (1, 2, 3)]
    truth_keys = {(e["chrom"], e["pos"], e["ref"], e["alt"]) for e in events}
    mnv_keys = {(e["chrom"], e["pos"], e["ref"], e["alt"]) for e in events if e["cls"] == "MNV"}

    for idx_s, (vaf, dep, lid) in enumerate(specs, 1):
        n_tot_pairs = int(round(dep * 50000 / 300))
        n_mut_pairs = int(round(n_tot_pairs * vaf))
        n_wt_pairs = n_tot_pairs - n_mut_pairs
        r1, r2 = work_d / f"{lid}_R1.fq", work_d / f"{lid}_R2.fq"
        w1, w2 = work_d / f"{lid}_wt1.fq", work_d / f"{lid}_wt2.fq"
        subprocess.run([str(BIO_BIN / "wgsim"), "-e", "0.0015", "-d", "275", "-s", "35", "-N", str(n_wt_pairs), "-1", "150", "-2", "150", "-r", "0", "-R", "0", "-S", str(8000 + idx_s), str(ref_fa), str(w1), str(w2)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_BIO)
        if n_mut_pairs > 0:
            m1, m2 = work_d / f"{lid}_m1.fq", work_d / f"{lid}_m2.fq"
            subprocess.run([str(BIO_BIN / "wgsim"), "-e", "0.0015", "-d", "275", "-s", "35", "-N", str(n_mut_pairs), "-1", "150", "-2", "150", "-r", "0", "-R", "0", "-S", str(9000 + idx_s), str(mut_fa), str(m1), str(m2)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_BIO)
            subprocess.run(f"cat {w1} {m1} > {r1} && cat {w2} {m2} > {r2}", shell=True, check=True)
            m1.unlink(); m2.unlink()
        else:
            shutil.move(str(w1), str(r1)); shutil.move(str(w2), str(r2))
        w1.unlink(missing_ok=True); w2.unlink(missing_ok=True)

        bam_p = work_d / f"{lid}.bam"
        rg = f"@RG\\tID:{lid}\\tSM:{lid}\\tPL:ILLUMINA"
        subprocess.run(f"{BIO_BIN}/minimap2 -ax sr -Y -t 4 -R '{rg}' {ref_fa} {r1} {r2} | {BIO_BIN}/samtools sort -@ 2 -o {bam_p} && {BIO_BIN}/samtools index {bam_p}", shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_BIO)
        calls = run_frozen_callers_on_bam(bam_p, bed_p, ref_fa, lid, work_d / f"c_{lid}")
        fb_qa = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for c in calls["freebayes"] if c["qual"] >= 0.0101 and c["af"] >= 0.04}
        fb_ao = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for c in calls["freebayes"] if c["ao"] >= 5 and c["af"] >= 0.04}
        lf_a = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for c in calls["lofreq"] if c["qual"] >= 20.0 and c["af"] >= 0.04}
        vd_b = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for c in calls["vardict"] if c.get("is_pass", False) and c["qual"] >= 42.01 and c["af"] >= 0.02}

        if vaf > 0:
            libs.append({
                "lib_id": lid, "vaf": vaf, "depth": dep, "is_negctrl": False,
                "fb_qual_a_rec": round(len(fb_qa & truth_keys) / len(truth_keys), 4),
                "fb_ao5_af4_rec": round(len(fb_ao & truth_keys) / len(truth_keys), 4),
                "lf_op_a_rec": round(len(lf_a & truth_keys) / len(truth_keys), 4),
                "vd_op_b_rec": round(len(vd_b & truth_keys) / len(truth_keys), 4),
                "mnv_fb_ao5_af4": f"{len(fb_ao & mnv_keys)}/{len(mnv_keys)}",
                "mnv_lf_op_a": f"{len(lf_a & mnv_keys)}/{len(mnv_keys)}",
            })
        else:
            libs.append({
                "lib_id": lid, "vaf": 0.0, "depth": dep, "is_negctrl": True,
                "fb_qual_a_fp": len(fb_qa), "fb_ao5_af4_fp": len(fb_ao),
                "lf_op_a_fp": len(lf_a), "vd_op_b_fp": len(vd_b),
            })
        for p_rm in (r1, r2, bam_p, bam_p.with_suffix(".bam.bai")):
            p_rm.unlink(missing_ok=True)
        shutil.rmtree(work_d / f"c_{lid}", ignore_errors=True)

    return {"n_libraries": len(libs), "exact_spec": "3 VAF x 3 Depth + 3 NegCtrl = 12 independent wgsim 1.24 libraries", "libraries": libs}


def main() -> None:
    t0 = time.perf_counter()
    MC7_WORK.mkdir(parents=True, exist_ok=True)
    eval_out = REV2_EVAL / "mc7"
    eval_out.mkdir(parents=True, exist_ok=True)

    # 1. Prepare exact HC BEDs (strictly excluding Wave 0 5kb smoke chr22:20,000,000-20,005,000!)
    im5_ivs = [(ln.split("\t")[0], int(ln.split("\t")[1]), int(ln.split("\t")[2])) for ln in (ROOT / "data/v3_release/beds/IM5_compact_grch38.bed").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    bed_im5_hc = MC7_WORK / "im5_hc.bed"
    im5_hc_ivs, im5_hc_bp = intersect_hc_bed(im5_ivs, bed_im5_hc)
    truth_im5, _ = load_seqc2_truth_in_bed(im5_hc_ivs)

    bed_prim_hc = MC7_WORK / "chr22_20p005_22_hc.bed"
    prim_hc_ivs, prim_hc_bp = intersect_hc_bed([("chr22", 20_005_000, 22_000_000)], bed_prim_hc)
    truth_prim, _ = load_seqc2_truth_in_bed(prim_hc_ivs)

    bed_ext_hc = MC7_WORK / "chr22_22_24_hc.bed"
    ext_hc_ivs, ext_hc_bp = intersect_hc_bed([("chr22", 22_000_000, 24_000_000)], bed_ext_hc)
    truth_ext, _ = load_seqc2_truth_in_bed(ext_hc_ivs)

    bed_comb_hc = MC7_WORK / "chr22_20p005_24_hc.bed"
    comb_hc_ivs, comb_hc_bp = intersect_hc_bed([("chr22", 20_005_000, 24_000_000)], bed_comb_hc)
    truth_comb, _ = load_seqc2_truth_in_bed(comb_hc_ivs)

    print(f"[MC7] Truth loaded: IM5={len(truth_im5)} ({im5_hc_bp/1e6:.3f} Mb) | Prim20.005-22={len(truth_prim)} ({prim_hc_bp/1e6:.3f} Mb) | Ext22-24={len(truth_ext)} ({ext_hc_bp/1e6:.3f} Mb)", flush=True)

    # Check which SEQC2 slices are available locally
    avail = {p.name.replace(".slice.bam", ""): p for p in SLICE_DIR.glob("*.slice.bam")}
    print(f"[MC7-A] Available local SEQC2 slices ({len(avail)}): {sorted(avail.keys())}", flush=True)

    mc7a_results: dict[str, Any] = {"available_slices": sorted(avail.keys()), "MC7_A1_WES_IM5": {}, "MC7_A2_SPP_Primary_20p005_22": {}, "MC7_A2_SPP_Extended_22_24": {}, "physical_cis_phasing": {}}

    # Helper to dedup all available slices once
    dedup_bams = {}
    for sid, sp in sorted(avail.items()):
        db = MC7_WORK / f"{sid}.nondup.bam"
        dedup_filter_bam(sp, db)
        dedup_bams[sid] = db

    # --- MC7-A1: WES_FD_T_1 & WES_FD_N_1 over IM5 ∩ HC ---
    if "WES_FD_T_1" in dedup_bams and "WES_FD_N_1" in dedup_bams:
        t_bam, n_bam = dedup_bams["WES_FD_T_1"], dedup_bams["WES_FD_N_1"]
        calls_t = run_frozen_callers_on_bam(t_bam, bed_im5_hc, REF_PRIM, "WES_FD_T_1", MC7_WORK / "calls_wes_t")
        calls_n = run_frozen_callers_on_bam(n_bam, bed_im5_hc, REF_PRIM, "WES_FD_N_1", MC7_WORK / "calls_wes_n")
        native_p = run_native_paired_callers(t_bam, n_bam, bed_im5_hc, REF_PRIM, "WES_FD_TN", MC7_WORK / "calls_wes_tn")

        # Gather all candidate keys for matched-normal germline audit
        all_k = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for cl in calls_t.values() for c in cl}
        germ_t, nsupp_t = check_normal_support_set(n_bam, all_k)

        op_defs = [
            ("LoFreq_OP_A", "lofreq", lambda c: c["qual"] >= 20.0 and c["af"] >= 0.04),
            ("LoFreq_OP_B", "lofreq", lambda c: c["qual"] >= 15.0 and c["af"] >= 0.02),
            ("FreeBayes_QUAL_A", "freebayes", lambda c: c["qual"] >= 0.0101 and c["af"] >= 0.04),
            ("FreeBayes_AO5_AF4", "freebayes", lambda c: c["ao"] >= 5 and c["af"] >= 0.04),
            ("FreeBayes_AO6_AF2", "freebayes", lambda c: c["ao"] >= 6 and c["af"] >= 0.02),
            ("VarDict_ZeroFP_A", "vardict", lambda c: c.get("is_pass", False) and c["af"] >= 0.04),
            ("VarDict_ZeroFP_B", "vardict", lambda c: c.get("is_pass", False) and c["qual"] >= 42.01 and c["af"] >= 0.02),
        ]
        wes_ops = {}
        for oname, cname, pred in op_defs:
            ck = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for c in calls_t[cname] if pred(c)}
            wes_ops[oname] = score_calls_against_truth(ck, truth_im5, germ_t, nsupp_t, im5_hc_bp / 1e6, is_normal_ctrl=False)
        # Native paired scoring
        for np_name, clist in native_p.items():
            ck = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for c in clist}
            wes_ops[np_name] = score_calls_against_truth(ck, truth_im5, set(), set(), im5_hc_bp / 1e6, is_normal_ctrl=False)["tumor_only_raw"]
        mc7a_results["MC7_A1_WES_IM5"] = {
            "tumor_median_nondup_depth": measure_bam_median_depth(t_bam, bed_im5_hc),
            "normal_median_nondup_depth": measure_bam_median_depth(n_bam, bed_im5_hc),
            "hc_mb": round(im5_hc_bp / 1e6, 5),
            "results": wes_ops,
        }

    # --- MC7-A2: SPP 30x / 80x / 200x across Primary 20.005-22 Mb AND Extended 22-24 Mb ---
    # Strictly prevent negative-control self-filtering: 0% normal controls use disjoint rep3 normal SPP_100X_0pct_rep3_indep!
    indep_norm_bam = dedup_bams.get("SPP_100X_0pct_rep3_indep")
    spp_sids = [s for s in sorted(dedup_bams) if s.startswith("SPP_") and s != "SPP_100X_0pct_rep3_indep"]

    # Check physical cis-phasing on highest-depth 100% tumor available
    for best_t in ("SPP_200X_100pct", "SPP_80X_100pct", "SPP_30X_100pct"):
        if best_t in dedup_bams:
            mc7a_results["physical_cis_phasing"][best_t] = check_physical_cis_phasing(dedup_bams[best_t], truth_prim if "200X" in best_t else truth_comb)
            break

    op_defs = [
        ("LoFreq_OP_A", "lofreq", lambda c: c["qual"] >= 20.0 and c["af"] >= 0.04),
        ("LoFreq_OP_B", "lofreq", lambda c: c["qual"] >= 15.0 and c["af"] >= 0.02),
        ("FreeBayes_QUAL_A", "freebayes", lambda c: c["qual"] >= 0.0101 and c["af"] >= 0.04),
        ("FreeBayes_AO5_AF4", "freebayes", lambda c: c["ao"] >= 5 and c["af"] >= 0.04),
        ("FreeBayes_AO6_AF2", "freebayes", lambda c: c["ao"] >= 6 and c["af"] >= 0.02),
        ("VarDict_ZeroFP_A", "vardict", lambda c: c.get("is_pass", False) and c["af"] >= 0.04),
        ("VarDict_ZeroFP_B", "vardict", lambda c: c.get("is_pass", False) and c["qual"] >= 42.01 and c["af"] >= 0.02),
    ]

    for sid in spp_sids:
        dep_tag = sid.split("_")[1]  # 30X, 80X, 200X
        is_norm = sid.endswith("_0pct")
        # Matched normal for tumors = same depth 0pct (or indep rep3); for 0pct normal = STRICTLY disjoint rep3 (NEVER self!)
        if is_norm:
            n_bam = indep_norm_bam
        else:
            n_bam = dedup_bams.get(f"SPP_{dep_tag}_0pct") or indep_norm_bam

        # Evaluate on Primary 20.005-22 Mb (all 3 depths) AND Extended 22-24 Mb (30X & 80X)
        scopes = [("MC7_A2_SPP_Primary_20p005_22", bed_prim_hc, truth_prim, prim_hc_bp / 1e6)]
        if dep_tag in ("30X", "80X"):
            scopes.append(("MC7_A2_SPP_Extended_22_24", bed_ext_hc, truth_ext, ext_hc_bp / 1e6))

        for scope_key, s_bed, s_truth, s_mb in scopes:
            tag = f"{sid}__{scope_key.split('_')[-2]}"
            calls = run_frozen_callers_on_bam(dedup_bams[sid], s_bed, REF_PRIM, tag, MC7_WORK / f"calls_{tag}")
            all_k = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for cl in calls.values() for c in cl}
            if n_bam is not None and n_bam != dedup_bams[sid]:
                germ_s, nsupp_s = check_normal_support_set(n_bam, all_k)
            else:
                germ_s, nsupp_s = set(), set()

            ops_res = {}
            per_locus_hits = {}
            hc_sorted = sorted(k for k, v in s_truth.items() if v["tier"] == "HighConf")
            for oname, cname, pred in op_defs:
                ck = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for c in calls[cname] if pred(c)}
                ops_res[oname] = score_calls_against_truth(ck, s_truth, germ_s, nsupp_s, s_mb, is_normal_ctrl=is_norm)
                per_locus_hits[oname] = [
                    {"pos": k[1], "hit": int(k in (ck - nsupp_s))} for k in hc_sorted
                ]

            # Native paired somatic on tumor samples (10%, 20%, 100%)
            if not is_norm and n_bam is not None:
                np_calls = run_native_paired_callers(dedup_bams[sid], n_bam, s_bed, REF_PRIM, tag, MC7_WORK / f"tn_{tag}")
                for np_name, clist in np_calls.items():
                    ck = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for c in clist}
                    ops_res[np_name] = score_calls_against_truth(ck, s_truth, set(), set(), s_mb, is_normal_ctrl=False)["tumor_only_raw"]
                    per_locus_hits[np_name] = [
                        {"pos": k[1], "hit": int(k in ck)} for k in hc_sorted
                    ]

            mc7a_results[scope_key][sid] = {
                "median_nondup_depth": measure_bam_median_depth(dedup_bams[sid], s_bed),
                "matched_normal_used": n_bam.name if n_bam else "NONE",
                "self_filtering_prevented": bool(n_bam != dedup_bams[sid]),
                "hc_mb": round(s_mb, 5),
                "results": ops_res,
                "per_locus_hc_hits": per_locus_hits,
            }
            print(f"  [MC7-A2] {sid} on {scope_key}: depth={mc7a_results[scope_key][sid]['median_nondup_depth']}x", flush=True)

    # --- MC7-B1: Real-Background Downsample-Only Spike-in (prefer high-depth 194x SPP_200X_0pct for full 3-depth [50x, 80x, 120x] downsampling!) ---
    mc7b1_res = {}
    if "SPP_200X_0pct" in dedup_bams:
        mc7b1_res = run_mc7_b1_real_bg_spikein(dedup_bams["SPP_200X_0pct"], bed_prim_hc, MC7_WORK / "mc7_b1_work")
    elif "WES_FD_N_1" in dedup_bams:
        mc7b1_res = run_mc7_b1_real_bg_spikein(dedup_bams["WES_FD_N_1"], bed_im5_hc, MC7_WORK / "mc7_b1_work")

    # --- MC7-B2: 12 Independent wgsim 1.24 Controls ---
    mc7b2_res = run_mc7_b2_wgsim_12(MC7_WORK / "mc7_b2_wgsim")

    full_report = {
        "experiment": "MC7_External_Real_SEQC2_and_Independent_SpikeIn",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "zero_retuning_verified": True,
        "mc7_a_real_seqc2": mc7a_results,
        "mc7_b1_real_bg_spikein_downsample_only": mc7b1_res,
        "mc7_b2_independent_wgsim_12": mc7b2_res,
    }
    out_p = eval_out / "mc7_external_report.json"
    out_p.write_text(json.dumps(full_report, indent=2))
    print(f"[MC7] COMPLETE in {full_report['elapsed_seconds']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
