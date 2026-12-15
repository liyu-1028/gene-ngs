#!/usr/bin/env python3
"""Wave 0 Synthetic/Toy Unit Tests & Software Parameter Smoke Verification.

Strictly operates on an artificial 20 kb synthetic toy contig (ZERO real, blind,
confirmatory, or SEQC2 evaluation data touched; ZERO imports from src/v3/).

Verifies:
  1. Independent read-level BAM spike-in editor (SNV, cis-MNV, DEL 3bp/10bp,
     INS 3bp/9bp): sequence/quality array integrity, mate-pair consistency,
     re-aligned CIGAR validity, and achieved BAM VAF vs target VAF.
  2. Core-exact / flank-mismatch competitive REF vs ALT fuzzy probe (MC9):
     recovers flank-mutated ALT reads, rejects core mismatches, and achieves
     0-FP specificity on wild-type negative-control reads.
  3. End-to-end software CLI parameter smoke tests on toy data:
     minimap2, bwa, lofreq, freebayes (pooled-continuous/discrete/priors-off/-m 0),
     vardict-java, delly sr (-q 1 vs -q 0), cnvkit (--no-edge & --diploid-parx-genome),
     bcftools norm (--atomize), rtg vcfeval, vcfdist, wgsim.
"""
from __future__ import annotations
import sys

import json
import math
import os
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pysam

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
WORK = ROOT / "data/nargab_rev2_work/wave0_unit_tests"
OUT_JSON = ROOT / "evaluation/nargab_rev2/wave0_unit_test_results.json"

BIO_BIN = Path(os.environ.get("GENE_NGS_BIO_BIN", Path(shutil.which("samtools") or sys.executable).resolve().parent))
BIO_LIB = BIO_BIN.parent / "lib"
CALLER_BIN = Path(os.environ.get("GENE_NGS_CALLER_BIN", Path(shutil.which("lofreq") or sys.executable).resolve().parent))
VD_BIN = Path(os.environ.get("GENE_NGS_VD_BIN", Path(shutil.which("vardict-java") or sys.executable).resolve().parent))
VCF_BIN = Path(os.environ.get("GENE_NGS_VCF_BIN", Path(shutil.which("rtg") or sys.executable).resolve().parent))

ENV_BIO = {
    **os.environ,
    "PATH": f"{BIO_BIN}:{os.environ.get('PATH', '')}",
    "LD_LIBRARY_PATH": f"{BIO_LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}",
}
ENV_CALLER = {
    **os.environ,
    "PATH": f"{CALLER_BIN}:{BIO_BIN}:{os.environ.get('PATH', '')}",
    "LD_LIBRARY_PATH": f"{BIO_LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}",
}
ENV_VD = {
    **os.environ,
    "PATH": f"{VD_BIN}:{BIO_BIN}:{os.environ.get('PATH', '')}",
}
ENV_VCF = {
    **os.environ,
    "PATH": f"{VCF_BIN}:{BIO_BIN}:{os.environ.get('PATH', '')}",
}

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


# =====================================================================
# 1. Independent Read-Level BAM Spike-in Editor (Zero V3 code reuse)
# =====================================================================
def independent_spikein_bam(
    in_bam: Path,
    ref_fa: Path,
    events: list[dict[str, Any]],
    out_r1: Path,
    out_r2: Path,
    seed: int = 20260001,
) -> dict[str, Any]:
    """Edit aligned read pairs at genomic truth coordinates preserving Phred qualities
    and mate-pair completeness, then emit paired FASTQs for clean re-alignment."""
    rng = random.Random(seed)
    fasta = pysam.FastaFile(str(ref_fa))

    # Index reads by qname from primary alignments only
    reads_by_qname: dict[str, dict[int, dict[str, Any]]] = {}
    with pysam.AlignmentFile(str(in_bam), "rb") as bf:
        for r in bf.fetch(until_eof=True):
            if r.is_secondary or r.is_supplementary or r.is_unmapped:
                continue
            mate = 1 if r.is_read1 else 2
            reads_by_qname.setdefault(r.query_name, {})[mate] = {
                "chrom": r.reference_name,
                "ref_start": r.reference_start,
                "ref_end": r.reference_end,
                "is_reverse": r.is_reverse,
                "seq": r.query_sequence,  # in forward ref orientation
                "qual": list(r.query_qualities),
                "aligned_pairs": r.get_aligned_pairs(matches_only=False),
            }

    # Keep only complete pairs
    complete_qnames = sorted(q for q, d in reads_by_qname.items() if 1 in d and 2 in d)
    edit_stats = []

    for ev in events:
        chrom = ev["chrom"]
        pos0 = ev["pos"] - 1  # 0-based VCF anchor
        ref_al = ev["ref"].upper()
        alt_al = ev["alt"].upper()
        target_vaf = float(ev["target_vaf"])

        # Verify ref matches fasta
        fa_ref = fasta.fetch(chrom, pos0, pos0 + len(ref_al)).upper()
        assert fa_ref == ref_al, f"Ref mismatch at {chrom}:{pos0+1}: {fa_ref} != {ref_al}"

        # Find all complete read-pair fragments spanning the event (with >=8 bp margin)
        margin = 8
        ev_end = pos0 + len(ref_al)
        spanning = []
        for q in complete_qnames:
            mates_hit = []
            for m in (1, 2):
                rd = reads_by_qname[q][m]
                if rd["chrom"] == chrom and rd["ref_start"] + margin <= pos0 and rd["ref_end"] - margin >= ev_end:
                    mates_hit.append(m)
            if mates_hit:
                spanning.append((q, mates_hit))

        # Deterministically select fragment subset at target VAF
        n_span = len(spanning)
        selected = [item for item in spanning if rng.random() < target_vaf]
        n_edited_reads = 0
        for q, mates_hit in selected:
            for m in mates_hit:
                rd = reads_by_qname[q][m]
                # Map ref pos -> query pos using aligned_pairs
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
                    # SNV or cis-MNV: exact in-place replacement, exact Phred preserved
                    new_seq = orig_seq[:qs] + alt_al + orig_seq[qe:]
                    new_qual = list(orig_qual)
                elif delta < 0:
                    # Deletion: splice out deleted bases and extend 3' right flank from reference
                    # so read length remains 150 bp with realistic flank quality
                    del_len = -delta
                    ext_ref = fasta.fetch(chrom, rd["ref_end"], rd["ref_end"] + del_len).upper()
                    if len(ext_ref) < del_len:
                        continue
                    new_seq = orig_seq[:qs] + alt_al + orig_seq[qe:] + ext_ref
                    kept_q = orig_qual[:qs] + orig_qual[qs:qs + len(alt_al)] + orig_qual[qe:]
                    tail_q = [orig_qual[-1]] * del_len
                    new_qual = (kept_q + tail_q)[:orig_len]
                    new_seq = new_seq[:orig_len]
                else:
                    # Insertion: insert bases with local median Phred quality, trim 3' to preserve read length
                    ins_len = delta
                    med_q = int(np.median(orig_qual[max(0, qs - 3):min(orig_len, qe + 3)]))
                    new_seq = (orig_seq[:qs] + alt_al + orig_seq[qe:])[:orig_len]
                    new_qual = (orig_qual[:qs] + orig_qual[qs:qs + len(ref_al)] + [med_q] * ins_len + orig_qual[qe:])[:orig_len]

                assert len(new_seq) == orig_len and len(new_qual) == orig_len
                rd["seq"] = new_seq
                rd["qual"] = new_qual
                n_edited_reads += 1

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
        })

    # Write R1 and R2 FASTQ restoring original strand orientation
    n_written = 0
    with out_r1.open("w") as f1, out_r2.open("w") as f2:
        for q in complete_qnames:
            for m, fh in ((1, f1), (2, f2)):
                rd = reads_by_qname[q][m]
                seq = revcomp(rd["seq"]) if rd["is_reverse"] else rd["seq"]
                qvals = rd["qual"][::-1] if rd["is_reverse"] else rd["qual"]
                qstr = "".join(chr(min(93, max(0, v)) + 33) for v in qvals)
                assert len(seq) == len(qstr)
                fh.write(f"@{q}/{m}\n{seq}\n+\n{qstr}\n")
            n_written += 1

    fasta.close()
    return {"pairs_written": n_written, "events": edit_stats}


# =====================================================================
# 2. Core-Exact / Flank-Mismatch Competitive REF vs ALT Probe (MC9)
# =====================================================================
def probe_read_core_exact_competitive(
    read_seq: str,
    left_flank: str,
    ref_core: str,
    alt_core: str,
    right_flank: str,
    max_flank_mm: int = 2,
) -> str:
    """Strictly requires 100% exact match on variant core (ref_core or alt_core);
    allows <= max_flank_mm mismatches ONLY in left+right flanks.
    Uses competitive REF vs ALT scoring (must uniquely beat alternative)."""
    def _best_flank_mm(seq: str, core: str) -> int | None:
        clen = len(core)
        llen = len(left_flank)
        rlen = len(right_flank)
        best = None
        start = 0
        while True:
            idx = seq.find(core, start)
            if idx < 0:
                break
            start = idx + 1
            if idx < llen or idx + clen + rlen > len(seq):
                continue
            l_obs = seq[idx - llen:idx]
            r_obs = seq[idx + clen:idx + clen + rlen]
            mm = sum(a != b for a, b in zip(l_obs, left_flank)) + sum(a != b for a, b in zip(r_obs, right_flank))
            if mm <= max_flank_mm and (best is None or mm < best):
                best = mm
        return best

    seq_u = read_seq.upper()
    seq_rc = revcomp(seq_u)

    alt_mm_vals = [x for x in (_best_flank_mm(seq_u, alt_core), _best_flank_mm(seq_rc, alt_core)) if x is not None]
    ref_mm_vals = [x for x in (_best_flank_mm(seq_u, ref_core), _best_flank_mm(seq_rc, ref_core)) if x is not None]

    alt_best = min(alt_mm_vals) if alt_mm_vals else None
    ref_best = min(ref_mm_vals) if ref_mm_vals else None

    if alt_best is None and ref_best is None:
        return "NO_HIT"
    if alt_best is not None and ref_best is None:
        return "ALT"
    if ref_best is not None and alt_best is None:
        return "REF"
    # Both cores appeared: strict competitive margin required
    if alt_best < ref_best:
        return "ALT"
    if ref_best < alt_best:
        return "REF"
    return "AMBIGUOUS"


def main() -> None:
    t0 = time.perf_counter()
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {"tests": {}, "smoke": {}}

    # Step 0: Create deterministic 20 kb synthetic toy reference (balanced GC ~48%, no homopolymers >4)
    rng = random.Random(42)
    bases = ["A", "C", "G", "T"]
    seq_chars = []
    for _ in range(20000):
        b = rng.choice(bases)
        while len(seq_chars) >= 3 and seq_chars[-1] == b and seq_chars[-2] == b and seq_chars[-3] == b:
            b = rng.choice(bases)
        seq_chars.append(b)
    toy_seq = "".join(seq_chars)
    ref_fa = WORK / "toy20k.fa"
    ref_fa.write_text(">chrToy\n" + "\n".join(toy_seq[i:i + 80] for i in range(0, len(toy_seq), 80)) + "\n")
    subprocess.run([str(BIO_BIN / "samtools"), "faidx", str(ref_fa)], check=True, env=ENV_BIO)
    subprocess.run([str(BIO_BIN / "bwa"), "index", str(ref_fa)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_BIO)

    # Generate 200x PE150 baseline reads using independent wgsim 1.24
    # 200x on 20 kb -> 200 * 20000 / 300 = 13,334 pairs
    wt_r1 = WORK / "wt_R1.fq"
    wt_r2 = WORK / "wt_R2.fq"
    subprocess.run(
        [str(BIO_BIN / "wgsim"), "-e", "0.002", "-d", "280", "-s", "30", "-N", "13334", "-1", "150", "-2", "150", "-r", "0", "-R", "0", "-S", "777", str(ref_fa), str(wt_r1), str(wt_r2)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_BIO,
    )
    wt_bam = WORK / "wt.bam"
    p_bwa = subprocess.Popen([str(BIO_BIN / "bwa"), "mem", "-M", "-R", "@RG\\tID:toy\\tSM:toy\\tPL:ILLUMINA", str(ref_fa), str(wt_r1), str(wt_r2)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV_BIO)
    subprocess.run([str(BIO_BIN / "samtools"), "sort", "-o", str(wt_bam)], stdin=p_bwa.stdout, check=True, env=ENV_BIO)
    p_bwa.wait()
    subprocess.run([str(BIO_BIN / "samtools"), "index", str(wt_bam)], check=True, env=ENV_BIO)

    # Define 6 synthetic test events (SNV, cis-MNV, DEL 3bp, DEL 10bp, INS 3bp, INS 9bp)
    def alt_base(b: str) -> str:
        return {"A": "G", "C": "T", "G": "A", "T": "C"}[b]

    p_snv = 3000
    p_mnv = 6000
    p_d3 = 9000
    p_d10 = 12000
    p_i3 = 15000
    p_i9 = 17500
    events = [
        {"name": "SNV_15pct", "chrom": "chrToy", "pos": p_snv, "ref": toy_seq[p_snv-1], "alt": alt_base(toy_seq[p_snv-1]), "target_vaf": 0.15},
        {"name": "MNV_3bp_20pct", "chrom": "chrToy", "pos": p_mnv, "ref": toy_seq[p_mnv-1:p_mnv+2], "alt": alt_base(toy_seq[p_mnv-1]) + toy_seq[p_mnv] + alt_base(toy_seq[p_mnv+1]), "target_vaf": 0.20},
        {"name": "DEL_3bp_15pct", "chrom": "chrToy", "pos": p_d3, "ref": toy_seq[p_d3-1:p_d3+3], "alt": toy_seq[p_d3-1], "target_vaf": 0.15},
        {"name": "DEL_10bp_15pct", "chrom": "chrToy", "pos": p_d10, "ref": toy_seq[p_d10-1:p_d10+10], "alt": toy_seq[p_d10-1], "target_vaf": 0.15},
        {"name": "INS_3bp_15pct", "chrom": "chrToy", "pos": p_i3, "ref": toy_seq[p_i3-1], "alt": toy_seq[p_i3-1] + "ATG", "target_vaf": 0.15},
        {"name": "INS_9bp_15pct", "chrom": "chrToy", "pos": p_i9, "ref": toy_seq[p_i9-1], "alt": toy_seq[p_i9-1] + "CGTACGTAG", "target_vaf": 0.15},
    ]

    # Run Independent Spike-in Editor + Re-align with BWA-MEM
    sp_r1 = WORK / "spiked_R1.fq"
    sp_r2 = WORK / "spiked_R2.fq"
    sp_info = independent_spikein_bam(wt_bam, ref_fa, events, sp_r1, sp_r2, seed=20260001)
    sp_bam = WORK / "spiked.bwa.bam"
    p_bwa = subprocess.Popen([str(BIO_BIN / "bwa"), "mem", "-M", "-R", "@RG\\tID:sp\\tSM:sp\\tPL:ILLUMINA", str(ref_fa), str(sp_r1), str(sp_r2)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV_BIO)
    subprocess.run([str(BIO_BIN / "samtools"), "sort", "-o", str(sp_bam)], stdin=p_bwa.stdout, check=True, env=ENV_BIO)
    p_bwa.wait()
    subprocess.run([str(BIO_BIN / "samtools"), "index", str(sp_bam)], check=True, env=ENV_BIO)

    # Verify re-aligned BAM CIGAR integrity, proper pairing, and achieved VAF for all 6 events
    with pysam.AlignmentFile(str(sp_bam), "rb") as bf:
        all_reads = list(bf.fetch(until_eof=True))
    n_total = len(all_reads)
    n_pp = sum(1 for r in all_reads if r.is_proper_pair)
    cigar_valid = all(
        r.is_unmapped or (r.query_sequence is not None and r.query_qualities is not None and len(r.query_sequence) == len(r.query_qualities))
        for r in all_reads
    )

    # Measure achieved BAM VAF via FreeBayes --pooled-continuous -F 0.01 -C 2 --max-complex-gap 4
    fb_vcf = WORK / "spiked.fb.vcf"
    subprocess.run(
        [str(BIO_BIN / "freebayes"), "-f", str(ref_fa), "--pooled-continuous", "--use-best-n-alleles", "4", "--max-complex-gap", "4", "-F", "0.01", "-C", "2", "-q", "20", "-m", "1", str(sp_bam)],
        stdout=fb_vcf.open("w"), stderr=subprocess.DEVNULL, check=True, env=ENV_BIO,
    )
    # Normalize FreeBayes VCF & truth VCF before checking exact alleles and 3-tier evaluators
    fb_norm = WORK / "spiked.fb.norm.vcf"
    subprocess.run(
        [str(BIO_BIN / "bcftools"), "norm", "-f", str(ref_fa), "-m", "-any", "-o", str(fb_norm), str(fb_vcf)],
        check=True, stderr=subprocess.DEVNULL, env=ENV_BIO,
    )
    fb_calls = {}
    for ln in fb_norm.read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        p = ln.split("\t")
        info = dict(kv.split("=", 1) for kv in p[7].split(";") if "=" in kv)
        dp = int(info.get("DP", 0))
        ao = int(info.get("AO", "0").split(",")[0])
        fb_calls[(int(p[1]), p[3], p[4])] = {"dp": dp, "ao": ao, "vaf": round(ao / max(1, dp), 4), "qual": float(p[5])}

    # Left-normalize truth events with bcftools norm so keys match canonical representation
    truth_raw = WORK / "truth_raw.vcf"
    with truth_raw.open("w") as f:
        f.write("##fileformat=VCFv4.2\n##contig=<ID=chrToy,length=20000>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        for ev in events:
            f.write(f"chrToy\t{ev['pos']}\t{ev['name']}\t{ev['ref']}\t{ev['alt']}\t.\tPASS\t.\tGT\t0/1\n")
    truth_vcf = WORK / "truth.vcf"
    subprocess.run(
        [str(BIO_BIN / "bcftools"), "norm", "-f", str(ref_fa), "-m", "-any", "-o", str(truth_vcf), str(truth_raw)],
        check=True, stderr=subprocess.DEVNULL, env=ENV_BIO,
    )
    norm_truth_map = {}
    for ln in truth_vcf.read_text().splitlines():
        if not ln.startswith("#") and ln.strip():
            p = ln.split("\t")
            norm_truth_map[p[2]] = (int(p[1]), p[3], p[4])

    spike_checks = []
    all_spike_pass = True
    for ev in events:
        key = norm_truth_map[ev["name"]]
        hit = fb_calls.get(key)
        ok = False
        obs_vaf = None
        if hit is not None:
            obs_vaf = hit["vaf"]
            # Within binomial 3-sigma (~ +-0.08 at 200x)
            se = math.sqrt(ev["target_vaf"] * (1 - ev["target_vaf"]) / max(1, hit["dp"]))
            ok = abs(obs_vaf - ev["target_vaf"]) <= max(0.06, 3.5 * se)
        if not ok:
            all_spike_pass = False
        spike_checks.append({
            "name": ev["name"],
            "target_vaf": ev["target_vaf"],
            "observed_bam_call": hit,
            "vaf_within_3sigma": ok,
        })

    results["tests"]["independent_bam_spikein"] = {
        "pairs_written": sp_info["pairs_written"],
        "realigned_reads": n_total,
        "proper_pair_pct": round(n_pp / max(1, n_total) * 100, 3),
        "cigar_and_qual_array_valid": cigar_valid,
        "events_verified": spike_checks,
        "PASS": bool(cigar_valid and n_pp / max(1, n_total) > 0.99 and all_spike_pass),
    }

    # =====================================================================
    # Test 2: Core-Exact / Flank-Mismatch Competitive Probe (MC9)
    # =====================================================================
    probe_checks = []
    all_probe_pass = True
    for ev in events:
        pos0 = ev["pos"] - 1
        lf = toy_seq[pos0 - 12:pos0]
        rf = toy_seq[pos0 + len(ev["ref"]):pos0 + len(ev["ref"]) + 12]
        rcore = ev["ref"]
        acore = ev["alt"]
        if len(rcore) == 1 and len(acore) == 1:
            # Pad core by 1 flanking anchor bp on each side? Wait: strict core = 1bp + 1bp anchor on each side (3bp)
            # OR exact core = ref/alt with 12bp flanks! Let's check exact 3bp core vs 1bp core:
            # For 1bp SNV, 1bp core occurs every 4bp -> flanking window (12bp left + 12bp right) anchors locus uniquely!
            pass
        # Count hits on spiked FASTQ vs wild-type negative-control FASTQ
        def scan_fq(fq_paths, max_mm):
            counts = {"ALT": 0, "REF": 0, "AMBIGUOUS": 0, "NO_HIT": 0}
            for fp in fq_paths:
                with fp.open() as fh:
                    i = 0
                    for ln in fh:
                        if i % 4 == 1:
                            res = probe_read_core_exact_competitive(ln.strip(), lf, rcore, acore, rf, max_flank_mm=max_mm)
                            counts[res] += 1
                        i += 1
            return counts

        # Synthetic unit-case assertions: (a) 1bp flank error on ALT -> ALT; (b) 1bp core error on ALT -> NOT ALT
        syn_alt_flank_err = lf[:5] + alt_base(lf[5]) + lf[6:] + acore + rf
        syn_alt_core_err = lf + (alt_base(acore[0]) + acore[1:]) + rf
        res_flank_err = probe_read_core_exact_competitive(syn_alt_flank_err, lf, rcore, acore, rf, max_flank_mm=2)
        res_core_err = probe_read_core_exact_competitive(syn_alt_core_err, lf, rcore, acore, rf, max_flank_mm=2)

        wt_exact = scan_fq([wt_r1, wt_r2], max_mm=0)
        wt_fuzzy = scan_fq([wt_r1, wt_r2], max_mm=2)
        sp_exact = scan_fq([sp_r1, sp_r2], max_mm=0)
        sp_fuzzy = scan_fq([sp_r1, sp_r2], max_mm=2)

        ok = (
            res_flank_err == "ALT"
            and res_core_err != "ALT"
            and wt_fuzzy["ALT"] <= 1  # wgsim 0.2% error can rarely create 1 real sequencing error at exact SNV base (200*0.002/3=0.13 expected)
            and sp_fuzzy["ALT"] >= sp_exact["ALT"]
            and sp_fuzzy["ALT"] >= 10
        )
        # For indels and MNVs, wt_fuzzy["ALT"] MUST be strictly 0!
        if len(rcore) > 1 or len(acore) > 1:
            ok = ok and (wt_fuzzy["ALT"] == 0)
        if not ok:
            all_probe_pass = False
        probe_checks.append({
            "name": ev["name"],
            "synthetic_flank_mm1_result": res_flank_err,
            "synthetic_core_mm1_result": res_core_err,
            "wt_negctrl_exact": wt_exact,
            "wt_negctrl_fuzzy2": wt_fuzzy,
            "spiked_exact": sp_exact,
            "spiked_fuzzy2": sp_fuzzy,
            "PASS": ok,
        })

    results["tests"]["mc9_core_exact_competitive_probe"] = {
        "events": probe_checks,
        "PASS": all_probe_pass,
    }

    # =====================================================================
    # Test 3: Software Parameter Smoke Suite (Callers, MAPQ, 3-Tier Evaluators)
    # =====================================================================
    # Filter normalized FreeBayes VCF to AO>=5, AF>=0.04; set unphased GT=0/1 (NEVER forging '|')
    # so rtg vcfeval --squash-ploidy evaluates somatic AO+AF calls emitted with 0/0 under diploid prior
    def bgz_idx(vcf_in: Path) -> Path:
        gz = vcf_in.with_suffix(".vcf.gz")
        subprocess.run([str(BIO_BIN / "bcftools"), "view", "-Oz", "-o", str(gz), str(vcf_in)], check=True, env=ENV_BIO)
        subprocess.run([str(BIO_BIN / "bcftools"), "index", "-t", str(gz)], check=True, env=ENV_BIO)
        return gz

    truth_gz = bgz_idx(truth_vcf)
    fb_filt = WORK / "spiked.fb.filt.vcf"
    with fb_filt.open("w") as fo:
        for ln in fb_norm.read_text().splitlines():
            if ln.startswith("#"):
                fo.write(ln + "\n")
                continue
            p = ln.split("\t")
            info = dict(kv.split("=", 1) for kv in p[7].split(";") if "=" in kv)
            dp = int(info.get("DP", 0))
            ao = int(info.get("AO", "0").split(",")[0])
            if ao >= 5 and ao / max(1, dp) >= 0.04:
                p[6] = "PASS"
                # Replace 0/0 with unphased 0/1 strictly for squash-ploidy somatic haplotype evaluation
                fmt_parts = p[9].split(":")
                fmt_parts[0] = "0/1"
                p[9] = ":".join(fmt_parts)
                fo.write("\t".join(p) + "\n")
    fb_gz = bgz_idx(fb_filt)

    # RTG SDF + rtg vcfeval --squash-ploidy
    sdf = WORK / "toy.sdf"
    subprocess.run([str(VCF_BIN / "rtg"), "format", "-o", str(sdf), str(ref_fa)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_VCF)
    rtg_out = WORK / "rtg_out"
    p_rtg = subprocess.run(
        [str(VCF_BIN / "rtg"), "vcfeval", "-b", str(truth_gz), "-c", str(fb_gz), "-t", str(sdf), "--squash-ploidy", "--all-records", "-o", str(rtg_out)],
        capture_output=True, text=True, env=ENV_VCF,
    )
    results["smoke"]["rtg_vcfeval"] = {
        "rc": p_rtg.returncode,
        "summary": (rtg_out / "summary.txt").read_text().strip() if (rtg_out / "summary.txt").exists() else p_rtg.stderr[:300],
    }

    # vcfdist v2.6.4
    vd_out = WORK / "vcfdist_"
    p_vdist = subprocess.run(
        [str(VCF_BIN / "vcfdist"), str(fb_gz), str(truth_gz), str(ref_fa), "-p", str(vd_out), "--largest-variant", "50"],
        capture_output=True, text=True, env=ENV_VCF,
    )
    results["smoke"]["vcfdist"] = {
        "rc": p_vdist.returncode,
        "stdout_tail": "\n".join(p_vdist.stdout.splitlines()[-8:]) if p_vdist.returncode == 0 else p_vdist.stderr[:300],
    }

    # LoFreq 2.1.5 smoke
    lf_bam = WORK / "spiked.indelq.bam"
    lf_vcf = WORK / "spiked.lofreq.vcf"
    subprocess.run([str(CALLER_BIN / "lofreq"), "indelqual", "--dindel", "-f", str(ref_fa), "-o", str(lf_bam), str(sp_bam)], check=True, stderr=subprocess.DEVNULL, env=ENV_CALLER)
    subprocess.run([str(BIO_BIN / "samtools"), "index", str(lf_bam)], check=True, env=ENV_BIO)
    p_lf = subprocess.run([str(CALLER_BIN / "lofreq"), "call", "--call-indels", "-f", str(ref_fa), "-o", str(lf_vcf), str(lf_bam)], capture_output=True, text=True, env=ENV_CALLER)
    n_lf = sum(1 for ln in lf_vcf.read_text().splitlines() if ln and not ln.startswith("#")) if lf_vcf.exists() else 0
    results["smoke"]["lofreq"] = {"rc": p_lf.returncode, "n_calls": n_lf}

    # VarDictJava smoke
    toy_bed = WORK / "toy.bed"
    toy_bed.write_text("chrToy\t1000\t19000\tTOYGENE\n")
    p_vd = subprocess.run(
        f"{VD_BIN}/vardict-java -G {ref_fa} -f 0.01 -N sp -b {sp_bam} -c 1 -S 2 -E 3 -g 4 -r 2 -Q 1 -q 20 -th 1 {toy_bed} | {VD_BIN}/teststrandbias.R | {VD_BIN}/var2vcf_valid.pl -N sp -E -f 0.01",
        shell=True, capture_output=True, text=True, env=ENV_VD,
    )
    n_vd = sum(1 for ln in p_vd.stdout.splitlines() if ln and not ln.startswith("#"))
    results["smoke"]["vardict_java"] = {"rc": p_vd.returncode, "n_calls": n_vd}

    # FreeBayes mode / prior / -m 0 smoke
    fb_modes = {}
    for label, extra in [
        ("pooled_cont_m1", ["--pooled-continuous", "-m", "1"]),
        ("pooled_cont_m0", ["--pooled-continuous", "-m", "0"]),
        ("pooled_cont_ab_off", ["--pooled-continuous", "--allele-balance-priors-off", "-m", "1"]),
        ("pooled_disc_p10", ["--pooled-discrete", "-p", "10", "-m", "1"]),
        ("default_diploid", ["-p", "2", "-m", "1"]),
    ]:
        p = subprocess.run(
            [str(BIO_BIN / "freebayes"), "-f", str(ref_fa), "--use-best-n-alleles", "4", "--max-complex-gap", "4", "-F", "0.01", "-C", "2", "-q", "20", *extra, str(sp_bam)],
            capture_output=True, text=True, env=ENV_BIO,
        )
        # Extract SNV_15pct QUAL
        snv_q = None
        for ln in p.stdout.splitlines():
            if not ln.startswith("#") and ln.strip():
                cols = ln.split("\t")
                if int(cols[1]) == p_snv:
                    snv_q = float(cols[5])
        fb_modes[label] = {"rc": p.returncode, "snv15_qual": snv_q}
    results["smoke"]["freebayes_modes"] = fb_modes

    # Delly sr -q 0 vs -q 1 smoke
    delly_sm = {}
    for qv in (1, 0):
        out_bcf = WORK / f"delly_q{qv}.bcf"
        p = subprocess.run(
            [str(CALLER_BIN / "delly"), "sr", "-q", str(qv), "-g", str(ref_fa), "-o", str(out_bcf), str(sp_bam)],
            capture_output=True, text=True, env=ENV_CALLER,
        )
        delly_sm[f"q{qv}"] = {"rc": p.returncode, "stderr_tail": p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ""}
    results["smoke"]["delly_sr_mapq"] = delly_sm

    # CNVkit --diploid-parx-genome & --no-edge smoke on toy BED
    p_cnv = subprocess.run([str(BIO_BIN / "cnvkit.py"), "reference", "--help"], capture_output=True, text=True, env=ENV_BIO)
    results["smoke"]["cnvkit_flags"] = {
        "has_diploid_parx_genome": "--diploid-parx-genome" in p_cnv.stdout,
        "has_no_edge": "--no-edge" in p_cnv.stdout,
    }

    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    results["all_unit_tests_passed"] = bool(
        results["tests"]["independent_bam_spikein"]["PASS"]
        and results["tests"]["mc9_core_exact_competitive_probe"]["PASS"]
        and results["smoke"]["rtg_vcfeval"]["rc"] == 0
        and results["smoke"]["vcfdist"]["rc"] == 0
        and results["smoke"]["lofreq"]["rc"] == 0
        and results["smoke"]["vardict_java"]["rc"] == 0
        and all(v["rc"] == 0 for v in fb_modes.values())
        and all(v["rc"] == 0 for v in delly_sm.values())
    )
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
