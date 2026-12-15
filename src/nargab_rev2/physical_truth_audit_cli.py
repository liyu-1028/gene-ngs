#!/usr/bin/env python3
"""Standalone Short-Variant Truth-Event Auditor CLI (Five-Layer Physical Truth Framework).

SCOPE STATEMENT (P0-03):
  This standalone CLI audits somatic SHORT-VARIANT truth events (SNVs, indels, and
  cis-phased MNVs) supplied in a truth TSV against paired-end FASTQ, coordinate-sorted
  indexed BAM, and caller VCF files. It does NOT implement whole-panel CNA copy-state /
  bin-survival auditing, DNA fusion breakend auditing, ALT-vs-paralogy two-pass reference
  ablation, truth-external VCF false-positive (FP/TN) auditing, or RTG vcfeval
  haplotype-equivalent matching; those full multi-modality study analyses are provided by:
    - CNA auditing:           src/nargab_rev2/run_mc4_addons_and_analyze.py
    - DNA fusion / aligner:   src/nargab/run_exp_c_bwa.py & run_mc5_ref_mapq_ablation.py
    - 3-tier RTG / FP audit:  src/nargab_rev2/run_mc6_mc9_analyze.py
    - Full 13-class study benchmark (200 controlled / 54 real-pipeline events):
                              src/nargab_rev2/run_mc1_fault_benchmark.py

OPERATING MODES:
  1. Full 5-Layer Mode (--layer2-log provided): Layers 1 -> 2 -> 3a -> 3b -> 4.
     Missing keys in --layer2-log are treated explicitly as unknown (None), never False.
  2. Partial Real-Data Mode (--layer2-log omitted): Layers 1, 3a (optional FASTQ),
     3b (optional BAM), and 4 (VCF), explicitly distinguishing confirmed vs consistent_with
     vs conflict vs unknown_insufficient_evidence.

CALLER / OPERATING-POINT PROFILES (--profile):
  - freebayes_qual_a : QUAL >= 0.0101, AF >= 0.04, AO >= 0, PASS not required (manuscript QUAL_A)
  - freebayes_ao5_af4: QUAL >= 0.0,    AF >= 0.04, AO >= 5, PASS not required (manuscript AO5/AF4)
  - lofreq_op_a      : QUAL >= 20.0,   AF >= 0.04, AO >= 0, PASS required     (manuscript OP_A)
  - vardict_op_b     : QUAL >= 42.01,  AF >= 0.02, AO >= 0, PASS required     (manuscript OP_B)
  - custom           : Fully user-configured via --min-qual/--min-af/--min-ao/--require-pass
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pysam

pysam.set_verbosity(0)

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


@dataclass(frozen=True)
class OperatingProfile:
    name: str
    caller_family: str  # "freebayes", "lofreq", "vardict", "generic"
    min_qual: float
    min_af: float
    min_ao: int
    require_pass: bool


PROFILES: dict[str, OperatingProfile] = {
    "freebayes_qual_a": OperatingProfile("freebayes_qual_a", "freebayes", 0.0101, 0.04, 0, False),
    "freebayes_ao5_af4": OperatingProfile("freebayes_ao5_af4", "freebayes", 0.0, 0.04, 5, False),
    "lofreq_op_a": OperatingProfile("lofreq_op_a", "lofreq", 20.0, 0.04, 0, True),
    "vardict_op_b": OperatingProfile("vardict_op_b", "vardict", 42.01, 0.02, 0, True),
    "custom": OperatingProfile("custom", "generic", 0.0, 0.0, 0, True),
}


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def hamming_le(a: str, b: str, max_mm: int) -> bool:
    if len(a) != len(b):
        return False
    mm = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            mm += 1
            if mm > max_mm:
                return False
    return True


def left_normalize(fa: pysam.FastaFile, chrom: str, pos1: int, ref: str, alt: str) -> tuple[str, int, str, str]:
    """Parsimonious VCF left-normalization (Tan et al. 2015) against reference FASTA."""
    r = ref.upper()
    a = alt.upper()
    p = int(pos1)
    if r == a:
        return chrom, p, r, a
    # Right-trim & left-extend while trailing bases match
    while r[-1] == a[-1]:
        r = r[:-1]
        a = a[:-1]
        if not r or not a:
            if p <= 1:
                break
            p -= 1
            prev = fa.fetch(chrom, p - 1, p).upper()
            r = prev + r
            a = prev + a
    # Left-trim redundant leading bases while keeping length >= 1
    while len(r) > 1 and len(a) > 1 and r[0] == a[0]:
        r = r[1:]
        a = a[1:]
        p += 1
    return chrom, p, r, a


def build_variant_probes(
    fa: pysam.FastaFile, chrom: str, pos1: int, ref: str, alt: str, flank: int = 12
) -> tuple[str, str, int]:
    """Build ref/alt haplotype probes (flank + core + flank) returning (ref_probe, alt_probe, left_flank_len)."""
    p0 = pos1 - 1
    left = fa.fetch(chrom, max(0, p0 - flank), p0).upper()
    right = fa.fetch(chrom, p0 + len(ref), p0 + len(ref) + flank).upper()
    return left + ref.upper() + right, left + alt.upper() + right, len(left)


def probe_fastq_pair(
    fq_paths: list[Path],
    probes: list[dict[str, Any]],
    max_flank_mm: int = 2,
) -> dict[str, dict[str, int]]:
    """Scan gzipped or plain FASTQ files for exact and core-exact (<=max_flank_mm) competitive support."""
    counts = {p["event_id"]: {"exact_alt": 0, "fuzzy_alt": 0, "exact_ref": 0} for p in probes}
    if not fq_paths:
        return counts
    prepared = []
    for p in probes:
        fl = p["flank"]
        r_fl = len(p["alt_probe"]) - fl - len(p["alt"])
        core_alt = p["alt_probe"][fl : len(p["alt_probe"]) - r_fl] if r_fl > 0 else p["alt_probe"][fl:]
        prepared.append({
            "eid": p["event_id"],
            "fl": fl,
            "alt_f": p["alt_probe"],
            "alt_r": revcomp(p["alt_probe"]),
            "ref_f": p["ref_probe"],
            "ref_r": revcomp(p["ref_probe"]),
            "core_alt_f": core_alt,
            "core_alt_r": revcomp(core_alt),
            "r_fl": r_fl,
        })

    for fqp in fq_paths:
        opener = gzip.open if str(fqp).endswith(".gz") else open
        with opener(fqp, "rt") as fh:
            line_no = 0
            for line in fh:
                line_no += 1
                if line_no % 4 != 2:
                    continue
                seq = line.strip().upper()
                for pr in prepared:
                    eid = pr["eid"]
                    if pr["alt_f"] in seq or pr["alt_r"] in seq:
                        counts[eid]["exact_alt"] += 1
                        counts[eid]["fuzzy_alt"] += 1
                        continue
                    if pr["ref_f"] in seq or pr["ref_r"] in seq:
                        counts[eid]["exact_ref"] += 1
                        continue
                    matched_fuzzy = False
                    for core_s, full_s, left_off in (
                        (pr["core_alt_f"], pr["alt_f"], pr["fl"]),
                        (pr["core_alt_r"], pr["alt_r"], pr["r_fl"]),
                    ):
                        start = 0
                        while True:
                            idx = seq.find(core_s, start)
                            if idx < 0:
                                break
                            s0 = idx - left_off
                            s1 = s0 + len(full_s)
                            if s0 >= 0 and s1 <= len(seq):
                                if hamming_le(seq[s0:s1], full_s, max_flank_mm):
                                    counts[eid]["fuzzy_alt"] += 1
                                    matched_fuzzy = True
                                    break
                            start = idx + 1
                        if matched_fuzzy:
                            break
    return counts


def _indel_equivalence_bounds(
    fa: pysam.FastaFile, chrom: str, pos0: int, ref: str, alt: str
) -> tuple[str, int, int, str]:
    """Compute exact repeat-equivalence interval [eq_start, eq_end] (0-based) for an indel.

    Returns (kind, eq_start, eq_end, canonical_seq):
      - For insertion (len(alt) > len(ref)):
        anchor is trimmed to minimal inserted sequence `ins_seq` placed after `pos0 + prefix_len`.
        An insertion of `cand_seq` at 0-based ref position `rpos` is repeat-equivalent iff
        replacing ref[w0:w1] with the spliced insertion yields the exact same mutated haplotype!
      - For deletion (len(ref) > len(alt)):
        exact haplotype comparison across the local repeat window.
    """
    # Trim common prefix and suffix to locate minimal indel event
    r, a = ref.upper(), alt.upper()
    pref = 0
    while pref < len(r) and pref < len(a) and r[pref] == a[pref]:
        pref += 1
    r_rem, a_rem = r[pref:], a[pref:]
    suff = 0
    while suff < len(r_rem) and suff < len(a_rem) and r_rem[len(r_rem) - 1 - suff] == a_rem[len(a_rem) - 1 - suff]:
        suff += 1
    if suff > 0:
        r_rem = r_rem[:-suff]
        a_rem = a_rem[:-suff]

    # Simple pure insertion or pure deletion after trimming
    indel_pos0 = pos0 + pref
    chrom_len = fa.get_reference_length(chrom)

    if len(r_rem) == 0 and len(a_rem) > 0:
        # Pure insertion of a_rem immediately before indel_pos0
        ins_seq = a_rem
        L = len(ins_seq)
        # Expand right across repeat copies (homopolymer / tandem repeat)
        left_b = indel_pos0
        right_b = indel_pos0
        # Check rightward equivalence: inserting at p+1 with rotated seq gives identical haplotype
        while right_b < chrom_len:
            # Test if shifting insertion right by 1 preserves haplotype
            win_s = max(0, left_b - 2)
            win_e = min(chrom_len, right_b + L + 2)
            wref = fa.fetch(chrom, win_s, win_e).upper()
            orig_hap = wref[: indel_pos0 - win_s] + ins_seq + wref[indel_pos0 - win_s :]
            nxt = right_b + 1
            # Equivalent insertion at nxt exists iff orig_hap has wref[:nxt-win_s] as prefix and wref[nxt-win_s:] as suffix
            if orig_hap.startswith(wref[: nxt - win_s]) and orig_hap.endswith(wref[nxt - win_s :]):
                right_b = nxt
            else:
                break
        while left_b > 0:
            prv = left_b - 1
            win_s = max(0, prv - 2)
            win_e = min(chrom_len, right_b + L + 2)
            wref = fa.fetch(chrom, win_s, win_e).upper()
            orig_hap = wref[: indel_pos0 - win_s] + ins_seq + wref[indel_pos0 - win_s :]
            if orig_hap.startswith(wref[: prv - win_s]) and orig_hap.endswith(wref[prv - win_s :]):
                left_b = prv
            else:
                break
        return "INS", left_b, right_b, ins_seq

    if len(a_rem) == 0 and len(r_rem) > 0:
        # Pure deletion of ref[indel_pos0 : indel_pos0 + len(r_rem)]
        del_len = len(r_rem)
        left_b = indel_pos0
        right_b = indel_pos0
        while right_b + del_len < chrom_len:
            nxt = right_b + 1
            win_s = max(0, left_b - 2)
            win_e = min(chrom_len, nxt + del_len + 2)
            wref = fa.fetch(chrom, win_s, win_e).upper()
            orig_hap = wref[: indel_pos0 - win_s] + wref[indel_pos0 - win_s + del_len :]
            cand_hap = wref[: nxt - win_s] + wref[nxt - win_s + del_len :]
            if cand_hap == orig_hap:
                right_b = nxt
            else:
                break
        while left_b > 0:
            prv = left_b - 1
            win_s = max(0, prv - 2)
            win_e = min(chrom_len, right_b + del_len + 2)
            wref = fa.fetch(chrom, win_s, win_e).upper()
            orig_hap = wref[: indel_pos0 - win_s] + wref[indel_pos0 - win_s + del_len :]
            cand_hap = wref[: prv - win_s] + wref[prv - win_s + del_len :]
            if cand_hap == orig_hap:
                left_b = prv
            else:
                break
        return "DEL", left_b, right_b, r_rem

    # Complex delins
    return "COMPLEX", indel_pos0, indel_pos0 + len(r_rem), a_rem


def _read_supports_indel(
    rec: pysam.AlignedSegment,
    fa: pysam.FastaFile,
    chrom: str,
    pos0: int,
    ref: str,
    alt: str,
    eq_info: tuple[str, int, int, str],
) -> bool:
    """Verify exact target-locus indel support on a single read (position, length, sequence, repeat-equivalence)."""
    qseq = rec.query_sequence
    cigar = rec.cigartuples
    if not qseq or not cigar:
        return False

    kind, eq_start, eq_end, canonical_seq = eq_info
    dlen = len(canonical_seq)

    # Build expected mutated haplotype across a tight local window for exact sequence equivalence
    chrom_len = fa.get_reference_length(chrom)
    win_s = max(0, min(pos0, eq_start) - 2)
    win_e = min(chrom_len, max(pos0 + len(ref), eq_end + dlen) + 2)
    wref = fa.fetch(chrom, win_s, win_e).upper()
    target_hap = wref[: pos0 - win_s] + alt.upper() + wref[pos0 - win_s + len(ref) :]

    # Walk CIGAR to extract exact insertion/deletion events in [eq_start, eq_end]
    rcur = rec.reference_start
    qcur = 0
    for op, ln in cigar:
        if op in (0, 7, 8):  # M, =, X
            rcur += ln
            qcur += ln
        elif op == 1:  # I (insertion before rcur)
            if kind == "INS" and ln == dlen and eq_start <= rcur <= eq_end:
                ins_bases = qseq[qcur : qcur + ln].upper()
                cand_hap = wref[: rcur - win_s] + ins_bases + wref[rcur - win_s :]
                if cand_hap == target_hap:
                    return True
            qcur += ln
        elif op == 2:  # D (deletion [rcur, rcur + ln))
            if kind == "DEL" and ln == dlen and eq_start <= rcur <= eq_end:
                cand_hap = wref[: rcur - win_s] + wref[rcur - win_s + ln :]
                if cand_hap == target_hap:
                    return True
            rcur += ln
        elif op == 3:  # N
            rcur += ln
        elif op == 4:  # S
            qcur += ln
        # op 5 (H), op 6 (P): consume neither

    # Fallback for complex delins: compare exact aligned query substring spanning [pos0, pos0 + len(ref))
    if kind == "COMPLEX":
        pairs = rec.get_aligned_pairs(matches_only=False)
        q_start = q_end = None
        for qp, rp in pairs:
            if rp == pos0 and qp is not None:
                q_start = qp
            if rp == pos0 + len(ref) and qp is not None:
                q_end = qp
                break
        if q_start is not None and q_end is not None and q_end >= q_start:
            return qseq[q_start:q_end].upper() == alt.upper()
    return False


def inspect_bam_locus(
    bam: pysam.AlignmentFile,
    fa: pysam.FastaFile,
    chrom: str,
    pos1: int,
    ref: str,
    alt: str,
) -> dict[str, Any]:
    """Caller-free Layer 3b BAM inspection with exact local-allele verification.

    Denominators & read filters:
      - Excludes unmapped, secondary, supplementary, and duplicate reads (0xF04),
        preventing supplementary-alignment double counting.
      - Counts only primary non-duplicate reads fully spanning the target allele window.
      - Tracks MAPQ=0 fraction separately over all spanning reads and over variant-supporting reads.
    """
    p0 = pos1 - 1
    ref_u, alt_u = ref.upper(), alt.upper()
    is_sub = len(ref_u) == len(alt_u)
    is_mnv = is_sub and len(ref_u) > 1
    eq_info = None if is_sub else _indel_equivalence_bounds(fa, chrom, p0, ref_u, alt_u)

    if is_sub:
        span_start, span_end = p0, p0 + len(ref_u)
        fetch_start, fetch_end = max(0, p0), p0 + len(ref_u)
    else:
        _, eq_s, eq_e, cseq = eq_info
        span_start = min(p0, eq_s)
        span_end = max(p0 + len(ref_u), eq_e + (len(cseq) if eq_info[0] == "DEL" else 1))
        fetch_start = max(0, span_start - 1)
        fetch_end = span_end + 1

    dp = ao = mq0_all = mq0_alt = cis_reads = 0
    seen_qnames_for_pair_note = 0
    for rec in bam.fetch(chrom, fetch_start, fetch_end):
        if rec.is_unmapped or rec.is_secondary or rec.is_supplementary or rec.is_duplicate:
            continue
        if rec.reference_start is None or rec.reference_end is None:
            continue
        if rec.reference_start > span_start or rec.reference_end < span_end:
            continue
        qseq = rec.query_sequence
        if not qseq:
            continue

        dp += 1
        is_mq0 = rec.mapping_quality == 0
        if is_mq0:
            mq0_all += 1

        supports = False
        if is_sub:
            # Verify exact allele bases across [p0, p0 + len(ref_u)) with no internal indel
            pairs = rec.get_aligned_pairs(matches_only=False)
            ref_to_q: dict[int, int | None] = {}
            in_span_insertion = False
            for qp, rp in pairs:
                if rp is not None and p0 <= rp < p0 + len(ref_u):
                    ref_to_q[rp] = qp
                elif rp is None and len(ref_to_q) > 0 and len(ref_to_q) < len(ref_u):
                    in_span_insertion = True
            if not in_span_insertion and len(ref_to_q) == len(ref_u):
                ok = True
                for off, ab in enumerate(alt_u):
                    qp = ref_to_q.get(p0 + off)
                    if qp is None or qseq[qp].upper() != ab:
                        ok = False
                        break
                supports = ok
        else:
            supports = _read_supports_indel(rec, fa, chrom, p0, ref_u, alt_u, eq_info)

        if supports:
            ao += 1
            if is_mq0:
                mq0_alt += 1
            if is_mnv:
                cis_reads += 1

    return {
        "bam_dp": dp,
        "bam_ao": ao,
        "bam_af": round(ao / dp, 4) if dp > 0 else 0.0,
        "bam_cis_reads": cis_reads if is_mnv else 0,
        "bam_mapq0_frac_all": round(mq0_all / dp, 4) if dp > 0 else 0.0,
        "bam_mapq0_frac_alt": round(mq0_alt / ao, 4) if ao > 0 else None,
        "bam_mapq0_frac_effective": round((mq0_alt / ao) if ao >= 2 else (mq0_all / dp if dp > 0 else 0.0), 4),
    }


def _passes_profile(call: dict[str, Any], profile: OperatingProfile) -> bool:
    eps = 1e-7  # Account for VCF/pysam IEEE-754 float32 storage of QUAL and AF
    if profile.require_pass and not call["passed"]:
        return False
    if call["qual"] + eps < profile.min_qual:
        return False
    if call["af"] + eps < profile.min_af:
        return False
    if call["ao"] < profile.min_ao:
        return False
    return True


def load_vcf_calls(
    vcf_path: Path, fa: pysam.FastaFile, profile: OperatingProfile
) -> tuple[dict[tuple, dict[str, Any]], set[tuple], set[tuple]]:
    """Load left-normalised VCF calls returning (exact_raw_map, called_exact_set, called_atom_set)."""
    exact_map: dict[tuple, dict[str, Any]] = {}
    called_exact: set[tuple] = set()
    called_atom: set[tuple] = set()

    with pysam.VariantFile(str(vcf_path)) as vf:
        for rec in vf:
            if not rec.alts:
                continue
            dp = int(rec.info.get("DP", 0) or 0) if "DP" in rec.info else 0
            aos_raw = rec.info.get("AO", ()) if "AO" in rec.info else ()
            if isinstance(aos_raw, (int, float)):
                aos = (int(aos_raw),)
            else:
                aos = tuple(int(x) for x in aos_raw) if aos_raw else ()

            af_raw = rec.info.get("AF", ()) if "AF" in rec.info else ()
            if isinstance(af_raw, (int, float)):
                afs = (float(af_raw),)
            else:
                afs = tuple(float(x) for x in af_raw) if af_raw else ()

            # Support FORMAT-level AO/AD/AF/DP if INFO lacks them (e.g. VarDict / Mutect2)
            sample_dp = dp
            sample_ad = None
            sample_af = None
            if len(rec.samples) > 0:
                s0 = next(iter(rec.samples.values()))
                if sample_dp == 0 and "DP" in s0 and s0["DP"] is not None:
                    sample_dp = int(s0["DP"])
                if "AD" in s0 and s0["AD"] is not None:
                    sample_ad = s0["AD"]
                if "AF" in s0 and s0["AF"] is not None:
                    v = s0["AF"]
                    sample_af = (float(v),) if isinstance(v, (int, float)) else tuple(float(x) for x in v)

            q = float(rec.qual) if rec.qual is not None else 0.0
            flt_keys = list(rec.filter.keys())
            passed = len(flt_keys) == 0 or ("PASS" in flt_keys)

            for idx, alt in enumerate(rec.alts):
                if alt is None or alt == "*":
                    continue
                if idx < len(aos):
                    ao = int(aos[idx])
                elif sample_ad is not None and (idx + 1) < len(sample_ad) and sample_ad[idx + 1] is not None:
                    ao = int(sample_ad[idx + 1])
                else:
                    ao = 0

                eff_dp = sample_dp if sample_dp > 0 else (int(sum(x for x in sample_ad if x is not None)) if sample_ad else 0)
                if profile.caller_family == "freebayes" and eff_dp > 0 and (idx < len(aos) or sample_ad is not None):
                    # In FreeBayes --pooled-continuous, INFO/AF reflects diploid GT (0.0 when GT=0/0);
                    # always derive empirical somatic VAF from allele-specific AO / DP.
                    af = ao / eff_dp
                elif idx < len(afs):
                    af = float(afs[idx])
                elif sample_af is not None and idx < len(sample_af):
                    af = float(sample_af[idx])
                elif eff_dp > 0:
                    af = ao / eff_dp
                else:
                    af = 0.0

                if ao == 0 and af > 0.0 and eff_dp > 0:
                    ao = int(round(af * eff_dp))

                k = left_normalize(fa, rec.chrom, int(rec.pos), rec.ref, alt)
                entry = {
                    "qual": q,
                    "dp": eff_dp,
                    "ao": ao,
                    "af": round(af, 6),
                    "passed": passed,
                    "filters": flt_keys if flt_keys else ["PASS"],
                }
                passes = _passes_profile(entry, profile)
                entry["passes_profile"] = passes

                # Keep the best-scoring entry if duplicate normalized keys appear
                prev = exact_map.get(k)
                if prev is None or (passes and not prev["passes_profile"]) or (passes == prev["passes_profile"] and q > prev["qual"]):
                    exact_map[k] = entry

                if passes:
                    called_exact.add(k)
                    c, p, rn, an = k
                    if len(rn) == len(an) and len(rn) > 1:
                        for off, (rb, ab) in enumerate(zip(rn, an)):
                            if rb != ab:
                                called_atom.add((c, p + off, rb, ab))
                    else:
                        called_atom.add(k)

    return exact_map, called_exact, called_atom


def attribute_event(
    ev: dict[str, Any],
    has_l2: bool,
    has_l3a: bool,
    has_l3b: bool,
    profile: OperatingProfile,
) -> dict[str, Any]:
    """Deterministic five-layer short-variant attribution with explicit conflict & confidence reporting."""
    # Layer 4 exact TP (with optional Layer 3a probe-failure diagnostic)
    if ev["layer4_called_exact"]:
        if has_l3a and ev["layer3a_exact_alt"] <= 1 and ev["layer3a_fuzzy_alt"] >= 5:
            return {"status": "diagnosed", "confidence": "confirmed", "labels": ["fastq_probe_failure_flank_err"]}
        return {"status": "true_positive", "confidence": "confirmed", "labels": ["no_fault_tp"]}

    # Layer 2 check: distinguish False vs None (unknown/missing key in log!)
    l2_val = ev.get("layer2_injected")
    if has_l2 and l2_val is False:
        return {"status": "diagnosed", "confidence": "confirmed", "labels": ["template_injection_failure"]}

    labels: list[str] = []
    confidences: list[str] = []

    # Layer 3a vs 3b cross-check (detect explicit strong/weak evidence conflict instead of forcing dropout!)
    # Because basic physical support in this framework is >= 2 reads, BAM AO >= 2 against FASTQ fuzzy <= 1
    # must never be confirmed as stochastic dropout: BAM AO >= 5 -> strong conflict; BAM AO 2-4 -> weak conflict.
    if has_l3a and ev["layer3a_fuzzy_alt"] <= 1:
        if has_l3b and ev["layer3b_bam_ao"] >= 5:
            labels.append("evidence_conflict_fastq_vs_bam")
            confidences.append("conflict")
        elif has_l3b and ev["layer3b_bam_ao"] >= 2:
            labels.append("weak_conflict_low_fastq_vs_bam")
            confidences.append("conflict")
        else:
            if has_l2 and l2_val is True:
                labels.append("physical_stochastic_dropout")
                confidences.append("confirmed")
            else:
                labels.append("physical_dropout_or_unverified_injection")
                confidences.append("consistent_with")
    elif not has_l3a and has_l3b and ev["layer3b_bam_ao"] <= 1:
        labels.append("low_bam_support_unverified_raw_reads")
        confidences.append("consistent_with")

    # Layer 3b alignment ambiguity (variant-supporting reads MAPQ=0 when bam_ao>=2, else all reads)
    if has_l3b:
        mq0_eff = ev["layer3b_bam_mapq0_frac_effective"]
        if mq0_eff >= 0.50:
            labels.append("alignment_mapq0_ambiguity")
            confidences.append("confirmed" if ev["layer3b_bam_ao"] >= 2 else "consistent_with")

    # Layer 4 MNV splitting (requires passed constituent SNVs AND physical BAM cis phasing when L3b active)
    if ev["layer4_constituents_called"]:
        if not has_l3b:
            labels.append("caller_mnv_splitting")
            confidences.append("consistent_with")
        elif ev.get("layer3b_bam_cis_reads", ev["layer3b_bam_ao"]) >= 2:
            labels.append("caller_mnv_splitting")
            confidences.append("confirmed")

    # Layer 4 raw-emitted threshold / diploid-QUAL collapse (strictly caller-profile aware!)
    if ev["layer4_raw_emitted"]:
        eps = 1e-7
        raw_ao = ev["layer4_raw_ao"]
        raw_af = ev["layer4_raw_af"]
        raw_q = ev["layer4_raw_qual"]
        raw_pass = ev["layer4_raw_passed"]
        if (
            profile.caller_family == "freebayes"
            and profile.min_qual > 0.0
            and raw_ao >= 5
            and raw_af + eps >= profile.min_af
            and raw_q + eps < profile.min_qual
        ):
            # Layer 2 injection logs verify template injection, not counterfactual ploidy-model causality;
            # therefore mechanistic attribution to diploid QUAL collapse is always tagged `consistent_with`.
            labels.append("caller_diploid_qual_collapse")
            confidences.append("consistent_with")
        elif raw_ao >= 2:
            # Distinguishes AF boundary, PASS filter, or generic score threshold miss
            if raw_af + eps < profile.min_af:
                labels.append("caller_af_threshold_miss")
            elif profile.require_pass and not raw_pass:
                labels.append("caller_filter_rejected")
            elif raw_q + eps < profile.min_qual or raw_ao < profile.min_ao:
                labels.append("caller_score_or_ao_threshold_miss")
            if labels and labels[-1].startswith("caller_"):
                confidences.append("confirmed")

    if not labels:
        return {"status": "unknown", "confidence": "unknown", "labels": ["unknown_insufficient_evidence"]}

    if "conflict" in confidences:
        overall_conf = "conflict"
    elif all(c == "confirmed" for c in confidences):
        overall_conf = "confirmed"
    else:
        overall_conf = "consistent_with"
    return {"status": "diagnosed", "confidence": overall_conf, "labels": sorted(set(labels))}


def run_self_contained_smoke(out_path: Path) -> None:
    """Zero-dependency smoke test verifying profile gating, conflict detection, missing L2 key, and partial mode."""
    t0 = time.perf_counter()
    prof_fb = PROFILES["freebayes_qual_a"]
    prof_lf = PROFILES["lofreq_op_a"]
    fixtures = [
        # 1. Clean TP
        {"event_id": "SMOKE_TP", "layer2_injected": True, "layer3a_exact_alt": 18, "layer3a_fuzzy_alt": 18, "layer3b_bam_ao": 18, "layer3b_bam_cis_reads": 0, "layer3b_bam_mapq0_frac_effective": 0.0, "layer4_called_exact": True, "layer4_constituents_called": False, "layer4_raw_emitted": True, "layer4_raw_ao": 18, "layer4_raw_af": 0.15, "layer4_raw_qual": 120.0, "layer4_raw_passed": True},
        # 2. ALT / alignment MAPQ=0 ambiguity
        {"event_id": "SMOKE_MAPQ0", "layer2_injected": True, "layer3a_exact_alt": 14, "layer3a_fuzzy_alt": 14, "layer3b_bam_ao": 14, "layer3b_bam_cis_reads": 0, "layer3b_bam_mapq0_frac_effective": 1.0, "layer4_called_exact": False, "layer4_constituents_called": False, "layer4_raw_emitted": False, "layer4_raw_ao": 0, "layer4_raw_af": 0.0, "layer4_raw_qual": 0.0, "layer4_raw_passed": False},
        # 3. MNV split with cis BAM reads
        {"event_id": "SMOKE_MNV_SPLIT", "layer2_injected": True, "layer3a_exact_alt": 22, "layer3a_fuzzy_alt": 22, "layer3b_bam_ao": 22, "layer3b_bam_cis_reads": 22, "layer3b_bam_mapq0_frac_effective": 0.0, "layer4_called_exact": False, "layer4_constituents_called": True, "layer4_raw_emitted": False, "layer4_raw_ao": 0, "layer4_raw_af": 0.0, "layer4_raw_qual": 0.0, "layer4_raw_passed": False},
        # 4. FreeBayes diploid QUAL collapse
        {"event_id": "SMOKE_QUAL_COLLAPSE", "layer2_injected": True, "layer3a_exact_alt": 12, "layer3a_fuzzy_alt": 12, "layer3b_bam_ao": 12, "layer3b_bam_cis_reads": 0, "layer3b_bam_mapq0_frac_effective": 0.0, "layer4_called_exact": False, "layer4_constituents_called": False, "layer4_raw_emitted": True, "layer4_raw_ao": 12, "layer4_raw_af": 0.08, "layer4_raw_qual": 0.0, "layer4_raw_passed": True},
        # 5. Evidence conflict: FASTQ=0 but BAM AO=10 (must NOT force stochastic dropout!)
        {"event_id": "SMOKE_CONFLICT", "layer2_injected": True, "layer3a_exact_alt": 0, "layer3a_fuzzy_alt": 0, "layer3b_bam_ao": 10, "layer3b_bam_cis_reads": 0, "layer3b_bam_mapq0_frac_effective": 0.0, "layer4_called_exact": False, "layer4_constituents_called": False, "layer4_raw_emitted": False, "layer4_raw_ao": 0, "layer4_raw_af": 0.0, "layer4_raw_qual": 0.0, "layer4_raw_passed": False},
        # 6. Missing Layer 2 key (None) must NOT trigger template_injection_failure
        {"event_id": "SMOKE_MISSING_L2", "layer2_injected": None, "layer3a_exact_alt": 0, "layer3a_fuzzy_alt": 0, "layer3b_bam_ao": 0, "layer3b_bam_cis_reads": 0, "layer3b_bam_mapq0_frac_effective": 0.0, "layer4_called_exact": False, "layer4_constituents_called": False, "layer4_raw_emitted": False, "layer4_raw_ao": 0, "layer4_raw_af": 0.0, "layer4_raw_qual": 0.0, "layer4_raw_passed": False},
        # 7. Honest Unknown
        {"event_id": "SMOKE_UNKNOWN", "layer2_injected": True, "layer3a_exact_alt": 4, "layer3a_fuzzy_alt": 4, "layer3b_bam_ao": 4, "layer3b_bam_cis_reads": 0, "layer3b_bam_mapq0_frac_effective": 0.08, "layer4_called_exact": False, "layer4_constituents_called": False, "layer4_raw_emitted": False, "layer4_raw_ao": 0, "layer4_raw_af": 0.0, "layer4_raw_qual": 0.0, "layer4_raw_passed": False},
    ]
    res_full = {f["event_id"]: attribute_event(f, True, True, True, prof_fb) for f in fixtures}
    res_partial = {f["event_id"]: attribute_event(f, False, True, True, prof_fb) for f in fixtures}
    res_lf_non_fb = attribute_event(fixtures[3], True, True, True, prof_lf)

    assert res_full["SMOKE_TP"]["labels"] == ["no_fault_tp"]
    assert res_full["SMOKE_MAPQ0"]["labels"] == ["alignment_mapq0_ambiguity"]
    assert res_full["SMOKE_MNV_SPLIT"]["labels"] == ["caller_mnv_splitting"]
    assert res_full["SMOKE_QUAL_COLLAPSE"]["labels"] == ["caller_diploid_qual_collapse"]
    assert res_full["SMOKE_CONFLICT"]["labels"] == ["evidence_conflict_fastq_vs_bam"]
    assert res_full["SMOKE_CONFLICT"]["confidence"] == "conflict"
    assert res_full["SMOKE_MISSING_L2"]["labels"] == ["physical_dropout_or_unverified_injection"]
    assert res_full["SMOKE_UNKNOWN"]["labels"] == ["unknown_insufficient_evidence"]
    # Non-FreeBayes caller must NOT be mislabelled as FreeBayes diploid QUAL collapse
    assert res_lf_non_fb["labels"] == ["caller_score_or_ao_threshold_miss"]

    payload = {
        "mode": "smoke_test",
        "scope": "standalone_short_variant_truth_event_auditor",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
        "full_5layer_results": res_full,
        "partial_realdata_mode_results": res_partial,
        "non_freebayes_profile_check": res_lf_non_fb,
        "smoke_pass": True,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


def resolve_profile(args: argparse.Namespace) -> OperatingProfile:
    base = PROFILES[args.profile]
    return OperatingProfile(
        name=args.profile,
        caller_family=args.caller_family if args.caller_family is not None else base.caller_family,
        min_qual=args.min_qual if args.min_qual is not None else base.min_qual,
        min_af=args.min_af if args.min_af is not None else base.min_af,
        min_ao=args.min_ao if args.min_ao is not None else base.min_ao,
        require_pass=args.require_pass if args.require_pass is not None else base.require_pass,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Standalone Short-Variant Truth-Event Auditor CLI (Five-Layer Physical Truth Framework). "
            "Audits SNV, indel, and cis-MNV truth events across FASTQ, BAM, and VCF layers. "
            "For full multi-modality CNA/SV/FP/RTG evaluation, see dedicated scripts in src/nargab_rev2/."
        )
    )
    ap.add_argument("--smoke-test", action="store_true", help="Run self-contained zero-data verification smoke test")
    ap.add_argument("--fasta", type=Path, help="Reference genome FASTA (indexed with .fai)")
    ap.add_argument("--truth", type=Path, help="Short-variant truth TSV (columns: event_id, chrom, pos, ref, alt)")
    ap.add_argument("--fastq-r1", type=Path, default=None, help="Optional R1 FASTQ(.gz) for Layer 3a raw-read probing")
    ap.add_argument("--fastq-r2", type=Path, default=None, help="Optional R2 FASTQ(.gz) for Layer 3a raw-read probing")
    ap.add_argument("--bam", type=Path, default=None, help="Optional coordinate-sorted indexed BAM for Layer 3b")
    ap.add_argument("--vcf", type=Path, default=None, help="Caller VCF(.gz) for Layer 4 scoring")
    ap.add_argument("--layer2-log", type=Path, default=None, help="Optional JSON mapping event_id -> bool (missing keys treated as unknown)")
    ap.add_argument("--profile", choices=sorted(PROFILES.keys()), default="freebayes_qual_a", help="Caller operating-point profile (default: freebayes_qual_a)")
    ap.add_argument("--caller-family", choices=["freebayes", "lofreq", "vardict", "generic"], default=None, help="Override caller family")
    ap.add_argument("--min-qual", type=float, default=None, help="Override minimum QUAL threshold")
    ap.add_argument("--min-af", type=float, default=None, help="Override minimum AF threshold")
    ap.add_argument("--min-ao", type=int, default=None, help="Override minimum AO threshold")
    pass_grp = ap.add_mutually_exclusive_group()
    pass_grp.add_argument("--require-pass", dest="require_pass", action="store_true", default=None, help="Require PASS/empty FILTER")
    pass_grp.add_argument("--no-require-pass", dest="require_pass", action="store_false", help="Do not require PASS FILTER")
    ap.add_argument("--max-flank-mm", type=int, default=2, help="Max flanking mismatches for Layer 3a fuzzy probe (default: 2)")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    args = ap.parse_args()

    if args.smoke_test:
        run_self_contained_smoke(args.out)
        return

    if not args.fasta or not args.truth or not args.vcf:
        ap.error("--fasta, --truth, and --vcf are required unless --smoke-test is passed.")

    t0 = time.perf_counter()
    profile = resolve_profile(args)
    fa = pysam.FastaFile(str(args.fasta))
    l2_map = json.loads(args.layer2_log.read_text()) if args.layer2_log else None
    has_l2 = l2_map is not None
    fq_list = [p for p in (args.fastq_r1, args.fastq_r2) if p is not None]
    has_l3a = len(fq_list) > 0
    has_l3b = args.bam is not None

    with args.truth.open() as fh:
        raw_truth = list(csv.DictReader(fh, delimiter="\t"))

    truth_rows = []
    probes = []
    for r in raw_truth:
        ch, pos1, ref, alt = left_normalize(fa, r["chrom"], int(r["pos"]), r["ref"], r["alt"])
        row = {"event_id": r["event_id"], "chrom": ch, "pos": pos1, "ref": ref, "alt": alt}
        truth_rows.append(row)
        if has_l3a:
            rp, ap_s, fl = build_variant_probes(fa, ch, pos1, ref, alt)
            probes.append({"event_id": r["event_id"], "ref_probe": rp, "alt_probe": ap_s, "flank": fl, "alt": alt})

    fq_counts = probe_fastq_pair(fq_list, probes, max_flank_mm=args.max_flank_mm) if has_l3a else {}
    bam_fh = pysam.AlignmentFile(str(args.bam), "rb") if has_l3b else None
    exact_vcf, called_exact, called_atom = load_vcf_calls(args.vcf, fa, profile)

    events_out = []
    for r in truth_rows:
        eid, ch, pos1, ref, alt = r["event_id"], r["chrom"], r["pos"], r["ref"], r["alt"]
        fq_c = fq_counts.get(eid, {"exact_alt": 0, "fuzzy_alt": 0, "exact_ref": 0})
        if bam_fh:
            bm = inspect_bam_locus(bam_fh, fa, ch, pos1, ref, alt)
        else:
            bm = {
                "bam_dp": 0, "bam_ao": 0, "bam_af": 0.0, "bam_cis_reads": 0,
                "bam_mapq0_frac_all": 0.0, "bam_mapq0_frac_alt": None, "bam_mapq0_frac_effective": 0.0,
            }
        k = (ch, pos1, ref, alt)
        vc = exact_vcf.get(k)
        constit_hit = False
        if len(ref) == len(alt) and len(ref) > 1:
            constits = [(ch, pos1 + i, rb, ab) for i, (rb, ab) in enumerate(zip(ref, alt)) if rb != ab]
            constit_hit = bool(constits) and all(c in called_atom for c in constits)

        l2_val = None
        if has_l2 and eid in l2_map and l2_map[eid] is not None:
            l2_val = bool(l2_map[eid])

        ev_rec = {
            "event_id": eid,
            "chrom": ch, "pos": pos1, "ref": ref, "alt": alt,
            "layer2_injected": l2_val,
            "layer3a_exact_alt": fq_c["exact_alt"],
            "layer3a_fuzzy_alt": fq_c["fuzzy_alt"],
            "layer3b_bam_dp": bm["bam_dp"],
            "layer3b_bam_ao": bm["bam_ao"],
            "layer3b_bam_af": bm["bam_af"],
            "layer3b_bam_cis_reads": bm["bam_cis_reads"],
            "layer3b_bam_mapq0_frac_all": bm["bam_mapq0_frac_all"],
            "layer3b_bam_mapq0_frac_alt": bm["bam_mapq0_frac_alt"],
            "layer3b_bam_mapq0_frac_effective": bm["bam_mapq0_frac_effective"],
            "layer4_called_exact": k in called_exact,
            "layer4_constituents_called": constit_hit,
            "layer4_raw_emitted": vc is not None,
            "layer4_raw_ao": vc["ao"] if vc else 0,
            "layer4_raw_af": vc["af"] if vc else 0.0,
            "layer4_raw_qual": vc["qual"] if vc else 0.0,
            "layer4_raw_passed": vc["passed"] if vc else False,
        }
        ev_rec["attribution"] = attribute_event(ev_rec, has_l2, has_l3a, has_l3b, profile)
        events_out.append(ev_rec)

    if bam_fh:
        bam_fh.close()
    fa.close()

    report = {
        "scope": "standalone_short_variant_truth_event_auditor",
        "supported_modalities": ["SNV", "INDEL", "cis-MNV"],
        "unsupported_in_cli_use_study_scripts": [
            "CNA copy-state / bin-survival auditing (src/nargab_rev2/run_mc4_addons_and_analyze.py)",
            "DNA fusion breakend auditing (src/nargab/run_exp_c_bwa.py & run_mc5_ref_mapq_ablation.py)",
            "Truth-external FP/TN VCF auditing & RTG vcfeval haplotype-equivalent scoring (src/nargab_rev2/run_mc6_mc9_analyze.py)",
        ],
        "mode": "full_5layer" if (has_l2 and has_l3a and has_l3b) else "partial_realdata",
        "profile": asdict(profile),
        "layers_active": {"L1": True, "L2": has_l2, "L3a": has_l3a, "L3b": has_l3b, "L4": True},
        "n_events": len(events_out),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "events": events_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Audited {len(events_out)} short-variant events ({profile.name}) in {report['elapsed_sec']}s -> {args.out}")


if __name__ == "__main__":
    main()
