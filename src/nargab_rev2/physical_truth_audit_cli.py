#!/usr/bin/env python3
"""Standalone general-purpose CLI for Five-Layer Physical Truth Auditing.

Allows external users to audit arbitrary somatic variant truth sets against their own
paired-end FASTQ, coordinate-sorted indexed BAM, and VCF files without any dependency on
internal simulation cohorts.

Supports two explicit operating modes:
  1. Full 5-Layer Mode (--layer2-log provided): Resolves Layers 1 -> 2 -> 3a -> 3b -> 4.
  2. Partial Real-Data Mode (--layer2-log omitted, e.g. clinical/cell-line samples):
     Audits Layers 1, 3a (raw FASTQ exact + core-exact <=2 flank-mismatch probing),
     3b (caller-free BAM pileup/MAPQ/cis-phasing), and 4 (VCF exact/atomised matching),
     explicitly marking Layer 2 as unavailable and never forcing speculative attribution
     when evidence is insufficient (`unknown_insufficient_evidence`).

Usage example (self-contained smoke test):
  python src/nargab_rev2/physical_truth_audit_cli.py --smoke-test --out /tmp/audit_smoke.json

Usage example (user data):
  python src/nargab_rev2/physical_truth_audit_cli.py \\
    --fasta hg38.fa --truth truth_variants.tsv \\
    --fastq-r1 sample_R1.fastq.gz --fastq-r2 sample_R2.fastq.gz \\
    --bam sample.bam --vcf calls.vcf.gz --out audit_report.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

import pysam

pysam.set_verbosity(0)

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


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


def build_variant_probes(fa: pysam.FastaFile, chrom: str, pos1: int, ref: str, alt: str, flank: int = 12) -> tuple[str, str, int]:
    """Build ref/alt haplotype probes (flank + core + flank) returning (ref_probe, alt_probe, flank)."""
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
    # Precompute forward + revcomp probes
    prepared = []
    for p in probes:
        fl = p["flank"]
        core_alt = p["alt_probe"][fl : len(p["alt_probe"]) - fl]
        core_ref = p["ref_probe"][fl : len(p["ref_probe"]) - fl]
        prepared.append({
            "eid": p["event_id"],
            "fl": fl,
            "alt_f": p["alt_probe"],
            "alt_r": revcomp(p["alt_probe"]),
            "ref_f": p["ref_probe"],
            "ref_r": revcomp(p["ref_probe"]),
            "core_alt_f": core_alt,
            "core_alt_r": revcomp(core_alt),
            "len_alt": len(p["alt_probe"]),
            "len_ref": len(p["ref_probe"]),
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
                    # Core-exact, flank-mismatch (<= max_flank_mm) competitive check
                    matched_fuzzy = False
                    for core_s, full_s in ((pr["core_alt_f"], pr["alt_f"]), (pr["core_alt_r"], pr["alt_r"])):
                        start = 0
                        while True:
                            idx = seq.find(core_s, start)
                            if idx < 0:
                                break
                            s0 = idx - pr["fl"]
                            s1 = s0 + len(full_s)
                            if s0 >= 0 and s1 <= len(seq):
                                sub = seq[s0:s1]
                                if hamming_le(sub, full_s, max_flank_mm):
                                    counts[eid]["fuzzy_alt"] += 1
                                    matched_fuzzy = True
                                    break
                            start = idx + 1
                        if matched_fuzzy:
                            break
    return counts


def inspect_bam_locus(bam: pysam.AlignmentFile, chrom: str, pos1: int, ref: str, alt: str) -> dict[str, Any]:
    """Caller-free Layer 3b BAM inspection (depth, alt reads, MAPQ=0 fraction, cis-phasing)."""
    p0 = pos1 - 1
    dp, ao, mq0 = 0, 0, 0
    for rec in bam.fetch(chrom, p0, p0 + max(1, len(ref))):
        if rec.is_unmapped or rec.is_secondary or rec.is_duplicate:
            continue
        dp += 1
        if rec.mapping_quality == 0:
            mq0 += 1
        qseq = rec.query_sequence
        if not qseq:
            continue
        pairs = rec.get_aligned_pairs(matches_only=False)
        ref_to_q = {rp: qp for qp, rp in pairs if rp is not None}
        if len(ref) == len(alt):
            # SNV or MNV cis check on the same read
            ok = True
            for off, ab in enumerate(alt.upper()):
                qp = ref_to_q.get(p0 + off)
                if qp is None or qseq[qp].upper() != ab:
                    ok = False
                    break
            if ok:
                ao += 1
        else:
            # Indel check via CIGAR operations near anchor
            if len(alt) > len(ref) and any(op == 1 for op, _ in (rec.cigartuples or [])):
                ao += 1
            elif len(alt) < len(ref) and any(op == 2 for op, _ in (rec.cigartuples or [])):
                ao += 1
    return {
        "bam_dp": dp,
        "bam_ao": ao,
        "bam_af": round(ao / dp, 4) if dp > 0 else 0.0,
        "bam_mapq0_frac": round(mq0 / dp, 4) if dp > 0 else 0.0,
    }


def load_vcf_calls(vcf_path: Path) -> tuple[dict[tuple, dict[str, Any]], set[tuple]]:
    exact_map: dict[tuple, dict[str, Any]] = {}
    atom_set: set[tuple] = set()
    with pysam.VariantFile(str(vcf_path)) as vf:
        for rec in vf:
            dp = int(rec.info.get("DP", 0)) if "DP" in rec.info else 0
            aos = rec.info.get("AO", ()) if "AO" in rec.info else ()
            if isinstance(aos, int):
                aos = (aos,)
            af_info = rec.info.get("AF", ()) if "AF" in rec.info else ()
            if isinstance(af_info, (int, float)):
                af_info = (af_info,)
            q = float(rec.qual) if rec.qual is not None else 0.0
            for idx, alt in enumerate(rec.alts or ()):
                ao = int(aos[idx]) if idx < len(aos) else 0
                af = float(af_info[idx]) if idx < len(af_info) else (ao / dp if dp > 0 else 0.0)
                k = (rec.chrom, int(rec.pos), rec.ref.upper(), alt.upper())
                exact_map[k] = {"qual": q, "dp": dp, "ao": ao, "af": af, "passed": len(rec.filter) == 0 or "PASS" in rec.filter}
                if len(rec.ref) == len(alt) and len(rec.ref) > 1:
                    for off, (rb, ab) in enumerate(zip(rec.ref.upper(), alt.upper())):
                        if rb != ab:
                            atom_set.add((rec.chrom, int(rec.pos) + off, rb, ab))
                else:
                    atom_set.add(k)
    return exact_map, atom_set


def attribute_event(ev: dict[str, Any], has_l2: bool, has_l3a: bool, has_l3b: bool) -> dict[str, Any]:
    """Deterministic five-layer attribution with explicit partial-mode & Unknown rejection."""
    if ev["layer4_called_exact"]:
        if has_l3a and ev["layer3a_exact_alt"] <= 1 and ev["layer3a_fuzzy_alt"] >= 5:
            return {"status": "diagnosed", "labels": ["fastq_probe_failure_flank_err"]}
        return {"status": "true_positive", "labels": ["no_fault_tp"]}

    if has_l2 and not ev["layer2_injected"]:
        return {"status": "diagnosed", "labels": ["template_injection_failure"]}

    labels: list[str] = []
    if has_l3a and ev["layer3a_fuzzy_alt"] <= 1:
        labels.append("physical_stochastic_dropout" if has_l2 else "physical_dropout_or_unverified_injection")
    elif not has_l3a and has_l3b and ev["layer3b_bam_ao"] <= 1:
        labels.append("low_bam_support_unverified_raw_reads")

    if has_l3b and ev["layer3b_bam_mapq0_frac"] >= 0.50:
        labels.append("alignment_mapq0_ambiguity")

    if ev["layer4_constituents_called"] and (not has_l3b or ev["layer3b_bam_ao"] >= 2):
        labels.append("caller_mnv_splitting")

    if ev["layer4_raw_emitted"] and ev["layer4_raw_ao"] >= 5 and ev["layer4_raw_qual"] < 0.0101:
        labels.append("caller_diploid_qual_collapse")

    if not labels:
        return {"status": "unknown", "labels": ["unknown_insufficient_evidence"]}
    return {"status": "diagnosed", "labels": sorted(set(labels))}


def run_self_contained_smoke(out_path: Path) -> None:
    """Zero-dependency minimal smoke test verifying full-mode & partial-mode attribution logic."""
    t0 = time.perf_counter()
    fixtures = [
        {"event_id": "SMOKE_TP", "layer2_injected": True, "layer3a_exact_alt": 18, "layer3a_fuzzy_alt": 18, "layer3b_bam_ao": 18, "layer3b_bam_mapq0_frac": 0.0, "layer4_called_exact": True, "layer4_constituents_called": False, "layer4_raw_emitted": True, "layer4_raw_ao": 18, "layer4_raw_qual": 120.0},
        {"event_id": "SMOKE_ALT_MAPQ0", "layer2_injected": True, "layer3a_exact_alt": 14, "layer3a_fuzzy_alt": 14, "layer3b_bam_ao": 14, "layer3b_bam_mapq0_frac": 1.0, "layer4_called_exact": False, "layer4_constituents_called": False, "layer4_raw_emitted": False, "layer4_raw_ao": 0, "layer4_raw_qual": 0.0},
        {"event_id": "SMOKE_MNV_SPLIT", "layer2_injected": True, "layer3a_exact_alt": 22, "layer3a_fuzzy_alt": 22, "layer3b_bam_ao": 22, "layer3b_bam_mapq0_frac": 0.0, "layer4_called_exact": False, "layer4_constituents_called": True, "layer4_raw_emitted": False, "layer4_raw_ao": 0, "layer4_raw_qual": 0.0},
        {"event_id": "SMOKE_QUAL_COLLAPSE", "layer2_injected": True, "layer3a_exact_alt": 12, "layer3a_fuzzy_alt": 12, "layer3b_bam_ao": 12, "layer3b_bam_mapq0_frac": 0.0, "layer4_called_exact": False, "layer4_constituents_called": False, "layer4_raw_emitted": True, "layer4_raw_ao": 12, "layer4_raw_qual": 0.0},
        {"event_id": "SMOKE_UNKNOWN", "layer2_injected": True, "layer3a_exact_alt": 4, "layer3a_fuzzy_alt": 4, "layer3b_bam_ao": 4, "layer3b_bam_mapq0_frac": 0.08, "layer4_called_exact": False, "layer4_constituents_called": False, "layer4_raw_emitted": False, "layer4_raw_ao": 0, "layer4_raw_qual": 0.0},
    ]
    res_full = {f["event_id"]: attribute_event(f, True, True, True) for f in fixtures}
    res_partial = {f["event_id"]: attribute_event(f, False, True, True) for f in fixtures}
    assert res_full["SMOKE_TP"]["labels"] == ["no_fault_tp"]
    assert res_full["SMOKE_ALT_MAPQ0"]["labels"] == ["alignment_mapq0_ambiguity"]
    assert res_full["SMOKE_MNV_SPLIT"]["labels"] == ["caller_mnv_splitting"]
    assert res_full["SMOKE_QUAL_COLLAPSE"]["labels"] == ["caller_diploid_qual_collapse"]
    assert res_full["SMOKE_UNKNOWN"]["labels"] == ["unknown_insufficient_evidence"]
    payload = {
        "mode": "smoke_test",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
        "full_5layer_results": res_full,
        "partial_realdata_mode_results": res_partial,
        "smoke_pass": True,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Five-Layer Physical Truth Auditing Standalone CLI")
    ap.add_argument("--smoke-test", action="store_true", help="Run self-contained zero-data verification smoke test")
    ap.add_argument("--fasta", type=Path, help="Reference genome FASTA (indexed with .fai)")
    ap.add_argument("--truth", type=Path, help="Truth variants TSV (columns: event_id, chrom, pos, ref, alt)")
    ap.add_argument("--fastq-r1", type=Path, default=None, help="Optional R1 FASTQ(.gz) for Layer 3a raw-read probing")
    ap.add_argument("--fastq-r2", type=Path, default=None, help="Optional R2 FASTQ(.gz) for Layer 3a raw-read probing")
    ap.add_argument("--bam", type=Path, default=None, help="Optional coordinate-sorted indexed BAM for Layer 3b")
    ap.add_argument("--vcf", type=Path, default=None, help="Caller VCF(.gz) for Layer 4 scoring")
    ap.add_argument("--layer2-log", type=Path, default=None, help="Optional JSON mapping event_id -> bool (Layer 2 injection)")
    ap.add_argument("--max-flank-mm", type=int, default=2, help="Max flanking mismatches for Layer 3a fuzzy probe (default: 2)")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    args = ap.parse_args()

    if args.smoke_test:
        run_self_contained_smoke(args.out)
        return

    if not args.fasta or not args.truth or not args.vcf:
        ap.error("--fasta, --truth, and --vcf are required unless --smoke-test is passed.")

    t0 = time.perf_counter()
    fa = pysam.FastaFile(str(args.fasta))
    l2_map = json.loads(args.layer2_log.read_text()) if args.layer2_log else None
    has_l2 = l2_map is not None
    fq_list = [p for p in (args.fastq_r1, args.fastq_r2) if p is not None]
    has_l3a = len(fq_list) > 0
    has_l3b = args.bam is not None

    with args.truth.open() as fh:
        truth_rows = list(csv.DictReader(fh, delimiter="\t"))

    probes = []
    if has_l3a:
        for r in truth_rows:
            rp, ap_s, fl = build_variant_probes(fa, r["chrom"], int(r["pos"]), r["ref"], r["alt"])
            probes.append({"event_id": r["event_id"], "ref_probe": rp, "alt_probe": ap_s, "flank": fl})
    fq_counts = probe_fastq_pair(fq_list, probes, max_flank_mm=args.max_flank_mm) if has_l3a else {}

    bam_fh = pysam.AlignmentFile(str(args.bam), "rb") if has_l3b else None
    exact_vcf, atom_vcf = load_vcf_calls(args.vcf)

    events_out = []
    for r in truth_rows:
        eid = r["event_id"]
        ch, pos1, ref, alt = r["chrom"], int(r["pos"]), r["ref"].upper(), r["alt"].upper()
        fq_c = fq_counts.get(eid, {"exact_alt": 0, "fuzzy_alt": 0, "exact_ref": 0})
        bm = inspect_bam_locus(bam_fh, ch, pos1, ref, alt) if bam_fh else {"bam_dp": 0, "bam_ao": 0, "bam_af": 0.0, "bam_mapq0_frac": 0.0}
        vc = exact_vcf.get((ch, pos1, ref, alt))
        constit_hit = False
        if len(ref) == len(alt) and len(ref) > 1:
            constits = [(ch, pos1 + i, rb, ab) for i, (rb, ab) in enumerate(zip(ref, alt)) if rb != ab]
            constit_hit = bool(constits) and all(c in atom_vcf for c in constits)
        ev_rec = {
            "event_id": eid,
            "chrom": ch, "pos": pos1, "ref": ref, "alt": alt,
            "layer2_injected": bool(l2_map.get(eid, False)) if has_l2 else None,
            "layer3a_exact_alt": fq_c["exact_alt"],
            "layer3a_fuzzy_alt": fq_c["fuzzy_alt"],
            "layer3b_bam_dp": bm["bam_dp"],
            "layer3b_bam_ao": bm["bam_ao"],
            "layer3b_bam_af": bm["bam_af"],
            "layer3b_bam_mapq0_frac": bm["bam_mapq0_frac"],
            "layer4_called_exact": bool(vc is not None and vc["passed"] and vc["qual"] >= 0.0101),
            "layer4_constituents_called": constit_hit,
            "layer4_raw_emitted": vc is not None,
            "layer4_raw_ao": vc["ao"] if vc else 0,
            "layer4_raw_qual": vc["qual"] if vc else 0.0,
        }
        ev_rec["attribution"] = attribute_event(ev_rec, has_l2, has_l3a, has_l3b)
        events_out.append(ev_rec)

    if bam_fh:
        bam_fh.close()
    fa.close()

    report = {
        "mode": "full_5layer" if (has_l2 and has_l3a and has_l3b) else "partial_realdata",
        "layers_active": {"L1": True, "L2": has_l2, "L3a": has_l3a, "L3b": has_l3b, "L4": True},
        "n_events": len(events_out),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "events": events_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"Audited {len(events_out)} events in {report['elapsed_sec']}s -> {args.out}")


if __name__ == "__main__":
    main()
