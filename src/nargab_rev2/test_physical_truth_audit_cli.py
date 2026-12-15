#!/usr/bin/env python3
"""Unit and optional SEQC2 integration regression suite for physical_truth_audit_cli.py (P0-01/02/03, P1-01).

Usage:
  # Zero-data portable unit tests (works on any machine / fresh clone without external datasets):
  python src/nargab_rev2/test_physical_truth_audit_cli.py --unit-only

  # Full suite (runs unit tests + SEQC2 16-event integration parity check when local SEQC2 BAMs exist,
  # or skips SEQC2 cleanly with an explicit note if external assets are absent):
  python src/nargab_rev2/test_physical_truth_audit_cli.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pysam

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab_rev2 import physical_truth_audit_cli as cli

CLI_PATH = Path(__file__).resolve().parent / "physical_truth_audit_cli.py"


def _make_bam(bam_path: Path, chrom: str, ref_len: int, reads: list[dict]) -> None:
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": chrom, "LN": ref_len}]}
    unsorted = bam_path.with_suffix(".unsorted.bam")
    with pysam.AlignmentFile(str(unsorted), "wb", header=header) as out:
        for r in reads:
            a = pysam.AlignedSegment()
            a.query_name = r["qname"]
            a.query_sequence = r["seq"]
            a.flag = r.get("flag", 0)
            a.reference_id = 0
            a.reference_start = r["start"]
            a.mapping_quality = r.get("mapq", 60)
            a.cigartuples = r["cigar"]
            a.query_qualities = pysam.qualitystring_to_array("I" * len(r["seq"]))
            out.write(a)
    pysam.sort("-o", str(bam_path), str(unsorted))
    pysam.index(str(bam_path))
    unsorted.unlink()


def test_p0_02_bam_indel_and_mapq() -> dict:
    """Verify exact local-allele indel support, homopolymer equivalence, supplementary exclusion & alt-read MAPQ."""
    ref_seq = (
        "ACGTACGTACGTACGTACGT"  # 0..20
        "GCTAGCTAGCTAGCTAGCTA"  # 20..40
        "AAAAAAATGCCGTAGCTAGC"  # 40..60
        "TGCATGCATGCATGCATGCA"  # 60..80
        "CGTACGTACGTACGTACGTA"  # 80..100
        "ATCGATCGATCGATCGATCG"  # 100..120
    )
    assert len(ref_seq) == 120

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fa_p = tdir / "ref.fa"
        fa_p.write_text(f">chrT\n{ref_seq}\n")
        pysam.faidx(str(fa_p))
        fa = pysam.FastaFile(str(fa_p))

        assert ref_seq[24] == "G"
        ins_reads = [
            {"qname": "exact_ins", "start": 10, "seq": ref_seq[10:25] + "TT" + ref_seq[25:60], "cigar": [(0, 15), (1, 2), (0, 35)]},
            {"qname": "other_pos_ins", "start": 10, "seq": ref_seq[10:40] + "TT" + ref_seq[40:60], "cigar": [(0, 30), (1, 2), (0, 20)]},
            {"qname": "wrong_len_ins", "start": 10, "seq": ref_seq[10:25] + "TTT" + ref_seq[25:60], "cigar": [(0, 15), (1, 3), (0, 35)]},
            {"qname": "wrong_seq_ins", "start": 10, "seq": ref_seq[10:25] + "CC" + ref_seq[25:60], "cigar": [(0, 15), (1, 2), (0, 35)]},
            {"qname": "supp_ins", "start": 10, "seq": ref_seq[10:25] + "TT" + ref_seq[25:60], "cigar": [(0, 15), (1, 2), (0, 35)], "flag": 0x800},
            {"qname": "dup_ins", "start": 10, "seq": ref_seq[10:25] + "TT" + ref_seq[25:60], "cigar": [(0, 15), (1, 2), (0, 35)], "flag": 0x400},
            {"qname": "ref_read", "start": 10, "seq": ref_seq[10:60], "cigar": [(0, 50)]},
        ]
        bam_ins = tdir / "ins.bam"
        _make_bam(bam_ins, "chrT", 120, ins_reads)
        with pysam.AlignmentFile(str(bam_ins), "rb") as bf:
            res_ins = cli.inspect_bam_locus(bf, fa, "chrT", 25, "G", "GTT")
        assert res_ins["bam_dp"] == 5 and res_ins["bam_ao"] == 1

        assert ref_seq[38:48] == "TAAAAAAAAT"
        del_reads = [
            {"qname": "hp_left_del", "start": 20, "seq": ref_seq[20:39] + ref_seq[40:80], "cigar": [(0, 19), (2, 1), (0, 40)]},
            {"qname": "hp_right_del", "start": 20, "seq": ref_seq[20:46] + ref_seq[47:80], "cigar": [(0, 26), (2, 1), (0, 33)]},
            {"qname": "other_pos_del", "start": 20, "seq": ref_seq[20:65] + ref_seq[66:80], "cigar": [(0, 45), (2, 1), (0, 14)]},
            {"qname": "wrong_len_del", "start": 20, "seq": ref_seq[20:39] + ref_seq[41:80], "cigar": [(0, 19), (2, 2), (0, 39)]},
            {"qname": "ref_read", "start": 20, "seq": ref_seq[20:80], "cigar": [(0, 60)]},
        ]
        bam_del = tdir / "del.bam"
        _make_bam(bam_del, "chrT", 120, del_reads)
        with pysam.AlignmentFile(str(bam_del), "rb") as bf:
            res_del = cli.inspect_bam_locus(bf, fa, "chrT", 39, "TA", "T")
        assert res_del["bam_dp"] == 5 and res_del["bam_ao"] == 2

        assert ref_seq[30] == "T"
        mq_reads = [{"qname": f"ref_{i}", "start": 10, "seq": ref_seq[10:60], "cigar": [(0, 50)], "mapq": 60} for i in range(18)]
        for i in range(2):
            alt_s = ref_seq[10:30] + "G" + ref_seq[31:60]
            mq_reads.append({"qname": f"alt_{i}", "start": 10, "seq": alt_s, "cigar": [(0, 50)], "mapq": 0})
        bam_mq = tdir / "mq.bam"
        _make_bam(bam_mq, "chrT", 120, mq_reads)
        with pysam.AlignmentFile(str(bam_mq), "rb") as bf:
            res_mq = cli.inspect_bam_locus(bf, fa, "chrT", 31, "T", "G")
        assert res_mq["bam_ao"] == 2 and res_mq["bam_dp"] == 20
        assert res_mq["bam_mapq0_frac_all"] == 0.1 and res_mq["bam_mapq0_frac_alt"] == 1.0 and res_mq["bam_mapq0_frac_effective"] == 1.0
        fa.close()
    return {"ins_test": res_ins, "homopolymer_del_test": res_del, "alt_read_mapq0_test": res_mq, "pass": True}


def test_p0_01_profiles_and_boundaries() -> dict:
    """Verify QUAL/AF/AO/PASS boundary enforcement across freebayes_qual_a, freebayes_ao5_af4, and lofreq_op_a."""
    ref_seq = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fa_p = tdir / "ref.fa"
        fa_p.write_text(f">chrT\n{ref_seq}\n")
        pysam.faidx(str(fa_p))
        fa = pysam.FastaFile(str(fa_p))

        vcf_p = tdir / "test.vcf"
        vcf_p.write_text(
            "##fileformat=VCFv4.2\n"
            "##contig=<ID=chrT,length=40>\n"
            '##FILTER=<ID=LowQual,Description="LowQual">\n'
            '##FILTER=<ID=sb_fdr,Description="StrandBias">\n'
            '##INFO=<ID=DP,Number=1,Type=Integer,Description="DP">\n'
            '##INFO=<ID=AO,Number=A,Type=Integer,Description="AO">\n'
            '##INFO=<ID=AF,Number=A,Type=Float,Description="AF">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            "chrT\t5\t.\tA\tG\t0.0101\tLowQual\tDP=100;AO=4;AF=0.04\n"
            "chrT\t9\t.\tA\tG\t0.0100\tPASS\tDP=125;AO=10;AF=0.08\n"
            "chrT\t13\t.\tA\tG\t80.0\tPASS\tDP=250;AO=5;AF=0.02\n"
            "chrT\t17\t.\tA\tG\t25.0\tsb_fdr\tDP=100;AO=10;AF=0.10\n"
            "chrT\t21\t.\tA\tG\t25.0\tPASS\tDP=100;AO=10;AF=0.10\n"
        )

        _, ce_qa, _ = cli.load_vcf_calls(vcf_p, fa, cli.PROFILES["freebayes_qual_a"])
        _, ce_ao, _ = cli.load_vcf_calls(vcf_p, fa, cli.PROFILES["freebayes_ao5_af4"])
        _, ce_lf, _ = cli.load_vcf_calls(vcf_p, fa, cli.PROFILES["lofreq_op_a"])

        assert {k[1] for k in ce_qa} == {5, 17, 21}
        assert {k[1] for k in ce_ao} == {9, 17, 21}
        assert {k[1] for k in ce_lf} == {21}
        fa.close()
    return {
        "qual_a_called_positions": sorted(k[1] for k in ce_qa),
        "ao5_af4_called_positions": sorted(k[1] for k in ce_ao),
        "lofreq_op_a_called_positions": sorted(k[1] for k in ce_lf),
        "pass": True,
    }


def test_p1_01_conflict_matrix_and_qual_confidence() -> dict:
    """Verify FASTQ {0,1} x BAM AO {0,1,2,3,4,5} conflict boundary matrix & QUAL collapse consistent_with confidence."""
    prof_fb = cli.PROFILES["freebayes_qual_a"]
    matrix_results = {}
    for fq in (0, 1):
        for bam_ao in (0, 1, 2, 3, 4, 5):
            ev = {
                "event_id": f"MAT_FQ{fq}_BAM{bam_ao}",
                "layer2_injected": True,
                "layer3a_exact_alt": fq,
                "layer3a_fuzzy_alt": fq,
                "layer3b_bam_ao": bam_ao,
                "layer3b_bam_cis_reads": 0,
                "layer3b_bam_mapq0_frac_effective": 0.0,
                "layer4_called_exact": False,
                "layer4_constituents_called": False,
                "layer4_raw_emitted": False,
                "layer4_raw_ao": 0,
                "layer4_raw_af": 0.0,
                "layer4_raw_qual": 0.0,
                "layer4_raw_passed": False,
            }
            res = cli.attribute_event(ev, True, True, True, prof_fb)
            matrix_results[f"fq{fq}_bam{bam_ao}"] = res
            if bam_ao <= 1:
                assert res["labels"] == ["physical_stochastic_dropout"] and res["confidence"] == "confirmed"
            elif 2 <= bam_ao <= 4:
                assert res["labels"] == ["weak_conflict_low_fastq_vs_bam"] and res["confidence"] == "conflict"
            else:
                assert res["labels"] == ["evidence_conflict_fastq_vs_bam"] and res["confidence"] == "conflict"

    # Verify diploid QUAL collapse is ALWAYS `consistent_with` even with Layer 2 log present (no counterfactual proof)
    ev_qc = {
        "event_id": "QC_CONF_CHECK",
        "layer2_injected": True,
        "layer3a_exact_alt": 12,
        "layer3a_fuzzy_alt": 12,
        "layer3b_bam_ao": 12,
        "layer3b_bam_cis_reads": 0,
        "layer3b_bam_mapq0_frac_effective": 0.0,
        "layer4_called_exact": False,
        "layer4_constituents_called": False,
        "layer4_raw_emitted": True,
        "layer4_raw_ao": 12,
        "layer4_raw_af": 0.08,
        "layer4_raw_qual": 0.0,
        "layer4_raw_passed": True,
    }
    res_qc_full = cli.attribute_event(ev_qc, True, True, True, prof_fb)
    res_qc_part = cli.attribute_event(ev_qc, False, False, True, prof_fb)
    assert res_qc_full["labels"] == ["caller_diploid_qual_collapse"] and res_qc_full["confidence"] == "consistent_with"
    assert res_qc_part["labels"] == ["caller_diploid_qual_collapse"] and res_qc_part["confidence"] == "consistent_with"
    return {
        "conflict_matrix_12_cases_pass": True,
        "qual_collapse_full_mode_confidence": res_qc_full["confidence"],
        "qual_collapse_partial_mode_confidence": res_qc_part["confidence"],
        "pass": True,
    }


def test_seqc2_16_events_parity() -> dict:
    """Optional integration test: run CLI on local wet-lab SEQC2 SPP_200X_10pct chr22 BAM + FreeBayes VCF."""
    mc7_work = Path(os.environ.get("GENE_NGS_MC7_WORK", ROOT / "data/nargab_rev2_work/mc7_external/run_work"))
    ref_prim = Path(os.environ.get("GENE_NGS_REF_PRIM", ROOT / "data/nargab_rev2_work/ref/hg38_primary_only.fa"))
    bed_p = mc7_work / "chr22_20p005_22_hc.bed"
    bam_p = mc7_work / "SPP_200X_10pct.nondup.bam"
    vcf_p = mc7_work / "calls_SPP_200X_10pct__20p005/SPP_200X_10pct__20p005.fb.vcf"

    missing = [str(p) for p in (ref_prim, bed_p, bam_p, vcf_p) if not p.exists()]
    if missing:
        return {
            "skipped": True,
            "reason": "External SEQC2 BAM/reference assets not present locally (run with --unit-only or stage SEQC2 files per SEQC2_SOURCE_MANIFEST.tsv).",
            "missing_paths": missing,
        }

    from src.nargab_rev2.run_mc7_external_eval import load_seqc2_truth_in_bed

    ivs = []
    for ln in bed_p.read_text().splitlines():
        if ln.strip() and not ln.startswith("#"):
            p = ln.split("\t")
            ivs.append((p[0], int(p[1]), int(p[2])))
    truth, _ = load_seqc2_truth_in_bed(ivs)
    hc_keys = sorted(k for k, v in truth.items() if v["tier"] == "HighConf")
    assert len(hc_keys) == 16

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        tr_tsv = tdir / "seqc2_primary_16.tsv"
        with tr_tsv.open("w") as fh:
            fh.write("event_id\tchrom\tpos\tref\talt\n")
            for i, (c, p, r, a) in enumerate(hc_keys, 1):
                fh.write(f"SEQC2_P{i:02d}\t{c}\t{p}\t{r}\t{a}\n")

        out_qa = tdir / "cli_qual_a.json"
        out_ao = tdir / "cli_ao5_af4.json"
        subprocess.run(
            [sys.executable, str(CLI_PATH), "--fasta", str(ref_prim), "--truth", str(tr_tsv),
             "--bam", str(bam_p), "--vcf", str(vcf_p), "--profile", "freebayes_qual_a", "--out", str(out_qa)],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(CLI_PATH), "--fasta", str(ref_prim), "--truth", str(tr_tsv),
             "--bam", str(bam_p), "--vcf", str(vcf_p), "--profile", "freebayes_ao5_af4", "--out", str(out_ao)],
            check=True,
        )
        r_qa = json.loads(out_qa.read_text())
        r_ao = json.loads(out_ao.read_text())

    qa_called = sum(1 for e in r_qa["events"] if e["layer4_called_exact"])
    ao_called = sum(1 for e in r_ao["events"] if e["layer4_called_exact"])
    qa_labels = Counter("+".join(e["attribution"]["labels"]) for e in r_qa["events"])
    ao_labels = Counter("+".join(e["attribution"]["labels"]) for e in r_ao["events"])

    assert qa_called == 0 and ao_called == 11
    return {
        "skipped": False,
        "n_events": 16,
        "qual_a_called": qa_called,
        "qual_a_elapsed_sec": r_qa["elapsed_sec"],
        "qual_a_attribution_counts": dict(qa_labels),
        "ao5_af4_called_raw": ao_called,
        "ao5_af4_attribution_counts": dict(ao_labels),
        "parity_with_main_raw_vcf_pass": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Unit & optional SEQC2 integration tests for physical_truth_audit_cli.py")
    ap.add_argument("--unit-only", action="store_true", help="Run zero-data unit tests only (skip SEQC2 integration test)")
    ap.add_argument("--require-seqc2", action="store_true", help="Fail if local SEQC2 assets are missing")
    args = ap.parse_args()

    res: dict = {}
    with tempfile.TemporaryDirectory() as td:
        smoke_p = Path(td) / "smoke.json"
        subprocess.run([sys.executable, str(CLI_PATH), "--smoke-test", "--out", str(smoke_p)], check=True, stdout=subprocess.DEVNULL)
        res["smoke_test"] = json.loads(smoke_p.read_text())["smoke_pass"]
    res["p0_02_bam_indel_and_mapq"] = test_p0_02_bam_indel_and_mapq()
    res["p0_01_profiles_and_boundaries"] = test_p0_01_profiles_and_boundaries()
    res["p1_01_conflict_matrix_and_qual_confidence"] = test_p1_01_conflict_matrix_and_qual_confidence()
    if not args.unit_only:
        seqc2_res = test_seqc2_16_events_parity()
        if args.require_seqc2 and seqc2_res.get("skipped"):
            raise SystemExit(f"ERROR: {seqc2_res['reason']}")
        res["seqc2_16_event_parity"] = seqc2_res
    else:
        res["seqc2_16_event_parity"] = {"skipped": True, "reason": "--unit-only flag passed"}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
