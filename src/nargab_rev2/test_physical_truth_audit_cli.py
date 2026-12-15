#!/usr/bin/env python3
"""Comprehensive regression & SEQC2 parity test suite for physical_truth_audit_cli.py (P0-01/02/03, P1-01)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pysam

ROOT = Path("/home/lyl/research/gene-ngs-nargab")
sys.path.insert(0, str(ROOT))

from src.nargab_rev2 import physical_truth_audit_cli as cli
from src.nargab_rev2.run_mc7_external_eval import MC7_WORK, REF_PRIM, load_seqc2_truth_in_bed

CLI_PATH = ROOT / "src/nargab_rev2/physical_truth_audit_cli.py"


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
    # Construct a 120-bp synthetic chromosome with a homopolymer AAAAAAA at 0-based [40, 47)
    ref_seq = (
        "ACGTACGTACGTACGTACGT"  # 0..20
        "GCTAGCTAGCTAGCTAGCTA"  # 20..40
        "AAAAAAATGCCGTAGCTAGC"  # 40..60  (A*7 at 40..47)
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

        # --- Case A: 2-bp insertion TT after pos0=25 (pos1=26, ref='T', alt='TTT' -> ref[25]='T' wait check ref_seq[24:28])
        # ref_seq[24:28] = 'GCTA'; let's insert 'TT' after ref[24]='G': pos1=25 (pos0=24), REF='G', ALT='GTT'
        assert ref_seq[24] == "G"
        ins_reads = [
            # r1: exact target insertion TT at pos0=25
            {"qname": "exact_ins", "start": 10, "seq": ref_seq[10:25] + "TT" + ref_seq[25:60], "cigar": [(0, 15), (1, 2), (0, 35)]},
            # r2: unrelated 2-bp insertion TT 15 bp downstream (at pos0=40) -> MUST NOT COUNT!
            {"qname": "other_pos_ins", "start": 10, "seq": ref_seq[10:40] + "TT" + ref_seq[40:60], "cigar": [(0, 30), (1, 2), (0, 20)]},
            # r3: wrong length (3-bp TTT) at pos0=25 -> MUST NOT COUNT!
            {"qname": "wrong_len_ins", "start": 10, "seq": ref_seq[10:25] + "TTT" + ref_seq[25:60], "cigar": [(0, 15), (1, 3), (0, 35)]},
            # r4: wrong sequence (2-bp CC) at pos0=25 -> MUST NOT COUNT!
            {"qname": "wrong_seq_ins", "start": 10, "seq": ref_seq[10:25] + "CC" + ref_seq[25:60], "cigar": [(0, 15), (1, 2), (0, 35)]},
            # r5: supplementary exact insertion (flag 0x800) -> MUST BE EXCLUDED!
            {"qname": "supp_ins", "start": 10, "seq": ref_seq[10:25] + "TT" + ref_seq[25:60], "cigar": [(0, 15), (1, 2), (0, 35)], "flag": 0x800},
            # r6: duplicate exact insertion (flag 0x400) -> MUST BE EXCLUDED!
            {"qname": "dup_ins", "start": 10, "seq": ref_seq[10:25] + "TT" + ref_seq[25:60], "cigar": [(0, 15), (1, 2), (0, 35)], "flag": 0x400},
            # r7: plain reference read
            {"qname": "ref_read", "start": 10, "seq": ref_seq[10:60], "cigar": [(0, 50)]},
        ]
        bam_ins = tdir / "ins.bam"
        _make_bam(bam_ins, "chrT", 120, ins_reads)
        with pysam.AlignmentFile(str(bam_ins), "rb") as bf:
            res_ins = cli.inspect_bam_locus(bf, fa, "chrT", 25, "G", "GTT")
        assert res_ins["bam_dp"] == 5, f"Expected dp=5 (excluding supp+dup), got {res_ins}"
        assert res_ins["bam_ao"] == 1, f"Expected ao=1 (only exact_ins), got {res_ins}"

        # --- Case B: Homopolymer 1-bp deletion at AAAAAAA (pos0=40..47, left-aligned pos1=40 REF='AA' ALT='A' -> wait pos0=39 is 'A'! Check ref_seq[38:48])
        # ref_seq[38:48] = 'TAAAAAAA' wait: ref_seq[39]='A', ref_seq[40:47]='AAAAAAA' -> total 8 A's at [39..47)!
        # Left-aligned anchor: pos0=38 ('T'), pos1=39, REF='TA', ALT='T' (deletes one 'A' from 8-A homopolymer [39..47))
        assert ref_seq[38:48] == "TAAAAAAAAT"
        del_reads = [
            # Left-aligned deletion at pos0=39
            {"qname": "hp_left_del", "start": 20, "seq": ref_seq[20:39] + ref_seq[40:80], "cigar": [(0, 19), (2, 1), (0, 40)]},
            # Right-aligned equivalent deletion at pos0=46 (same haplotype!) -> MUST COUNT!
            {"qname": "hp_right_del", "start": 20, "seq": ref_seq[20:46] + ref_seq[47:80], "cigar": [(0, 26), (2, 1), (0, 33)]},
            # Unrelated 1-bp deletion at pos0=65 -> MUST NOT COUNT!
            {"qname": "other_pos_del", "start": 20, "seq": ref_seq[20:65] + ref_seq[66:80], "cigar": [(0, 45), (2, 1), (0, 14)]},
            # Wrong length (2-bp deletion in homopolymer at pos0=39) -> MUST NOT COUNT!
            {"qname": "wrong_len_del", "start": 20, "seq": ref_seq[20:39] + ref_seq[41:80], "cigar": [(0, 19), (2, 2), (0, 39)]},
            # Reference read
            {"qname": "ref_read", "start": 20, "seq": ref_seq[20:80], "cigar": [(0, 60)]},
        ]
        bam_del = tdir / "del.bam"
        _make_bam(bam_del, "chrT", 120, del_reads)
        with pysam.AlignmentFile(str(bam_del), "rb") as bf:
            res_del = cli.inspect_bam_locus(bf, fa, "chrT", 39, "TA", "T")
        assert res_del["bam_dp"] == 5, f"Expected dp=5, got {res_del}"
        assert res_del["bam_ao"] == 2, f"Expected ao=2 (left + right homopolymer equivalent), got {res_del}"

        # --- Case C: Variant-supporting read MAPQ=0 vs reference reads MAPQ=60 (P1-01)
        # SNV at pos1=31 (pos0=30): ref_seq[30]='T' -> alt='G'
        assert ref_seq[30] == "T"
        mq_reads = []
        for i in range(18):
            mq_reads.append({"qname": f"ref_{i}", "start": 10, "seq": ref_seq[10:60], "cigar": [(0, 50)], "mapq": 60})
        for i in range(2):
            alt_s = ref_seq[10:30] + "G" + ref_seq[31:60]
            mq_reads.append({"qname": f"alt_{i}", "start": 10, "seq": alt_s, "cigar": [(0, 50)], "mapq": 0})
        bam_mq = tdir / "mq.bam"
        _make_bam(bam_mq, "chrT", 120, mq_reads)
        with pysam.AlignmentFile(str(bam_mq), "rb") as bf:
            res_mq = cli.inspect_bam_locus(bf, fa, "chrT", 31, "T", "G")
        assert res_mq["bam_ao"] == 2 and res_mq["bam_dp"] == 20
        assert res_mq["bam_mapq0_frac_all"] == 0.1
        assert res_mq["bam_mapq0_frac_alt"] == 1.0
        assert res_mq["bam_mapq0_frac_effective"] == 1.0

        fa.close()
    return {"ins_test": res_ins, "homopolymer_del_test": res_del, "alt_read_mapq0_test": res_mq, "pass": True}


def test_p0_01_profiles_and_boundaries() -> dict:
    """Verify QUAL/AF/AO/PASS boundary enforcement across freebayes_qual_a, freebayes_ao5_af4, and lofreq_op_a."""
    ref_seq = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"  # 40 bp
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fa_p = tdir / "ref.fa"
        fa_p.write_text(f">chrT\n{ref_seq}\n")
        pysam.faidx(str(fa_p))
        fa = pysam.FastaFile(str(fa_p))

        # VCF with 5 boundary variants:
        # pos 5 (A>G): QUAL=0.0101, AF=0.04, AO=4, FILTER=LowQual (EXACT QUAL_A boundary, non-PASS -> PASSES freebayes_qual_a, FAILS freebayes_ao5_af4 & lofreq_op_a)
        # pos 9 (A>G): QUAL=0.0100, AF=0.08, AO=10, FILTER=PASS (BELOW QUAL_A -> FAILS freebayes_qual_a -> diploid QUAL collapse; PASSES freebayes_ao5_af4)
        # pos 13 (A>G): QUAL=80.0, AF=0.02, AO=5, FILTER=PASS (LOW AF -> FAILS freebayes_qual_a, freebayes_ao5_af4, lofreq_op_a!)
        # pos 17 (A>G): QUAL=25.0, AF=0.10, AO=10, FILTER=sb_fdr (NON-PASS -> PASSES freebayes_qual_a, FAILS lofreq_op_a!)
        # pos 21 (A>G): QUAL=25.0, AF=0.10, AO=10, FILTER=PASS (PASSES all profiles)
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

        assert {k[1] for k in ce_qa} == {5, 17, 21}, f"QUAL_A mismatch: {ce_qa}"
        assert {k[1] for k in ce_ao} == {9, 17, 21}, f"AO5/AF4 mismatch: {ce_ao}"
        assert {k[1] for k in ce_lf} == {21}, f"LoFreq OP_A mismatch: {ce_lf}"
        fa.close()
    return {
        "qual_a_called_positions": sorted(k[1] for k in ce_qa),
        "ao5_af4_called_positions": sorted(k[1] for k in ce_ao),
        "lofreq_op_a_called_positions": sorted(k[1] for k in ce_lf),
        "pass": True,
    }


def test_seqc2_16_events_parity() -> dict:
    """Re-run updated CLI on real wet-lab SEQC2 SPP_200X_10pct chr22 BAM + FreeBayes VCF under QUAL_A & AO5/AF4."""
    bed_p = MC7_WORK / "chr22_20p005_22_hc.bed"
    bam_p = MC7_WORK / "SPP_200X_10pct.nondup.bam"
    vcf_p = MC7_WORK / "calls_SPP_200X_10pct__20p005/SPP_200X_10pct__20p005.fb.vcf"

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
            [sys.executable, str(CLI_PATH), "--fasta", str(REF_PRIM), "--truth", str(tr_tsv),
             "--bam", str(bam_p), "--vcf", str(vcf_p), "--profile", "freebayes_qual_a", "--out", str(out_qa)],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(CLI_PATH), "--fasta", str(REF_PRIM), "--truth", str(tr_tsv),
             "--bam", str(bam_p), "--vcf", str(vcf_p), "--profile", "freebayes_ao5_af4", "--out", str(out_ao)],
            check=True,
        )
        r_qa = json.loads(out_qa.read_text())
        r_ao = json.loads(out_ao.read_text())

    qa_called = sum(1 for e in r_qa["events"] if e["layer4_called_exact"])
    ao_called = sum(1 for e in r_ao["events"] if e["layer4_called_exact"])
    qa_labels = Counter("+".join(e["attribution"]["labels"]) for e in r_qa["events"])
    ao_labels = Counter("+".join(e["attribution"]["labels"]) for e in r_ao["events"])

    # Verify exact parity with raw FreeBayes calls in main experiment: 0/16 under QUAL_A, 11/16 raw under AO5/AF4
    assert qa_called == 0, f"Expected 0/16 under QUAL_A, got {qa_called}"
    assert ao_called == 11, f"Expected 11/16 raw under AO5/AF4, got {ao_called}"
    return {
        "n_events": 16,
        "qual_a_called": qa_called,
        "qual_a_elapsed_sec": r_qa["elapsed_sec"],
        "qual_a_attribution_counts": dict(qa_labels),
        "qual_a_events_detail": [
            {
                "event_id": e["event_id"], "pos": e["pos"], "ref": e["ref"], "alt": e["alt"],
                "bam_dp": e["layer3b_bam_dp"], "bam_ao": e["layer3b_bam_ao"], "bam_af": e["layer3b_bam_af"],
                "raw_emitted": e["layer4_raw_emitted"], "raw_ao": e["layer4_raw_ao"], "raw_af": e["layer4_raw_af"],
                "raw_qual": e["layer4_raw_qual"], "called_exact": e["layer4_called_exact"],
                "attribution": e["attribution"],
            }
            for e in r_qa["events"]
        ],
        "ao5_af4_called_raw": ao_called,
        "ao5_af4_attribution_counts": dict(ao_labels),
        "parity_with_main_raw_vcf_pass": True,
    }


def main() -> None:
    res = {}
    with tempfile.TemporaryDirectory() as td:
        smoke_p = Path(td) / "smoke.json"
        subprocess.run([sys.executable, str(CLI_PATH), "--smoke-test", "--out", str(smoke_p)], check=True, stdout=subprocess.DEVNULL)
        res["smoke_test"] = json.loads(smoke_p.read_text())["smoke_pass"]
    res["p0_02_bam_indel_and_mapq"] = test_p0_02_bam_indel_and_mapq()
    res["p0_01_profiles_and_boundaries"] = test_p0_01_profiles_and_boundaries()
    res["seqc2_16_event_parity"] = test_seqc2_16_events_parity()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
