#!/usr/bin/env python3
"""Ultra-fast exact Patch 3: extract locus reads from R1/R2 FASTQ via 15-bp flanking k-mers,
align against FULL GRCh38 (minimap2 -ax sr + BWA-MEM) for 100% exact genome-wide MAPQ,
and write anatomy of V3_SYN_06080 (NOTCH4) & RealPaired_045_Direct (AKT3) to exp_a JSON.
"""
from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pysam

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.nargab.common import BIO_BIN, BWA_IDX_PREFIX, EVAL_DIR, REF_DIR, build_full_1248_tasks
from src.nargab.step0_micro_patches import _bed_coverage_for_locus, _inspect_mnv_in_bam

REF_FA = REF_DIR / "hg38.fa"
MM2_IDX = REF_DIR / "hg38_sr.mmi"


def revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def extract_locus_read_pairs(r1_gz: Path, r2_gz: Path, probes: list[str], out_r1: Path, out_r2: Path) -> int:
    probe_set = set(probes) | {revcomp(p) for p in probes}
    kept = 0
    with gzip.open(r1_gz, "rt") as f1, gzip.open(r2_gz, "rt") as f2, out_r1.open("w") as o1, out_r2.open("w") as o2:
        while True:
            h1 = f1.readline()
            if not h1:
                break
            s1, p1, q1 = f1.readline(), f1.readline(), f1.readline()
            h2, s2, p2, q2 = f2.readline(), f2.readline(), f2.readline(), f2.readline()
            u1, u2 = s1.upper(), s2.upper()
            if any(pr in u1 or pr in u2 for pr in probe_set):
                o1.write(h1 + s1 + p1 + q1)
                o2.write(h2 + s2 + p2 + q2)
                kept += 1
    return kept


def main() -> None:
    tasks = build_full_1248_tasks()
    task_by_sid = {t["sample_id"]: t for t in tasks}
    targets = [
        {"sample_id": "V3_SYN_06080", "gene": "NOTCH4", "chrom": "chr6", "pos": 32198467, "ref": "GG", "alt": "AA", "fastq_alt_reads": 14},
        {"sample_id": "RealPaired_045_Direct", "gene": "AKT3", "chrom": "chr1", "pos": 243695665, "ref": "CC", "alt": "AT", "fastq_alt_reads": 31},
    ]

    fa = pysam.FastaFile(str(REF_FA))
    tmpdir = Path(tempfile.mkdtemp(prefix="nargab_p3_fast_"))
    results = []
    try:
        for tgt in targets:
            sid = tgt["sample_id"]
            t = task_by_sid[sid]
            r1 = Path(t["out_dir"]) / f"{sid}.R1.fastq.gz"
            r2 = Path(t["out_dir"]) / f"{sid}.R2.fastq.gz"
            bed_info = _bed_coverage_for_locus(Path(t["bed_path"]), tgt["chrom"], tgt["pos"], len(tgt["ref"]))

            # Extract flanking 16-bp probes left & right of MNV so we capture ALL ref & alt pairs covering locus
            p0 = tgt["pos"] - 1
            left_flank = fa.fetch(tgt["chrom"], p0 - 18, p0 - 2).upper()
            right_flank = fa.fetch(tgt["chrom"], p0 + len(tgt["ref"]) + 2, p0 + len(tgt["ref"]) + 18).upper()
            sub_r1 = tmpdir / f"{sid}_sub_R1.fq"
            sub_r2 = tmpdir / f"{sid}_sub_R2.fq"
            n_pairs = extract_locus_read_pairs(r1, r2, [left_flank, right_flank], sub_r1, sub_r2)
            print(f"{sid} ({tgt['gene']}): extracted {n_pairs} locus read pairs", flush=True)

            # Align subset against FULL GRCh38 with minimap2 & BWA-MEM (exact genome-wide MAPQ!)
            mm2_bam = tmpdir / f"{sid}.mm2.bam"
            bwa_bam = tmpdir / f"{sid}.bwa.bam"
            subprocess.run(
                ["bash", "-lc", f"{BIO_BIN}/minimap2 -ax sr -Y -t 4 {MM2_IDX} {sub_r1} {sub_r2} | {BIO_BIN}/samtools sort -o {mm2_bam} - && {BIO_BIN}/samtools index {mm2_bam}"],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["bash", "-lc", f"{BIO_BIN}/bwa mem -t 4 {BWA_IDX_PREFIX} {sub_r1} {sub_r2} | {BIO_BIN}/samtools sort -o {bwa_bam} - && {BIO_BIN}/samtools index {bwa_bam}"],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            mm2_stats = _inspect_mnv_in_bam(mm2_bam, tgt["chrom"], tgt["pos"], tgt["ref"], tgt["alt"])
            bwa_stats = _inspect_mnv_in_bam(bwa_bam, tgt["chrom"], tgt["pos"], tgt["ref"], tgt["alt"])
            # Also check where those reads mapped if primary wasn't at target locus!
            mapped_chroms_mm2: dict[str, int] = {}
            mapped_chroms_bwa: dict[str, int] = {}
            for label, bp, dmap in (("mm2", mm2_bam, mapped_chroms_mm2), ("bwa", bwa_bam, mapped_chroms_bwa)):
                with pysam.AlignmentFile(str(bp), "rb") as bf:
                    for rd in bf.fetch(until_eof=True):
                        if rd.is_secondary or rd.is_supplementary or rd.is_unmapped:
                            continue
                        k = f"{rd.reference_name}:{rd.reference_start//10000*10000}(MQ={rd.mapping_quality})"
                        dmap[k] = dmap.get(k, 0) + 1

            rec = {
                **tgt,
                "panel_id": t["panel_id"],
                "purity": float(t["purity"]),
                "extracted_locus_read_pairs": n_pairs,
                "bed_coverage": bed_info,
                "minimap2_bam": mm2_stats,
                "bwa_mem_bam": bwa_stats,
                "top_mapped_loci_mm2": sorted(mapped_chroms_mm2.items(), key=lambda kv: -kv[1])[:6],
                "top_mapped_loci_bwa": sorted(mapped_chroms_bwa.items(), key=lambda kv: -kv[1])[:6],
            }
            results.append(rec)
            print(f"  {sid} {tgt['gene']} {tgt['chrom']}:{tgt['pos']} {tgt['ref']}->{tgt['alt']}:")
            print(f"    minimap2: DP={mm2_stats['primary_covering_reads']}, alt={mm2_stats['alt_reads_all_mapq']} (MQ0={mm2_stats['alt_reads_mapq0']}, MQ>=1={mm2_stats['alt_reads_mapq_ge1']}, all_MQ0={mm2_stats['share_all_reads_mapq0']*100:.1f}%) | top={rec['top_mapped_loci_mm2'][:3]}")
            print(f"    BWA-MEM : DP={bwa_stats['primary_covering_reads']}, alt={bwa_stats['alt_reads_all_mapq']} (MQ0={bwa_stats['alt_reads_mapq0']}, MQ>=1={bwa_stats['alt_reads_mapq_ge1']}, all_MQ0={bwa_stats['share_all_reads_mapq0']*100:.1f}%, XA={bwa_stats['reads_with_XA_tag']}) | top={rec['top_mapped_loci_bwa'][:3]}")

        exp_a_p = EVAL_DIR / "exp_a_short_variant_benchmark.json"
        exp_a = json.loads(exp_a_p.read_text())
        exp_a["missed_high_support_mnv_anatomy"] = results
        exp_a_p.write_text(json.dumps(exp_a, indent=2) + "\n")
        print(f"Saved Patch 3 anatomy -> {exp_a_p}")
    finally:
        fa.close()
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
