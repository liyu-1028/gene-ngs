#!/usr/bin/env python3
"""Fast completion of Step 0 Patches 3 & 4 (Patches 1 & 2 already completed & saved).

Uses align_chunk_multiplexed_generic (proven fast single-index-load pipeline) on just the
2 high-FASTQ-support missed MNV samples (V3_SYN_06080 & RealPaired_045_Direct), plus
runs Patch 4 programmatic verification of all 4 locked reporting conventions.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pysam

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.nargab.analyze_all_experiments import (
    CKPT_MM2_FB,
    CKPT_MM2_VD,
    EVAL_DIR,
    build_full_1248_tasks,
    evaluate_cohort_short_variants,
    load_p0_03_fastq_support,
    load_truth_normalized,
)
from src.nargab.common import align_chunk_multiplexed_generic
from src.nargab.step0_micro_patches import (
    _bed_coverage_for_locus,
    _inspect_mnv_in_bam,
    patch4_verify_locked_conventions,
)


def main() -> None:
    tasks = build_full_1248_tasks()
    truth_map = load_truth_normalized(tasks)
    p0_03_map = load_p0_03_fastq_support()

    # Run Patch 4 first (pure Python, < 5s)
    patch4_verify_locked_conventions(tasks, truth_map, p0_03_map)

    # Run Patch 3 via proven align_chunk_multiplexed_generic (1 index load per aligner)
    print("\n=== Patch 3: Dual-Aligner MAPQ & BED Anatomy of 2 High-Support Missed MNVs ===")
    targets = [
        {"sample_id": "V3_SYN_06080", "gene": "NOTCH4", "chrom": "chr6", "pos": 32198467, "ref": "GG", "alt": "AA", "fastq_alt_reads": 14},
        {"sample_id": "RealPaired_045_Direct", "gene": "AKT3", "chrom": "chr1", "pos": 243695665, "ref": "CC", "alt": "AT", "fastq_alt_reads": 31},
    ]
    task_by_sid = {t["sample_id"]: t for t in tasks}
    sub_tasks = [task_by_sid[tgt["sample_id"]] for tgt in targets]

    # Check BED coverage immediately
    bed_by_sid = {}
    for tgt in targets:
        t = task_by_sid[tgt["sample_id"]]
        bi = _bed_coverage_for_locus(Path(t["bed_path"]), tgt["chrom"], tgt["pos"], len(tgt["ref"]))
        bed_by_sid[tgt["sample_id"]] = bi
        print(f"  BED {tgt['sample_id']} ({tgt['gene']} {tgt['chrom']}:{tgt['pos']}): {bi['overlaps']}")

    tmpdir = Path(tempfile.mkdtemp(prefix="nargab_p3_"))
    try:
        mm2_dir = tmpdir / "mm2"
        bwa_dir = tmpdir / "bwa"
        print("  Aligning 2 samples with minimap2 (multiplexed, 1 index load)...", flush=True)
        align_chunk_multiplexed_generic(sub_tasks, mm2_dir, aligner="minimap2", threads=8)
        print("  Aligning 2 samples with BWA-MEM (multiplexed, 1 index load)...", flush=True)
        align_chunk_multiplexed_generic(sub_tasks, bwa_dir, aligner="bwa", threads=8)

        results = []
        for tgt in targets:
            sid = tgt["sample_id"]
            t = task_by_sid[sid]
            mm2_stats = _inspect_mnv_in_bam(mm2_dir / f"{sid}.bam", tgt["chrom"], tgt["pos"], tgt["ref"], tgt["alt"])
            bwa_stats = _inspect_mnv_in_bam(bwa_dir / f"{sid}.bam", tgt["chrom"], tgt["pos"], tgt["ref"], tgt["alt"])
            rec = {
                **tgt,
                "panel_id": t["panel_id"],
                "purity": float(t["purity"]),
                "bed_coverage": bed_by_sid[sid],
                "minimap2_bam": mm2_stats,
                "bwa_mem_bam": bwa_stats,
            }
            results.append(rec)
            print(f"  {sid} {tgt['gene']} {tgt['chrom']}:{tgt['pos']} {tgt['ref']}->{tgt['alt']} (panel={t['panel_id']}):")
            print(f"    minimap2: DP={mm2_stats['primary_covering_reads']}, alt={mm2_stats['alt_reads_all_mapq']} (MAPQ=0: {mm2_stats['alt_reads_mapq0']}, MAPQ>=1: {mm2_stats['alt_reads_mapq_ge1']}, maxMAPQ={mm2_stats['max_mapq_alt']}, all_MAPQ0={mm2_stats['share_all_reads_mapq0']*100:.1f}%)")
            print(f"    BWA-MEM : DP={bwa_stats['primary_covering_reads']}, alt={bwa_stats['alt_reads_all_mapq']} (MAPQ=0: {bwa_stats['alt_reads_mapq0']}, MAPQ>=1: {bwa_stats['alt_reads_mapq_ge1']}, maxMAPQ={bwa_stats['max_mapq_alt']}, all_MAPQ0={bwa_stats['share_all_reads_mapq0']*100:.1f}%, XA={bwa_stats['reads_with_XA_tag']})")

        exp_a_p = EVAL_DIR / "exp_a_short_variant_benchmark.json"
        exp_a = json.loads(exp_a_p.read_text())
        exp_a["missed_high_support_mnv_anatomy"] = results
        exp_a_p.write_text(json.dumps(exp_a, indent=2) + "\n")
        print(f"  Updated {exp_a_p}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print("PATCHES 3 & 4 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
