#!/usr/bin/env python3
"""Gate 0 Pre-Flight Verification for NARGAB Controlled Experiments.

Checks:
  1. Scan ALL truth MNVs across v3_truth_variants_grch38.tsv (full 10k, V3_Main_120x,
     StressGrid) and blind_100_real_paired.json (RealPaired_Direct) to determine exact
     MNV span distribution, nearby same-sample variant gaps, and data-driven FreeBayes
     --max-complex-gap.
  2. Verify bcftools norm --atomize behavior vs non-atomized exact haplotype preservation,
     and unit-test explicit Python atomize_variant() against bcftools norm --atomize.
  3. Empirically build explicit diploid female-sex-calibrated CNVkit 0.9.13 PoNs
     (IM3 & IM5) from the 8 Normal_PoN samples (minimap2 BAMs) and assert that chrX
     median log2 shifts from the baseline bug (+0.317/+0.676) to within 0.00 +/- 0.05.

Strictly read-only with respect to data/v3_release/ and evaluation/v3_release/.
Outputs:
  - evaluation/nargab/gate0_preflight_report.json
  - data/nargab_work/pon_diploid/pon_im3_diploid.cnn
  - data/nargab_work/pon_diploid/pon_im5_diploid.cnn
  - data/nargab_work/bams_mm2_pon/*.bam (+ .bai)
"""
from __future__ import annotations

import json
import os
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
PON_BAM_DIR = WORK_DIR / "bams_mm2_pon"
PON_DIP_DIR = WORK_DIR / "pon_diploid"
OUT_JSON = EVAL_DIR / "gate0_preflight_report.json"


def atomize_variant_py(
    chrom: str, pos: int, ref: str, alt: str
) -> list[tuple[str, int, str, str]]:
    """Explicitly decompose an MNV or equal-length complex substitution into constituent SNVs.

    For standard SNVs or pure indels (len(ref) != len(alt)), trims common prefix/suffix
    parsimoniously; for equal-length multi-base substitutions (MNVs, including gapped MNVs
    like ACG->TCT), emits every differing base position as an individual SNV.
    """
    ref_u = ref.upper()
    alt_u = alt.upper()
    if ref_u == alt_u:
        return []
    if len(ref_u) == len(alt_u):
        if len(ref_u) == 1:
            return [(chrom, int(pos), ref_u, alt_u)]
        out = []
        for idx, (r_b, a_b) in enumerate(zip(ref_u, alt_u)):
            if r_b != a_b:
                out.append((chrom, int(pos) + idx, r_b, a_b))
        return out
    # Unequal length: trim shared suffix/prefix down to minimal VCF representation
    p = int(pos)
    while len(ref_u) > 1 and len(alt_u) > 1 and ref_u[-1] == alt_u[-1]:
        ref_u = ref_u[:-1]
        alt_u = alt_u[:-1]
    while len(ref_u) > 1 and len(alt_u) > 1 and ref_u[0] == alt_u[0]:
        ref_u = ref_u[1:]
        alt_u = alt_u[1:]
        p += 1
    return [(chrom, p, ref_u, alt_u)]


def gate0_1_scan_mnvs(tasks: list[dict]) -> dict[str, Any]:
    """Scan all truth MNVs across 10k V3 tabular release, V3_Main_120x, RealPaired_Direct, and StressGrid."""
    df_vars = pd.read_csv(RELEASE_DIR / "tabular/v3_truth_variants_grch38.tsv", sep="\t")
    df_vars["ref_len"] = df_vars["ref_hg38"].astype(str).str.len()
    df_vars["alt_len"] = df_vars["alt_hg38"].astype(str).str.len()
    mnv_10k = df_vars[(df_vars["ref_len"] == df_vars["alt_len"]) & (df_vars["ref_len"] > 1)]

    def _summarize_mnv_records(recs: list[dict]) -> dict[str, Any]:
        spans = []
        internal_gaps = []
        examples_max = []
        for r in recs:
            ref_s = str(r["ref"]).upper()
            alt_s = str(r["alt"]).upper()
            if len(ref_s) == len(alt_s) and len(ref_s) > 1:
                spans.append(len(ref_s))
                diff_pos = [i for i, (a, b) in enumerate(zip(ref_s, alt_s)) if a != b]
                max_gap = max((diff_pos[k + 1] - diff_pos[k] - 1 for k in range(len(diff_pos) - 1)), default=0)
                internal_gaps.append(max_gap)
                examples_max.append((len(ref_s), max_gap, r.get("sample_id", ""), r["chrom"], int(r["pos"]), ref_s, alt_s))
        examples_max.sort(reverse=True)
        return {
            "count": len(spans),
            "span_bp_hist": dict(sorted(Counter(spans).items())),
            "max_span_bp": max(spans) if spans else 0,
            "internal_ref_gap_hist": dict(sorted(Counter(internal_gaps).items())),
            "max_internal_gap_bp": max(internal_gaps) if internal_gaps else 0,
            "largest_examples": [
                {"span_bp": x[0], "internal_gap_bp": x[1], "sample_id": x[2], "chrom": x[3], "pos": x[4], "ref": x[5], "alt": x[6]}
                for x in examples_max[:8]
            ],
        }

    # Full 10k
    recs_10k = [
        {"sample_id": r["SAMPLE_ID"], "chrom": r["chrom_hg38"], "pos": int(r["pos_hg38"]), "ref": r["ref_hg38"], "alt": r["alt_hg38"]}
        for _, r in mnv_10k.iterrows()
    ]
    # Sequencing cohorts from tasks
    by_cohort: dict[str, list[dict]] = defaultdict(list)
    close_distinct_pairs: list[dict] = []
    for t in tasks:
        grp = t["group"]
        if grp == "RealPaired_V3Schema":
            continue
        cohort_key = "StressGrid" if grp.startswith("StressGrid_") else grp
        muts = t["mutations"]
        for m in muts:
            if len(str(m["ref"])) == len(str(m["alt"])) and len(str(m["ref"])) > 1:
                by_cohort[cohort_key].append({"sample_id": t["sample_id"], **m})
        # Check same-sample distinct variant pairwise distances <= 15 bp
        by_chr = defaultdict(list)
        for m in muts:
            by_chr[m["chrom"]].append((int(m["pos"]), int(m["pos"]) + len(str(m["ref"])) - 1, m))
        for c, items in by_chr.items():
            items.sort(key=lambda x: x[0])
            for i in range(len(items) - 1):
                gap = items[i + 1][0] - items[i][1] - 1
                if gap <= 15:
                    close_distinct_pairs.append({
                        "cohort": cohort_key,
                        "sample_id": t["sample_id"],
                        "chrom": c,
                        "pos1": items[i][0],
                        "ref1": items[i][2]["ref"],
                        "alt1": items[i][2]["alt"],
                        "pos2": items[i + 1][0],
                        "ref2": items[i + 1][2]["ref"],
                        "alt2": items[i + 1][2]["alt"],
                        "gap_bp": gap,
                    })

    summary_10k = _summarize_mnv_records(recs_10k)
    summary_main = _summarize_mnv_records(by_cohort["V3_Main_120x"])
    summary_real = _summarize_mnv_records(by_cohort["RealPaired_Direct"])
    summary_grid = _summarize_mnv_records(by_cohort["StressGrid"])

    overall_max_span = max(
        summary_10k["max_span_bp"],
        summary_main["max_span_bp"],
        summary_real["max_span_bp"],
        summary_grid["max_span_bp"],
    )
    overall_max_internal_gap = max(
        summary_10k["max_internal_gap_bp"],
        summary_main["max_internal_gap_bp"],
        summary_real["max_internal_gap_bp"],
        summary_grid["max_internal_gap_bp"],
    )
    # FreeBayes --max-complex-gap N allows haplotypes to merge variants within N bp;
    # Setting max_complex_gap = max(3, overall_max_span) guarantees every truth MNV (and
    # any gapped MNV up to overall_max_span) stays within a single haplotype assembly window,
    # while checking how many distinct same-sample variant pairs fall within that gap.
    recommended_gap = max(3, overall_max_span)
    pairs_within_gap = [p for p in close_distinct_pairs if p["gap_bp"] <= recommended_gap and p["cohort"] != "StressGrid"]

    return {
        "v3_10k_tabular": summary_10k,
        "V3_Main_120x": summary_main,
        "RealPaired_Direct": summary_real,
        "StressGrid_540": summary_grid,
        "overall_max_span_bp": overall_max_span,
        "overall_max_internal_gap_bp": overall_max_internal_gap,
        "recommended_freebayes_max_complex_gap": recommended_gap,
        "close_distinct_truth_pairs_le15bp_count": len(close_distinct_pairs),
        "close_distinct_truth_pairs_within_recommended_gap_non_grid": pairs_within_gap[:20],
        "pass": True,
    }


def gate0_2_verify_atomize() -> dict[str, Any]:
    """Verify bcftools norm --atomize and unit-test explicit Python atomize_variant_py()."""
    ref_fa = REF_DIR / "hg38.fa"
    fa = pysam.FastaFile(str(ref_fa))
    # Pick a clean non-N region on chr1 around 1,000,000
    chrom = "chr1"
    start1 = 1000001
    seq = fa.fetch(chrom, start1 - 1, start1 - 1 + 40).upper()
    assert "N" not in seq, f"Unexpected N in test region: {seq}"

    def _flip(b: str) -> str:
        return {"A": "G", "G": "A", "C": "T", "T": "C"}[b]

    # Build synthetic test cases anchored to real hg38 reference bases:
    # 1. 2bp contiguous MNV
    p1, r1 = start1 + 0, seq[0:2]
    a1 = "".join(_flip(b) for b in r1)
    # 2. 3bp contiguous MNV
    p2, r2 = start1 + 5, seq[5:8]
    a2 = "".join(_flip(b) for b in r2)
    # 3. 3bp gapped MNV (pos 0 and 2 differ, middle base matches ref)
    p3, r3 = start1 + 12, seq[12:15]
    a3 = _flip(r3[0]) + r3[1] + _flip(r3[2])
    # 4. 2bp deletion
    p4, r4 = start1 + 20, seq[20:23]
    a4 = seq[20:21]
    # 5. Multi-allelic site: one SNV + one 2bp MNV
    p5, r5 = start1 + 28, seq[28:30]
    a5_snv = _flip(r5[0]) + r5[1]
    a5_mnv = _flip(r5[0]) + _flip(r5[1])

    with tempfile.TemporaryDirectory(prefix="gate0_atom_") as td:
        td_p = Path(td)
        in_vcf = td_p / "in.vcf"
        exact_vcf = td_p / "exact.vcf"
        atom_vcf = td_p / "atom.vcf"
        with in_vcf.open("w") as f:
            f.write("##fileformat=VCFv4.2\n")
            f.write(f"##contig=<ID={chrom},length={fa.get_reference_length(chrom)}>\n")
            f.write('##INFO=<ID=AO,Number=A,Type=Integer,Description="Alt observations">\n')
            f.write('##INFO=<ID=DP,Number=1,Type=Integer,Description="Total depth">\n')
            f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
            f.write(f"{chrom}\t{p1}\tmnv2\t{r1}\t{a1}\t100\tPASS\tAO=20;DP=100\n")
            f.write(f"{chrom}\t{p2}\tmnv3\t{r2}\t{a2}\t100\tPASS\tAO=20;DP=100\n")
            f.write(f"{chrom}\t{p3}\tgapped3\t{r3}\t{a3}\t100\tPASS\tAO=20;DP=100\n")
            f.write(f"{chrom}\t{p4}\tdel2\t{r4}\t{a4}\t100\tPASS\tAO=20;DP=100\n")
            f.write(f"{chrom}\t{p5}\tmulti\t{r5}\t{a5_snv},{a5_mnv}\t100\tPASS\tAO=10,15;DP=100\n")

        bcftools = str(CALLER_BIN / "bcftools")
        # Mode 1: Exact haplotype normalization (split multiallelics + left-align, NO --atomize)
        subprocess.run(
            [bcftools, "norm", "-m", "-any", "-f", str(ref_fa), "-Ov", "-o", str(exact_vcf), str(in_vcf)],
            check=True, env=CALLER_ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        # Mode 2: Atomized normalization (split multiallelics + --atomize + left-align)
        subprocess.run(
            [bcftools, "norm", "-m", "-any", "--atomize", "-f", str(ref_fa), "-Ov", "-o", str(atom_vcf), str(in_vcf)],
            check=True, env=CALLER_ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        def _read_keys(vp: Path) -> list[tuple[str, int, str, str]]:
            out = []
            with pysam.VariantFile(str(vp)) as vf:
                for rec in vf:
                    for a in rec.alts:
                        out.append((rec.chrom, int(rec.pos), rec.ref.upper(), a.upper()))
            return out

        exact_keys = _read_keys(exact_vcf)
        atom_bcf_keys = _read_keys(atom_vcf)

        # Apply explicit Python atomization to exact_keys
        atom_py_keys = []
        for k in exact_keys:
            atom_py_keys.extend(atomize_variant_py(*k))

        # Deduplicate while preserving set comparison (multi-allelic p5 shares first-base SNV!)
        bcf_set = set(atom_bcf_keys)
        py_set = set(atom_py_keys)
        exact_preserves_mnv = (
            (chrom, p1, r1, a1) in exact_keys
            and (chrom, p2, r2, a2) in exact_keys
            and (chrom, p3, r3, a3) in exact_keys
            and (chrom, p5, r5, a5_mnv) in exact_keys
        )
        atom_splits_all_mnvs = (
            len(bcf_set) == len(py_set)
            and bcf_set == py_set
            and (chrom, p1, r1, a1) not in bcf_set
            and (chrom, p1, r1[0], a1[0]) in bcf_set
            and (chrom, p1 + 1, r1[1], a1[1]) in bcf_set
            and (chrom, p3, r3[0], a3[0]) in bcf_set
            and (chrom, p3 + 2, r3[2], a3[2]) in bcf_set
        )

    assert exact_preserves_mnv, f"Exact norm failed to preserve MNVs: {exact_keys}"
    assert atom_splits_all_mnvs, f"Atomization mismatch: bcf={bcf_set} vs py={py_set}"

    ver = subprocess.run([str(CALLER_BIN / "bcftools"), "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    return {
        "bcftools_version": ver,
        "supports_atomize_flag": True,
        "exact_norm_preserves_mnv": exact_preserves_mnv,
        "bcftools_atomize_matches_python_unit_test": atom_splits_all_mnvs,
        "exact_keys_count": len(exact_keys),
        "atomized_unique_keys_count": len(py_set),
        "pass": bool(exact_preserves_mnv and atom_splits_all_mnvs),
    }


def align_pon_bams(pon_tasks: list[dict]) -> None:
    """Align the 8 Normal_PoN FASTQ pairs using minimap2 -ax sr -Y into PON_BAM_DIR."""
    PON_BAM_DIR.mkdir(parents=True, exist_ok=True)
    needed = [t for t in pon_tasks if not (PON_BAM_DIR / f"{t['sample_id']}.bam.bai").exists()]
    if not needed:
        return
    r1_cat = PON_BAM_DIR / "_pon_mux_R1.fastq.gz"
    r2_cat = PON_BAM_DIR / "_pon_mux_R2.fastq.gz"
    with r1_cat.open("wb") as f1, r2_cat.open("wb") as f2:
        for t in needed:
            sid = t["sample_id"]
            od = Path(t["out_dir"])
            with (od / f"{sid}.R1.fastq.gz").open("rb") as s1:
                shutil.copyfileobj(s1, f1, length=4 * 1024 * 1024)
            with (od / f"{sid}.R2.fastq.gz").open("rb") as s2:
                shutil.copyfileobj(s2, f2, length=4 * 1024 * 1024)

    mmi = REF_DIR / "hg38_sr.mmi"
    cmd = [str(BIO_BIN / "minimap2"), "-ax", "sr", "-Y", "-t", "10", str(mmi), str(r1_cat), str(r2_cat)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    handles: dict[str, pysam.AlignmentFile] = {}
    try:
        with pysam.AlignmentFile(proc.stdout, "r") as sam_in:
            hdr = sam_in.header.to_dict()
            for t in needed:
                sid = t["sample_id"]
                handles[sid] = pysam.AlignmentFile(str(PON_BAM_DIR / f"{sid}.unsorted.bam"), "wb", header=hdr)
            for rec in sam_in:
                sid = rec.query_name.rsplit("_", 1)[0]
                h = handles.get(sid)
                if h is not None:
                    h.write(rec)
    finally:
        for h in handles.values():
            h.close()
        ret = proc.wait()
        r1_cat.unlink(missing_ok=True)
        r2_cat.unlink(missing_ok=True)
        if ret != 0:
            raise RuntimeError(f"minimap2 PoN pass exited {ret}")

    for t in needed:
        sid = t["sample_id"]
        u_bam = PON_BAM_DIR / f"{sid}.unsorted.bam"
        s_bam = PON_BAM_DIR / f"{sid}.bam"
        subprocess.run([str(BIO_BIN / "samtools"), "sort", "-@", "4", "-o", str(s_bam), str(u_bam)], check=True, env=BIO_ENV)
        subprocess.run([str(BIO_BIN / "samtools"), "index", str(s_bam)], check=True, env=BIO_ENV)
        u_bam.unlink(missing_ok=True)


def _cnn_stats(cnn_path: Path) -> dict[str, Any]:
    df = pd.read_csv(cnn_path, sep="\t")
    chrx = df[df["chromosome"] == "chrX"]["log2"]
    auto = df[~df["chromosome"].isin(["chrX", "chrY"])]["log2"]
    return {
        "n_bins_total": int(len(df)),
        "n_bins_chrX": int(len(chrx)),
        "chrX_median_log2": round(float(chrx.median()), 5) if len(chrx) else None,
        "chrX_iqr_log2": round(float(chrx.quantile(0.75) - chrx.quantile(0.25)), 5) if len(chrx) else None,
        "autosome_median_log2": round(float(auto.median()), 5) if len(auto) else None,
        "autosome_iqr_log2": round(float(auto.quantile(0.75) - auto.quantile(0.25)), 5) if len(auto) else None,
    }


def gate0_3_verify_cnvkit_diploid_pon(tasks: list[dict]) -> dict[str, Any]:
    """Empirically build and assert explicit diploid female-sex-calibrated CNVkit PoNs (IM3 & IM5)."""
    pon_tasks = [t for t in tasks if t["is_normal_pon"]]
    assert len(pon_tasks) == 8
    t0 = time.perf_counter()
    align_pon_bams(pon_tasks)
    align_sec = round(time.perf_counter() - t0, 2)

    PON_DIP_DIR.mkdir(parents=True, exist_ok=True)
    ref_fa = REF_DIR / "hg38.fa"
    cnvkit = str(BIO_BIN / "cnvkit.py")

    panel_reports = {}
    all_passed = True
    for pan in ("IM3", "IM5"):
        base_cnn = RELEASE_DIR / f"pon/pon_{pan.lower()}.cnn"
        base_stats = _cnn_stats(base_cnn)

        sub_dir = PON_DIP_DIR / f"build_{pan.lower()}"
        shutil.rmtree(sub_dir, ignore_errors=True)
        sub_dir.mkdir(parents=True, exist_ok=True)

        bed_p = RELEASE_DIR / f"beds/{pan}_compact_grch38.bed"
        target_bed = sub_dir / f"{pan}.target.bed"
        antitarget_bed = sub_dir / f"{pan}.antitarget.bed"
        antitarget_bed.write_text("")  # amplicon mode uses empty antitargets

        # 1. cnvkit.py target (exact same binning as cnvkit.py batch -m amplicon)
        subprocess.run(
            [cnvkit, "target", str(bed_p), "--split", "-o", str(target_bed)],
            check=True, env=BIO_ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        # 2. cnvkit.py coverage on each PoN normal BAM (target + empty antitarget)
        pan_tasks = [t for t in pon_tasks if t["panel_id"] == pan]
        cov_files = []
        for t in pan_tasks:
            sid = t["sample_id"]
            bam = PON_BAM_DIR / f"{sid}.bam"
            tcov = sub_dir / f"{sid}.targetcoverage.cnn"
            acov = sub_dir / f"{sid}.antitargetcoverage.cnn"
            subprocess.run(
                [cnvkit, "coverage", str(bam), str(target_bed), "-p", "4", "-o", str(tcov)],
                check=True, env=BIO_ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [cnvkit, "coverage", str(bam), str(antitarget_bed), "-p", "4", "-o", str(acov)],
                check=True, env=BIO_ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            cov_files.extend([str(tcov), str(acov)])

        # 3. cnvkit.py reference WITH --sample-sex female (explicit diploid chrX, NO male +1 shift!)
        dip_cnn = PON_DIP_DIR / f"pon_{pan.lower()}_diploid.cnn"
        subprocess.run(
            [cnvkit, "reference", *cov_files, "-f", str(ref_fa), "--sample-sex", "female", "-o", str(dip_cnn)],
            check=True, env=BIO_ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        dip_stats = _cnn_stats(dip_cnn)

        # 4. Self-check cnvkit.py fix + segment on the 4 PoN normals against the new diploid PoN
        pon_fix_chrx_medians = []
        pon_seg_chrx_medians = []
        for t in pan_tasks:
            sid = t["sample_id"]
            tcov = sub_dir / f"{sid}.targetcoverage.cnn"
            acov = sub_dir / f"{sid}.antitargetcoverage.cnn"
            cnr_p = sub_dir / f"{sid}.cnr"
            cns_p = sub_dir / f"{sid}.cns"
            subprocess.run(
                [cnvkit, "fix", str(tcov), str(acov), str(dip_cnn), "-o", str(cnr_p)],
                check=True, env=BIO_ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [cnvkit, "segment", str(cnr_p), "-m", "cbs", "-p", "4", "-o", str(cns_p)],
                check=True, env=BIO_ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            df_cnr = pd.read_csv(cnr_p, sep="\t")
            df_cns = pd.read_csv(cns_p, sep="\t")
            pon_fix_chrx_medians.append(round(float(df_cnr[df_cnr["chromosome"] == "chrX"]["log2"].median()), 5))
            pon_seg_chrx_medians.append(round(float(df_cns[df_cns["chromosome"] == "chrX"]["log2"].median()), 5))

        passed = (
            dip_stats["chrX_median_log2"] is not None
            and abs(dip_stats["chrX_median_log2"]) <= 0.05
            and abs(dip_stats["autosome_median_log2"]) <= 0.05
            and all(abs(x) <= 0.05 for x in pon_fix_chrx_medians)
        )
        if not passed:
            all_passed = False

        panel_reports[pan] = {
            "baseline_v3_pon_stats": base_stats,
            "new_diploid_pon_stats": dip_stats,
            "pon_self_fix_chrX_medians": pon_fix_chrx_medians,
            "pon_self_cbs_segment_chrX_medians": pon_seg_chrx_medians,
            "target_bed": str(target_bed),
            "diploid_pon_cnn": str(dip_cnn),
            "assertion_chrX_within_0_05": passed,
        }

    assert all_passed, f"Gate 0.3 FAILED: {json.dumps(panel_reports, indent=2)}"
    return {
        "pon_align_seconds": align_sec,
        "panels": panel_reports,
        "pass": all_passed,
    }


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("[Gate 0] Loading 1,248 task definitions...", flush=True)
    tasks = build_full_1248_tasks()

    print("[Gate 0.1] Scanning all truth MNV spans...", flush=True)
    g1 = gate0_1_scan_mnvs(tasks)
    print(
        f"  -> Max MNV span: {g1['overall_max_span_bp']} bp (internal gap max: {g1['overall_max_internal_gap_bp']} bp) "
        f"| V3_Main MNVs: {g1['V3_Main_120x']['count']} | RealPaired MNVs: {g1['RealPaired_Direct']['count']} "
        f"| Recommended FreeBayes --max-complex-gap = {g1['recommended_freebayes_max_complex_gap']}",
        flush=True,
    )

    print("[Gate 0.2] Verifying bcftools norm --atomize and Python atomize_variant_py unit test...", flush=True)
    g2 = gate0_2_verify_atomize()
    print(f"  -> {g2['bcftools_version']} | exact_preserves_mnv={g2['exact_norm_preserves_mnv']} | matches_py={g2['bcftools_atomize_matches_python_unit_test']}", flush=True)

    print("[Gate 0.3] Empirically testing CNVkit 0.9.13 explicit diploid female-sex PoN calibration on 8 Normal_PoN samples...", flush=True)
    g3 = gate0_3_verify_cnvkit_diploid_pon(tasks)
    for pan, rep in g3["panels"].items():
        print(
            f"  -> {pan}: baseline chrX median={rep['baseline_v3_pon_stats']['chrX_median_log2']} "
            f"==> diploid-fixed chrX median={rep['new_diploid_pon_stats']['chrX_median_log2']} "
            f"(PoN self-fix chrX={rep['pon_self_fix_chrX_medians']}) PASS={rep['assertion_chrX_within_0_05']}",
            flush=True,
        )

    report = {
        "gate0_passed": bool(g1["pass"] and g2["pass"] and g3["pass"]),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gate0_1_mnv_span": g1,
        "gate0_2_atomize": g2,
        "gate0_3_cnvkit_diploid_pon": g3,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[Gate 0] ALL CHECKS PASSED in {report['elapsed_seconds']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
