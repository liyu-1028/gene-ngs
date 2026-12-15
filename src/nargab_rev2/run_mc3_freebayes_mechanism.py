#!/usr/bin/env python3
"""Wave 1A — MC3: FreeBayes v1.3.10 QUAL Collapse & Depth-Inversion Mechanism Study.

Executes the exact frozen 123-BAM, 792-call orthogonal grid defined in
evaluation/nargab_rev2/MC3_GRID_MANIFEST.tsv:
  - 3 independent balanced-GC loci per 20 kb synthetic contig (chrToy:4000, 10000, 16000)
  - 3 independent replicate seeds [301, 302, 303]
  - Primary grid: 5 VAF x 5 Depth x 8 FreeBayes configs (orthogonal 2x2 Mode x Ploidy + priors)
  - BQ/MQ subgrid: 2 VAF x 2 Depth x 2 BQ x 2 MQ x 4 configs
  - Explicitly decomposes:
      (1) Candidate Allele Generation (raw VCF emitted? AO, DP, AF)
      (2) Posterior QUAL Scoring (QUAL, ODDS, GT, GL, QUAL >= 0.0101, QUAL >= 20)
  - Strictly avoids conflating joint Mode + Ploidy shifts as a single-factor effect.
"""
from __future__ import annotations
import sys
import shutil

import concurrent.futures as cf
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
REV2_EVAL = ROOT / "evaluation/nargab_rev2"
WORK = ROOT / "data/nargab_rev2_work/mc3_freebayes_mech"
BIO_BIN = Path(os.environ.get("GENE_NGS_BIO_BIN", Path(shutil.which("samtools") or sys.executable).resolve().parent))
BIO_ENV = {
    **os.environ,
    "PATH": f"{BIO_BIN}:{os.environ.get('PATH', '')}",
    "OMP_NUM_THREADS": "1",
}

LOCI_POS = [4000, 10000, 16000]  # 1-based positions
ALT_MAP = {"A": "G", "C": "T", "G": "A", "T": "C"}


def build_toy_ref(ref_fa: Path) -> str:
    rng = random.Random(20260303)
    bases = ["A", "C", "G", "T"]
    chars = []
    for _ in range(20000):
        b = rng.choice(bases)
        while len(chars) >= 3 and chars[-1] == b and chars[-2] == b and chars[-3] == b:
            b = rng.choice(bases)
        chars.append(b)
    seq = "".join(chars)
    ref_fa.write_text(">chrToy\n" + "\n".join(seq[i:i + 80] for i in range(0, len(seq), 80)) + "\n")
    subprocess.run([str(BIO_BIN / "samtools"), "faidx", str(ref_fa)], check=True, env=BIO_ENV)
    return seq


def build_controlled_bam(
    bam_id: str,
    toy_seq: str,
    vaf: float,
    depth: int,
    bq: int,
    mq: int,
    seed: int,
    bam_dir: Path,
) -> Path:
    """Directly construct a clean, deterministic, coordinate-sorted PE150 BAM with exact
    controlled depth, VAF (binomial draw), constant base quality (bq), mapping quality (mq),
    balanced strands, and realistic ~0.1% background substitution noise (independent of V3)."""
    out_bam = bam_dir / f"{bam_id}.bam"
    if out_bam.exists() and out_bam.with_suffix(".bam.bai").exists():
        return out_bam

    rng = np.random.default_rng(seed * 100003 + depth * 97 + int(round(vaf * 1000)) * 13 + bq * 7 + mq)
    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": "chrToy", "LN": len(toy_seq)}],
        "RG": [{"ID": bam_id, "SM": bam_id, "PL": "ILLUMINA"}],
    }

    # Generate reads cleanly around each of the 3 independent loci (+-400 bp window)
    # Using exact uniform tiling across [pos-250, pos+250] so local depth at pos == target_depth
    recs = []
    q_idx = 0
    read_len = 150
    for loc_pos in LOCI_POS:
        p0 = loc_pos - 1
        ref_b = toy_seq[p0]
        alt_b = ALT_MAP[ref_b]
        # Draw exact alt fragment count from Binomial(depth, vaf)
        n_alt = int(rng.binomial(depth, vaf))
        is_alt_flags = [True] * n_alt + [False] * (depth - n_alt)
        rng.shuffle(is_alt_flags)

        for i, is_alt in enumerate(is_alt_flags):
            # Place read start randomly so loc_pos lies well inside [20, 130] of the 150bp read
            offset = int(rng.integers(20, 130))
            rstart = p0 - offset
            rseq = list(toy_seq[rstart:rstart + read_len])
            if is_alt:
                rseq[offset] = alt_b
            # Add low background sequencing error (~0.001) at non-target positions
            err_mask = rng.random(read_len) < 0.001
            err_mask[offset] = False
            for ep in np.where(err_mask)[0]:
                rseq[ep] = ALT_MAP[rseq[ep]]

            q_idx += 1
            qname = f"rd_{bam_id}_{q_idx}"
            is_rev = (i % 2 == 1)
            a = pysam.AlignedSegment()
            a.query_name = qname
            a.query_sequence = "".join(rseq)
            a.flag = 16 if is_rev else 0
            a.reference_id = 0
            a.reference_start = rstart
            a.mapping_quality = mq
            a.cigartuples = [(0, read_len)]
            a.query_qualities = pysam.qualitystring_to_array(chr(bq + 33) * read_len)
            a.set_tag("RG", bam_id)
            recs.append((rstart, a))

    recs.sort(key=lambda x: x[0])
    tmp_bam = out_bam.with_suffix(".tmp.bam")
    with pysam.AlignmentFile(str(tmp_bam), "wb", header=header) as bf:
        for _, a in recs:
            bf.write(a)
    tmp_bam.replace(out_bam)
    subprocess.run([str(BIO_BIN / "samtools"), "index", str(out_bam)], check=True, env=BIO_ENV)
    return out_bam


def run_one_call(row: dict[str, Any], ref_fa: Path, toy_seq: str, bam_dir: Path) -> list[dict[str, Any]]:
    bam_p = bam_dir / f"{row['bam_id']}.bam"
    extra = str(row["extra_flags"]).split()
    cmd = [
        str(BIO_BIN / "freebayes"),
        "-f", str(ref_fa),
        "--use-best-n-alleles", "4",
        "--min-alternate-fraction", "0.01",
        "--min-alternate-count", "2",
        "--min-base-quality", "15",
        "--min-mapping-quality", "1",
        *extra,
        str(bam_p),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, env=BIO_ENV)
    if p.returncode != 0:
        raise RuntimeError(f"FreeBayes failed on {row['run_id']}: {p.stderr[:250]}")

    # Parse all calls at our 3 exact loci
    parsed = {}
    for ln in p.stdout.splitlines():
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        pos = int(cols[1])
        if pos not in LOCI_POS:
            continue
        ref_b = cols[3]
        alts = cols[4].split(",")
        qual = float(cols[5]) if cols[5] != "." else 0.0
        info = dict(kv.split("=", 1) for kv in cols[7].split(";") if "=" in kv)
        fmt_k = cols[8].split(":")
        fmt_v = cols[9].split(":")
        fmt = dict(zip(fmt_k, fmt_v))
        dp = int(info.get("DP", 0))
        ro = int(info.get("RO", 0))
        aos = [int(x) for x in info.get("AO", "0").split(",")]
        odds = float(info.get("ODDS", "nan")) if "ODDS" in info else float("nan")
        exp_alt = ALT_MAP[toy_seq[pos - 1]]
        for a_str, ao_i in zip(alts, aos):
            if ref_b == toy_seq[pos - 1] and a_str == exp_alt:
                parsed[pos] = {
                    "emitted_candidate": True,
                    "dp": dp,
                    "ro": ro,
                    "ao": ao_i,
                    "obs_af": round(ao_i / max(1, dp), 5),
                    "qual": qual,
                    "odds": round(odds, 4) if not math.isnan(odds) else None,
                    "gt": fmt.get("GT", "."),
                    "gl": fmt.get("GL", "."),
                }

    # Also measure true BAM pileup AO/DP at each locus independently so we separate
    # candidate generation failure from BAM binomial 0/1-read stochastic dropout
    bam_counts = {}
    with pysam.AlignmentFile(str(bam_p), "rb") as bf:
        for pos in LOCI_POS:
            p0 = pos - 1
            exp_alt = ALT_MAP[toy_seq[p0]]
            n_dp = n_ao = 0
            for col in bf.pileup("chrToy", p0, p0 + 1, truncate=True, max_depth=10000, min_base_quality=0, min_mapping_quality=0):
                if col.reference_pos == p0:
                    for pr in col.pileups:
                        if not pr.is_del and not pr.is_refskip:
                            b = pr.alignment.query_sequence[pr.query_position]
                            n_dp += 1
                            if b == exp_alt:
                                n_ao += 1
            bam_counts[pos] = (n_ao, n_dp)

    out_rows = []
    for loc_idx, pos in enumerate(LOCI_POS, 1):
        b_ao, b_dp = bam_counts[pos]
        hit = parsed.get(pos)
        out_rows.append({
            "run_id": row["run_id"],
            "subgrid": row["subgrid"],
            "bam_id": row["bam_id"],
            "locus_idx": loc_idx,
            "locus_pos": pos,
            "replicate": int(row["replicate"]),
            "target_vaf": float(row["target_vaf"]),
            "target_depth": int(row["target_depth"]),
            "base_qual": int(row["base_qual"]),
            "map_qual": int(row["map_qual"]),
            "config_id": row["config_id"],
            "calling_mode": row["calling_mode"],
            "ploidy": int(row["ploidy"]),
            "bam_ao": b_ao,
            "bam_dp": b_dp,
            "bam_af": round(b_ao / max(1, b_dp), 5),
            "meets_cand_floor_ao2_af1pct": bool(b_ao >= 2 and b_ao / max(1, b_dp) >= 0.01),
            "emitted_candidate": bool(hit is not None),
            "vcf_ao": hit["ao"] if hit else 0,
            "vcf_dp": hit["dp"] if hit else 0,
            "vcf_af": hit["obs_af"] if hit else 0.0,
            "qual": hit["qual"] if hit else None,
            "odds": hit["odds"] if hit else None,
            "gt": hit["gt"] if hit else None,
            "pass_qual_0p0101": bool(hit is not None and hit["qual"] >= 0.0101),
            "pass_qual_20": bool(hit is not None and hit["qual"] >= 20.0),
            "pass_ao5_af4": bool(hit is not None and hit["ao"] >= 5 and hit["obs_af"] >= 0.04),
            "pass_ao6_af2": bool(hit is not None and hit["ao"] >= 6 and hit["obs_af"] >= 0.02),
        })
    return out_rows


def main() -> None:
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    bam_dir = WORK / "bams"
    bam_dir.mkdir(exist_ok=True)

    ref_fa = WORK / "chrToy_mc3.fa"
    toy_seq = build_toy_ref(ref_fa)

    mf = pd.read_csv(REV2_EVAL / "MC3_GRID_MANIFEST.tsv", sep="\t")
    uniq_bams = mf.drop_duplicates("bam_id")[["bam_id", "target_vaf", "target_depth", "base_qual", "map_qual", "seed"]].to_dict("records")
    print(f"[MC3] Building {len(uniq_bams)} controlled BAMs (3 loci each = {len(uniq_bams)*3} locus instances)...", flush=True)
    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [
            ex.submit(build_controlled_bam, r["bam_id"], toy_seq, float(r["target_vaf"]), int(r["target_depth"]), int(r["base_qual"]), int(r["map_qual"]), int(r["seed"]), bam_dir)
            for r in uniq_bams
        ]
        for f in futs:
            f.result()

    print(f"[MC3] Running {len(mf)} FreeBayes calls across 10 workers...", flush=True)
    all_rows: list[dict[str, Any]] = []
    recs = mf.to_dict("records")
    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(lambda r: run_one_call(r, ref_fa, toy_seq, bam_dir), recs):
            all_rows.extend(res)

    df = pd.DataFrame(all_rows)
    out_tsv = REV2_EVAL / "mc3_freebayes_grid_results.tsv"
    df.to_csv(out_tsv, sep="\t", index=False)

    # Summarize primary grid & orthogonal 2x2 Mode x Ploidy decomposition!
    prim = df[df["subgrid"] == "primary_vaf_depth_mode_ploidy"]
    summary_by_cell = []
    for (cfg, vaf, dep), grp in prim.groupby(["config_id", "target_vaf", "target_depth"]):
        elig = grp[grp["meets_cand_floor_ao2_af1pct"]]
        emitted = grp[grp["emitted_candidate"]]
        summary_by_cell.append({
            "config_id": cfg,
            "target_vaf": float(vaf),
            "target_depth": int(dep),
            "n_instances": int(len(grp)),
            "n_meets_cand_floor": int(len(elig)),
            "cand_emit_rate_given_floor": round(float(elig["emitted_candidate"].mean()), 4) if len(elig) else None,
            "pass_qual_0p0101_rate": round(float(grp["pass_qual_0p0101"].mean()), 4),
            "pass_qual_20_rate": round(float(grp["pass_qual_20"].mean()), 4),
            "pass_ao5_af4_rate": round(float(grp["pass_ao5_af4"].mean()), 4),
            "median_qual_when_emitted": round(float(emitted["qual"].median()), 6) if len(emitted) else None,
            "median_odds_when_emitted": round(float(emitted["odds"].dropna().median()), 4) if len(emitted["odds"].dropna()) else None,
        })

    # Orthogonal 2x2 Mode (pc vs pd) x Ploidy (p2 vs p10) at low VAF (5% and 10%) across depths
    ortho_2x2 = {}
    for vaf in [0.05, 0.10, 0.20]:
        sub_v = prim[prim["target_vaf"] == vaf]
        ortho_2x2[f"vaf_{int(vaf*100)}pct"] = {}
        for cfg in ["default_p2", "pc_p2", "pc_p10", "pc_p20", "pd_p2", "pd_p10", "pc_p2_ab_off", "pc_p2_hwe_bin_off"]:
            sub_c = sub_v[sub_v["config_id"] == cfg]
            by_d = {}
            for dep in [30, 80, 120, 180, 500]:
                sd = sub_c[sub_c["target_depth"] == dep]
                em = sd[sd["emitted_candidate"]]
                by_d[f"{dep}x"] = {
                    "emit_rate": round(float(sd["emitted_candidate"].mean()), 4),
                    "qual_gt_0p0101_rate": round(float(sd["pass_qual_0p0101"].mean()), 4),
                    "qual_gt_20_rate": round(float(sd["pass_qual_20"].mean()), 4),
                    "med_qual": round(float(em["qual"].median()), 4) if len(em) else None,
                    "ao5_af4_rate": round(float(sd["pass_ao5_af4"].mean()), 4),
                }
            ortho_2x2[f"vaf_{int(vaf*100)}pct"][cfg] = by_d

    # BQ/MQ subgrid summary
    bqmq = df[df["subgrid"] == "bq_mq_sensitivity"]
    bqmq_sum = []
    for (cfg, vaf, dep, bq, mq), grp in bqmq.groupby(["config_id", "target_vaf", "target_depth", "base_qual", "map_qual"]):
        em = grp[grp["emitted_candidate"]]
        bqmq_sum.append({
            "config_id": cfg,
            "vaf": float(vaf),
            "depth": int(dep),
            "bq": int(bq),
            "mq": int(mq),
            "emit_rate": round(float(grp["emitted_candidate"].mean()), 4),
            "qual_gt_0p0101_rate": round(float(grp["pass_qual_0p0101"].mean()), 4),
            "med_qual": round(float(em["qual"].median()), 4) if len(em) else None,
        })

    report = {
        "experiment": "MC3_FreeBayes_v1.3.10_Mechanism_Study",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "total_bams": len(uniq_bams),
        "total_calls": len(mf),
        "total_locus_evaluations": len(df),
        "results_tsv": str(out_tsv),
        "orthogonal_mode_x_ploidy_x_priors": ortho_2x2,
        "bq_mq_sensitivity": bqmq_sum,
        "summary_by_cell": summary_by_cell,
    }
    out_json = REV2_EVAL / "mc3_freebayes_mechanism_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[MC3] COMPLETE in {report['elapsed_seconds']}s -> {out_json}", flush=True)
    # Print crisp orthogonal 2x2 table at VAF=10% across 30x..500x!
    print("\n=== MC3 Orthogonal 2x2 Preview: VAF=10% (QUAL>=0.0101 rate | median QUAL) ===")
    for cfg, dmap in ortho_2x2["vaf_10pct"].items():
        cells = " | ".join(f"{d}: {v['qual_gt_0p0101_rate']*100:5.1f}% (Q={v['med_qual']})" for d, v in dmap.items())
        print(f"  {cfg:18s} -> {cells}")


if __name__ == "__main__":
    main()
