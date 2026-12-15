#!/usr/bin/env python3
"""Experiments A (FreeBayes 1,148 + VarDictJava 608), B (CNVkit 3-Arm Causal Intervention 608),
and C-minimap2 (Delly 2-mode 2x2 arm + 4 missed-fusion BAM capture) on minimap2 -ax sr BAMs.

Supports sample-level JSON checkpoints for full resumability and a --smoke mode for rapid
pre-batch verification. Strictly read-only on data/v3_release/ and evaluation/v3_release/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.nargab.common import (
    BIO_BIN,
    BIO_ENV,
    FREEBAYES_MAX_COMPLEX_GAP,
    MISSED_FUSION_SAMPLES,
    PON_DIP_DIR,
    REF_DIR,
    RELEASE_DIR,
    WORK_DIR,
    align_chunk_multiplexed_generic,
    build_full_1248_tasks,
    run_delly_modes_one,
    run_freebayes_one,
    run_vardict_one,
)

BAM_TMP_DIR = WORK_DIR / "bams_mm2_chunk"
PON_BAM_DIR = WORK_DIR / "bams_mm2_pon"
MISSED_SV_BAM_DIR = WORK_DIR / "bams_missed_sv_mm2"

CKPT_FB = WORK_DIR / "ckpt_mm2_freebayes"
CKPT_VD = WORK_DIR / "ckpt_mm2_vardict"
CKPT_CNV = WORK_DIR / "ckpt_mm2_cnvkit"
CKPT_DELLY = WORK_DIR / "ckpt_mm2_delly"


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def _is_done(ckpt_dir: Path, sid: str) -> bool:
    p = ckpt_dir / f"{sid}.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()).get("status") == "complete"
    except Exception:
        return False


def _load_bed_gene_exons() -> dict[str, dict[str, dict[str, Any]]]:
    """Count compact BED intervals (exons) and chromosome per gene for IM3 and IM5 (excluding PAR1 chrY dup)."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for pan in ("IM3", "IM5"):
        bed_p = RELEASE_DIR / f"beds/{pan}_compact_grch38.bed"
        counts: dict[str, int] = defaultdict(int)
        chroms: dict[str, str] = {}
        for ln in bed_p.read_text().splitlines():
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split("\t")
            c, g = parts[0], parts[3]
            if c == "chrY":
                continue
            counts[g] += 1
            chroms[g] = c
        out[pan] = {g: {"chrom": chroms[g], "n_bed_exons": counts[g]} for g in counts}
    return out


def _map_cbs_segments_to_genes(
    cnr_df: pd.DataFrame, cns_df: pd.DataFrame, exclude_chrY: bool = False
) -> dict[str, float]:
    """Map each gene's .cnr bins to their overlapping CBS .cns segment log2 (median across bins)."""
    segs_by_chr: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for _, r in cns_df.iterrows():
        ch = str(r["chromosome"])
        if exclude_chrY and ch == "chrY":
            continue
        segs_by_chr[ch].append((int(r["start"]), int(r["end"]), float(r["log2"])))

    gene_seg_vals: dict[str, list[float]] = defaultdict(list)
    for _, r in cnr_df.iterrows():
        g = str(r["gene"])
        ch = str(r["chromosome"])
        if g == "-" or g == "Antitarget" or (exclude_chrY and ch == "chrY"):
            continue
        bs, be = int(r["start"]), int(r["end"])
        best_l2 = None
        best_ov = -1
        for ss, se, sl2 in segs_by_chr.get(ch, []):
            ov = min(be, se) - max(bs, ss)
            if ov > best_ov:
                best_ov = ov
                best_l2 = sl2
        if best_l2 is not None:
            gene_seg_vals[g].append(best_l2)
    return {g: round(float(np.median(vs)), 5) for g, vs in gene_seg_vals.items() if vs}


def _extract_gene_medians(
    cnr_df: pd.DataFrame, exclude_chrY: bool = False
) -> dict[str, tuple[float, int, str]]:
    """Return gene -> (median_log2, n_bins, chrom) from a CNVkit .cnr dataframe."""
    out: dict[str, tuple[float, int, str]] = {}
    valid = cnr_df[cnr_df["gene"].astype(str) != "-"]
    if exclude_chrY:
        valid = valid[valid["chromosome"].astype(str) != "chrY"]
    for g, grp in valid.groupby("gene"):
        g_s = str(g)
        if g_s == "Antitarget":
            continue
        out[g_s] = (
            round(float(grp["log2"].median()), 5),
            int(len(grp)),
            str(grp["chromosome"].iloc[0]),
        )
    return out


def run_cnvkit_3arms_chunk(
    chunk_tasks: list[dict],
    bam_dir: Path,
    gene_exon_map: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Run CNVkit 0.9.13 Arms B0 (Baseline), B1 (Diploid Gene-Median), B2 (Diploid CBS) on chunk."""
    cnvkit = str(BIO_BIN / "cnvkit.py")
    for pan in ("IM5", "IM3"):
        sub = [
            t for t in chunk_tasks
            if t["panel_id"] == pan and not _is_done(CKPT_CNV, t["sample_id"])
        ]
        if not sub:
            continue

        base_cnn = RELEASE_DIR / f"pon/pon_{pan.lower()}.cnn"
        dip_cnn = PON_DIP_DIR / f"pon_{pan.lower()}_diploid.cnn"
        target_bed = PON_DIP_DIR / f"build_{pan.lower()}/{pan}.target.bed"
        antitarget_bed = PON_DIP_DIR / f"build_{pan.lower()}/{pan}.antitarget.bed"

        b0_dir = bam_dir / f"_cnv_b0_{pan.lower()}"
        b12_dir = bam_dir / f"_cnv_b12_{pan.lower()}"
        shutil.rmtree(b0_dir, ignore_errors=True)
        shutil.rmtree(b12_dir, ignore_errors=True)
        b0_dir.mkdir(parents=True, exist_ok=True)
        b12_dir.mkdir(parents=True, exist_ok=True)

        bams = [str(bam_dir / f"{t['sample_id']}.bam") for t in sub]
        t0 = time.perf_counter()

        # Arm B0: Exact reproduction of V3 baseline (`cnvkit.py batch -r pon_<pan>.cnn -m amplicon`)
        subprocess.run(
            [cnvkit, "batch", *bams, "-r", str(base_cnn), "-m", "amplicon", "-p", "8", "-d", str(b0_dir)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV,
        )

        # Arms B1 & B2: Diploid female-sex-calibrated PoN (`coverage -> fix -> segment -m cbs`)
        def _run_b12_one(t: dict) -> None:
            sid = t["sample_id"]
            bam = bam_dir / f"{sid}.bam"
            tcov = b12_dir / f"{sid}.targetcoverage.cnn"
            acov = b12_dir / f"{sid}.antitargetcoverage.cnn"
            cnr_p = b12_dir / f"{sid}.cnr"
            cns_p = b12_dir / f"{sid}.cns"
            subprocess.run(
                [cnvkit, "coverage", str(bam), str(target_bed), "-p", "2", "-o", str(tcov)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV,
            )
            subprocess.run(
                [cnvkit, "coverage", str(bam), str(antitarget_bed), "-p", "1", "-o", str(acov)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV,
            )
            subprocess.run(
                [cnvkit, "fix", str(tcov), str(acov), str(dip_cnn), "-o", str(cnr_p)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV,
            )
            subprocess.run(
                [cnvkit, "segment", str(cnr_p), "-m", "cbs", "-p", "1", "-o", str(cns_p)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV,
            )

        with cf.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_run_b12_one, t) for t in sub]
            for f in futs:
                f.result()

        wall_total = round(time.perf_counter() - t0, 2)
        pan_exons = gene_exon_map[pan]

        for t in sub:
            sid = t["sample_id"]
            b0_cnr = pd.read_csv(b0_dir / f"{sid}.cnr", sep="\t")
            b1_cnr = pd.read_csv(b12_dir / f"{sid}.cnr", sep="\t")
            b2_cns = pd.read_csv(b12_dir / f"{sid}.cns", sep="\t")

            g_b0 = _extract_gene_medians(b0_cnr, exclude_chrY=False)
            g_b1 = _extract_gene_medians(b1_cnr, exclude_chrY=True)
            g_b2 = _map_cbs_segments_to_genes(b1_cnr, b2_cns, exclude_chrY=True)
            # Also record unmasked PAR1 chrY effect on CRLF2 for explicit diagnostic reporting
            g_b1_with_y = _extract_gene_medians(b1_cnr, exclude_chrY=False)
            g_b2_with_y = _map_cbs_segments_to_genes(b1_cnr, b2_cns, exclude_chrY=False)

            all_genes = sorted(set(g_b0.keys()) | set(g_b1.keys()) | set(g_b2.keys()))
            gene_records = {}
            for g in all_genes:
                b0_v = g_b0[g][0] if g in g_b0 else None
                b1_v = g_b1[g][0] if g in g_b1 else None
                b2_v = g_b2.get(g)
                n_bins = g_b1[g][1] if g in g_b1 else (g_b0[g][1] if g in g_b0 else 0)
                chrom = g_b1[g][2] if g in g_b1 else (g_b0[g][2] if g in g_b0 else pan_exons.get(g, {}).get("chrom", ""))
                n_bed_exons = pan_exons.get(g, {}).get("n_bed_exons", n_bins)
                gr = {
                    "chrom": chrom,
                    "n_bins": n_bins,
                    "n_bed_exons": n_bed_exons,
                    "b0": b0_v,
                    "b1": b1_v,
                    "b2": b2_v,
                }
                if g == "CRLF2":
                    gr["b1_incl_chrY"] = g_b1_with_y[g][0] if g in g_b1_with_y else None
                    gr["b2_incl_chrY"] = g_b2_with_y.get(g)
                gene_records[g] = gr

            rec = {
                "sample_id": sid,
                "group": t["group"],
                "panel_id": pan,
                "purity": float(t["purity"]),
                "is_normal_pon": bool(t["is_normal_pon"]),
                "status": "complete",
                "chunk_wall_seconds_avg": round(wall_total / max(1, len(sub)), 2),
                "n_cbs_segments": int(len(b2_cns)),
                "cna_truth": t["cna_meta"],
                "genes": gene_records,
            }
            _write_json_atomic(CKPT_CNV / f"{sid}.json", rec)

        shutil.rmtree(b0_dir, ignore_errors=True)
        shutil.rmtree(b12_dir, ignore_errors=True)


def process_chunk(
    chunk_tasks: list[dict],
    is_core_608: bool,
    gene_exon_map: dict[str, dict[str, dict[str, Any]]],
    align_threads: int = 8,
    caller_workers: int = 8,
) -> None:
    """Align one chunk of tasks with minimap2, run needed callers/CNVkit/Delly, save checkpoints, clean BAMs."""
    # Determine which tasks still need ANY work in this chunk
    pending = []
    for t in chunk_tasks:
        sid = t["sample_id"]
        need_fb = not _is_done(CKPT_FB, sid)
        need_vd = is_core_608 and (not _is_done(CKPT_VD, sid))
        need_cnv = is_core_608 and (not _is_done(CKPT_CNV, sid))
        need_delly = is_core_608 and (bool(t["is_normal_pon"]) or len(t["svs"]) > 0) and (not _is_done(CKPT_DELLY, sid))
        need_missed_bam = (sid in MISSED_FUSION_SAMPLES) and (not (MISSED_SV_BAM_DIR / f"{sid}.bam.bai").exists())
        if need_fb or need_vd or need_cnv or need_delly or need_missed_bam:
            pending.append((t, need_fb, need_vd, need_cnv, need_delly, need_missed_bam))

    if not pending:
        return

    pending_tasks = [x[0] for x in pending]
    ref_fa = REF_DIR / "hg38.fa"

    # Reuse Gate 0 PoN BAMs if present!
    BAM_TMP_DIR.mkdir(parents=True, exist_ok=True)
    to_align = []
    for t in pending_tasks:
        sid = t["sample_id"]
        dst_bam = BAM_TMP_DIR / f"{sid}.bam"
        dst_bai = BAM_TMP_DIR / f"{sid}.bam.bai"
        if t["is_normal_pon"] and (PON_BAM_DIR / f"{sid}.bam.bai").exists():
            if not dst_bai.exists():
                shutil.copy2(PON_BAM_DIR / f"{sid}.bam", dst_bam)
                shutil.copy2(PON_BAM_DIR / f"{sid}.bam.bai", dst_bai)
        else:
            to_align.append(t)

    if to_align:
        dt_aln = align_chunk_multiplexed_generic(to_align, BAM_TMP_DIR, aligner="minimap2", threads=align_threads)
        print(f"    [minimap2] aligned {len(to_align)} samples in {dt_aln}s", flush=True)

    # Preserve the 4 missed-fusion BAMs for deep Experiment C anatomy
    MISSED_SV_BAM_DIR.mkdir(parents=True, exist_ok=True)
    for t, _, _, _, _, need_mb in pending:
        sid = t["sample_id"]
        if need_mb and (BAM_TMP_DIR / f"{sid}.bam.bai").exists():
            shutil.copy2(BAM_TMP_DIR / f"{sid}.bam", MISSED_SV_BAM_DIR / f"{sid}.bam")
            shutil.copy2(BAM_TMP_DIR / f"{sid}.bam.bai", MISSED_SV_BAM_DIR / f"{sid}.bam.bai")

    # 1. Experiment A: FreeBayes (parallel across samples)
    fb_tasks = [t for t, need_fb, *_ in pending if need_fb]
    if fb_tasks:
        t0 = time.perf_counter()

        def _fb_one(t: dict) -> str:
            sid = t["sample_id"]
            res = run_freebayes_one(
                BAM_TMP_DIR / f"{sid}.bam",
                Path(t["bed_path"]),
                ref_fa,
                max_complex_gap=FREEBAYES_MAX_COMPLEX_GAP,
                min_af=0.01,
                min_ao=2,
            )
            payload = {
                "sample_id": sid,
                "group": t["group"],
                "panel_id": t["panel_id"],
                "purity": float(t["purity"]),
                "target_depth": float(t["target_depth"]),
                "core_bp": int(t["core_bp"]),
                "aligner": "minimap2",
                "caller": "freebayes_1.3.10",
                "max_complex_gap": FREEBAYES_MAX_COMPLEX_GAP,
                "status": "complete",
                **res,
            }
            _write_json_atomic(CKPT_FB / f"{sid}.json", payload)
            return sid

        with cf.ThreadPoolExecutor(max_workers=caller_workers) as pool:
            for f in [pool.submit(_fb_one, t) for t in fb_tasks]:
                f.result()
        print(f"    [FreeBayes] completed {len(fb_tasks)} samples in {round(time.perf_counter() - t0, 1)}s", flush=True)

    # 2. Experiment A (3rd paradigm): VarDictJava (608 core samples)
    vd_tasks = [t for t, _, need_vd, *_ in pending if need_vd]
    if vd_tasks:
        t0 = time.perf_counter()

        def _vd_one(t: dict) -> str:
            sid = t["sample_id"]
            res = run_vardict_one(
                BAM_TMP_DIR / f"{sid}.bam",
                Path(t["bed_path"]),
                ref_fa,
                sample_id=sid,
                min_af=0.01,
                min_ao=2,
                threads=1,
            )
            payload = {
                "sample_id": sid,
                "group": t["group"],
                "panel_id": t["panel_id"],
                "purity": float(t["purity"]),
                "target_depth": float(t["target_depth"]),
                "core_bp": int(t["core_bp"]),
                "aligner": "minimap2",
                "caller": "vardict_java_1.8.4",
                "status": "complete",
                **res,
            }
            _write_json_atomic(CKPT_VD / f"{sid}.json", payload)
            return sid

        # Cap VarDict JVM concurrency at 8 (safe within 23 GB RAM once bwa index is done)
        with cf.ThreadPoolExecutor(max_workers=min(8, caller_workers)) as pool:
            for f in [pool.submit(_vd_one, t) for t in vd_tasks]:
                f.result()
        print(f"    [VarDictJava] completed {len(vd_tasks)} samples in {round(time.perf_counter() - t0, 1)}s", flush=True)

    # 3. Experiment B: CNVkit 3-arm causal intervention (608 core samples)
    cnv_tasks = [t for t, _, _, need_cnv, *_ in pending if need_cnv]
    if cnv_tasks:
        t0 = time.perf_counter()
        run_cnvkit_3arms_chunk(cnv_tasks, BAM_TMP_DIR, gene_exon_map)
        print(f"    [CNVkit 3-arm] completed {len(cnv_tasks)} samples in {round(time.perf_counter() - t0, 1)}s", flush=True)

    # 4. Experiment C (minimap2 half): Delly 2.8.2 sr default + relaxed (PoN + SV-bearing)
    delly_tasks = [t for t, _, _, _, need_delly, _ in pending if need_delly]
    if delly_tasks:
        t0 = time.perf_counter()

        def _dl_one(t: dict) -> str:
            sid = t["sample_id"]
            res = run_delly_modes_one(BAM_TMP_DIR / f"{sid}.bam", ref_fa, t["svs"])
            payload = {
                "sample_id": sid,
                "group": t["group"],
                "panel_id": t["panel_id"],
                "purity": float(t["purity"]),
                "is_normal_pon": bool(t["is_normal_pon"]),
                "aligner": "minimap2",
                "status": "complete",
                "modes": res,
            }
            _write_json_atomic(CKPT_DELLY / f"{sid}.json", payload)
            return sid

        with cf.ThreadPoolExecutor(max_workers=min(6, caller_workers)) as pool:
            for f in [pool.submit(_dl_one, t) for t in delly_tasks]:
                f.result()
        print(f"    [Delly mm2 2-mode] completed {len(delly_tasks)} samples in {round(time.perf_counter() - t0, 1)}s", flush=True)

    # Clean up chunk BAMs to keep disk footprint tiny
    for t in pending_tasks:
        sid = t["sample_id"]
        (BAM_TMP_DIR / f"{sid}.bam").unlink(missing_ok=True)
        (BAM_TMP_DIR / f"{sid}.bam.bai").unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 3-sample smoke test (PoN + MNV + Missed-SV)")
    ap.add_argument("--core-only", action="store_true", help="Run only 608 core samples")
    ap.add_argument("--grid-only", action="store_true", help="Run only 540 StressGrid samples")
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--align-threads", type=int, default=8)
    ap.add_argument("--caller-workers", type=int, default=8)
    args = ap.parse_args()

    t_start = time.perf_counter()
    tasks = build_full_1248_tasks()
    gene_exon_map = _load_bed_gene_exons()

    core_tasks = [t for t in tasks if t["group"] in ("Normal_PoN_IM5", "Normal_PoN_IM3", "V3_Main_120x", "RealPaired_Direct")]
    grid_tasks = [t for t in tasks if t["group"].startswith("StressGrid_")]
    assert len(core_tasks) == 608, f"Expected 608 core tasks, got {len(core_tasks)}"
    assert len(grid_tasks) == 540, f"Expected 540 grid tasks, got {len(grid_tasks)}"

    if args.smoke:
        smoke_ids = {"PoN_IM5_01", "V3_SYN_08340", "V3_SYN_09361"}
        smoke_tasks = [t for t in core_tasks if t["sample_id"] in smoke_ids]
        print(f"[SMOKE] Running {len(smoke_tasks)} samples: {[t['sample_id'] for t in smoke_tasks]}", flush=True)
        process_chunk(smoke_tasks, is_core_608=True, gene_exon_map=gene_exon_map, align_threads=args.align_threads, caller_workers=3)
        print(f"[SMOKE] Done in {round(time.perf_counter() - t_start, 1)}s", flush=True)
        return

    if not args.grid_only:
        print(f"[EXP A/B/C-mm2] Processing 608 core 120x samples in chunks of {args.chunk_size}...", flush=True)
        for i in range(0, len(core_tasks), args.chunk_size):
            ch = core_tasks[i : i + args.chunk_size]
            print(f"  Core chunk {i // args.chunk_size + 1}/{(len(core_tasks) + args.chunk_size - 1) // args.chunk_size} ({i}..{i + len(ch) - 1})", flush=True)
            process_chunk(ch, is_core_608=True, gene_exon_map=gene_exon_map, align_threads=args.align_threads, caller_workers=args.caller_workers)

    if not args.core_only:
        gcs = min(args.chunk_size, 90)
        print(f"[EXP A-Grid] Processing 540 StressGrid samples (FreeBayes) in chunks of {gcs}...", flush=True)
        for i in range(0, len(grid_tasks), gcs):
            ch = grid_tasks[i : i + gcs]
            print(f"  Grid chunk {i // gcs + 1}/{(len(grid_tasks) + gcs - 1) // gcs} ({i}..{i + len(ch) - 1})", flush=True)
            process_chunk(ch, is_core_608=False, gene_exon_map=gene_exon_map, align_threads=args.align_threads, caller_workers=args.caller_workers)

    print(f"[ALL DONE] run_exp_ab_mm2 completed in {round(time.perf_counter() - t_start, 1)}s", flush=True)


if __name__ == "__main__":
    main()
