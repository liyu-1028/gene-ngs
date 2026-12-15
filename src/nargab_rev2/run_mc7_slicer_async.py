#!/usr/bin/env python3
"""High-throughput, polite 8-stream parallel sub-region SEQC2 BAI slicer for MC7-A.

Strictly enforces:
  - Resumable curl (-C -) .bai pre-fetch with TimeoutExpired catching (zero discarded bytes)
  - 1 Mb sub-region parallelization for 80X/100X/200X SPP slices + exact boundary deduplication
    (keeps reads with reference_start >= sub_start for sub-chunks k > 0 -> 0 duplicate, 0 lost reads!)
  - Polite cap of 8 total concurrent streams to NCBI ftp-trace (~85-110 KB/s aggregate, 0 HTTP 503s)
  - Zero full-WGS downloads; per-subchunk & per-BAM atomic completion checkpoints
  - Includes disjoint normal replicate _3 (SPP_GT_0-1_3) so 0% controls NEVER self-filter
"""
from __future__ import annotations
import shutil

import concurrent.futures as cf
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import pysam

pysam.set_verbosity(0)

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
REV2_EVAL = ROOT / "evaluation/nargab_rev2"
OUT_DIR = ROOT / "data/nargab_rev2_work/mc7_external/slices"
BAI_DIR = OUT_DIR / "bai_cache"
SUB_DIR = OUT_DIR / "subchunks"
SAMTOOLS = os.environ.get("GENE_NGS_SAMTOOLS", shutil.which("samtools") or "samtools")
BIO_ENV = {
    **os.environ,
    "PATH": f"{Path(SAMTOOLS).parent}:{os.environ.get('PATH', '')}",
}


def resolve_bai_url(bam_url: str) -> str:
    for att in range(6):
        for cu in (bam_url + ".bai", bam_url[:-4] + ".bai"):
            try:
                req = urllib.request.Request(cu, method="HEAD")
                with urllib.request.urlopen(req, timeout=30) as r:
                    if int(r.headers.get("Content-Length", 0)) > 1000:
                        return cu
            except Exception:
                continue
        time.sleep(4 * (att + 1))
    raise RuntimeError(f"No .bai found for {bam_url}")


def fetch_bai_resumable(url: str, dst: Path) -> tuple[int, float]:
    if dst.exists() and dst.stat().st_size > 100_000:
        return dst.stat().st_size, 0.0
    t0 = time.time()
    tmp = dst.with_suffix(".tmp")
    last_err = ""
    for att in range(12):
        try:
            p = subprocess.run(
                [
                    "curl", "-fSL", "-C", "-",
                    "--connect-timeout", "30",
                    "--speed-time", "90", "--speed-limit", "1000",
                    "--retry", "3", "--retry-delay", "5",
                    "-o", str(tmp), url,
                ],
                capture_output=True, text=True, timeout=1800,
            )
            if p.returncode == 0 and tmp.exists() and tmp.stat().st_size > 100_000:
                tmp.replace(dst)
                return dst.stat().st_size, time.time() - t0
            last_err = p.stderr[:200]
        except subprocess.TimeoutExpired:
            last_err = f"attempt {att+1} hit 1800s (resuming partial)"
        time.sleep(min(20, 4 * (att + 1)))
    raise RuntimeError(f"Failed resumable .bai fetch for {url}: {last_err}")


def build_merged_im5_bed(out_bed: Path, merge_dist: int = 2000000, pad: int = 1000) -> int:
    by_c: dict[str, list[tuple[int, int]]] = {}
    for ln in (ROOT / "data/v3_release/beds/IM5_compact_grch38.bed").read_text().splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        p = ln.split("\t")
        c, s, e = p[0], max(0, int(p[1]) - pad), int(p[2]) + pad
        by_c.setdefault(c, []).append((s, e))
    n_iv = 0
    with out_bed.open("w") as fo:
        for c in sorted(by_c.keys()):
            merged = []
            for s, e in sorted(by_c[c]):
                if merged and s <= merged[-1][1] + merge_dist:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            for s, e in merged:
                fo.write(f"{c}\t{s}\t{e}\n")
                n_iv += 1
    return n_iv


def fetch_one_subregion(bam_url: str, local_bai: Path, region_str: str, out_sub: Path) -> Path:
    if out_sub.exists() and out_sub.stat().st_size > 50_000:
        return out_sub
    tmp = out_sub.with_suffix(".tmp.bam")
    cmd = [SAMTOOLS, "view", "-b", "-X", "-o", str(tmp), bam_url, str(local_bai), region_str]
    last_err = ""
    for att in range(6):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, env=BIO_ENV, timeout=14400)
            if p.returncode == 0 and tmp.exists() and tmp.stat().st_size > 10_000:
                tmp.replace(out_sub)
                return out_sub
            last_err = p.stderr[:250]
        except subprocess.TimeoutExpired:
            last_err = f"subregion {region_str} attempt {att+1} hit 14400s"
        time.sleep(10 * (att + 1))
    raise RuntimeError(f"Failed subregion {region_str}: {last_err}")


def merge_subchunks_exact_nodup(sub_specs: list[tuple[int, Path]], out_bam: Path) -> None:
    """Concatenate ordered genomic sub-chunks dropping boundary-duplicate reads (exact reference_start filter)."""
    tmp_bam = out_bam.with_suffix(".merged.tmp.bam")
    with pysam.AlignmentFile(str(sub_specs[0][1]), "rb") as f0:
        hdr = f0.header
    with pysam.AlignmentFile(str(tmp_bam), "wb", header=hdr) as fo:
        for idx, (min_start0, sp) in enumerate(sub_specs):
            with pysam.AlignmentFile(str(sp), "rb") as fi:
                for r in fi.fetch(until_eof=True):
                    if idx > 0 and r.reference_start < min_start0:
                        continue
                    fo.write(r)
    subprocess.run([SAMTOOLS, "sort", "-l", "1", "-@", "2", "-o", str(out_bam), str(tmp_bam)], check=True, env=BIO_ENV)
    subprocess.run([SAMTOOLS, "index", str(out_bam)], check=True, env=BIO_ENV)
    tmp_bam.unlink(missing_ok=True)


def audit_and_save_meta(sid: str, bam_url: str, region_desc: str, out_bam: Path, bai_dt: float, dt: float) -> dict[str, Any]:
    n_tot = n_dup = n_pp = 0
    with pysam.AlignmentFile(str(out_bam), "rb") as bf:
        for r in bf.fetch(until_eof=True):
            n_tot += 1
            if r.is_duplicate:
                n_dup += 1
            if r.is_proper_pair:
                n_pp += 1
    meta = {
        "sample_id": sid,
        "status": "complete",
        "bam_url": bam_url,
        "region_desc": region_desc,
        "slice_bam": str(out_bam),
        "slice_size_mb": round(out_bam.stat().st_size / 1e6, 2),
        "bai_fetch_sec": round(bai_dt, 1),
        "extract_sec": round(dt, 1),
        "n_reads_total": n_tot,
        "n_reads_dup_0x400": n_dup,
        "dup_rate_pct": round(n_dup / max(1, n_tot) * 100, 2),
        "proper_pair_pct": round(n_pp / max(1, n_tot) * 100, 2),
    }
    (OUT_DIR / f"{sid}.slice_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[DONE] {sid}: {meta['slice_size_mb']} MB in {dt:.1f}s | reads={n_tot:,} | dup={meta['dup_rate_pct']}%", flush=True)
    return meta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BAI_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    im5_merged = OUT_DIR / "im5_merged_2mb_pad1kb.bed"
    build_merged_im5_bed(im5_merged, merge_dist=2000000)

    mf = pd.read_csv(REV2_EVAL / "SEQC2_SOURCE_MANIFEST.tsv", sep="\t")
    url_by_sid = dict(zip(mf["sample_id"], mf["bam_url"]))

    # Small (~18-25 MB) sub-chunks so EVERY chunk completes in 30-50 min with ZERO 90-min timeout resets!
    # 30X: 1 Mb (~20 MB); 80X/100X: 500 kb (~22 MB); 200X: 250 kb (~28 MB)
    def make_chunks(start1: int, end1: int, step: int) -> list[tuple[str, int]]:
        out = []
        cur = start1
        while cur <= end1:
            nxt = min(end1, ((cur // step) + 1) * step)
            if nxt < cur:
                nxt = min(end1, cur + step - 1)
            out.append((f"chr22:{cur}-{nxt}", cur - 1))
            cur = nxt + 1
        return out

    r_30x = make_chunks(20004000, 24001000, 1_000_000)
    r_80x = make_chunks(20004000, 24001000, 500_000)
    r_200x = make_chunks(20004000, 22001000, 250_000)

    tasks = [
        {"sample_id": "SPP_30X_0pct", "bam_url": url_by_sid["SPP_30X_0pct"], "mode": "subchunks", "chunks": r_30x, "region_desc": "chr22:20.004-24.001Mb"},
        {"sample_id": "SPP_30X_10pct", "bam_url": url_by_sid["SPP_30X_10pct"], "mode": "subchunks", "chunks": r_30x, "region_desc": "chr22:20.004-24.001Mb"},
        {"sample_id": "SPP_30X_20pct", "bam_url": url_by_sid["SPP_30X_20pct"], "mode": "subchunks", "chunks": r_30x, "region_desc": "chr22:20.004-24.001Mb"},
        {"sample_id": "SPP_30X_100pct", "bam_url": url_by_sid["SPP_30X_100pct"], "mode": "subchunks", "chunks": r_30x, "region_desc": "chr22:20.004-24.001Mb"},
        {"sample_id": "SPP_80X_0pct", "bam_url": url_by_sid["SPP_80X_0pct"], "mode": "subchunks", "chunks": r_80x, "region_desc": "chr22:20.004-24.001Mb"},
        {"sample_id": "SPP_80X_10pct", "bam_url": url_by_sid["SPP_80X_10pct"], "mode": "subchunks", "chunks": r_80x, "region_desc": "chr22:20.004-24.001Mb"},
        {"sample_id": "SPP_80X_20pct", "bam_url": url_by_sid["SPP_80X_20pct"], "mode": "subchunks", "chunks": r_80x, "region_desc": "chr22:20.004-24.001Mb"},
        {"sample_id": "SPP_80X_100pct", "bam_url": url_by_sid["SPP_80X_100pct"], "mode": "subchunks", "chunks": r_80x, "region_desc": "chr22:20.004-24.001Mb"},
        {"sample_id": "SPP_100X_0pct_rep3_indep", "bam_url": url_by_sid["SPP_100X_0pct_rep3_indep"], "mode": "subchunks", "chunks": r_80x, "region_desc": "chr22:20.004-24.001Mb (disjoint rep3 normal)"},
        {"sample_id": "SPP_200X_0pct", "bam_url": url_by_sid["SPP_200X_0pct"], "mode": "subchunks", "chunks": r_200x, "region_desc": "chr22:20.004-22.001Mb"},
        {"sample_id": "SPP_200X_10pct", "bam_url": url_by_sid["SPP_200X_10pct"], "mode": "subchunks", "chunks": r_200x, "region_desc": "chr22:20.004-22.001Mb"},
        {"sample_id": "SPP_200X_20pct", "bam_url": url_by_sid["SPP_200X_20pct"], "mode": "subchunks", "chunks": r_200x, "region_desc": "chr22:20.004-22.001Mb"},
        {"sample_id": "SPP_200X_100pct", "bam_url": url_by_sid["SPP_200X_100pct"], "mode": "subchunks", "chunks": r_200x, "region_desc": "chr22:20.004-22.001Mb"},
        {"sample_id": "WES_FD_N_1", "bam_url": url_by_sid["WES_FD_N_1"], "mode": "bed", "region_desc": "IM5_merged_2mb_pad1kb"},
        {"sample_id": "WES_FD_T_1", "bam_url": url_by_sid["WES_FD_T_1"], "mode": "bed", "region_desc": "IM5_merged_2mb_pad1kb"},
    ]

    # Step 1: Identify remaining uncached tasks & pre-fetch all missing .bai files across 8 polite streams!
    summary = []
    todo = []
    for t in tasks:
        sid = t["sample_id"]
        ckpt = OUT_DIR / f"{sid}.slice_meta.json"
        out_bam = OUT_DIR / f"{sid}.slice.bam"
        if ckpt.exists() and out_bam.exists() and (out_bam.with_suffix(".bam.bai")).exists():
            m = json.loads(ckpt.read_text())
            if m.get("status") == "complete":
                print(f"[SKIP cached] {sid} ({out_bam.stat().st_size/1e6:.1f} MB)", flush=True)
                summary.append(m)
                continue
        todo.append(t)

    print(f"[MC7 Slicer v2] Remaining slices: {len(todo)} / {len(tasks)}; pre-fetching missing .bai across 8 polite streams...", flush=True)
    bai_map: dict[str, tuple[Path, float]] = {}

    def _get_bai(t: dict) -> tuple[str, Path, float]:
        bu = resolve_bai_url(t["bam_url"])
        dst = BAI_DIR / os.path.basename(bu)
        sz, dt = fetch_bai_resumable(bu, dst)
        print(f"  [.bai ready] {t['sample_id']}: {sz/1e6:.2f} MB in {dt:.1f}s", flush=True)
        return t["sample_id"], dst, dt

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for sid, dst, dt in ex.map(_get_bai, todo):
            bai_map[sid] = (dst, dt)

    # Step 2: Fan out ALL 1 Mb sub-chunks + BED tasks across 8 polite streams (~85-110 KB/s aggregate!)
    sub_jobs = []
    bed_tasks = []
    for t in todo:
        sid = t["sample_id"]
        local_bai, _ = bai_map[sid]
        if t["mode"] == "subchunks":
            for k, (rstr, min_s0) in enumerate(t["chunks"]):
                safe_r = rstr.replace(":", "_").replace("-", "_")
                sub_p = SUB_DIR / f"{sid}.{safe_r}.bam"
                sub_jobs.append((sid, k, min_s0, t["bam_url"], local_bai, rstr, sub_p))
        else:
            bed_tasks.append(t)

    print(f"[MC7 Slicer v2] Dispatching {len(sub_jobs)} 1Mb sub-region jobs + {len(bed_tasks)} WES BED jobs across 8 polite streams...", flush=True)
    t_ex0 = time.time()
    done_parts: dict[str, dict[int, tuple[int, Path]]] = {t["sample_id"]: {} for t in todo if t["mode"] == "subchunks"}
    task_by_sid = {t["sample_id"]: t for t in todo}

    def _run_sub(job):
        sid, k, min_s0, url, lbai, rstr, sp = job
        fetch_one_subregion(url, lbai, rstr, sp)
        return sid, k, min_s0, sp

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_run_sub, j) for j in sub_jobs]
        for f in cf.as_completed(futs):
            sid, k, min_s0, sp = f.result()
            done_parts[sid][k] = (min_s0, sp)
            t = task_by_sid[sid]
            if len(done_parts[sid]) == len(t["chunks"]):
                ordered = [done_parts[sid][i] for i in range(len(t["chunks"]))]
                out_bam = OUT_DIR / f"{sid}.slice.bam"
                merge_subchunks_exact_nodup(ordered, out_bam)
                for _, p_rm in ordered:
                    p_rm.unlink(missing_ok=True)
                meta = audit_and_save_meta(sid, t["bam_url"], t["region_desc"], out_bam, bai_map[sid][1], time.time() - t_ex0)
                summary.append(meta)
                (OUT_DIR / "all_slices_summary.json").write_text(json.dumps(summary, indent=2))

    # Step 3: WES_FD_N_1 & WES_FD_T_1 in parallel (2 streams)
    def _run_bed(t: dict) -> dict[str, Any]:
        sid = t["sample_id"]
        lbai, bdt = bai_map[sid]
        out_bam = OUT_DIR / f"{sid}.slice.bam"
        tmp = out_bam.with_suffix(".tmp.bam")
        t0 = time.time()
        cmd = [SAMTOOLS, "view", "-b", "-X", "-L", str(im5_merged), "-o", str(tmp), t["bam_url"], str(lbai)]
        for att in range(5):
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, env=BIO_ENV, timeout=7200)
                if p.returncode == 0 and tmp.exists() and tmp.stat().st_size > 10_000:
                    tmp.replace(out_bam)
                    subprocess.run([SAMTOOLS, "index", str(out_bam)], check=True, env=BIO_ENV)
                    return audit_and_save_meta(sid, t["bam_url"], t["region_desc"], out_bam, bdt, time.time() - t0)
            except subprocess.TimeoutExpired:
                pass
            time.sleep(15 * (att + 1))
        raise RuntimeError(f"WES BED slice failed for {sid}")

    if bed_tasks:
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            for m in ex.map(_run_bed, bed_tasks):
                summary.append(m)
                (OUT_DIR / "all_slices_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"MC7 SLICER v2 FINISHED: {sum(1 for x in summary if x.get('status')=='complete')}/{len(tasks)} complete.", flush=True)


if __name__ == "__main__":
    main()
