#!/usr/bin/env python3
"""Experiment C: Full 608-sample BWA-MEM vs minimap2 -ax sr Aligner Control
(LoFreq 2.1.5 + FreeBayes v1.3.10 + Delly 2.8.2 sr 2-mode) + Deep BAM Anatomy
of the 4 Missed Delly Fusions under both aligners.

Strictly read-only on data/v3_release/ and evaluation/v3_release/.
Supports sample-level JSON checkpoints for full resumability.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pysam

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.nargab.common import (
    BWA_IDX_PREFIX,
    EVAL_DIR,
    FREEBAYES_MAX_COMPLEX_GAP,
    MISSED_FUSION_SAMPLES,
    REF_DIR,
    WORK_DIR,
    align_chunk_multiplexed_generic,
    build_full_1248_tasks,
    run_delly_modes_one,
    run_freebayes_one,
    run_lofreq_one,
)

BAM_TMP_DIR = WORK_DIR / "bams_bwa_chunk"
MISSED_SV_BAM_BWA = WORK_DIR / "bams_missed_sv_bwa"
MISSED_SV_BAM_MM2 = WORK_DIR / "bams_missed_sv_mm2"

CKPT_BWA_LF = WORK_DIR / "ckpt_bwa_lofreq"
CKPT_BWA_FB = WORK_DIR / "ckpt_bwa_freebayes"
CKPT_BWA_DELLY = WORK_DIR / "ckpt_bwa_delly"
CKPT_MM2_DELLY = WORK_DIR / "ckpt_mm2_delly"

MISSED_FUSION_SPECS = [
    ("V3_SYN_01632", "B2M", "TRIM69"),
    ("V3_SYN_02371", "CDKN2A", "CDKN2A"),
    ("V3_SYN_03107", "TERT", "ZNF595"),
    ("V3_SYN_09361", "TERT", "SLC6A3"),
]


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


def process_bwa_chunk(
    chunk_tasks: list[dict],
    align_threads: int = 10,
    caller_workers: int = 10,
) -> None:
    """Align chunk with BWA-MEM -Y, run LoFreq + FreeBayes + Delly 2-mode, save checkpoints, clean BAMs."""
    pending = []
    for t in chunk_tasks:
        sid = t["sample_id"]
        need_lf = not _is_done(CKPT_BWA_LF, sid)
        need_fb = not _is_done(CKPT_BWA_FB, sid)
        need_dl = (bool(t["is_normal_pon"]) or len(t["svs"]) > 0) and (not _is_done(CKPT_BWA_DELLY, sid))
        need_mb = (sid in MISSED_FUSION_SAMPLES) and (not (MISSED_SV_BAM_BWA / f"{sid}.bam.bai").exists())
        if need_lf or need_fb or need_dl or need_mb:
            pending.append((t, need_lf, need_fb, need_dl, need_mb))

    if not pending:
        return

    pending_tasks = [x[0] for x in pending]
    ref_fa = REF_DIR / "hg38.fa"

    dt_aln = align_chunk_multiplexed_generic(pending_tasks, BAM_TMP_DIR, aligner="bwa_mem", threads=align_threads)
    print(f"    [BWA-MEM] aligned {len(pending_tasks)} samples in {dt_aln}s", flush=True)

    # Archive the 4 missed-fusion BWA-MEM BAMs
    MISSED_SV_BAM_BWA.mkdir(parents=True, exist_ok=True)
    for t, _, _, _, need_mb in pending:
        sid = t["sample_id"]
        if need_mb and (BAM_TMP_DIR / f"{sid}.bam.bai").exists():
            shutil.copy2(BAM_TMP_DIR / f"{sid}.bam", MISSED_SV_BAM_BWA / f"{sid}.bam")
            shutil.copy2(BAM_TMP_DIR / f"{sid}.bam.bai", MISSED_SV_BAM_BWA / f"{sid}.bam.bai")

    # 1. LoFreq 2.1.5 (2 pp-threads each x 5 concurrent workers = 10 threads)
    lf_tasks = [t for t, need_lf, *_ in pending if need_lf]
    if lf_tasks:
        t0 = time.perf_counter()

        def _lf_one(t: dict) -> str:
            sid = t["sample_id"]
            res = run_lofreq_one(BAM_TMP_DIR / f"{sid}.bam", Path(t["bed_path"]), ref_fa, threads=2)
            payload = {
                "sample_id": sid,
                "group": t["group"],
                "panel_id": t["panel_id"],
                "purity": float(t["purity"]),
                "target_depth": float(t["target_depth"]),
                "core_bp": int(t["core_bp"]),
                "aligner": "bwa_mem",
                "caller": "lofreq_2.1.5",
                "status": "complete",
                **res,
            }
            _write_json_atomic(CKPT_BWA_LF / f"{sid}.json", payload)
            return sid

        with cf.ThreadPoolExecutor(max_workers=max(1, caller_workers // 2)) as pool:
            for f in [pool.submit(_lf_one, t) for t in lf_tasks]:
                f.result()
        print(f"    [BWA LoFreq] completed {len(lf_tasks)} samples in {round(time.perf_counter() - t0, 1)}s", flush=True)

    # 2. FreeBayes v1.3.10
    fb_tasks = [t for t, _, need_fb, *_ in pending if need_fb]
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
                "aligner": "bwa_mem",
                "caller": "freebayes_1.3.10",
                "max_complex_gap": FREEBAYES_MAX_COMPLEX_GAP,
                "status": "complete",
                **res,
            }
            _write_json_atomic(CKPT_BWA_FB / f"{sid}.json", payload)
            return sid

        with cf.ThreadPoolExecutor(max_workers=caller_workers) as pool:
            for f in [pool.submit(_fb_one, t) for t in fb_tasks]:
                f.result()
        print(f"    [BWA FreeBayes] completed {len(fb_tasks)} samples in {round(time.perf_counter() - t0, 1)}s", flush=True)

    # 3. Delly 2.8.2 sr (default + relaxed)
    dl_tasks = [t for t, _, _, need_dl, _ in pending if need_dl]
    if dl_tasks:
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
                "aligner": "bwa_mem",
                "status": "complete",
                "modes": res,
            }
            _write_json_atomic(CKPT_BWA_DELLY / f"{sid}.json", payload)
            return sid

        with cf.ThreadPoolExecutor(max_workers=min(6, caller_workers)) as pool:
            for f in [pool.submit(_dl_one, t) for t in dl_tasks]:
                f.result()
        print(f"    [BWA Delly 2-mode] completed {len(dl_tasks)} samples in {round(time.perf_counter() - t0, 1)}s", flush=True)

    # Clean up chunk BAMs
    for t in pending_tasks:
        sid = t["sample_id"]
        (BAM_TMP_DIR / f"{sid}.bam").unlink(missing_ok=True)
        (BAM_TMP_DIR / f"{sid}.bam.bai").unlink(missing_ok=True)


def _summarize_dist(vals: list[int | float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None, "mean": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(len(arr)),
        "min": round(float(np.min(arr)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.median(arr)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "max": round(float(np.max(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
    }


def inspect_sv_in_bam(bam_path: Path, sv: dict[str, Any]) -> dict[str, Any]:
    """Deeply inspect MAPQ, soft-clips, SA tags, and discordant pairs around both breakends."""
    c1, p1 = str(sv["chrom1"]), int(sv["pos1"])
    c2, p2 = str(sv["chrom2"]), int(sv["pos2"])
    win_bp = 500
    clip_tol = 50

    def _inspect_end(af: pysam.AlignmentFile, chrom: str, pos: int, partner_c: str, partner_p: int) -> dict[str, Any]:
        all_mapq = []
        supp_mapq = []
        clip_lens = []
        sa_total = 0
        sa_partner_hits = 0
        sa_partner_mapqs = []
        disc_pairs = 0
        disc_mapqs = []
        disc_qnames = set()
        split_qnames = set()
        sa_partner_qnames = set()

        for rd in af.fetch(chrom, max(0, pos - win_bp), pos + win_bp):
            if rd.is_unmapped or rd.is_secondary:
                continue
            mq = int(rd.mapping_quality)
            all_mapq.append(mq)

            # Soft-clips near breakend (+/- clip_tol)
            if rd.cigartuples:
                rs = rd.reference_start + 1
                re = rd.reference_end or rs
                # Leading soft clip at reference_start
                if rd.cigartuples[0][0] == 4 and abs(rs - pos) <= clip_tol:
                    clen = rd.cigartuples[0][1]
                    clip_lens.append(clen)
                    split_qnames.add(rd.query_name)
                    supp_mapq.append(mq)
                # Trailing soft clip at reference_end
                if rd.cigartuples[-1][0] == 4 and abs(re - pos) <= clip_tol:
                    clen = rd.cigartuples[-1][1]
                    clip_lens.append(clen)
                    split_qnames.add(rd.query_name)
                    supp_mapq.append(mq)

            # SA supplementary tag inspection
            if rd.has_tag("SA"):
                sa_total += 1
                sa_str = str(rd.get_tag("SA"))
                for entry in sa_str.split(";"):
                    if not entry:
                        continue
                    parts = entry.split(",")
                    if len(parts) >= 5:
                        sc, sp, s_mq = parts[0], int(parts[1]), int(parts[4])
                        if sc == partner_c and abs(sp - partner_p) <= 1000:
                            sa_partner_hits += 1
                            sa_partner_mapqs.append(s_mq)
                            sa_partner_qnames.add(rd.query_name)
                            supp_mapq.append(mq)

            # Discordant mate pair pointing to partner locus
            if rd.is_paired and not rd.mate_is_unmapped and not rd.is_supplementary:
                mc = rd.next_reference_name
                mp = rd.next_reference_start + 1
                if mc == partner_c and abs(mp - partner_p) <= 1000:
                    # Exclude normal concordant pairs if intrachromosomal very close
                    if chrom != partner_c or abs(pos - partner_p) > 1500:
                        disc_pairs += 1
                        disc_mapqs.append(mq)
                        disc_qnames.add(rd.query_name)
                        supp_mapq.append(mq)

        union_junc = split_qnames | sa_partner_qnames | disc_qnames
        return {
            "window_reads": len(all_mapq),
            "all_reads_mapq": _summarize_dist(all_mapq),
            "all_reads_mapq0_frac": round(sum(x == 0 for x in all_mapq) / max(1, len(all_mapq)), 4),
            "all_reads_mapq_ge20_frac": round(sum(x >= 20 for x in all_mapq) / max(1, len(all_mapq)), 4),
            "junction_supporting_reads_mapq": _summarize_dist(supp_mapq),
            "junction_supporting_mapq0_count": sum(x == 0 for x in supp_mapq),
            "junction_supporting_mapq_ge20_count": sum(x >= 20 for x in supp_mapq),
            "soft_clip_count_near_bp": len(clip_lens),
            "soft_clip_len_dist": _summarize_dist(clip_lens),
            "soft_clip_ge15bp": sum(x >= 15 for x in clip_lens),
            "soft_clip_ge25bp": sum(x >= 25 for x in clip_lens),
            "sa_tag_reads_in_window": sa_total,
            "sa_partner_hits": sa_partner_hits,
            "sa_partner_unique_qnames": len(sa_partner_qnames),
            "sa_partner_mapq_dist": _summarize_dist(sa_partner_mapqs),
            "discordant_mate_reads_to_partner": disc_pairs,
            "discordant_unique_qnames": len(disc_qnames),
            "discordant_mapq_dist": _summarize_dist(disc_mapqs),
            "union_supporting_qnames": len(union_junc),
        }

    with pysam.AlignmentFile(str(bam_path), "rb") as af:
        e1 = _inspect_end(af, c1, p1, c2, p2)
        e2 = _inspect_end(af, c2, p2, c1, p1)
    return {"breakend1": e1, "breakend2": e2}


def dissect_4_missed_fusions(tasks: list[dict]) -> dict[str, Any]:
    """Produce complete 2x2 Delly + dual-aligner BAM anatomy for the 4 missed V3_Main fusions."""
    task_map = {t["sample_id"]: t for t in tasks}
    events_out = []
    for sid, g1, g2 in MISSED_FUSION_SPECS:
        t = task_map[sid]
        sv = next(s for s in t["svs"] if s["gene1"] == g1 and s["gene2"] == g2)
        mm2_bam = MISSED_SV_BAM_MM2 / f"{sid}.bam"
        bwa_bam = MISSED_SV_BAM_BWA / f"{sid}.bam"
        mm2_dl = json.loads((CKPT_MM2_DELLY / f"{sid}.json").read_text())["modes"] if (CKPT_MM2_DELLY / f"{sid}.json").exists() else {}
        bwa_dl = json.loads((CKPT_BWA_DELLY / f"{sid}.json").read_text())["modes"] if (CKPT_BWA_DELLY / f"{sid}.json").exists() else {}

        def _extract_status(modes_d: dict, mkey: str) -> dict[str, Any]:
            md = modes_d.get(mkey, {})
            def _find(lst_key: str) -> dict | None:
                for x in md.get(lst_key, []):
                    if x.get("gene1") == g1 and x.get("gene2") == g2:
                        return x
                return None
            p_hit = _find("pass_matched_strict_ct")
            a_hit = _find("all_matched_strict_ct")
            w_hit = _find("all_matched_any_ct_250bp")
            return {
                "pass_strict_50bp": bool(p_hit and p_hit["detected"]),
                "all_strict_50bp": bool(a_hit and a_hit["detected"]),
                "all_any_ct_250bp": bool(w_hit and w_hit["detected"]),
                "matched_call": (a_hit or w_hit or {}).get("matched_call"),
            }

        events_out.append({
            "sample_id": sid,
            "fusion": f"{g1}--{g2}",
            "chrom1": sv["chrom1"],
            "pos1": sv["pos1"],
            "chrom2": sv["chrom2"],
            "pos2": sv["pos2"],
            "conn_type": sv["conn_type"],
            "sv_class": sv["sv_class"],
            "junction_af": sv["junction_af"],
            "purity": t["purity"],
            "detection_2x2": {
                "minimap2_delly_sr_default": _extract_status(mm2_dl, "delly_sr_default"),
                "minimap2_delly_sr_relaxed": _extract_status(mm2_dl, "delly_sr_relaxed"),
                "bwa_mem_delly_sr_default": _extract_status(bwa_dl, "delly_sr_default"),
                "bwa_mem_delly_sr_relaxed": _extract_status(bwa_dl, "delly_sr_relaxed"),
            },
            "bam_anatomy_minimap2": inspect_sv_in_bam(mm2_bam, sv) if mm2_bam.exists() else None,
            "bam_anatomy_bwa_mem": inspect_sv_in_bam(bwa_bam, sv) if bwa_bam.exists() else None,
        })

    out_p = EVAL_DIR / "exp_c_missed_4_fusions_anatomy.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"missed_4_fusions": events_out}, indent=2) + "\n")
    return {"missed_4_fusions": events_out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--align-threads", type=int, default=10)
    ap.add_argument("--caller-workers", type=int, default=10)
    ap.add_argument("--dissect-only", action="store_true")
    args = ap.parse_args()

    # Verify BWA index exists
    for ext in (".bwt", ".pac", ".ann", ".amb", ".sa"):
        p = Path(f"{BWA_IDX_PREFIX}{ext}")
        assert p.exists(), f"Missing BWA index file: {p}"

    t_start = time.perf_counter()
    tasks = build_full_1248_tasks()
    core_tasks = [t for t in tasks if t["group"] in ("Normal_PoN_IM5", "Normal_PoN_IM3", "V3_Main_120x", "RealPaired_Direct")]
    assert len(core_tasks) == 608

    if not args.dissect_only:
        print(f"[EXP C-BWA] Processing 608 core 120x samples in chunks of {args.chunk_size}...", flush=True)
        for i in range(0, len(core_tasks), args.chunk_size):
            ch = core_tasks[i : i + args.chunk_size]
            print(f"  BWA chunk {i // args.chunk_size + 1}/{(len(core_tasks) + args.chunk_size - 1) // args.chunk_size} ({i}..{i + len(ch) - 1})", flush=True)
            process_bwa_chunk(ch, align_threads=args.align_threads, caller_workers=args.caller_workers)

    print("[EXP C-Anatomy] Dissecting the 4 missed Delly fusions across minimap2 and BWA-MEM BAMs...", flush=True)
    dissect_4_missed_fusions(tasks)
    print(f"[EXP C DONE] Completed in {round(time.perf_counter() - t_start, 1)}s", flush=True)


if __name__ == "__main__":
    main()
