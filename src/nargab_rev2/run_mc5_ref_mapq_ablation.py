#!/usr/bin/env python3
"""Wave 1B — MC5: 4-Way Reference Genome & MAPQ=0 Controlled Ablation.

Balanced Cohort (N = 42 core 120x samples):
  - 4 missed V3_Main fusions (V3_SYN_01632, V3_SYN_02371, V3_SYN_03107, V3_SYN_09361)
  - 2 missed high-FASTQ MNVs (V3_SYN_06080 NOTCH4, RealPaired_045_Direct AKT3)
  - 20 matched positive-control samples (10 detected SV + 10 detected MNV samples)
  - 16 negative-control samples (8 Normal_PoN + 8 zero-mutation V3_Main tumours)

4 Controlled Reference / MAPQ Arms (zero presupposition of full rescue):
  - Arm R0: Current UCSC full hg38.fa (455 contigs incl. 261 unmasked _alt; minimap2 & BWA-MEM)
  - Arm R1: hg38_primary_only.fa (194 contigs, 0 _alt; minimap2 & BWA-MEM)
  - Arm R2: True ALT-Aware BWA-MEM (hg38.fa + official Broad hg38.fa.alt + k8 bwa-postalt.js)
  - Arm R3: Diagnostic Relaxed MAPQ on R0 & R1 (Delly sr -q 0, FreeBayes -m 0)

Quantifies event-by-event rescue vs false-positive / mis-mapping trade-off across all 42 samples.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam

pysam.set_verbosity(0)

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab.common import (
    BIO_BIN,
    BIO_ENV,
    CALLER_BIN,
    CALLER_ENV,
    FREEBAYES_MAX_COMPLEX_GAP,
    MISSED_FUSION_SAMPLES,
    REF_DIR,
    WORK_DIR,
    build_full_1248_tasks,
    left_normalize_variant,
    run_delly_modes_one,
    run_freebayes_one,
    run_lofreq_one,
)

REV2_WORK = ROOT / "data/nargab_rev2_work"
REV2_EVAL = ROOT / "evaluation/nargab_rev2"
MC5_WORK = REV2_WORK / "mc5_ref_mapq"
MC5_CKPT = MC5_WORK / "ckpt"

REF_FULL = REF_DIR / "hg38.fa"
REF_PRIM = REV2_WORK / "ref/hg38_primary_only.fa"
BWA_FULL = WORK_DIR / "bwa_index/hg38"
BWA_PRIM = REV2_WORK / "bwa_index_primary/hg38_primary_only.fa"
BWA_ALT = REV2_WORK / "bwa_index_alt/hg38"
ALT_SAM = REV2_WORK / "ref/hg38.fa.alt"
POSTALT_JS = REV2_WORK / "ref/bwa-postalt.js"

TARGET_MISSED_MNV = {
    "V3_SYN_06080": ("chr6", 32198467, "GG", "AA", "NOTCH4"),
    "RealPaired_045_Direct": ("chr1", 243695665, "CC", "AT", "AKT3"),
}


from src.nargab_rev2.fast_align import ensure_primary_mmi, fast_align_chunk_multiplexed

def align_42_multiplexed_arm(selected: list[tuple[dict, str]], arm: str, out_bam_dir: Path, threads: int = 10) -> None:
    """Single-pass multiplexed alignment using compiled C fast_sam_demux (5.5 GB peak RAM, ~9x faster!)."""
    tasks = [t for t, _ in selected]
    if arm == "R0_mm2_full":
        fast_align_chunk_multiplexed(tasks, out_bam_dir, aligner="minimap2", ref_target=REF_DIR / "hg38_sr.mmi", threads=threads, sort_workers=10)
    elif arm == "R1_mm2_primary":
        fast_align_chunk_multiplexed(tasks, out_bam_dir, aligner="minimap2", ref_target=ensure_primary_mmi(), threads=threads, sort_workers=10)
    elif arm == "R0_bwa_full":
        fast_align_chunk_multiplexed(tasks, out_bam_dir, aligner="bwa_mem", ref_target=BWA_FULL, threads=threads, sort_workers=10)
    elif arm == "R1_bwa_primary":
        fast_align_chunk_multiplexed(tasks, out_bam_dir, aligner="bwa_mem", ref_target=BWA_PRIM, threads=threads, sort_workers=10)
    elif arm == "R2_bwa_alt_aware":
        fast_align_chunk_multiplexed(
            tasks, out_bam_dir, aligner="bwa_mem", ref_target=BWA_ALT,
            postalt_cmd=[str(BIO_BIN / "k8"), str(POSTALT_JS), str(ALT_SAM)],
            threads=threads, sort_workers=10,
        )
    else:
        raise ValueError(arm)


def run_delly_q(bam_path: Path, ref_fa: Path, truth_svs: list[dict], mapq_min: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="dlmc5_") as td:
        bcf = Path(td) / "out.bcf"
        subprocess.run(
            [str(CALLER_BIN / "delly"), "sr", "-q", str(mapq_min), "-g", str(ref_fa), "-o", str(bcf), str(bam_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )
        calls_pass = []
        calls_all = []
        if bcf.exists() and bcf.stat().st_size > 0:
            with pysam.VariantFile(str(bcf)) as vf:
                for r in vf:
                    filt = list(r.filter.keys())
                    is_pass = (len(filt) == 0) or (filt == ["PASS"])
                    c1 = r.chrom
                    p1 = int(r.pos)
                    c2 = str(r.info.get("CHR2", c1))
                    p2 = int(r.info.get("END", r.info.get("POS2", p1)))
                    rec = {"c1": c1, "p1": p1, "c2": c2, "p2": p2, "is_pass": is_pass, "svtype": str(r.info.get("SVTYPE", ""))}
                    calls_all.append(rec)
                    if is_pass:
                        calls_pass.append(rec)

        def match_svs(cands: list[dict]) -> list[bool]:
            hits = []
            for s in truth_svs:
                sc1, sp1, sc2, sp2 = str(s["chrom1"]), int(s["pos1"]), str(s["chrom2"]), int(s["pos2"])
                ok = False
                for c in cands:
                    if (c["c1"] == sc1 and c["c2"] == sc2 and abs(c["p1"] - sp1) <= 500 and abs(c["p2"] - sp2) <= 500) or \
                       (c["c1"] == sc2 and c["c2"] == sc1 and abs(c["p1"] - sp2) <= 500 and abs(c["p2"] - sp1) <= 500):
                        ok = True
                        break
                hits.append(ok)
            return hits

        tp_pass = match_svs(calls_pass)
        tp_all = match_svs(calls_all)
        return {
            "n_calls_pass": len(calls_pass),
            "n_calls_all": len(calls_all),
            "n_truth_sv": len(truth_svs),
            "tp_pass": sum(tp_pass),
            "tp_all": sum(tp_all),
            "fp_pass": max(0, len(calls_pass) - sum(tp_pass)),
            "per_sv_pass": tp_pass,
        }


def run_freebayes_m(bam_path: Path, bed_path: Path, ref_fa: Path, mq_min: int) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="fbmc5_") as td:
        raw_vcf = Path(td) / "fb.vcf"
        subprocess.run(
            [
                str(BIO_BIN / "freebayes"), "-f", str(ref_fa), "-t", str(bed_path),
                "--pooled-continuous", "--use-best-n-alleles", "4",
                "--max-complex-gap", str(FREEBAYES_MAX_COMPLEX_GAP),
                "--min-alternate-fraction", "0.01", "--min-alternate-count", "2",
                "--min-base-quality", "20", "--min-mapping-quality", str(mq_min),
                str(bam_path),
            ],
            stdout=raw_vcf.open("w"), stderr=subprocess.DEVNULL, check=True, env=BIO_ENV,
        )
        calls = []
        with pysam.FastaFile(str(ref_fa)) as fa, pysam.VariantFile(str(raw_vcf)) as vf:
            for r in vf:
                if not r.alts:
                    continue
                dp = int(r.info.get("DP", 0) or 0)
                ao_raw = r.info.get("AO", ())
                aos = list(ao_raw) if isinstance(ao_raw, tuple) else [int(ao_raw or 0)]
                q = float(r.qual or 0.0)
                for a_seq, ao_i in zip(r.alts, aos):
                    if a_seq is None:
                        continue
                    c, p, rn, an = left_normalize_variant(fa, r.chrom, int(r.pos), r.ref, a_seq)
                    if rn != an:
                        calls.append({"chrom": c, "pos": p, "ref": rn, "alt": an, "ao": int(ao_i), "dp": dp, "af": round(int(ao_i) / max(1, dp), 5), "qual": round(q, 4)})
        return calls


def audit_locus_mapq(bam_path: Path, chrom: str, pos: int, window: int = 500) -> dict[str, Any]:
    dp = mq0 = sc25 = sa = 0
    mqs = []
    with pysam.AlignmentFile(str(bam_path), "rb") as bf:
        for r in bf.fetch(chrom, max(0, pos - window), pos + window):
            if r.is_unmapped or r.is_secondary:
                continue
            dp += 1
            mqs.append(r.mapping_quality)
            if r.mapping_quality == 0:
                mq0 += 1
            if r.cigartuples and ((r.cigartuples[0][0] == 4 and r.cigartuples[0][1] >= 25) or (r.cigartuples[-1][0] == 4 and r.cigartuples[-1][1] >= 25)):
                sc25 += 1
            if r.has_tag("SA"):
                sa += 1
    return {"dp": dp, "mq0_frac": round(mq0 / max(1, dp), 4), "med_mq": round(float(np.median(mqs)), 1) if mqs else None, "sc25": sc25, "sa": sa}


def eval_sample_one_arm(t: dict, role: str, arm_name: str, ref_fa: Path, bam_p: Path) -> tuple[str, dict[str, Any]]:
    sid = t["sample_id"]
    bed_p = Path(t["bed_path"])
    truth_keys = set()
    mnv_keys = set()
    with pysam.FastaFile(str(REF_FULL)) as fa:
        for m in t["mutations"]:
            k = left_normalize_variant(fa, m["chrom"], int(m["pos"]), m["ref"], m["alt"])
            truth_keys.add(k)
            if m["fine_class"] == "MNV":
                mnv_keys.add(k)

    fb_m1 = run_freebayes_m(bam_p, bed_p, ref_fa, mq_min=1)
    fb_m1_filt = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for c in fb_m1 if c["ao"] >= 5 and c["af"] >= 0.04}
    arm_res: dict[str, Any] = {
        "fb_m1_ao5_af4": {
            "n_calls": len(fb_m1_filt),
            "tp": len(fb_m1_filt & truth_keys),
            "fp": len(fb_m1_filt - truth_keys),
            "mnv_tp": len(fb_m1_filt & mnv_keys),
            "mnv_n": len(mnv_keys),
        },
    }
    if t["svs"] or role.startswith("neg_"):
        arm_res["delly_q1"] = run_delly_q(bam_p, ref_fa, t["svs"], mapq_min=1)

    if arm_name in ("R0_mm2_full", "R1_mm2_primary", "R0_bwa_full", "R1_bwa_primary"):
        fb_m0 = run_freebayes_m(bam_p, bed_p, ref_fa, mq_min=0)
        fb_m0_filt = {(c["chrom"], c["pos"], c["ref"], c["alt"]) for c in fb_m0 if c["ao"] >= 5 and c["af"] >= 0.04}
        arm_res["R3_fb_m0_ao5_af4"] = {
            "n_calls": len(fb_m0_filt),
            "tp": len(fb_m0_filt & truth_keys),
            "fp": len(fb_m0_filt - truth_keys),
            "mnv_tp": len(fb_m0_filt & mnv_keys),
            "mnv_n": len(mnv_keys),
        }
        if t["svs"] or role.startswith("neg_"):
            arm_res["R3_delly_q0"] = run_delly_q(bam_p, ref_fa, t["svs"], mapq_min=0)

    if sid in MISSED_FUSION_SAMPLES:
        sv_anat = []
        for s in t["svs"]:
            sv_anat.append({
                "fusion": f"{s['gene1']}--{s['gene2']}",
                "b1": audit_locus_mapq(bam_p, s["chrom1"], int(s["pos1"])),
                "b2": audit_locus_mapq(bam_p, s["chrom2"], int(s["pos2"])),
            })
        arm_res["missed_sv_anatomy"] = sv_anat
    if sid in TARGET_MISSED_MNV:
        ch, pos, ref, alt, gene = TARGET_MISSED_MNV[sid]
        k_tgt = (ch, pos, ref, alt)
        arm_res["missed_mnv_anatomy"] = {
            "gene": gene,
            "locus": f"{ch}:{pos} {ref}>{alt}",
            "mapq_stats": audit_locus_mapq(bam_p, ch, pos, window=50),
            "fb_m1_called": k_tgt in fb_m1_filt,
            "fb_m0_called": (k_tgt in fb_m0_filt) if "R3_fb_m0_ao5_af4" in arm_res else None,
        }
    return sid, arm_res


def main() -> None:
    t0 = time.perf_counter()
    MC5_CKPT.mkdir(parents=True, exist_ok=True)
    # Wait for BWA primary index if still finishing
    while not (BWA_PRIM.parent / "hg38_primary_only.fa.sa").exists():
        print("[MC5] Waiting 30s for bwa index hg38_primary_only.fa...", flush=True)
        time.sleep(30)

    all_tasks = build_full_1248_tasks()
    by_sid = {t["sample_id"]: t for t in all_tasks}

    # Build exact 42-sample balanced cohort
    selected: list[tuple[dict, str]] = []
    seen = set()
    for sid in sorted(MISSED_FUSION_SAMPLES):
        selected.append((by_sid[sid], "missed_fusion"))
        seen.add(sid)
    for sid in sorted(TARGET_MISSED_MNV):
        selected.append((by_sid[sid], "missed_mnv"))
        seen.add(sid)

    # 10 positive-control SV samples + 10 positive-control MNV samples (deterministic sorted order)
    pos_sv = [t for t in all_tasks if t["group"] == "V3_Main_120x" and t["svs"] and t["sample_id"] not in seen][:10]
    for t in pos_sv:
        selected.append((t, "pos_ctrl_sv"))
        seen.add(t["sample_id"])
    pos_mnv = [t for t in all_tasks if t["group"] == "V3_Main_120x" and any(m["fine_class"] == "MNV" for m in t["mutations"]) and t["sample_id"] not in seen][:10]
    for t in pos_mnv:
        selected.append((t, "pos_ctrl_mnv"))
        seen.add(t["sample_id"])

    # 8 Normal_PoN + 8 zero-mutation V3_Main negative controls
    pon_8 = [t for t in all_tasks if t["is_normal_pon"]]
    for t in pon_8:
        selected.append((t, "neg_pon"))
        seen.add(t["sample_id"])
    zm_8 = [t for t in all_tasks if t["group"] == "V3_Main_120x" and not t["mutations"] and not t["svs"] and t["sample_id"] not in seen][:8]
    for t in zm_8:
        selected.append((t, "neg_zeromut"))
        seen.add(t["sample_id"])

    print(f"[MC5] Running 4-way Reference/MAPQ ablation across {len(selected)} samples (1 multiplexed pass per arm)...", flush=True)
    arm_specs = [
        ("R0_mm2_full", REF_FULL),
        ("R1_mm2_primary", REF_PRIM),
        ("R0_bwa_full", REF_FULL),
        ("R1_bwa_primary", REF_PRIM),
        ("R2_bwa_alt_aware", REF_FULL),
    ]
    per_arm_res: dict[str, dict[str, Any]] = {}
    for arm_name, ref_fa in arm_specs:
        arm_ckpt = MC5_CKPT / f"arm_{arm_name}.json"
        if arm_ckpt.exists():
            per_arm_res[arm_name] = json.loads(arm_ckpt.read_text())
            print(f"  [MC5 SKIP cached arm] {arm_name}", flush=True)
            continue
        at0 = time.perf_counter()
        bam_dir = Path(f"/dev/shm/nargab_mc5_{arm_name}")
        shutil.rmtree(bam_dir, ignore_errors=True)
        # Streaming BAM-1 v2 uses only ~1.9 GB in /dev/shm for all 42 samples -> 1 single pass per arm!
        t_a0 = time.perf_counter()
        align_42_multiplexed_arm(selected, arm_name, bam_dir, threads=10)
        t_aln = time.perf_counter() - t_a0
        arm_map = {}
        with cf.ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(eval_sample_one_arm, t, role, arm_name, ref_fa, bam_dir / f"{t['sample_id']}.bam") for t, role in selected]
            for f in cf.as_completed(futs):
                sid, res = f.result()
                arm_map[sid] = res
        shutil.rmtree(bam_dir, ignore_errors=True)
        arm_ckpt.write_text(json.dumps(arm_map))
        per_arm_res[arm_name] = arm_map
        print(f"  [MC5 DONE arm] {arm_name}: aln={t_aln:.1f}s | total={time.perf_counter()-at0:.1f}s", flush=True)

    recs = []
    for t, role in selected:
        sid = t["sample_id"]
        recs.append({
            "sample_id": sid, "role": role, "group": t["group"], "panel_id": t["panel_id"],
            "core_bp": int(t["core_bp"]), "n_truth_short": len(t["mutations"]),
            "n_truth_mnv": sum(1 for m in t["mutations"] if m["fine_class"] == "MNV"),
            "n_truth_sv": len(t["svs"]), "status": "complete",
            "arms": {arm_name: per_arm_res[arm_name][sid] for arm_name, _ in arm_specs},
        })

    # Aggregate summary by arm & role
    arm_names = ["R0_mm2_full", "R1_mm2_primary", "R0_bwa_full", "R1_bwa_primary", "R2_bwa_alt_aware"]
    agg = {}
    for arm in arm_names:
        agg[arm] = {
            "missed_fusions_rescued_q1": {},
            "missed_fusions_rescued_q0": {},
            "missed_mnvs_rescued_m1": {},
            "missed_mnvs_rescued_m0": {},
            "pos_ctrl_sv_tp_q1": 0, "pos_ctrl_sv_n": 0, "pos_ctrl_sv_fp_q1": 0,
            "pos_ctrl_sv_tp_q0": 0, "pos_ctrl_sv_fp_q0": 0,
            "pos_ctrl_mnv_tp_m1": 0, "pos_ctrl_mnv_n": 0, "pos_ctrl_short_fp_m1": 0,
            "pos_ctrl_mnv_tp_m0": 0, "pos_ctrl_short_fp_m0": 0,
            "neg_ctrl_fb_m1_fp": 0, "neg_ctrl_fb_m0_fp": 0,
            "neg_ctrl_delly_q1_fp": 0, "neg_ctrl_delly_q0_fp": 0,
        }
        for r in recs:
            a = r["arms"][arm]
            role = r["role"]
            if role == "missed_fusion":
                agg[arm]["missed_fusions_rescued_q1"][r["sample_id"]] = a["delly_q1"]["tp_pass"]
                if "R3_delly_q0" in a:
                    agg[arm]["missed_fusions_rescued_q0"][r["sample_id"]] = a["R3_delly_q0"]["tp_pass"]
            elif role == "missed_mnv":
                agg[arm]["missed_mnvs_rescued_m1"][r["sample_id"]] = a["missed_mnv_anatomy"]["fb_m1_called"]
                if "R3_fb_m0_ao5_af4" in a:
                    agg[arm]["missed_mnvs_rescued_m0"][r["sample_id"]] = a["missed_mnv_anatomy"]["fb_m0_called"]
            elif role == "pos_ctrl_sv":
                agg[arm]["pos_ctrl_sv_tp_q1"] += a["delly_q1"]["tp_pass"]
                agg[arm]["pos_ctrl_sv_n"] += a["delly_q1"]["n_truth_sv"]
                agg[arm]["pos_ctrl_sv_fp_q1"] += a["delly_q1"]["fp_pass"]
                if "R3_delly_q0" in a:
                    agg[arm]["pos_ctrl_sv_tp_q0"] += a["R3_delly_q0"]["tp_pass"]
                    agg[arm]["pos_ctrl_sv_fp_q0"] += a["R3_delly_q0"]["fp_pass"]
            elif role == "pos_ctrl_mnv":
                agg[arm]["pos_ctrl_mnv_tp_m1"] += a["fb_m1_ao5_af4"]["mnv_tp"]
                agg[arm]["pos_ctrl_mnv_n"] += a["fb_m1_ao5_af4"]["mnv_n"]
                agg[arm]["pos_ctrl_short_fp_m1"] += a["fb_m1_ao5_af4"]["fp"]
                if "R3_fb_m0_ao5_af4" in a:
                    agg[arm]["pos_ctrl_mnv_tp_m0"] += a["R3_fb_m0_ao5_af4"]["mnv_tp"]
                    agg[arm]["pos_ctrl_short_fp_m0"] += a["R3_fb_m0_ao5_af4"]["fp"]
            elif role.startswith("neg_"):
                agg[arm]["neg_ctrl_fb_m1_fp"] += a["fb_m1_ao5_af4"]["fp"]
                agg[arm]["neg_ctrl_delly_q1_fp"] += a["delly_q1"]["fp_pass"]
                if "R3_fb_m0_ao5_af4" in a:
                    agg[arm]["neg_ctrl_fb_m0_fp"] += a["R3_fb_m0_ao5_af4"]["fp"]
                    agg[arm]["neg_ctrl_delly_q0_fp"] += a["R3_delly_q0"]["fp_pass"]

    out_report = {
        "experiment": "MC5_Reference_and_MAPQ_4Way_Ablation",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_samples": len(recs),
        "aggregate_by_arm": agg,
        "per_sample_records": sorted(recs, key=lambda x: (x["role"], x["sample_id"])),
    }
    out_p = REV2_EVAL / "mc5_ref_mapq_ablation_report.json"
    out_p.write_text(json.dumps(out_report, indent=2))
    print(f"[MC5] COMPLETE in {out_report['elapsed_seconds']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
