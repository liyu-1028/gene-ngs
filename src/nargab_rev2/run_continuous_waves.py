#!/usr/bin/env python3
"""Master Continuous Orchestrator for Wave 1B -> Wave 1C/1D Analyzers -> Wave 2B (MC2) ->
Wave 2C (MC10) -> Wave 3A (MC7-A + MC7-B) -> Wave 3B (MC8 + Post-Run SHA-256 Audit).

Designed to run cleanly alongside already-running:
  - Wave 1C+1D 608-sample single-pass (waits for 608/608 ckpts in ckpt_mc4_cnv7 & ckpt_mc6_mm2_lofreq)
  - bwa index hg38_primary_only.fa (waits for .sa before launching MC5)
  - Background MC7-A SEQC2 regional slicer (waits cleanly before running MC7-A + MC7-B1)

Strictly enforces:
  - Zero silent skipping of failures (every stage asserts rc == 0 and required JSON outputs)
  - Monitors data/nargab_rev2_work disk usage (< 40 GB hard cap) between every stage
  - Full resumability via per-stage output JSON detection
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
PY = os.environ.get("GENE_NGS_PYTHON", sys.executable)
REV2_WORK = ROOT / "data/nargab_rev2_work"
REV2_EVAL = ROOT / "evaluation/nargab_rev2"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_disk_cap() -> float:
    out = subprocess.check_output(["du", "-sb", str(REV2_WORK)]).decode().split()[0]
    gb = int(out) / 1e9
    log(f"Disk audit: data/nargab_rev2_work = {gb:.2f} GB (hard cap 40.0 GB)")
    if gb > 40.0:
        raise RuntimeError(f"HARD DISK CAP EXCEEDED: {gb:.2f} GB > 40.0 GB")
    return gb


def run_stage(name: str, script: str, expected_json: Path) -> None:
    if expected_json.exists() and expected_json.stat().st_size > 200:
        log(f"[SKIP complete] {name} -> {expected_json.name} already exists")
        return
    check_disk_cap()
    t0 = time.perf_counter()
    log(f"[START] {name} ({script})")
    p = subprocess.run([PY, str(ROOT / script)], check=False)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"[FAILED] {name} exited rc={p.returncode} after {dt:.1f}s")
    if not expected_json.exists():
        raise RuntimeError(f"[FAILED] {name} did not produce {expected_json}")
    log(f"[DONE] {name} in {dt:.1f}s -> {expected_json.name}")
    check_disk_cap()


def wait_for_wave1cd_608() -> None:
    while True:
        n4 = len(list((REV2_WORK / "ckpt_mc4_cnv7").glob("*.json"))) if (REV2_WORK / "ckpt_mc4_cnv7").exists() else 0
        n6 = len(list((REV2_WORK / "ckpt_mc6_mm2_lofreq").glob("*.json"))) if (REV2_WORK / "ckpt_mc6_mm2_lofreq").exists() else 0
        n9 = len(list((REV2_WORK / "ckpt_mc9_bam600").glob("*.json"))) if (REV2_WORK / "ckpt_mc9_bam600").exists() else 0
        if n4 >= 608 and n6 >= 608 and n9 >= 600:
            log(f"Wave 1C+1D 608 single-pass COMPLETE (MC4={n4}, MC6_LF={n6}, MC9_BAM={n9})")
            return
        log(f"Waiting for Wave 1C+1D 608 single-pass: MC4={n4}/608, MC6_LF={n6}/608, MC9_BAM={n9}/600...")
        time.sleep(60)


def wait_for_bwa_primary_index() -> None:
    sa = REV2_WORK / "bwa_index_primary/hg38_primary_only.fa.sa"
    while not sa.exists():
        log("Waiting 60s for bwa index hg38_primary_only.fa (.sa)...")
        time.sleep(60)
    # Give bwa index 10s to flush/close .sa cleanly
    time.sleep(10)
    log("bwa index hg38_primary_only.fa ready!")


def wait_for_mc7_slicer(max_wait_sec: int = 18000) -> None:
    t0 = time.time()
    sum_p = REV2_WORK / "mc7_external/slices/all_slices_summary.json"
    while True:
        # Check if slicer finished all 15 slices OR is no longer running
        n_done = len(list((REV2_WORK / "mc7_external/slices").glob("*.slice.bam"))) if (REV2_WORK / "mc7_external/slices").exists() else 0
        if sum_p.exists():
            try:
                arr = json.loads(sum_p.read_text())
                if len(arr) >= 15:
                    log(f"MC7 slicer summary reached {len(arr)} entries ({n_done} BAM slices on disk).")
                    return
            except Exception:
                pass
        # Check if run_mc7_slicer_async.py is still alive
        ps = subprocess.run(["pgrep", "-f", "run_mc7_slicer_async.py"], capture_output=True, text=True)
        if ps.returncode != 0:
            log(f"MC7 slicer process exited; proceeding with {n_done} local SEQC2 slices.")
            return
        if time.time() - t0 > max_wait_sec:
            log(f"MC7 slicer hit max wait ({max_wait_sec}s); proceeding with {n_done} local SEQC2 slices.")
            return
        log(f"Waiting for background MC7 SEQC2 slicer: {n_done}/15 BAM slices ready...")
        time.sleep(120)


def main() -> None:
    log("=== CONTINUOUS MASTER ORCHESTRATOR STARTED ===")
    # 1. Wait for Wave 1C+1D 608 single-pass, then run MC4 addons & MC6+MC9 analyzers
    wait_for_wave1cd_608()
    run_stage("MC4 7-Arm + 10 Indep PoN + 20 Sex-Ploidy", "src/nargab_rev2/run_mc4_addons_and_analyze.py", REV2_EVAL / "mc4_cnvkit_7arm_report.json")
    run_stage("MC6 Unified 3-Tier & MC9 100% BAM/Fuzzy/94-FN", "src/nargab_rev2/run_mc6_mc9_analyze.py", REV2_EVAL / "mc9_full_5layer_audit_report.json")

    # 2. Wave 1B: MC5 4-Way Reference & MAPQ=0 Ablation (once bwa primary index ready)
    wait_for_bwa_primary_index()
    run_stage("MC5 4-Way Reference & MAPQ=0 Ablation", "src/nargab_rev2/run_mc5_ref_mapq_ablation.py", REV2_EVAL / "mc5_ref_mapq_ablation_report.json")

    # 3. Wave 2B: MC2 200-Sample Leakage-Free Confirmatory Cohort
    run_stage("MC2 200-Sample Confirmatory Cohort", "src/nargab_rev2/run_mc2_confirmatory_200.py", REV2_EVAL / "mc2_confirmatory_200_report.json")

    # 4. Wave 2C: MC10 400-Sample 10-Block Equal-Budget 4-Way Generator Comparison
    run_stage("MC10 400-Sample 4-Way Generator Comparison", "src/nargab_rev2/run_mc10_fourway_400.py", REV2_EVAL / "mc10_fourway_400_report.json")

    # 5. Wave 3A: MC7 External Real SEQC2 + Downsample-Only Spike-in + 12 wgsim
    wait_for_mc7_slicer()
    run_stage("MC7 External SEQC2 + Real-BG Spike-in + wgsim12", "src/nargab_rev2/run_mc7_external_eval.py", REV2_EVAL / "mc7/mc7_external_report.json")

    # 6. Wave 3B: MC8 Full Cluster-Paired Statistical Inference + Post-Run SHA-256 Audit
    run_stage("MC8 Statistical Inference & SHA-256 Integrity", "src/nargab_rev2/run_mc8_stats_and_final_audit.py", REV2_EVAL / "mc8_statistical_inference_report.json")

    log("=== ALL WAVES 1 -> 2 -> 3 COMPLETE 100%! ===")


if __name__ == "__main__":
    main()
