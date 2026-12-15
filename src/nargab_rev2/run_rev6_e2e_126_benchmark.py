#!/usr/bin/env python3
"""Simulated-read extension with 14 replicates per scenario.
Compare scheduled and signature-based targets separately. The VCF/BAM comparator
is scripted and has no access to template records or raw FASTQ evidence.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pysam
from scipy.stats import binomtest

pysam.set_verbosity(0)

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab_rev2.paths import build_tool_env, resolve_bin_dir
from src.nargab_rev2.run_mc1_fault_benchmark import blinded_auditor_predict, evaluate_tier
from src.nargab_rev2.run_mc1_realpipeline_benchmark import _mux_align
from src.nargab_rev2.run_rev3_targeted_audits import ablated_auditor_predict, flat_same_evidence_predict, score_predictions
from src.nargab_rev2.run_rev4_final_reconciliation import (
    flat_multilabel_clean_tp_predict,
    flat_multilabel_no_hierarchy_predict,
)
from src.nargab_rev2.wave0_unit_tests import probe_read_core_exact_competitive

REV2_WORK = Path(os.environ.get("GENE_NGS_WORK_DIR", ROOT / "data/nargab_rev2_work"))
REV2_EVAL = Path(os.environ.get("GENE_NGS_OUT_DIR", ROOT / "evaluation/nargab_rev2"))
WORK = REV2_WORK / "mc1_realpipeline_126"
REF_FULL = Path(os.environ.get("GENE_NGS_REF_FULL", ROOT / "data/v3_pilot/ref/hg38.fa"))
REF_PRIM = Path(os.environ.get("GENE_NGS_REF_PRIM", REV2_WORK / "ref/hg38_primary_only.fa"))

BIO_BIN = resolve_bin_dir("GENE_NGS_BIO_BIN", "minimap2")
CALLER_BIN = resolve_bin_dir("GENE_NGS_CALLER_BIN", "lofreq")
ENV_BIO = build_tool_env(BIO_BIN)
ENV_CALLER = build_tool_env(CALLER_BIN, BIO_BIN)
ALT_B = {"A": "G", "C": "T", "G": "A", "T": "C"}


def expert_vcf_bam_triage_predict(obs: dict[str, Any]) -> set[str]:
    """Scripted conventional triage using VCF and BAM features.

    Implements automated BAM+VCF review WITHOUT Layer 2 haplotype injection
    logs and WITHOUT Layer 3a raw FASTQ probing:
      - If exact VCF call passes -> 'no_fault_tp' (cannot see upstream flank-SNP probe failures)
      - Otherwise inspect BAM pileup + primary-vs-full MAPQ + raw VCF + atomized VCF:
        * BAM AO < 2 -> attributes 'physical_stochastic_dropout' (cannot separate L2 injection loss!)
        * Full-ref MAPQ=0 >= 0.50 & primary MAPQ=0 < 0.25 -> 'alt_contig_mapq0'
        * Atomized constituents called on MNV -> 'caller_mnv_splitting'
        * Raw VCF emitted with AO >= 5, AF >= 4% but QUAL < 0.0101 -> 'caller_diploid_qual_collapse'
    """
    if obs["layer4_exact_called"]:
        return {"no_fault_tp"}
    faults: set[str] = set()
    if obs["layer3b_bam_mapq0_frac_full"] >= 0.50:
        if obs["layer3b_bam_mapq0_frac_primary"] < 0.25:
            faults.add("alt_contig_mapq0")
        else:
            faults.add("primary_paralogy_mapq0")
    if obs["layer3b_bam_ao"] < 2:
        faults.add("physical_stochastic_dropout")
    if obs["modality"] == "MNV" and obs["layer4_atomized_constituents_called"]:
        faults.add("caller_mnv_splitting")
    if obs["layer4_raw_vcf_emitted"] and obs["layer4_raw_vcf_ao"] >= 5 and obs["layer4_raw_vcf_af"] >= 0.04 and obs["layer4_raw_vcf_qual"] < 0.0101:
        faults.add("caller_diploid_qual_collapse")
    if not faults:
        faults.add("unknown_insufficient_evidence")
    return faults


def derive_manifested_truth(gt_injected: set[str], obs: dict[str, Any]) -> tuple[set[str], list[str]]:
    """Distinguish experimentally injected faults from physically manifested/observable faults.

    Records any scheduled fault component whose physical signature did not manifest in downstream
    reads/calls (upstream masking or stochastic non-emission).
    """
    masked: list[str] = []
    gt_man = set(gt_injected)

    # Composite MNV splitting + diploid QUAL collapse: MNV splitting manifests ONLY if LoFreq
    # actually emitted the split constituent SNVs (otherwise splitting is non-manifested/unobservable).
    if "caller_mnv_splitting" in gt_man and not obs["layer4_atomized_constituents_called"]:
        if "caller_diploid_qual_collapse" in gt_man and obs["layer4_raw_vcf_emitted"] and obs["layer4_raw_vcf_qual"] < 0.0101:
            gt_man.discard("caller_mnv_splitting")
            masked.append("caller_mnv_splitting_unemitted_under_low_vaf")

    # Composite stochastic dropout + ALT-contig MAPQ0: if stochastic sampling happened to draw >=2
    # alt reads in raw FASTQ (low input fraction does not guarantee dropout),
    # dropout did NOT physically manifest!
    if "physical_stochastic_dropout" in gt_man and obs["layer3a_fuzzy_alt_reads"] >= 2:
        gt_man.discard("physical_stochastic_dropout")
        masked.append("physical_stochastic_dropout_not_realized_fastq_ge2")
        if not gt_man:
            gt_man.add("no_fault_tp" if obs["layer4_exact_called"] else "unknown_insufficient_evidence")

    return gt_man, masked


def paired_mcnemar_and_boot(
    preds_a: dict[str, set[str]],
    preds_b: dict[str, set[str]],
    gt_sets: dict[str, set[str]],
    n_boot: int = 10000,
    seed: int = 20261215,
) -> dict[str, Any]:
    eids = sorted(gt_sets.keys())
    ca = np.array([1 if preds_a[e] == gt_sets[e] else 0 for e in eids], dtype=int)
    cb = np.array([1 if preds_b[e] == gt_sets[e] else 0 for e in eids], dtype=int)
    n = len(eids)
    # Discordant pairs: b = A right & B wrong; c = A wrong & B right
    b = int(np.sum((ca == 1) & (cb == 0)))
    c = int(np.sum((ca == 0) & (cb == 1)))
    p_mcnemar = float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue) if (b + c) > 0 else 1.0
    diff = float(np.mean(ca) - np.mean(cb))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.mean(ca[idx] - cb[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "n": n,
        "acc_a": round(float(np.mean(ca)), 4),
        "acc_b": round(float(np.mean(cb)), 4),
        "diff_pp": round(diff * 100.0, 2),
        "diff_ci95_pp": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
        "discordant_a_only": b,
        "discordant_b_only": c,
        "mcnemar_exact_two_sided_p": p_mcnemar,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def main() -> None:
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    fa = pysam.FastaFile(str(REF_FULL))

    # Eight panel windows + 2 real GRCh38 ALT-contig exons
    uniq_loci = [
        ("chr17", 7674000, 7676000, 7675088),     # TP53
        ("chr12", 25244300, 25246300, 25245350),   # KRAS
        ("chr7", 140752300, 140754300, 140753336), # BRAF
        ("chr3", 179217300, 179219300, 179218303), # PIK3CA
        ("chr7", 55190800, 55192800, 55191822),    # EGFR
        ("chr5", 112838500, 112840500, 112839514), # APC
        ("chr10", 87932200, 87934200, 87933147),   # PTEN
        ("chr17", 39722900, 39724900, 39723967),   # ERBB2
    ]
    alt_loci = [
        ("chr6", 32197500, 32199500, 32198467),    # NOTCH4 (chr6 ALT contigs)
        ("chr1", 243694600, 243696600, 243695665), # AKT3 (chr1 ALT contig)
    ]

    def get_snv(ch: str, pos: int) -> tuple[str, str]:
        b = fa.fetch(ch, pos - 1, pos).upper()
        return b, ALT_B[b]

    def get_mnv(ch: str, pos: int) -> tuple[str, str]:
        b1 = fa.fetch(ch, pos - 1, pos).upper()
        b2 = fa.fetch(ch, pos, pos + 1).upper()
        return b1 + b2, ALT_B[b1] + ALT_B[b2]

    # 14 replicates x 9 scheduled scenarios = 126 events
    # Offset positions slightly across replicates so loci are distinct even on shared genes
    specs = []
    idx = 0
    for rep in range(14):
        ch, ws, we, p0 = uniq_loci[rep % len(uniq_loci)]
        shift = (rep // len(uniq_loci)) * 60
        p = p0 + shift
        r1, a1 = get_snv(ch, p)
        rm, am = get_mnv(ch, p + 30)
        ach, aws, awe, ap0 = alt_loci[rep % len(alt_loci)]
        ashift = (rep // len(alt_loci)) * 18
        ap = ap0 + ashift
        ar, aa = get_snv(ach, ap)

        seed_base = 2000 + rep * 100
        idx += 1; specs.append((f"E2E_{idx:03d}", {"no_fault_tp"}, ch, ws, we, p, r1, a1, 0.30, 120, seed_base + 1, True, False))
        idx += 1; specs.append((f"E2E_{idx:03d}", {"template_injection_failure"}, ch, ws, we, p, r1, a1, 0.30, 120, seed_base + 2, False, False))
        idx += 1; specs.append((f"E2E_{idx:03d}", {"fastq_probe_failure_flank_err"}, ch, ws, we, p, r1, a1, 0.30, 120, seed_base + 3, True, True))
        idx += 1; specs.append((f"E2E_{idx:03d}", {"physical_stochastic_dropout"}, ch, ws, we, p, r1, a1, 0.004, 120, seed_base + 4, True, False))
        idx += 1; specs.append((f"E2E_{idx:03d}", {"alt_contig_mapq0"}, ach, aws, awe, ap, ar, aa, 0.30, 120, seed_base + 5, True, False))
        idx += 1; specs.append((f"E2E_{idx:03d}", {"caller_mnv_splitting"}, ch, ws, we, p + 30, rm, am, 0.30, 120, seed_base + 6, True, False))
        idx += 1; specs.append((f"E2E_{idx:03d}", {"caller_diploid_qual_collapse"}, ch, ws, we, p, r1, a1, 0.08, 180, seed_base + 7, True, False))
        idx += 1; specs.append((f"E2E_{idx:03d}", {"caller_mnv_splitting", "caller_diploid_qual_collapse"}, ch, ws, we, p + 30, rm, am, 0.08, 180, seed_base + 8, True, False))
        idx += 1; specs.append((f"E2E_{idx:03d}", {"physical_stochastic_dropout", "alt_contig_mapq0"}, ach, aws, awe, ap, ar, aa, 0.004, 120, seed_base + 9, True, False))

    mux_r1, mux_r2 = WORK / "mux_R1.fq", WORK / "mux_R2.fq"
    eids = [s[0] for s in specs]
    bams_ready = (
        mux_r1.exists() and mux_r2.exists()
        and all((WORK / "bams_full" / f"{eid}.bam").exists() for eid in eids)
        and all((WORK / "bams_prim" / f"{eid}.bam").exists() for eid in eids)
    )
    probe_stats: dict[str, tuple[int, int]] = {}
    if bams_ready:
        print("[Rev6 E2E-126] Reusing existing 126 FASTQs + 2-pass BAMs; computing exact/fuzzy probes from mux FASTQs...", flush=True)
        flank_map: dict[str, tuple[str, str, str, str]] = {}
        for eid, gt, ch, ws, we, pos1, r_a, a_a, vaf, dep, sd, inj, fsnp in specs:
            wt_seq = fa.fetch(ch, ws, we).upper()
            rel = (pos1 - 1) - ws
            lf, rf = wt_seq[rel - 12:rel], wt_seq[rel + len(r_a):rel + len(r_a) + 12]
            flank_map[eid] = (lf, r_a, a_a, rf)
            probe_stats[eid] = (0, 0)
        fa.close()
        counts = {eid: [0, 0] for eid in eids}
        for fq_p in (mux_r1, mux_r2):
            with fq_p.open() as fh:
                while True:
                    h = fh.readline()
                    if not h:
                        break
                    seq = fh.readline().strip()
                    fh.readline()
                    fh.readline()
                    eid = h[1:].split("::", 1)[0]
                    lf, r_a, a_a, rf = flank_map[eid]
                    if probe_read_core_exact_competitive(seq, lf, r_a, a_a, rf, max_flank_mm=0) == "ALT":
                        counts[eid][0] += 1
                        counts[eid][1] += 1
                    elif probe_read_core_exact_competitive(seq, lf, r_a, a_a, rf, max_flank_mm=2) == "ALT":
                        counts[eid][1] += 1
        probe_stats = {eid: (c[0], c[1]) for eid, c in counts.items()}
        print(f"[Rev6 E2E-126] Probes recomputed in {time.perf_counter()-t0:.1f}s; calling LoFreq + FreeBayes...", flush=True)
    else:
        with mux_r1.open("w") as fm1, mux_r2.open("w") as fm2:
            for eid, gt, ch, ws, we, pos1, r_a, a_a, vaf, dep, sd, inj, fsnp in specs:
                wt_seq = fa.fetch(ch, ws, we).upper()
                rel = (pos1 - 1) - ws
                mut_list = list(wt_seq)
                if inj:
                    mut_list[rel:rel + len(r_a)] = list(a_a)
                if fsnp and mut_list[rel - 4] in ALT_B:
                    mut_list[rel - 4] = ALT_B[mut_list[rel - 4]]
                lf, rf = wt_seq[rel - 12:rel], wt_seq[rel + len(r_a):rel + len(r_a) + 12]

                ed = WORK / f"fq_{eid}"
                ed.mkdir(exist_ok=True)
                (ed / "wt.fa").write_text(f">{ch}\n{wt_seq}\n")
                (ed / "mt.fa").write_text(f">{ch}\n{''.join(mut_list)}\n")
                n_tot = int(round(dep * len(wt_seq) / 300.0))
                n_mut = int(round(n_tot * vaf)) if inj else 0
                n_wt = max(1, n_tot - n_mut)
                subprocess.run([str(BIO_BIN / "wgsim"), "-e", "0.0015", "-d", "270", "-s", "30", "-N", str(n_wt), "-1", "150", "-2", "150", "-r", "0", "-R", "0", "-S", str(sd), str(ed / "wt.fa"), str(ed / "w1.fq"), str(ed / "w2.fq")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_BIO)
                fq1_list, fq2_list = [ed / "w1.fq"], [ed / "w2.fq"]
                if n_mut > 0:
                    subprocess.run([str(BIO_BIN / "wgsim"), "-e", "0.0015", "-d", "270", "-s", "30", "-N", str(n_mut), "-1", "150", "-2", "150", "-r", "0", "-R", "0", "-S", str(sd + 5000), str(ed / "mt.fa"), str(ed / "m1.fq"), str(ed / "m2.fq")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_BIO)
                    fq1_list.append(ed / "m1.fq")
                    fq2_list.append(ed / "m2.fq")

                ex_alt = fz_alt = 0
                ridx = 0
                for p1, p2 in zip(fq1_list, fq2_list):
                    with p1.open() as f1, p2.open() as f2:
                        while True:
                            h1 = f1.readline()
                            if not h1:
                                break
                            s1, pl1, q1 = f1.readline().strip(), f1.readline(), f1.readline()
                            h2, s2, pl2, q2 = f2.readline(), f2.readline().strip(), f2.readline(), f2.readline()
                            ridx += 1
                            fm1.write(f"@{eid}::r{ridx}/1\n{s1}\n+\n{q1}")
                            fm2.write(f"@{eid}::r{ridx}/2\n{s2}\n+\n{q2}")
                            for seq in (s1, s2):
                                if probe_read_core_exact_competitive(seq, lf, r_a, a_a, rf, max_flank_mm=0) == "ALT":
                                    ex_alt += 1
                                    fz_alt += 1
                                elif probe_read_core_exact_competitive(seq, lf, r_a, a_a, rf, max_flank_mm=2) == "ALT":
                                    fz_alt += 1
                probe_stats[eid] = (ex_alt, fz_alt)
                shutil.rmtree(ed, ignore_errors=True)
        fa.close()

        print(f"[Rev6 E2E-126] Generated {len(specs)} FASTQs in {time.perf_counter()-t0:.1f}s; running 2-pass minimap2...", flush=True)
        _mux_align(REF_FULL, mux_r1, mux_r2, WORK / "bams_full", eids, threads=8)
        _mux_align(REF_PRIM, mux_r1, mux_r2, WORK / "bams_prim", eids, threads=8)
        print(f"[Rev6 E2E-126] 2-pass alignment done in {time.perf_counter()-t0:.1f}s; calling LoFreq + FreeBayes...", flush=True)

    def _eval_one(sp):
        eid, gt, ch, ws, we, pos1, r_a, a_a, vaf, dep, sd, inj, fsnp = sp
        bf_p = WORK / f"bams_full/{eid}.bam"
        bp_p = WORK / f"bams_prim/{eid}.bam"

        def bstats(bp: Path):
            p0, end0 = pos1 - 1, pos1 - 1 + len(r_a)
            dp = ao = mq0 = cis = 0
            mqs = []
            moffs = [k for k in range(len(r_a)) if r_a[k] != a_a[k]]
            with pysam.AlignmentFile(str(bp), "rb") as bf:
                for r in bf.fetch(ch, max(0, p0 - 2), end0 + 2):
                    if r.is_unmapped or r.is_secondary or r.is_supplementary:
                        continue
                    if r.reference_start <= p0 and r.reference_end >= end0:
                        mqs.append(r.mapping_quality)
                        if r.mapping_quality == 0:
                            mq0 += 1
                        r2q = {rp: qp for qp, rp in r.get_aligned_pairs(matches_only=False) if rp is not None and p0 <= rp < end0}
                        if all(p0 + k in r2q and r2q[p0 + k] is not None for k in moffs):
                            dp += 1
                            if all(r.query_sequence[r2q[p0 + k]].upper() == a_a[k] for k in moffs):
                                ao += 1
                                if len(r_a) > 1:
                                    cis += 1
            return dp, ao, round(mq0 / max(1, len(mqs)), 4), cis

        dp_f, ao_f, mq0_f, cis_f = bstats(bf_p)
        _, _, mq0_p, _ = bstats(bp_p)

        cd = WORK / f"call_{eid}"
        cd.mkdir(exist_ok=True)
        bed_p = cd / "w.bed"
        bed_p.write_text(f"{ch}\t{ws + 100}\t{we - 100}\n")
        fb_vcf = cd / "fb.vcf"
        subprocess.run([str(BIO_BIN / "freebayes"), "-f", str(REF_FULL), "-t", str(bed_p), "--pooled-continuous", "--use-best-n-alleles", "4", "--max-complex-gap", "4", "-F", "0.01", "-C", "2", "-q", "20", "-m", "1", str(bf_p)], stdout=fb_vcf.open("w"), stderr=subprocess.DEVNULL, check=True, env=ENV_BIO)
        iq_bam, lf_vcf = cd / "iq.bam", cd / "lf.vcf"
        subprocess.run([str(CALLER_BIN / "lofreq"), "indelqual", "--uniform", "35", "-o", str(iq_bam), str(bf_p)], check=True, stderr=subprocess.DEVNULL, env=ENV_CALLER)
        subprocess.run([str(BIO_BIN / "samtools"), "index", str(iq_bam)], check=True, env=ENV_BIO)
        subprocess.run([str(CALLER_BIN / "lofreq"), "call", "-B", "-f", str(REF_FULL), "-l", str(bed_p), "--call-indels", "-o", str(lf_vcf), str(iq_bam)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV_CALLER)

        fb_em = False; fb_ao = 0; fb_af = 0.0; fb_q = 0.0
        for ln in fb_vcf.read_text().splitlines():
            if ln and not ln.startswith("#"):
                c = ln.split("\t")
                if int(c[1]) == pos1 and c[3].upper() == r_a and a_a in c[4].upper().split(","):
                    info = dict(kv.split("=", 1) for kv in c[7].split(";") if "=" in kv)
                    ia = c[4].upper().split(",").index(a_a)
                    fb_em = True
                    fb_ao = int(info.get("AO", "0").split(",")[ia])
                    fb_af = round(fb_ao / max(1, int(info.get("DP", 1))), 4)
                    fb_q = float(c[5])

        lf_ex = False; lf_chits = 0
        moffs = [k for k in range(len(r_a)) if r_a[k] != a_a[k]]
        if lf_vcf.exists():
            for ln in lf_vcf.read_text().splitlines():
                if ln and not ln.startswith("#"):
                    c = ln.split("\t")
                    info = dict(kv.split("=", 1) for kv in c[7].split(";") if "=" in kv)
                    if float(c[5]) >= 20.0 and float(info.get("AF", 0.0)) >= 0.04:
                        if int(c[1]) == pos1 and c[3].upper() == r_a and c[4].upper() == a_a:
                            lf_ex = True
                        for k in moffs:
                            if int(c[1]) == pos1 + k and c[3].upper() == r_a[k] and c[4].upper() == a_a[k]:
                                lf_chits += 1
        shutil.rmtree(cd, ignore_errors=True)
        is_mnv = len(r_a) > 1
        ex_alt, fz_alt = probe_stats[eid]
        return {
            "event_id": eid, "modality": "MNV" if is_mnv else "SNV", "is_truth_present": True,
            "expected_vaf": vaf, "layer2_template_injected": bool(inj),
            "layer3a_exact_alt_reads": ex_alt, "layer3a_fuzzy_alt_reads": fz_alt, "layer3a_total_depth": dep,
            "layer3b_bam_dp": dp_f, "layer3b_bam_ao": ao_f,
            "layer3b_bam_mapq0_frac_full": mq0_f, "layer3b_bam_mapq0_frac_primary": mq0_p,
            "layer3b_bam_cis_reads": cis_f, "layer3b_bam_cna_log2_b0": 0.0, "layer3b_bam_cna_log2_b1": 0.0,
            "layer3b_is_chrX_or_par1": False,
            "layer4_exact_called": (lf_ex if is_mnv else (fb_em and fb_q >= 0.0101 and fb_af >= 0.04)),
            "layer4_atomized_constituents_called": bool(is_mnv and lf_chits == len(moffs)),
            "layer4_raw_vcf_emitted": fb_em, "layer4_raw_vcf_ao": fb_ao, "layer4_raw_vcf_af": fb_af, "layer4_raw_vcf_qual": fb_q,
            "layer4_called_fp_on_negctrl": False, "layer4_cna_called_homdel_or_amp": False,
        }

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        artifacts = list(ex.map(_eval_one, specs))

    gt_injected = {s[0]: s[1] for s in specs}
    gt_manifested: dict[str, set[str]] = {}
    masked_log: dict[str, list[str]] = {}
    for obs in artifacts:
        eid = obs["event_id"]
        gm, mlist = derive_manifested_truth(gt_injected[eid], obs)
        gt_manifested[eid] = gm
        if mlist:
            masked_log[eid] = mlist

    # Archive per-event artifacts & dual truth labels
    art_dir = REV2_EVAL / "mc1_realpipeline_126_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "mc1_realpipeline_opaque_artifacts_126.json").write_text(json.dumps(artifacts, indent=2))
    (art_dir / "mc1_realpipeline_gt_injected_126.json").write_text(json.dumps({k: sorted(v) for k, v in gt_injected.items()}, indent=2))
    (art_dir / "mc1_realpipeline_gt_manifested_126.json").write_text(json.dumps({k: sorted(v) for k, v in gt_manifested.items()}, indent=2))

    arm_fns = {
        "T1_VCF_Only": lambda o: blinded_auditor_predict(o, "T1_VCF_Only"),
        "T2_VCF_BAM": lambda o: blinded_auditor_predict(o, "T2_VCF_BAM"),
        "T3_VCF_FASTQ": lambda o: blinded_auditor_predict(o, "T3_VCF_FASTQ"),
        "Expert_VCF_BAM_Triage": expert_vcf_bam_triage_predict,
        "Flat_SingleLabel_SameEvidence": flat_same_evidence_predict,
        "Flat_MultiLabel_NoHierarchy": flat_multilabel_no_hierarchy_predict,
        "Flat_MultiLabel_CleanTP_NoL2L3Gating": flat_multilabel_clean_tp_predict,
        "T4_minus_L2_RealDataPartialMode": lambda o: ablated_auditor_predict(o, "L2"),
        "T4_minus_L3a": lambda o: ablated_auditor_predict(o, "L3a"),
        "T4_minus_L3b": lambda o: ablated_auditor_predict(o, "L3b"),
        "T4_Full_5Layer": lambda o: blinded_auditor_predict(o, "T4_Full_5Layer"),
    }

    preds_by_arm = {name: {o["event_id"]: fn(o) for o in artifacts} for name, fn in arm_fns.items()}

    def eval_all(gt_map: dict[str, set[str]]) -> dict[str, Any]:
        scores = {name: score_predictions(artifacts, gt_map, fn) for name, fn in arm_fns.items()}
        contrasts_list = [
            ("T4_vs_FlatMultiCleanTP", "T4_Full_5Layer", "Flat_MultiLabel_CleanTP_NoL2L3Gating"),
            ("T4_vs_FlatMultiNoHier", "T4_Full_5Layer", "Flat_MultiLabel_NoHierarchy"),
            ("T4_vs_ExpertTriage", "T4_Full_5Layer", "Expert_VCF_BAM_Triage"),
            ("T4_vs_T2_VCF_BAM", "T4_Full_5Layer", "T2_VCF_BAM"),
            ("T4_vs_FlatSingle", "T4_Full_5Layer", "Flat_SingleLabel_SameEvidence"),
            ("T4_vs_T1_VCF_Only", "T4_Full_5Layer", "T1_VCF_Only"),
            ("T4_vs_minusL2", "T4_Full_5Layer", "T4_minus_L2_RealDataPartialMode"),
        ]
        c_res = {}
        raw_ps = []
        for cname, a, b in contrasts_list:
            r = paired_mcnemar_and_boot(preds_by_arm[a], preds_by_arm[b], gt_map)
            c_res[cname] = r
            raw_ps.append(r["mcnemar_exact_two_sided_p"])
        holm_ps = holm_adjust(raw_ps)
        for (cname, _, _), hp in zip(contrasts_list, holm_ps):
            c_res[cname]["mcnemar_holm_p"] = hp
        return {"arms": scores, "paired_contrasts": c_res}

    out = {
        "n_events": len(artifacts),
        "n_replicates_per_class": 14,
        "n_classes": 9,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "upstream_masked_or_nonmanifested_count": len(masked_log),
        "upstream_masked_events": masked_log,
        "against_injected_truth": eval_all(gt_injected),
        "against_manifested_truth": eval_all(gt_manifested),
    }
    out_p = REV2_EVAL / "rev6_e2e_126_report.json"
    out_p.write_text(json.dumps(out, indent=2))
    shutil.rmtree(WORK, ignore_errors=True)

    print(f"\n=== Rev6 E2E-126 Complete ({out['elapsed_seconds']}s; masked/non-manifested={len(masked_log)}) ===")
    for label, sec in [("INJECTED TRUTH", out["against_injected_truth"]), ("MANIFESTED TRUTH", out["against_manifested_truth"])]:
        print(f"\n--- {label} ---")
        for name, r in sec["arms"].items():
            print(f"  {name:38s} | Acc={r['exact_set_accuracy']*100:5.1f}% | SetF1={r['macro_f1']:.3f} | Misatt={r['misattribution_rate']*100:4.1f}% | Unatt={r['unattributable_unknown_rate']*100:4.1f}%")
        print("  Paired McNemar Contrasts:")
        for cname, cr in sec["paired_contrasts"].items():
            print(f"    {cname:26s} | diff={cr['diff_pp']:+6.2f} pp {cr['diff_ci95_pp']} | disc=({cr['discordant_a_only']},{cr['discordant_b_only']}) | P={cr['mcnemar_exact_two_sided_p']:.6f} | P_Holm={cr['mcnemar_holm_p']:.6f}")


if __name__ == "__main__":
    main()
