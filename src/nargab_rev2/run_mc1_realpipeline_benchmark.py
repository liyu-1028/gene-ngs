#!/usr/bin/env python3
"""MC1 End-to-End Real-Pipeline Diagnostic Benchmark (Multiplexed 2-Pass minimap2 -> ~60s total!).

Physically generates 54 real PE150 FASTQs (wgsim 1.24 across real GRCh38 unique exons TP53/KRAS/BRAF/PIK3CA
and real GRCh38 ALT-contig exons NOTCH4/AKT3), aligns ALL 54 in TWO multiplexed minimap2 passes
(once on hg38.fa [455 contigs, 261 _alt], once on hg38_primary_only.fa [194 contigs, 0 _alt]),
calls variants with real LoFreq 2.1.5 & real FreeBayes v1.3.10, runs real exact & core-exact
flank-mismatch (<=2) competitive FASTQ probes, and evaluates the strictly isolated blinded
4-tier auditor (`blinded_auditor_predict`).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pysam

pysam.set_verbosity(0)

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab_rev2.paths import build_tool_env, resolve_bin_dir
from src.nargab_rev2.run_mc1_fault_benchmark import evaluate_tier
from src.nargab_rev2.wave0_unit_tests import probe_read_core_exact_competitive

REV2_WORK = Path(os.environ.get("GENE_NGS_WORK_DIR", ROOT / "data/nargab_rev2_work"))
REV2_EVAL = Path(os.environ.get("GENE_NGS_OUT_DIR", ROOT / "evaluation/nargab_rev2"))
WORK = REV2_WORK / "mc1_realpipeline"
REF_FULL = Path(os.environ.get("GENE_NGS_REF_FULL", ROOT / "data/v3_pilot/ref/hg38.fa"))
REF_PRIM = Path(os.environ.get("GENE_NGS_REF_PRIM", REV2_WORK / "ref/hg38_primary_only.fa"))

BIO_BIN = resolve_bin_dir("GENE_NGS_BIO_BIN", "minimap2")
CALLER_BIN = resolve_bin_dir("GENE_NGS_CALLER_BIN", "lofreq")
ENV_BIO = build_tool_env(BIO_BIN)
ENV_CALLER = build_tool_env(CALLER_BIN, BIO_BIN)
ALT_B = {"A": "G", "C": "T", "G": "A", "T": "C"}


def _mux_align(ref_fa: Path, mux_r1: Path, mux_r2: Path, out_dir: Path, eids: list[str], threads: int = 6) -> None:
    """Single-pass minimap2 alignment of multiplexed FASTQs, splitting by read-name prefix `EID::`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(
        [str(BIO_BIN / "minimap2"), "-ax", "sr", "-Y", "-t", str(threads), str(ref_fa), str(mux_r1), str(mux_r2)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=ENV_BIO,
    )
    writers: dict[str, pysam.AlignmentFile] = {}
    with pysam.AlignmentFile(p.stdout, "r") as sin:
        hdr = sin.header.to_dict()
        for eid in eids:
            h_e = {**hdr, "RG": [{"ID": eid, "SM": eid, "PL": "ILLUMINA"}]}
            writers[eid] = pysam.AlignmentFile(str(out_dir / f"{eid}.unsorted.bam"), "wb", header=h_e)
        for rec in sin:
            q = rec.query_name
            if "::" in q:
                eid = q.split("::", 1)[0]
                if eid in writers:
                    rec.set_tag("RG", eid)
                    writers[eid].write(rec)
    p.wait()
    for w in writers.values():
        w.close()

    def _sort_idx(eid: str) -> None:
        u = out_dir / f"{eid}.unsorted.bam"
        s = out_dir / f"{eid}.bam"
        subprocess.run([str(BIO_BIN / "samtools"), "sort", "-o", str(s), str(u)], check=True, env=ENV_BIO)
        subprocess.run([str(BIO_BIN / "samtools"), "index", str(s)], check=True, env=ENV_BIO)
        u.unlink(missing_ok=True)

    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        for f in [ex.submit(_sort_idx, eid) for eid in eids]:
            f.result()


def main() -> None:
    t0 = time.perf_counter()
    if WORK.exists():
        shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True, exist_ok=True)
    fa = pysam.FastaFile(str(REF_FULL))

    uniq_loci = [
        ("chr17", 7674000, 7676000, 7675088),
        ("chr12", 25244300, 25246300, 25245350),
        ("chr7", 140752300, 140754300, 140753336),
        ("chr3", 179217300, 179219300, 179218303),
    ]
    alt_loci = [
        ("chr6", 32197500, 32199500, 32198467),
        ("chr1", 243694600, 243696600, 243695665),
    ]
    get_snv = lambda ch, pos: (fa.fetch(ch, pos - 1, pos).upper(), ALT_B[fa.fetch(ch, pos - 1, pos).upper()])
    get_mnv = lambda ch, pos: (fa.fetch(ch, pos - 1, pos + 1).upper(), ALT_B[fa.fetch(ch, pos - 1, pos).upper()] + ALT_B[fa.fetch(ch, pos, pos + 1).upper()])

    specs = []
    idx = 0
    for rep in range(6):
        ch, ws, we, p = uniq_loci[rep % len(uniq_loci)]
        r1, a1 = get_snv(ch, p)
        rm, am = get_mnv(ch, p + 30)
        ach, aws, awe, ap = alt_loci[rep % len(alt_loci)]
        ar, aa = get_snv(ach, ap)
        idx += 1; specs.append((f"RP_{idx:03d}", {"no_fault_tp"}, ch, ws, we, p, r1, a1, 0.30, 120, 100 + idx, True, False))
        idx += 1; specs.append((f"RP_{idx:03d}", {"template_injection_failure"}, ch, ws, we, p, r1, a1, 0.30, 120, 100 + idx, False, False))
        idx += 1; specs.append((f"RP_{idx:03d}", {"fastq_probe_failure_flank_err"}, ch, ws, we, p, r1, a1, 0.30, 120, 100 + idx, True, True))
        idx += 1; specs.append((f"RP_{idx:03d}", {"physical_stochastic_dropout"}, ch, ws, we, p, r1, a1, 0.006, 120, 100 + idx, True, False))
        idx += 1; specs.append((f"RP_{idx:03d}", {"alt_contig_mapq0"}, ach, aws, awe, ap, ar, aa, 0.30, 120, 100 + idx, True, False))
        idx += 1; specs.append((f"RP_{idx:03d}", {"caller_mnv_splitting"}, ch, ws, we, p + 30, rm, am, 0.30, 120, 100 + idx, True, False))
        idx += 1; specs.append((f"RP_{idx:03d}", {"caller_diploid_qual_collapse"}, ch, ws, we, p, r1, a1, 0.08, 180, 100 + idx, True, False))
        idx += 1; specs.append((f"RP_{idx:03d}", {"caller_mnv_splitting", "caller_diploid_qual_collapse"}, ch, ws, we, p + 30, rm, am, 0.08, 180, 100 + idx, True, False))
        idx += 1; specs.append((f"RP_{idx:03d}", {"physical_stochastic_dropout", "alt_contig_mapq0"}, ach, aws, awe, ap, ar, aa, 0.006, 120, 100 + idx, True, False))

    # Step 1: Generate all 54 FASTQs & run Layer 3a exact + fuzzy probes + build multiplexed FASTQ
    mux_r1, mux_r2 = WORK / "mux_R1.fq", WORK / "mux_R2.fq"
    probe_stats: dict[str, tuple[int, int]] = {}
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
            fq1_list = [ed / "w1.fq"]
            fq2_list = [ed / "w2.fq"]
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

    eids = [s[0] for s in specs]
    print(f"[MC1 Real-Pipeline] Generated 54 FASTQs in {time.perf_counter()-t0:.1f}s; running 2-pass multiplexed minimap2...", flush=True)
    _mux_align(REF_FULL, mux_r1, mux_r2, WORK / "bams_full", eids, threads=6)
    _mux_align(REF_PRIM, mux_r1, mux_r2, WORK / "bams_prim", eids, threads=6)
    print(f"[MC1 Real-Pipeline] 2-pass alignment done in {time.perf_counter()-t0:.1f}s; calling LoFreq + FreeBayes...", flush=True)

    # Step 2: Parallel BAM audit + real FreeBayes + real LoFreq per event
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

    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        artifacts = list(ex.map(_eval_one, specs))
    gt_sets = {s[0]: s[1] for s in specs}
    gt_strata = {s[0]: "+".join(sorted(s[1])) for s in specs}

    # Archive per-event 54-event artifacts & ground-truth sets for full third-party auditability
    art_dir = REV2_EVAL / "mc1_realpipeline_54_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "mc1_realpipeline_opaque_artifacts_54.json").write_text(json.dumps(artifacts, indent=2))
    (art_dir / "mc1_realpipeline_gt_labels_54.json").write_text(
        json.dumps({k: sorted(v) for k, v in gt_sets.items()}, indent=2)
    )

    tiers = ["T1_VCF_Only", "T2_VCF_BAM", "T3_VCF_FASTQ", "T4_Full_5Layer"]
    tier_res = {t: evaluate_tier(artifacts, gt_sets, gt_strata, t) for t in tiers}

    # Also evaluate all same-evidence flat baselines and leave-one-layer-out ablations on the 54 real-pipeline events
    from src.nargab_rev2.run_rev3_targeted_audits import ablated_auditor_predict, flat_same_evidence_predict, score_predictions
    from src.nargab_rev2.run_rev4_final_reconciliation import (
        flat_multilabel_clean_tp_predict,
        flat_multilabel_no_hierarchy_predict,
    )
    extra_arms = {
        "Flat_SingleLabel_SameEvidence": score_predictions(artifacts, gt_sets, flat_same_evidence_predict),
        "Flat_MultiLabel_NoHierarchy": score_predictions(artifacts, gt_sets, flat_multilabel_no_hierarchy_predict),
        "Flat_MultiLabel_CleanTP_NoL2L3Gating": score_predictions(artifacts, gt_sets, flat_multilabel_clean_tp_predict),
        "T4_minus_L2_RealDataPartialMode": score_predictions(artifacts, gt_sets, lambda o: ablated_auditor_predict(o, "L2")),
        "T4_minus_L3a": score_predictions(artifacts, gt_sets, lambda o: ablated_auditor_predict(o, "L3a")),
        "T4_minus_L3b": score_predictions(artifacts, gt_sets, lambda o: ablated_auditor_predict(o, "L3b")),
    }

    mc1_p = REV2_EVAL / "mc1_fault_benchmark_report.json"
    rep = json.loads(mc1_p.read_text()) if mc1_p.exists() else {}
    rep["real_pipeline_end_to_end_validation"] = {
        "n_events": len(artifacts), "n_classes": len(set(gt_strata.values())),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "pipeline": "wgsim 1.24 -> 2-pass minimap2 (hg38.fa & hg38_primary_only.fa) -> LoFreq 2.1.5 & FreeBayes v1.3.10 + core-exact fuzzy probe",
        "tiers": tier_res,
        "baselines_and_ablations": extra_arms,
    }
    mc1_p.write_text(json.dumps(rep, indent=2))
    shutil.rmtree(WORK, ignore_errors=True)
    print(f"=== MC1 End-to-End Real-Pipeline Validation ({len(artifacts)} events, {round(time.perf_counter()-t0, 1)}s) ===")
    for t, r in tier_res.items():
        print(f"  {t:38s} | ExactAcc={r['exact_set_accuracy']*100:5.1f}% | SetF1={r['macro_f1']:.4f} | Misattrib={r['misattribution_rate']*100:5.1f}% | Unattrib={r['unattributable_unknown_rate']*100:5.1f}%")
    for t, r in extra_arms.items():
        print(f"  {t:38s} | ExactAcc={r['exact_set_accuracy']*100:5.1f}% | SetF1={r['macro_f1']:.4f} | Misattrib={r['misattribution_rate']*100:5.1f}% | Unattrib={r['unattributable_unknown_rate']*100:5.1f}%")


if __name__ == "__main__":
    main()
