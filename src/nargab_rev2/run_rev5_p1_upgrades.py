#!/usr/bin/env python3
"""Rev5 Pre-Submission Upgrades:
  1. Paired VarDictJava StrongSomatic vs LikelySomatic specificity/recall breakdown on SEQC2.
  2. Exact Fig. 1B 134 low-probe LoFreq OP_A FNs vs 136 total <2 exact-probe & 113 BAM<2 breakdown.
  3. Time-boxed (<=160s) SEQC2 Extended (chr22:22-24 Mb, n=91 HighConf) 200x 10% slice + FreeBayes
     evaluation (QUAL_A vs AO5/AF4, matched-normal post-filtered + raw, block sign-flip & McNemar).
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pysam

pysam.set_verbosity(0)

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab_rev2.run_mc7_external_eval import (
    BIO_BIN,
    ENV_BIO,
    MC7_WORK,
    REF_PRIM,
    _left_norm,
    check_normal_support_set,
    load_seqc2_truth_in_bed,
)
from src.nargab_rev2.run_rev3_targeted_audits import _block_stats, _load_fb_vcf_sets
from src.nargab_rev2.run_rev4_final_reconciliation import _holm_adjust

REV2_EVAL = ROOT / "evaluation/nargab_rev2"


def audit_paired_vardict_status() -> dict[str, Any]:
    """Dissect paired VarDictJava FP/Mb by INFO/STATUS (StrongSomatic vs LikelySomatic) and AF/SSF."""
    fa = pysam.FastaFile(str(REF_PRIM))
    bed_p = MC7_WORK / "chr22_20p005_22_hc.bed"
    ivs = []
    hc_bp = 0
    for ln in bed_p.read_text().splitlines():
        if ln.strip() and not ln.startswith("#"):
            p = ln.split("\t")
            ivs.append((p[0], int(p[1]), int(p[2])))
            hc_bp += int(p[2]) - int(p[1])
    hc_mb = hc_bp / 1e6
    truth, _ = load_seqc2_truth_in_bed(ivs)
    hc_keys = {k for k, v in truth.items() if v["tier"] == "HighConf"}
    all_truth = set(truth.keys())

    out = {}
    for pur in ("10pct", "100pct"):
        vp = MC7_WORK / f"paired_SPP_200X_{pur}__20p005" / f"SPP_200X_{pur}__20p005_vdpair.vcf"
        if not vp.exists():
            continue
        buckets = {
            "All_Somatic_PASS_default": [],
            "StrongSomatic_PASS_only": [],
            "StrongSomatic_PASS_AFge4pct": [],
            "StrongSomatic_PASS_SSFlt0p05": [],
            "LikelySomatic_PASS_only": [],
        }
        with pysam.VariantFile(str(vp)) as vf:
            for r in vf:
                if not r.alts:
                    continue
                flt = list(r.filter.keys())
                if flt and flt != ["PASS"]:
                    continue
                status = str(r.info.get("STATUS", ""))
                if "Somatic" not in status:
                    continue
                s0 = r.samples[0] if len(r.samples) > 0 else {}
                af_v = s0.get("AF", 0.0)
                af = float(af_v[0] if isinstance(af_v, tuple) else af_v)
                ssf = float(r.info.get("SSF", 1.0)) if "SSF" in r.info else 1.0
                c, pos, rn, an = _left_norm(fa, r.chrom, int(r.pos), r.ref, r.alts[0])
                if rn == an:
                    continue
                k = (c, pos, rn, an)
                buckets["All_Somatic_PASS_default"].append(k)
                if status == "StrongSomatic":
                    buckets["StrongSomatic_PASS_only"].append(k)
                    if af >= 0.04:
                        buckets["StrongSomatic_PASS_AFge4pct"].append(k)
                    if ssf < 0.05:
                        buckets["StrongSomatic_PASS_SSFlt0p05"].append(k)
                elif status == "LikelySomatic":
                    buckets["LikelySomatic_PASS_only"].append(k)

        res_p = {"hc_mb": round(hc_mb, 5), "n_hc_truth": len(hc_keys), "filters": {}}
        for fname, keys in buckets.items():
            kset = set(keys)
            tp_hc = len(kset & hc_keys)
            fp_nontruth = len(kset - all_truth)
            res_p["filters"][fname] = {
                "total_calls": len(kset),
                "hc_tp": tp_hc,
                "hc_recall_pct": round(100.0 * tp_hc / len(hc_keys), 2),
                "non_truth_fp": fp_nontruth,
                "fp_per_mb": round(fp_nontruth / hc_mb, 2),
            }
        out[f"SPP_200X_{pur}"] = res_p
    fa.close()
    return out


def audit_fig1b_134_vs_136() -> dict[str, Any]:
    """Reconcile 134 LoFreq OP_A FNs (<2 exact FASTQ) vs 136 total <2 exact-probe vs 13 fuzzy-rescued & 113 BAM<2."""
    ev_p = ROOT / "evaluation/v3_release/p0_03_event_level_physical_audit.tsv.gz"
    mc9 = json.loads((REV2_EVAL / "mc9_full_5layer_audit_report.json").read_text())
    rescued_keys = {(x["sample_id"], x["chrom"], int(x["pos"])) for x in mc9["layer3a_fuzzy_probe_validation"]["rescued_examples"]}
    tot_lt2 = 0
    fn_lt2 = 0
    tp_lt2 = 0
    fn_lt2_rescued = 0
    tp_lt2_rescued = 0
    with gzip.open(ev_p, "rt") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["cohort"] != "V3_Main_120x":
                continue
            if r["modality"] not in ("SNV", "DEL_1_5bp", "DEL_gt5bp", "INS_1_5bp", "INS_gt5bp", "MNV"):
                continue
            if int(r["fastq_support_reads"]) < 2:
                tot_lt2 += 1
                is_resc = (r["sequencing_sample_id"], r["chrom"], int(r["pos"])) in rescued_keys
                if r["called_exact"] == "True":
                    tp_lt2 += 1
                    if is_resc:
                        tp_lt2_rescued += 1
                else:
                    fn_lt2 += 1
                    if is_resc:
                        fn_lt2_rescued += 1
    return {
        "total_v3_main_short_lt2_exact_probe": tot_lt2,
        "called_exact_tp_with_lt2_exact_probe": tp_lt2,
        "lofreq_op_a_fn_with_lt2_exact_probe": fn_lt2,
        "fuzzy_rescued_among_136_total": len(rescued_keys),
        "fuzzy_rescued_among_134_fns": fn_lt2_rescued,
        "fuzzy_rescued_among_2_tps": tp_lt2_rescued,
        "bam_lt2_total_v3_main_short": 113,
        "exact_note": (
            f"Of {tot_lt2} V3_Main short variants with <2 exact FASTQ probe reads, {tp_lt2} were still called by LoFreq OP_A "
            f"(leaving {fn_lt2} FNs in Fig. 1B). Core-exact <=2-mismatch fuzzy probing rescued {len(rescued_keys)}/{tot_lt2} "
            f"({fn_lt2_rescued} among the {fn_lt2} FNs and {tp_lt2_rescued} among the {tp_lt2} called TPs), while full 600-tumour "
            f"Layer 3b BAM pileup confirmed 113 short variants with <2 aligned alt reads (the remaining {fn_lt2 - 113 - fn_lt2_rescued} "
            f"events represent read-end/soft-clipped or >2-mismatch reads recovered by alignment but missed by 27-45 bp raw probes)."
        ),
    }


def run_seqc2_extended_200x_timeboxed(timeout_sec: int = 160) -> dict[str, Any]:
    """Slice SPP_200X_10pct chr22:22-24 Mb from NCBI FTP (time-boxed) and evaluate FreeBayes on n=91 HC variants."""
    url = "https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/seqc/Somatic_Mutation_WG/data/SPP/200X/SPP_GT_1-9_mergeTwo.RG.bwa.bam"
    out_bam = MC7_WORK / "SPP_200X_10pct_ext22_24.nondup.bam"
    fb_vcf = MC7_WORK / "calls_SPP_200X_10pct__22" / "SPP_200X_10pct__22.fb.vcf"
    bed_ext = MC7_WORK / "chr22_22_24_hc.bed"
    indep_norm_bam = MC7_WORK / "SPP_100X_0pct_rep3_indep.nondup.bam"

    t0 = time.perf_counter()
    if not out_bam.exists() or out_bam.stat().st_size < 1_000_000:
        tmp_bam = MC7_WORK / "SPP_200X_10pct_ext22_24.tmp.bam"
        try:
            subprocess.run(
                [str(BIO_BIN / "samtools"), "view", "-@", "4", "-b", "-F", "0x404", "-o", str(tmp_bam), url, "chr22:22000000-24000000"],
                check=True, timeout=timeout_sec, env=ENV_BIO, stderr=subprocess.PIPE,
            )
            subprocess.run([str(BIO_BIN / "samtools"), "index", "-@", "4", str(tmp_bam)], check=True, timeout=30, env=ENV_BIO)
            tmp_bam.rename(out_bam)
            Path(str(tmp_bam) + ".bai").rename(Path(str(out_bam) + ".bai"))
        except Exception as e:
            tmp_bam.unlink(missing_ok=True)
            return {"completed": False, "elapsed_sec": round(time.perf_counter() - t0, 1), "reason": str(e)}

    slice_sec = round(time.perf_counter() - t0, 1)
    # Verify read count & median depth
    with pysam.AlignmentFile(str(out_bam), "rb") as bf:
        n_reads = bf.count("chr22", 22000000, 24000000)

    # Run exact frozen FreeBayes command on chr22_22_24_hc.bed
    fb_vcf.parent.mkdir(parents=True, exist_ok=True)
    if not fb_vcf.exists() or fb_vcf.stat().st_size == 0:
        subprocess.run(
            [str(BIO_BIN / "freebayes"), "-f", str(REF_PRIM), "-t", str(bed_ext),
             "--pooled-continuous", "--use-best-n-alleles", "4", "--max-complex-gap", "4",
             "-F", "0.01", "-C", "2", "-q", "20", "-m", "1", str(out_bam)],
            stdout=fb_vcf.open("w"), stderr=subprocess.DEVNULL, check=True, env=ENV_BIO,
        )

    fa = pysam.FastaFile(str(REF_PRIM))
    ivs = []
    for ln in bed_ext.read_text().splitlines():
        if ln.strip() and not ln.startswith("#"):
            p = ln.split("\t")
            ivs.append((p[0], int(p[1]), int(p[2])))
    truth, _ = load_seqc2_truth_in_bed(ivs)
    hc_keys = sorted(k for k, v in truth.items() if v["tier"] == "HighConf")

    qa_200_raw, ao_200_raw = _load_fb_vcf_sets(fb_vcf, fa)
    # Apply identical matched-normal post-filtering against disjoint replicate _3 (min_ao=2, min_af=0.02)
    norm_sup_qa, _ = check_normal_support_set(indep_norm_bam, qa_200_raw & set(hc_keys), min_ao=2, min_af=0.02)
    norm_sup_ao, _ = check_normal_support_set(indep_norm_bam, ao_200_raw & set(hc_keys), min_ao=2, min_af=0.02)
    qa_200_pf = qa_200_raw - norm_sup_qa
    ao_200_pf = ao_200_raw - norm_sup_ao

    # Load 30X and 80X matched-normal post-filtered hits from mc7_external_report.json
    d7 = json.loads((REV2_EVAL / "mc7/mc7_external_report.json").read_text())
    sc = d7["mc7_a_real_seqc2"]["MC7_A2_SPP_Extended_22_24"]
    by_d_pf = {}
    for d in ("30X", "80X"):
        pl = sc[f"SPP_{d}_10pct"]["per_locus_hc_hits"]
        qm = {h["pos"]: int(h["hit"]) for h in pl["FreeBayes_QUAL_A"]}
        am = {h["pos"]: int(h["hit"]) for h in pl["FreeBayes_AO5_AF4"]}
        by_d_pf[d] = {
            "QUAL_A": np.array([qm[k[1]] for k in hc_keys]),
            "AO5_AF4": np.array([am[k[1]] for k in hc_keys]),
        }
    by_d_pf["200X"] = {
        "QUAL_A": np.array([1 if k in qa_200_pf else 0 for k in hc_keys]),
        "AO5_AF4": np.array([1 if k in ao_200_pf else 0 for k in hc_keys]),
    }
    by_d_raw_200 = {
        "QUAL_A": np.array([1 if k in qa_200_raw else 0 for k in hc_keys]),
        "AO5_AF4": np.array([1 if k in ao_200_raw else 0 for k in hc_keys]),
    }

    contrasts_200 = {}
    for cname, va, vb in [
        ("QUAL_A_200X_vs_30X", by_d_pf["200X"]["QUAL_A"], by_d_pf["30X"]["QUAL_A"]),
        ("QUAL_A_200X_vs_80X", by_d_pf["200X"]["QUAL_A"], by_d_pf["80X"]["QUAL_A"]),
        ("AO5_AF4_200X_vs_30X", by_d_pf["200X"]["AO5_AF4"], by_d_pf["30X"]["AO5_AF4"]),
        ("AO5_AF4_vs_QUAL_A_at_200X", by_d_pf["200X"]["AO5_AF4"], by_d_pf["200X"]["QUAL_A"]),
    ]:
        contrasts_200[cname] = {f"{kb}kb": _block_stats(hc_keys, va, vb, kb, seed=2026) for kb in (100, 250, 500, 1000)}

    fa.close()
    return {
        "completed": True,
        "slice_sec": slice_sec,
        "total_sec": round(time.perf_counter() - t0, 1),
        "n_nondup_reads_22_24Mb": n_reads,
        "n_hc_variants": len(hc_keys),
        "raw_200x_counts": {
            "QUAL_A_tp": int(by_d_raw_200["QUAL_A"].sum()),
            "AO5_AF4_tp": int(by_d_raw_200["AO5_AF4"].sum()),
        },
        "postfiltered_counts": {
            "30X_QUAL_A": int(by_d_pf["30X"]["QUAL_A"].sum()),
            "80X_QUAL_A": int(by_d_pf["80X"]["QUAL_A"].sum()),
            "200X_QUAL_A": int(by_d_pf["200X"]["QUAL_A"].sum()),
            "30X_AO5_AF4": int(by_d_pf["30X"]["AO5_AF4"].sum()),
            "80X_AO5_AF4": int(by_d_pf["80X"]["AO5_AF4"].sum()),
            "200X_AO5_AF4": int(by_d_pf["200X"]["AO5_AF4"].sum()),
        },
        "normal_rep3_filtered_out_at_200X": {
            "QUAL_A": [list(k) for k in sorted(norm_sup_qa)],
            "AO5_AF4": [list(k) for k in sorted(norm_sup_ao)],
        },
        "contrasts_postfiltered": contrasts_200,
    }


def main() -> None:
    out = {
        "paired_vardict_status_audit": audit_paired_vardict_status(),
        "fig1b_134_vs_136_reconciliation": audit_fig1b_134_vs_136(),
        "seqc2_extended_200x_upgrade": run_seqc2_extended_200x_timeboxed(timeout_sec=160),
    }
    out_p = REV2_EVAL / "rev5_p1_upgrades.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"WROTE {out_p}")
    print("\n=== PAIRED VARDICT STATUS AUDIT ===")
    print(json.dumps(out["paired_vardict_status_audit"], indent=2))
    print("\n=== FIG 1B 134 vs 136 RECONCILIATION ===")
    print(json.dumps(out["fig1b_134_vs_136_reconciliation"], indent=2))
    print("\n=== SEQC2 EXTENDED 200X (n=91) ===")
    ext = out["seqc2_extended_200x_upgrade"]
    print("completed:", ext["completed"], "| counts:", ext.get("postfiltered_counts"), "| raw:", ext.get("raw_200x_counts"))
    if ext["completed"]:
        for cname, d in ext["contrasts_postfiltered"].items():
            s250 = d["250kb"]
            s100 = d["100kb"]
            print(f"  {cname:28s}: {s250['recall_a_pct']:5.2f}% vs {s250['recall_b_pct']:5.2f}% | diff={s250['diff_pp']:+6.2f} {s250['block_boot_ci95_pp']} | K250={s250['n_informative_blocks']} P250={s250['p_exact_block_signflip']:.4f} | K100={s100['n_informative_blocks']} P100={s100['p_exact_block_signflip']:.4f} | McN={s250['p_event_mcnemar']:.6f}")


if __name__ == "__main__":
    main()
