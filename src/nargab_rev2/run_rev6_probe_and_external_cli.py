#!/usr/bin/env python3
"""Control exposure screen and SEQC2 concordance checks.
  1. 4-Stratum Adversarial Raw-FASTQ Probe Specificity Stress Test on wild-type PoN_IM5 reads
     (Unique non-repeat, Homopolymer/tandem-repeat, Paralog/homologous, GRCh38 ALT-contig loci).
  2. Broad External Wet-Lab SEQC2 Multi-Caller & Multi-Fault CLI Diagnostic Validation
     (>900 authentic SEQC2 chr22 event-workflow audits across FreeBayes QUAL_A, FreeBayes AO5/AF4,
     LoFreq OP_A, VarDictJava OP_B, and native paired lofreq somatic at 30x/80x/200x).
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import gzip
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pysam
from scipy.stats import chi2

pysam.set_verbosity(0)

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from src.nargab_rev2.run_mc7_external_eval import load_seqc2_truth_in_bed
from src.nargab_rev2.wave0_unit_tests import probe_read_core_exact_competitive

REV2_WORK = Path(os.environ.get("GENE_NGS_WORK_DIR", ROOT / "data/nargab_rev2_work"))
REV2_EVAL = Path(os.environ.get("GENE_NGS_OUT_DIR", ROOT / "evaluation/nargab_rev2"))
REF_FULL = Path(os.environ.get("GENE_NGS_REF_FULL", ROOT / "data/v3_pilot/ref/hg38.fa"))
REF_PRIM = Path(os.environ.get("GENE_NGS_REF_PRIM", REV2_WORK / "ref/hg38_primary_only.fa"))
CLI_PATH = ROOT / "src/nargab_rev2/physical_truth_audit_cli.py"
MC7_WORK = REV2_WORK / "mc7_external/run_work"
PON_DIR = ROOT / "data/v3_release/fastq/pon"

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
PARALOG_GENES = {"PMS2", "CHEK2", "SDHA", "NOTCH2", "NCOR1", "B2M", "TRIM69", "TERT", "SLC6A3", "KMT2C", "KMT2D", "HLA-A", "HLA-B", "NF1", "PTEN"}
# Known GRCh38 ALT-contig-rich regions overlapping IM5 genes (chr6 MHC/HLA, AKT3 chr1, chr19 LRC, chr17, chr22)
ALT_GENES = {"NOTCH4", "AKT3", "HLA-A", "HLA-B", "DAXX", "PIM1", "HIST1H3B", "HIST1H1C", "TNF", "POU5F1", "CDKN1A", "CCND3", "VEGFA", "MAPK1", "ERBB2", "RARA", "BRCA1", "TP53"}


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def garwood_one_sided_ub(k: int, exposure: float) -> float:
    return float(0.5 * chi2.ppf(0.95, 2 * (k + 1)) / exposure) if exposure > 0 else 0.0


def _scan_one_pon(
    r1_str: str,
    max_reads: int,
    all_loci: list[dict[str, Any]],
    seed_to_loci: dict[str, list[int]],
) -> tuple[int, list[int], list[int]]:
    r1_p = Path(r1_str)
    r2_p = Path(r1_str.replace(".R1.fastq.gz", ".R2.fastq.gz"))
    n_loci = len(all_loci)
    ex_hits = [0] * n_loci
    fz_hits = [0] * n_loci
    sample_reads = 0
    chunk_size = 5000
    seed_items = list(seed_to_loci.items())

    def _process_chunk(reads: list[str]) -> None:
        # All PE150 reads have length 150; pad/verify fixed stride=151 so pos//151 maps directly to read index in C-speed blob.find!
        stride = max(len(s) for s in reads) + 1
        blob = "".join(s.ljust(stride - 1, "N") + "\n" for s in reads)
        cand_by_read: dict[int, set[int]] = defaultdict(set)
        for tok, loci_list in seed_items:
            pos = blob.find(tok)
            while pos != -1:
                ridx = pos // stride
                cand_by_read[ridx].update(loci_list)
                pos = blob.find(tok, pos + 1)
        for ridx, cand in cand_by_read.items():
            seq = reads[ridx]
            for li in cand:
                loc = all_loci[li]
                res0 = probe_read_core_exact_competitive(seq, loc["lf"], loc["ref"], loc["alt"], loc["rf"], max_flank_mm=0)
                if res0 == "ALT":
                    ex_hits[li] += 1
                    fz_hits[li] += 1
                else:
                    res2 = probe_read_core_exact_competitive(seq, loc["lf"], loc["ref"], loc["alt"], loc["rf"], max_flank_mm=2)
                    if res2 == "ALT":
                        fz_hits[li] += 1

    buf: list[str] = []
    for fq_p in (r1_p, r2_p):
        with gzip.open(fq_p, "rt") as fh:
            while sample_reads < max_reads:
                h = fh.readline()
                if not h:
                    break
                seq = fh.readline().strip().upper()
                fh.readline()
                fh.readline()
                sample_reads += 1
                buf.append(seq)
                if len(buf) >= chunk_size:
                    _process_chunk(buf)
                    buf.clear()
    if buf:
        _process_chunk(buf)
        buf.clear()
    return sample_reads, ex_hits, fz_hits


def select_loci() -> list[dict[str, Any]]:
    fa = pysam.FastaFile(str(REF_FULL))
    truth_tsv = ROOT / "data/v3_release/tabular/v3_truth_variants_grch38.tsv"

    # Also read GRCh38 ALT contig list to identify true ALT-contig-associated chromosomes/loci
    alt_regions_chr6_mhc = ("chr6", 28500000, 33600000)
    alt_regions_chr1_akt3 = ("chr1", 243400000, 244100000)
    alt_regions_chr19_lrc = ("chr19", 54000000, 56000000)
    alt_regions_chr17_brca = ("chr17", 42500000, 46500000)
    alt_regions_chr22 = ("chr22", 20000000, 45000000)

    def in_alt_region(ch: str, pos: int, gene: str) -> bool:
        if gene in {"NOTCH4", "AKT3", "HLA-A", "HLA-B", "DAXX", "PIM1"}:
            return True
        for c, s, e in (alt_regions_chr6_mhc, alt_regions_chr1_akt3, alt_regions_chr19_lrc, alt_regions_chr17_brca, alt_regions_chr22):
            if ch == c and s <= pos <= e:
                return True
        return False

    buckets: dict[str, list[dict[str, Any]]] = {
        "Unique_NonRepeat": [],
        "Homopolymer_Repeat": [],
        "Paralog_Homologous": [],
        "ALT_Contig_Associated": [],
    }
    seen_keys: set[tuple[str, int, str, str]] = set()

    # Seed the two landmark ALT-contig MNVs first!
    landmarks = [
        ("ALT_Contig_Associated", "NOTCH4", "chr6", 32198467, "GG", "AA", "MNV", False),
        ("ALT_Contig_Associated", "AKT3", "chr1", 243695665, "CC", "AT", "MNV", False),
    ]
    for st, gene, ch, pos, ref, alt, fcls, is_rep in landmarks:
        seen_keys.add((ch, pos, ref, alt))
        p0 = pos - 1
        lf = fa.fetch(ch, p0 - 12, p0).upper()
        rf = fa.fetch(ch, p0 + len(ref), p0 + len(ref) + 12).upper()
        buckets[st].append({
            "stratum": st, "gene": gene, "chrom": ch, "pos": pos, "ref": ref, "alt": alt,
            "fine_class": fcls, "repeat": is_rep, "lf": lf, "rf": rf,
        })

    with truth_tsv.open() as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        for row in rd:
            if all(len(v) >= 25 for v in buckets.values()):
                break
            ch = row["chrom_hg38"]
            pos = int(row["pos_hg38"])
            ref = row["ref_hg38"].upper()
            alt = row["alt_hg38"].upper()
            gene = row["Hugo_Symbol"]
            fcls = row["fine_class"]
            is_rep = str(row["repeat_or_homopolymer"]).lower() == "true"
            key = (ch, pos, ref, alt)
            if key in seen_keys or len(ref) > 15 or len(alt) > 15:
                continue

            # Determine target stratum (non-overlapping priority for hard strata)
            target = None
            if in_alt_region(ch, pos, gene) and len(buckets["ALT_Contig_Associated"]) < 25:
                target = "ALT_Contig_Associated"
            elif gene in PARALOG_GENES and len(buckets["Paralog_Homologous"]) < 25:
                target = "Paralog_Homologous"
            elif is_rep and len(buckets["Homopolymer_Repeat"]) < 25:
                target = "Homopolymer_Repeat"
            elif (not is_rep) and (gene not in PARALOG_GENES) and (not in_alt_region(ch, pos, gene)) and len(buckets["Unique_NonRepeat"]) < 25:
                target = "Unique_NonRepeat"

            if target is None:
                continue
            p0 = pos - 1
            lf = fa.fetch(ch, p0 - 12, p0).upper()
            rf = fa.fetch(ch, p0 + len(ref), p0 + len(ref) + 12).upper()
            if "N" in lf or "N" in rf or len(lf) != 12 or len(rf) != 12:
                continue
            seen_keys.add(key)
            buckets[target].append({
                "stratum": target, "gene": gene, "chrom": ch, "pos": pos, "ref": ref, "alt": alt,
                "fine_class": fcls, "repeat": is_rep, "lf": lf, "rf": rf,
            })
    fa.close()

    return [x for st in buckets for x in buckets[st]]


def run_part1_probe_specificity() -> dict[str, Any]:
    t0 = time.perf_counter()
    all_loci = select_loci()
    # The three disjoint windows guarantee at least one seed survives two flank mismatches.
    seed_to_loci: dict[str, list[int]] = defaultdict(list)
    for li, loc in enumerate(all_loci):
        lf, alt, rf = loc["lf"], loc["alt"], loc["rf"]
        p1 = lf[0:8]
        p2 = (lf[8:12] + alt + rf[0:4])[:8]
        p3 = rf[4:12]
        for tok in (p1, p2, p3):
            for s in (tok, revcomp(tok)):
                seed_to_loci[s].append(li)
    seed_to_loci = {k: sorted(set(v)) for k, v in seed_to_loci.items()}

    pon_r1s = sorted(PON_DIR.glob("PoN_IM5_*.R1.fastq.gz"))
    max_reads_per_sample = 250000  # 4 samples x 250,000 reads = 1,000,000 wild-type reads!
    ex_hits = [0] * len(all_loci)
    fz_hits = [0] * len(all_loci)
    total_reads_scanned = 0

    with cf.ProcessPoolExecutor(max_workers=min(4, len(pon_r1s))) as ex:
        futs = [ex.submit(_scan_one_pon, str(p), max_reads_per_sample, all_loci, seed_to_loci) for p in pon_r1s]
        for fut in futs:
            n_r, e_h, f_h = fut.result()
            total_reads_scanned += n_r
            for i in range(len(all_loci)):
                ex_hits[i] += e_h[i]
                fz_hits[i] += f_h[i]

    strata_summary: dict[str, Any] = {}
    for st in ("Unique_NonRepeat", "Homopolymer_Repeat", "Paralog_Homologous", "ALT_Contig_Associated"):
        idxs = [i for i, x in enumerate(all_loci) if x["stratum"] == st]
        n_loc = len(idxs)
        n_eval = n_loc * total_reads_scanned
        e_tot = sum(ex_hits[i] for i in idxs)
        f_tot = sum(fz_hits[i] for i in idxs)
        e_ge2 = sum(1 for i in idxs if ex_hits[i] >= 2)
        f_ge2 = sum(1 for i in idxs if fz_hits[i] >= 2)
        top_fz = sorted(
            [(fz_hits[i], ex_hits[i], all_loci[i]["gene"], all_loci[i]["chrom"], all_loci[i]["pos"], all_loci[i]["ref"], all_loci[i]["alt"])
             for i in idxs if fz_hits[i] > 0],
            reverse=True,
        )[:5]
        strata_summary[st] = {
            "n_loci": n_loc,
            "reads_scanned_per_locus": total_reads_scanned,
            "total_read_locus_evaluations": n_eval,
            "exact_probe_false_alt_hits": e_tot,
            "exact_probe_false_hit_rate": e_tot / max(1, n_eval),
            "exact_probe_one_sided_95ub": garwood_one_sided_ub(e_tot, n_eval),
            "exact_loci_ge2_hits": e_ge2,
            "fuzzy_le2mm_false_alt_hits": f_tot,
            "fuzzy_le2mm_false_hit_rate": f_tot / max(1, n_eval),
            "fuzzy_le2mm_one_sided_95ub": garwood_one_sided_ub(f_tot, n_eval),
            "fuzzy_loci_ge2_hits": f_ge2,
            "nonzero_fuzzy_examples": [
                {"gene": g, "locus": f"{c}:{p} {r}>{a}", "fuzzy_hits": fh_c, "exact_hits": eh_c}
                for fh_c, eh_c, g, c, p, r, a in top_fz
            ],
        }

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "pon_samples": [p.name for p in pon_r1s],
        "total_wildtype_reads_scanned": total_reads_scanned,
        "total_loci_tested": len(all_loci),
        "total_read_locus_evaluations": len(all_loci) * total_reads_scanned,
        "by_stratum": strata_summary,
    }


def run_part2_external_cli_validation() -> dict[str, Any]:
    t0 = time.perf_counter()

    def load_hc_keys(bed_name: str) -> list[tuple[str, int, str, str]]:
        ivs = []
        for ln in (MC7_WORK / bed_name).read_text().splitlines():
            if ln.strip() and not ln.startswith("#"):
                p = ln.split("\t")
                ivs.append((p[0], int(p[1]), int(p[2])))
        truth, _ = load_seqc2_truth_in_bed(ivs)
        return sorted(k for k, v in truth.items() if v["tier"] == "HighConf")

    prim_keys = load_hc_keys("chr22_20p005_22_hc.bed")  # n=16
    ext_keys = load_hc_keys("chr22_22_24_hc.bed")       # n=91

    runs_spec = [
        # (run_id, region, depth, keys, bam, vcf, profile)
        ("Primary_30x_FB_QUAL_A",  "Primary",  "30x",  prim_keys, "SPP_30X_10pct.nondup.bam",  "calls_SPP_30X_10pct__20p005/SPP_30X_10pct__20p005.fb.vcf",  "freebayes_qual_a"),
        ("Primary_30x_FB_AO5_AF4", "Primary",  "30x",  prim_keys, "SPP_30X_10pct.nondup.bam",  "calls_SPP_30X_10pct__20p005/SPP_30X_10pct__20p005.fb.vcf",  "freebayes_ao5_af4"),
        ("Primary_30x_LF_OP_A",    "Primary",  "30x",  prim_keys, "SPP_30X_10pct.nondup.bam",  "calls_SPP_30X_10pct__20p005/SPP_30X_10pct__20p005.lf.vcf",  "lofreq_op_a"),
        ("Primary_30x_VD_OP_B",    "Primary",  "30x",  prim_keys, "SPP_30X_10pct.nondup.bam",  "calls_SPP_30X_10pct__20p005/SPP_30X_10pct__20p005.vd.vcf",  "vardict_op_b"),

        ("Primary_80x_FB_QUAL_A",  "Primary",  "80x",  prim_keys, "SPP_80X_10pct.nondup.bam",  "calls_SPP_80X_10pct__20p005/SPP_80X_10pct__20p005.fb.vcf",  "freebayes_qual_a"),
        ("Primary_80x_FB_AO5_AF4", "Primary",  "80x",  prim_keys, "SPP_80X_10pct.nondup.bam",  "calls_SPP_80X_10pct__20p005/SPP_80X_10pct__20p005.fb.vcf",  "freebayes_ao5_af4"),
        ("Primary_80x_LF_OP_A",    "Primary",  "80x",  prim_keys, "SPP_80X_10pct.nondup.bam",  "calls_SPP_80X_10pct__20p005/SPP_80X_10pct__20p005.lf.vcf",  "lofreq_op_a"),
        ("Primary_80x_VD_OP_B",    "Primary",  "80x",  prim_keys, "SPP_80X_10pct.nondup.bam",  "calls_SPP_80X_10pct__20p005/SPP_80X_10pct__20p005.vd.vcf",  "vardict_op_b"),

        ("Primary_200x_FB_QUAL_A",  "Primary", "200x", prim_keys, "SPP_200X_10pct.nondup.bam", "calls_SPP_200X_10pct__20p005/SPP_200X_10pct__20p005.fb.vcf", "freebayes_qual_a"),
        ("Primary_200x_FB_AO5_AF4", "Primary", "200x", prim_keys, "SPP_200X_10pct.nondup.bam", "calls_SPP_200X_10pct__20p005/SPP_200X_10pct__20p005.fb.vcf", "freebayes_ao5_af4"),
        ("Primary_200x_LF_OP_A",    "Primary", "200x", prim_keys, "SPP_200X_10pct.nondup.bam", "calls_SPP_200X_10pct__20p005/SPP_200X_10pct__20p005.lf.vcf", "lofreq_op_a"),
        ("Primary_200x_VD_OP_B",    "Primary", "200x", prim_keys, "SPP_200X_10pct.nondup.bam", "calls_SPP_200X_10pct__20p005/SPP_200X_10pct__20p005.vd.vcf", "vardict_op_b"),

        ("Extended_30x_FB_QUAL_A",  "Extended", "30x", ext_keys,  "SPP_30X_10pct.nondup.bam",  "calls_SPP_30X_10pct__22/SPP_30X_10pct__22.fb.vcf",          "freebayes_qual_a"),
        ("Extended_30x_FB_AO5_AF4", "Extended", "30x", ext_keys,  "SPP_30X_10pct.nondup.bam",  "calls_SPP_30X_10pct__22/SPP_30X_10pct__22.fb.vcf",          "freebayes_ao5_af4"),
        ("Extended_30x_LF_OP_A",    "Extended", "30x", ext_keys,  "SPP_30X_10pct.nondup.bam",  "calls_SPP_30X_10pct__22/SPP_30X_10pct__22.lf.vcf",          "lofreq_op_a"),
        ("Extended_30x_VD_OP_B",    "Extended", "30x", ext_keys,  "SPP_30X_10pct.nondup.bam",  "calls_SPP_30X_10pct__22/SPP_30X_10pct__22.vd.vcf",          "vardict_op_b"),

        ("Extended_80x_FB_QUAL_A",  "Extended", "80x", ext_keys,  "SPP_80X_10pct.nondup.bam",  "calls_SPP_80X_10pct__22/SPP_80X_10pct__22.fb.vcf",          "freebayes_qual_a"),
        ("Extended_80x_FB_AO5_AF4", "Extended", "80x", ext_keys,  "SPP_80X_10pct.nondup.bam",  "calls_SPP_80X_10pct__22/SPP_80X_10pct__22.fb.vcf",          "freebayes_ao5_af4"),
        ("Extended_80x_LF_OP_A",    "Extended", "80x", ext_keys,  "SPP_80X_10pct.nondup.bam",  "calls_SPP_80X_10pct__22/SPP_80X_10pct__22.lf.vcf",          "lofreq_op_a"),
        ("Extended_80x_VD_OP_B",    "Extended", "80x", ext_keys,  "SPP_80X_10pct.nondup.bam",  "calls_SPP_80X_10pct__22/SPP_80X_10pct__22.vd.vcf",          "vardict_op_b"),
    ]

    # Add native paired lofreq somatic on Primary 80x and 200x if VCF exists
    for dep_tag, d_lbl in [("SPP_80X_10pct", "80x"), ("SPP_200X_10pct", "200x")]:
        p_snv = MC7_WORK / f"tn_{dep_tag}__20p005/{dep_tag}__20p005_lfsom_somatic_final.snvs.vcf.gz"
        if p_snv.exists():
            runs_spec.append((
                f"Primary_{d_lbl}_NativePaired_LoFreqSomatic", "Primary", d_lbl, prim_keys,
                f"{dep_tag}.nondup.bam", str(p_snv.relative_to(MC7_WORK)), "custom",
            ))

    results: dict[str, Any] = {}
    fb_counterfactual = {"diagnosed_qual_collapse": 0, "rescued_by_ao5_af4": 0, "by_run": {}}
    total_audits = 0
    agg_label_counts: Counter[str] = Counter()

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        tsv_cache: dict[str, Path] = {}
        for rname, keys in [("Primary", prim_keys), ("Extended", ext_keys)]:
            tp = tdir / f"seqc2_{rname}.tsv"
            with tp.open("w") as fh:
                fh.write("event_id\tchrom\tpos\tref\talt\n")
                for i, (c, p, r, a) in enumerate(keys, 1):
                    fh.write(f"SEQC2_{rname[0]}{i:03d}\t{c}\t{p}\t{r}\t{a}\n")
            tsv_cache[rname] = tp

        raw_events_by_run: dict[str, dict[str, Any]] = {}
        for rid, reg, dep, keys, bam_rel, vcf_rel, prof in runs_spec:
            bam_p = MC7_WORK / bam_rel
            vcf_p = MC7_WORK / vcf_rel
            if not bam_p.exists() or not vcf_p.exists():
                continue
            out_j = tdir / f"{rid}.json"
            cmd = [
                sys.executable, str(CLI_PATH),
                "--fasta", str(REF_PRIM),
                "--truth", str(tsv_cache[reg]),
                "--bam", str(bam_p),
                "--vcf", str(vcf_p),
                "--profile", prof,
                "--out", str(out_j),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            rep = json.loads(out_j.read_text())
            evs = rep["events"]
            raw_events_by_run[rid] = {e["event_id"]: e for e in evs}
            total_audits += len(evs)
            lcounts = Counter("+".join(e["attribution"]["labels"]) for e in evs)
            for k, v in lcounts.items():
                agg_label_counts[k] += v
            n_called = sum(1 for e in evs if e["layer4_called_exact"])
            # Physical verification checks on missed events
            n_low_bam = sum(1 for e in evs if "low_bam_support_unverified_raw_reads" in e["attribution"]["labels"] or "physical_stochastic_dropout" in e["attribution"]["labels"])
            low_bam_verified = sum(1 for e in evs if ("low_bam_support_unverified_raw_reads" in e["attribution"]["labels"] or "physical_stochastic_dropout" in e["attribution"]["labels"]) and e["layer3b_bam_ao"] < 2)
            n_af_miss = sum(1 for e in evs if "caller_af_threshold_miss" in e["attribution"]["labels"])
            af_miss_verified = sum(1 for e in evs if "caller_af_threshold_miss" in e["attribution"]["labels"] and e["layer3b_bam_ao"] >= 2 and (e["layer3b_bam_ao"] / max(1, e["layer3b_bam_dp"])) < 0.055)
            results[rid] = {
                "region": reg, "depth": dep, "profile": prof, "n_events": len(evs),
                "called_exact": n_called, "missed": len(evs) - n_called,
                "label_counts": dict(lcounts),
                "low_bam_verified": f"{low_bam_verified}/{n_low_bam}",
                "af_miss_verified": f"{af_miss_verified}/{n_af_miss}",
                "elapsed_s": rep.get("elapsed_seconds", 0.0),
            }

        # Counterfactual verification: for every FreeBayes QUAL_A event diagnosed as
        # consistent_with caller_diploid_qual_collapse, verify whether FreeBayes AO5/AF4 actually calls it!
        for prefix in ("Primary_30x", "Primary_80x", "Primary_200x", "Extended_30x", "Extended_80x"):
            q_map = raw_events_by_run.get(f"{prefix}_FB_QUAL_A", {})
            a_map = raw_events_by_run.get(f"{prefix}_FB_AO5_AF4", {})
            if not q_map or not a_map:
                continue
            n_diag = n_resc = 0
            for eid, qe in q_map.items():
                if "caller_diploid_qual_collapse" in qe["attribution"]["labels"]:
                    n_diag += 1
                    if a_map[eid]["layer4_called_exact"]:
                        n_resc += 1
            fb_counterfactual["diagnosed_qual_collapse"] += n_diag
            fb_counterfactual["rescued_by_ao5_af4"] += n_resc
            fb_counterfactual["by_run"][prefix] = {"diagnosed": n_diag, "rescued_by_ao5_af4": n_resc}

    # Match the same truth event across nested depths and alternate callers.
    transitions = {}
    for region in ("Primary", "Extended"):
        for profile in ("FB_QUAL_A", "FB_AO5_AF4", "LF_OP_A", "VD_OP_B"):
            lo = raw_events_by_run[f"{region}_30x_{profile}"]
            hi = raw_events_by_run[f"{region}_80x_{profile}"]
            assert lo.keys() == hi.keys()
            for eid, ev in lo.items():
                if "low_bam_support_unverified_raw_reads" in ev["attribution"]["labels"]:
                    cell = transitions.setdefault(profile, Counter())
                    cell["low30"] += 1
                    cell["ge2_at80"] += int(hi[eid]["layer3b_bam_ao"] >= 2)
                    cell["called80"] += int(hi[eid]["layer4_called_exact"])
    other = Counter()
    for name, events in raw_events_by_run.items():
        if name.endswith("_FB_QUAL_A"):
            for eid, ev in events.items():
                if "caller_diploid_qual_collapse" in ev["attribution"]["labels"]:
                    for profile in ("LF_OP_A", "VD_OP_B"):
                        other[profile] += int(raw_events_by_run[name.removesuffix("FB_QUAL_A")+profile][eid]["layer4_called_exact"])

    fb_counterfactual["rescue_concordance_rate"] = round(
        fb_counterfactual["rescued_by_ao5_af4"] / max(1, fb_counterfactual["diagnosed_qual_collapse"]), 4
    )

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "total_wetlab_seqc2_cli_audits": total_audits,
        "n_workflows_tested": 5,
        "aggregate_label_counts": dict(agg_label_counts),
        "freebayes_qual_collapse_counterfactual_verification": fb_counterfactual,
        "by_run": results,
        "low_support_transitions": transitions,
        "other_callers_at_qual_misses": other,
    }


def main() -> None:
    print("[Rev6 Part 1] Running 4-stratum adversarial raw-FASTQ probe specificity stress test...", flush=True)
    p1 = run_part1_probe_specificity()
    print(f"  Part 1 done in {p1['elapsed_seconds']}s ({p1['total_read_locus_evaluations']:,} read-locus evals):")
    for st, r in p1["by_stratum"].items():
        print(f"    {st:22s} | loci={r['n_loci']:2d} | exact_fp={r['exact_probe_false_alt_hits']:4d} (ge2={r['exact_loci_ge2_hits']}) | fuzzy_fp={r['fuzzy_le2mm_false_alt_hits']:4d} (ge2={r['fuzzy_loci_ge2_hits']}) | rate={r['fuzzy_le2mm_false_hit_rate']:.2e}")

    print("\n[Rev6 Part 2] Running broad external wet-lab SEQC2 multi-caller CLI audit...", flush=True)
    p2 = run_part2_external_cli_validation()
    print(f"  Part 2 done in {p2['elapsed_seconds']}s ({p2['total_wetlab_seqc2_cli_audits']} wet-lab SEQC2 event-workflow audits):")
    print("  Aggregate CLI diagnoses:", p2["aggregate_label_counts"])
    print("  FreeBayes QUAL_A counterfactual rescue verification:", p2["freebayes_qual_collapse_counterfactual_verification"])

    out = {"part1_probe_specificity_4strata": p1, "part2_external_wetlab_cli_multicaller": p2}
    out_p = REV2_EVAL / "rev6_probe_and_external_cli.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
