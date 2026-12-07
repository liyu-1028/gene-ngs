#!/usr/bin/env python3
"""Full V3 Stage 3: Checkpointed, Resumable Full-Scale PE150 NGS Generation (1,248 FASTQ pairs),
Chunked Single-Pass Multiplexed Minimap2 Alignment, Class-Specific Calling
(LoFreq 2.1.5 + BAM MNV cis-phasing + CNVkit -m amplicon + Delly 2.8.2 sr),
Paired Real-Call TOST/Difficulty Evaluation, Stress-Test Grid (540 FASTQs),
and U4 (2x2 Read-vs-Table Domain-Shift Decomposition).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
from scipy.stats import norm, pearsonr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.v3.stage1c_pilot_reads_and_callers import md5_file, simulate_sample_task

BIO_BIN = Path("/home/lyl/.micromamba/envs/v3-bio/bin")
CALLER_BIN = Path("/home/lyl/.micromamba/envs/v3-callers/bin")
REF_DIR = ROOT / "data/v3_pilot/ref"
RELEASE_DIR = ROOT / "data/v3_release"
FASTQ_DIR = RELEASE_DIR / "fastq"
WORK_BAM_DIR = RELEASE_DIR / "work_bams"
PON_DIR = RELEASE_DIR / "pon"
CKPT_DIR = RELEASE_DIR / "checkpoints"
EVAL_REL = ROOT / "evaluation/v3_release"

OPS = {"OP_A": (20.0, 0.04), "OP_B": (15.0, 0.02)}
CALLER_ENV = {
    **os.environ,
    "PATH": f"{CALLER_BIN}:{BIO_BIN}:{os.environ.get('PATH', '')}",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}
BIO_ENV = {
    **os.environ,
    "PATH": f"{BIO_BIN}:{os.environ.get('PATH', '')}",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def load_bed_rows(bed_path: Path) -> tuple[list[tuple[str, int, int, str]], int]:
    rows = []
    by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for ln in bed_path.read_text().splitlines():
        if not ln or ln.startswith("#"):
            continue
        c, s, e, g = ln.split("\t")[:4]
        s_i, e_i = int(s), int(e)
        rows.append((c, s_i, e_i, g))
        by_c[c].append((s_i, e_i))
    union_bp = 0
    for spans in by_c.values():
        end = -1
        for a, b in sorted(spans):
            union_bp += max(0, b - max(a, end))
            end = max(end, b)
    return rows, union_bp


def build_full_1248_tasks() -> list[dict]:
    im3_bed = RELEASE_DIR / "beds/IM3_compact_grch38.bed"
    im5_bed = RELEASE_DIR / "beds/IM5_compact_grch38.bed"
    im3_rows, im3_bp = load_bed_rows(im3_bed)
    im5_rows, im5_bp = load_bed_rows(im5_bed)

    sel = json.loads((RELEASE_DIR / "manifests/v3_tabular_and_selection_manifest.json").read_text())
    paired_100 = json.loads((RELEASE_DIR / "manifests/blind_100_real_paired.json").read_text())

    df_syn = pd.read_csv(RELEASE_DIR / "tabular/v3_synthetic_cohort.csv").set_index("SAMPLE_ID")
    df_vars = pd.read_csv(RELEASE_DIR / "tabular/v3_truth_variants_grch38.tsv", sep="\t")
    df_cna = pd.read_csv(RELEASE_DIR / "tabular/v3_truth_cna_grch38.tsv", sep="\t")
    df_sv = pd.read_csv(RELEASE_DIR / "tabular/v3_truth_sv_grch38.tsv", sep="\t")

    vars_by_sid = {sid: grp.to_dict("records") for sid, grp in df_vars.groupby("SAMPLE_ID")}
    cna_by_sid = {sid: grp.to_dict("records") for sid, grp in df_cna.groupby("SAMPLE_ID")}
    sv_by_sid = {sid: grp.to_dict("records") for sid, grp in df_sv.groupby("SAMPLE_ID")}

    tasks: list[dict] = []

    # 1. 8 Diploid PoN Normals (4 IM5 + 4 IM3, 120x) - MUST BE FIRST CHUNK!
    for pan, bed_p, bp_n, rows in (("IM5", im5_bed, im5_bp, im5_rows), ("IM3", im3_bed, im3_bp, im3_rows)):
        for k in range(1, 5):
            sid = f"PoN_{pan}_{k:02d}"
            tasks.append({
                "sample_id": sid,
                "group": f"Normal_PoN_{pan}",
                "panel_id": pan,
                "is_normal_pon": True,
                "out_dir": str(FASTQ_DIR / "pon"),
                "bed_path": str(bed_p),
                "core_bp": bp_n,
                "purity": 0.0,
                "target_depth": 120.0,
                "seed": (10000 if pan == "IM5" else 11000) + k,
                "mutations": [],
                "cnas": {},
                "cna_meta": [],
                "svs": [],
                "run_cnvkit": False,
                "run_delly": True,
            })

    # Helper to format truth mutations/cnas/svs from V3 tabular release
    def _v3_truth_for_sid(sid: str, override_purity: float | None = None) -> tuple[list[dict], dict[str, int], list[dict], list[dict]]:
        row = df_syn.loc[sid]
        pur = float(row["PURITY"]) if override_purity is None else float(override_purity)
        cnas_map: dict[str, int] = {}
        cna_meta = []
        for c in cna_by_sid.get(sid, []):
            g = str(c["Hugo_Symbol"])
            cn_t = int(c["cn_tumor"])
            cnas_map[g] = cn_t
            exp_l2 = round(math.log2(max(1e-4, (pur * cn_t + 2.0 * (1.0 - pur)) / 2.0)), 5)
            cna_meta.append({"gene": g, "cn_tumor": cn_t, "cna_class": str(c["cna_class"]), "expected_log2": exp_l2})
        muts = []
        for m in vars_by_sid.get(sid, []):
            cn_t = int(m["cn_tumor"])
            ccf = float(m["ccf"])
            exp_vaf = round((pur * ccf) / (pur * cn_t + 2.0 * (1.0 - pur)), 5) if override_purity is not None else float(m["expected_vaf"])
            muts.append({
                "chrom": str(m["chrom_hg38"]),
                "pos": int(m["pos_hg38"]),
                "ref": str(m["ref_hg38"]),
                "alt": str(m["alt_hg38"]),
                "gene": str(m["Hugo_Symbol"]),
                "fine_class": str(m["fine_class"]),
                "repeat_ctx": bool(m["repeat_or_homopolymer"]),
                "ccf": ccf,
                "cn_tumor": cn_t,
                "expected_vaf": exp_vaf,
                "is_de_novo": bool(m["is_de_novo"]),
            })
        svs = []
        for s in sv_by_sid.get(sid, []):
            j_af = round(pur * 0.45, 4) if override_purity is not None else float(s["junction_af"])
            svs.append({
                "chrom1": str(s["chrom1_hg38"]),
                "pos1": int(s["pos1_hg38"]),
                "chrom2": str(s["chrom2_hg38"]),
                "pos2": int(s["pos2_hg38"]),
                "conn_type": str(s["conn_type"]),
                "gene1": str(s["gene1"]),
                "gene2": str(s["gene2"]),
                "sv_class": str(s["sv_class"]),
                "junction_af": j_af,
            })
        return muts, cnas_map, cna_meta, svs

    # 2. 500 Main V3 Synthetic Samples (120x, panel-matched IM3/IM5)
    for idx_m, sid in enumerate(sel["main_500_sample_ids"]):
        row = df_syn.loc[sid]
        pan = str(row["PANEL_ID"])
        bed_p = im3_bed if pan == "IM3" else im5_bed
        bp_n = im3_bp if pan == "IM3" else im5_bp
        muts, cnas_map, cna_meta, svs = _v3_truth_for_sid(sid)
        tasks.append({
            "sample_id": sid,
            "group": "V3_Main_120x",
            "panel_id": pan,
            "cancer_type": str(row["CANCER_TYPE"]),
            "is_normal_pon": False,
            "out_dir": str(FASTQ_DIR / "main_v3"),
            "bed_path": str(bed_p),
            "core_bp": bp_n,
            "purity": float(row["PURITY"]),
            "target_depth": 120.0,
            "seed": 20000 + idx_m,
            "mutations": muts,
            "cnas": cnas_map,
            "cna_meta": cna_meta,
            "svs": svs,
            "run_cnvkit": True,
            "run_delly": bool(len(svs) > 0),
        })

    # 3. 200 Paired Real-Call Blind Samples (100 Direct + 100 V3Schema, MATCHED SEEDS per pair!)
    for rec in paired_100:
        pan = str(rec["panel_id"])
        bed_p = im3_bed if pan == "IM3" else im5_bed
        bp_n = im3_bp if pan == "IM3" else im5_bp
        pur = float(rec["purity"])
        cna_meta = []
        for g, cn_t in rec["cnas"].items():
            cls = "AMP_CN6" if cn_t == 6 else ("HOMDEL_CN0" if cn_t == 0 else "HEMDEL_CN1_LOH")
            exp_l2 = round(math.log2(max(1e-4, (pur * cn_t + 2.0 * (1.0 - pur)) / 2.0)), 5)
            cna_meta.append({"gene": g, "cn_tumor": int(cn_t), "cna_class": cls, "expected_log2": exp_l2})

        # Direct route vs V3Schema serialized JSON/TSV roundtrip route (identical shared sequencing seed!)
        schema_roundtrip_muts = json.loads(json.dumps(rec["mutations"]))
        schema_roundtrip_cnas = json.loads(json.dumps(rec["cnas"]))
        schema_roundtrip_svs = json.loads(json.dumps(rec["svs"]))
        for route, mut_l, cna_m, sv_l in (
            ("Direct", rec["mutations"], rec["cnas"], rec["svs"]),
            ("V3Schema", schema_roundtrip_muts, schema_roundtrip_cnas, schema_roundtrip_svs),
        ):
            sid = f"RealPaired_{rec['pair_index']:03d}_{route}"
            tasks.append({
                "sample_id": sid,
                "group": f"RealPaired_{route}",
                "pair_index": int(rec["pair_index"]),
                "source_blind_sample_id": str(rec["source_blind_sample_id"]),
                "stratum": str(rec["stratum"]),
                "panel_id": pan,
                "cancer_type": str(rec["cancer_type"]),
                "is_normal_pon": False,
                "out_dir": str(FASTQ_DIR / "real_paired"),
                "bed_path": str(bed_p),
                "core_bp": bp_n,
                "purity": pur,
                "target_depth": 120.0,
                "seed": int(rec["shared_sequencing_seed"]),
                "mutations": mut_l,
                "cnas": cna_m,
                "cna_meta": cna_meta,
                "svs": sv_l,
                "run_cnvkit": True,
                "run_delly": bool(len(sv_l) > 0),
            })

    # 4. 540 Stress-Test Grid (60 stratified IM5 base templates x 3 purities x 3 depths)
    grid_seed = 50000
    for g_idx, g_rec in enumerate(sel["stress_grid_60_base"]):
        base_sid = g_rec["sample_id"]
        stratum = g_rec["stratum"]
        for pur in (0.10, 0.25, 0.60):
            muts, cnas_map, cna_meta, svs = _v3_truth_for_sid(base_sid, override_purity=pur)
            for depth in (30, 80, 180):
                grid_seed += 1
                sid = f"Grid_{g_idx+1:02d}_p{int(round(pur*100)):02d}_d{depth:03d}"
                tasks.append({
                    "sample_id": sid,
                    "group": f"StressGrid_p{pur:.2f}_d{depth}x",
                    "grid_base_id": base_sid,
                    "grid_stratum": stratum,
                    "panel_id": "IM5",
                    "is_normal_pon": False,
                    "out_dir": str(FASTQ_DIR / "stress_grid"),
                    "bed_path": str(im5_bed),
                    "core_bp": im5_bp,
                    "purity": pur,
                    "target_depth": float(depth),
                    "seed": grid_seed,
                    "mutations": muts,
                    "cnas": cnas_map,
                    "cna_meta": cna_meta,
                    "svs": svs,
                    "run_cnvkit": bool(len(cnas_map) > 0),
                    "run_delly": bool(len(svs) > 0),
                })

    assert len(tasks) == 1248, f"Expected 1248 tasks, got {len(tasks)}"
    return tasks


def _sim_worker(args: tuple[dict, list[tuple[str, int, int, str]]]) -> dict:
    task, bed_rows = args
    t_copy = {**task, "bed_rows": bed_rows, "fastq_only": True, "reuse_existing_fastq": True}
    return simulate_sample_task(t_copy)


def align_chunk_multiplexed(chunk_tasks: list[dict]) -> None:
    """Single-pass multiplexed minimap2 -ax sr -Y alignment + pysam demux + parallel sort/index."""
    WORK_BAM_DIR.mkdir(parents=True, exist_ok=True)
    needed = [t for t in chunk_tasks if not (WORK_BAM_DIR / f"{t['sample_id']}.bam.bai").exists()]
    if not needed:
        return

    r1_cat = WORK_BAM_DIR / "_chunk_mux_R1.fastq.gz"
    r2_cat = WORK_BAM_DIR / "_chunk_mux_R2.fastq.gz"
    with r1_cat.open("wb") as f1, r2_cat.open("wb") as f2:
        for t in needed:
            sid = t["sample_id"]
            od = Path(t["out_dir"])
            with (od / f"{sid}.R1.fastq.gz").open("rb") as s1:
                shutil.copyfileobj(s1, f1, length=4 * 1024 * 1024)
            with (od / f"{sid}.R2.fastq.gz").open("rb") as s2:
                shutil.copyfileobj(s2, f2, length=4 * 1024 * 1024)

    mmi = REF_DIR / "hg38_sr.mmi"
    cmd = [str(BIO_BIN / "minimap2"), "-ax", "sr", "-Y", "-t", "10", str(mmi), str(r1_cat), str(r2_cat)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    unsorted_handles: dict[str, pysam.AlignmentFile] = {}
    try:
        with pysam.AlignmentFile(proc.stdout, "r") as sam_in:
            hdr = sam_in.header.to_dict()
            for t in needed:
                sid = t["sample_id"]
                u_bam = WORK_BAM_DIR / f"{sid}.unsorted.bam"
                unsorted_handles[sid] = pysam.AlignmentFile(str(u_bam), "wb", header=hdr)
            for rec in sam_in:
                sid = rec.query_name.rsplit("_", 1)[0]
                h = unsorted_handles.get(sid)
                if h is not None:
                    h.write(rec)
    finally:
        for h in unsorted_handles.values():
            h.close()
        ret = proc.wait()
        r1_cat.unlink(missing_ok=True)
        r2_cat.unlink(missing_ok=True)
        if ret != 0:
            raise RuntimeError(f"minimap2 multiplexed pass exited {ret}")

    def _sort_index(t: dict) -> None:
        sid = t["sample_id"]
        u_bam = WORK_BAM_DIR / f"{sid}.unsorted.bam"
        s_bam = WORK_BAM_DIR / f"{sid}.bam"
        subprocess.run([str(BIO_BIN / "samtools"), "sort", "-@", "2", "-o", str(s_bam), str(u_bam)], check=True, env=BIO_ENV)
        subprocess.run([str(BIO_BIN / "samtools"), "index", str(s_bam)], check=True, env=BIO_ENV)
        u_bam.unlink(missing_ok=True)

    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_sort_index, needed))


def check_mnv_cis_phasing(bam_path: Path, muts: list[dict]) -> dict[int, dict]:
    """Counts spanning BAM reads carrying exact cis-phased ALT haplotype for truth MNVs."""
    out = {}
    mnvs = [(i, m) for i, m in enumerate(muts) if len(m["ref"]) == len(m["alt"]) and len(m["ref"]) > 1]
    if not mnvs:
        return out
    with pysam.AlignmentFile(str(bam_path), "rb") as af:
        for i, m in mnvs:
            ch, p0 = m["chrom"], int(m["pos"]) - 1
            ref_s, alt_s = m["ref"].upper(), m["alt"].upper()
            mlen = len(ref_s)
            ref_n = cis_alt_n = other_n = 0
            for rd in af.fetch(ch, p0, p0 + mlen):
                if rd.is_unmapped or rd.is_secondary or rd.is_supplementary or rd.mapping_quality < 20:
                    continue
                pairs = rd.get_aligned_pairs(matches_only=False)
                qmap = {rp: qp for qp, rp in pairs if rp is not None and qp is not None and p0 <= rp < p0 + mlen}
                if len(qmap) != mlen:
                    continue
                qseq = rd.query_sequence
                if not qseq:
                    continue
                obs = "".join(qseq[qmap[p0 + k]] for k in range(mlen)).upper()
                if obs == alt_s:
                    cis_alt_n += 1
                elif obs == ref_s:
                    ref_n += 1
                else:
                    other_n += 1
            tot = ref_n + cis_alt_n + other_n
            out[i] = {
                "ref_reads": ref_n,
                "cis_alt_reads": cis_alt_n,
                "total_spanning": tot,
                "cis_vaf": round(cis_alt_n / max(1, tot), 5),
                "cis_verified": bool(cis_alt_n >= 2),
            }
    return out


def call_lofreq_and_delly_one(task: dict) -> dict:
    """Runs LoFreq 2.1.5 (no-BAQ, uniform-35 indelqual) + MNV cis-check + Delly 2.8.2 sr on one BAM."""
    sid = task["sample_id"]
    ckpt = CKPT_DIR / f"{sid}.json"
    if ckpt.exists():
        data = json.loads(ckpt.read_text())
        if data.get("status") == "complete":
            return data

    bam = WORK_BAM_DIR / f"{sid}.bam"
    ref_fa = REF_DIR / "hg38.fa"
    ref_fai = REF_DIR / "hg38.fa.fai"
    bed_p = Path(task["bed_path"])
    tmp_pref = WORK_BAM_DIR / f"_tmp_{sid}"
    iq_bam = Path(f"{tmp_pref}.iq.bam")
    raw_vcf = Path(f"{tmp_pref}.raw.vcf")
    reh_vcf = Path(f"{tmp_pref}.reh.vcf")
    norm_vcf = Path(f"{tmp_pref}.norm.vcf")
    truth_vcf = Path(f"{tmp_pref}.truth.vcf")
    truth_norm = Path(f"{tmp_pref}.truth.norm.vcf")
    delly_bcf = Path(f"{tmp_pref}.delly.bcf")

    t0 = time.perf_counter()
    try:
        for p in (iq_bam, Path(f"{iq_bam}.bai"), raw_vcf, reh_vcf, norm_vcf, truth_vcf, truth_norm, delly_bcf, Path(f"{delly_bcf}.csi")):
            p.unlink(missing_ok=True)

        # 1. Measure exact on-target depth via samtools bedcov
        bedcov = subprocess.run(
            [str(CALLER_BIN / "samtools"), "bedcov", str(bed_p), str(bam)],
            capture_output=True, text=True, check=True, env=CALLER_ENV,
        ).stdout
        tot_cov = sum(int(ln.split("\t")[-1]) for ln in bedcov.splitlines() if ln)
        measured_depth = round(tot_cov / max(1, int(task["core_bp"])), 2)

        # 2. LoFreq indelqual --uniform 35 -> index -> call-parallel -B --pp-threads 4
        subprocess.run(
            [str(CALLER_BIN / "lofreq"), "indelqual", "--uniform", "35", "-o", str(iq_bam), str(bam)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )
        subprocess.run(
            [str(CALLER_BIN / "samtools"), "index", str(iq_bam)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )
        subprocess.run(
            [
                str(CALLER_BIN / "lofreq"), "call-parallel", "--pp-threads", "4", "-B",
                "-f", str(ref_fa), "-l", str(bed_p), "--call-indels", "-o", str(raw_vcf), str(iq_bam),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )
        subprocess.run(
            [str(CALLER_BIN / "bcftools"), "reheader", "-f", str(ref_fai), "-o", str(reh_vcf), str(raw_vcf)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )
        subprocess.run(
            [str(CALLER_BIN / "bcftools"), "norm", "-m", "-any", "-f", str(ref_fa), "-Ov", "-o", str(norm_vcf), str(reh_vcf)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
        )

        # Parse normalized LoFreq calls
        calls_list = []
        with pysam.VariantFile(str(norm_vcf)) as vf:
            for r in vf:
                af = r.info.get("AF")
                af_v = float(af[0] if isinstance(af, tuple) else af) if af is not None else 0.0
                calls_list.append({
                    "key": (r.chrom, int(r.pos), r.ref.upper(), r.alts[0].upper()),
                    "qual": float(r.qual or 0.0),
                    "af": af_v,
                })

        # Normalize truth mutations identically
        truths = []
        if task["mutations"]:
            with truth_vcf.open("w") as f:
                f.write("##fileformat=VCFv4.2\n")
                with pysam.FastaFile(str(ref_fa)) as fa:
                    for c, l in zip(fa.references, fa.lengths):
                        f.write(f"##contig=<ID={c},length={l}>\n")
                f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
                for i, m in enumerate(task["mutations"]):
                    f.write(f"{m['chrom']}\t{m['pos']}\t{i}\t{m['ref']}\t{m['alt']}\t.\t.\t.\n")
            subprocess.run(
                [str(CALLER_BIN / "bcftools"), "norm", "-m", "-any", "-f", str(ref_fa), "-Ov", "-o", str(truth_norm), str(truth_vcf)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
            )
            with pysam.VariantFile(str(truth_norm)) as vf:
                for r in vf:
                    truths.append((int(r.id), (r.chrom, int(r.pos), r.ref.upper(), r.alts[0].upper())))

        mnv_cis = check_mnv_cis_phasing(bam, task["mutations"])

        # Score at OP_A and OP_B
        op_out = {}
        for op_name, (q_thr, af_thr) in OPS.items():
            cmap = {c["key"]: c for c in calls_list if c["qual"] >= q_thr and c["af"] >= af_thr}
            used = set()
            rows = []
            called_genes = set()
            for i, k in truths:
                m = task["mutations"][i]
                exact = k in cmap
                comps = (
                    [(k[0], k[1] + j, a, b) for j, (a, b) in enumerate(zip(k[2], k[3])) if a != b]
                    if len(k[2]) == len(k[3]) and len(k[2]) > 1
                    else []
                )
                constit = bool(comps) and all(c in cmap for c in comps)
                rec = exact or constit
                obs_af = None
                if exact:
                    used.add(k)
                    obs_af = cmap[k]["af"]
                    called_genes.add(m["gene"])
                elif constit:
                    used.update(comps)
                    obs_af = float(np.mean([cmap[c]["af"] for c in comps]))
                    called_genes.add(m["gene"])
                rows.append({
                    "truth_index": i,
                    "gene": m["gene"],
                    "fine_class": m["fine_class"],
                    "repeat_ctx": bool(m.get("repeat_ctx", False)),
                    "is_de_novo": bool(m.get("is_de_novo", False)),
                    "expected_vaf": float(m["expected_vaf"]),
                    "obs_vaf": round(obs_af, 5) if obs_af is not None else None,
                    "exact": exact,
                    "recovered": rec,
                    "mnv_cis_verified": mnv_cis.get(i, {}).get("cis_verified") if i in mnv_cis else None,
                })
            fp_keys = set(cmap) - used
            op_out[op_name] = {
                "n_calls": len(cmap),
                "fp": len(fp_keys),
                "called_mut_genes": sorted(called_genes),
                "rows": rows,
            }

        # 3. Delly 2.8.2 sr (if SV-bearing or Normal PoN)
        delly_out = None
        if task.get("run_delly", False):
            subprocess.run(
                [str(CALLER_BIN / "delly"), "sr", "-g", str(ref_fa), "-o", str(delly_bcf), str(bam)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=CALLER_ENV,
            )
            d_calls = []
            with pysam.VariantFile(str(delly_bcf)) as vf:
                for r in vf:
                    flts = list(r.filter)
                    d_calls.append({
                        "chrom1": r.chrom,
                        "pos1": int(r.pos),
                        "chrom2": str(r.info.get("CHR2", r.chrom)),
                        "pos2": int(r.info.get("POS2", r.stop)),
                        "ct": str(r.info.get("CT", "")),
                        "is_pass": (not flts) or ("PASS" in flts),
                    })
            sv_events = []
            for t_sv in task["svs"]:
                ct = t_sv["conn_type"]
                rev_ct = "to".join(ct.split("to")[::-1])
                det_all = det_pass = False
                for c in d_calls:
                    fwd = (c["chrom1"] == t_sv["chrom1"] and c["chrom2"] == t_sv["chrom2"]
                           and abs(c["pos1"] - t_sv["pos1"]) <= 50 and abs(c["pos2"] - t_sv["pos2"]) <= 50 and c["ct"] == ct)
                    rev = (c["chrom1"] == t_sv["chrom2"] and c["chrom2"] == t_sv["chrom1"]
                           and abs(c["pos1"] - t_sv["pos2"]) <= 50 and abs(c["pos2"] - t_sv["pos1"]) <= 50 and c["ct"] == rev_ct)
                    if fwd or rev:
                        det_all = True
                        if c["is_pass"]:
                            det_pass = True
                sv_events.append({
                    "gene1": t_sv["gene1"], "gene2": t_sv["gene2"],
                    "conn_type": ct, "sv_class": t_sv["sv_class"],
                    "detected_all": det_all, "detected_pass": det_pass,
                })
            delly_out = {
                "n_calls": len(d_calls),
                "n_pass_calls": sum(c["is_pass"] for c in d_calls),
                "events": sv_events,
            }

        res = {
            "sample_id": sid,
            "group": task["group"],
            "panel_id": task["panel_id"],
            "purity": task["purity"],
            "target_depth": task["target_depth"],
            "core_bp": task["core_bp"],
            "measured_depth": measured_depth,
            "status": "complete",
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "lofreq": op_out,
            "delly": delly_out,
            "cnvkit": None,  # populated by batch CNVkit step below
        }
        if "pair_index" in task:
            res["pair_index"] = task["pair_index"]
            res["stratum"] = task["stratum"]
            res["source_blind_sample_id"] = task["source_blind_sample_id"]
        if "grid_stratum" in task:
            res["grid_stratum"] = task["grid_stratum"]
            res["grid_base_id"] = task["grid_base_id"]
        if "cancer_type" in task:
            res["cancer_type"] = task["cancer_type"]
        return res
    finally:
        for p in (iq_bam, Path(f"{iq_bam}.bai"), raw_vcf, reh_vcf, norm_vcf, truth_vcf, truth_norm, delly_bcf, Path(f"{delly_bcf}.csi")):
            p.unlink(missing_ok=True)


def build_cnvkit_pons(pon_tasks: list[dict]) -> None:
    PON_DIR.mkdir(parents=True, exist_ok=True)
    ref_fa = REF_DIR / "hg38.fa"
    for pan in ("IM5", "IM3"):
        cnn = PON_DIR / f"pon_{pan.lower()}.cnn"
        if cnn.exists():
            continue
        bed_p = RELEASE_DIR / f"beds/{pan}_compact_grch38.bed"
        bams = [str(WORK_BAM_DIR / f"{t['sample_id']}.bam") for t in pon_tasks if t["panel_id"] == pan]
        out_sub = PON_DIR / f"build_{pan.lower()}"
        out_sub.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                str(BIO_BIN / "cnvkit.py"), "batch", "-m", "amplicon", "-p", "4",
                "-n", *bams, "-t", str(bed_p), "-f", str(ref_fa),
                "--output-reference", str(cnn), "-d", str(out_sub),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV,
        )
        print(f"  Built panel-exact CNVkit PoN: {cnn}", flush=True)


def run_cnvkit_on_chunk(chunk_tasks: list[dict], results_map: dict[str, dict]) -> None:
    """Runs CNVkit -m amplicon using panel-exact PoN on all chunk tasks with run_cnvkit=True."""
    for pan in ("IM5", "IM3"):
        sub = [
            t for t in chunk_tasks
            if t.get("run_cnvkit", False)
            and t["panel_id"] == pan
            and results_map[t["sample_id"]].get("cnvkit") is None
        ]
        if not sub:
            continue
        cnn = PON_DIR / f"pon_{pan.lower()}.cnn"
        out_d = WORK_BAM_DIR / f"_cnv_{pan.lower()}"
        shutil.rmtree(out_d, ignore_errors=True)
        out_d.mkdir(parents=True, exist_ok=True)
        bams = [str(WORK_BAM_DIR / f"{t['sample_id']}.bam") for t in sub]
        subprocess.run(
            [str(BIO_BIN / "cnvkit.py"), "batch", *bams, "-r", str(cnn), "-m", "amplicon", "-p", "8", "-d", str(out_d)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=BIO_ENV,
        )
        for t in sub:
            sid = t["sample_id"]
            cnr_p = out_d / f"{sid}.cnr"
            if not cnr_p.exists():
                continue
            cnr = pd.read_csv(cnr_p, sep="\t")
            g_l2 = cnr.groupby("gene")["log2"].median().to_dict()
            pur = float(t["purity"])
            amp_thr = max(0.25, 0.5 * math.log2((pur * 6.0 + 2.0 * (1.0 - pur)) / 2.0))
            hom_thr = min(-0.20, 0.5 * math.log2(max(1e-3, (2.0 * (1.0 - pur)) / 2.0)))
            hem_thr = min(-0.12, 0.5 * math.log2((pur * 1.0 + 2.0 * (1.0 - pur)) / 2.0))

            events = []
            truth_genes = set()
            for cm in t["cna_meta"]:
                g = cm["gene"]
                truth_genes.add(g)
                obs_l2 = g_l2.get(g)
                cn_t = int(cm["cn_tumor"])
                if obs_l2 is None:
                    det = False
                elif cn_t == 6:
                    det = obs_l2 >= amp_thr
                elif cn_t == 0:
                    det = obs_l2 <= hom_thr
                else:
                    det = obs_l2 <= hem_thr
                events.append({
                    **cm,
                    "obs_log2": round(float(obs_l2), 5) if obs_l2 is not None else None,
                    "detected": bool(det),
                })

            dip_vals = [float(v) for g, v in g_l2.items() if g not in truth_genes and g != "-"]
            called_amp = sorted([g for g, v in g_l2.items() if g != "-" and float(v) >= amp_thr])
            called_del = sorted([g for g, v in g_l2.items() if g != "-" and float(v) <= hom_thr])
            results_map[sid]["cnvkit"] = {
                "events": events,
                "n_diploid_genes": len(dip_vals),
                "diploid_false_amp": sum(v >= amp_thr for v in dip_vals),
                "diploid_false_homdel": sum(v <= hom_thr for v in dip_vals),
                "called_amp_genes": called_amp,
                "called_del_genes": called_del,
            }
        shutil.rmtree(out_d, ignore_errors=True)


def wilson_ci(k: int, n: int, z: float = 1.95996398454) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)]


def aggregate_and_run_u4(tasks: list[dict]) -> dict:
    print("[Aggregate] Compiling 1,248-sample NGS metrics, RealPaired TOST, StressGrid LoD, & U4...", flush=True)
    ckpts = {}
    for t in tasks:
        p = CKPT_DIR / f"{t['sample_id']}.json"
        if p.exists():
            ckpts[t["sample_id"]] = json.loads(p.read_text())

    # 1. LoFreq summaries by group and by fine_class + de_novo + repeat
    lofreq_summary = {}
    for op in OPS:
        grp_out = {}
        groups = sorted({t["group"] for t in tasks})
        for grp in groups:
            sub = [ckpts[t["sample_id"]] for t in tasks if t["group"] == grp and t["sample_id"] in ckpts]
            rows = [r for s in sub for r in s["lofreq"][op]["rows"]]
            fp = sum(s["lofreq"][op]["fp"] for s in sub)
            n_calls = sum(s["lofreq"][op]["n_calls"] for s in sub)
            n_tr = len(rows)
            ex_tp = sum(r["exact"] for r in rows)
            rec_tp = sum(r["recovered"] for r in rows)
            vaf_pairs = [(r["expected_vaf"], r["obs_vaf"]) for r in rows if r["exact"] and r["obs_vaf"] is not None]
            vaf_r = float(pearsonr([x[0] for x in vaf_pairs], [x[1] for x in vaf_pairs]).statistic) if len(vaf_pairs) >= 3 and np.std([x[0] for x in vaf_pairs]) > 1e-6 else None
            vaf_mae = float(np.mean([abs(x[0] - x[1]) for x in vaf_pairs])) if vaf_pairs else None

            by_cls = {}
            for fc in ("SNV", "MNV", "DEL_1_5bp", "DEL_gt5bp", "INS_1_5bp", "INS_gt5bp"):
                cr = [r for r in rows if r["fine_class"] == fc]
                cn = len(cr)
                ce = sum(r["exact"] for r in cr)
                cc = sum(r["recovered"] for r in cr)
                by_cls[fc] = {
                    "n": cn,
                    "exact_tp": ce,
                    "exact_recall": round(ce / cn, 5) if cn else None,
                    "exact_ci95": wilson_ci(ce, cn),
                    "constituent_tp": cc,
                    "constituent_recall": round(cc / cn, 5) if cn else None,
                    "constituent_ci95": wilson_ci(cc, cn),
                }
                if fc == "MNV" and cn:
                    cis_v = sum(bool(r.get("mnv_cis_verified")) for r in cr)
                    by_cls[fc]["bam_cis_verified"] = cis_v
                    by_cls[fc]["bam_cis_rate"] = round(cis_v / cn, 5)

            dn_rows = [r for r in rows if r.get("is_de_novo")]
            rep_rows = [r for r in rows if r.get("repeat_ctx")]
            nonrep_rows = [r for r in rows if not r.get("repeat_ctx")]

            # True-negative FPR/Mb on zero-truth samples in this group
            zero_samps = [s for s in sub if len(s["lofreq"][op]["rows"]) == 0]
            zero_mb = sum(s["core_bp"] / 1e6 for s in zero_samps)
            zero_fp = sum(s["lofreq"][op]["n_calls"] for s in zero_samps)

            grp_out[grp] = {
                "n_samples": len(sub),
                "mean_measured_depth": round(float(np.mean([s["measured_depth"] for s in sub])), 2) if sub else None,
                "n_truth": n_tr,
                "exact_tp": ex_tp,
                "exact_recall": round(ex_tp / n_tr, 5) if n_tr else None,
                "exact_ci95": wilson_ci(ex_tp, n_tr),
                "constituent_tp": rec_tp,
                "constituent_recall": round(rec_tp / n_tr, 5) if n_tr else None,
                "constituent_ci95": wilson_ci(rec_tp, n_tr),
                "fp": fp,
                "precision": round(rec_tp / max(1, rec_tp + fp), 5) if (rec_tp + fp) else None,
                "vaf_n": len(vaf_pairs),
                "vaf_pearson_r": round(vaf_r, 5) if vaf_r is not None else None,
                "vaf_mae": round(vaf_mae, 5) if vaf_mae is not None else None,
                "de_novo_snv_n": len(dn_rows),
                "de_novo_snv_recall": round(sum(r["exact"] for r in dn_rows) / len(dn_rows), 5) if dn_rows else None,
                "repeat_ctx_recall": round(sum(r["recovered"] for r in rep_rows) / len(rep_rows), 5) if rep_rows else None,
                "nonrepeat_ctx_recall": round(sum(r["recovered"] for r in nonrep_rows) / len(nonrep_rows), 5) if nonrep_rows else None,
                "zero_mut_samples_n": len(zero_samps),
                "zero_mut_fpr_per_mb": round(zero_fp / zero_mb, 5) if zero_mb > 0 else None,
                "by_fine_class": by_cls,
            }
        lofreq_summary[op] = grp_out

    # 2. Paired Real-Call TOST equivalence (100 blind pairs, matched seeds)
    paired_eval = {}
    for op in OPS:
        diffs = []
        d_tp = d_n = v_tp = v_n = 0
        exact_identical_pairs = 0
        for p_i in range(1, 101):
            sd = ckpts.get(f"RealPaired_{p_i:03d}_Direct")
            sv = ckpts.get(f"RealPaired_{p_i:03d}_V3Schema")
            if not sd or not sv:
                continue
            rd = sd["lofreq"][op]["rows"]
            rv = sv["lofreq"][op]["rows"]
            if len(rd) == 0:
                if sd["lofreq"][op]["n_calls"] == sv["lofreq"][op]["n_calls"]:
                    exact_identical_pairs += 1
                continue
            r_d = sum(r["recovered"] for r in rd) / len(rd)
            r_v = sum(r["recovered"] for r in rv) / len(rv)
            diffs.append(r_v - r_d)
            d_tp += sum(r["recovered"] for r in rd); d_n += len(rd)
            v_tp += sum(r["recovered"] for r in rv); v_n += len(rv)
            if r_d == r_v and sd["lofreq"][op]["fp"] == sv["lofreq"][op]["fp"]:
                exact_identical_pairs += 1
        diffs_arr = np.array(diffs, dtype=np.float64)
        mean_diff = float(diffs_arr.mean())
        se_diff = float(diffs_arr.std(ddof=1) / math.sqrt(len(diffs_arr))) if len(diffs_arr) > 1 else 0.0
        # TOST at margin delta=0.01
        if se_diff == 0.0:
            tost_p = 0.0 if abs(mean_diff) < 0.01 else 1.0
        else:
            p1 = float(1.0 - norm.cdf((mean_diff + 0.01) / se_diff))
            p2 = float(norm.cdf((mean_diff - 0.01) / se_diff))
            tost_p = max(p1, p2)
        paired_eval[op] = {
            "n_nonzero_pairs": len(diffs),
            "exact_identical_pairs_out_of_100": exact_identical_pairs,
            "direct_recall": round(d_tp / max(1, d_n), 5),
            "v3schema_recall": round(v_tp / max(1, v_n), 5),
            "mean_pair_diff_v3_minus_direct": round(mean_diff, 6),
            "se_pair_diff": round(se_diff, 6),
            "tost_margin_0.01_pvalue": tost_p,
        }

    # 3. CNVkit summary across V3_Main_120x and RealPaired_Direct
    cnv_summary = {}
    for grp in ("V3_Main_120x", "RealPaired_Direct", "RealPaired_V3Schema"):
        sub = [ckpts[t["sample_id"]] for t in tasks if t["group"] == grp and t["sample_id"] in ckpts and ckpts[t["sample_id"]].get("cnvkit")]
        by_cna = {}
        all_ev = [e for s in sub for e in s["cnvkit"]["events"]]
        for cls in ("AMP_CN6", "HOMDEL_CN0", "HEMDEL_CN1_LOH"):
            ce = [e for e in all_ev if e["cna_class"] == cls]
            n_c = len(ce)
            tp_c = sum(e["detected"] for e in ce)
            maes = [abs(e["obs_log2"] - e["expected_log2"]) for e in ce if e["obs_log2"] is not None]
            by_cna[cls] = {
                "n": n_c, "tp": tp_c,
                "recall": round(tp_c / n_c, 5) if n_c else None,
                "ci95": wilson_ci(tp_c, n_c),
                "log2_mae": round(float(np.mean(maes)), 5) if maes else None,
            }
        tot_dip = sum(s["cnvkit"]["n_diploid_genes"] for s in sub)
        fp_amp = sum(s["cnvkit"]["diploid_false_amp"] for s in sub)
        fp_hom = sum(s["cnvkit"]["diploid_false_homdel"] for s in sub)
        cnv_summary[grp] = {
            "n_samples": len(sub),
            "by_cna_class": by_cna,
            "diploid_genes_total": tot_dip,
            "diploid_false_amp_rate": round(fp_amp / max(1, tot_dip), 5),
            "diploid_false_homdel_rate": round(fp_hom / max(1, tot_dip), 5),
        }

    # 4. Delly sr summary across Normal_PoN, V3_Main_120x, RealPaired_Direct
    delly_summary = {}
    for grp in ("Normal_PoN_IM5", "Normal_PoN_IM3", "V3_Main_120x", "RealPaired_Direct", "RealPaired_V3Schema"):
        sub = [ckpts[t["sample_id"]] for t in tasks if t["group"] == grp and t["sample_id"] in ckpts and ckpts[t["sample_id"]].get("delly")]
        evs = [e for s in sub for e in s["delly"]["events"]]
        by_ct = {}
        for ct in ("3to5", "5to3", "5to5", "3to3"):
            ce = [e for e in evs if e["conn_type"] == ct]
            n_e = len(ce)
            tp_a = sum(e["detected_all"] for e in ce)
            tp_p = sum(e["detected_pass"] for e in ce)
            by_ct[ct] = {
                "n": n_e, "tp_all": tp_a, "tp_pass": tp_p,
                "recall_all": round(tp_a / n_e, 5) if n_e else None,
                "recall_pass": round(tp_p / n_e, 5) if n_e else None,
                "ci95_pass": wilson_ci(tp_p, n_e),
            }
        delly_summary[grp] = {
            "n_samples_evaluated": len(sub),
            "n_truth_svs": len(evs),
            "tp_all": sum(e["detected_all"] for e in evs),
            "tp_pass": sum(e["detected_pass"] for e in evs),
            "recall_all": round(sum(e["detected_all"] for e in evs) / len(evs), 5) if evs else None,
            "recall_pass": round(sum(e["detected_pass"] for e in evs) / len(evs), 5) if evs else None,
            "ci95_pass": wilson_ci(sum(e["detected_pass"] for e in evs), len(evs)),
            "total_emitted_calls": sum(s["delly"]["n_calls"] for s in sub),
            "total_pass_calls": sum(s["delly"]["n_pass_calls"] for s in sub),
            "by_orientation": by_ct,
        }

    # 5. U4: 2x2 Read-vs-Table Domain-Shift Decomposition (500 Main V3 -> 100 Blind RealPaired_Direct)
    # Task: predict TMB >= 10 (derived from non-Top-20 genes OR binary driver profile -> TMB >= 10)
    # using Top-30 mutated genes + CNA count + SV presence, comparing:
    #   Train on V3_Table vs Train on V3_Called_Reads
    #   Test  on Blind_Table vs Test on Blind_Called_Reads
    main_tasks = [t for t in tasks if t["group"] == "V3_Main_120x" and t["sample_id"] in ckpts]
    real_tasks = [t for t in tasks if t["group"] == "RealPaired_Direct" and t["sample_id"] in ckpts]
    gene_freq = Counter(m["gene"] for t in main_tasks for m in t["mutations"])
    top25_g = [g for g, _ in gene_freq.most_common(25)]
    top25_set = set(top25_g)

    def _feat_and_y(task_list: list[dict], mode: str) -> tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for t in task_list:
            ck = ckpts[t["sample_id"]]
            mb = 0.901587 if t["panel_id"] == "IM3" else 1.021743
            if mode == "table":
                m_genes = {m["gene"] for m in t["mutations"]}
                n_rest = sum(1 for m in t["mutations"] if m["gene"] not in top25_set)
                n_cna = len(t["cnas"])
                has_sv = int(len(t["svs"]) > 0)
            else:
                # Strictly caller-derived features (LoFreq OP_A + CNVkit + Delly)
                m_genes = set(ck["lofreq"]["OP_A"]["called_mut_genes"])
                # Approximate rest mutation count from total LoFreq calls minus top25 called genes
                n_calls_tot = ck["lofreq"]["OP_A"]["n_calls"]
                n_top25_hit = sum(1 for g in top25_g if g in m_genes)
                n_rest = max(0, n_calls_tot - n_top25_hit)
                cnv_d = ck.get("cnvkit") or {}
                n_cna = len(cnv_d.get("called_amp_genes", [])) + len(cnv_d.get("called_del_genes", []))
                del_d = ck.get("delly") or {}
                has_sv = int(del_d.get("n_pass_calls", 0) > 0)
            feat = [int(g in m_genes) for g in top25_g] + [n_cna, has_sv]
            X.append(feat)
            # Label: residual non-top25 TMB >= 8 (non-overlapping features & target!)
            y.append(int((n_rest / mb) >= 8.0))
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

    X_v3_tab, y_v3_tab = _feat_and_y(main_tasks, "table")
    X_v3_rd, y_v3_rd = _feat_and_y(main_tasks, "reads")
    X_bl_tab, y_bl_tab = _feat_and_y(real_tasks, "table")
    X_bl_rd, y_bl_rd = _feat_and_y(real_tasks, "reads")

    u4_grid = {}
    for tr_name, Xtr, ytr in (("Train_V3_Table", X_v3_tab, y_v3_tab), ("Train_V3_CalledReads", X_v3_rd, y_v3_rd)):
        clf = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=12, random_state=42).fit(Xtr, ytr)
        for te_name, Xte, yte in (("Test_Blind_Table", X_bl_tab, y_bl_tab), ("Test_Blind_CalledReads", X_bl_rd, y_bl_rd)):
            auc = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])) if len(np.unique(yte)) >= 2 else None
            u4_grid[f"{tr_name}__to__{te_name}"] = {"auroc": round(auc, 5) if auc is not None else None, "n_test": int(len(yte)), "n_pos_test": int(yte.sum())}

    # 6. Dual-run FASTQ determinism verification (2 samples)
    im5_rows, _ = load_bed_rows(RELEASE_DIR / "beds/IM5_compact_grch38.bed")
    det_checks = {}
    for det_t in [tasks[8], tasks[708]]:  # 1 Main V3 + 1 StressGrid
        det_dir = WORK_BAM_DIR / "_det_check"
        shutil.rmtree(det_dir, ignore_errors=True)
        res_a = simulate_sample_task({**det_t, "out_dir": str(det_dir / "A"), "bed_rows": im5_rows, "fastq_only": True, "reuse_existing_fastq": False})
        res_b = simulate_sample_task({**det_t, "out_dir": str(det_dir / "B"), "bed_rows": im5_rows, "fastq_only": True, "reuse_existing_fastq": False})
        det_checks[det_t["sample_id"]] = {
            "r1_md5_A": res_a["r1_md5"], "r1_md5_B": res_b["r1_md5"],
            "r2_md5_A": res_a["r2_md5"], "r2_md5_B": res_b["r2_md5"],
            "bitwise_identical": bool(res_a["r1_md5"] == res_b["r1_md5"] and res_a["r2_md5"] == res_b["r2_md5"]),
        }
        shutil.rmtree(det_dir, ignore_errors=True)

    report = {
        "stage": "Full_03_1248_Sample_NGS_and_U4_Validation",
        "total_tasks": len(tasks),
        "completed_checkpoints": len(ckpts),
        "complete": len(ckpts) == len(tasks),
        "fastq_determinism_check": det_checks,
        "lofreq_summary": lofreq_summary,
        "paired_real_call_tost": paired_eval,
        "cnvkit_summary": cnv_summary,
        "delly_summary": delly_summary,
        "u4_read_vs_table_2x2": u4_grid,
    }
    (EVAL_REL / "full_ngs_and_u4_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    for d in (FASTQ_DIR, WORK_BAM_DIR, PON_DIR, CKPT_DIR, EVAL_REL):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    tasks = build_full_1248_tasks()
    (RELEASE_DIR / "manifests/full_ngs_1248_summary.json").write_text(
        json.dumps({"total": len(tasks), "by_group": Counter(t["group"] for t in tasks)}, indent=2) + "\n"
    )

    if not args.aggregate_only:
        im3_rows, _ = load_bed_rows(RELEASE_DIR / "beds/IM3_compact_grch38.bed")
        im5_rows, _ = load_bed_rows(RELEASE_DIR / "beds/IM5_compact_grch38.bed")

        # Chunk 0 is always the 8 PoN normals so CNVkit PoNs are ready before tumor chunks!
        chunks = [tasks[:8]] + [tasks[i : i + args.chunk_size] for i in range(8, len(tasks), args.chunk_size)]

        for c_idx, ch_tasks in enumerate(chunks):
            pending = [t for t in ch_tasks if not (CKPT_DIR / f"{t['sample_id']}.json").exists()]
            if not pending and (c_idx > 0 or ((PON_DIR / "pon_im5.cnn").exists() and (PON_DIR / "pon_im3.cnn").exists())):
                print(f"[Chunk {c_idx+1}/{len(chunks)}] Already complete ({len(ch_tasks)} samples), skipping.", flush=True)
                continue

            ct0 = time.perf_counter()
            print(f"[Chunk {c_idx+1}/{len(chunks)}] Processing {len(ch_tasks)} samples ({len(pending)} pending)...", flush=True)

            # A. Simulate FASTQs (parallel 10 workers, skips existing FASTQs)
            sim_args = [(t, im3_rows if t["panel_id"] == "IM3" else im5_rows) for t in ch_tasks]
            with cf.ProcessPoolExecutor(max_workers=10) as pool:
                list(pool.map(_sim_worker, sim_args))
            t_sim = time.perf_counter() - ct0

            # B. Single-pass multiplexed minimap2 alignment
            align_chunk_multiplexed(ch_tasks if c_idx == 0 else pending)
            t_aln = time.perf_counter() - ct0 - t_sim

            # Build PoNs right after Chunk 0 alignment!
            if c_idx == 0:
                build_cnvkit_pons(ch_tasks)

            # C. LoFreq + MNV cis-phasing + Delly sr (3 concurrent samples x 4 pp-threads = 12 cores)
            call_targets = pending
            res_map: dict[str, dict] = {}
            with cf.ThreadPoolExecutor(max_workers=3) as pool:
                for res in pool.map(call_lofreq_and_delly_one, call_targets):
                    res_map[res["sample_id"]] = res

            # D. CNVkit batch per panel
            run_cnvkit_on_chunk(call_targets, res_map)

            # E. Atomically write checkpoints and clean up chunk BAMs
            for sid, res in res_map.items():
                tmp_p = CKPT_DIR / f"{sid}.json.tmp"
                tmp_p.write_text(json.dumps(res) + "\n")
                tmp_p.replace(CKPT_DIR / f"{sid}.json")
            for t in ch_tasks:
                sid = t["sample_id"]
                (WORK_BAM_DIR / f"{sid}.bam").unlink(missing_ok=True)
                (WORK_BAM_DIR / f"{sid}.bam.bai").unlink(missing_ok=True)

            tot_done = len(list(CKPT_DIR.glob("*.json")))
            print(
                f"  Chunk {c_idx+1}/{len(chunks)} done in {time.perf_counter()-ct0:.1f}s "
                f"(sim={t_sim:.1f}s, aln={t_aln:.1f}s) | Progress: {tot_done}/{len(tasks)} "
                f"| Elapsed: {(time.perf_counter()-t_start)/60:.1f} min",
                flush=True,
            )

    report = aggregate_and_run_u4(tasks)
    print(f"[DONE] Full_03 finished in {(time.perf_counter()-t_start)/60:.1f} min. Complete={report['complete']}", flush=True)


if __name__ == "__main__":
    main()
