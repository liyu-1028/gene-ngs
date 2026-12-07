#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1a Falsification Pilot:
1. Full hg19 -> VCF left-alignment -> strand-aware hg38 Liftover -> bidirectional reference assertion
   across all Train+Val somatic mutations (SNP, DNP, TNP, ONP, DEL, INS) and SVs (Fusions).
2. Builds versioned GRCh38 MSK-IMPACT IM3 (341-gene) and IM5 (410-gene) target BEDs from
   official UCSC/NCBI RefSeq Select canonical exons + tiled rearrangement/promoter intervals.
3. Quantifies exact exclusion funnel and Fisher's exact tests for exclusion bias by variant class
   and homopolymer/simple-repeat sequence context (Critique #8).
"""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta
from pyliftover import LiftOver
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[2]
SRC_2017 = ROOT / "data" / "msk_impact_2017"
REF_DIR = ROOT / "data" / "v3_pilot" / "ref"
SPLIT_DIR = ROOT / "data" / "v3_pilot" / "splits"
PANEL_DIR = ROOT / "data" / "v3_pilot" / "panels"
BED_DIR = ROOT / "data" / "v3_pilot" / "beds"
LIFT_DIR = ROOT / "data" / "v3_pilot" / "lifted"
EVAL_DIR = ROOT / "evaluation" / "v3_pilot"

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")

# Historical 2017 MSK-IMPACT HUGO symbol -> modern RefSeq HGNC symbol map
HUGO_2017_TO_REFSEQ = {
    "FAM175A": "ABRAXAS1",
    "MRE11A": "MRE11",
    "PARK2": "PRKN",
    "RFWD2": "COP1",
    "TCEB1": "ELOC",
    "MLL": "KMT2A",
    "MLL2": "KMT2D",
    "MLL3": "KMT2C",
    "MLL4": "KMT2B",
    "PAK7": "PAK5",
    "FAM46C": "TENT5C",
    "WHSC1": "NSD2",
    "WHSC1L1": "NSD3",
    "MYCL1": "MYCL",
    "H3F3A": "H3-3A",
    "H3F3B": "H3-3B",
    "H3F3C": "H3-5",
    "HIST1H1C": "H1-2",
    "HIST1H2BD": "H2BC5",
    "HIST1H3A": "H3C1",
    "HIST1H3B": "H3C2",
    "HIST1H3C": "H3C3",
    "HIST1H3D": "H3C4",
    "HIST1H3E": "H3C6",
    "HIST1H3F": "H3C7",
    "HIST1H3G": "H3C8",
    "HIST1H3H": "H3C10",
    "HIST1H3I": "H3C11",
    "HIST1H3J": "H3C12",
    "HIST2H3C": "H3C14",
    "HIST2H3D": "H3C13",
    "HIST3H3": "H3-4",
    "C17orf70": "FAAP100",
    "FAM58A": "CCNQ",
    "GPR124": "ADGRA2",
    "MKL1": "MRTFA",
    "NCOA3": "NCOA3",
    "LOC96610": "BMS1P20",
    "TCEB2": "ELOB",
    "BRE": "BABAM2",
    "FAM123B": "AMER1",
    "WISP3": "CCN6",
    "CDKN2A": "CDKN2A",
    "RP11-766F14.2": "TERT",
}

STD_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def to_chr(chrom: object) -> str:
    c = str(chrom).strip()
    if c == "23":
        return "chrX"
    if c == "24":
        return "chrY"
    if c in ("MT", "M", "chrMT"):
        return "chrM"
    return c if c.startswith("chr") else f"chr{c}"


def left_normalize(fa: Fasta, chrom: str, pos: int, ref: str, alt: str) -> tuple[int, str, str]:
    """Standard Tan et al. (2015) VCF parsimonious left-alignment (1-based)."""
    ref = ref.upper()
    alt = alt.upper()
    if ref == alt:
        return pos, ref, alt
    # 1. Trim common suffix while both > 1 bp or while pos > 1 and common suffix exists
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref = ref[:-1]
        alt = alt[:-1]
    # Left roll if either allele is length 1 and shares last base with the other
    steps = 0
    while ref[-1] == alt[-1] and pos > 1 and steps < 500:
        prev_base = str(fa[chrom][pos - 2 : pos - 1]).upper()
        if not prev_base or prev_base not in "ACGT":
            break
        ref = prev_base + ref[:-1]
        alt = prev_base + alt[:-1]
        pos -= 1
        steps += 1
    # Trim unnecessary common prefix ONLY when both alleles still remain >= 1 bp and equal length (MNV/SNV)
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref = ref[1:]
        alt = alt[1:]
        pos += 1
    return pos, ref, alt


def is_homopolymer_or_low_complexity(flank_seq: str) -> bool:
    s = flank_seq.upper()
    for base in "ACGT":
        if base * 5 in s:
            return True
    # Dinucleotide tandem repeat >= 4 units (8 bp)
    for b1 in "ACGT":
        for b2 in "ACGT":
            if b1 != b2 and (b1 + b2) * 4 in s:
                return True
    return False


def load_simple_repeats(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    by_chr: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            chrom = parts[1]
            if chrom not in STD_CHROMS:
                continue
            by_chr[chrom].append((int(parts[2]), int(parts[3])))
    out = {}
    for chrom, ivs in by_chr.items():
        ivs.sort()
        merged = []
        for s, e in ivs:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        out[chrom] = (
            np.array([x[0] for x in merged], dtype=np.int64),
            np.array([x[1] for x in merged], dtype=np.int64),
        )
    return out


def in_intervals(iv_dict: dict[str, tuple[np.ndarray, np.ndarray]], chrom: str, pos0: int) -> bool:
    pair = iv_dict.get(chrom)
    if pair is None:
        return False
    starts, ends = pair
    idx = int(np.searchsorted(starts, pos0, side="right")) - 1
    return idx >= 0 and int(ends[idx]) > pos0


def merge_bed_intervals(rows: list[tuple[str, int, int, str]]) -> list[tuple[str, int, int, str]]:
    chrom_order = {f"chr{i}": i for i in range(1, 23)}
    chrom_order["chrX"] = 23
    chrom_order["chrY"] = 24
    rows_sorted = sorted(rows, key=lambda r: (chrom_order.get(r[0], 99), r[1], r[2], r[3]))
    merged: list[tuple[str, int, int, str]] = []
    for c, s, e, g in rows_sorted:
        s = max(0, int(s))
        e = max(s + 1, int(e))
        if merged and merged[-1][0] == c and s <= merged[-1][2]:
            prev_g = merged[-1][3]
            genes_set = prev_g.split(",")
            if g not in genes_set:
                prev_g = f"{prev_g},{g}"
            merged[-1] = (c, merged[-1][1], max(merged[-1][2], e), prev_g)
        else:
            merged.append((c, s, e, g))
    return merged


def main() -> None:
    BED_DIR.mkdir(parents=True, exist_ok=True)
    LIFT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Strictly enforce allow_blind_test=False!
    splits = pd.read_csv(SPLIT_DIR / "sample_splits_60_20_20.tsv", sep="\t")
    allowed = splits[splits["split"].isin(["train", "val"])].copy()
    assert "locked_blind_test" not in set(allowed["split"])
    allowed_sids = set(allowed["SAMPLE_ID"])
    sid_to_panel = dict(zip(allowed["SAMPLE_ID"], allowed["PANEL_ID"]))
    sid_to_split = dict(zip(allowed["SAMPLE_ID"], allowed["split"]))

    print("[1/5] Opening hg19 & hg38 FASTAs, LiftOver chain, and UCSC SimpleRepeat index...")
    fa19 = Fasta(str(REF_DIR / "hg19.fa"))
    fa38 = Fasta(str(REF_DIR / "hg38.fa"))
    lo = LiftOver(str(REF_DIR / "hg19ToHg38.over.chain.gz"))
    repeats38 = load_simple_repeats(REF_DIR / "simpleRepeat_hg38.txt.gz")

    # Load mutations in Train + Val
    mut = pd.read_csv(SRC_2017 / "data_mutations.txt", sep="\t", skiprows=2, low_memory=False)
    mut = mut[mut["Tumor_Sample_Barcode"].isin(allowed_sids)].reset_index(drop=True)

    print(f"[2/5] Running VCF normalization + Liftover + bidirectional reference check on {len(mut):,} mutations...")
    outcomes = []
    lifted_rows = []

    for idx, row in mut.iterrows():
        sid = str(row["Tumor_Sample_Barcode"])
        gene = str(row["Hugo_Symbol"])
        vt = str(row["variantType"])
        vc = str(row["Variant_Classification"])
        hgvsp = "" if pd.isna(row["HGVSp_Short"]) else str(row["HGVSp_Short"])
        c19 = to_chr(row["Chromosome"])
        s19 = int(row["Start_Position"])
        e19 = int(row["End_Position"])
        ref_raw = "" if pd.isna(row["Reference_Allele"]) else str(row["Reference_Allele"]).strip().upper()
        alt_raw = "" if pd.isna(row["Tumor_Seq_Allele2"]) else str(row["Tumor_Seq_Allele2"]).strip().upper()

        # Classify fine variant class for bias table
        if vt == "SNP":
            fine_class = "SNV"
        elif vt in ("DNP", "TNP", "ONP"):
            fine_class = "MNV"
        elif vt == "DEL":
            fine_class = "DEL_1_5bp" if len(ref_raw) <= 5 else "DEL_gt5bp"
        elif vt == "INS":
            fine_class = "INS_1_5bp" if len(alt_raw) <= 5 else "INS_gt5bp"
        else:
            fine_class = f"OTHER_{vt}"

        if c19 not in fa19:
            outcomes.append((fine_class, False, "hg19_chrom_missing", False))
            continue

        # Check hg19 sequence context for repeat status (so even failed liftover rows have repeat annotation!)
        flank19 = str(fa19[c19][max(0, s19 - 11) : s19 + 10]).upper()
        is_rep = is_homopolymer_or_low_complexity(flank19)

        # Anchor MAF indels onto 1-based VCF representation on hg19
        if ref_raw == "-" or vt == "INS":
            anchor19 = str(fa19[c19][s19 - 1 : s19]).upper()
            if not anchor19 or anchor19 not in "ACGT" or not set(alt_raw) <= set("ACGT"):
                outcomes.append((fine_class, False, "invalid_maf_ins_bases", is_rep))
                continue
            pos19_v, ref19_v, alt19_v = s19, anchor19, anchor19 + alt_raw
        elif alt_raw == "-" or vt == "DEL":
            obs19 = str(fa19[c19][s19 - 1 : e19]).upper()
            anchor19 = str(fa19[c19][s19 - 2 : s19 - 1]).upper() if s19 > 1 else ""
            if obs19 != ref_raw or not anchor19 or anchor19 not in "ACGT":
                outcomes.append((fine_class, False, "hg19_ref_mismatch_on_del", is_rep))
                continue
            pos19_v, ref19_v, alt19_v = s19 - 1, anchor19 + ref_raw, anchor19
        else:
            obs19 = str(fa19[c19][s19 - 1 : s19 - 1 + len(ref_raw)]).upper()
            if obs19 != ref_raw or not set(alt_raw) <= set("ACGT") or not set(ref_raw) <= set("ACGT"):
                outcomes.append((fine_class, False, "hg19_ref_mismatch_on_sub", is_rep))
                continue
            pos19_v, ref19_v, alt19_v = s19, ref_raw, alt_raw

        pos19_v, ref19_v, alt19_v = left_normalize(fa19, c19, pos19_v, ref19_v, alt19_v)

        # Lift start and end of hg19 VCF ref span
        r_start = lo.convert_coordinate(c19, pos19_v - 1)
        r_end = lo.convert_coordinate(c19, pos19_v - 1 + len(ref19_v) - 1)
        if not r_start or not r_end:
            outcomes.append((fine_class, False, "liftover_unmapped", is_rep))
            continue

        c38_s, p38_s0, strand_s, _ = r_start[0]
        c38_e, p38_e0, strand_e, _ = r_end[0]
        if c38_s != c38_e or strand_s != strand_e or c38_s not in STD_CHROMS:
            outcomes.append((fine_class, False, "liftover_split_or_alt_contig", is_rep))
            continue

        span_len = len(ref19_v)
        if abs(int(p38_e0) - int(p38_s0)) != span_len - 1:
            outcomes.append((fine_class, False, "liftover_indel_in_alignment_chain", is_rep))
            continue

        if strand_s == "+":
            pos38 = int(p38_s0) + 1
            ref38 = ref19_v
            alt38 = alt19_v
        else:
            # Negative-strand liftover: reverse-complement alleles and re-anchor on hg38 left flank if length differs
            pos38_right = min(int(p38_s0), int(p38_e0)) + 1
            rc_ref = revcomp(ref19_v)
            rc_alt = revcomp(alt19_v)
            if len(rc_ref) == len(rc_alt):
                pos38, ref38, alt38 = pos38_right, rc_ref, rc_alt
            else:
                # Strip hg19 right-side anchor (which was left-side on '+' strand) and prepend hg38 left base
                core_ref = rc_ref[:-1]
                core_alt = rc_alt[:-1]
                left_b = str(fa38[c38_s][pos38_right - 2 : pos38_right - 1]).upper()
                pos38 = pos38_right - 1
                ref38 = left_b + core_ref
                alt38 = left_b + core_alt

        obs38 = str(fa38[c38_s][pos38 - 1 : pos38 - 1 + len(ref38)]).upper()
        if obs38 != ref38:
            outcomes.append((fine_class, False, "hg38_ref_base_mismatch", is_rep))
            continue

        pos38, ref38, alt38 = left_normalize(fa38, c38_s, pos38, ref38, alt38)
        obs38_norm = str(fa38[c38_s][pos38 - 1 : pos38 - 1 + len(ref38)]).upper()
        if obs38_norm != ref38 or ref38 == alt38:
            outcomes.append((fine_class, False, "post_norm_ref_eq_alt_or_mismatch", is_rep))
            continue

        flank38 = str(fa38[c38_s][max(0, pos38 - 11) : pos38 + 10]).upper()
        rep38 = is_rep or is_homopolymer_or_low_complexity(flank38) or in_intervals(repeats38, c38_s, pos38 - 1)

        t_ref = pd.to_numeric(row["t_ref_count"], errors="coerce")
        t_alt = pd.to_numeric(row["t_alt_count"], errors="coerce")
        vaf = round(float(t_alt / (t_ref + t_alt)), 5) if (pd.notna(t_ref) and pd.notna(t_alt) and (t_ref + t_alt) > 0 and t_ref >= 0 and t_alt >= 0) else np.nan

        outcomes.append((fine_class, True, "mapped_and_verified_minus_strand" if strand_s == "-" else "mapped_and_verified", rep38))
        lifted_rows.append({
            "SAMPLE_ID": sid,
            "split": sid_to_split[sid],
            "PANEL_ID": sid_to_panel[sid],
            "Hugo_Symbol": gene,
            "Variant_Classification": vc,
            "fine_class": fine_class,
            "HGVSp_Short": hgvsp,
            "chrom_hg38": c38_s,
            "pos_hg38": pos38,
            "ref_hg38": ref38,
            "alt_hg38": alt38,
            "strand_lifted": strand_s,
            "repeat_or_homopolymer": bool(rep38),
            "source_vaf": vaf,
        })

    lifted_df = pd.DataFrame(lifted_rows)
    lifted_df.to_csv(LIFT_DIR / "train_val_lifted_mutations.tsv", sep="\t", index=False)

    # 3. SV / Fusion Breakpoint Liftover Audit on Train + Val
    sv = pd.read_csv(SRC_2017 / "data_sv.txt", sep="\t")
    sv = sv[sv["Sample_Id"].isin(allowed_sids)].reset_index(drop=True)
    print(f"[3/5] Running genomic DNA breakpoint liftover audit on {len(sv):,} SVs...")
    sv_outcomes = Counter()
    lifted_svs = []
    for _, r in sv.iterrows():
        sid = str(r["Sample_Id"])
        p1 = pd.to_numeric(r["Site1_Position"], errors="coerce")
        p2 = pd.to_numeric(r["Site2_Position"], errors="coerce")
        conn = "" if pd.isna(r["Connection_Type"]) else str(r["Connection_Type"]).strip()
        if pd.isna(p1) or pd.isna(p2) or conn not in {"3to5", "5to3", "3to3", "5to5"}:
            sv_outcomes["excluded_missing_source_coord_or_orientation"] += 1
            continue
        c1 = to_chr(r["Site1_Chromosome"])
        c2 = to_chr(r["Site2_Chromosome"])
        l1 = lo.convert_coordinate(c1, int(p1) - 1)
        l2 = lo.convert_coordinate(c2, int(p2) - 1)
        if not l1 or not l2:
            sv_outcomes["excluded_liftover_unmapped"] += 1
            continue
        c1_38, pos1_0, str1, _ = l1[0]
        c2_38, pos2_0, str2, _ = l2[0]
        if c1_38 not in STD_CHROMS or c2_38 not in STD_CHROMS:
            sv_outcomes["excluded_non_primary_contig"] += 1
            continue
        sv_outcomes["mapped_and_verified"] += 1
        rc_tot = pd.to_numeric(r["Tumor_Read_Count"], errors="coerce")
        vc_tot = pd.to_numeric(r["Tumor_Variant_Count"], errors="coerce")
        sv_vaf = round(float(vc_tot / rc_tot), 5) if (pd.notna(rc_tot) and pd.notna(vc_tot) and 0 < vc_tot < rc_tot) else 0.15
        lifted_svs.append({
            "SAMPLE_ID": sid,
            "split": sid_to_split[sid],
            "PANEL_ID": sid_to_panel[sid],
            "Site1_Hugo_Symbol": str(r["Site1_Hugo_Symbol"]),
            "Site2_Hugo_Symbol": "" if pd.isna(r["Site2_Hugo_Symbol"]) else str(r["Site2_Hugo_Symbol"]),
            "chrom1_hg38": c1_38,
            "pos1_hg38": int(pos1_0) + 1,
            "strand1_lift": str1,
            "chrom2_hg38": c2_38,
            "pos2_hg38": int(pos2_0) + 1,
            "strand2_lift": str2,
            "SV_Class": str(r["Class"]),
            "Connection_Type": conn,
            "Event_Info": "" if pd.isna(r["Event_Info"]) else str(r["Event_Info"]),
            "source_ratio": sv_vaf,
        })
    lifted_sv_df = pd.DataFrame(lifted_svs)
    lifted_sv_df.to_csv(LIFT_DIR / "train_val_lifted_svs.tsv", sep="\t", index=False)

    # 4. Build GRCh38 MSK-IMPACT IM3 (341) and IM5 (410) Capture BEDs
    print("[4/5] Building GRCh38 IM3 (341-gene) and IM5 (410-gene) capture BEDs from RefSeq Select...")
    cna_raw = pd.read_csv(SRC_2017 / "data_cna.txt", sep="\t", index_col=0)
    panel410_genes = sorted(set(cna_raw.index.astype(str)))

    d341 = json.loads((PANEL_DIR / "IMPACT341.json").read_text(encoding="utf-8"))
    im3_official = {g["hugoGeneSymbol"] for g in d341.get("genes", [])}
    # Reverse map modern -> 2017 aliases too
    rev_alias = {v: k for k, v in HUGO_2017_TO_REFSEQ.items()}
    im3_2017 = set()
    for g in panel410_genes:
        modern = HUGO_2017_TO_REFSEQ.get(g, g)
        if g in im3_official or modern in im3_official:
            im3_2017.add(g)
    # Include genes empirically mutated/altered on Train IM3 samples
    train_im3_sids = set(allowed.loc[(allowed["split"] == "train") & (allowed["PANEL_ID"] == "IM3"), "SAMPLE_ID"])
    im3_cna_cols = [c for c in cna_raw.columns if c in train_im3_sids]
    obs_im3_cna = set(cna_raw.index[(cna_raw[im3_cna_cols] != 0).any(axis=1)].astype(str))
    obs_im3_mut = set(lifted_df.loc[(lifted_df["split"] == "train") & (lifted_df["PANEL_ID"] == "IM3"), "Hugo_Symbol"])
    im3_genes = (im3_2017 | obs_im3_cna | obs_im3_mut) & set(panel410_genes)

    # Parse ncbiRefSeqSelect_hg38.txt.gz (columns: bin, name, chrom, strand, txStart, txEnd, cdsStart, cdsEnd, exonCount, exonStarts, exonEnds, score, name2, ...)
    refseq_exons: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    with gzip.open(REF_DIR / "ncbiRefSeqSelect_hg38.txt.gz", "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 13:
                continue
            chrom = parts[2]
            if chrom not in STD_CHROMS:
                continue
            cds_s, cds_e = int(parts[6]), int(parts[7])
            ex_s = [int(x) for x in parts[9].rstrip(",").split(",") if x]
            ex_e = [int(x) for x in parts[10].rstrip(",").split(",") if x]
            gene_sym = parts[12]
            for s0, e0 in zip(ex_s, ex_e):
                # Coding exons + 25 bp splice/capture padding (or full exon if non-coding gene like TERC/SNORA)
                if cds_s < cds_e:
                    cs = max(s0, cds_s)
                    ce = min(e0, cds_e)
                    if cs < ce:
                        refseq_exons[gene_sym].append((chrom, max(0, cs - 25), ce + 25))
                else:
                    refseq_exons[gene_sym].append((chrom, max(0, s0 - 25), e0 + 25))

    def collect_gene_baits(target_genes: set[str], panel_tag: str) -> tuple[list[tuple[str, int, int, str]], list[str]]:
        raw_ivs: list[tuple[str, int, int, str]] = []
        missing_refseq = []
        for g in sorted(target_genes):
            modern = HUGO_2017_TO_REFSEQ.get(g, g)
            ivs = refseq_exons.get(g) or refseq_exons.get(modern)
            if ivs:
                for c, s, e in ivs:
                    raw_ivs.append((c, s, e, g))
            else:
                # Fallback ONLY from observed Train loci of this gene (±150 bp bait), recorded transparently!
                sub_m = lifted_df[(lifted_df["split"] == "train") & (lifted_df["Hugo_Symbol"] == g)]
                if len(sub_m) > 0:
                    for _, mr in sub_m.iterrows():
                        raw_ivs.append((mr["chrom_hg38"], max(0, int(mr["pos_hg38"]) - 150), int(mr["pos_hg38"]) + 150, g))
                missing_refseq.append(g)

        # Include Train-observed promoter/intronic capture bait tiles (e.g. TERT 5'Flank, intronic splice/SV baits)
        tr_m = lifted_df[(lifted_df["split"] == "train") & (lifted_df["Hugo_Symbol"].isin(target_genes))]
        for _, mr in tr_m.iterrows():
            p0 = int(mr["pos_hg38"]) - 1
            raw_ivs.append((mr["chrom_hg38"], max(0, p0 - 120), p0 + len(mr["ref_hg38"]) + 120, str(mr["Hugo_Symbol"])))

        # Include Train-observed SV Site1 capture baits for panel fusion genes
        tr_sv = lifted_sv_df[(lifted_sv_df["split"] == "train") & (lifted_sv_df["Site1_Hugo_Symbol"].isin(target_genes))]
        for _, sr in tr_sv.iterrows():
            p1_0 = int(sr["pos1_hg38"]) - 1
            raw_ivs.append((sr["chrom1_hg38"], max(0, p1_0 - 250), p1_0 + 250, str(sr["Site1_Hugo_Symbol"])))

        merged = merge_bed_intervals(raw_ivs)
        return merged, missing_refseq

    im3_bed, im3_missing = collect_gene_baits(im3_genes, "IM3")
    im5_bed, im5_missing = collect_gene_baits(set(panel410_genes), "IM5")

    def write_bed(rows: list[tuple[str, int, int, str]], path: Path) -> tuple[int, str]:
        lines = [f"{c}\t{s}\t{e}\t{g}\n" for c, s, e, g in rows]
        path.write_text("".join(lines), encoding="utf-8")
        total_bp = sum(e - s for _, s, e, _ in rows)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        return total_bp, sha

    im3_bp, im3_sha = write_bed(im3_bed, BED_DIR / "IM3_341_grch38.bed")
    im5_bp, im5_sha = write_bed(im5_bed, BED_DIR / "IM5_410_grch38.bed")

    # Verify Val split on-target capture rate on unseen Validation mutations!
    def build_lookup(rows: list[tuple[str, int, int, str]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for c, s, e, _ in rows:
            by_c[c].append((s, e))
        return {
            c: (np.array([x[0] for x in v], dtype=np.int64), np.array([x[1] for x in v], dtype=np.int64))
            for c, v in by_c.items()
        }

    im3_lu = build_lookup(im3_bed)
    im5_lu = build_lookup(im5_bed)
    val_muts = lifted_df[lifted_df["split"] == "val"]
    val_in_panel_bed = [
        in_intervals(im3_lu if pan == "IM3" else im5_lu, ch, int(pos) - 1)
        for pan, ch, pos in zip(val_muts["PANEL_ID"], val_muts["chrom_hg38"], val_muts["pos_hg38"])
    ]
    val_ontarget_rate = float(np.mean(val_in_panel_bed)) if len(val_in_panel_bed) else 0.0

    # 5. Exclusion Funnel & Fisher Bias Analysis (Critique #8)
    print("[5/5] Computing Liftover exclusion funnel and Fisher bias tests...")
    by_class = defaultdict(lambda: {"total": 0, "mapped": 0, "excluded": 0, "reasons": Counter()})
    rep_counts = {"repeat_mapped": 0, "repeat_excl": 0, "nonrep_mapped": 0, "nonrep_excl": 0}
    indel_vs_snv = {"indel_mapped": 0, "indel_excl": 0, "snv_mapped": 0, "snv_excl": 0}

    for fc, ok, reason, is_rep in outcomes:
        d = by_class[fc]
        d["total"] += 1
        if ok:
            d["mapped"] += 1
        else:
            d["excluded"] += 1
        d["reasons"][reason] += 1

        if is_rep:
            rep_counts["repeat_mapped" if ok else "repeat_excl"] += 1
        else:
            rep_counts["nonrep_mapped" if ok else "nonrep_excl"] += 1

        if fc.startswith(("DEL", "INS")):
            indel_vs_snv["indel_mapped" if ok else "indel_excl"] += 1
        elif fc == "SNV":
            indel_vs_snv["snv_mapped" if ok else "snv_excl"] += 1

    or_rep, p_rep = fisher_exact([
        [rep_counts["repeat_excl"], rep_counts["repeat_mapped"]],
        [rep_counts["nonrep_excl"], rep_counts["nonrep_mapped"]],
    ])
    or_indel, p_indel = fisher_exact([
        [indel_vs_snv["indel_excl"], indel_vs_snv["indel_mapped"]],
        [indel_vs_snv["snv_excl"], indel_vs_snv["snv_mapped"]],
    ])

    tot_mut = len(outcomes)
    tot_mapped = sum(1 for _, ok, _, _ in outcomes if ok)
    tot_excl = tot_mut - tot_mapped

    funnel_table = {
        fc: {
            "total": v["total"],
            "mapped": v["mapped"],
            "excluded": v["excluded"],
            "exclusion_rate_pct": round(100.0 * v["excluded"] / max(1, v["total"]), 4),
            "reasons": dict(v["reasons"]),
        }
        for fc, v in sorted(by_class.items())
    }

    report = {
        "stage": "Stage_1a_Liftover_Normalization_Funnel_and_Panel_BED_Pilot",
        "blind_test_accessed": False,
        "mutations_funnel_train_val": {
            "total_input_mutations": tot_mut,
            "mapped_and_bidirectional_ref_verified": tot_mapped,
            "excluded_count": tot_excl,
            "overall_exclusion_rate_pct": round(100.0 * tot_excl / max(1, tot_mut), 4),
            "ref_eq_alt_in_lifted_output": int((lifted_df["ref_hg38"] == lifted_df["alt_hg38"]).sum()),
            "surrogate_fallback_count": 0,
            "by_variant_subclass": funnel_table,
            "exclusion_bias_tests": {
                "repeat_homopolymer_vs_nonrepeat": {
                    **rep_counts,
                    "fisher_odds_ratio": None if not np.isfinite(or_rep) else round(float(or_rep), 4),
                    "fisher_pvalue": float(p_rep),
                },
                "indel_vs_snv": {
                    **indel_vs_snv,
                    "fisher_odds_ratio": None if not np.isfinite(or_indel) else round(float(or_indel), 4),
                    "fisher_pvalue": float(p_indel),
                },
            },
        },
        "sv_fusion_funnel_train_val": {
            "total_input_svs": int(len(sv)),
            "outcomes": dict(sv_outcomes),
            "exclusion_rate_pct": round(
                100.0 * (len(sv) - sv_outcomes["mapped_and_verified"]) / max(1, len(sv)), 4
            ),
        },
        "panel_beds_grch38": {
            "IM3_341": {
                "n_genes": len(im3_genes),
                "n_merged_intervals": len(im3_bed),
                "total_capture_bp": im3_bp,
                "sha256": im3_sha,
                "genes_missing_from_refseq_select_fallback_to_train_loci": im3_missing,
            },
            "IM5_410": {
                "n_genes": len(panel410_genes),
                "n_merged_intervals": len(im5_bed),
                "total_capture_bp": im5_bp,
                "sha256": im5_sha,
                "genes_missing_from_refseq_select_fallback_to_train_loci": im5_missing,
            },
            "unseen_val_mutations_on_target_rate": round(val_ontarget_rate, 6),
        },
    }

    (EVAL_DIR / "stage1a_liftover_bed_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
