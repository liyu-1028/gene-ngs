#!/usr/bin/env python3
"""Prepare the ScienceDB V3 upload bundle in data/v3_upload_bundle/.

By default (--stream-tars, instant ~2s, zero 25 GB local disk duplication):
- Copies all 32 core/tabular/BED/model/PoN/manifest/evaluation/figure/script files
  and builds manifests/ngs_1248_per_sample_checkpoints.tar.gz (~338 KB)
- Computes exact byte sizes and deterministic member plans for the 10 uncompressed
  FASTQ .tar archives (<3.5 GB each, preserving exact relative paths
  fastq/<group>/<sample>.R{1,2}.fastq.gz with zero split R1/R2 pairs)
- Writes README_V3.md and data/v3_fastq_tar_plan.json (kept outside the upload
  folder so it is not uploaded) for zero-copy streaming by upload_v3_to_scidb_ftp.py

Pass --materialize-tars if you also want the 10 .tar files written locally to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_RELEASE = REPO_ROOT / "data" / "v3_release"
SRC_EVAL = REPO_ROOT / "evaluation" / "v3_release"
SRC_SCRIPTS = REPO_ROOT / "scripts"
OUT_DIR = REPO_ROOT / "data" / "v3_upload_bundle"
PLAN_PATH = REPO_ROOT / "data" / "v3_fastq_tar_plan.json"

CHUNK_PLAN: List[Tuple[str, str, int]] = [
    ("pon", "pon_8samples_16fastqs", 1),
    ("real_paired", "real_paired", 2),
    ("main_v3", "main_v3", 4),
    ("stress_grid", "stress_grid", 3),
]


class DeterministicTarStream(io.RawIOBase):
    """Seekable, byte-exact, zero-copy POSIX/GNU tar reader over existing files.

    Produces a standard uncompressed .tar byte stream directly from source files
    without writing a duplicate archive to disk. Supports exact total_size,
    random seek() (for FTP REST resume), and on-the-fly SHA-256 hashing.
    """

    def __init__(self, members: List[Tuple[Path, str, int, int]]) -> None:
        # Each member: (src_path, arcname, size_bytes, mtime_int)
        # Segments: (start, end, kind, data)
        #   kind == "bytes": data is bytes
        #   kind == "file":  data is Path
        self.segments: List[Tuple[int, int, str, object]] = []
        pos = 0
        for src_path, arcname, size_bytes, mtime_int in members:
            ti = tarfile.TarInfo(name=arcname)
            ti.size = size_bytes
            ti.mtime = mtime_int
            ti.mode = 0o644
            ti.type = tarfile.REGTYPE
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            hdr = ti.tobuf(format=tarfile.GNU_FORMAT)
            self.segments.append((pos, pos + len(hdr), "bytes", hdr))
            pos += len(hdr)
            if size_bytes > 0:
                self.segments.append((pos, pos + size_bytes, "file", src_path))
                pos += size_bytes
            pad = (512 - (size_bytes % 512)) % 512
            if pad > 0:
                self.segments.append((pos, pos + pad, "bytes", b"\x00" * pad))
                pos += pad
        # Standard tar EOF: two 512-byte zero blocks
        eof_trailer = b"\x00" * 1024
        self.segments.append((pos, pos + len(eof_trailer), "bytes", eof_trailer))
        pos += len(eof_trailer)

        self.total_size = pos
        self._pos = 0
        self._seg_idx = 0
        self._open_file: Optional[io.BufferedReader] = None
        self._open_seg_idx = -1
        self._hasher: Optional[hashlib._Hash] = hashlib.sha256()
        self._hash_valid = True

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def _close_open_file(self) -> None:
        if self._open_file is not None:
            try:
                self._open_file.close()
            finally:
                self._open_file = None
                self._open_seg_idx = -1

    def close(self) -> None:
        self._close_open_file()
        super().close()

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.total_size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        new_pos = min(new_pos, self.total_size)
        if new_pos != self._pos:
            if new_pos == 0:
                self._hasher = hashlib.sha256()
                self._hash_valid = True
            else:
                self._hash_valid = False
                self._hasher = None
        self._pos = new_pos
        self._close_open_file()
        # Locate segment via binary search
        lo, hi = 0, len(self.segments)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.segments[mid][1] <= new_pos:
                lo = mid + 1
            else:
                hi = mid
        self._seg_idx = lo
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.total_size:
            return b""
        if size is None or size < 0:
            size = self.total_size - self._pos
        out = bytearray()
        remaining = min(size, self.total_size - self._pos)

        while remaining > 0 and self._seg_idx < len(self.segments):
            s_start, s_end, kind, data = self.segments[self._seg_idx]
            seg_off = self._pos - s_start
            take = min(remaining, s_end - self._pos)
            if kind == "bytes":
                assert isinstance(data, bytes)
                chunk = data[seg_off : seg_off + take]
            else:
                assert isinstance(data, Path)
                if self._open_seg_idx != self._seg_idx:
                    self._close_open_file()
                    self._open_file = data.open("rb")
                    self._open_seg_idx = self._seg_idx
                    if seg_off > 0:
                        self._open_file.seek(seg_off)
                assert self._open_file is not None
                chunk = self._open_file.read(take)
                if len(chunk) != take:
                    raise IOError(f"Unexpected short read from {data}: got {len(chunk)} expected {take}")
            out.extend(chunk)
            self._pos += len(chunk)
            remaining -= len(chunk)
            if self._pos >= s_end:
                self._close_open_file()
                self._seg_idx += 1

        res = bytes(out)
        if self._hash_valid and self._hasher is not None:
            self._hasher.update(res)
        return res

    def sha256_if_complete(self) -> Optional[str]:
        if self._hash_valid and self._hasher is not None and self._pos == self.total_size:
            return self._hasher.hexdigest()
        return None


def sha256_file(path: Path, buf_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(buf_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def copy_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Missing required release file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def split_pairs(files: List[Path], num_parts: int) -> List[List[Path]]:
    if len(files) % 2 != 0:
        raise ValueError(f"Expected even number of paired FASTQs, got {len(files)}")
    pairs: List[Tuple[Path, Path]] = []
    for i in range(0, len(files), 2):
        r1, r2 = files[i], files[i + 1]
        b1 = r1.name.replace(".R1.fastq.gz", "")
        b2 = r2.name.replace(".R2.fastq.gz", "")
        if not (r1.name.endswith(".R1.fastq.gz") and r2.name.endswith(".R2.fastq.gz") and b1 == b2):
            raise ValueError(f"Unpaired FASTQ sequence: {r1.name} vs {r2.name}")
        pairs.append((r1, r2))

    n_pairs = len(pairs)
    base, rem = divmod(n_pairs, num_parts)
    chunks: List[List[Path]] = []
    idx = 0
    for p in range(num_parts):
        take = base + (1 if p < rem else 0)
        part_files: List[Path] = []
        for r1, r2 in pairs[idx : idx + take]:
            part_files.extend([r1, r2])
        chunks.append(part_files)
        idx += take
    return chunks


def format_size(num_bytes: int) -> str:
    gb = num_bytes / (1024**3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = num_bytes / (1024**2)
    if mb >= 1.0:
        return f"{mb:.2f} MB"
    kb = num_bytes / 1024
    return f"{kb:.1f} KB"


def write_readme(out_dir: Path, tar_rows: List[Tuple[str, int, int]]) -> None:
    tar_table_lines = [
        "| Archive (`fastq_archives/`) | FASTQ Files (PE150 Pairs) | Size |",
        "|---|---:|---:|",
    ]
    for name, n_files, n_bytes in tar_rows:
        tar_table_lines.append(f"| `{name}` | {n_files} ({n_files // 2} pairs) | {format_size(n_bytes)} |")
    tar_table = "\n".join(tar_table_lines)

    readme = f"""# MSK-IMPACT 2017 Synthetic Cancer Genomic Cohort & Controllable GRCh38 Targeted NGS Benchmark (Version 3)

- **Repository DOI**: `10.57760/sciencedb.0131a` (Version 3)
- **Code Repository**: https://github.com/liyu-1028/gene-ngs (`v3.0.2`)
- **Data License**: Open Database License (ODbL v1.0)
- **Code License**: MIT License
- **Reference Genome**: GRCh38 / hg38 (`IM3`: 341 genes / 1.035 Mb; `IM5`: 410 genes / 1.171 Mb)

---

## 1. Dataset Summary

Version 3 is a complete architectural redesign of the synthetic cancer genomics benchmark derived from the public MSK-IMPACT 2017 clinical sequencing cohort (10,336 patients / 10,945 samples), strictly partitioned at the patient level into 60% Train / 20% Validation / 20% Locked Blind Test (zero patient overlap across 562 multi-sample patients):

1. **10,000 Joint Clinical-Genomic Synthetic Records** (`tabular/`): generated deterministically (`PCG64`) from a frozen Hierarchical Gamma-Logistic Latent-Factor Model (`model/v3_gamma_logistic_configB_frozen.npz`, SHA-256 `c1e37bee7ac418f612743da8d5d6ef382fa9215042456b22932ded4b4666b018`), containing 69,958 GRCh38 somatic variants (32,164 unique alleles across 30,786 loci; 3,569 [5.1%] *de novo* BED-targeted SNVs introducing **3,445 unique BED-targeted SNV alleles [3,349 in CDS; 2,604 VEP nonsynonymous] and 3,213 loci absent from the entire 10,945-sample lifted public source**; 0 `REF=ALT`, 0 surrogates), 26,375 mutually exclusive CNA events (`AMP_CN6`, `HOMDEL_CN0`, `HEMDEL_CN1_LOH`), 1,690 DNA fusions across all four breakend orientations, and 0 anatomical conflicts. Exactly **560** synthetic records serve as sequencing templates (`500` `V3_Main_120x` linked 1:1 + `60` disjoint `StressGrid` templates expanded 1:9), while `9,440` remain tabular-only.
2. **1,248 Controllable PE150 Targeted FASTQ Pairs (`2,496` `.fastq.gz` files; 53 total package files, 24.60 GiB / 26.41 GB decimal)** (`fastq_archives/`), unified in `manifests/v3_sequencing_sample_manifest_1248.tsv`:
   - **8 Panel-of-Normals (`pon`, 1:1)**: 4 IM5 + 4 IM3 diploid wild-type controls (`120x`, zero-mutation truth).
   - **500 Main Synthetic Cohort (`main_v3`, 1:1)**: natural tumor purity (`0.10–0.90`), `120x`, spanning all 5 variant modalities and 62 zero-mutation negative controls.
   - **200 Blind Real-Paired Controls (`real_paired`, 100 blind templates 1:2)**: 100 blind real MSK-IMPACT somatic profiles simulated under both Direct and V3-Schema paths with matched seeds (`100/100` identical calls, `TOST p = 0.0`).
   - **540 LoD Stress-Grid Samples (`stress_grid`, 60 disjoint synthetic templates 1:9)**: 60 templates (including 6 zero-mutation templates) crossed with 3 purities (`0.10, 0.25, 0.60`) and 3 target depths (`30x, 80x, 180x`).

---

## 2. Directory Layout (53 Files Total)

```text
.
├── README_V3.md                                  # This file
├── MANIFEST_V3_UPLOAD_SHA256.txt                 # SHA-256 of all 52 uploaded objects (excludes self -> 53 files total)
├── MANIFEST_V3_ORIGINAL_2508_SHA256.txt          # SHA-256 of all 2,508 unpacked V3 core + FASTQ files (excludes self)
├── tabular/
│   ├── v3_synthetic_cohort.csv                   # 10,000 synthetic clinical-genomic records
│   ├── v3_truth_variants_grch38.tsv              # 69,958 GRCh38 SNV/Indel/MNV ground-truth calls
│   ├── v3_truth_cna_grch38.tsv                   # 26,375 GRCh38 CNA ground-truth calls
│   └── v3_truth_sv_grch38.tsv                    # 1,690 GRCh38 DNA fusion breakends
├── beds/
│   ├── IM3_compact_grch38.bed                    # 341-gene IM3 GRCh38 target panel (1.035 Mb)
│   └── IM5_compact_grch38.bed                    # 410-gene IM5 GRCh38 target panel (1.171 Mb)
├── model/
│   └── v3_gamma_logistic_configB_frozen.npz      # Frozen Config B generator parameters
├── pon/
│   ├── pon_im3.cnn                               # CNVkit IM3 Panel-of-Normals reference
│   └── pon_im5.cnn                               # CNVkit IM5 Panel-of-Normals reference
├── manifests/
│   ├── v3_sequencing_sample_manifest_1248.tsv    # Unified 18-col manifest for all 1,248 PE150 sequencing samples
│   ├── v3_tabular_and_selection_manifest.json    # Cohort & FASTQ sample selection manifest
│   ├── full_ngs_1248_summary.json                # Group counts across all 1,248 FASTQ pairs
│   ├── blind_100_real_paired.json                # Paired real-vs-schema simulation metadata
│   ├── blind_lifted_mutations.tsv                # GRCh38-lifted public MSK-IMPACT blind mutations
│   ├── blind_lifted_svs.tsv                      # GRCh38-lifted public MSK-IMPACT blind SVs
│   └── ngs_1248_per_sample_checkpoints.tar.gz    # Per-sample caller metrics for all 1,248 samples
├── evaluation/
│   ├── V3_FINAL_EXPERIMENT_SUMMARY.md            # Complete consolidated V3 benchmark report
│   ├── full_01_freeze_tabular_report.json        # Frozen tabular generation report
│   ├── single_shot_blind_tabular_report.json     # Single-shot 20% locked blind tabular evaluation
│   ├── full_ngs_and_u4_report.json               # Full 1,248-sample NGS caller & U4 2x2 evaluation
│   ├── p0_audit_report.json                      # Stratified CNA/Indel/MNV/U1-U3/FPR/TMB audit
│   ├── p0_01_unique_value_and_fair_comparison.json   # Unique novelty, equal-budget coverage & Fig. 5c standardisation
│   ├── p0_01_fig5c_stratified_breakdown.tsv      # Stratified Fig. 5c covariate recall breakdown
│   ├── p0_02_linkage_verification_report.json    # Automated 1,248-sample linkage & TAR/SHA-256 verification
│   ├── p0_03_physical_truth_audit_report.json    # Caller- & aligner-independent 5-layer physical truth audit
│   ├── p0_03_event_level_physical_audit.tsv.gz   # Event-level physical truth audit table (6,719 events)
│   ├── p0_04_tmb_and_vep_audit_report.json       # Unified coding-Mb TMB audit & Ensembl Release 116 VEP impact report
│   ├── p0_04_denovo_vep_annotations_3569.tsv.gz  # Per-variant Ensembl Release 116 VEP annotations for all 3,569 de novo SNVs
│   ├── p2_statistical_audit_2000boot_groupkfold.json # 2,000-draw patient-clustered bootstrap & StratifiedGroupKFold audit
│   └── figures/                                  # Publication figures (fig1–fig5, PNG + PDF)
├── scripts/
│   └── v3_reproducibility_smoke_test.sh          # Bitwise reproducibility verification script
└── fastq_archives/                               # 10 uncompressed .tar bundles (<3.5 GB each)
```

### FASTQ Archive Inventory (`fastq_archives/`)

To comply with ScienceDB's recommended file-count limit (`<= 2,000` files) and allow convenient selective downloads, the 2,496 already-gzipped `.fastq.gz` files are stored in 10 uncompressed `.tar` archives with every R1/R2 pair kept together:

{tar_table}

---

## 3. Unpacking & Integrity Verification

```bash
# 1. Verify all downloaded files and .tar archives before extraction
sha256sum -c MANIFEST_V3_UPLOAD_SHA256.txt

# 2. Extract all 10 FASTQ archives into fastq/<group>/ (restores exact relative paths)
for f in fastq_archives/*.tar; do tar -xf "$f"; done

# 3. Verify all 2,508 unpacked core + FASTQ files byte-for-byte
sha256sum -c MANIFEST_V3_ORIGINAL_2508_SHA256.txt
```

---

## 4. Transparent Scope & Usage Notes

Users benchmarking bioinformatics pipelines or ML models should note the following explicitly documented boundaries (detailed in `evaluation/p0_audit_report.json` and `evaluation/V3_FINAL_EXPERIMENT_SUMMARY.md`):

- **Intended Use**: Synthetic benchmarking of somatic calling pipelines (SNV, Indel, CNA, DNA fusion), LoD stress testing, and methodological evaluation—**not** a clinical substitute for real patient cohorts.
- **TMB Metric Consistency & VEP Consequence Audit**: All TMB calculations use panel coding megabase denominators (`0.901587 Mb` IM3; `1.021743 Mb` IM5; never capture BED spans). Same-formula mechanistic TMB KS is `0.0327` (`W1 = 0.732 mut/Mb`; discrete-count `KS = 0.0273`) on the `N=6,556` train-matched benchmark draw and `0.0273` (`W1 = 0.545 mut/Mb`) on the `N=10,000` release cohort. In `tabular/v3_truth_variants_grch38.tsv`, `is_de_novo=True` rows (`3,569` BED-targeted SNVs; `3,552` unique alleles) carry an operational placeholder `Missense_Mutation` tag; Ensembl Release 116 VEP (`GRCh38.p14`, provided in `evaluation/p0_04_denovo_vep_annotations_3569.tsv.gz`) confirms `97.25%` (`3,471`) lie inside target-gene CDS and `76.27%` (`2,722`) qualify under `NONSYNONYMOUS_VC` (filtering shifts TMB by MAE `0.0849 mut/Mb`, flipping `TMB >= 10` in `0.26%` of samples).
- **Indel & SNV Operating Points**: Under natural tumor purity (`0.05–0.95`) at `120x`, LoFreq `OP_A` achieves `87.63%` overall constituent recall (`97.31%` at `VAF >= 10%`, `99.88%` precision), with `INS 1–5bp` at `83.48%` (`95.45%` at `VAF >= 10%`; `89.57%` under sensitive `OP_B`). Direct standardisation to `RealPaired_Direct`'s `(fine_class × VAF_bin × repeat_ctx)` mix reconciles the raw recall gap (`87.63% -> 96.22%` vs `95.15%`).
- **5-Layer Physical Truth Audit**: Layer 1→2 injection is `100.0%` (`16,389/16,389` events across all `1,248` samples); Layer 3a raw-FASTQ `≥2`-read sequence-probe support in `V3_Main_120x` spans `94.78%–100.0%` across all evaluated short-variant subclasses and DNA fusion junctions (`96.44%` SNV, `94.78%–100.0%` indels, `95.74%` cis-phased MNVs, `99.43%` DNA fusions; CNA depth audited separately).
- **MNV Boundary**: LoFreq splits MNVs into adjacent SNVs (`0/94` exact MNV), while `87.23% (82/94)` are recovered at constituent level and `94.68% (89/94)` are physically cis-phased in aligned BAM reads; dedicated haplotype callers are required for exact MNV calling.
- **CNA Boundary & `chrX` Root Cause**: CNVkit achieves `93.42%` recall / `92.60%` PPV on `AMP_CN6` (independent BAM depth `100.0%`), and `82.04%` overall recall on `HOMDEL_CN0` (`90.59%` for `>=3`-exon genes; `99.35%` at `p>=0.25`; independent BAM depth `97.47%`). Crucially, `93.59%` (`4,964/5,304`) of CNVkit diploid HOMDEL FPs occur on `chrX` genes due to unsexed ploidy normalisation (autosomal uncalibrated PPV is `54.05%` vs `7.19%` pooled). `HEMDEL_CN1_LOH` (`n = 9`, `7/9 = 77.78%`) is an exploratory depth-only `CN=1` benchmark without germline BAF-LOH.
- **Zero-Mutation Negative Controls (LoFreq Short Variants Only)**: `0` LoFreq short-variant false positives (`OP_A` and `OP_B`) across `129` unique seeded zero-mutation runs (`148.612 Mb`, 95% upper `0.0202/0.0248 / Mb`), `81` unique underlying templates (`92.402 Mb`, `0.0324/0.0399 / Mb`), and `75` independent 120× non-StressGrid templates (`85.376 Mb`, `0.0351/0.0432 / Mb`), under simulated conditions without heterozygous germline SNPs or PCR duplicates (Delly PoN `0/8`; CNVkit `HOMDEL_CN0` pooled PPV `7.19%`).
- **Utility & Discriminability**: Non-circular TSTR `U1` (`0.6827` vs TRTR `0.7403`, gap `-0.0576`) and `U2` (`0.8372` vs cancer-marginal baseline `W0 0.8328`, `p = 0.2444` NS) show partial recovery; 5-fold CV 2,031-feature real-vs-synthetic discrimination is `0.6524` (`0.6615` with decile-harmonised purity).
- **Historical V1/V2 Provenance**: Legacy V1/V2 releases on ScienceDB are static, non-regenerable snapshots (the original 10,328-row V1/V2 CSV and 608-row external LLM rejection log were not preserved locally); V3 permanently retires LLM screening and is bitwise reproducible end-to-end.
- **Memorization Audit (Not Formal Privacy)**: Train-vs-Blind 3-space DCR MIA (`0.491–0.522`) confirms non-memorization relative to a bootstrap positive control (`0.721–0.815`), but does **not** constitute differential privacy (DP).
"""
    (out_dir / "README_V3.md").write_text(readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ScienceDB V3 upload bundle.")
    parser.add_argument(
        "--materialize-tars",
        action="store_true",
        help="Write the 10 .tar FASTQ archives to local disk (default: zero-copy stream plan only)",
    )
    args = parser.parse_args()

    # Preserve previously verified .tar SHA-256 hashes (from prior upload log / manifest) before cleaning OUT_DIR
    saved_tar_hashes: dict[str, str] = {}
    old_manifest = OUT_DIR / "MANIFEST_V3_UPLOAD_SHA256.txt"
    if old_manifest.is_file():
        for line in old_manifest.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[1].startswith("fastq_archives/"):
                saved_tar_hashes[parts[1]] = parts[0]
    old_log = REPO_ROOT / "data" / "scidb_v3_ftp_upload_log.json"
    if old_log.is_file():
        try:
            doc = json.loads(old_log.read_text(encoding="utf-8"))
            for rel, info in doc.get("files", {}).items():
                if rel.startswith("fastq_archives/") and isinstance(info, dict) and info.get("sha256"):
                    saved_tar_hashes.setdefault(rel, info["sha256"])
        except Exception:
            pass

    if OUT_DIR.exists():
        print(f"Cleaning existing {OUT_DIR} ...", flush=True)
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy 31 loose core/evaluation/figure files
    loose_copies = [
        (SRC_RELEASE / "tabular" / "v3_synthetic_cohort.csv", OUT_DIR / "tabular" / "v3_synthetic_cohort.csv"),
        (SRC_RELEASE / "tabular" / "v3_truth_variants_grch38.tsv", OUT_DIR / "tabular" / "v3_truth_variants_grch38.tsv"),
        (SRC_RELEASE / "tabular" / "v3_truth_cna_grch38.tsv", OUT_DIR / "tabular" / "v3_truth_cna_grch38.tsv"),
        (SRC_RELEASE / "tabular" / "v3_truth_sv_grch38.tsv", OUT_DIR / "tabular" / "v3_truth_sv_grch38.tsv"),
        (SRC_RELEASE / "beds" / "IM3_compact_grch38.bed", OUT_DIR / "beds" / "IM3_compact_grch38.bed"),
        (SRC_RELEASE / "beds" / "IM5_compact_grch38.bed", OUT_DIR / "beds" / "IM5_compact_grch38.bed"),
        (SRC_RELEASE / "model" / "v3_gamma_logistic_configB_frozen.npz", OUT_DIR / "model" / "v3_gamma_logistic_configB_frozen.npz"),
        (SRC_RELEASE / "pon" / "pon_im3.cnn", OUT_DIR / "pon" / "pon_im3.cnn"),
        (SRC_RELEASE / "pon" / "pon_im5.cnn", OUT_DIR / "pon" / "pon_im5.cnn"),
        (SRC_RELEASE / "manifests" / "v3_sequencing_sample_manifest_1248.tsv", OUT_DIR / "manifests" / "v3_sequencing_sample_manifest_1248.tsv"),
        (SRC_RELEASE / "manifests" / "v3_tabular_and_selection_manifest.json", OUT_DIR / "manifests" / "v3_tabular_and_selection_manifest.json"),
        (SRC_RELEASE / "manifests" / "full_ngs_1248_summary.json", OUT_DIR / "manifests" / "full_ngs_1248_summary.json"),
        (SRC_RELEASE / "manifests" / "blind_100_real_paired.json", OUT_DIR / "manifests" / "blind_100_real_paired.json"),
        (SRC_RELEASE / "manifests" / "blind_lifted_mutations.tsv", OUT_DIR / "manifests" / "blind_lifted_mutations.tsv"),
        (SRC_RELEASE / "manifests" / "blind_lifted_svs.tsv", OUT_DIR / "manifests" / "blind_lifted_svs.tsv"),
        (SRC_RELEASE / "MANIFEST_V3_SHA256.txt", OUT_DIR / "MANIFEST_V3_ORIGINAL_2508_SHA256.txt"),
        (SRC_EVAL / "V3_FINAL_EXPERIMENT_SUMMARY.md", OUT_DIR / "evaluation" / "V3_FINAL_EXPERIMENT_SUMMARY.md"),
        (SRC_EVAL / "full_01_freeze_tabular_report.json", OUT_DIR / "evaluation" / "full_01_freeze_tabular_report.json"),
        (SRC_EVAL / "single_shot_blind_tabular_report.json", OUT_DIR / "evaluation" / "single_shot_blind_tabular_report.json"),
        (SRC_EVAL / "full_ngs_and_u4_report.json", OUT_DIR / "evaluation" / "full_ngs_and_u4_report.json"),
        (SRC_EVAL / "p0_audit_report.json", OUT_DIR / "evaluation" / "p0_audit_report.json"),
        (SRC_EVAL / "p0_01_unique_value_and_fair_comparison.json", OUT_DIR / "evaluation" / "p0_01_unique_value_and_fair_comparison.json"),
        (SRC_EVAL / "p0_01_fig5c_stratified_breakdown.tsv", OUT_DIR / "evaluation" / "p0_01_fig5c_stratified_breakdown.tsv"),
        (SRC_EVAL / "p0_02_linkage_verification_report.json", OUT_DIR / "evaluation" / "p0_02_linkage_verification_report.json"),
        (SRC_EVAL / "p0_03_physical_truth_audit_report.json", OUT_DIR / "evaluation" / "p0_03_physical_truth_audit_report.json"),
        (SRC_EVAL / "p0_03_event_level_physical_audit.tsv.gz", OUT_DIR / "evaluation" / "p0_03_event_level_physical_audit.tsv.gz"),
        (SRC_EVAL / "p0_04_tmb_and_vep_audit_report.json", OUT_DIR / "evaluation" / "p0_04_tmb_and_vep_audit_report.json"),
        (SRC_EVAL / "p0_04_denovo_vep_annotations_3569.tsv.gz", OUT_DIR / "evaluation" / "p0_04_denovo_vep_annotations_3569.tsv.gz"),
        (SRC_EVAL / "p2_statistical_audit_2000boot_groupkfold.json", OUT_DIR / "evaluation" / "p2_statistical_audit_2000boot_groupkfold.json"),
        (SRC_SCRIPTS / "v3_reproducibility_smoke_test.sh", OUT_DIR / "scripts" / "v3_reproducibility_smoke_test.sh"),
    ]
    for fig in sorted((SRC_EVAL / "figures").glob("fig*.*")):
        loose_copies.append((fig, OUT_DIR / "evaluation" / "figures" / fig.name))

    for src, dst in loose_copies:
        copy_file(src, dst)
    print(f"Copied {len(loose_copies)} loose core/evaluation/figure files.", flush=True)

    # 2. Archive 1,248 per-sample checkpoint JSONs into 1 tiny tar.gz (~338 KB)
    ckpt_files = sorted((SRC_RELEASE / "checkpoints").glob("*.json"))
    ckpt_tar = OUT_DIR / "manifests" / "ngs_1248_per_sample_checkpoints.tar.gz"
    cmd = ["tar", "-czf", str(ckpt_tar), "-C", str(SRC_RELEASE), "--files-from=-"]
    payload = ("\n".join(f"checkpoints/{p.name}" for p in ckpt_files) + "\n").encode("utf-8")
    subprocess.run(cmd, input=payload, check=True)
    print(f"Archived {len(ckpt_files)} checkpoint JSONs -> {ckpt_tar.name} ({format_size(ckpt_tar.stat().st_size)})", flush=True)

    # 3. Build deterministic exact-size tar plan for all 2,496 FASTQs across 10 archives (<4 GB each)
    tar_rows: List[Tuple[str, int, int]] = []
    tar_plan_entries = []
    total_fastqs = 0

    for subdir, prefix, num_parts in CHUNK_PLAN:
        fq_dir = SRC_RELEASE / "fastq" / subdir
        fq_files = sorted(fq_dir.glob("*.fastq.gz"))
        chunks = split_pairs(fq_files, num_parts)
        for idx, chunk in enumerate(chunks, start=1):
            tar_name = f"{prefix}.tar" if num_parts == 1 else f"{prefix}_part{idx}_of_{num_parts}.tar"
            members = []
            member_json = []
            for p in chunk:
                st = p.stat()
                arcname = f"fastq/{subdir}/{p.name}"
                members.append((p, arcname, st.st_size, int(st.st_mtime)))
                member_json.append(
                    {
                        "rel_src": p.relative_to(REPO_ROOT).as_posix(),
                        "arcname": arcname,
                        "size": st.st_size,
                        "mtime": int(st.st_mtime),
                    }
                )
            stream = DeterministicTarStream(members)
            sz = stream.total_size
            stream.close()
            if sz >= 4 * 1024**3:
                raise RuntimeError(f"Archive exceeds 4 GB limit: {tar_name} ({format_size(sz)})")

            sha_hex = saved_tar_hashes.get(f"fastq_archives/{tar_name}")
            if args.materialize_tars:
                tar_path = OUT_DIR / "fastq_archives" / tar_name
                tar_path.parent.mkdir(parents=True, exist_ok=True)
                with DeterministicTarStream(members) as strm, tar_path.open("wb") as fh:
                    while True:
                        buf = strm.read(8 * 1024 * 1024)
                        if not buf:
                            break
                        fh.write(buf)
                    sha_hex = strm.sha256_if_complete()

            tar_rows.append((tar_name, len(chunk), sz))
            tar_plan_entries.append(
                {
                    "remote_rel": f"fastq_archives/{tar_name}",
                    "tar_name": tar_name,
                    "num_files": len(chunk),
                    "total_size": sz,
                    "sha256": sha_hex,
                    "members": member_json,
                }
            )
            total_fastqs += len(chunk)
            print(f"  Planned {tar_name}: {len(chunk)} files ({len(chunk) // 2} pairs), exact {format_size(sz)} ({sz:,} B)", flush=True)

    if total_fastqs != 2496:
        raise RuntimeError(f"Expected 2,496 FASTQ files, got {total_fastqs}")

    # 4. Write README_V3.md
    write_readme(OUT_DIR, tar_rows)

    # 5. Compute SHA-256 of all loose files (fast, ~25 MB -> <0.2s)
    loose_files = sorted(p for p in OUT_DIR.rglob("*") if p.is_file())
    loose_hashes = {p.relative_to(OUT_DIR).as_posix(): sha256_file(p) for p in loose_files}
    loose_bytes = sum(p.stat().st_size for p in loose_files)
    tar_bytes = sum(e["total_size"] for e in tar_plan_entries)

    # Save plan outside upload folder (for zero-copy FTP streaming)
    plan_doc = {
        "bundle_dir": OUT_DIR.relative_to(REPO_ROOT).as_posix(),
        "loose_file_count": len(loose_files),
        "tar_archive_count": len(tar_plan_entries),
        "total_upload_files_including_manifest": len(loose_files) + len(tar_plan_entries) + 1,
        "loose_bytes": loose_bytes,
        "tar_bytes": tar_bytes,
        "total_bytes_excluding_final_manifest": loose_bytes + tar_bytes,
        "loose_sha256": loose_hashes,
        "tar_archives": tar_plan_entries,
    }
    PLAN_PATH.write_text(json.dumps(plan_doc, indent=2) + "\n", encoding="utf-8")

    # Write MANIFEST_V3_UPLOAD_SHA256.txt whenever all 10 tar SHA-256 hashes are known
    if all(e.get("sha256") for e in tar_plan_entries):
        all_map = dict(loose_hashes)
        for e in tar_plan_entries:
            assert e["sha256"]
            all_map[e["remote_rel"]] = e["sha256"]
        lines = [f"{all_map[k]}  {k}" for k in sorted(all_map)]
        (OUT_DIR / "MANIFEST_V3_UPLOAD_SHA256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote updated MANIFEST_V3_UPLOAD_SHA256.txt ({len(all_map)} hashed objects -> {len(all_map) + 1} total files).", flush=True)

    print("\n=== BUNDLE READY ===", flush=True)
    print(f"Loose files   : {len(loose_files)} ({format_size(loose_bytes)}) in {OUT_DIR}", flush=True)
    print(f"FASTQ tars    : {len(tar_plan_entries)} ({format_size(tar_bytes)}, {total_fastqs} FASTQs / {total_fastqs // 2} pairs)", flush=True)
    print(f"Total upload  : {len(loose_files) + len(tar_plan_entries) + 1} files (incl. final MANIFEST_V3_UPLOAD_SHA256.txt), {format_size(loose_bytes + tar_bytes)}", flush=True)
    print(f"Stream plan   : {PLAN_PATH}", flush=True)


if __name__ == "__main__":
    main()
