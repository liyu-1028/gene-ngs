# V3 Reproducibility & Verification Guide

## 1. Dataset Version & Access Status

- **ScienceDB Record**: [DOI 10.57760/sciencedb.0131a](https://doi.org/10.57760/sciencedb.0131a)
- **Version 3 (V3)**: Submitted for ScienceDB platform review (`44` files, `24.60 GB`). Once ScienceDB approves V3 for public download, verify all downloaded files against `MANIFEST_V3_UPLOAD_SHA256.txt` before citing V3 as an externally verified public archive.
- **Historical V2 Reference**: For V2 archival checks, see [`V2_CODE_RELEASE.md`](../V2_CODE_RELEASE.md) and `gene-ngs-v2.0.0-source.tar.gz`.

---

## 2. Software Environments

V3 uses two clean Python 3.10 / bioinformatics environments (tested on Ubuntu 22.04 via `micromamba`):

1. **Core Python & Alignment/CNA Environment (`v3-bio`)**:
   - Python 3.10 packages pinned in [`requirements.txt`](../requirements.txt) (`numpy==1.26.4`, `pandas==2.3.3`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `matplotlib==3.10.9`, `pysam`, `pyliftover`)
   - CLI tools: `minimap2`, `samtools`, `bcftools`, `cnvkit`
2. **Somatic Variant & Structural Variant Callers Environment (`v3-callers`)**:
   - `lofreq==2.1.5`
   - `delly==2.8.2`
   - `samtools>=1.20`, `bcftools>=1.20`

---

## 3. Verifying a Downloaded ScienceDB V3 Release

After downloading all 44 files from ScienceDB V3 into `<V3_DIR>`:

```bash
cd <V3_DIR>

# Step 1: Verify every uploaded file (including all 10 .tar FASTQ bundles)
sha256sum -c MANIFEST_V3_UPLOAD_SHA256.txt

# Step 2: Unpack all 10 FASTQ archives into fastq/{pon,main_v3,real_paired,stress_grid}/
for f in fastq_archives/*.tar; do tar -xf "$f"; done

# Step 3: Verify all 2,508 unpacked core + FASTQ files byte-for-byte
sha256sum -c MANIFEST_V3_ORIGINAL_2508_SHA256.txt
```

To verify bitwise tabular sampling determinism (`PCG64`), `0 REF=ALT`, and dual-run PE150 FASTQ MD5 identity (requires local GRCh38 FASTA for Step 2 of the smoke test):

```bash
V3_RELEASE_DIR=<V3_DIR> bash scripts/v3_reproducibility_smoke_test.sh
```

---

## 4. Full End-to-End Pipeline Reproduction (From Public cBioPortal Source)

Download the public MSK-IMPACT 2017 source cohort (`msk_impact_2017.tar.gz`, ODbL) from cBioPortal DataHub and GRCh38 reference FASTA (`GRCh38.primary_assembly.genome.fa` + `hg19ToHg38.over.chain.gz`), then run:

```bash
# Stage 0: Patient-level 60/20/20 split & isolated vault materialization
python3 src/v3/stage0_split_and_audit.py
python3 src/v3/materialize_isolated_splits.py

# Stage 1: Gated liftover, Config B latent-factor pilot, and pre-freeze audits
python3 src/v3/stage1a_liftover_and_bed_pilot.py
python3 src/v3/stage1b_v3_clean_pilot.py
python3 src/v3/patch_pre_freeze_audit.py

# Full V3 Release: Freeze Config B, generate 10,000 records, single-shot blind test
python3 src/v3/full_01_freeze_and_generate_tabular.py
python3 src/v3/full_02_single_shot_blind_tabular_and_liftover.py

# Full 1,248-sample PE150 NGS cohort, callers, U4 2x2, P0 audit, and figures
python3 src/v3/full_03_generate_and_call_ngs.py
python3 src/v3/p0_honesty_audit.py
python3 src/v3/full_04_figures_and_release_bundle.py
```

---

## 5. Explicit Interpretation Limits

- **Not a Clinical / ML Replacement**: Non-circular held-out driver prediction (`U1 = 0.6827` vs. `TRTR 0.7403`, gap `-0.0576`), cancer-type classification (`U2 = 0.8372` vs. cancer-marginal baseline `W0 0.8328`, `p = 0.2444` NS), and 2,031-feature 5-fold CV discriminability (`HGB AUROC = 0.6524`) show that V3 captures marginals and canonical pathway pairs without eliminating multivariate separability.
- **Not a Formal Privacy Guarantee**: Source MSK-IMPACT 2017 data are publicly licensed under ODbL. The 3-space DCR MIA (`0.491–0.522` vs. bootstrap `0.721–0.815`) is a **memorization audit**, not differential privacy (DP).
- **Caller-Specific Boundaries**:
  - **MNV**: LoFreq 2.1.5 splits MNVs into adjacent SNVs (`0/94` exact MNV), despite `94.68% (89/94)` BAM cis-phasing; dedicated haplotype callers are required for exact MNV benchmarking.
  - **CNA**: `AMP_CN6` achieves `93.42%` recall / `92.60%` PPV, whereas `HOMDEL_CN0` achieves `82.04%` overall recall (`90.59%` on `>=3`-exon genes) with only `7.19%` naive single-threshold gene-median PPV (requires segmented calling). `HEMDEL_CN1_LOH` (`n = 9`) is exploratory only.
  - **Zero-Mutation Controls**: `0` FPs across `129` unique negative controls (`148.612 Mb`) yields `0.000 FP/Mb` with exact 95% upper bounds of `0.0202/Mb` (one-sided) and `0.0248/Mb` (two-sided).
