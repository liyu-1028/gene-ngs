# gene-ngs: V3 Reproducibility Code for Synthetic Pan-Cancer Genomic Records & Controllable GRCh38 Targeted Sequencing Reads

This repository provides the end-to-end generation, blind-test evaluation, physical NGS simulation/calling, P0 honesty audit, and verification code supporting **Version 3 (V3)** of the **Synthetic pan-cancer genomic records linked to controllable targeted sequencing reads (MSK-IMPACT 2017 V3 benchmark)** dataset.

## Release Status

- **ScienceDB Dataset Record**: [10.57760/sciencedb.0131a](https://doi.org/10.57760/sciencedb.0131a)
  - **Version 3 (V3)**: **Submitted for ScienceDB platform review** (44 files, `24.60 GB`, including 10 modular uncompressed `.tar` FASTQ archives `< 3.5 GB` each). Do not cite V3 as publicly approved until ScienceDB completes its review and the V3 public download passes `MANIFEST_V3_UPLOAD_SHA256.txt`.
  - **Version 2 (V2)** & **Version 1 (V1)**: Publicly archived on ScienceDB; historical V2 verification source remains preserved in [`V2_CODE_RELEASE.md`](V2_CODE_RELEASE.md) and `gene-ngs-v2.0.0-source.tar.gz`.
- **Code Release**: `v3.0.0` (MIT License) — see [`V3_CODE_RELEASE.md`](V3_CODE_RELEASE.md) and [`docs/reproducibility.md`](docs/reproducibility.md).
- **Frozen Generative Model**: `data/v3_release/model/v3_gamma_logistic_configB_frozen.npz` (`SHA-256: c1e37bee7ac418f612743da8d5d6ef382fa9215042456b22932ded4b4666b018`).

## Key Architectural Upgrades in V3 (vs. V1/V2)

1. **Strict Patient-Level Split Isolation**: Source MSK-IMPACT 2017 (10,336 patients / 10,945 samples) partitioned strictly by patient into **60% Train (6,201 pts / 6,556 samples) / 20% Val (2,067 pts / 2,185 samples) / 20% Locked Blind Test (2,068 pts / 2,204 samples)** with zero patient overlap across 562 multi-sample patients.
2. **Joint Parametric Generator (No CTGAN, No LLM Screening)**: Clinical covariates and multi-modality somatic alterations (SNV/Indel/MNV, mutually exclusive 3-state CNA, and DNA fusions) are generated jointly from a frozen **Hierarchical Gamma-Logistic Latent-Factor Model** (`K=48`, pure-NumPy `PCG64` bitwise deterministic, zero anatomical sex–cancer conflicts, mechanistic TMB computed strictly from nonsynonymous mutations per panel Mb).
3. **100% Zero-Surrogate GRCh38 Liftover**: All **78,142 / 78,142 (100.0%)** source mutations (`62,669` Train+Val + `15,473` Blind) lifted `hg19 -> GRCh38` with VCF left-normalization and bidirectional reference verification (`0` excluded, `0 REF=ALT`, `0` surrogates). The 10,000 synthetic records contain **69,958** GRCh38 variants (including 5.1% *de novo* coding SNVs), **26,375** gene-footprint CNAs (`AMP_CN6`, `HOMDEL_CN0`, `HEMDEL_CN1_LOH`), and **1,690** DNA fusions across all four breakend orientations (`3to5`, `5to3`, `3to3`, `5to5`).
4. **Controllable PE150 Targeted Sequencing Benchmark (`1,248` FASTQ Pairs, `2,496` `.fastq.gz` Files)**:
   - `Normal_PoN` (`8` diploid normals: 4 IM5 + 4 IM3 at `120x`)
   - `V3_Main_120x` (`500` natural-purity synthetic tumors at `120x`, panel-matched IM3/IM5)
   - `RealPaired` (`200` blind-test real-call pairs at `120x`: 100 Direct vs. 100 V3Schema with matched sequencing seeds — `100/100` identical calls, `TOST p = 0.0`)
   - `StressGrid` (`540` FASTQ pairs: 60 templates including 6 zero-mutation negative controls × 3 purities `{0.10, 0.25, 0.60}` × 3 depths `{30x, 80x, 180x}`)

## Honest Benchmark Summary & Scope Boundaries

Full consolidated metrics and P0 audit tables are tracked in [`evaluation/v3_release/V3_FINAL_EXPERIMENT_SUMMARY.md`](evaluation/v3_release/V3_FINAL_EXPERIMENT_SUMMARY.md) and [`evaluation/v3_release/p0_audit_report.json`](evaluation/v3_release/p0_audit_report.json):

| Benchmark Axis | Single-Shot Locked Blind / 1,248-NGS Result | Scope & Boundary Disclosure |
|---|---|---|
| **TMB Fidelity** | Mechanistic `TMB_KS = 0.0327` (`W1 = 0.732 mut/Mb`, discrete `KS = 0.0273`) | Same-formula mechanistic KS is primary (vs. V2 `0.3832`); raw unrounded floats show real-vs-real tie jump (`0.0985`). |
| **Marginals & Co-Mutation** | `top30_MAE = 0.0087`, `coMut_rho = 0.7321`, **12/12** within-cancer canonical pairs right sign (`rho = 0.8042`), `0` anatomical conflicts | Matches cancer-conditioned marginals and canonical pathway pairs. |
| **Full-Feature Discriminability** | 2,031-feat 5-fold CV (`full_no_purity`): HGB `0.6524 [0.636, 0.670]` (vs. V2 `0.9109`) | Substantial drop (`-0.259`) vs. V2, but multivariate space remains moderately separable; raw purity grid artifact (`0.9856`) disclosed. |
| **3-Space Memorization Audit** | V3 DCR MIA `0.491–0.522` vs. Bootstrap positive control `0.721–0.815` | Memorization diagnostic only — **not** a differential privacy (DP) guarantee. |
| **Non-Circular Utility (`U1/U2/U3`)** | `U1 = 0.6827` vs. `TRTR 0.7403` (`Δ = -0.0576`); `U2 = 0.8372` vs. `W0 0.8328` (`p = 0.2444` NS); `U3 = 0.9141` vs. `W0 0.8991` (`p = 0.0249`) | Partial recovery (`U1` exceeds `0.05` gap; `U2` NS vs. `W0`): supports intended use as workflow benchmark, **not** clinical ML substitute. |
| **Short Variants (`LoFreq 2.1.5`)** | `V3_Main` OP_A `VAF >= 10%` SNV `97.63%`, overall natural-purity SNV `87.80%`, `INS 1–5bp` `83.48%` OP_A / `89.57%` OP_B; precision `99.88%` | Natural-purity low-VAF `SNV` and OP_A `INS 1–5bp` are below `0.90/0.85` gates; `VAF >= 10%` reaches `95.5–97.7%`. |
| **MNV (`n = 94`)** | LoFreq exact MNV `0/94 (0%)`; constituent SNV `87.23%`; BAM cis-phasing `94.68% (89/94)` | LoFreq splits MNVs into adjacent SNVs; exact MNV calling requires a haplotype caller. |
| **CNA (`CNVkit`)** | `AMP_CN6` recall `93.42%` / PPV `92.60%`; `HOMDEL_CN0` recall `82.04%` (`90.59%` on `>=3` exons), naive median-threshold PPV `7.19%`; `HEMDEL_CN1_LOH` `7/9` | `HOMDEL_CN0` requires `>=3` exons and segmented calling for usable PPV; `HEMDEL_CN1` (`n=9`) is exploratory only. |
| **DNA Fusions (`Delly 2.8.2 sr`)** | `V3_Main` PASS `97.71% (171/175)`; `RealPaired` `100% (19/19)`; `PoN` `0/8` (95% upper `36.94%`) | All 4 orientations (`3to5`, `5to3`, `3to3`, `5to5`) validated. |
| **Zero-Mutation `FPR/Mb`** | `0` FPs across `129` unique negative controls (`148.612 Mb`): **`0.000 / Mb`** | Exact 95% upper bound: `0.0202/Mb` (one-sided) / `0.0248/Mb` (two-sided). |

## Repository Structure (`src/v3/`, `scripts/`, `evaluation/v3_release/`)

- `src/v3/stage0_split_and_audit.py` & `materialize_isolated_splits.py`: Patient-level 60/20/20 split isolation & cryptographic vault verification.
- `src/v3/stage1a_liftover_and_bed_pilot.py`, `stage1b_v3_clean_pilot.py`, `stage1c_pilot_reads_and_callers.py`, `stage1c_somatic_reval.py`: Gated falsification pilot modules.
- `src/v3/patch_pre_freeze_audit.py`: 5 pre-freeze honesty patches (TMB reconciliation, 2×2 generator×rules factorial, U1/U2 boundary, SV/CNA funnel, 3-space MIA).
- `src/v3/full_01_freeze_and_generate_tabular.py`: Freeze Config B `.npz` and deterministically generate the 10,000-record GRCh38 V3 tabular cohort.
- `src/v3/full_02_single_shot_blind_tabular_and_liftover.py`: Single-shot locked 20% blind-test evaluation.
- `src/v3/full_03_generate_and_call_ngs.py`: Full 1,248-sample PE150 NGS simulation, minimap2 alignment, LoFreq/CNVkit/Delly calling, and U4 2×2 read-vs-table evaluation.
- `src/v3/p0_honesty_audit.py`: Post-hoc P0 stratified audit (CNA exon/purity/PPV, Indel subclasses, MNV 3-line split, U1–U3 paired bootstrap, 2,031-feature 5-fold CV discriminator, exact Poisson/Clopper-Pearson FPR upper bounds, unified TMB KS table).
- `src/v3/full_04_figures_and_release_bundle.py`: Publication figures (`fig1–fig5`, 300-DPI PNG + vector PDF) and release manifest generation.
- `scripts/v3_reproducibility_smoke_test.sh`: `<2 min` bitwise reproducibility verification script.
- `scripts/build_v3_upload_bundle.py` & `scripts/upload_v3_to_scidb_ftp.py`: ScienceDB 44-file packaging and zero-copy tar-streaming FTP upload tooling.

## Quick Verification After Downloading V3 from ScienceDB

```bash
# 1. Verify all 44 downloaded files (including the 10 .tar FASTQ archives)
sha256sum -c MANIFEST_V3_UPLOAD_SHA256.txt

# 2. Extract the 10 FASTQ .tar bundles back into fastq/<group>/
for f in fastq_archives/*.tar; do tar -xf "$f"; done

# 3. Verify all 2,508 unpacked V3 core + FASTQ files byte-for-byte
sha256sum -c MANIFEST_V3_ORIGINAL_2508_SHA256.txt

# 4. Run the <2 min bitwise determinism smoke test (requires GRCh38 reference for FASTQ step)
V3_RELEASE_DIR=/path/to/downloaded/V3 bash scripts/v3_reproducibility_smoke_test.sh
```

See [`docs/reproducibility.md`](docs/reproducibility.md) and [`V3_CODE_RELEASE.md`](V3_CODE_RELEASE.md) for complete environment setup and full pipeline commands.

## Licence and Citation

Code is released under the [MIT License](LICENSE); the companion ScienceDB dataset is released under [ODbL v1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [`CITATION.cff`](CITATION.cff) for citation metadata.
