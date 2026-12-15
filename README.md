# gene-ngs: Five-Layer Physical Truth Auditing & Controllable GRCh38 Targeted Cancer Sequencing Benchmark

This repository provides the end-to-end generation, five-layer physical truth auditing framework, standalone auditing CLI, multi-caller/CNVkit/aligner benchmarking suite, wet-lab SEQC2 validation code, and frozen verification artifacts supporting:

> **Five-layer physical truth auditing diagnoses hidden failure modes in targeted somatic cancer sequencing**  
> Yanlong Li (ORCID: `0009-0004-2203-7434`), Zhangyi Shen* (ORCID: `0000-0001-7112-6880`), Zhichao Li, Kunpeng Ji, Ao Dong, Wenjie Li, Fulong Chen  
> *NAR Genomics and Bioinformatics* (submitted)

## Release Status & Persistent Identifiers

- **Zenodo Code & Structured Evaluation Archive (`v3.2.4-nargab`)**: [10.5281/zenodo.25233324](https://doi.org/10.5281/zenodo.25233324) (MIT License for software; CC-BY 4.0 for original structured evaluation outputs; tarball `gene-ngs-v3.2.4-nargab-zenodo.tar.gz`, SHA-256 `ca98b627b18ee2e6f4c297470b080e485ca68dab9d0a52b63dcfcc0e5c72371e`; bit-identical immutable snapshot of GitHub release tag `v3.2.4-nargab` / commit `2b8c4c3` including root `Dockerfile`, `CITATION.cff`, `LICENSE`, `environment_nargab.yml`, `requirements_nargab.txt`, full 10-arm 54-event end-to-end simulated-read opaque artifacts, paired VarDictJava status audit, and all publication figures/manifests; historical tags `v3.2-nargab` through `v3.2.4-nargab` remain immutable).
- **ScienceDB Dataset Record (`V3`, 24.60 GiB, 1,248 PE150 FASTQ pairs)**: [10.57760/sciencedb.0131a](https://doi.org/10.57760/sciencedb.0131a) (ODbL 1.0)
  - **Version 3 (V3)**: **53 files (`24.60 GiB` / `26.41 GB` decimal)** prepared for ScienceDB, including `42` directly downloadable core/manifest/audit/figure files (with `manifests/v3_sequencing_sample_manifest_1248.tsv`, 5-layer physical/novelty audits, `evaluation/p0_04_denovo_vep_annotations_3569.tsv.gz`, `evaluation/p0_04_tmb_and_vep_audit_report.json`, and `evaluation/p2_statistical_audit_2000boot_groupkfold.json`), `10` modular uncompressed `.tar` FASTQ archives (`< 3.5 GiB` each), and `MANIFEST_V3_UPLOAD_SHA256.txt` (`52` hashed objects excluding self).
  - **Version 2 (V2)** & **Version 1 (V1)**: Publicly archived on ScienceDB; historical V2 verification source remains preserved in [`V2_CODE_RELEASE.md`](V2_CODE_RELEASE.md) and `gene-ngs-v2.0.0-source.tar.gz`.
- **Code Release**: `v3.2.4-nargab` (MIT License) — pinned environments in [`environment_nargab.yml`](environment_nargab.yml) and [`requirements_nargab.txt`](requirements_nargab.txt), reproducible container in [`Dockerfile`](Dockerfile), and citation metadata in [`CITATION.cff`](CITATION.cff). All NARGAB auditing and benchmarking scripts (`src/nargab/`, `src/nargab_rev2/`) resolve repository and executable paths portably via `Path(__file__)`, `$GENE_NGS_ROOT` and `$PATH` with zero hardcoded local directories (verified in a fresh directory outside the author workspace). Legacy frozen V3 generation/smoke scripts (`src/v3/`, `scripts/v3_reproducibility_smoke_test.sh`) remain unaltered for ScienceDB V3 provenance and require local staging of `data/v3_release`, GRCh38 FASTA and bioconda binaries. See also [`V3_CODE_RELEASE.md`](V3_CODE_RELEASE.md) and [`docs/reproducibility.md`](docs/reproducibility.md).
- **Standalone Short-Variant Auditor CLI**: [`src/nargab_rev2/physical_truth_audit_cli.py`](src/nargab_rev2/physical_truth_audit_cli.py) (scoped explicitly to SNVs, indels and *cis*-MNVs with configurable caller operating-point profiles `freebayes_qual_a`, `freebayes_ao5_af4`, `lofreq_op_a`, `vardict_op_b`, `custom`; exact local-allele CIGAR/homopolymer BAM verification; variant-supporting-read MAPQ statistics; and FASTQ-vs-BAM conflict detection; full multi-modality CNA/SV/FP/RTG analyses reside in dedicated scripts below). Verified by [`src/nargab_rev2/test_physical_truth_audit_cli.py`](src/nargab_rev2/test_physical_truth_audit_cli.py).

### Quickstart Navigation: Standalone Short-Variant CLI vs. Full Multi-Modality Study Suite

- **Standalone Short-Variant Auditor CLI (Third-Party Users, Pure Python 3.10):** `src/nargab_rev2/physical_truth_audit_cli.py` (SNVs, indels, *cis*-MNVs; zero binary compilation required; EDAM I/O schema in Supplementary Note 6).
- **Full Multi-Modality CNA / SV / Multi-Caller Study Scripts:** `src/nargab/` & `src/nargab_rev2/run_mc*.py` (reproducible via `Dockerfile` + `environment_nargab.yml` with pinned bioconda/BioContainers tools).

```bash
# 1. Zero-data unit test suite (smoke + BAM indel/homopolymer + profiles + conflict matrix; works in any fresh clone)
python src/nargab_rev2/test_physical_truth_audit_cli.py --unit-only

# 2. Reproduce the 200-event feature-level controlled diagnostic benchmark in any fresh clone
python src/nargab_rev2/run_mc1_fault_benchmark.py

# 3. Partial Real-Data Mode on any real BAM + VCF + GRCh38 short-variant truth TSV
python src/nargab_rev2/physical_truth_audit_cli.py \
  --fasta GRCh38.primary.fa \
  --truth truth_variants.tsv \
  --bam sample.bam \
  --vcf caller.vcf.gz \
  --profile freebayes_qual_a \
  --out audit_results.json

# 4. Containerized reproduction (optional Docker build)
docker build -t gene-ngs:v3.2.4-nargab .
docker run --rm gene-ngs:v3.2.4-nargab python src/nargab_rev2/test_physical_truth_audit_cli.py --unit-only
```

### NARGAB Benchmarking & Auditing Modules (`src/nargab/`, `src/nargab_rev2/`, `evaluation/nargab_rev2/`)
- `src/nargab_rev2/physical_truth_audit_cli.py` & `test_physical_truth_audit_cli.py`: Standalone **short-variant** (SNV, indel, *cis*-MNV) truth-event auditor CLI with configurable caller profiles, exact local-allele CIGAR/homopolymer BAM inspection, strong/weak FASTQ-vs-BAM conflict detection (`BAM AO >= 2`), and zero-data + optional SEQC2 regression tests.
- `src/nargab_rev2/run_mc1_fault_benchmark.py`, `run_mc1_realpipeline_benchmark.py`, `run_rev3_targeted_audits.py`, `run_rev4_final_reconciliation.py` & `run_rev5_p1_upgrades.py`: Four-tier diagnostic evidence suite separating the 54-event **end-to-end `wgsim` simulated-read pipeline benchmark** (Flat Single-Label `55.6%`, Flat Multi-Label `87.0%`, Full 5-Layer `96.3%` — `+9.3 pp` pure hierarchical gating gain; per-event artifacts archived in `evaluation/nargab_rev2/mc1_realpipeline_54_artifacts/`), the 200-event **feature-level controlled benchmark** (Flat Single-Label `72.0%`, Flat Multi-Label `90.0%`/`92.0%`, Full 5-Layer `100.0%` — `+8.0–10.0 pp` hierarchical gating gain), leave-one-layer-out ablations, 48-event synthetic feature-perturbation stress test, multi-scale SEQC2 block sign-flip & exploratory Holm multiplicity tables, paired VarDictJava `StrongSomatic`/`LikelySomatic` audit, FreeBayes high-ploidy PoN specificity (`p = 2, 10, 20`), `CNVkit CDKN2B` `mask_bad_bins` causal proof, and Kish effective sample-size covariate diagnostics.
- `src/nargab_rev2/run_mc2_confirmatory_200.py`: Isolated 200-sample simulated confirmatory cohort runner (zero patient/sample/template/seed overlap).
- `src/nargab_rev2/run_mc3_freebayes_mechanism.py`: 123-BAM, 792-call FreeBayes mechanism sweep across VAF, depth, calling mode, ploidy, prior flags, BQ and MQ.
- `src/nargab_rev2/run_mc4_addons_and_analyze.py`: Selected-factor 8-configuration `CNVkit` intervention + simulated XY/XX sex-ploidy and 10-normal specificity controls.
- `src/nargab_rev2/run_mc5_ref_mapq_ablation.py`: 5-arm GRCh38 reference-assembly (Full+ALT / Primary / `bwa-postalt`) and relaxed MAPQ ablation.
- `src/nargab_rev2/run_mc6_mc9_analyze.py` & `run_mc7_external_eval.py`: Unified identical-BAM 3-tier (`rtg vcfeval`) scoring, full 600-tumour BAM audit, and external wet-lab SEQC2 HCC1395/HCC1395BL + 194× real-background spike-in + independent `wgsim` validation.
- `src/nargab_rev2/run_mc8_stats_and_final_audit.py` & `audit_final_manuscript.py`: `B = 10,000` cluster-paired bootstrap/TOST/Holm inference and automated manuscript/checksum verification.

---

## Frozen V3 Dataset Architecture & Baseline Summary

- **Unified 1,248-Sample Sequencing Manifest**: [`manifests/v3_sequencing_sample_manifest_1248.tsv`](manifests/v3_sequencing_sample_manifest_1248.tsv) (exact 1:1 / 1:2 / 1:9 linkage across all `1,248` PE150 pairs; `560` synthetic templates linked + `9,440` tabular-only).
- **Frozen Generative Model**: `data/v3_release/model/v3_gamma_logistic_configB_frozen.npz` (`SHA-256: c1e37bee7ac418f612743da8d5d6ef382fa9215042456b22932ded4b4666b018`).

## Key Architectural Upgrades in V3 (vs. V1/V2)

1. **Strict Patient-Level Split Isolation**: Source MSK-IMPACT 2017 (10,336 patients / 10,945 samples) partitioned strictly by patient into **60% Train (6,201 pts / 6,556 samples) / 20% Val (2,067 pts / 2,185 samples) / 20% Locked Blind Test (2,068 pts / 2,204 samples)** with zero patient overlap across 562 multi-sample patients.
2. **Joint Parametric Generator (No CTGAN, No LLM Screening)**: Clinical covariates and multi-modality somatic alterations (SNV/Indel/MNV, mutually exclusive 3-state CNA, and DNA fusions) are generated jointly from a frozen **Hierarchical Gamma-Logistic Latent-Factor Model** (`K=48`, pure-NumPy `PCG64` bitwise deterministic, zero anatomical sex–cancer conflicts, mechanistic TMB computed strictly from nonsynonymous mutations per panel Mb).
3. **100% Zero-Surrogate GRCh38 Liftover**: All **78,142 / 78,142 (100.0%)** source mutations (`62,669` Train+Val + `15,473` Blind) lifted `hg19 -> GRCh38` with VCF left-normalization and bidirectional reference verification (`0` excluded, `0 REF=ALT`, `0` surrogates). The 10,000 synthetic records contain **69,958** GRCh38 variants (including 5.1% *de novo* BED-targeted SNVs audited by Ensembl Release 116 VEP: `97.25%` CDS, `76.27%` nonsynonymous), **26,375** gene-footprint CNAs (`AMP_CN6`, `HOMDEL_CN0`, `HEMDEL_CN1_LOH`), and **1,690** DNA fusions across all four breakend orientations (`3to5`, `5to3`, `3to3`, `5to5`).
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
| **CNA (`CNVkit`)** | `AMP_CN6` recall `93.42%` / PPV `92.60%` (BAM depth `100.0%`); `HOMDEL_CN0` recall `82.04%` (`90.59%` on `>=3` exons; BAM depth `97.47%`), pooled PPV `7.19%` / **autosomal PPV `54.05%`**; `HEMDEL_CN1_LOH` `7/9` | **`93.59%` (`4,964/5,304`)** of diploid HOMDEL FPs arise on `chrX` (unsexed ploidy normalisation; only `340` autosomal FPs); `HEMDEL_CN1_LOH` (`n=9`) is depth-only `CN=1` (no germline BAF-LOH), exploratory only. |
| **DNA Fusions (`Delly 2.8.2 sr`)** | `V3_Main` PASS `97.71% (171/175)` (raw FASTQ `≥2` junction reads `99.43%`, `≥1` `100.0%`); `RealPaired` `100% (19/19)`; `PoN` `0/8` | All 4 orientations validated; 4 misses = 1 single-read low-AF (`CDKN2A`) + 3 Delly misses despite `20–63` FASTQ & `5–39` BAM reads. |
| **Zero-Mutation `FPR/Mb`** | `0` FPs across `129` unique negative controls (`148.612 Mb`): **`0.000 / Mb`**; PoN raw BAM base error **`0.120%`** | Exact 95% upper bound: `0.0202/Mb` (1-sided) / `0.0248/Mb` (2-sided); cleanly separates background read noise from caller specificity. |
| **Unique Novelty & Fair Comparison** | **`3,445`** full-source-unseen unique GRCh38 BED-targeted SNV alleles (`3,349` CDS; `2,604` VEP nonsyn.; `3,213` loci); **`94.5%`** (`7,521/7,958`) unseen sample gene-set profiles; Fig. 4c standardised `V3->Real` `87.63% -> 96.22%` (vs. `95.15%`) | Complements—does not replace—direct real-variant simulation; raw Fig. 4c gap reflects `11.07%` `<5%` VAF in `V3_Main` vs. `0.0%` in `RealPaired`. |
| **5-Layer Physical Truth Audit** | Layer 1->2 injection **`100.0%` (`16,389/16,389`)** across all `1,248` samples; Layer 3a raw-FASTQ `≥2`-read support `94.8–100.0%` (`6,719` events) | Caller- & aligner-independent audit archived in [`evaluation/v3_release/p0_03_physical_truth_audit_report.json`](evaluation/v3_release/p0_03_physical_truth_audit_report.json) & `p0_03_event_level_physical_audit.tsv.gz`. |

## Repository Structure (`src/v3/`, `scripts/`, `evaluation/v3_release/`)

- `src/v3/stage0_split_and_audit.py` & `materialize_isolated_splits.py`: Patient-level 60/20/20 split isolation & cryptographic vault verification.
- `src/v3/stage1a_liftover_and_bed_pilot.py`, `stage1b_v3_clean_pilot.py`, `stage1c_pilot_reads_and_callers.py`, `stage1c_somatic_reval.py`: Gated falsification pilot modules.
- `src/v3/patch_pre_freeze_audit.py`: 5 pre-freeze honesty patches (TMB reconciliation, 2×2 generator×rules factorial, U1/U2 boundary, SV/CNA funnel, 3-space MIA).
- `src/v3/full_01_freeze_and_generate_tabular.py`: Freeze Config B `.npz` and deterministically generate the 10,000-record GRCh38 V3 tabular cohort.
- `src/v3/full_02_single_shot_blind_tabular_and_liftover.py`: Single-shot locked 20% blind-test evaluation.
- `src/v3/full_03_generate_and_call_ngs.py`: Full 1,248-sample PE150 NGS simulation, minimap2 alignment, LoFreq/CNVkit/Delly calling, and U4 2×2 read-vs-table evaluation.
- `src/v3/p0_honesty_audit.py`: Post-hoc stratified audit (CNA exon/purity/PPV, Indel subclasses, MNV 3-line split, U1–U3 paired bootstrap, 2,031-feature 5-fold CV discriminator, exact Poisson/Clopper-Pearson FPR upper bounds, unified TMB KS table).
- `src/v3/p0_01_unique_value_and_fair_comparison.py`: Unique allele/locus & combination novelty vs. Train & full `10,945` public source, equal-budget multi-modality coverage, and Fig. 5c covariate standardisation.
- `src/v3/p0_02_unified_manifest_and_verify.py`: Unified 18-column `manifests/v3_sequencing_sample_manifest_1248.tsv` generator and exhaustive disk/SHA-256/TAR/truth-key verifier.
- `src/v3/p0_03_physical_truth_audit.py`: Caller- and aligner-independent 5-layer physical truth audit (`Intended -> Injected -> Raw FASTQ -> Independent BAM -> Called`) and CNVkit `chrX` diploid FP audit.
- `src/v3/p0_04_tmb_and_vep_audit.py`: Unified coding-Mb TMB definition/denominator audit and Ensembl Release 116 VEP (`GRCh38.p14`) consequence annotation of all `3,569` *de novo* SNVs (`evaluation/v3_release/p0_04_*`).
- `src/v3/full_04_figures_and_release_bundle.py` & `redraw_v3_publication_figures.py`: Publication figures (300-DPI PNG + vector PDF) and release manifest generation.
- `scripts/v3_reproducibility_smoke_test.sh`: `<2 min` bitwise reproducibility verification script.
- `scripts/build_v3_upload_bundle.py`, `scripts/upload_v3_to_scidb_ftp.py` & `scripts/upload_v3_delta_to_scidb_ftp.py`: ScienceDB 53-file packaging, zero-copy tar-streaming FTP uploader, and delta-only FTP updater.

## Quick Verification After Downloading V3 from ScienceDB

```bash
# 1. Verify all 52 hashed objects (53 uploaded files incl. manifest and 10 .tar FASTQ archives)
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
