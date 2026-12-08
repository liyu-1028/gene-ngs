# V3 Code Release (`v3.0.2`)

## Scope & Synchronization

This `v3.0.2` release extends `v3.0.1` (synchronized with **Version 3 (V3)** of the ScienceDB dataset record [10.57760/sciencedb.0131a](https://doi.org/10.57760/sciencedb.0131a)) by adding the unified coding-Mb TMB audit, full Ensembl Release 116 VEP (`GRCh38.p14`) consequence annotation of all `3,569` *de novo* BED-targeted SNVs (`evaluation/v3_release/p0_04_*`), the 2,000-draw patient-clustered bootstrap & `StratifiedGroupKFold` report (`p2_statistical_audit_2000boot_groupkfold.json`), and synchronized 53-file ScienceDB V3 packaging.

- **Code Release Tag**: `v3.0.2` (MIT License)
- **ScienceDB Dataset Record**: <https://doi.org/10.57760/sciencedb.0131a> (Version 3 — synchronized 53-file package)
- **Frozen Generator Artifact** (hosted in ScienceDB V3 `model/v3_gamma_logistic_configB_frozen.npz`):
  - SHA-256: `c1e37bee7ac418f612743da8d5d6ef382fa9215042456b22932ded4b4666b018`
- **ScienceDB V3 Package Size**: **53 files (`24.60 GiB` / `26.41 GB` decimal)**, including 42 directly downloadable core/manifest/evaluation/figure files (incorporating `manifests/v3_sequencing_sample_manifest_1248.tsv`, all novelty/linkage/5-layer physical audit artifacts, Ensembl Release 116 VEP annotations `evaluation/p0_04_denovo_vep_annotations_3569.tsv.gz`, `evaluation/p0_04_tmb_and_vep_audit_report.json`, and `evaluation/p2_statistical_audit_2000boot_groupkfold.json`), 10 uncompressed `.tar` FASTQ archives (`166.86 MB – 3.24 GB` each, containing all `2,496` `.fastq.gz` files / `1,248` PE150 pairs without splitting any R1/R2 pair), and `MANIFEST_V3_UPLOAD_SHA256.txt` (`52` hashed objects) + `MANIFEST_V3_ORIGINAL_2508_SHA256.txt`.

## V3 Pipeline Modules (`src/v3/`)

| Script | Role |
|---|---|
| `src/v3/stage0_split_and_audit.py` | Patient-level 60/20/20 split, multi-sample leakage audit, and source TMB formula check (`R^2 = 0.999347`). |
| `src/v3/materialize_isolated_splits.py` | Physical separation of `isolated_dev/` (Train+Val) and `locked_vault/` (Blind Test) with `VAULT_SHA256.json`. |
| `src/v3/stage1a_liftover_and_bed_pilot.py` | Bidirectional `hg19 -> GRCh38` mutation/SV liftover, VCF left-normalization, and compact IM3/IM5 BED construction. |
| `src/v3/stage1b_v3_clean_pilot.py` | Hierarchical Gamma-Logistic Latent-Factor Model (`Config B`: `K=48, reg_w=0.25, reg_z=0.06`, pure-NumPy `PCG64`). |
| `src/v3/stage1c_pilot_reads_and_callers.py` | Deterministic GRCh38 PE150 targeted hybrid-capture simulator (SNV, Indel, cis-phased MNV, CNA, 4-orientation DNA fusion) and caller harness. |
| `src/v3/stage1c_somatic_reval.py` | Pilot LoFreq 2.1.5 + Delly 2.8.2 + CNVkit operating-point benchmark. |
| `src/v3/patch_pre_freeze_audit.py` | Five pre-freeze honesty audits (TMB reconciliation, V2 archive/2×2 factorial attribution, U1/U2 boundary, SV/CNA funnel, 3-space MIA). |
| `src/v3/full_01_freeze_and_generate_tabular.py` | Freezes Config B `.npz` and generates the 10,000-record GRCh38 V3 tabular cohort & ground-truth tables. |
| `src/v3/full_02_single_shot_blind_tabular_and_liftover.py` | Single-shot unsealing & evaluation against the 20% locked blind test (`2,068` unseen patients / `2,204` samples). |
| `src/v3/full_03_generate_and_call_ngs.py` | Full 1,248-sample PE150 NGS cohort (`8` PoN + `500` Main + `200` RealPaired + `540` StressGrid), alignment, calling, and U4 2×2 evaluation. |
| `src/v3/p0_honesty_audit.py` | Post-hoc stratified honesty audit across 7 validation axes (zero retraining, zero retuning). |
| `src/v3/p0_01_unique_value_and_fair_comparison.py` | Unique GRCh38 allele/locus novelty vs. Train & full `10,945` public source (`3,445` full-source unseen alleles; `94.5%` unseen sample gene sets), 50-draw equal-budget multi-modality coverage, and Fig. 5c direct covariate standardisation (`87.63% -> 96.22%` vs. `95.15%`). |
| `src/v3/p0_02_unified_manifest_and_verify.py` | Generates unified 18-column `manifests/v3_sequencing_sample_manifest_1248.tsv` (explicit 1:1 / 1:2 / 1:9 cohort cardinalities) and verifies `0` missing FASTQs, SHA-256 entries, `.tar` members, split R1/R2 pairs, or unresolved truth keys. |
| `src/v3/p0_03_physical_truth_audit.py` | Caller- and aligner-independent 5-layer physical truth audit (`Intended -> Injected [100.0%] -> Raw FASTQ Read-Supported -> Independent BAM Cross-Check -> Called`), FN root-cause taxonomy, and CNVkit `chrX` (`93.59%` of diploid HOMDEL FPs) vs. autosomal (`54.05%` PPV) audit. |
| `src/v3/p0_04_tmb_and_vep_audit.py` | Unified coding-Mb TMB definition/denominator audit across $N=6{,}556$ and $N=10{,}000$ draws and Ensembl Release 116 VEP (`GRCh38.p14`) consequence annotation of all `3,569` *de novo* BED-targeted SNVs (`3,552` unique alleles). |
| `src/v3/full_04_figures_and_release_bundle.py` & `redraw_v3_publication_figures.py` | Publication figures (PNG/PDF) and release SHA-256 manifest generation. |

## Verification & Packaging Scripts (`scripts/`)

- `scripts/v3_reproducibility_smoke_test.sh`: End-to-end `<2 min` smoke test checking frozen `.npz` SHA-256, pure-NumPy `PCG64` bitwise sampling determinism, `0 REF=ALT` in `v3_truth_variants_grch38.tsv`, and dual-run PE150 FASTQ MD5 identity.
- `scripts/build_v3_upload_bundle.py`: Organizes the 53-file ScienceDB upload bundle and exact deterministic tar-stream plan (`DeterministicTarStream`).
- `scripts/upload_v3_to_scidb_ftp.py`: Generic resumable, zero-copy tar-streaming FTP uploader for ScienceDB (credentials provided via `--user` / interactive hidden password prompt; no hardcoded credentials).
- `scripts/upload_v3_delta_to_scidb_ftp.py`: Delta-only ScienceDB FTP updater (verifies untouched `.tar` archives and core files first, uploads only changed/new loose files + updated SHA-256 manifest, and performs 53/53 post-upload verification).

## Tracked Manifest & Evaluation Reports (`manifests/`, `evaluation/v3_release/`)

- `manifests/v3_sequencing_sample_manifest_1248.tsv` (unified 18-column 1,248-sample linkage manifest)
- `evaluation/v3_release/V3_FINAL_EXPERIMENT_SUMMARY.md`
- `evaluation/v3_release/full_01_freeze_tabular_report.json`
- `evaluation/v3_release/single_shot_blind_tabular_report.json`
- `evaluation/v3_release/full_ngs_and_u4_report.json`
- `evaluation/v3_release/p0_audit_report.json`
- `evaluation/v3_release/p0_01_unique_value_and_fair_comparison.json` & `p0_01_fig5c_stratified_breakdown.tsv`
- `evaluation/v3_release/p0_02_linkage_verification_report.json`
- `evaluation/v3_release/p0_03_physical_truth_audit_report.json` & `p0_03_event_level_physical_audit.tsv.gz`
- `evaluation/v3_release/p0_04_tmb_and_vep_audit_report.json` & `p0_04_denovo_vep_annotations_3569.tsv.gz`
- `evaluation/v3_release/figures/fig{1..5}_*.{png,pdf}`
- `evaluation/v3_release/p2_statistical_audit_2000boot_groupkfold.json`

## Release Boundary

No raw patient-derived source tables, FASTQ reads, reference genomes, credentials, or private tokens are stored in this Git repository. Historical V2 verification materials remain archived in [`V2_CODE_RELEASE.md`](V2_CODE_RELEASE.md) and `gene-ngs-v2.0.0-source.tar.gz`.
