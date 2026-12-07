# V3 Full-Scale Experimental, Single-Shot Blind Test & P0 Audit Final Report

**Date**: 2026-12-06  
**Repository**: `/home/lyl/research/gene-ngs`  
**Frozen Generator**: `data/v3_release/model/v3_gamma_logistic_configB_frozen.npz` (`SHA-256: c1e37bee7ac418f612743da8d5d6ef382fa9215042456b22932ded4b4666b018`, fitted strictly on `60% Train`: `6,201` patients / `6,556` samples)  
**Single-Shot Locked Blind Test**: `data/v3_pilot/locked_vault/` (`2,068` unseen patients / `2,204` samples, cryptographically verified via `VAULT_SHA256.json`, `0` overlap with Train/Val, unsealed ONCE after freeze)  
**P0 Post-Hoc Audit**: `evaluation/v3_release/p0_audit_report.json` (zero retraining, zero hyperparameter tuning)

---

## 1. Master Gate Scorecard (Strict Unvarnished PASS / PARTIAL / FAIL / EXPLORATORY / ARCHIVE_GAP)

| Domain / Gate | Pre-Registered Criterion | Measured Result (Blind Test / Full 1,248 NGS) | Honest Status |
|---|---|---|---|
| **Split Isolation & Source TMB** | 0 patient overlap; source TMB $R^2 \ge 0.99$ | 0 overlap across 562 multi-sample patients; source TMB $R^2 = 0.999347$ | **PASS** |
| **V2 Historical Two-Pathway (`1,383 vs 8,945 vs 608`)** | Reconstruct original 10,328-row V1/V2 LLM log | Original 10,328-row CSV & 608-row rejection log absent locally (only 7,667-row `HardRuleOnly` archive exists). Mitigated by 2×2 Generator×Rules factorial (`ΔU2_rules = -0.0010` vs `ΔU2_gen = +0.3455`) & complete LLM removal in V3 | **ARCHIVE_GAP / BLOCKED** (historical log); **PASS** (2×2 attribution) |
| **Liftover & Panel BED** | Excl `<5%`, 0 `REF=ALT`, 0 surrogates, on-target `≥99%` | **78,142/78,142 (100.0%)** mutations (`0` excl, `0 REF=ALT`, `0` surrogates, Fisher $p=1.0$); Blind on-target **IM3 99.76% / IM5 99.73%**; SV **1,935/1,941 (99.69%)** | **PASS** |
| **TMB Fidelity (Primary: Same-Formula Mechanistic KS)** | Mechanistic `TMB_KS ≤ 0.06` | **0.0327** (discrete count KS `0.0273`, 4-dec published `0.0336`, Wasserstein `W1 = 0.732 mut/Mb`; vs V2 mechanistic `0.3832`, `W1 = 6.908`) | **PASS** |
| **Marginals & Co-Mutation** | `top30_MAE ≤ 0.02`, `coMut_rho ≥ 0.70`, 0 anatomical conflicts | `top30_MAE = 0.0087`, `TP53 = 0.4457` (Blind `0.4351`), `sex/panel/cancer TVD = 0.000/0.007/0.029`, **0** anatomical conflicts, pan-cancer `coMut_rho = 0.7321`, **12/12 (100%) within-cancer canonical pairs right sign (`ρ = 0.8042`)** | **PASS** |
| **Full-Feature Real-vs-Synthetic Discriminator (5-Fold CV)** | Substantial reduction vs V2 (`0.911`), disclose residual separability | `full_no_purity` (2,031 feat): **HGB `0.6524 [0.636, 0.670]`**, **RF `0.6270`**, **LR `0.5769`** (vs V2 HGB `0.9109`); `full_purity_decile_harmonized` (2,032 feat): **HGB `0.6615 [0.647, 0.679]`**. Raw unharmonized `PURITY` (`2,033` feat: `Beta` continuous + 0% missing vs MSK-IMPACT 10% deciles + 14% missing): HGB `0.9856` artifact disclosed | **PARTIAL / BOUNDED** (large drop `-0.259` vs V2, but multi-dim space remains moderately separable at `0.65–0.66`) |
| **3-Space Memorization Audit** *(NOT DP/Privacy Claim)* | Positive control `>0.65`, V3 `≤0.55` across all 3 spaces | `Stratified_Bootstrap`: `0.7207–0.8146` (`MatchDelta +32.92%`); `V3_Full_Latent`: **`0.4913–0.5221`** across all 3 spaces (`MatchDelta +0.21%`) | **PASS** (Memorization Audit only) |
| **Non-Circular Downstream Utility (`U1/U2/U3`)** | Within `0.05` of `TRTR` & beat `W0` | `U1`: **0.6827** vs `TRTR 0.7403` (`Δ = -0.0576` **exceeds 0.05**; vs `W0 0.6733`, `+0.0093, p=0.1072` **NS**). `U2`: **0.8372** vs `V2 0.4752` (`+0.3621, p=0.0025` PASS), vs `W0 0.8328` (`+0.0044, p=0.2444` **NS**). `U3`: **0.9141** vs `W0 0.8991` (`+0.0150, p=0.0249` PASS; `TRTR 0.9192`, `Δ = -0.0051`) | **PARTIAL / BOUNDED** (`U1` FAIL vs 0.05 gate; `U2` NS vs `W0`; `U3` PASS vs `W0`) |
| **Short Variants (`V3_Main_120x`, n=500 natural purity)** | `SNV ≥ 0.90`, `1–20bp Indel ≥ 0.85` | **OP_A (`AF≥4%`)**: `SNV` **87.80%** (FAIL overall; **`VAF≥10%`: 97.63%**), `de_novo SNV` **85.87%** (FAIL overall), `DEL 1–5bp` **87.89%** (PASS), `DEL >5bp` **86.21%** (PASS), **`INS 1–5bp` 83.48%** (**FAIL** vs 0.85; **`VAF≥10%`: 95.45%**), `INS >5bp` **93.75%** (PASS). **OP_B (`AF≥2%`)**: `SNV` **88.70%** (FAIL overall; `VAF≥10%`: `97.67%`), `DEL 1–5bp` **92.97%** (PASS), `DEL >5bp` **90.52%** (PASS), **`INS 1–5bp` 89.57% (PASS)**, `INS >5bp` **100.0%** (PASS). Precision **99.88% (OP_A) / 99.79% (OP_B)**; `VAF r = 0.913` | **MIXED / VAF-BOUNDED** (OP_A `INS 1–5bp` & overall natural-purity `SNV` FAIL; `VAF≥10%` all `95.5–97.7%`; OP_B all Indels PASS) |
| **MNV Calling (`V3_Main_120x`, n=94)** | Separate exact vs constituent vs read phasing | **(1) Exact MNV (LoFreq 2.1.5)**: **0.0% (0/94)** — **FAIL / NOT APPLICABLE**; **(2) Constituent-inclusive SNV recovery (LoFreq)**: **87.23% (82/94)** `[79.0%, 92.5%]`; **(3) Physical BAM cis-phasing verification**: **94.68% (89/94)** `[88.1%, 97.7%]`. V3 is NOT a LoFreq MNV benchmark; phased MNVs require a haplotype caller | **FAIL (exact LoFreq)** / **PASS (BAM cis physics)** |
| **CNA (`CNVkit -m amplicon`, n=500)** | `CN=0/6 Recall ≥ 0.90` + usable per-gene PPV | **`AMP_CN6`**: Recall **93.42%** (`1,064/1,139`), **PPV 92.60%** (`≥3 ex & p≥0.25`: Recall **98.91%**, **PPV 97.83%**) -> **PASS**. **`HOMDEL_CN0`**: Recall **82.04%** (`411/501`, **FAIL** overall; `<3 ex`: `50.93%`; **`≥3 ex`: `90.59%`**; **`≥3 ex & p≥0.25`: `99.35%`**), **but naive gene-median threshold PPV = 7.19%** (`411 TP` vs `5,307 FP` across `194,624` diploid gene-samples = `2.72%` per-gene-sample FP at `0.26%` prevalence!) -> **FAIL (PPV) / PARTIAL (Recall on `≥3 ex`)**. **`HEMDEL_CN1_LOH`**: `7/9 (77.78%)` -> **EXPLORATORY / UNDERPOWERED** | **`AMP_CN6` PASS**; **`HOMDEL_CN0` FAIL/PARTIAL** (needs segmented calling for PPV; `≥3 ex` recall 90.6%); **`HEMDEL_CN1` EXPLORATORY** |
| **DNA Fusions (`Delly 2.8.2 sr`, PASS)** | High recall across 4 orientations + low normal FP | `V3_Main_120x` (`137` tumors): **97.71% (171/175)** `[94.3%, 99.1%]` (`3to5 96.4%`, `5to3 100%`, `5to5 100%`, `3to3 96.8%`); `RealPaired`: **100% (19/19)**; `PoN` (`8` normals): **0/8** (1-sided 95% upper `31.23%`, 2-sided `36.94%`) | **PASS** (small PoN upper bound disclosed) |
| **Zero-Mutation `FPR/Mb` (129 unique samples, `148.612 Mb`)** | `FPR/Mb ≤ 1.0` with 95% upper bound | Point estimate **`0.000 / Mb`** (`0` FPs at OP_A & OP_B); exact 1-sided 95% Poisson/CP upper bound = **`0.0202 / Mb`**, 2-sided 95% Garwood/CP upper bound = **`0.0248 / Mb`** | **PASS** |
| **Paired Blind Real-Call Equivalence (`n=100` matched seeds)** | Equivalent Direct vs V3Schema | **100/100 identical** (`Direct 95.15%` vs `V3Schema 95.15%`, `TOST p = 0.0`, `VAF r = 0.9695`, precision `99.45%`) | **PASS** |
| **Controllable Stress Grid (`540` FASTQs)** | Monotonic LoD curves + operating-point trade-off | `p=0.10`: `30×` `10.1%` → `80×` `36.5%/41.4%` → `180×` **`48.5% (OP_A) / 80.0% (OP_B)`**; `p=0.25`: `45.4% → 90.9% → 96.8%`; `p=0.60`: `91.2% → 96.9% → 97.0%`; precision `99.45–100%`, zero-mut `FPR/Mb = 0.000` (95% 2-sided upper `0.0583 / Mb`) | **PASS** |
| **End-to-End Bitwise Determinism** | Identical `.npz` & FASTQ hashes | `scripts/v3_reproducibility_smoke_test.sh` **PASSED** (`.npz` SHA-256, `PCG64` sampling, `0 REF=ALT`, dual-run FASTQ MD5) | **PASS** |

---

## 2. Detailed P0 Audit Tables (All 7 Items Remediated)

### P0-1. CNA Stratified Recall & Per-Gene-Sample Precision/PPV (`V3_Main_120x`, 500 samples, `194,624` diploid gene-sample pairs)

| CNA Class | Stratum | Recall (`TP/N`) | Exact `FP` | **Per-Gene PPV** | Diploid False Rate (per gene-sample) | Honest Scope |
|---|---|---:|---:|---:|---:|---|
| **`AMP_CN6`** | Overall | **93.42%** (`1,064/1,139`) | 85 | **92.60%** | 0.044% | **PASS** |
| **`AMP_CN6`** | `≥3` exons | **93.52%** (`981/1,049`) | 53 | **94.87%** | 0.030% | **PASS** |
| **`AMP_CN6`** | `≥3` exons & `p ≥ 0.25` | **98.91%** (`813/822`) | 18 | **97.83%** | 0.013% | **PASS** |
| **`HOMDEL_CN0`** | Overall | **82.04%** (`411/501`) | 5,307 | **7.19%** | 2.719% | **FAIL** (recall <0.90 & naive median-threshold PPV unusable) |
| **`HOMDEL_CN0`** | `<3` exons | **50.93%** (`55/108`) | 498 | 9.95% | 2.487% | Low-bin gene limitation confirmed |
| **`HOMDEL_CN0`** | `≥3` exons | **90.59%** (`356/393`) | 4,809 | 6.89% | 2.746% | Recall reaches ≥0.90 on `≥3` exons, but naive threshold PPV remains low |
| **`HOMDEL_CN0`** | `≥3` exons & `p ≥ 0.25` | **99.35%** (`307/309`) | 3,287 | 8.54% | 2.340% | High physical signal (`log2` MAE `0.083`), requires CBS/segmented calling (`cnvkit.py call`) rather than single-threshold gene median |
| **`HEMDEL_CN1_LOH`** | Overall | **77.78%** (`7/9`) | — | — | — | **EXPLORATORY / UNDERPOWERED** (`n=9`) |

*Note on denominator*: `diploid_genes_total = 194,624` is the exact sum of diploid **gene-sample pairs** across 500 samples (`194,624` per-gene-sample evaluations, NOT per-bin).

### P0-2 & P0-4. Short-Variant Subclass Gate Table + Three-Line MNV Separation (`V3_Main_120x`, 500 natural-purity tumors)

| Variant Class | OP_A (`AF≥4%`) Overall | OP_A `VAF ≥ 10%` | OP_B (`AF≥2%`) Overall | Pre-Registered Gate & Status |
|---|---:|---:|---:|---|
| `SNV` (`n=3,115`) | **87.80%** (`2,735/3,115`) | **97.63%** (`2,267/2,322`) | **88.70%** (`2,763/3,115`) | Overall natural-purity **FAIL** vs `0.90` (`VAF<5%` = `23.4%`); **`VAF≥10%` PASS (`97.6%`)** |
| `de_novo SNV` (`n=184`) | **85.87%** (`158/184`) | — | **86.41%** (`159/184`) | Tracks catalogued SNVs cleanly; overall natural-purity **FAIL** vs `0.90` |
| `DEL 1–5bp` (`n=256`) | **87.89%** (`225/256`) | **96.88%** (`186/192`) | **92.97%** (`238/256`) | **PASS** (`≥0.85`) at both OP_A & OP_B |
| `DEL >5bp` (`n=116`) | **86.21%** (`100/116`) | — | **90.52%** (`105/116`) | **PASS** (`≥0.85`) at both OP_A & OP_B |
| **`INS 1–5bp` (`n=115`)** | **83.48%** (`96/115`) | **95.45%** (`84/88`) | **89.57%** (`103/115`) | **OP_A FAIL** (`<0.85`; repeat `83.0%` vs non-repeat `83.9%`, low-VAF driven); **OP_B PASS (`89.6%`)** |
| `INS >5bp` (`n=16`) | **93.75%** (`15/16`) | — | **100.0%** (`16/16`) | **PASS** (`≥0.85`) |
| **MNV Line 1: Exact MNV (LoFreq)** | **0.00%** (`0/94`) | — | **0.00%** (`0/94`) | **FAIL / NOT APPLICABLE** (LoFreq splits MNVs; dedicated haplotype caller required) |
| **MNV Line 2: Constituent SNVs (LoFreq)** | **87.23%** (`82/94`) | — | **87.23%** (`82/94`) | Unphased constituent recovery only |
| **MNV Line 3: BAM Read-Level cis-Phasing** | **94.68%** (`89/94`) | — | **94.68%** (`89/94`) | Physical read-level haplotype injection verified |

### P0-3. Non-Circular Downstream Utility Paired Bootstrap (`Locked Blind Test`, 2,204 samples, 400 patient-clustered draws)

| Task | `V3_Full_Latent` [95% CI] | `TRTR_RealTrain` | Gap `V3 - TRTR` | `V3 - W0` [95% CI] (`p`) | `V3 - BurdenOnly` (`p`) | `V3 - V2` (`p`) | Honest Verdict |
|---|---|---|---|---|---|---|---|
| **`U1`** (10 Drivers) | **0.6827** `[0.669, 0.697]` | 0.7403 | **`-0.0576`** | `+0.0093 [-0.004, +0.023]` (`p=0.1072`) | `-0.0017` (`p=0.631`) | `-0.0353` (`p=1.000`) | **PARTIAL / FAIL** (`>0.05` gap; NS vs W0) |
| **`U2`** (Top-10 Cancer) | **0.8372** `[0.823, 0.852]` | 0.8776 | `-0.0404` | **`+0.0044 [-0.009, +0.016]` (`p=0.2444`)** | `-0.0106` (`p=0.940`) | **`+0.3621` (`p=0.0025`)** | **PASS vs V2**; **NOT SIGNIFICANT vs W0** (cancer-marginal driven) |
| **`U3`** (Resid TMB≥10) | **0.9141** `[0.890, 0.938]` | 0.9192 | `-0.0051` | **`+0.0150 [+0.002, +0.028]` (`p=0.0249`)** | `+0.0059` (`p=0.097`) | `+0.0009` (`p=0.459`) | **PASS** vs W0 (`p=0.025`); gap `-0.0051` to TRTR |

### P0-5. Full-Feature 5-Fold CV Real-vs-Synthetic Discriminator Audit (`Locked Blind Test`, `n=2,204` vs `2,204`)

| Arm | Earlier 1-dec TMB HGB | `full_all_raw` HGB (`2,033` feat, incl. raw `PURITY`+NaN) | **`full_no_purity` HGB / RF / LR** (`2,031` clinical+somatic+burden) | **`full_purity_decile_harmonized` HGB** (`2,032` feat, 10%-grid purity) |
|---|---:|---:|---|---:|
| `V2_Decoupled` | 0.8823 | 0.9083 `[0.899, 0.916]` | **0.9109** / 0.8174 / 0.6976 | **0.9101** |
| `W0_Pure_CondIndep` | 0.7105 | 0.9933 `[0.991, 0.995]` | 0.8451 / 0.7615 / 0.6894 | 0.8438 |
| `Burden_Only_NoPathway` | 0.6246 | 0.9863 `[0.982, 0.989]` | 0.6983 / 0.6251 / 0.5616 | 0.7039 |
| **`V3_Full_Latent`** | **0.5877** | **0.9856** `[0.981, 0.989]` *(continuous Beta vs 10% decile + 14% NaN artifact)* | **0.6524 `[0.636, 0.670]`** / **0.6270** / **0.5769** | **0.6615 `[0.647, 0.679]`** |
| `Stratified_Bootstrap` | 0.5215 | 0.5278 `[0.510, 0.545]` | 0.5220 / 0.5320 / 0.5476 | 0.5217 |

### P0-6. Exact 95% Upper Confidence Bounds on Zero-Mutation `FPR/Mb` (129 Unique Negative-Control Samples)

| Cohort | Samples | Total Assayed Mb | Observed FPs (OP_A & OP_B) | Point Estimate (`/Mb`) | 1-Sided 95% Poisson/CP Upper (`/Mb`) | 2-Sided 95% Garwood/CP Upper (`/Mb`) |
|---|---:|---:|---:|---:|---:|---:|
| **All Unique Zero-Mut (LoFreq)** | **129** | **148.612 Mb** | **0** | **0.000** | **0.0202** | **0.0248** |
| `Normal_PoN_IM3` | 4 | 4.139 Mb | 0 | 0.000 | 0.7237 | 0.8912 |
| `Normal_PoN_IM5` | 4 | 4.684 Mb | 0 | 0.000 | 0.6396 | 0.7875 |
| `V3_Main_120x` zero-mut | 62 | 70.834 Mb | 0 | 0.000 | 0.0423 | 0.0521 |
| `RealPaired_Direct` zero-mut | 5 | 5.719 Mb | 0 | 0.000 | 0.5238 | 0.6450 |
| `StressGrid` zero-mut | 54 | 63.236 Mb | 0 | 0.000 | 0.0474 | 0.0583 |
| `Delly sr` on `PoN` normals | 8 | — | 0 / 8 samples | 0.0% | 31.23% / sample | 36.94% / sample |

### P0-7. Unified TMB_KS Reconciliation Table (`Locked Blind Test`, `n = 2,204`)

| Arm | **Primary: Same-Formula Mechanistic KS** | Discrete Count KS | Published 4-Dec KS | Published Raw Unrounded KS | Wasserstein `W1` (mut/Mb) |
|---|---:|---:|---:|---:|---:|
| `V2_Decoupled` | **0.3832** *(FAIL)* | 0.3809 | 0.0306 *(copied/permuted real TMB column, decoupled from mutations!)* | 0.0306 | **6.908** |
| `W0_Pure_CondIndep` | 0.2068 | 0.2027 | 0.2091 | 0.2775 | 3.237 |
| `Burden_Only_NoPathway` | 0.0378 | 0.0378 | 0.0378 | 0.1034 | 0.871 |
| **`V3_Full_Latent`** | **0.0327** *(PASS)* | **0.0273** | **0.0336** | 0.1203 *(includes real-vs-real 0.0985 float-tie artifact)* | **0.732** |
| `Stratified_Bootstrap` | 0.0225 | 0.0225 | 0.0202 | 0.1125 | 0.432 |

*Why primary metric is Same-Formula Mechanistic TMB KS*: Even comparing **real Blind published `TMB_NONSYNONYMOUS` against real Blind exact `count/mb`** produces a **`0.0985`** phantom raw KS jump from cBioPortal's 9-digit decimal truncation (`0.0041` at 4 decimals), and `V2_Decoupled` artificially gets `0.0306` on the published column only because it permuted the real Train TMB column independently of mutations (`mechanistic KS = 0.3832`, `W1 = 6.908`).

---

## 3. Release Artifact Locations (`data/v3_release/` — `2,508` files, `26.407 GB`)
- **P0 Audit & Final Reports**: `evaluation/v3_release/{p0_audit_report.json, single_shot_blind_tabular_report.json, full_ngs_and_u4_report.json, V3_FINAL_EXPERIMENT_SUMMARY.md}`
- **5 Publication Figures (300-DPI PNG + Vector PDF)**: `evaluation/v3_release/figures/fig{1..5}_*.{png,pdf}`
- **Frozen Model, Tabular, FASTQs & SHA-256 Manifest**: `data/v3_release/{model/, beds/, tabular/, fastq/, MANIFEST_V3_SHA256.txt}`
- **2-Minute Smoke Test (PASSED)**: `scripts/v3_reproducibility_smoke_test.sh`
