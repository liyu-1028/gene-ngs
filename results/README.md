# Reproducing the attribution benchmarks

The archived [attribution table](attribution.tsv) gives the scheduled-target results in Table 1 and Figure 1C. Run these commands from the repository root with the Python dependencies in the supplied environment.

    python audit_cli.py --smoke-test --out smoke.json
    python benchmark.py unit
    python benchmark.py features
    python benchmark.py attribution
    python benchmark.py figures

These commands work without reference genomes or read libraries. The feature run writes the 200 controlled records and labels under results/features. The attribution run reads the [54-event records](../evaluation/nargab_rev2/mc1_realpipeline_54_artifacts/) and [126-event records](../evaluation/nargab_rev2/review/mc1_realpipeline_126_artifacts/). It scores each rule and checks paired discordances and scenario sensitivity against the [statistical report](../evaluation/nargab_rev2/review/paired_and_support.json). Figure regeneration writes Figure 1 and the graphical abstract to tex/nargab_figs_v2. The [publication figures](../figures/) are included separately.

| Series | Scripted VCF/BAM | Either flat multi-label rule | Five-layer | Exact paired P, five-layer versus flat |
|---|---:|---:|---:|---:|
| Original | 41/54 | 47/54 | 52/54 | 0.125 |
| Extension | 93/126 | 108/126 | 123/126 | 0.00027466 |

In the extension, Holm adjustment over seven comparisons gives P = 0.00054932. The result depends on the scenario mix. Excluding template omission leaves 109 versus 108 successes in 112 events. The nine-scenario sign-flip sensitivity analysis gives P = 0.50. Scripted review is automated. The secondary signature-based scoring uses observed evidence and cannot supply independent causal labels.

## Full runs with additional inputs

The following commands need the corresponding staged data and tools. Use a disposable copy to regenerate outputs. Keep the downloaded archive for comparison.

- **simulate** runs the 126-event pipeline with wgsim, minimap2, LoFreq and FreeBayes. Set GENE_NGS_REF_FULL and GENE_NGS_REF_PRIM to indexed GRCh38 full and primary FASTA files.
- **external** runs the limited control scan and the 22 SEQC2 workflows. See the [external report](../evaluation/nargab_rev2/review/rev6_probe_and_external_cli.json), [source manifest](../evaluation/nargab_rev2/SEQC2_SOURCE_MANIFEST.tsv) and [alignment and calling workflow](../src/nargab_rev2/run_mc7_external_eval.py). This step requires staged BEDs, BAMs and VCFs in data/nargab_rev2_work/mc7_external/run_work.
- **exposure** and **controls** check reference exposure and scan all four paired IM5 libraries. Stage ScienceDB V3 under data/v3_release. The full scan requires g++ with C++17, gzip and awk. Use the [complete scan](../evaluation/nargab_rev2/review/full_pon.tsv) and the four control tables for specificity. The million-read subset covers only 22 of 100 reference windows at the two-match threshold. Its read-by-locus model bounds do not account for dependent reads.
- **reconcile** requires the [600-sample alignment audit](../src/nargab_rev2/run_mc6_mc9_analyze.py) checkpoints and the baseline physical audit. It combines paired contrasts, sign flips and probe support. Full-precision adjusted probabilities are in paired_and_support.json. Older report fields round small probabilities.
- Use python benchmark.py followed by the action name. Additional entry points are copy-number and scoring. See the [structured outputs](../evaluation/nargab_rev2/) for the confirmation cohort, FreeBayes sweep, CNVkit interventions, reference and mapping-quality ablations and external caller analyses. The [paired VarDict comparison](../evaluation/nargab_rev2/rev5_p1_upgrades.json) and [external reconciliation](../evaluation/nargab_rev2/rev4_final_reconciliation.json) retain their historical filenames for compatibility.

The archive excludes raw sequencing reads, human reference genomes and the manuscript. The standalone audit and archived comparisons operate independently of the manuscript formatting audit.
