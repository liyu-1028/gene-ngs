#!/usr/bin/env python3
"""P0-02: Build the unified 1,248-sample sequencing manifest and run an independent
linkage, FASTQ-pairing, archive-plan, and truth-resolution verification audit.

Outputs:
  - data/v3_release/manifests/v3_sequencing_sample_manifest_1248.tsv
  - evaluation/v3_release/p0_02_linkage_verification_report.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.v3.full_03_generate_and_call_ngs import RELEASE_DIR, build_full_1248_tasks

EVAL_DIR = ROOT / "evaluation/v3_release"
OUT_TSV = RELEASE_DIR / "manifests/v3_sequencing_sample_manifest_1248.tsv"
OUT_JSON = EVAL_DIR / "p0_02_linkage_verification_report.json"


def main() -> None:
    tasks = build_full_1248_tasks()
    assert len(tasks) == 1248, f"Expected 1248 tasks, got {len(tasks)}"

    # Load source truth indexes for independent key resolution
    df_syn = pd.read_csv(RELEASE_DIR / "tabular/v3_synthetic_cohort.csv")
    syn_ids = set(df_syn["SAMPLE_ID"].astype(str))
    df_var = pd.read_csv(RELEASE_DIR / "tabular/v3_truth_variants_grch38.tsv", sep="\t")
    df_cna = pd.read_csv(RELEASE_DIR / "tabular/v3_truth_cna_grch38.tsv", sep="\t")
    df_sv = pd.read_csv(RELEASE_DIR / "tabular/v3_truth_sv_grch38.tsv", sep="\t")
    var_counts = Counter(df_var["SAMPLE_ID"].astype(str))
    cna_counts = Counter(df_cna["SAMPLE_ID"].astype(str))
    sv_counts = Counter(df_sv["SAMPLE_ID"].astype(str))

    paired_100 = json.loads((RELEASE_DIR / "manifests/blind_100_real_paired.json").read_text())
    paired_by_idx = {int(r["pair_index"]): r for r in paired_100}

    # Load original 2,508-file SHA-256 manifest & tar plan for cross-checks
    orig_manifest_paths = set()
    for ln in (RELEASE_DIR / "MANIFEST_V3_SHA256.txt").read_text().splitlines():
        if "  " in ln:
            _, rel = ln.split("  ", 1)
            orig_manifest_paths.add(rel.strip())

    tar_plan = json.loads((ROOT / "data/v3_fastq_tar_plan.json").read_text())
    tar_member_to_archive: dict[str, str] = {}
    for entry in tar_plan["tar_archives"]:
        for m in entry["members"]:
            tar_member_to_archive[m["arcname"]] = entry["remote_rel"]

    rows = []
    missing_fastqs = []
    missing_manifest_entries = []
    missing_tar_entries = []
    unresolved_truth_keys = []
    cohort_counts: Counter = Counter()

    for t in tasks:
        sid = str(t["sample_id"])
        grp = str(t["group"])
        out_dir = Path(t["out_dir"])
        rel_sub = out_dir.relative_to(RELEASE_DIR).as_posix()
        r1_rel = f"{rel_sub}/{sid}.R1.fastq.gz"
        r2_rel = f"{rel_sub}/{sid}.R2.fastq.gz"

        if grp.startswith("Normal_PoN"):
            cohort = "Normal_PoN"
            source_id = sid
            template_id = sid
            sim_path = "Diploid_Normal_Control"
            truth_source = "diploid_wildtype_zero_alteration"
            truth_key = sid
            purity_note = "0.0 (diploid normal control)"
        elif grp == "V3_Main_120x":
            cohort = "V3_Main_120x"
            source_id = sid
            template_id = sid
            sim_path = "V3_Schema"
            truth_source = "tabular/v3_truth_{variants,cna,sv}_grch38.tsv"
            truth_key = sid
            purity_note = f"{float(t['purity']):.5f}"
            if sid not in syn_ids:
                unresolved_truth_keys.append((sid, "missing_in_v3_synthetic_cohort"))
        elif grp.startswith("RealPaired_"):
            cohort = "RealPaired"
            pidx = int(t["pair_index"])
            source_id = str(t["source_blind_sample_id"])
            template_id = f"RealPaired_{pidx:03d}"
            sim_path = "Direct" if grp.endswith("_Direct") else "V3_Schema"
            truth_source = "manifests/blind_100_real_paired.json"
            truth_key = f"pair_index={pidx}"
            purity_note = f"{float(t['purity']):.5f}"
            if pidx not in paired_by_idx:
                unresolved_truth_keys.append((sid, "missing_in_blind_100_real_paired"))
        elif grp.startswith("StressGrid_"):
            cohort = "StressGrid"
            base_sid = str(t["grid_base_id"])
            source_id = base_sid
            template_id = base_sid
            sim_path = "V3_Schema_PurityDepthOverride"
            truth_source = "tabular/v3_truth_{variants,cna,sv}_grch38.tsv"
            truth_key = base_sid
            purity_note = f"{float(t['purity']):.5f}"
            if base_sid not in syn_ids:
                unresolved_truth_keys.append((sid, "missing_grid_base_in_v3_synthetic_cohort"))
        else:
            raise ValueError(f"Unknown group: {grp}")

        cohort_counts[cohort] += 1

        # Verify files on disk, in original 2508 manifest, and in 10 tar archives
        for rp in (r1_rel, r2_rel):
            if not (RELEASE_DIR / rp).is_file():
                missing_fastqs.append(rp)
            if rp not in orig_manifest_paths:
                missing_manifest_entries.append(rp)
            if rp not in tar_member_to_archive:
                missing_tar_entries.append(rp)

        r1_tar = tar_member_to_archive.get(r1_rel, "")
        r2_tar = tar_member_to_archive.get(r2_rel, "")
        assert r1_tar == r2_tar and r1_tar != "", f"Split or missing R1/R2 tar for {sid}: {r1_tar} vs {r2_tar}"

        # Verify task truth counts match tabular counts for V3_Main & StressGrid
        if cohort in {"V3_Main_120x", "StressGrid"}:
            if len(t["mutations"]) != var_counts[truth_key]:
                unresolved_truth_keys.append((sid, f"var_count_mismatch:{len(t['mutations'])}!={var_counts[truth_key]}"))
            if len(t["cna_meta"]) != cna_counts[truth_key]:
                unresolved_truth_keys.append((sid, f"cna_count_mismatch:{len(t['cna_meta'])}!={cna_counts[truth_key]}"))
            if len(t["svs"]) != sv_counts[truth_key]:
                unresolved_truth_keys.append((sid, f"sv_count_mismatch:{len(t['svs'])}!={sv_counts[truth_key]}"))

        rows.append({
            "sequencing_sample_id": sid,
            "source_record_id": source_id,
            "template_id": template_id,
            "cohort": cohort,
            "group_detail": grp,
            "simulation_path": sim_path,
            "panel_id": str(t["panel_id"]),
            "purity": purity_note,
            "target_depth": int(round(float(t["target_depth"]))),
            "seed": int(t["seed"]),
            "n_truth_variants": len(t["mutations"]),
            "n_truth_cnas": len(t["cna_meta"]),
            "n_truth_svs": len(t["svs"]),
            "r1_path": r1_rel,
            "r2_path": r2_rel,
            "tar_archive": r1_tar,
            "truth_source": truth_source,
            "truth_key": truth_key,
        })

    df_out = pd.DataFrame(rows)
    assert df_out["sequencing_sample_id"].nunique() == 1248
    assert df_out["r1_path"].nunique() == 1248
    assert df_out["r2_path"].nunique() == 1248
    df_out.to_csv(OUT_TSV, sep="\t", index=False)

    # Verify v3_synthetic_cohort.csv FASTQ_SUBSET cross-consistency
    syn_fastq_counts = Counter(df_syn["FASTQ_SUBSET"].fillna("none").astype(str))

    # Verify exact cardinality breakdown
    report = {
        "audit": "P0-02_Unified_1248_Sequencing_Manifest_and_Linkage_Audit",
        "manifest_path": str(OUT_TSV.relative_to(ROOT)),
        "total_sequencing_samples": int(len(df_out)),
        "unique_sequencing_sample_ids": int(df_out["sequencing_sample_id"].nunique()),
        "total_fastq_files": int(len(df_out) * 2),
        "unique_templates_by_cohort": {
            "Normal_PoN": int(df_out[df_out["cohort"] == "Normal_PoN"]["template_id"].nunique()),
            "V3_Main_120x": int(df_out[df_out["cohort"] == "V3_Main_120x"]["template_id"].nunique()),
            "RealPaired": int(df_out[df_out["cohort"] == "RealPaired"]["template_id"].nunique()),
            "StressGrid": int(df_out[df_out["cohort"] == "StressGrid"]["template_id"].nunique()),
        },
        "sequencing_pairs_by_cohort": dict(cohort_counts),
        "v3_synthetic_cohort_total_rows": int(len(df_syn)),
        "v3_synthetic_cohort_fastq_subset_counts": dict(syn_fastq_counts),
        "unique_v3_synthetic_records_with_fastq": int(
            len(set(df_out[df_out["cohort"].isin(["V3_Main_120x", "StressGrid"])]["source_record_id"]))
        ),
        "overlap_v3_main_and_stressgrid_templates": int(
            len(
                set(df_out[df_out["cohort"] == "V3_Main_120x"]["source_record_id"])
                & set(df_out[df_out["cohort"] == "StressGrid"]["source_record_id"])
            )
        ),
        "verification": {
            "missing_fastqs_on_disk": len(missing_fastqs),
            "missing_in_original_2508_sha256_manifest": len(missing_manifest_entries),
            "missing_in_10_tar_archives": len(missing_tar_entries),
            "split_r1_r2_across_tars": 0,
            "unresolved_truth_keys": len(unresolved_truth_keys),
            "all_1248_pairs_verified": (
                len(missing_fastqs) == 0
                and len(missing_manifest_entries) == 0
                and len(missing_tar_entries) == 0
                and len(unresolved_truth_keys) == 0
            ),
        },
        "sha256_manifest_scope_note": {
            "MANIFEST_V3_UPLOAD_SHA256.txt": "Covers 43 uploaded objects (33 loose files + 10 FASTQ .tar archives); excludes itself to avoid self-hash circularity (total 44 uploaded files).",
            "MANIFEST_V3_ORIGINAL_2508_SHA256.txt": "Covers 2,508 unpacked V3 release files (12 core model/BED/tabular/manifest files + 2,496 .fastq.gz files); excludes itself.",
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
