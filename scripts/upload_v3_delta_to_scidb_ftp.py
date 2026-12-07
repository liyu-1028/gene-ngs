#!/usr/bin/env python3
"""Delta-only FTP uploader for ScienceDB V3 draft updates (zero re-upload of 24.6 GiB .tar archives).

What this script does:
1. Audits all 10 existing `fastq_archives/*.tar` and unchanged core files on ScienceDB FTP
   to confirm exact remote byte-size integrity BEFORE uploading anything.
2. Uploads ONLY the 8 delta files (~1.08 MB total; finishes in seconds):
   - 6 NEW files:
     * manifests/v3_sequencing_sample_manifest_1248.tsv
     * evaluation/p0_01_unique_value_and_fair_comparison.json
     * evaluation/p0_01_fig5c_stratified_breakdown.tsv
     * evaluation/p0_02_linkage_verification_report.json
     * evaluation/p0_03_physical_truth_audit_report.json
     * evaluation/p0_03_event_level_physical_audit.tsv.gz
   - 2 UPDATED files (force-overwritten with exact remote size verification):
     * README_V3.md
     * MANIFEST_V3_UPLOAD_SHA256.txt (updated to 49 hashed objects -> 50 total files)
3. Runs a complete 50/50 post-upload remote size verification and writes
   `data/scidb_v3_delta_upload_log.json`.

Usage:
  # Preview delta plan locally without connecting:
  python scripts/upload_v3_delta_to_scidb_ftp.py --dry-run

  # Run delta upload (prompts for FTP password securely, or reads SCIDB_FTP_PASSWORD):
  python scripts/upload_v3_delta_to_scidb_ftp.py --host ftp-upload.scidb.cn --port 2121 --user <FTP_USER>

  # Verify all 50 remote files only:
  python scripts/upload_v3_delta_to_scidb_ftp.py --host ftp-upload.scidb.cn --port 2121 --user <FTP_USER> --verify-only
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from upload_v3_to_scidb_ftp import (  # noqa: E402
    DEFAULT_BUNDLE_DIR,
    DEFAULT_HOST,
    DEFAULT_PLAN_PATH,
    DEFAULT_PORT,
    DEFAULT_USER,
    REPO_ROOT,
    SciDBFTPUploader,
    UploadItem,
    fmt_bytes,
    save_state,
)

DEFAULT_DELTA_LOG = REPO_ROOT / "data" / "scidb_v3_delta_upload_log.json"

# Exact 8 delta files (6 newly added + 2 updated)
DELTA_NEW_FILES: List[str] = [
    "manifests/v3_sequencing_sample_manifest_1248.tsv",
    "evaluation/p0_01_unique_value_and_fair_comparison.json",
    "evaluation/p0_01_fig5c_stratified_breakdown.tsv",
    "evaluation/p0_02_linkage_verification_report.json",
    "evaluation/p0_03_physical_truth_audit_report.json",
    "evaluation/p0_03_event_level_physical_audit.tsv.gz",
]

DELTA_OVERWRITE_FILES: List[str] = [
    "scripts/v3_reproducibility_smoke_test.sh",
    "README_V3.md",
    "MANIFEST_V3_UPLOAD_SHA256.txt",
]


def load_all_expected_files(bundle_dir: Path, plan_path: Path) -> List[Tuple[str, int]]:
    """Return exact (remote_rel, expected_bytes) for all 50 files in the updated V3 package."""
    if not plan_path.is_file():
        raise FileNotFoundError(
            f"Missing {plan_path}. Run `python scripts/build_v3_upload_bundle.py` first."
        )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    expected: List[Tuple[str, int]] = []
    for p in sorted(bundle_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        rel = p.relative_to(bundle_dir).as_posix()
        if rel.startswith("fastq_archives/"):
            continue
        expected.append((rel, p.stat().st_size))
    for entry in plan["tar_archives"]:
        expected.append((entry["remote_rel"], int(entry["total_size"])))
    expected.sort(key=lambda x: x[0])
    return expected


def verify_remote_subset(
    uploader: SciDBFTPUploader,
    files: List[Tuple[str, int]],
    label: str,
) -> Tuple[int, int, int, List[str]]:
    ok, missing, mismatch = 0, 0, 0
    issues: List[str] = []
    for rel, expected_sz in files:
        rsz = uploader.remote_size(uploader._remote_path(rel))
        if rsz is None:
            missing += 1
            issues.append(f"[MISSING]  {rel} (expected {expected_sz:,} B)")
        elif rsz != expected_sz:
            mismatch += 1
            issues.append(f"[MISMATCH] {rel}: remote={rsz:,} B vs local={expected_sz:,} B")
        else:
            ok += 1
    print(f"[{label}] OK={ok}/{len(files)}, MISSING={missing}, MISMATCH={mismatch}", flush=True)
    for line in issues:
        print(f"  {line}", flush=True)
    return ok, missing, mismatch, issues


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Delta-only FTP uploader for ScienceDB V3 (uploads only new/updated files; never re-uploads .tar archives)."
    )
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--plan-file", type=Path, default=DEFAULT_PLAN_PATH)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--user", default=DEFAULT_USER, help="ScienceDB FTP account (or SCIDB_FTP_USER)")
    parser.add_argument("--remote-dir", default="", help="Optional remote subdirectory under FTP root")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_DELTA_LOG)
    parser.add_argument("--dry-run", action="store_true", help="Print the 8 delta files & sizes without connecting")
    parser.add_argument("--check-login", action="store_true", help="Test login and list remote root without uploading")
    parser.add_argument("--verify-only", action="store_true", help="Verify all 50 remote files exist with exact sizes")
    parser.add_argument("--also-upload-missing-loose", action="store_true", help="If any unchanged loose file is missing remotely, upload it too (still never touches .tar archives)")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    bundle_dir = args.bundle_dir.resolve()
    plan_path = args.plan_file.resolve()

    all_expected = load_all_expected_files(bundle_dir, plan_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    loose_sha = plan.get("loose_sha256", {})

    # Validate local delta files exist and MANIFEST_V3_UPLOAD_SHA256.txt covers all 49 objects
    manifest_path = bundle_dir / "MANIFEST_V3_UPLOAD_SHA256.txt"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `python scripts/build_v3_upload_bundle.py` first."
        )
    manifest_lines = [ln for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_hashed = len(all_expected) - 1
    if len(manifest_lines) != expected_hashed:
        raise RuntimeError(
            f"MANIFEST_V3_UPLOAD_SHA256.txt has {len(manifest_lines)} entries, expected {expected_hashed}!"
        )

    delta_list = DELTA_NEW_FILES + DELTA_OVERWRITE_FILES
    delta_items: List[UploadItem] = []
    for rel in delta_list:
        lp = bundle_dir / rel
        if not lp.is_file():
            raise FileNotFoundError(f"Missing local delta file: {lp}")
        delta_items.append(
            UploadItem(
                remote_rel=rel,
                size=lp.stat().st_size,
                kind="file",
                local_path=lp,
                known_sha256=loose_sha.get(rel),
            )
        )

    delta_bytes = sum(it.size for it in delta_items)
    total_pkg_bytes = sum(sz for _, sz in all_expected)
    print(f"Bundle directory  : {bundle_dir}")
    print(f"Full V3 package   : {len(all_expected)} files ({fmt_bytes(total_pkg_bytes)}; {expected_hashed} hashed objects + SHA-256 manifest)")
    print(f"Delta upload set  : {len(delta_items)} files ({fmt_bytes(delta_bytes)}, {delta_bytes:,} bytes)")
    print(f"Target FTP        : ftp://{args.user or '<USER>'}@{args.host}:{args.port}/{args.remote_dir}")

    if args.dry_run:
        print("\n--- DRY RUN DELTA UPLOAD LIST (ZERO .tar RE-UPLOAD) ---")
        for i, it in enumerate(delta_items, 1):
            mode = "OVERWRITE" if it.remote_rel in DELTA_OVERWRITE_FILES else "NEW      "
            print(f"  [{i:02d}/{len(delta_items):02d}] {mode}  {fmt_bytes(it.size):>9s}  {it.remote_rel}")
        print(f"\nVerified MANIFEST_V3_UPLOAD_SHA256.txt has {len(manifest_lines)}/{expected_hashed} entries.")
        return 0

    if not args.user:
        print("ERROR: Supply --user <scidb_ftp_username> or set SCIDB_FTP_USER.", file=sys.stderr)
        return 1

    password = os.environ.get("SCIDB_FTP_PASSWORD")
    if not password:
        password = getpass.getpass(f"Enter FTP password for {args.user}@{args.host}:{args.port}: ")
    if not password:
        print("ERROR: Empty password provided.", file=sys.stderr)
        return 1

    uploader = SciDBFTPUploader(
        host=args.host,
        port=args.port,
        user=args.user,
        password=password,
        remote_root=args.remote_dir,
        timeout=args.timeout,
    )

    try:
        print("\nConnecting to ScienceDB FTP...", flush=True)
        uploader.connect()
        assert uploader.ftp is not None
        print(f"Connected! Welcome: {uploader.ftp.getwelcome()}", flush=True)
        print(f"Remote PWD: {uploader.ftp.pwd()}", flush=True)

        if args.check_login:
            uploader.ftp.retrlines("LIST")
            return 0

        if args.verify_only:
            ok, missing, mismatch, _ = verify_remote_subset(uploader, all_expected, "VERIFY-50")
            return 0 if (missing == 0 and mismatch == 0) else 2

        # Step 1: Verify all 10 existing .tar archives and unchanged files on remote FIRST
        delta_set = set(delta_list)
        tar_expected = [(r, s) for r, s in all_expected if r.startswith("fastq_archives/")]
        unchanged_loose = [(r, s) for r, s in all_expected if (not r.startswith("fastq_archives/")) and (r not in delta_set)]

        print("\nStep 1/3: Verifying untouched remote .tar archives & unchanged core files...", flush=True)
        _, tar_miss, tar_mis, _ = verify_remote_subset(uploader, tar_expected, "PRE-CHECK 10 .tar")
        _, loose_miss, loose_mis, _ = verify_remote_subset(uploader, unchanged_loose, "PRE-CHECK 32 core")
        if tar_miss > 0 or tar_mis > 0:
            print("ERROR: One or more remote FASTQ .tar archives are missing or mismatched! Aborting delta upload.", file=sys.stderr)
            return 3
        if (loose_miss > 0 or loose_mis > 0) and not args.also_upload_missing_loose:
            print("WARNING: Some unchanged core files are missing/mismatched. Re-run with --also-upload-missing-loose if intended.", file=sys.stderr)
            return 4

        upload_queue = list(delta_items)
        force_set = set(DELTA_OVERWRITE_FILES)
        if args.also_upload_missing_loose and (loose_miss > 0 or loose_mis > 0):
            for rel, sz in unchanged_loose:
                rsz = uploader.remote_size(uploader._remote_path(rel))
                if rsz != sz:
                    lp = bundle_dir / rel
                    upload_queue.insert(0, UploadItem(remote_rel=rel, size=sz, kind="file", local_path=lp, known_sha256=loose_sha.get(rel)))
                    force_set.add(rel)

        # Step 2: Upload ONLY the delta files (force-overwrite updated files so ScienceDB updates cleanly)
        print(f"\nStep 2/3: Uploading {len(upload_queue)} delta files ({fmt_bytes(sum(i.size for i in upload_queue))})...", flush=True)
        t0 = time.monotonic()
        bytes_before = 0
        total_q_bytes = sum(i.size for i in upload_queue)
        results: Dict[str, dict] = {}

        for idx, it in enumerate(upload_queue, 1):
            force = it.remote_rel in force_set
            if force:
                # Delete existing remote file first if server prefers clean replace (ignore 550 if absent)
                try:
                    uploader.ftp.delete(uploader._remote_path(it.remote_rel))
                except Exception:
                    pass
            status, sha_hex = uploader.upload_item(
                item=it,
                file_idx=idx,
                total_files=len(upload_queue),
                bytes_before=bytes_before,
                total_bytes=total_q_bytes,
                max_retries=args.max_retries,
                force_overwrite=force,
            )
            bytes_before += it.size
            results[it.remote_rel] = {
                "status": status,
                "force_overwrite": force,
                "bytes": it.size,
                "sha256": sha_hex or it.known_sha256,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

        # Step 3: Full 50/50 post-upload remote verification
        print(f"\nStep 3/3: Post-upload verification of all {len(all_expected)} ScienceDB V3 files...", flush=True)
        uploader.dir_listing_cache.clear()
        ok, missing, mismatch, issues = verify_remote_subset(uploader, all_expected, "POST-VERIFY 50")

        log_doc = {
            "mode": "delta_upload",
            "host": args.host,
            "port": args.port,
            "remote_dir": args.remote_dir,
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "delta_files_uploaded": len(upload_queue),
            "delta_bytes": total_q_bytes,
            "post_verify_total": len(all_expected),
            "post_verify_ok": ok,
            "post_verify_missing": missing,
            "post_verify_mismatch": mismatch,
            "post_verify_issues": issues,
            "delta_results": results,
        }
        save_state(args.log_file, log_doc)

        if missing == 0 and mismatch == 0:
            print(f"\n=== DELTA UPLOAD COMPLETE: {ok}/{len(all_expected)} FILES VERIFIED ON SCIENCEDB FTP ===")
            print(f"Log written to: {args.log_file}")
            print("Next step: Go to your ScienceDB V3 draft page and click 'Synchronize/Refresh FTP files', then re-submit for review.")
            return 0
        print("\nERROR: Post-upload verification detected issues (see above).", file=sys.stderr)
        return 5
    finally:
        uploader.close()


if __name__ == "__main__":
    raise SystemExit(main())
