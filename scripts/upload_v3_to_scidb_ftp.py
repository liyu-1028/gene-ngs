#!/usr/bin/env python3
"""Resumable, zero-copy streaming FTP uploader for ScienceDB V3 release bundle.

Features:
- Connects to ScienceDB FTP (default: ftp-upload.scidb.cn:2121; supply --user <ftp_user>)
- Prompts securely for FTP password (hidden input) or reads SCIDB_FTP_PASSWORD
- Uploads all 33 loose core/tabular/BED/model/PoN/manifest/evaluation/figure files
  first (~23 MB, finishes in seconds), then streams the 10 deterministic .tar FASTQ
  archives (<3.3 GB each, 24.58 GB total) directly from data/v3_release/fastq/ over
  FTP with ZERO 25 GB local disk duplication, and finally uploads
  MANIFEST_V3_UPLOAD_SHA256.txt (44 files total)
- Shows real-time per-file speed (MB/s), percentage, ETA, and overall GB progress
  (ScienceDB web UI only reflects files after transfer finishes)
- Automatically creates remote subdirectories, skips already-complete files by
  exact byte size, supports REST resume via seekable DeterministicTarStream (with
  clean overwrite fallback), retries dropped connections automatically, and verifies
  remote file sizes
"""

from __future__ import annotations

import argparse
import ftplib
import getpass
import hashlib
import io
import json
import os
import posixpath
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Ensure sibling scripts/ directory is importable regardless of cwd
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_v3_upload_bundle import DeterministicTarStream  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_BUNDLE_DIR = REPO_ROOT / "data" / "v3_upload_bundle"
DEFAULT_PLAN_PATH = REPO_ROOT / "data" / "v3_fastq_tar_plan.json"
DEFAULT_LOG_PATH = REPO_ROOT / "data" / "scidb_v3_ftp_upload_log.json"

DEFAULT_HOST = "ftp-upload.scidb.cn"
DEFAULT_PORT = 2121
DEFAULT_USER = os.environ.get("SCIDB_FTP_USER", "")


def fmt_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GB"
    if n >= 1024**2:
        return f"{n / (1024**2):.2f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


def fmt_eta(seconds: float) -> str:
    if seconds < 0 or seconds > 86400 * 7:
        return "--:--"
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


@dataclass
class UploadItem:
    remote_rel: str
    size: int
    kind: str  # "file" or "tar_stream"
    local_path: Optional[Path] = None
    tar_members: Optional[List[Tuple[Path, str, int, int]]] = None
    known_sha256: Optional[str] = None

    def open_stream(self) -> io.IOBase:
        if self.kind == "file":
            assert self.local_path is not None
            return self.local_path.open("rb")
        assert self.tar_members is not None
        return DeterministicTarStream(self.tar_members)


def load_upload_items(bundle_dir: Path, plan_path: Path) -> Tuple[List[UploadItem], Dict[str, str]]:
    """Build ordered upload list: 33 loose files first, then 10 FASTQ tars smallest->largest."""
    items: List[UploadItem] = []
    loose_hashes: Dict[str, str] = {}

    if not plan_path.is_file():
        raise FileNotFoundError(
            f"Missing stream plan {plan_path}. Run scripts/build_v3_upload_bundle.py first."
        )
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    loose_hashes.update(plan.get("loose_sha256", {}))

    # 1. Loose files from bundle_dir (excluding MANIFEST_V3_UPLOAD_SHA256.txt which is uploaded last)
    for p in sorted(bundle_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        rel = p.relative_to(bundle_dir).as_posix()
        if rel == "MANIFEST_V3_UPLOAD_SHA256.txt" or rel.startswith("fastq_archives/"):
            continue
        items.append(
            UploadItem(
                remote_rel=rel,
                size=p.stat().st_size,
                kind="file",
                local_path=p,
                known_sha256=loose_hashes.get(rel),
            )
        )

    # 2. FASTQ tar archives (use materialized file if present with exact size, else zero-copy stream)
    tar_items: List[UploadItem] = []
    for entry in plan["tar_archives"]:
        rel = entry["remote_rel"]
        expected_size = int(entry["total_size"])
        mat_path = bundle_dir / rel
        if mat_path.is_file() and mat_path.stat().st_size == expected_size:
            tar_items.append(
                UploadItem(
                    remote_rel=rel,
                    size=expected_size,
                    kind="file",
                    local_path=mat_path,
                    known_sha256=entry.get("sha256"),
                )
            )
        else:
            members = [
                (REPO_ROOT / m["rel_src"], m["arcname"], int(m["size"]), int(m["mtime"]))
                for m in entry["members"]
            ]
            tar_items.append(
                UploadItem(
                    remote_rel=rel,
                    size=expected_size,
                    kind="tar_stream",
                    tar_members=members,
                    known_sha256=entry.get("sha256"),
                )
            )

    tar_items.sort(key=lambda it: (it.size, it.remote_rel))
    return items + tar_items, loose_hashes


class SciDBFTPUploader:
    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        remote_root: str = "",
        timeout: int = 120,
        blocksize: int = 1024 * 1024,
        passive: bool = True,
    ) -> None:
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.remote_root = remote_root.strip("/")
        self.timeout = timeout
        self.blocksize = blocksize
        self.passive = passive
        self.ftp: Optional[ftplib.FTP] = None
        self.created_dirs: Set[str] = set()
        self.dir_listing_cache: Dict[str, Dict[str, int]] = {}
        self.size_supported: Optional[bool] = None
        self.rest_supported: Optional[bool] = None

    def connect(self) -> None:
        self.close()
        ftp = ftplib.FTP()
        ftp.encoding = "utf-8"
        ftp.connect(self.host, self.port, timeout=self.timeout)
        if ftp.sock is not None:
            try:
                ftp.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            except OSError:
                pass
        ftp.login(self.user, self.password)
        ftp.set_pasv(self.passive)
        try:
            ftp.sendcmd("OPTS UTF8 ON")
        except ftplib.all_errors:
            pass
        ftp.voidcmd("TYPE I")
        self.ftp = ftp
        self.created_dirs.clear()
        self.dir_listing_cache.clear()
        if self.remote_root:
            self.ensure_dir(self.remote_root)

    def close(self) -> None:
        if self.ftp is not None:
            try:
                self.ftp.quit()
            except Exception:
                try:
                    self.ftp.close()
                except Exception:
                    pass
            self.ftp = None

    def _remote_path(self, rel_posix: str) -> str:
        if self.remote_root:
            return posixpath.join(self.remote_root, rel_posix)
        return rel_posix

    def ensure_dir(self, remote_dir: str) -> None:
        assert self.ftp is not None
        remote_dir = remote_dir.strip("/")
        if not remote_dir or remote_dir in self.created_dirs:
            return
        parts = remote_dir.split("/")
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            if cur in self.created_dirs:
                continue
            try:
                self.ftp.mkd(cur)
            except ftplib.error_perm as e:
                msg = str(e).lower()
                if not any(tok in msg for tok in ("exist", "550", "521")):
                    pwd = self.ftp.pwd()
                    try:
                        self.ftp.cwd(cur)
                        self.ftp.cwd(pwd)
                    except ftplib.all_errors:
                        raise
            self.created_dirs.add(cur)

    def _list_dir_sizes(self, remote_dir: str) -> Dict[str, int]:
        assert self.ftp is not None
        if remote_dir in self.dir_listing_cache:
            return self.dir_listing_cache[remote_dir]
        sizes: Dict[str, int] = {}
        lines: List[str] = []
        target = remote_dir if remote_dir else "."
        try:
            self.ftp.retrlines(f"LIST {target}", lines.append)
        except ftplib.all_errors:
            lines = []
        for line in lines:
            parts = line.split(None, 8)
            if len(parts) >= 9 and not parts[0].startswith("d"):
                try:
                    sizes[parts[8]] = int(parts[4])
                except ValueError:
                    pass
        self.dir_listing_cache[remote_dir] = sizes
        return sizes

    def remote_size(self, remote_path: str) -> Optional[int]:
        assert self.ftp is not None
        if self.size_supported is not False:
            try:
                sz = self.ftp.size(remote_path)
                self.size_supported = True
                return sz
            except ftplib.error_perm as e:
                msg = str(e)
                if msg.startswith(("500", "502")):
                    self.size_supported = False
                elif msg.startswith("550"):
                    self.size_supported = True
                    return None
            except ftplib.all_errors:
                pass
        rdir, rname = posixpath.split(remote_path)
        return self._list_dir_sizes(rdir).get(rname)

    def upload_item(
        self,
        item: UploadItem,
        file_idx: int,
        total_files: int,
        bytes_before: int,
        total_bytes: int,
        max_retries: int = 5,
        force_overwrite: bool = False,
    ) -> Tuple[str, Optional[str]]:
        local_size = item.size
        rpath = self._remote_path(item.remote_rel)
        rdir = posixpath.dirname(rpath)

        for attempt in range(1, max_retries + 1):
            try:
                if self.ftp is None:
                    self.connect()
                assert self.ftp is not None

                if rdir:
                    self.ensure_dir(rdir)

                existing = None if force_overwrite else self.remote_size(rpath)
                if existing is not None and existing == local_size:
                    print(
                        f"[{file_idx:02d}/{total_files:02d}] SKIP (already complete, {fmt_bytes(local_size)}): {item.remote_rel}",
                        flush=True,
                    )
                    return "skipped", item.known_sha256

                offset = 0
                if existing is not None and 0 < existing < local_size and self.rest_supported is not False:
                    offset = existing

                self.dir_listing_cache.pop(rdir, None)

                sent = offset
                t0 = time.monotonic()
                last_print = 0.0
                stream_hasher = hashlib.sha256() if offset == 0 else None

                def render_progress(force: bool = False) -> None:
                    nonlocal last_print
                    now = time.monotonic()
                    if not force and (now - last_print) < 0.4:
                        return
                    last_print = now
                    elapsed = max(now - t0, 1e-6)
                    delta_bytes = sent - offset
                    speed = delta_bytes / elapsed
                    pct = 100.0 * sent / max(local_size, 1)
                    rem_s = (local_size - sent) / speed if speed > 1 else -1
                    tot_done = bytes_before + sent
                    tot_pct = 100.0 * tot_done / max(total_bytes, 1)
                    tag = " [stream]" if item.kind == "tar_stream" else ""
                    line = (
                        f"\r[{file_idx:02d}/{total_files:02d}] {item.remote_rel}{tag} | "
                        f"{fmt_bytes(sent)}/{fmt_bytes(local_size)} ({pct:5.1f}%) | "
                        f"{speed / (1024**2):5.2f} MB/s | ETA {fmt_eta(rem_s)} | "
                        f"Total {fmt_bytes(tot_done)}/{fmt_bytes(total_bytes)} ({tot_pct:5.1f}%)"
                    )
                    sys.stdout.write(line + "   ")
                    sys.stdout.flush()

                def on_chunk(chunk: bytes) -> None:
                    nonlocal sent
                    sent += len(chunk)
                    if stream_hasher is not None:
                        stream_hasher.update(chunk)
                    render_progress(False)

                with item.open_stream() as fh:
                    if offset > 0:
                        fh.seek(offset)
                        try:
                            self.ftp.storbinary(
                                f"STOR {rpath}",
                                fh,
                                blocksize=self.blocksize,
                                callback=on_chunk,
                                rest=offset,
                            )
                            self.rest_supported = True
                        except ftplib.error_perm as e:
                            msg = str(e)
                            if msg.startswith(("500", "502", "504")):
                                self.rest_supported = False
                                offset = 0
                                sent = 0
                                t0 = time.monotonic()
                                stream_hasher = hashlib.sha256()
                                fh.seek(0)
                                self.ftp.storbinary(
                                    f"STOR {rpath}",
                                    fh,
                                    blocksize=self.blocksize,
                                    callback=on_chunk,
                                )
                            else:
                                raise
                    else:
                        self.ftp.storbinary(
                            f"STOR {rpath}",
                            fh,
                            blocksize=self.blocksize,
                            callback=on_chunk,
                        )

                render_progress(True)
                sys.stdout.write("\n")
                sys.stdout.flush()

                self.dir_listing_cache.pop(rdir, None)
                verified = self.remote_size(rpath)
                if verified is not None and verified != local_size:
                    raise IOError(
                        f"Remote size mismatch after upload for {item.remote_rel}: "
                        f"remote={verified}, local={local_size}"
                    )

                computed_sha = stream_hasher.hexdigest() if stream_hasher is not None else item.known_sha256
                return "uploaded", computed_sha

            except (ftplib.all_errors, OSError, EOFError) as exc:
                sys.stdout.write("\n")
                sys.stdout.flush()
                wait_s = min(60, 5 * (2 ** (attempt - 1)))
                print(
                    f"  [WARN] Attempt {attempt}/{max_retries} failed for {item.remote_rel}: {exc}",
                    flush=True,
                )
                self.close()
                if attempt == max_retries:
                    raise RuntimeError(f"Failed to upload {item.remote_rel} after {max_retries} attempts") from exc
                print(f"  [RETRY] Reconnecting in {wait_s}s...", flush=True)
                time.sleep(wait_s)

        return "failed", None


def compute_item_sha256(item: UploadItem) -> str:
    h = hashlib.sha256()
    with item.open_stream() as fh:
        while True:
            buf = fh.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def load_saved_hashes(log_path: Path) -> Dict[str, str]:
    if not log_path.is_file():
        return {}
    try:
        doc = json.loads(log_path.read_text(encoding="utf-8"))
        out: Dict[str, str] = {}
        for rel, info in doc.get("files", {}).items():
            if isinstance(info, dict) and info.get("sha256"):
                out[rel] = info["sha256"]
        return out
    except Exception:
        return {}


def save_state(log_path: Path, state: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload ScienceDB V3 release bundle via FTP.")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR, help="Local bundle directory")
    parser.add_argument("--plan-file", type=Path, default=DEFAULT_PLAN_PATH, help="FASTQ tar stream plan JSON")
    parser.add_argument("--host", default=DEFAULT_HOST, help="ScienceDB FTP host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="ScienceDB FTP port")
    parser.add_argument("--user", default=DEFAULT_USER, help="ScienceDB FTP username")
    parser.add_argument("--remote-dir", default="", help="Optional remote subdirectory under FTP root")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_PATH, help="Upload status JSON log path")
    parser.add_argument("--dry-run", action="store_true", help="List planned 44 files & sizes without connecting")
    parser.add_argument("--check-login", action="store_true", help="Test login and list FTP root without uploading")
    parser.add_argument("--verify-only", action="store_true", help="Verify all files exist with matching sizes on FTP")
    parser.add_argument("--max-retries", type=int, default=5, help="Max retries per file")
    parser.add_argument("--timeout", type=int, default=120, help="FTP socket timeout in seconds")
    args = parser.parse_args()

    bundle_dir: Path = args.bundle_dir.resolve()
    plan_path: Path = args.plan_file.resolve()
    items, loose_hashes = load_upload_items(bundle_dir, plan_path)
    total_bytes = sum(it.size for it in items)
    total_files_with_manifest = len(items) + 1

    print(f"Bundle directory : {bundle_dir}")
    print(f"Stream plan      : {plan_path}")
    print(f"Files to upload  : {total_files_with_manifest} ({len(items)} core/tar + final MANIFEST_V3_UPLOAD_SHA256.txt)")
    print(f"Total size       : {fmt_bytes(total_bytes)} ({total_bytes:,} bytes)")
    print(f"Target FTP       : ftp://{args.user}@{args.host}:{args.port}/{args.remote_dir}")

    if args.dry_run:
        print("\n--- DRY RUN UPLOAD ORDER ---")
        for i, it in enumerate(items, 1):
            tag = " [zero-copy tar stream]" if it.kind == "tar_stream" else ""
            print(f"  [{i:02d}/{total_files_with_manifest:02d}] {fmt_bytes(it.size):>10s}  {it.remote_rel}{tag}")
        print(f"  [{total_files_with_manifest:02d}/{total_files_with_manifest:02d}]   (final)   MANIFEST_V3_UPLOAD_SHA256.txt")
        return 0

    if not args.dry_run and not args.user:
        print("ERROR: Supply --user <scidb_ftp_username> or set SCIDB_FTP_USER.", file=sys.stderr)
        return 1

    password = os.environ.get("SCIDB_FTP_PASSWORD")
    if not password:
        password = getpass.getpass(f"Enter FTP password for {args.user}@{args.host}:{args.port}: ")
    if not password:
        print("ERROR: Empty password provided.", file=sys.stderr)
        return 1

    saved_hashes = load_saved_hashes(args.log_file)
    for it in items:
        if not it.known_sha256 and it.remote_rel in saved_hashes:
            it.known_sha256 = saved_hashes[it.remote_rel]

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
        print(f"Connected! Server welcome: {uploader.ftp.getwelcome()}", flush=True)
        print(f"Remote PWD: {uploader.ftp.pwd()}", flush=True)

        if args.check_login:
            print("Remote root listing:")
            uploader.ftp.retrlines("LIST")
            return 0

        if args.verify_only:
            check_list = [(it.remote_rel, it.size) for it in items]
            m_local = bundle_dir / "MANIFEST_V3_UPLOAD_SHA256.txt"
            if m_local.is_file():
                check_list.append(("MANIFEST_V3_UPLOAD_SHA256.txt", m_local.stat().st_size))
            missing, mismatch, ok = 0, 0, 0
            for rel, sz in check_list:
                rsz = uploader.remote_size(uploader._remote_path(rel))
                if rsz is None:
                    print(f"  [MISSING]  {rel}")
                    missing += 1
                elif rsz != sz:
                    print(f"  [MISMATCH] {rel}: remote={rsz:,} vs local={sz:,}")
                    mismatch += 1
                else:
                    ok += 1
            print(f"\nVerify summary: OK={ok}/{len(check_list)}, MISSING={missing}, MISMATCH={mismatch}")
            return 0 if (missing == 0 and mismatch == 0) else 2

        state = {
            "host": args.host,
            "port": args.port,
            "user": args.user,
            "remote_dir": args.remote_dir,
            "bundle_dir": str(bundle_dir),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_files": total_files_with_manifest,
            "total_bytes": total_bytes,
            "files": {},
        }
        save_state(args.log_file, state)

        t_start = time.monotonic()
        bytes_before = 0
        uploaded_cnt = 0
        skipped_cnt = 0
        final_hashes: Dict[str, str] = dict(loose_hashes)

        for idx, it in enumerate(items, start=1):
            status, sha_hex = uploader.upload_item(
                item=it,
                file_idx=idx,
                total_files=total_files_with_manifest,
                bytes_before=bytes_before,
                total_bytes=total_bytes,
                max_retries=args.max_retries,
            )
            bytes_before += it.size
            if status == "uploaded":
                uploaded_cnt += 1
            elif status == "skipped":
                skipped_cnt += 1
            if not sha_hex:
                print(f"  [HASH] Computing SHA-256 for skipped/resumed {it.remote_rel}...", flush=True)
                sha_hex = compute_item_sha256(it)
            final_hashes[it.remote_rel] = sha_hex
            state["files"][it.remote_rel] = {
                "status": status,
                "bytes": it.size,
                "sha256": sha_hex,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            save_state(args.log_file, state)

        # Build and upload MANIFEST_V3_UPLOAD_SHA256.txt as the final 44th file
        manifest_path = bundle_dir / "MANIFEST_V3_UPLOAD_SHA256.txt"
        manifest_lines = [f"{final_hashes[k]}  {k}" for k in sorted(final_hashes)]
        manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
        manifest_item = UploadItem(
            remote_rel="MANIFEST_V3_UPLOAD_SHA256.txt",
            size=manifest_path.stat().st_size,
            kind="file",
            local_path=manifest_path,
        )
        m_status, m_sha = uploader.upload_item(
            item=manifest_item,
            file_idx=total_files_with_manifest,
            total_files=total_files_with_manifest,
            bytes_before=total_bytes,
            total_bytes=total_bytes + manifest_item.size,
            max_retries=args.max_retries,
            force_overwrite=True,
        )
        if m_status == "uploaded":
            uploaded_cnt += 1
        state["files"][manifest_item.remote_rel] = {
            "status": m_status,
            "bytes": manifest_item.size,
            "sha256": m_sha,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        elapsed = time.monotonic() - t_start
        state["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        state["elapsed_seconds"] = round(elapsed, 2)
        state["uploaded_count"] = uploaded_cnt
        state["skipped_count"] = skipped_cnt
        save_state(args.log_file, state)

        print("\n=== ALL 44 FILES UPLOADED SUCCESSFULLY ===")
        print(f"Uploaded : {uploaded_cnt} | Skipped (already complete): {skipped_cnt} | Total: {total_files_with_manifest}")
        print(f"Total    : {fmt_bytes(total_bytes + manifest_item.size)} in {fmt_eta(elapsed)}")
        print(f"Manifest : {manifest_path}")
        print(f"Log file : {args.log_file}")
        print("Next step: Go back to ScienceDB web page and refresh/sync the FTP file list.")
        return 0
    finally:
        uploader.close()


if __name__ == "__main__":
    raise SystemExit(main())
