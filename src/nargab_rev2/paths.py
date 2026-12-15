#!/usr/bin/env python3
"""Portable repository root and executable resolution for gene-ngs (NARGAB).

Eliminates hardcoded author-local paths by resolving:
  1. Repository root from $GENE_NGS_ROOT or Path(__file__).resolve().parents[2].
  2. External bioinformatics binaries from explicit env overrides ($GENE_NGS_BIO_BIN,
     $GENE_NGS_CALLER_BIN, $GENE_NGS_VD_BIN, $GENE_NGS_VCF_BIN), then active Python
     environment bin dir, then $PATH via shutil.which().
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def resolve_root() -> Path:
    env_root = os.environ.get("GENE_NGS_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def resolve_bin_dir(env_var: str, probe_tool: str | None = None) -> Path:
    val = os.environ.get(env_var)
    if val:
        return Path(val).expanduser().resolve()
    if probe_tool:
        found = shutil.which(probe_tool)
        if found:
            return Path(found).resolve().parent
    return Path(sys.executable).resolve().parent


def resolve_tool(tool_name: str, env_var: str | None = None) -> str:
    if env_var:
        val = os.environ.get(env_var)
        if val:
            cand = Path(val).expanduser()
            if cand.is_dir():
                return str(cand / tool_name)
            return str(cand)
    found = shutil.which(tool_name)
    if found:
        return found
    py_bin = Path(sys.executable).resolve().parent / tool_name
    if py_bin.exists():
        return str(py_bin)
    return tool_name


def build_tool_env(*bin_dirs: Path) -> dict[str, str]:
    env = dict(os.environ)
    extra_bins = [str(d) for d in bin_dirs if d and str(d)]
    if extra_bins:
        env["PATH"] = ":".join(extra_bins + [env.get("PATH", "")])
    extra_libs = [str(d.parent / "lib") for d in bin_dirs if d and (d.parent / "lib").exists()]
    if extra_libs:
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(extra_libs + ([cur_ld] if cur_ld else []))
    return env
