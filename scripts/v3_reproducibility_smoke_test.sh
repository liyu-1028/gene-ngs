#!/usr/bin/env bash
# V3 Reproducibility Smoke Test (<2 min):
# Verifies frozen Config B .npz SHA-256, pure-NumPy PCG64 bitwise sampling determinism,
# 0 REF==ALT across v3_truth_variants_grch38.tsv, and dual-run bitwise PE150 FASTQ MD5 identity.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "/home/lyl/.micromamba/envs/v3-bio/bin/python" ]]; then
  PY="/home/lyl/.micromamba/envs/v3-bio/bin/python"
else
  PY="$(command -v python3)"
fi
V3_RELEASE_DIR="${V3_RELEASE_DIR:-$REPO_ROOT/data/v3_release}"
export REPO_ROOT V3_RELEASE_DIR

echo "[1/3] Checking frozen Config B .npz & pure-NumPy PCG64 bitwise sampling..."
"$PY" - <<'EOF'
import hashlib, json, os, sys
from pathlib import Path
import pandas as pd
repo_root = Path(os.environ["REPO_ROOT"])
sys.path.insert(0, str(repo_root))
from src.v3.stage1b_v3_clean_pilot import ConditionalLogisticLatentGenerator, digest

rel = Path(os.environ["V3_RELEASE_DIR"])
npz = rel / "model/v3_gamma_logistic_configB_frozen.npz"
man = json.loads((rel / "manifests/v3_tabular_and_selection_manifest.json").read_text())
actual_sha = hashlib.sha256(npz.read_bytes()).hexdigest()
assert actual_sha == man["frozen_model_sha256"], f"SHA mismatch: {actual_sha}"
g1 = ConditionalLogisticLatentGenerator.load_npz(npz)
g2 = ConditionalLogisticLatentGenerator.load_npz(npz)
d1 = digest(g1.sample(500, seed=20261206))
d2 = digest(g2.sample(500, seed=20261206))
assert d1 == d2, "Non-deterministic tabular sampling!"
print(f"  PASS: frozen .npz SHA-256 verified; 500-row sampling SHA-256={d1[:16]}... identical across fresh instances.")

df_v = pd.read_csv(rel / "tabular/v3_truth_variants_grch38.tsv", sep="\t")
n_eq = int((df_v["ref_hg38"] == df_v["alt_hg38"]).sum())
assert n_eq == 0, f"Found {n_eq} REF==ALT rows!"
print(f"  PASS: {len(df_v):,} truth variants verified (0 REF==ALT, {int(df_v['is_de_novo'].sum()):,} de novo coding SNVs).")
EOF

echo "[2/3] Checking dual-run bitwise PE150 FASTQ MD5 determinism..."
"$PY" - <<'EOF'
import os, shutil, sys
from pathlib import Path
repo_root = Path(os.environ["REPO_ROOT"])
sys.path.insert(0, str(repo_root))
from src.v3.full_03_generate_and_call_ngs import build_full_1248_tasks, load_bed_rows
from src.v3.stage1c_pilot_reads_and_callers import simulate_sample_task

rel = Path(os.environ["V3_RELEASE_DIR"])
tasks = build_full_1248_tasks()
t0 = tasks[8]  # First Main V3 sample (120x)
bed_rows, _ = load_bed_rows(Path(t0["bed_path"]))
tmp = Path("/tmp/v3_smoke_det")
shutil.rmtree(tmp, ignore_errors=True)
ra = simulate_sample_task({**t0, "out_dir": str(tmp / "A"), "bed_rows": bed_rows, "fastq_only": True, "reuse_existing_fastq": False})
rb = simulate_sample_task({**t0, "out_dir": str(tmp / "B"), "bed_rows": bed_rows, "fastq_only": True, "reuse_existing_fastq": False})
shutil.rmtree(tmp, ignore_errors=True)
assert ra["r1_md5"] == rb["r1_md5"] and ra["r2_md5"] == rb["r2_md5"], "FASTQ MD5 mismatch!"
print(f"  PASS: {t0['sample_id']} dual-run R1 MD5={ra['r1_md5']} R2 MD5={ra['r2_md5']} bitwise identical.")
EOF

echo "[3/3] V3 Reproducibility Smoke Test PASSED."
