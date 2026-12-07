#!/usr/bin/env bash
set -euo pipefail
cd /home/lyl/research/gene-ngs
caller_bin=/home/lyl/.micromamba/envs/v3-callers/bin
export PATH="$caller_bin:/home/lyl/.micromamba/envs/v3-bio/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# The evaluation runs in the background and has a separate, generous deadline.
export SOMATIC_REVAL_SECONDS="${SOMATIC_REVAL_SECONDS:-86400}"
echo "$(date -Is) Waiting for v3-callers"
until "$caller_bin/delly" --version >/dev/null 2>&1 && "$caller_bin/lofreq" version >/dev/null 2>&1; do
    sleep 10
done
echo "$(date -Is) Callers ready; starting evaluation with 8 workers"
"$caller_bin/delly" --version
"$caller_bin/lofreq" version
exec /home/lyl/.micromamba/envs/v3-bio/bin/python -u src/v3/stage1c_somatic_reval.py
