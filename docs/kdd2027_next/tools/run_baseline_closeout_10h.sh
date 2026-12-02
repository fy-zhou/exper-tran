#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo"
export PYTHONDONTWRITEBYTECODE=1 PRIMARY_ML_CKA_STRICT_BF16=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export HF_MODULES_CACHE=/ephemeral/kdd2027-next/hf-modules
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$repo/src:$repo/scripts/kdd2027/extension:$repo/scripts/kdd2027/prepared:$repo/scripts/kdd2027/nov21"
exec /home/ubuntu/exper-tran/.venv-a100/bin/python "$repo/docs/kdd2027_next/tools/run_baseline_closeout.py" "$@"
