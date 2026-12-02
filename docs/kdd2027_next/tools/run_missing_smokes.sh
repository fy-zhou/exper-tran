#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo"
out="/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch"
py="/home/ubuntu/exper-tran/.venv-a100/bin/python"
tools="$repo/docs/kdd2027_next/tools"
export PYTHONDONTWRITEBYTECODE=1 PRIMARY_ML_CKA_STRICT_BF16=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$repo/src:$repo/scripts/kdd2027/extension:$repo/scripts/kdd2027/prepared"
base_pythonpath="$PYTHONPATH"
craft_compat="/ephemeral/kdd2027-next/craft-compat"
export HF_MODULES_CACHE=/ephemeral/kdd2027-next/hf-modules

run_craft() {
    PYTHONPATH="$craft_compat:$base_pythonpath" "$py" "$tools/craft_crossvlad_smoke.py" --mode cpu-engineering || return $?
    PYTHONPATH="$craft_compat:$base_pythonpath" "$py" "$tools/craft_crossvlad_smoke.py" --mode gpu-smoke || return $?
    "$py" "$tools/evaluate_craft_crossvlad.py"
}

run_apgd() {
    "$py" "$tools/apgd_llava_smoke.py" --mode cpu-engineering || return $?
    "$py" "$tools/apgd_llava_smoke.py" --mode gpu-smoke || return $?
    "$py" "$tools/evaluate_apgd_llava.py"
}

status=0
for method in craft apgd; do
    printf 'START %s %s\n' "$(date -u +%FT%TZ)" "$method"
    if "run_$method" >>"$out/${method}_baseline_smoke.log" 2>&1; then
        printf 'COMPLETE %s %s\n' "$(date -u +%FT%TZ)" "$method"
    else
        printf 'FAILED %s %s (exit %s)\n' "$(date -u +%FT%TZ)" "$method" "$?"
        status=1
    fi
done
exit "$status"
