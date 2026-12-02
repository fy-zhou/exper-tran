#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo"
out="/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch"
py="/home/ubuntu/exper-tran/.venv-a100/bin/python"
tools="$repo/docs/kdd2027_next/tools"
export PYTHONPATH="$repo/src:$repo/scripts/kdd2027/extension:$repo/scripts/kdd2027/prepared"
export PRIMARY_ML_CKA_STRICT_BF16=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
run_scope() {
    local scope="$1"
    "$py" "$tools/run_v2_benchmarks.py" "$out" "$scope" prepare || return $?
    bash "$tools/run_v2_engineering.sh" "$out/m_attack_v2_50_$scope" 50 "$out/m_attack_v2_${scope}_packet.json" || return $?
    "$py" "$tools/run_v2_benchmarks.py" "$out" "$scope" evaluate
}
if (( $# == 0 )); then
    set -- crossvlad10 llava10 imagenet150
fi
status=0
for scope in "$@"; do
    printf 'START %s %s\n' "$(date -u +%FT%TZ)" "$scope"
    if run_scope "$scope" >"$out/m_attack_v2_50_$scope.log" 2>&1; then
        printf 'COMPLETE %s %s\n' "$(date -u +%FT%TZ)" "$scope"
    else
        printf 'FAILED %s %s (exit %s)\n' "$(date -u +%FT%TZ)" "$scope" "$?"
        status=1
    fi
done
exit "$status"
