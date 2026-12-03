#!/usr/bin/env bash
# Run the user's approved weak controls without changing their frozen smoke method.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo"
out="/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch"
tools="$repo/docs/kdd2027_next/tools"
py="/home/ubuntu/exper-tran/.venv-a100/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PRIMARY_ML_CKA_STRICT_BF16=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 HF_MODULES_CACHE=/ephemeral/kdd2027-next/hf-modules
export PYTHONPATH="$repo/src:$repo/scripts/kdd2027/extension:$repo/scripts/kdd2027/prepared:$repo/scripts/kdd2027/nov21"
mode="${1:-gpu}"
case "$mode" in
    gpu|judge) ;;
    *) echo "Usage: $0 gpu | judge --authorized-luna-medium" >&2; exit 2 ;;
esac
mkdir -p "$out/remaining_formal"
queue="$out/remaining_formal"
exec 9>"$queue/$mode.lock"
flock -n 9

stage() {
    local label="$1"
    shift
    printf 'START %s %s\n' "$(date -u +%FT%TZ)" "$label"
    local rc=0
    "$@" >>"$queue/$label.log" 2>&1 || rc=$?
    printf 'EXIT %s %s %s\n' "$(date -u +%FT%TZ)" "$label" "$rc"
    return "$rc"
}

crossvlad() {
    local method="$1"
    local result="$out/${method}_crossvlad50_formal_evaluation/summary.json"
    if [[ -f "$result" ]]; then return 0; fi
    stage "${method}_generate" env PYTHONPATH="/ephemeral/kdd2027-next/craft-compat:$PYTHONPATH" \
        "$py" "$tools/run_crossvlad_candidate.py" "$method" formal generate || return $?
    stage "${method}_evaluate" "$py" "$tools/run_crossvlad_candidate.py" "$method" formal evaluate
}

if [[ "$mode" == gpu ]]; then
    failed=0
    if [[ ! -f "$out/apgd_llava50_formal_quality_packets/status.json" ]]; then
        if stage apgd_generate "$py" "$tools/run_apgd_llava30.py" generate; then
            stage apgd_evaluate "$py" "$tools/run_apgd_llava30.py" evaluate || failed=1
        else
            failed=1
        fi
    fi
    crossvlad tlm_ic || failed=1
    crossvlad craft_224 || failed=1
    printf '%s\n' "$failed" >"$queue/gpu_exit_code.tmp"
    mv "$queue/gpu_exit_code.tmp" "$queue/gpu_exit_code"
    exit "$failed"
fi

if [[ "${2:-}" != --authorized-luna-medium ]]; then
    echo "Usage: $0 judge --authorized-luna-medium" >&2
    exit 2
fi
deadline=$(( $(date +%s) + 6 * 3600 ))
failed=0
for name in m_attack_v2_50_llava30 apgd_llava50_formal; do
    packets="$out/${name}_quality_packets"
    while [[ ! -f "$packets/status.json" && ! -f "$queue/gpu_exit_code" && $(date +%s) -lt $deadline ]]; do
        sleep 20
    done
    if [[ -f "$packets/official_quality_summary.json" ]]; then continue; fi
    if [[ ! -f "$packets/status.json" ]]; then
        echo "BLOCKED $name missing completed quality packets" >&2
        failed=1
        continue
    fi
    stage "${name}_judge" "$py" "$tools/score_closeout_llava.py" "$packets" \
        --deadline-utc-epoch "$deadline" --authorized-luna-medium || failed=1
done
printf '%s\n' "$failed" >"$queue/judge_exit_code.tmp"
mv "$queue/judge_exit_code.tmp" "$queue/judge_exit_code"
exit "$failed"
