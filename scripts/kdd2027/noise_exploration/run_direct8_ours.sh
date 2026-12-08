#!/usr/bin/env bash
set -eu
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD/src:$PWD/experiments/2026-10-a100-precommercial-v7-targeted-50/src"
export HF_HOME=/ephemeral/kdd2027-noise PRIMARY_ML_CKA_STRICT_BF16=1
export DIRECT8_WORKER_CAP_GIB=22
family=${1:-internvl}
case "$family" in internvl|qwen|gemma4) ;; *) exit 2 ;; esac
out=/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/direct8
mkdir -p "$out"
attempt=$(mktemp -d "$out/ours_attempt_${family}.XXXXXX")
exec 8>/home/ubuntu/exper-tran/outputs/kdd2027_baseline_reproduction/gpu_owner.lock
flock -n 8
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if [[ "$free" -lt 76000 ]]; then
    echo "Insufficient free memory for three capped workers" >"$attempt/status"
    exit 1
fi
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 2 >"$attempt/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python=/home/ubuntu/exper-tran/.venv-a100/bin/python
pids=()
for task in imagenet crossvlad llava; do
    "$python" scripts/kdd2027/noise_exploration/direct_ours.py attack "$task" "$family" >"$attempt/$task.log" 2>&1 &
    pids+=("$!")
done
result=0
for index in "${!pids[@]}"; do
    rc=0
    wait "${pids[$index]}" || rc=$?
    printf '%s %s\n' "$index" "$rc" >>"$attempt/status"
    if [[ "$rc" != 0 ]]; then result=1; fi
done
exit "$result"
