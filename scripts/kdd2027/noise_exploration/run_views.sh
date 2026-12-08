#!/usr/bin/env bash
set -eu
root=$(git rev-parse --show-toplevel)
cd "$root"
export PYTHONPATH="$root/src:$root/experiments/2026-10-a100-precommercial-v7-targeted-50/src"
export PRIMARY_ML_CKA_STRICT_BF16=1 HF_HOME=/ephemeral/kdd2027-noise
study=/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/view_diagnostics
python=/home/ubuntu/exper-tran/.venv-a100/bin/python
exec 8>/home/ubuntu/exper-tran/outputs/kdd2027_baseline_reproduction/gpu_owner.lock
flock -n 8
mkdir -p "$study"
attempt=$(mktemp -d "$study/attempt.XXXXXX")
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 28672 )); then
    echo "Insufficient free VRAM for the three measured forward-only workers" >"$attempt/status"
    exit 1
fi
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1 >"$attempt/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
workflow=scripts/kdd2027/noise_exploration/view_diagnostics.py
"$python" "$workflow" "CLIP ViT-L/14" >"$attempt/clip.log" 2>&1 &
clip=$!
"$python" "$workflow" "Qwen3.5-2B" >"$attempt/qwen.log" 2>&1 &
qwen=$!
"$python" "$workflow" "Gemma 4 E2B-it" >"$attempt/gemma.log" 2>&1 &
gemma=$!
status=0
for pid in "$clip" "$qwen" "$gemma"; do
    wait "$pid" || status=1
done
printf '%s\n' "$status" >"$attempt/status"
exit "$status"
