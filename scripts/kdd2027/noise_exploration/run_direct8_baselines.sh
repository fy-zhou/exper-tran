#!/usr/bin/env bash
set -eu
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD/src:$PWD/scripts/kdd2027/noise_exploration"
export PRIMARY_ML_CKA_STRICT_BF16=1 HF_HOME=/ephemeral/kdd2027-noise
output=/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/direct8
attempt=$(mktemp -d "$output/baseline_attempt.XXXXXX")
exec 8>/home/ubuntu/exper-tran/outputs/kdd2027_baseline_reproduction/gpu_owner.lock
flock -n 8
if (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) < 71680 )); then
    echo "Insufficient memory for three capped workers" >"$attempt/status"
    exit 1
fi
python=/home/ubuntu/exper-tran/.venv-a100/bin/python
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5 >"$attempt/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
run_task() {
    local task=$1
    shift
    local method
    for method in "$@"; do
        local rc=0
        "$python" - "$task" "$method" >"$attempt/${task}_${method}.log" 2>&1 <<'PY' || rc=$?
import sys
import torch
from direct_baselines import attack
torch.cuda.set_per_process_memory_fraction(20 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
attack(sys.argv[1], sys.argv[2], 1)
attack(sys.argv[1], sys.argv[2], None)
PY
        printf '%s %s %s\n' "$task" "$method" "$rc" >>"$attempt/status"
    done
}
run_task imagenet pgd mi_fgsm m_attack foa_attack &
a=$!
run_task llava pgd mi_fgsm m_attack foa_attack &
b=$!
run_task crossvlad m_attack foa_attack &
c=$!
wait "$a"
wait "$b"
wait "$c"
if grep -Eq ' [1-9][0-9]*$' "$attempt/status"; then exit 1; fi
