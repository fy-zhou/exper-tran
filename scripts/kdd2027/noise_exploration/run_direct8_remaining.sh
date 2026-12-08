#!/usr/bin/env bash
set -u
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD/src:$PWD/scripts/kdd2027/noise_exploration" PRIMARY_ML_CKA_STRICT_BF16=1
export HF_HOME=/ephemeral/kdd2027-noise
output=/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/direct8
attempt=$(mktemp -d "$output/remaining_attempt.XXXXXX")
python=/home/ubuntu/exper-tran/.venv-a100/bin/python
runner=scripts/kdd2027/noise_exploration
while tmux has-session -t =kdd-direct8-baselines 2>/dev/null || tmux has-session -t =kdd-direct8-extra-models 2>/dev/null; do sleep 15; done
(
    exec 8>/home/ubuntu/exper-tran/outputs/kdd2027_baseline_reproduction/gpu_owner.lock
    flock 8
    if (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) < 71680 )); then
        echo "Insufficient free GPU memory" >"$attempt/extra_status"
        exit 1
    fi
    run_group() {
        local task=$1
        shift
        local method rc
        for method in "$@"; do
            rc=0
            "$python" - "$task" "$method" >"$attempt/${task}_${method}.log" 2>&1 <<'PY' || rc=$?
import sys
import torch
from direct_extra_baselines import attack
torch.cuda.set_per_process_memory_fraction(20 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
attack(sys.argv[1],sys.argv[2])
PY
            echo "$task $method $rc" >>"$attempt/extra_status"
        done
    }
    run_group imagenet m_attack_v2 ssa_cwa_clip &
    imagenet=$!
    run_group crossvlad craft_224 tlm_ic ssa_cwa_clip m_attack_v2 &
    crossvlad=$!
    run_group llava apgd_answer_loss m_attack_v2 &
    llava=$!
    wait "$imagenet"
    wait "$crossvlad"
    wait "$llava"
)
for target in InternVL3.5-14B-HF Qwen3.5-27B "Gemma 4 31B-it"; do
    tag="${target// /_}"
    rc=0
    "$python" "$runner/direct_evaluate.py" "$target" >"$attempt/evaluation_$tag.log" 2>&1 || rc=$?
    echo "$target $rc" >>"$attempt/evaluation_status"
done
"$python" "$runner/direct_full_report.py" >"$attempt/report.log" 2>&1
