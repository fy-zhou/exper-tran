#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD/src:$PWD/experiments/2026-10-a100-precommercial-v7-targeted-50/src"
export HF_HOME=/ephemeral/kdd2027-noise PRIMARY_ML_CKA_STRICT_BF16=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export WARM_START_WORKER_GIB=22
out=/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/warm_start_budgets
base=/home/ubuntu/exper-tran/outputs/kdd2027_baseline_reproduction
py=/home/ubuntu/exper-tran/.venv-a100/bin/python
script=scripts/kdd2027/noise_exploration/warm_start_budgets.py
evaluator=scripts/kdd2027/noise_exploration/evaluate_warm_starts.py
mkdir -p "$out/logs"
exec 8>"$base/gpu_owner.lock"
flock -n 8
tasks=(imagenet crossvlad llava)
families=(internvl qwen gemma4)
for task in "${tasks[@]}"; do
    "$py" "$script" prepare "$task"
done
for split in smoke full; do
    for task in "${tasks[@]}"; do
        for levels in 8 16; do
            "$py" "$script" inputs "$task" --levels "$levels" --split "$split"
        done
    done
    for family in "${families[@]}"; do
        for levels in 8 16; do
            free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
            if (( free < 76000 )); then
                echo "GPU admission blocked: ${free} MiB free"
                exit 1
            fi
            echo "START $split $family $levels $(date -u +%FT%TZ)"
            pids=()
            for task in "${tasks[@]}"; do
                "$py" "$script" attack "$task" --family "$family" --levels "$levels" --split "$split" \
                    >>"$out/logs/${split}_${family}_${levels}_${task}.log" 2>&1 &
                pids+=("$!")
            done
            failed=0
            for idx in "${!pids[@]}"; do
                wait "${pids[$idx]}" || { failed=1; echo "FAILED ${tasks[$idx]}: $split $family $levels"; }
            done
            (( failed == 0 )) || exit 1
        done
        "$py" "$evaluator" "$split" "$family" >>"$out/logs/${split}_${family}_evaluation.log" 2>&1
        echo "EVALUATED $split $family $(date -u +%FT%TZ)"
    done
    "$py" "$evaluator" "$split" report
    "$py" scripts/kdd2027/noise_exploration/judge_warm_starts.py "$split"
done
