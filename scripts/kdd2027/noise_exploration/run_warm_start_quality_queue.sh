#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD/src:$PWD/experiments/2026-10-a100-precommercial-v7-targeted-50/src"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
root=/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration
out="$root/warm_start_budgets"
python=/home/ubuntu/exper-tran/.venv-a100/bin/python
exec 9>"$out/quality_queue.lock"
flock -n 9
while tmux has-session -t =kdd-luna-budget-complete 2>/dev/null; do sleep 30; done
"$python" scripts/kdd2027/noise_exploration/luna_budget_tables.py
for split in smoke full; do
    until [[ -s "$out/summary_$split.json" &&
             -s "$out/quality/$split/8/packet_status.json" &&
             -s "$out/quality/$split/16/packet_status.json" ]]; do
        if ! tmux has-session -t =kdd-warm-start-budgets 2>/dev/null &&
           ! tmux has-session -t =kdd-warm-start-quality-packets 2>/dev/null; then
            echo "BLOCKED: $split answer or packet pipeline exited before validation"
            exit 1
        fi
        sleep 30
    done
    "$python" -u scripts/kdd2027/noise_exploration/judge_warm_starts.py "$split" --authorized-luna-medium \
        >>"$out/logs/quality_authorized_$split.log" 2>&1
    echo "COMPLETE $split quality $(date -u +%FT%TZ)"
done
