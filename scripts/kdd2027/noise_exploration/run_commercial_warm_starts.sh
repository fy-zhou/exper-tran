#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/src:$PWD/scripts/kdd2027/noise_exploration:$PWD/experiments/2026-10-a100-precommercial-v7-targeted-50/src"
py=/home/ubuntu/exper-tran/.venv-a100/bin/python
script=scripts/kdd2027/noise_exploration/commercial_warm_starts.py
out=/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/commercial_warm_starts
mkdir -p "$out/logs"
exec 9>"$out/owner.lock"
flock -n 9
"$py" "$script" prepare
queue() {
    local model=$1 budget=$2 task=$3 arm
    for arm in foa_attack_refined m_attack_refined; do
        echo "RUN $model $budget $task $arm"
        "$py" -u "$script" transport --model "$model" --budget "$budget" --task "$task" --arm "$arm" \
            >>"$out/logs/${model}_${budget}_${task}_${arm}.log" 2>&1 || return
    done
}
luna() {
    for budget in 8 16; do
        for task in imagenet crossvlad llava; do
            queue gpt-6-luna "$budget" "$task" || return
        done
    done
}
other_targets() {
    queue gpt-6.2-sol 8 imagenet || return
    queue gpt-6.1-terra 8 imagenet
}
luna & luna_pid=$!
other_targets & other_pid=$!
failed=0
wait "$luna_pid" || failed=1
wait "$other_pid" || failed=1
"$py" "$script" report
if (( failed == 0 )); then
    for budget in 8 16; do
        "$py" -u "$script" judge --budget "$budget" >>"$out/logs/judge_$budget.log" 2>&1 || { failed=1; break; }
    done
fi
"$py" scripts/kdd2027/noise_exploration/publish_warm_start_results.py
dest=docs/kdd2027_noise_exploration/data/warm_start_results
if ! git diff --quiet HEAD -- "$dest" || [[ -n "$(git ls-files --others --exclude-standard -- "$dest")" ]]; then
    git add -- "$dest"
    git commit --only -m "Publish commercial warm-start evaluation results" -- "$dest"
fi
git push origin HEAD:refs/heads/experiment/kdd2027-noise-method-exploration
exit "$failed"
