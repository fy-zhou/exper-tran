#!/usr/bin/env bash
set -u
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD/src:$PWD/experiments/2026-10-a100-precommercial-v7-targeted-50/src"
export HF_HOME=/ephemeral/kdd2027-noise PRIMARY_ML_CKA_STRICT_BF16=1
out=/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/direct8
attempt=$(mktemp -d "$out/queue.XXXXXX")
python=/home/ubuntu/exper-tran/.venv-a100/bin/python
runner=scripts/kdd2027/noise_exploration
while tmux has-session -t =kdd-direct8-ours 2>/dev/null; do sleep 15; done
run_step() {
    local id=$1
    shift
    local rc=0
    printf 'START %s\n' "$id" >>"$attempt/progress"
    "$@" >"$attempt/$id.log" 2>&1 || rc=$?
    printf 'EXIT %s %s\n' "$id" "$rc" >>"$attempt/progress"
    return "$rc"
}
run_step evaluate_ours_internvl "$python" "$runner/direct_evaluate.py" InternVL3.5-14B-HF --ours-only
for family in qwen gemma4; do
    while tmux has-session -t =kdd-direct8-models 2>/dev/null; do sleep 15; done
    if [[ "$family" == qwen ]]; then
        target=Qwen3.5-27B
    else
        target="Gemma 4 31B-it"
    fi
    run_step "generate_ours_$family" bash "$runner/run_direct8_ours.sh" "$family"
    run_step "evaluate_ours_$family" "$python" "$runner/direct_evaluate.py" "$target" --ours-only
done
if grep -Eq '^EXIT .* [1-9][0-9]*$' "$attempt/progress"; then exit 1; fi
