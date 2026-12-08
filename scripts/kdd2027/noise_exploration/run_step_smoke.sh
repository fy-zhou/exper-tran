#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD/src:$PWD/experiments/2026-10-a100-precommercial-v7-targeted-50/src"
export HF_HOME="${HF_HOME:-/ephemeral/kdd2027-noise}" PRIMARY_ML_CKA_STRICT_BF16=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false V8_RESERVED_GIB=16
out=/home/ubuntu/exper-tran/outputs/kdd2027_noise_method_exploration/step_smoke_8
mode=${1:-smoke}
case "$mode" in
    smoke|confirm) ;;
    *) printf 'Usage: %s [smoke|confirm]\n' "$0" >&2; exit 2 ;;
esac
mkdir -p "$out"
exec 9>"$out/runner.lock"
flock -n 9
attempt=$(mktemp -d "$out/attempt.XXXXXX")
python=/home/ubuntu/exper-tran/.venv-a100/bin/python
driver=scripts/kdd2027/noise_exploration/step_smoke.py
printf 'Logs in %s\n' "$attempt"
exec >>"$attempt/run.log" 2>&1
trap 'rc=$?; printf "%s EXIT %s\n" "$(date -u +%FT%TZ)" "$rc" >"$attempt/status"' EXIT
for phase in attack evaluate report; do
    printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$mode" "$phase" >"$attempt/status"
    nice -n 8 "$python" -u "$driver" "$phase" --split "$mode"
done
