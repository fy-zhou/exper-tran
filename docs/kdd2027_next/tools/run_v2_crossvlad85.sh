#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo"
out="/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch"
py="/home/ubuntu/exper-tran/.venv-a100/bin/python"
tools="$repo/docs/kdd2027_next/tools"
export PYTHONPATH="$repo/src:$repo/scripts/kdd2027/extension:$repo/scripts/kdd2027/prepared"
export PRIMARY_ML_CKA_STRICT_BF16=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
"$py" "$tools/run_v2_crossvlad85.py" "$out" prepare
bash "$tools/run_v2_engineering.sh" "$out/m_attack_v2_50_crossvlad85" 50 "$out/m_attack_v2_crossvlad85_packet.json"
"$py" "$tools/run_v2_crossvlad85.py" "$out" evaluate
