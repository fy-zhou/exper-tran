#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo"
out="/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch"
py="/home/ubuntu/exper-tran/.venv-a100/bin/python"
tools="$repo/docs/kdd2027_next/tools"
export PYTHONPATH="$repo/src:$repo/scripts/kdd2027/extension"
export PRIMARY_ML_CKA_STRICT_BF16=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
"$py" "$tools/prepare_v2_dev30.py" "$out"
bash "$tools/run_v2_engineering.sh" "$out/m_attack_v2_50_dev30" 50 "$out/m_attack_v2_dev30_packet.json"
"$py" "$tools/evaluate_v2_dev30.py" "$out"
