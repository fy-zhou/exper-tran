#!/usr/bin/env bash
set -euo pipefail
out="$1"
steps="${2:-2}"
case "$steps" in
    2|50) ;;
    *) echo "Only 2 or 50 steps are registered"; exit 2 ;;
esac
cache=/ephemeral/kdd2027-next/hf-cache
deps=/ephemeral/kdd2027-next/v2-deps
py=/home/ubuntu/exper-tran/.venv-a100/bin/python
archive=/home/ubuntu/exper-tran/outputs/kdd2027_baseline_reproduction
packet="${3:-$archive/prepared_remaining/m_attack_v2_smoke.json}"
mkdir -p "$out" "$deps"
uv pip install --target "$deps" 'omegaconf==2.3.0' 'einops==0.8.1'
export PYTHONPATH="$PWD/src:$PWD/scripts/kdd2027/prepared:$deps"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
"$py" - "$cache" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download
from reproduction import BACKBONES
for repo, revision in BACKBONES.values():
    info = HfApi().model_info(repo, revision=revision)
    files = {x.rfilename for x in info.siblings}
    weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    if weights not in files:
        raise RuntimeError(f"No expected weight artifact: {repo}@{revision}")
    print("CHECKPOINT", repo, revision, weights, flush=True)
    snapshot_download(repo, revision=revision, cache_dir=sys.argv[1],
                      allow_patterns=["*.json", weights], max_workers=2)
PY
"$py" scripts/kdd2027/prepared/prepare_or_generate.py --method m_attack_v2 --steps "$steps" \
  --generate --packet "$packet" --cache "$cache" --output "$out"
"$py" - "$out" "$steps" "$packet" <<'PY'
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
receipts = [json.loads(p.read_text()) for p in (root / "attacks").glob("*/receipt.json")]
audits = json.loads((root / "bf16_audit.json").read_text())
expected_ids = {x["image_id"] for x in json.loads(Path(sys.argv[3]).read_text())["images"]}
if {x["image_id"] for x in receipts} != expected_ids or len(receipts) != len(expected_ids) or any(x["steps"] != int(sys.argv[2]) or x["linf_png"] > 16/255+1e-7 for x in receipts):
    raise SystemExit("Engineering output incomplete")
if not audits or any(x["status"] != "PASS" for x in audits):
    raise SystemExit("BF16 audit failed")
print("ENGINEERING_PASS; this run does not measure target efficacy.")
PY
