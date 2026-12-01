#!/usr/bin/env bash
set -euo pipefail
repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$repo"
export PYTHONPATH="$repo/src"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
cache=/ephemeral/kdd2027-next
archive=/home/ubuntu/exper-tran/outputs/kdd2027_baseline_reproduction
out=/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch/anyattack_engineering
py=/home/ubuntu/exper-tran/.venv-a100/bin/python
clip_sha=40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af
decoder_sha=bed1f25d46b4eaef0c3d4eb39c3853b2241991cc048b3b2fff21b7b8c38e0070
mkdir -p "$out"
exec 9>"$out/owner.lock"
flock -n 9
download_checked() {
    local name="$1" digest="$2" url="$3"
    if [[ ! -e "$name" ]]; then
        curl -fLsS --retry 3 --max-time 900 -o "$name.partial" "$url"
        printf '%s  %s\n' "$digest" "$name.partial" | sha256sum -c -
        mv "$name.partial" "$name"
    fi
    printf '%s  %s\n' "$digest" "$name" | sha256sum -c -
}
download_checked "$cache/ViT-B-32.pt" "$clip_sha" \
  "https://openaipublic.azureedge.net/clip/models/$clip_sha/ViT-B-32.pt" &
clip_job=$!
download_checked "$cache/coco_cos.pt" "$decoder_sha" \
  'https://huggingface.co/jiamingzz/anyattack/resolve/4c7172a1ada67ab01e6606ddda4ccacb1362ea4a/checkpoints/coco_cos.pt' &
decoder_job=$!
failed=0
wait "$clip_job" || failed=1
wait "$decoder_job" || failed=1
if (( failed )); then exit 2; fi
"$py" scripts/kdd2027/prepared/prepare_or_generate.py --method anyattack --generate \
  --packet "$archive/prepared_remaining/anyattack_smoke.json" --output "$out" \
  --clip-weights "$cache/ViT-B-32.pt" --decoder-weights "$cache/coco_cos.pt" \
  --decoder-sha256 "$decoder_sha"
"$py" - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
files = sorted((out / "attacks").glob("*/receipt.json"))
receipts = [json.loads(f.read_text()) for f in files]
audits = json.loads((out / "bf16_audit.json").read_text())
if len(receipts) != 2 or any(r["linf_png"] > 16 / 255 + 1e-7 for r in receipts):
    raise SystemExit("Missing engineering receipts or invalid pixel budget")
if not audits or any(a["status"] != "PASS" for a in audits):
    raise SystemExit("BF16 audit failed")
print("ENGINEERING_PASS two historical debug inputs. Native task efficacy is unmeasured.")
PY
