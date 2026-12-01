"""Check the pinned Florence-2 loader on two clean development images."""
import json
from pathlib import Path
import time

from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, __version__ as transformers_version
from primary_ml_cka.baselines.protocol import atomic, sha

ROOT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")
OUT = ROOT / "craft_load_smoke"
REV = "21a599d414c4d928c9032694c424fb94458e3594"
MODEL = Path("/ephemeral/kdd2027-next/hf-cache/models--microsoft--Florence-2-large/snapshots") / REV


def main():
    OUT.mkdir(exist_ok=True)
    atomic(OUT / "state.json", {"status": "LOADING", "revision": REV})
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to("cuda").eval()
    floating = {}
    for _, parameter in model.named_parameters():
        if parameter.is_floating_point():
            key = str(parameter.dtype)
            floating[key] = floating.get(key, 0) + parameter.numel()
    if set(floating) != {"torch.bfloat16"} or getattr(model, "is_quantized", False):
        raise ValueError(f"Unexpected weight format: {floating}")
    cohort = json.loads((ROOT / "anyattack_coco_dev/cohort.json").read_text())["pairs"][:2]
    rows = []
    for row in cohort:
        image_id = row["source"]
        path = ROOT / "anyattack_coco_dev/source_images" / f"{image_id:012}.jpg"
        with Image.open(path) as image:
            inputs = processor(text="<CAPTION>", images=image.convert("RGB"), return_tensors="pt")
        inputs = {k: (v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.cuda())
                  for k, v in inputs.items()}
        torch.cuda.synchronize()
        start = time.monotonic()
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=40, do_sample=False)
        torch.cuda.synchronize()
        answer = processor.batch_decode(tokens, skip_special_tokens=True)[0]
        if not answer.strip():
            raise ValueError(f"Empty clean caption for {image_id}")
        rows.append({"image_id": image_id, "image_sha256": sha(path), "caption": answer,
                     "seconds": time.monotonic() - start})
    atomic(OUT / "results.json", {"revision": REV, "transformers": transformers_version, "parameter_counts": floating,
                                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                                  "captions": rows})
    atomic(OUT / "state.json", {"status": "PASS", "scope": "clean caption load only"})


if __name__ == "__main__":
    main()
