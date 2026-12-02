"""Robust-LLaVA APGD optimizer with a fixed LLaVA-1.5 VQA surrogate."""
import argparse
from contextlib import ExitStack
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, LlavaForConditionalGeneration

from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt

OUT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")
ARCHIVE = OUT.parent / "kdd2027_baseline_reproduction"
CACHE = Path("/ephemeral/kdd2027-next")
UPSTREAM = CACHE / "robust-llava"
PIN = "fcce0936e0fa30747e438a816bab2c406522e718"
MODEL_ID = "llava-hf/llava-1.5-7b-hf"
REVISION = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
SNAPSHOT = CACHE / "hf-cache/models--llava-hf--llava-1.5-7b-hf/snapshots" / REVISION
PACKET = OUT / "m_attack_v2_llava10_packet.json"
BUDGET = 16 / 255


def registered_inputs():
    actual = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if actual != PIN or subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "status", "--porcelain"], text=True
    ).strip():
        raise ValueError("Unexpected Robust-LLaVA source tree")
    path = UPSTREAM / "vlm_eval/attacks/apgd.py"
    spec = importlib.util.spec_from_file_location("robust_llava_apgd", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = json.loads(PACKET.read_text())["images"]
    if len({r["image_id"] for r in rows}) != 10:
        raise ValueError("Expected ten frozen LLaVA smoke images")
    for row in rows:
        if sha(row["clean"]) != row["clean_sha256"] or len(
            [q for q in row["queries"] if q["category"] == "conv"]
        ) != 1:
            raise ValueError(f"Unexpected canonical input or conversation question: {row['image_id']}")
    return rows, module.APGD, path


def pixel_input(processor, model, row, device):
    query, = [q for q in row["queries"] if q["category"] == "conv"]
    prompt = f'USER: <image>\n{query["text"]}\nASSISTANT:'
    answer = query["reference_answer"].strip()
    with Image.open(row["clean"]) as image:
        image = image.convert("RGB")
        clean0 = np.asarray(image).copy()
        if clean0.shape != (224, 224, 3):
            raise ValueError("Unexpected canvas")
        inputs = processor(text=prompt + " " + answer, images=image, return_tensors="pt")
        prefix = processor(text=prompt, images=image, return_tensors="pt")["input_ids"][0]
    ids = inputs["input_ids"][0]
    if len(ids) <= len(prefix) or not torch.equal(ids[:len(prefix)], prefix):
        raise ValueError("Fixed reference answer does not tokenize after the prompt boundary")
    height, width = inputs.pop("pixel_values").shape[-2:]
    inputs = {k: v.to(device) for k, v in inputs.items()}
    labels = inputs["input_ids"].clone()
    labels[:, :len(prefix)] = -100
    prep = processor.image_processor
    clean = torch.from_numpy(clean0).to(device, torch.float32).permute(2, 0, 1)[None] / 255
    mean = clean.new_tensor(prep.image_mean).reshape(1, 3, 1, 1)
    std = clean.new_tensor(prep.image_std).reshape(1, 3, 1, 1)

    def loss(pixels):
        resized = F.interpolate(pixels, size=(height, width), mode="bicubic",
                                align_corners=False, antialias=True).clamp(0, 1)
        return model(**inputs, labels=labels, use_cache=False,
                     pixel_values=((resized - mean) / std).to(torch.bfloat16)).loss.float()[None]

    return clean, clean0, loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("check", "cpu-engineering", "gpu-smoke"))
    args = parser.parse_args()
    rows, apgd, upstream_file = registered_inputs()
    if args.mode == "check":
        processor = AutoProcessor.from_pretrained(SNAPSHOT, local_files_only=True)
        pixel_input(processor, None, rows[0], "cpu")
        print("Pinned APGD source, manifest and reference-answer tokenization verified.")
        return
    cpu = args.mode == "cpu-engineering"
    device = "cpu" if cpu else "cuda"
    steps = 2 if cpu else 50
    rows = rows[:1] if cpu else rows
    run = OUT / ("apgd_llava_cpu_engineering" if cpu else "apgd_llava50_smoke")
    settings = {"method": "APGD (image-only, answer quality)", "steps": steps,
                "epsilon_raw_linf": BUDGET, "input_canvas": 224, "checkpoint": REVISION,
                "source": PIN, "objective": "maximize reference answer loss on conversation question",
                "manifest_sha256": sha(PACKET), "driver_sha256": sha(__file__),
                "apgd_sha256": sha(upstream_file), "scope": args.mode}
    freeze(run / "method_lock.json", settings)
    with ExitStack() as stack:
        if not cpu:
            owner = stack.enter_context((ARCHIVE / "reproduction_owner.lock").open("a"))
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stack.enter_context(campaign.gpu_owner(ARCHIVE))
        processor = AutoProcessor.from_pretrained(SNAPSHOT, local_files_only=True)
        model = LlavaForConditionalGeneration.from_pretrained(
            SNAPSHOT, local_files_only=True, dtype=torch.bfloat16
        ).eval().requires_grad_(False).to(device)
        atomic(run / "bf16_audit.json", audit_model(model, {"repo_id": MODEL_ID, "revision": REVISION}, "proxy"))
        for row in rows:
            folder = run / "attacks" / digest(row["image_id"])[:18]
            key = digest([settings, row])
            receipt = folder / "receipt.json"
            if valid_receipt(receipt, key):
                continue
            started = time.monotonic()
            clean, clean0, loss = pixel_input(processor, model, row, device)
            runner = apgd(loss, norm="linf", eps=BUDGET, mask_out="none", initial_stepsize=1.0)
            adv = runner.perturb(clean, iterations=steps).detach()
            if not adv.isfinite().all():
                raise FloatingPointError("Non-finite APGD output")
            adv = (adv.clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
            distance = int(np.abs(adv.astype(np.int16) - clean0).max())
            if not 0 < distance <= 16:
                raise ValueError("Invalid or identical APGD PNG")
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "adv.png"
            tmp = folder / "adv.tmp.png"
            Image.fromarray(adv).save(tmp)
            tmp.replace(path)
            atomic(receipt, {"status": "ATTACK_FROZEN", "signature": key, "image_id": row["image_id"],
                             "clean": row["clean"], "adv": str(path), "target_access": False,
                             "steps": steps, "linf_png": distance / 255, "seconds": time.monotonic() - started,
                             "png_hashes": {row["clean"]: row["clean_sha256"], str(path): sha(path)}})
            print(f"FROZEN {row['image_id']} ({time.monotonic() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
