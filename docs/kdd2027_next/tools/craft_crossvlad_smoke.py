"""Run the pinned CRAFT region objective with the registered BF16 224px adaptation."""
import argparse
import contextlib
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoProcessor, __version__ as transformers_version

from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt

OUT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")
ARCHIVE = OUT.parent / "kdd2027_baseline_reproduction"
MANIFEST = ARCHIVE / "protocol_smoke10_v2/crossvlad_manifest.json"
CACHE = Path("/ephemeral/kdd2027-next")
UPSTREAM = CACHE / "craft"
PIN = "0f457d73b049d62111d39c69d893f2f7d10574b9"
REVISION = "21a599d414c4d928c9032694c424fb94458e3594"
SNAPSHOT = CACHE / "hf-cache/models--microsoft--Florence-2-large/snapshots" / REVISION
BUDGET = 16 / 255


def setup():
    if subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("Unexpected CRAFT source revision")
    if subprocess.check_output(["git", "-C", str(UPSTREAM), "status", "--porcelain"], text=True).strip():
        raise ValueError("CRAFT source tree differs from the pinned revision")
    sys.path.insert(0, str(UPSTREAM))
    from models.florence2 import EvalModel

    rows = json.loads(MANIFEST.read_text())["images"]
    if len(rows) != 10 or len({r["image_id"] for r in rows}) != 10:
        raise ValueError("Expected the registered ten-image cohort")
    for row in rows:
        label = row["official_label"]
        original_size = (label["image_width"], label["image_height"])
        box = label["source_object_boxes"][0]
        scaled = EvalModel.convert_bbox(None, box, original_size, (768, 768))
        indices = EvalModel.get_patch_indices(None, scaled)
        if not indices or sha(row["clean"]) != row["clean_sha256"]:
            raise ValueError(f"Empty region or invalid canvas: {row['image_id']}")
    return rows, EvalModel


def generate(row, florence, upstream, steps, device):
    label = row["official_label"]
    size = (label["image_width"], label["image_height"])
    bbox = label["source_object_boxes"][0]
    indices = upstream.get_patch_indices(None, upstream.convert_bbox(None, bbox, size, (768, 768)))
    x1, y1, x2, y2 = upstream.convert_bbox(None, bbox, size, (224, 224))
    with Image.open(row["clean"]) as image:
        pixels = np.asarray(image.convert("RGB")).copy()
    if pixels.shape != (224, 224, 3):
        raise ValueError("Invalid registered canvas")
    clean = torch.from_numpy(pixels).to(device, torch.float32).permute(2, 0, 1)[None] / 255
    mask = torch.zeros_like(clean)
    mask[:, :, y1:y2, x1:x2] = 1
    processor = florence.processor.image_processor
    mean = clean.new_tensor(processor.image_mean).reshape(1, 3, 1, 1)
    std = clean.new_tensor(processor.image_std).reshape(1, 3, 1, 1)
    with torch.no_grad():
        positive = upstream.get_text_embeds(florence, row["target_category"]).mean(dim=1).float()
        negative = upstream.get_text_embeds(florence, row["source_category"]).mean(dim=1).float()
    seed = int(digest([42, row["image_id"], "craft_224"])[:8], 16)
    rng = torch.Generator(device=device).manual_seed(seed)
    delta = torch.empty_like(clean).uniform_(-BUDGET, BUDGET, generator=rng) * mask
    delta = (clean + delta).clamp(0, 1) - clean
    best_loss = float("inf")
    best_delta = None
    for step in range(steps):
        delta.requires_grad_(True)
        resized = F.interpolate(clean + delta, size=(768, 768), mode="bicubic",
                                align_corners=False, antialias=True).clamp(0, 1)
        representation = florence.model._encode_image(((resized - mean) / std).to(torch.bfloat16))
        features = representation[:, indices, :].float().mean(dim=1)
        loss = F.relu(F.cosine_similarity(features, negative) - F.cosine_similarity(features, positive) + .9).mean()
        gradient, = torch.autograd.grad(loss, delta)
        if not gradient.isfinite().all() or not loss.isfinite():
            raise FloatingPointError("Non-finite regional loss or gradient")
        if step == 0 and not (gradient * mask).abs().max():
            raise FloatingPointError("No initial gradient inside the registered region")
        with torch.no_grad():
            delta = (delta - gradient.sign() * mask / 255).clamp(-BUDGET, BUDGET)
            delta = (clean + delta).clamp(0, 1) - clean
            if float(loss) < best_loss:
                best_loss = float(loss)
                best_delta = delta.detach().clone()
    adv = (255 * (clean + best_delta)[0].permute(1, 2, 0)).round().byte().cpu().numpy()
    distance = int(np.abs(adv.astype(np.int16) - pixels).max())
    if distance > 16 or not np.any(adv != pixels):
        raise ValueError("Invalid or identical frozen output")
    return adv, distance / 255, best_loss, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("check", "cpu-engineering", "gpu-smoke"))
    args = parser.parse_args()
    rows, upstream = setup()
    if args.mode == "check":
        print(f"Verified {len(rows)} frozen CrossVLAD canvases and region indices.")
        return
    engineering = args.mode == "cpu-engineering"
    device = "cpu" if engineering else "cuda"
    steps = 2 if engineering else 50
    rows = rows[:1] if engineering else rows
    run = OUT / ("craft_crossvlad_cpu_engineering" if engineering else "craft_crossvlad50_smoke")
    settings = {"method": "CRAFT (224px BF16 adaptation)", "steps": steps, "input_canvas": 224,
                "epsilon_raw_linf": BUDGET, "alpha": 1 / 255, "source": PIN, "checkpoint": REVISION,
                "manifest_sha256": sha(MANIFEST), "driver_sha256": sha(__file__),
                "transformers": transformers_version, "scope": args.mode}
    freeze(run / "method_lock.json", settings)
    with contextlib.ExitStack() as stack:
        if not engineering:
            owner = stack.enter_context((ARCHIVE / "reproduction_owner.lock").open("a"))
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stack.enter_context(campaign.gpu_owner(ARCHIVE))
        processor = AutoProcessor.from_pretrained(SNAPSHOT, local_files_only=True, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            SNAPSHOT, local_files_only=True, trust_remote_code=True, torch_dtype=torch.bfloat16
        ).eval().requires_grad_(False).to(device)
        params = [p for p in model.parameters() if p.is_floating_point()]
        if not params or {p.dtype for p in params} != {torch.bfloat16} or getattr(model, "is_quantized", False):
            raise ValueError("Expected unquantized BF16 Florence-2 weights")
        atomic(run / "bf16_audit.json", {"status": "PASS", "parameter_counts": {
            "torch.bfloat16": sum(p.numel() for p in params)}, "device": device, "revision": REVISION})
        florence = SimpleNamespace(processor=processor, model=model, tokenizer=processor.tokenizer,
                                   torch_dtype=torch.bfloat16, device=device)
        for row in rows:
            identity = digest(row["image_id"])[:18]
            folder = run / "attacks" / identity
            receipt = folder / "receipt.json"
            key = digest([settings, row])
            if valid_receipt(receipt, key):
                continue
            started = time.monotonic()
            adv, radius, loss, seed = generate(row, florence, upstream, steps, device)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "adv.png"
            tmp = folder / "adv.tmp.png"
            Image.fromarray(adv).save(tmp)
            tmp.replace(path)
            atomic(receipt, {"status": "ATTACK_FROZEN", "signature": key, "image_id": row["image_id"],
                             "clean": row["clean"], "adv": str(path), "target_access": False,
                             "steps": steps, "seed": seed, "linf_png": radius, "loss": loss,
                             "seconds": time.monotonic() - started,
                             "png_hashes": {row["clean"]: row["clean_sha256"], str(path): sha(path)}})
            print(f"FROZEN {row['image_id']} ({time.monotonic() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
