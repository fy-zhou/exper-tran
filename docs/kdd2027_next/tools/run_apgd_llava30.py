"""Resume the 50-step APGD control on all official LLaVA question images."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

import apgd_llava_smoke as apgd
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt

OUT = apgd.OUT
RUN = OUT / "apgd_llava50_formal"
MANIFEST = apgd.ARCHIVE / "extension/manifests/llava_bench_coco.json"
OLD_RUN = OUT / "apgd_llava50_smoke"


def generate(limit):
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    smoke, optimizer, path = apgd.registered_inputs()
    rows = json.loads(MANIFEST.read_text())["images"]
    if len({r["image_id"] for r in rows}) != 30 or any(len(r["queries"]) != 3 for r in rows):
        raise ValueError("Expected original 30 images and their 90 questions")
    original = json.loads((OLD_RUN / "method_lock.json").read_text())
    if (original["steps"] != 50 or original["checkpoint"] != apgd.REVISION
            or original["driver_sha256"] != sha(apgd.__file__)
            or original["apgd_sha256"] != sha(path)
            or original["manifest_sha256"] != sha(apgd.PACKET)):
        raise ValueError("APGD smoke science differed from the formal condition")
    settings = {**original, "scope": "formal", "manifest_sha256": sha(MANIFEST),
                "formal_driver_sha256": sha(__file__)}
    freeze(RUN / "method_lock.json", settings)
    by_id = {r["image_id"]: r for r in smoke}
    pending = []
    for row in rows:
        key = digest(row["image_id"])[:18]
        dest = RUN / "attacks" / key / "receipt.json"
        if valid_receipt(dest, digest([settings, row])):
            continue
        if row["image_id"] in by_id:
            saved = by_id[row["image_id"]]
            if any(saved[k] != v for k, v in row.items()):
                raise ValueError("APGD smoke and final inputs differ")
            src = OLD_RUN / "attacks" / key / "receipt.json"
            if not valid_receipt(src, digest([original, saved])):
                raise ValueError("Invalid APGD smoke PNG")
            frozen = json.loads(src.read_text())
            freeze(dest, {**frozen, "signature": digest([settings, row]), "reused_sha256": sha(src)})
        else:
            pending.append(row)
    if not pending:
        return
    with (apgd.ARCHIVE / "reproduction_owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with campaign.gpu_owner(apgd.ARCHIVE):
            processor = AutoProcessor.from_pretrained(apgd.SNAPSHOT, local_files_only=True)
            model = LlavaForConditionalGeneration.from_pretrained(
                apgd.SNAPSHOT, local_files_only=True, dtype=torch.bfloat16
            ).eval().requires_grad_(False).cuda()
            audit = audit_model(model, {"repo_id": apgd.MODEL_ID, "revision": apgd.REVISION}, "proxy")
            atomic(RUN / "bf16_audit.json", audit)
            for row in pending[:limit]:
                began = time.monotonic()
                if sha(row["clean"]) != row["clean_sha256"]:
                    raise ValueError("Canonical APGD clean PNG changed")
                x, clean, loss = apgd.pixel_input(processor, model, row, "cuda")
                runner = optimizer(loss, norm="linf", eps=apgd.BUDGET, mask_out="none", initial_stepsize=1.0)
                adv = runner.perturb(x, iterations=50).detach()
                if not adv.isfinite().all():
                    raise FloatingPointError("Non-finite APGD output")
                adv = (adv.clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
                radius = int(np.abs(adv.astype(np.int16) - clean).max())
                if not 0 < radius <= 16:
                    raise ValueError("Invalid APGD perturbation")
                folder = RUN / "attacks" / digest(row["image_id"])[:18]
                folder.mkdir(parents=True, exist_ok=True)
                image = folder / "adv.png"
                tmp = folder / "adv.tmp.png"
                Image.fromarray(adv).save(tmp)
                tmp.replace(image)
                atomic(folder / "receipt.json", {"status": "ATTACK_FROZEN", "signature": digest([settings, row]),
                    "image_id": row["image_id"], "clean": row["clean"], "adv": str(image), "target_access": False,
                    "steps": 50, "linf_png": radius/255, "seconds": time.monotonic() - began,
                    "png_hashes": {row["clean"]: row["clean_sha256"], str(image): sha(image)}})
                print("FROZEN APGD", row["image_id"], flush=True)


def evaluate():
    from evaluate_craft_crossvlad import evaluate_frozen
    from run_v2_llava30 import quality_packets

    dest = RUN.with_name(RUN.name + "_evaluation")
    config = {"method": "apgd_answer_loss", "scope": "llava30", "steps": 50,
              "variant": "default", "smoke_only": False}
    evaluate_frozen(RUN, dest, MANIFEST, config, __file__)
    quality_packets(OUT, "formal", MANIFEST, prefix="apgd_llava50")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "evaluate"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.phase == "generate":
        generate(args.limit)
    else:
        evaluate()


if __name__ == "__main__":
    main()
