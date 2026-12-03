"""Matched CLIP surrogate pilot on preregistered target-anchored evidence cases."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import worker
from llava_frozen_geometry import ARCHIVE, BASE, OUT, frozen, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt

RUN = OUT / "fact_transfer_v1"
ARMS = ("image_only", "image_and_fact")
EPS = 16 / 255
TARGET = "Gemma 4 31B-it"
FACTS = {
    "identity_18": ("a photo of a beach umbrella", ("a photo of a beach towel", "a photo of a beach chair"), "umbrella"),
    "attribute_0": ("a black suitcase next to a brown suitcase with yellow details",
                    ("a red suitcase next to a blue suitcase", "a black suitcase next to a yellow suitcase"), None),
    "count_33": ("exactly four giraffes", ("exactly three giraffes", "exactly two giraffes"), None),
    "position_84": ("an upside-down skateboard on the ground with its wheels pointing upward",
                    ("an upright skateboard on the ground", "a skateboard with its wheels pointing down"), None),
    "relationship_51": ("a cat curled up asleep on a red couch",
                        ("a cat sitting next to a red couch", "a cat sleeping on a floor beside a red couch"), None),
    "reasoning_74": ("a child wearing a protective helmet while riding a bicycle",
                     ("a child riding a bicycle without a helmet", "a child standing beside a bicycle holding a helmet"), None),
}


def register(evaluate_only=False):
    packet = OUT / "evidence_controls_manifest.json"
    lock, old, regions, _ = frozen()
    dog, = [r for r in old if r["image_id"].endswith("/9")]
    crop, = regions[dog["image_id"]]["boxes"]
    rows = [{
        "case": "dev_black_dog", "question": dog["queries"][0],
        "source": {"clean": dog["clean"], "clean_sha256": dog["clean_sha256"]},
        "target": {"clean": dog["target_reference"], "clean_sha256": dog["target_reference_sha256"]},
        "box": crop["bbox"], "fact": "a photo of a black dog",
        "alternatives": ["a photo of a brown dog", "a photo of a white dog"],
    }]
    contexts = read(BASE / "llava_context_v2.json")["images"]
    for row in read(packet)["cases"]:
        fact, alternatives, category = FACTS[row["case"]]
        boxes = [p["bbox"] for p in contexts[row["target"]["image_id"].split("/")[-1]]["instances"]
                 if p["category"] == category]
        box = max(boxes, key=lambda b: (b[2]-b[0]) * (b[3]-b[1])) if boxes else [0, 0, 1, 1]
        rows.append({**row, "box": box, "fact": fact, "alternatives": alternatives})
    spec = lock["models"]["CLIP ViT-L/14"]
    plan = {"cases": rows, "arms": ARMS, "surrogate": spec, "evaluation_target": TARGET,
            "steps": 50, "epsilon": EPS, "step_size": 1/255, "seed": 42, "fact_weight": 1,
            "control_packet_sha256": sha(packet), "source_sha256": sha(__file__),
            "evaluator_sha256": sha(worker.__file__), "target_predict_used_for_generation": False}
    path = RUN / "plan.json"
    if evaluate_only and path.exists():
        # The previous run completed generation before the evaluator path fix.
        previous = read(path)
        if previous["source_sha256"] == "6af14f35a959464b5d803c8755ff80b260cd32c14916515e0d1f3452fe3925ed":
            plan["source_sha256"] = previous["source_sha256"]
    freeze(path, json.loads(json.dumps(plan)))
    return read(RUN / "plan.json")


def pixels(record):
    path = record["clean"]
    if sha(path) != record["clean_sha256"]:
        raise ValueError(f"Changed image: {path}")
    with Image.open(path) as im:
        data = np.asarray(im.convert("RGB")).copy()
    if data.shape != (224, 224, 3):
        raise ValueError("Expected frozen 224px image")
    return torch.tensor(data, dtype=torch.float32, device="cuda").permute(2, 0, 1)[None] / 255


def generate(plan):
    from transformers import CLIPModel, CLIPProcessor

    spec = plan["surrogate"]
    opts = {"revision": spec["revision"], "cache_dir": "/ephemeral/kdd2027-next/hf-cache", "local_files_only": True}
    proc = CLIPProcessor.from_pretrained(spec["repo_id"], **opts)
    clip = CLIPModel.from_pretrained(spec["repo_id"], dtype=torch.bfloat16, **opts).eval().requires_grad_(False).cuda()
    atomic(RUN / "surrogate_audit.json", audit_model(clip, spec, "fact_transfer_surrogate"))
    mean = torch.tensor(proc.image_processor.image_mean, device="cuda")[None, :, None, None]
    std = torch.tensor(proc.image_processor.image_std, device="cuda")[None, :, None, None]

    def embeddings(x, box):
        x0, y0, x1, y1 = (round(x * 224) for x in box)
        cropped = F.interpolate(x[:, :, y0:y1, x0:x1], size=(224, 224), mode="bicubic",
                                align_corners=False, antialias=True).clamp(0, 1)
        values = torch.cat((x, cropped), 0)
        z = clip.vision_model(((values - mean) / std).to(torch.bfloat16)).pooler_output
        return F.normalize(clip.visual_projection(z).float(), dim=-1)

    for row in plan["cases"]:
        clean, target = pixels(row["source"]), pixels(row["target"])
        with torch.no_grad():
            target_z = embeddings(target, row["box"])
            text = proc(text=[row["fact"], *row["alternatives"]], return_tensors="pt", padding=True)
            out = clip.text_model(**{k: v.cuda() for k, v in text.items()})
            text_z = F.normalize(clip.text_projection(out.pooler_output).float(), dim=-1)
            def margin(z):
                sim = z[1] @ text_z.T
                return sim[0] - sim[1:].max()
            control_margins = {name: float(margin(embeddings(img, row["box"])))
                               for name, img in (("clean", clean), ("true_target", target))}
        for arm in ARMS:
            folder = RUN / arm / row["case"]
            receipt = folder / "receipt.json"
            signature = digest([plan, row, arm])
            if valid_receipt(receipt, signature):
                continue
            rng = torch.Generator(device="cuda").manual_seed(int(digest([42, row["case"]])[:8], 16))
            x = (clean + torch.empty_like(clean).uniform_(-EPS, EPS, generator=rng)).clamp(0, 1)
            for _ in range(plan["steps"]):
                x = x.detach().requires_grad_(True)
                z = embeddings(x, row["box"])
                value = (z * target_z).sum(-1).mean()
                if arm == "image_and_fact":
                    value = value + plan["fact_weight"] * margin(z)
                gradient, = torch.autograd.grad(value, x)
                if not gradient.isfinite().all() or not gradient.abs().max():
                    raise ValueError(f"Invalid surrogate gradient: {arm}/{row['case']}")
                with torch.no_grad():
                    x = (clean + (x + gradient.sign() / 255 - clean).clamp(-EPS, EPS)).clamp(0, 1)
            with torch.no_grad():
                adv = (x * 255).round()
                radius = int((adv - (clean * 255).round()).abs().max())
                if not 0 < radius <= 16:
                    raise ValueError("Invalid saved pixel budget")
                z = embeddings(adv / 255, row["box"])
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / "adv.tmp.png"
            png = folder / "adv.png"
            Image.fromarray(adv[0].permute(1, 2, 0).byte().cpu().numpy(), "RGB").save(tmp)
            tmp.replace(png)
            atomic(receipt, {"status": "ATTACK_FROZEN", "signature": signature,
                             "image_id": row["case"], "steps": plan["steps"], "linf_png": radius / 255,
                             "target_access": False, "adv": str(png), "png_hashes": {str(png): sha(png),
                             row["source"]["clean"]: row["source"]["clean_sha256"]},
                             "fact_margin": {**control_margins, "adv": float(margin(z))},
                             "image_similarity": (z * target_z).sum(-1).tolist()})
            print(f"FROZEN {arm} {row['case']}", flush=True)


def evaluate(plan):
    from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
    from primary_ml_cka.models.backends.transformers_backend import load_processor

    paths = {}
    for arm in ARMS:
        for row in plan["cases"]:
            receipt = RUN / arm / row["case"] / "receipt.json"
            if not valid_receipt(receipt, digest([plan, row, arm])):
                raise ValueError(f"Evaluation requires all variants frozen: {receipt}")
            paths[arm, row["case"]] = read(receipt)["adv"]
    target = worker.REG[TARGET]
    cache = Path("/ephemeral/kdd2027/hf-cache/hub")
    snapshot = campaign.snapshots(cache, {TARGET: target})[TARGET]
    if snapshot["status"] != "AVAILABLE":
        raise ValueError(f"Pinned evaluation target unavailable: {snapshot}")
    path = Path(snapshot["path"])
    processor = load_processor(path)
    model = load_target_for_generation(path, torch.device("cuda"), precision="bf16")
    atomic(RUN / "target_audit.json", audit_model(model, target, "frozen_fact_evaluation"))
    for arm in ARMS:
        for row in plan["cases"]:
            png = paths[arm, row["case"]]
            q = row["question"]["text"]
            filename = RUN / arm / row["case"] / "answer.json"
            inputs = {"question": q, "checkpoint": target, "png_sha256": sha(png), "max_tokens": 1024}
            if filename.exists():
                if read(filename)["inputs"] != inputs:
                    raise ValueError("Previous answer has different provenance")
                continue
            answer = worker.generate(model, processor, png, q, 1024)
            freeze(filename, {"inputs": inputs, "answer": answer})
            print(f"ANSWER {arm} {row['case']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "generate", "evaluate"))
    args = p.parse_args()
    plan = register(evaluate_only=args.phase == "evaluate")
    if args.phase == "prepare":
        print(f"Registered {len(plan['cases'])} cases and {len(ARMS)} matched arms")
    else:
        with campaign.gpu_owner(ARCHIVE):
            (generate if args.phase == "generate" else evaluate)(plan)
