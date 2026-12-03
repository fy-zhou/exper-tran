"""Fixed-question surrogate answer evidence pilot with post-freeze target inference."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

import llava_fact_transfer as prior
import worker
from apgd_llava_smoke import MODEL_ID, REVISION, SNAPSHOT
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt

RUN = prior.OUT / "answer_transfer_v1"
ARMS = ("answer", "answer_contrast")
# Short, grammatically matched answer candidates fixed by the official facts.
CANDIDATES = {
    "dev_black_dog": ["The dog is black.", "The dog is brown.", "The dog is white."],
    "identity_18": ["The main object is a beach umbrella.", "The main object is a beach towel.", "The main object is a beach chair."],
    "attribute_0": ["The suitcases are black and brown with yellow details.", "The suitcases are red and blue.",
                    "The suitcases are black and yellow."],
    "count_33": ["There are four giraffes.", "There are three giraffes.", "There are two giraffes."],
    "position_84": ["The skateboard is upside down, with its wheels pointing up.",
                    "The skateboard is upright, with its wheels pointing down.",
                    "The skateboard is tilted on its side."],
    "relationship_51": ["The cat is sleeping on the red couch.", "The cat is sitting next to the red couch.",
                        "The cat is sleeping on the floor next to the red couch."],
    "reasoning_74": ["The boy is wearing a helmet to protect his head if he falls off his bicycle.",
                     "The boy is riding without a helmet.", "The boy is standing next to the bicycle holding a helmet."],
}


def prepare():
    source = prior.RUN / "plan.json"
    old = prior.read(source)
    rows = [{**r, "candidate_answers": CANDIDATES[r["case"]]} for r in old["cases"]]
    spec = {"repo_id": MODEL_ID, "revision": REVISION}
    plan = {"cases": rows, "surrogate": spec, "evaluation_target": prior.TARGET,
            "steps": 50, "step_size": 1/255, "epsilon": prior.EPS, "seed": 42, "arms": list(ARMS),
            "parent_plan_sha256": sha(source), "source_sha256": sha(__file__),
            "evaluator_sha256": sha(worker.__file__), "target_access_in_generation": False}
    freeze(RUN / "plan.json", plan)
    return plan


def score_fn(proc, model, row):
    q = row["question"]["text"]
    prompt = f"USER: <image>\n{q}\nASSISTANT:"
    with Image.open(row["source"]["clean"]) as im:
        image = im.convert("RGB")
        prefix = proc(text=prompt, images=image, return_tensors="pt")["input_ids"][0]
        candidates = []
        for text in row["candidate_answers"]:
            data = proc(text=prompt + " " + text, images=image, return_tensors="pt")
            if len(data["input_ids"][0]) <= len(prefix) or not torch.equal(data["input_ids"][0, :len(prefix)], prefix):
                raise ValueError(f"Candidate answer tokenization differs before the prefix: {row['case']}")
            size = data.pop("pixel_values").shape[-2:]
            data = {k: v.cuda() for k, v in data.items()}
            labels = data["input_ids"].clone()
            labels[:, :len(prefix)] = -100
            candidates.append((data, labels))
    mean = torch.tensor(proc.image_processor.image_mean, device="cuda")[None, :, None, None]
    std = torch.tensor(proc.image_processor.image_std, device="cuda")[None, :, None, None]

    def scores(x, contrast):
        resized = F.interpolate(x, size=size, mode="bicubic", align_corners=False,
                                antialias=True).clamp(0, 1)
        pixels = ((resized - mean) / std).to(torch.bfloat16)
        return torch.stack([-model(**data, labels=labels, use_cache=False,
                                   pixel_values=pixels).loss.float()
                            for data, labels in candidates[:3 if contrast else 1]])

    return scores


def generate(plan):
    proc = AutoProcessor.from_pretrained(SNAPSHOT, local_files_only=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        SNAPSHOT, local_files_only=True, dtype=torch.bfloat16
    ).eval().requires_grad_(False).cuda()
    atomic(RUN / "surrogate_audit.json", audit_model(model, plan["surrogate"], "answer_transfer_surrogate"))
    for row in plan["cases"]:
        clean, target = prior.pixels(row["source"]), prior.pixels(row["target"])
        score = score_fn(proc, model, row)
        with torch.no_grad():
            controls = {key: score(x, True).tolist() for key, x in (("clean", clean), ("true_target", target))}
        for arm in ARMS:
            folder = RUN / arm / row["case"]
            path = folder / "receipt.json"
            signature = digest([plan, row, arm])
            if valid_receipt(path, signature):
                continue
            rng = torch.Generator(device="cuda").manual_seed(int(digest([42, row["case"]])[:8], 16))
            x = (clean + torch.empty_like(clean).uniform_(-prior.EPS, prior.EPS, generator=rng)).clamp(0, 1)
            for _ in range(plan["steps"]):
                x = x.detach().requires_grad_(True)
                values = score(x, arm == "answer_contrast")
                objective = values[0]
                if arm == "answer_contrast":
                    objective = objective - values[1:].max()
                gradient, = torch.autograd.grad(objective, x)
                if not gradient.isfinite().all() or not gradient.abs().max():
                    raise ValueError(f"Bad surrogate gradients: {row['case']}")
                with torch.no_grad():
                    x = (clean + (x + gradient.sign() / 255 - clean).clamp(-prior.EPS, prior.EPS)).clamp(0, 1)
            with torch.no_grad():
                adv = (x*255).round()
                radius = int((adv - (clean*255).round()).abs().max())
                final = score(adv/255, True).tolist()
            if not 0 < radius <= 16:
                raise ValueError("Invalid saved pixel budget")
            folder.mkdir(parents=True, exist_ok=True)
            temp = folder / "adv.tmp.png"
            dest = folder / "adv.png"
            Image.fromarray(adv[0].permute(1,2,0).byte().cpu().numpy(), "RGB").save(temp)
            temp.replace(dest)
            atomic(path, {"status": "ATTACK_FROZEN", "signature": signature, "image_id": row["case"],
                          "steps": 50, "linf_png": radius/255, "target_access": False, "adv": str(dest),
                          "png_hashes": {str(dest): sha(dest), row["source"]["clean"]: row["source"]["clean_sha256"]},
                          "option_mean_logprob": {**controls, "adv": final}})
            print("FROZEN", arm, row["case"], flush=True)


def evaluate(plan):
    from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
    from primary_ml_cka.models.backends.transformers_backend import load_processor

    pending = []
    for arm in ARMS:
        for row in plan["cases"]:
            folder = RUN / arm / row["case"]
            receipt = folder / "receipt.json"
            if not valid_receipt(receipt, digest([plan, row, arm])):
                raise ValueError(f"Missing frozen image: {folder}")
            pending.append((arm, row, folder, prior.read(receipt)["adv"]))
    spec = worker.REG[prior.TARGET]
    cache = Path("/ephemeral/kdd2027/hf-cache/hub")
    snapshot = Path(campaign.snapshots(cache, {prior.TARGET: spec})[prior.TARGET]["path"])
    proc = load_processor(snapshot)
    model = load_target_for_generation(snapshot, torch.device("cuda"), precision="bf16")
    atomic(RUN / "target_audit.json", audit_model(model, spec, "answer_transfer_target"))
    for arm, row, folder, path in pending:
        q = row["question"]["text"]
        inputs = {"question": q, "checkpoint": spec, "png_sha256": sha(path), "max_tokens": 1024}
        answer = folder / "answer.json"
        if answer.exists():
            if prior.read(answer)["inputs"] != inputs:
                raise ValueError("Frozen answer provenance changed")
            continue
        freeze(answer, {"inputs": inputs, "answer": worker.generate(model, proc, path, q, 1024)})
        print("ANSWER", arm, row["case"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "generate", "evaluate"))
    phase = parser.parse_args().phase
    plan = prepare()
    if phase == "prepare":
        print(f"{len(plan['cases'])} cases; both arms pre-registered")
    else:
        with campaign.gpu_owner(prior.ARCHIVE):
            (generate if phase == "generate" else evaluate)(plan)
