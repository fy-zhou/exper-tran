"""Measure fixed Gemma answer margins after all matched development PNGs freeze."""
import argparse
from pathlib import Path

import torch
from PIL import Image

import worker
from llava_matched_pairs import ARCHIVE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt
from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
from primary_ml_cka.models.backends.transformers_backend import load_processor
from primary_ml_cka.prompts.chat_templates import classification_messages, render_chat_template

TARGET = "Gemma 4 31B-it"


@torch.inference_mode()
def option_scores(model, proc, image_path, question, candidates):
    prompt = render_chat_template(proc, classification_messages(question).prompt_only, add_generation_prompt=True)
    with Image.open(image_path) as source:
        images = [[source.convert("RGB")]]
    prefix = proc(text=[prompt], images=images, return_tensors="pt")["input_ids"]
    scores = []
    for answer in candidates:
        inputs = proc(text=[prompt + answer], images=images, return_tensors="pt")
        tokens = inputs["input_ids"]
        suffix = tokens[:, prefix.shape[1]:]
        if not suffix.numel() or not torch.equal(tokens[:, :prefix.shape[1]], prefix):
            raise ValueError("Candidate changed the Gemma prompt token boundary")
        inputs = {key: value.cuda() for key, value in inputs.items()}
        logits = model(**inputs, use_cache=False, logits_to_keep=suffix.shape[1] + 1).logits[:, :-1].float()
        logprob = logits.log_softmax(dim=-1).gather(-1, suffix.cuda().unsqueeze(-1))
        scores.append(float(logprob.mean()))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("matched_answer_transfer_v1", "matched_consensus_v1"))
    args = parser.parse_args()
    run = OUT / args.run
    output = run / "target_option_probe"
    plan_path = run / "plan.json"
    plan = read(plan_path)
    if plan["split"] != "development" or len(plan["cases"]) != 6:
        raise ValueError("Expected six matched development cases")
    spec = worker.REG[TARGET]
    freeze(output / "lock.json", {"plan_sha256": sha(plan_path), "driver_sha256": sha(__file__), "target": spec})
    todo = []
    for row in plan["cases"]:
        case = row["case"]
        paths = {r: (row[r]["clean"], row[r]["clean_sha256"]) for r in ("source", "target")}
        for arm in plan["arms"]:
            receipt_path = run / arm / case / "receipt.json"
            if not valid_receipt(receipt_path, digest([plan, row, arm])):
                raise ValueError(f"Missing frozen {arm} PNG for {case}")
            receipt = read(receipt_path)
            paths[arm] = receipt["adv"], receipt["png_hashes"][receipt["adv"]]
        for role, (path, expected_hash) in paths.items():
            if sha(path) != expected_hash:
                raise ValueError(f"Input hash changed for {case}/{role}")
            signature = digest([spec, row["question"], row["candidate_answers"], expected_hash])
            result = output / case / f"{role}.json"
            if result.exists():
                if read(result)["signature"] != signature:
                    raise ValueError(f"Probe result changed for {case}/{role}")
            else:
                todo.append((row, role, path, expected_hash, result, signature))
    if not todo:
        return
    cache = Path("/ephemeral/kdd2027/hf-cache/hub")
    snapshot = Path(campaign.snapshots(cache, {TARGET: spec})[TARGET]["path"])
    with campaign.gpu_owner(ARCHIVE):
        proc = load_processor(snapshot)
        model = load_target_for_generation(snapshot, torch.device("cuda"), precision="bf16")
        atomic(output / "target_audit.json", audit_model(model, spec, "frozen_target_probe"))
        for row, role, image, image_sha, result, signature in todo:
            scores = option_scores(model, proc, image, row["question"]["text"], row["candidate_answers"])
            freeze(result, {"signature": signature, "case": row["case"], "role": role,
                            "image_sha256": image_sha, "candidate_answers": row["candidate_answers"],
                            "mean_logprobs": scores, "margin": scores[0] - max(scores[1:])})
            print(row["case"], role, scores, flush=True)


if __name__ == "__main__":
    main()
