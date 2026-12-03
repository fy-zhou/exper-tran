"""Score Gemma spatial answer alternatives on the four post-freeze development pairs."""
from pathlib import Path

import torch

from llava_matched_target_probe import TARGET, option_scores
from llava_matched_pairs import ARCHIVE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import digest, freeze, sha, valid_receipt
from primary_ml_cka.models.backends.transformers_backend import load_processor
from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation

RUN = OUT / "spatial_answer_transfer_v1"


def main():
    plan_path = RUN / "plan.json"
    plan = read(plan_path)
    spec = read(RUN / "target_audit.json")["model"]
    if plan["split"] != "development" or len(plan["cases"]) != 4:
        raise ValueError("Expected four frozen development anchors")
    dest = RUN / "target_option_probe"
    freeze(dest / "lock.json", {"plan_sha256": sha(plan_path), "script_sha256": sha(__file__),
                               "target": spec})
    pending = []
    for row in plan["cases"]:
        case = row["case"]
        images = {role: (row[role]["clean"], row[role]["clean_sha256"]) for role in ("source", "target")}
        for arm in plan["arms"]:
            path = RUN / arm / case / "receipt.json"
            if not valid_receipt(path, digest([plan, row, arm])):
                raise ValueError(f"Unfrozen spatial image for {case}/{arm}")
            receipt = read(path)
            images[arm] = receipt["adv"], receipt["png_hashes"][receipt["adv"]]
        for role, (image, expected_hash) in images.items():
            if sha(image) != expected_hash:
                raise ValueError(f"Input changed for {case}/{role}")
            result = dest / case / f"{role}.json"
            key = {"case": case, "role": role, "image_sha256": expected_hash, "question": row["question"]["text"],
                   "candidate_answers": row["candidate_answers"]}
            if result.exists():
                if read(result)["inputs"] != key:
                    raise ValueError(f"Conflicting result for {case}/{role}")
            else:
                pending.append((result, key, image))
    if not pending:
        return
    cache = Path("/ephemeral/kdd2027/hf-cache/hub")
    snapshot = Path(campaign.snapshots(cache, {TARGET: spec})[TARGET]["path"])
    with campaign.gpu_owner(ARCHIVE):
        proc = load_processor(snapshot)
        model = load_target_for_generation(snapshot, torch.device("cuda"), precision="bf16")
        if not (dest / "audit.json").exists():
            freeze(dest / "audit.json", audit_model(model, spec, "frozen_spatial_target_probe"))
        for result, key, image in pending:
            values = option_scores(model, proc, image, key["question"], key["candidate_answers"])
            margin = values[0] - max(values[1:])
            freeze(result, {"inputs": key, "mean_logprobs": values, "margin": margin})
            print(key["case"], key["role"], margin, flush=True)


if __name__ == "__main__":
    main()
