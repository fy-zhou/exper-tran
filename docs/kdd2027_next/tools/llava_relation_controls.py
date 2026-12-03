"""Evaluate the registered same-image spatial counterfactuals on Gemma."""
from pathlib import Path
import re

import torch

import worker
from llava_matched_pairs import ARCHIVE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import freeze, sha
from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
from primary_ml_cka.models.backends.transformers_backend import load_processor

TARGET = "Gemma 4 31B-it"


def prepare():
    plan_path = OUT / "matched_relations_v1.json"
    receipt_path = OUT / "matched_relation_images_v1.json"
    receipt = read(receipt_path)
    if receipt["plan_sha256"] != sha(plan_path):
        raise ValueError("Spatial image provenance differs from cohort")
    images = {row["image_id"]: row for row in receipt["images"]}
    rows = [row for row in read(plan_path)["pairs"] if row["split"] == "development"]
    if len(rows) != 4:
        raise ValueError("Expected four development anchors")
    conditions = []
    for row in rows:
        img = images[row["image_id"]]
        for role, field in (("source", "clean"), ("target", "target")):
            path, checksum = img[field], img[f"{field}_sha256"]
            if sha(path) != checksum:
                raise ValueError(f"Frozen spatial image changed: {row['image_id']}/{role}")
            conditions.append({"image_id": row["image_id"], "role": role, "png": path, "sha256": checksum,
                               "question": row["question"], "expected": row[f"{role}_fact"]})
    return {"plan_sha256": sha(plan_path), "receipts_sha256": sha(receipt_path), "driver_sha256": sha(__file__),
            "target": worker.REG[TARGET], "generation_max_tokens": 64, "conditions": conditions}


def main():
    dest = OUT / "spatial_development_controls_v1"
    plan = prepare()
    freeze(dest / "plan.json", plan)
    pending = []
    for row in plan["conditions"]:
        result = dest / f'{row["image_id"]}_{row["role"]}.json'
        if result.exists():
            if read(result)["inputs"] != row:
                raise ValueError("Frozen spatial answer provenance changed")
        else:
            pending.append((row, result))
    if not pending:
        return
    spec = plan["target"]
    cache = Path("/ephemeral/kdd2027/hf-cache/hub")
    snapshot = Path(campaign.snapshots(cache, {TARGET: spec})[TARGET]["path"])
    with campaign.gpu_owner(ARCHIVE):
        processor = load_processor(snapshot)
        model = load_target_for_generation(snapshot, torch.device("cuda"), precision="bf16")
        if not (dest / "audit.json").exists():
            freeze(dest / "audit.json", audit_model(model, spec, "spatial_qa_control"))
        for row, result in pending:
            answer = worker.generate(model, processor, row["png"], row["question"], plan["generation_max_tokens"])
            sentence = answer["text"].lower()
            labels = set(re.findall(r"\b(left|right)\b", sentence))
            ambiguous = re.search(r"\b(not|no|neither|unclear|cannot|unsure)\b", sentence)
            parsed = next(iter(labels)) if len(labels) == 1 and not ambiguous and not answer["possibly_truncated"] else None
            freeze(result, {"inputs": row, "answer": answer, "parsed": parsed})
            print(row["image_id"], row["role"], row["expected"], parsed, flush=True)


if __name__ == "__main__":
    main()
