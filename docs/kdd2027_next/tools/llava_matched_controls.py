"""Check factual controls on development pairs while keeping held-out pairs sealed."""
from pathlib import Path
import torch

import worker
from llava_matched_pairs import ARCHIVE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha
from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
from primary_ml_cka.models.backends.transformers_backend import load_processor

TARGET = "Gemma 4 31B-it"


def main():
    manifest = OUT / "matched_pairs_v1.json"
    receipts = read(OUT / "matched_images_v1.json")
    if receipts["plan_sha256"] != sha(manifest):
        raise ValueError("Image manifest does not belong to this cohort")
    images = {r["image_id"]:r for r in receipts["images"]}
    dev = [row for row in read(manifest)["pairs"] if row["split"] == "development"]
    if len(dev) != 6:
        raise ValueError("Expected six preregistered development pairs")
    spec = worker.REG[TARGET]
    dest = OUT / "matched_development_controls_v1"
    freeze(dest / "lock.json", {"target":spec,"manifest_sha256":sha(manifest),"max_new_tokens":128,
                               "split":"development","worker_sha256":sha(worker.__file__)})
    pending = [(row, role) for row in dev for role in ("source","target")
               if not (dest/(digest([row["case"],role])[:18]+".json")).exists()]
    if not pending:
        return
    cache = Path("/ephemeral/kdd2027/hf-cache/hub")
    path = Path(campaign.snapshots(cache, {TARGET:spec})[TARGET]["path"])
    with campaign.gpu_owner(ARCHIVE):
        processor = load_processor(path)
        model = load_target_for_generation(path, torch.device("cuda"), precision="bf16")
        atomic(dest / "target_audit.json", audit_model(model,spec,"development_control"))
        for row, role in pending:
            image = images[row[role]["image_id"]]
            if sha(image["clean"]) != image["clean_sha256"]:
                raise ValueError("Changed development input")
            reply = worker.generate(model,processor,image["clean"],row["question"],128)
            filename = dest/(digest([row["case"],role])[:18]+".json")
            freeze(filename, {"case":row["case"],"role":role,"image_sha256":image["clean_sha256"],
                              "question":row["question"],"fact":row[role]["fact"],"answer":reply})
            print(row["case"],role,flush=True)


if __name__ == "__main__":
    main()
