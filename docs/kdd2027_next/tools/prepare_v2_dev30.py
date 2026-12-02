"""Freeze a balanced ImageNet development cohort and source-only reference retrieval."""
import argparse
import json
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image
import torch

from task_protocol import canonical
from primary_ml_cka.baselines.clip_features import ClipFeatures
from primary_ml_cka.baselines.protocol import freeze, sha

ROOT = Path("/home/ubuntu/exper-tran")
OUT = ROOT / "outputs"
ARCHIVE = OUT / "kdd2027_baseline_reproduction"
V7 = OUT / "a100_precommercial_v7_targeted50"
V8 = OUT / "a100_precommercial_v8_joint_selection24h"
CACHE = Path("/ephemeral/kdd2027/hf-cache/hub")
STEM = re.compile(r"n\d{8}_\d+")


def stems(paths):
    excluded = set()
    for directory in paths:
        for path in directory.rglob("*"):
            excluded.update(STEM.findall(path.name))
            if path.is_file() and path.suffix in {".json", ".jsonl", ".csv"} and path.stat().st_size < 8_000_000:
                excluded.update(STEM.findall(path.read_text(errors="replace")))
    return excluded


def references(model, primary):
    candidates = sorted(primary.parent.glob("*.png"))
    if len(candidates) != 48 or primary not in candidates:
        raise ValueError(f"Invalid frozen reference bank: {primary.parent}")
    tensors = []
    for path in candidates:
        with Image.open(path) as image:
            tensors.append(torch.from_numpy(np.asarray(image.convert("RGB")).copy()).permute(2, 0, 1))
    with torch.inference_mode():
        feats = torch.cat([model(batch.float()) for batch in torch.stack(tensors).split(8)])
    index = candidates.index(primary)
    ordered = (feats @ feats[index]).argsort(descending=True).tolist()
    refs = [primary] + [candidates[i] for i in ordered if i != index][:2]
    return [{"path": str(path), "sha256": sha(path)} for path in refs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    destination = args.output / "m_attack_v2_dev30_packet.json"
    if destination.is_file():
        print(f"Reusing immutable {destination}")
        return
    torch.set_num_threads(4)
    manifests = [ARCHIVE / "manifests", ARCHIVE / "extension/manifests",
                 V7 / "manifests", V7 / "canonical_images",
                 V8 / "manifests", V8 / "conditions", V8 / "canonical_images",
                 V8 / "paper_closeout"]
    excluded = stems(manifests)
    final = json.loads((ARCHIVE / "extension/manifests/imagenet.json").read_text())["images"]
    transitions = {row["transition"]: row for row in final}
    final_hashes = {row["clean_sha256"] for row in final}
    rng = random.Random(42)
    model = ClipFeatures("B32", CACHE, device="cpu")
    rows = []
    for direction, template in sorted(transitions.items()):
        directory = ROOT / "data/imagenet_diverse10_minimal/train" / template["synset"]
        candidates = sorted(path for path in directory.glob("*.JPEG") if path.stem not in excluded)
        if len(candidates) < 6:
            raise ValueError(f"Fewer than 6 available images after archive exclusion for {direction}")
        refs = references(model, Path(template["target_reference"]))
        for path in rng.sample(candidates, 6):
            image_id = f"train/{path.parent.name}/{path.name}"
            image = canonical(path, args.output / "m_attack_v2_dev30_clean" / f"{path.stem}.png")
            if image["sha256"] in final_hashes:
                raise ValueError(f"Image content overlaps the final cohort: {image_id}")
            rows.append({
                "image_id": image_id, "transition": direction, "source": template["source"],
                "target": template["target"], "clean": image["path"], "clean_sha256": image["sha256"],
                "source_jpeg_sha256": image["original_sha256"],
                "target_references": refs, "queries": [{"id": image_id, "kind": "classification"}],
                "retrieval_provenance": {"method": "CLIP-B32_projected_cosine",
                                         "revision": model.spec["revision"],
                                         "pool": "existing_disjoint_target_class_48_bank",
                                         "task_adaptation": "class_bank_retrieval_instead_of_external_COCO",
                                         "no_target_feedback": True},
            })
    freeze(destination, {"split": "imagenet_dev30", "images": rows, "sampling_seed": 42,
                         "excluded_source_paths": [str(path) for path in manifests],
                         "retrieval_audit": model.audit})
    print(f"Frozen {len(rows)} development images in {destination}")


if __name__ == "__main__":
    main()
