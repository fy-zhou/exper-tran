"""Measure frozen ImageNet representation shifts under equal-size token masks."""
from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np
import torch

from frozen_pixels import OUT, pixels, read
from step_smoke import EXP, RUN, conditions
from summarize import csv_write
from primary_ml_cka.baselines.protocol import atomic, digest, sha
from primary_ml_cka.config.schema import AttackConfig
from primary_ml_cka.domain.identifiers import MODEL_REVISIONS
from primary_ml_cka.models.proxies.registry import load_proxy
from primary_ml_cka.models.taps.pooling import masked_mean_l2

NAME = "CLIP ViT-L/14"


def main():
    sys.path.insert(0, str(EXP / "stage12_joint24h"))
    from common import DATA, REG
    import proxy_study_protocol
    from representation_objectives import class_scores
    from primary_ml_cka.baselines.clip_features import audit_model

    protocol = read(RUN / "protocol.json")
    cohort = read(RUN / "manifests/smoke.json")["images"]
    configs = list(conditions(protocol["settings"], "smoke"))
    directory = DATA / "all_layer_selection/models" / NAME.replace("/", "_")
    banks = directory / "reference_features.npz"
    bank_audit = read(directory / "reference_features.json")
    bank_protocol = read(DATA / "all_layer_selection/protocol_lock.json")
    refs = [sha(DATA / "manifests/class_references" / f"class_references_{i:02d}.jsonl") for i in range(1, 11)]
    spec = REG[NAME]
    if (bank_protocol["model_revisions"][NAME] != spec or bank_audit["sha256"] != sha(banks)
            or bank_audit["identity"] != proxy_study_protocol.fingerprint([spec, bank_protocol["base_sources"], refs])):
        raise ValueError("Reference bank provenance mismatch")
    MODEL_REVISIONS[spec["repo_id"]] = spec["revision"]
    proxy = load_proxy(spec["repo_id"], Path(os.environ["HF_HOME"]), torch.device("cpu"), AttackConfig(generative_precision="bf16"))
    audit = audit_model(proxy.model, spec, "frozen_token_pooling_cpu")
    if audit["devices"] != ["cpu"]:
        raise ValueError("CPU-only diagnostic")
    layers = configs[0]["layers"][NAME]
    with np.load(banks) as data:
        bank = {layer: torch.from_numpy(data[f"z_{layer}"]) for layer in layers}

    records = []
    for row in cohort:
        key = digest(row["image_id"])[:18]
        states = [read(RUN / "attacks" / c["id"] / key / "state.json") for c in configs]
        for state, config in zip(states, configs):
            if (state["target_access"] is not False or state["condition"] != config["id"]
                    or state["image_id"] != row["image_id"] or list(state["png_hashes"]) != [state["clean"], state["adv"]]
                    or any(sha(path) != checksum for path, checksum in state["png_hashes"].items())
                    or np.abs(pixels(state["adv"]) - pixels(state["clean"])).max() > 8):
                raise ValueError("Invalid frozen PNG")
        if states[0]["png_hashes"][states[0]["clean"]] != states[1]["png_hashes"][states[1]["clean"]]:
            raise ValueError("Clean paired image differs")
        paths = [states[0]["clean"], *(state["adv"] for state in states)]
        batch = torch.tensor(np.stack([pixels(path) for path in paths])).permute(0, 3, 1, 2).float() / 255
        with torch.inference_mode():
            activations = proxy.model.vision_model(pixel_values=proxy.image_preprocess(batch),
                                                    output_hidden_states=True, return_dict=True)
            for layer in layers:
                tokens = activations.hidden_states[layer+1][:, 1:].float()
                n = tokens.shape[1]
                count = n // 2
                order = torch.argsort(tokens[0].norm(dim=-1), stable=True)
                rng = torch.Generator().manual_seed(int(digest([42, row["image_id"], layer, "pooling_mask"])[:15], 16))
                masks = {"full": torch.arange(n), "high_clean_norm": order[-count:], "low_clean_norm": order[:count]}
                masks.update({f"random_{i}": torch.randperm(n, generator=rng)[:count] for i in range(8)})
                for name, indices in masks.items():
                    selected = tokens[:, indices]
                    pooled = masked_mean_l2(selected, torch.ones(selected.shape[:2], dtype=torch.bool))
                    scores = class_scores(pooled, bank[layer])[:, [row["source"]-1, row["target"]-1]]
                    for i, config in enumerate(configs, 1):
                        pull = float(scores[i, 1] - scores[0, 1])
                        push = float(scores[0, 0] - scores[i, 0])
                        records.append(dict(image_id=row["image_id"],direction=row["transition"],layer=layer,
                            condition=config["label"],mask=name,retained=len(indices),delta_pull=pull,
                            delta_push=push,delta_margin=pull+push))
        print("MEASURED", row["image_id"], flush=True)

    root = OUT / "token_pooling_diagnostic"
    root.mkdir(exist_ok=True)
    csv_write(root / "rows.csv", records)
    groups = defaultdict(list)
    for record in records:
        mask = "random" if record["mask"].startswith("random_") else record["mask"]
        groups[record["condition"], mask].append(record)
    summary = {f"{c}/{m}": {field: float(np.mean([r[field] for r in rows]))
                           for field in ("delta_push", "delta_pull", "delta_margin")}
               for (c, m), rows in sorted(groups.items())}
    atomic(root / "report.json", {"model_audit": audit, "bank_sha256": sha(banks), "input_protocol_sha256": sha(RUN/"protocol.json"),
        "images":len(cohort), "rows":len(records), "layers":layers, "means":summary,
        "note":"post-encoder pooling intervention, no model attention pruning and no output inference"})


if __name__ == "__main__":
    main()
