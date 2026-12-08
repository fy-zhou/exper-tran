"""Run matched legal CLIP pooling ablations through the existing 8/255 smoke runner."""
import argparse
import os
import sys

from frozen_pixels import OUT, read
import step_smoke as smoke
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha

ROOT = OUT / "token_smoke_8_v1"
CLIP = "CLIP ViT-L/14"
ARMS = ("low_clean_norm", "random")


def attack(config, images):
    import torch
    import worker
    from common import seed
    from primary_ml_cka.models.taps.pooling import masked_mean_l2

    original_load, original_tensor = worker.load_models, worker.tensor
    active = {}

    def load_models(condition):
        models = original_load(condition)
        active["clip"], = [model for model in models if model.name == CLIP]
        active["features"] = active["clip"].features
        return models

    def set_clean_masks(row):
        clean = original_tensor(row)
        clip = active["clip"]
        features = active["features"]
        if not clip._v8resident:
            clip.to("cuda")
        with torch.no_grad():
            masks = {}
            for layer, (_, tokens, valid) in features(clean).items():
                available = torch.where(valid[0])[0]
                n = len(available)
                if n != 256:
                    raise RuntimeError("Unexpected valid CLIP token count")
                if config["label"] == "low_clean_norm":
                    order = torch.argsort(tokens[0, available].float().norm(dim=-1), stable=True)
                else:
                    rng = torch.Generator().manual_seed(seed(row["image_id"], f"clip_random_half_{layer}"))
                    order = torch.randperm(n, generator=rng).to(available.device)
                masks[layer] = available[order[:n//2]].clone()
        if not clip._v8resident:
            clip.to("cpu")

        def reduced_features(image):
            result = {}
            for layer, (_, tokens, valid) in features(image).items():
                selected = tokens[:, masks[layer]]
                mask = valid[:, masks[layer]]
                result[layer] = (masked_mean_l2(selected, mask), selected, mask)
            return result

        clip.features = reduced_features
        return clean

    worker.load_models, worker.tensor = load_models, set_clean_masks
    try:
        smoke.attack([config], images)
    finally:
        worker.load_models, worker.tensor = original_load, original_tensor


def summarize(control_root, control, configs, images):
    from common import valid_receipt

    arms = [("full", control_root, control), *((c["label"], ROOT, c) for c in configs)]
    observed = {}
    for name, root, config in arms:
        location = root / "validation" / config["id"]
        by_id = {}
        for row in images:
            key = digest(row["image_id"])[:18]
            path = location / f"{key}.json"
            r = read(path)
            receipt = root / "attacks" / config["id"] / key / "state.json"
            if (r["inputs"]["image_id"] != row["image_id"] or r["inputs"]["target"] != row["target"]
                    or r["inputs"]["receipt_sha256"] != sha(receipt) or not valid_receipt(receipt, config)
                    or r["hit"] != (r["label"] == row["target"])):
                raise ValueError(f"Outcome does not match frozen case {path}")
            by_id[row["image_id"]] = bool(r["hit"])
        observed[name] = by_id

    summaries = {}
    for left, right in (("full","random"), ("full","low_clean_norm"), ("random","low_clean_norm")):
        first, second = observed[left], observed[right]
        gain = sum(second[i] and not first[i] for i in first)
        loss = sum(first[i] and not second[i] for i in first)
        from math import comb
        p_value = min(1.0, 2 * sum(comb(gain+loss,i) for i in range(min(gain,loss)+1)) / 2**(gain+loss))
        summaries[f"{left}_vs_{right}"] = {"N":len(first),"hits_first":sum(first.values()),"hits_second":sum(second.values()),
                                              "unique_gains":gain,"unique_losses":loss,"exploratory_p":p_value}
    atomic(ROOT/"summary.json", {"conditions":configs,"comparisons":summaries, "image_hits":observed})
    print(summaries,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare","attack","evaluate","report"))
    args = parser.parse_args()
    control_root = smoke.RUN
    smoke.RUN = ROOT
    os.environ["V8_OUTPUT_ROOT"] = str(ROOT)
    sys.path.insert(0,str(smoke.EXP/"stage12_joint24h"))
    original = smoke.prepare()
    images = read(ROOT/"manifests/smoke.json")["images"]
    old_cohort = control_root/"manifests/smoke.json"
    if read(old_cohort)["images"] != images:
        raise ValueError("Full-token control development images differ")
    control = next(smoke.conditions(original,"smoke"))
    protocol = {"source_sha256":sha(__file__),"existing_control":control,"existing_cohort_sha256":sha(old_cohort),
                "scope":"Only CLIP pooling changes. Other proxies and all class reference means are unchanged.",
                "mask":"Fixed raw-clean-grid positions reused through input diversity on the same output canvas. CLS excluded.",
                "token_count":"128/256 per CLIP layer in each masked arm","arms":ARMS}
    # Freeze a JSON-native structure so repeated prepares compare exactly.
    protocol["arms"] = list(ARMS)
    freeze(ROOT/"token_protocol.json",protocol)
    configs = []
    for arm in ARMS:
        condition = dict(control, label=arm, token_selection=arm, token_protocol_sha256=sha(ROOT/"token_protocol.json"))
        condition["id"] = f"token8_{arm}_" + digest(condition)[:12]
        configs.append(condition)
    if args.phase == "attack":
        for c in configs:
            attack(c, images)
    elif args.phase == "evaluate":
        smoke.evaluate(configs,images)
    elif args.phase == "report":
        summarize(control_root,control,configs,images)


if __name__ == "__main__":
    main()
