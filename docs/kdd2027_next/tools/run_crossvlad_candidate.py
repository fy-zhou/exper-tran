"""Bounded 50-step CrossVLAD smoke or formal run for reviewed comparators."""
import argparse
import fcntl
import json
from pathlib import Path
import time
from types import SimpleNamespace

from PIL import Image
import torch

from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt

OUT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")
ARCHIVE = OUT.parent / "kdd2027_baseline_reproduction"
METHODS = ("craft_224", "tlm_ic", "mi_fgsm", "pgd")


def manifest(scope):
    subdir = "protocol_smoke10_v2" if scope == "smoke" else "crossvlad85"
    return ARCHIVE / subdir / "crossvlad_manifest.json"


def output(method, scope):
    if method == "craft_224" and scope == "smoke":
        return OUT / "craft_crossvlad50_smoke"
    return OUT / f"{method}_crossvlad50_{scope}"


def load(path):
    return json.loads(path.read_text())


def generate(method, scope, limit):
    import numpy as np

    manifest_path = manifest(scope)
    rows = load(manifest_path)["images"]
    expected = 10 if scope == "smoke" else 85
    if len({row["image_id"] for row in rows}) != expected:
        raise ValueError("Incorrect registered CrossVLAD cohort")
    paths = [Path(__file__)]
    use_florence = method in {"craft_224", "tlm_ic"}
    if use_florence:
        import craft_crossvlad_smoke as craft
        import tlm_ic
        from transformers import AutoModelForCausalLM, AutoProcessor

        _, upstream = craft.setup()
        fn = craft.generate if method == "craft_224" else tlm_ic.generate
        paths.append(Path(craft.__file__))
        if method == "tlm_ic":
            paths.append(Path(tlm_ic.__file__))
        model_spec = {"repo_id": "microsoft/Florence-2-large", "revision": craft.REVISION}
    else:
        from primary_ml_cka.baselines.clip_features import ClipFeatures
        from primary_ml_cka.baselines import feature_attacks

        paths.append(Path(feature_attacks.__file__))
    run = output(method, scope)
    settings = {"method": method, "steps": 50, "input_canvas": 224, "epsilon_raw_linf": 16/255,
                "scope": scope, "manifest_sha256": sha(manifest_path),
                "source_hashes": {str(p): sha(p) for p in paths}}
    if use_florence:
        settings.update(proxy=model_spec, published_source=craft.PIN)
    freeze(run / "method_lock.json", settings)
    if scope == "formal":
        smoke = output(method, "smoke")
        original = load(smoke / "method_lock.json")
        if (original["steps"] != 50 or original["manifest_sha256"] != sha(manifest("smoke"))
                or original["input_canvas"] != 224 or original["epsilon_raw_linf"] != 16 / 255):
            raise ValueError("CrossVLAD smoke settings cannot be reused")
        if method == "craft_224":
            if (original["driver_sha256"] != sha(Path(craft.__file__))
                    or original["checkpoint"] != craft.REVISION or original["source"] != craft.PIN):
                raise ValueError("CRAFT smoke implementation differs")
        elif original["source_hashes"] != settings["source_hashes"]:
            raise ValueError("CrossVLAD smoke source differs")
        old_rows = {r["image_id"]: r for r in load(manifest("smoke"))["images"]}
        for row in rows:
            old = old_rows.get(row["image_id"])
            if old is None:
                continue
            if any(old[key] != value for key, value in row.items() if key != "clean"):
                raise ValueError(f"CrossVLAD smoke input differs for {row['image_id']}")
            tag = digest(row["image_id"])[:18]
            receipt = smoke / "attacks" / tag / "receipt.json"
            if not valid_receipt(receipt, digest([original, old])) or sha(row["clean"]) != row["clean_sha256"]:
                raise ValueError(f"CrossVLAD smoke PNG cannot be reused: {receipt}")
            saved = load(receipt)
            freeze(run / "attacks" / tag / "receipt.json", {
                **saved, "clean": row["clean"], "signature": digest([settings, row]),
                "png_hashes": {row["clean"]: row["clean_sha256"], saved["adv"]: saved["png_hashes"][saved["adv"]]},
                "reused_generation_sha256": sha(receipt),
            })
    pending = [row for row in rows
               if not valid_receipt(run / "attacks" / digest(row["image_id"])[:18] / "receipt.json",
                                    digest([settings, row]))]
    if not pending:
        return
    with (ARCHIVE / "reproduction_owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with campaign.gpu_owner(ARCHIVE):
            if use_florence:
                processor = AutoProcessor.from_pretrained(craft.SNAPSHOT, local_files_only=True, trust_remote_code=True)
                model = AutoModelForCausalLM.from_pretrained(
                    craft.SNAPSHOT, local_files_only=True, trust_remote_code=True, torch_dtype=torch.bfloat16
                ).eval().requires_grad_(False).cuda()
                atomic(run / "bf16_audit.json", audit_model(model, model_spec, "proxy"))
                engine = SimpleNamespace(processor=processor, model=model, tokenizer=processor.tokenizer,
                                         torch_dtype=torch.bfloat16, device="cuda")
            else:
                engine = [ClipFeatures(n, "/ephemeral/kdd2027/hf-cache/hub") for n in ("B16", "B32", "Laion")]
                atomic(run / "bf16_audit.json", {"status": "PASS", "proxies": [m.audit for m in engine]})
            for row in pending[:limit]:
                if sha(row["clean"]) != row["clean_sha256"]:
                    raise ValueError(f"Canonical clean PNG changed: {row['image_id']}")
                began = time.monotonic()
                if use_florence:
                    adv, radius, loss, seed = fn(row, engine, upstream, 50, "cuda")
                else:
                    reference = row["target_reference"]
                    if sha(reference) != row["target_reference_sha256"]:
                        raise ValueError(f"Target reference changed: {row['image_id']}")
                    clean = campaign.load_image(row["clean"])
                    target = campaign.load_image(reference)
                    seed = int(digest([42, row["image_id"], method])[:8], 16)
                    x, info = feature_attacks.run_feature_attack(
                        method, engine, clean, target, steps=50, seed=seed, upstream_root=None)
                    adv = (255 * x[0].detach().cpu().permute(1, 2, 0).numpy()).round().astype(np.uint8)
                    with Image.open(row["clean"]) as image:
                        radius = np.abs(adv.astype(np.int16) - np.asarray(image.convert("RGB"), dtype=np.int16)).max()/255
                    loss = info["loss_trace"][-1]
                if not 0 < radius <= 16/255 + 1e-7:
                    raise ValueError(f"Unexpected perturbation: {row['image_id']}")
                folder = run / "attacks" / digest(row["image_id"])[:18]
                folder.mkdir(parents=True, exist_ok=True)
                image = folder / "adv.png"
                temp = folder / "adv.tmp.png"
                Image.fromarray(adv).save(temp)
                temp.replace(image)
                atomic(folder / "receipt.json", {"status": "ATTACK_FROZEN", "image_id": row["image_id"],
                    "signature": digest([settings, row]), "clean": row["clean"], "adv": str(image),
                    "steps": 50, "linf_png": float(radius), "loss": loss, "seed": seed, "target_access": False,
                    "png_hashes": {row["clean"]: row["clean_sha256"], str(image): sha(image)},
                    "seconds": time.monotonic() - began})
                print(f"FROZEN {method} {row['image_id']}", flush=True)


def evaluate(method, scope):
    import worker
    from evaluate_craft_crossvlad import evaluate_frozen
    from run_v2_benchmarks import cross_hit
    from paired_screen import exact_sign

    source = output(method, scope)
    dest = source.with_name(source.name + "_evaluation")
    config = {"method": method, "variant": "default", "smoke_only": False,
              "steps": 50, "scope": scope}
    original, rows = evaluate_frozen(source, dest, manifest(scope), config, __file__)
    scores = {}
    for target, spec in worker.REG.items():
        pairs = []
        for row in rows:
            query, = row["queries"]
            path = dest / "evaluations" / target / (digest([row["image_id"], query["id"]])[:18] + ".json")
            if not worker.valid_evaluation(path, dest, row, query, spec):
                raise ValueError(f"Missing CrossVLAD target response: {path}")
            record = load(path)
            pairs.append(tuple(cross_hit(record[mode]["text"], row) for mode in ("clean", "adv")))
        wins = sum(not clean and adv for clean, adv in pairs)
        losses = sum(clean and not adv for clean, adv in pairs)
        hits = sum(adv for _, adv in pairs)
        scores[target] = {"N": len(rows), "hits": hits, "clean_hits": sum(clean for clean, _ in pairs),
                          "ASR": hits / len(rows), "wins": wins, "losses": losses,
                          "paired_sign_p_unadjusted": exact_sign(wins, losses)}
    atomic(dest / "summary.json", {"scope": scope, "method": original["method"], "steps": 50, "targets": scores})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=METHODS)
    p.add_argument("scope", choices=("smoke", "formal"))
    p.add_argument("phase", choices=("generate", "evaluate"))
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.limit is not None and a.limit <= 0:
        p.error("--limit requires a positive count")
    if a.phase == "generate":
        generate(a.method, a.scope, a.limit)
    else:
        evaluate(a.method, a.scope)


if __name__ == "__main__":
    main()
