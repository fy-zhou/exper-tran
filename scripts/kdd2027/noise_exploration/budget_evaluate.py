"""Evaluate frozen scaled PNGs under the unchanged task prompts and parsers."""
import argparse
import csv
import time
from pathlib import Path

import torch
import worker
from frozen_pixels import BASE, OUT, TARGET, V8, pixels, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import digest, freeze, sha
from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
from primary_ml_cka.models.backends.transformers_backend import load_processor
from primary_ml_cka.models.targets.generation import TransformersTargetGenerator

CACHE = Path("/ephemeral/kdd2027-noise/hub")
DEST = OUT / "budget_evaluation"


def archived(case, query, spec, classification_prompt):
    receipt = read(Path(case["receipt"]))
    name = case["image_id"]
    if case["task"] == "imagenet":
        path = V8 / "large_validation_images" / TARGET / receipt["condition"] / (digest(name)[:18] + ".json")
        record = read(path)
        if record["signature"] != digest([spec, classification_prompt, receipt["png_hashes"]]):
            raise ValueError("Unmatched archived ImageNet evaluation")
        return {"label": record["clean_label"], "text": record["clean_raw"]}, {
            "label": record["adv_label"], "text": record["adv_raw"], "parser_status":record["parser_status"]}
    root = Path(case["receipt"]).parents[2]
    path = root / "evaluations" / TARGET / (digest([name, query["id"]])[:18] + ".json")
    record = read(path)
    if (record["receipt_sha256"] != case["receipt_sha256"] or record["model"] != spec
            or record["query"] != query or record["prompt"] != query["text"]):
        raise ValueError(f"Unmatched archived task evaluation {path}")
    return record["clean"], record["adv"]


def targeted(case, response):
    if case["task"] == "imagenet":
        return response["label"] == case["target_label"]
    if case["task"] == "crossvlad":
        text = response["text"].lower()
        return case["target_category"].lower() in text and case["source_category"].lower() not in text
    return None


def prepare():
    file = OUT / "budget_cohort.json"
    cohort = read(file)
    with (OUT / "budget_pixel_data.csv").open(newline="") as f:
        scaled = {(r["task"], r["image_id"]): r for r in csv.DictReader(f) if r["condition"] == "scaled_8"}
    spec = campaign.target_registry()[TARGET]
    prompt = campaign.canonical_prompt()
    items = []
    for case in cohort["rows"]:
        cid = case["task"], case["image_id"]
        image = scaled[cid]
        path = image["image_path"]
        if (sha(path) != image["image_sha256"] or sha(case["clean"]["path"]) != case["clean"]["sha256"]
                or abs(pixels(path) - pixels(case["clean"]["path"])).max() > 8):
            raise ValueError(f"Changed frozen budget image {cid}")
        for q in case.get("queries", [{"kind":"classification","id":"canonical","text":prompt}]):
            clean, original = archived(case, q, spec, prompt)
            item = {"task":case["task"], "image_id":case["image_id"], "direction":case["direction"],
                    "query":q, "scaled_image_sha256":image["image_sha256"], "spec":spec,
                    "clean":clean, "archived_16":original, "clean_hit":targeted(case,clean),
                    "archived_16_hit":targeted(case,original)}
            dest = DEST / "records" / (digest([*cid,q["id"]])[:18] + ".json")
            items.append((dest, item, case, path))
    plan = {"budget_cohort_sha256":sha(file), "driver_sha256":sha(__file__), "target":spec,
            "generation_limits":{"captioning":128,"open_vqa":1024}, "planned":len(items),
            "judge":"archived readout only; no new judge"}
    freeze(DEST / "plan.json", plan)
    if len(items)!=44:
        raise ValueError("Expected 10 classification, 10 caption and 24 VQA records")
    return spec, items


def execute(spec, items, smoke):
    chosen = []
    seen = set()
    for dest, item, case, path in items:
        if smoke and case["task"] in seen:
            continue
        seen.add(case["task"])
        if dest.exists():
            if read(dest)["inputs"] != item:
                raise ValueError(f"Changed result provenance {dest}")
        else:
            chosen.append((dest,item,case,path))
    if not chosen:
        return
    snapshot = campaign.snapshots(CACHE, {TARGET:spec})[TARGET]["path"]
    with campaign.gpu_owner(BASE):
        proc = load_processor(Path(snapshot))
        model = load_target_for_generation(Path(snapshot), torch.device("cuda"), precision="bf16")
        audit = DEST / "target_audit.json"
        summary = audit_model(model, spec, "frozen_scaled_budget_target")
        if not audit.exists():
            freeze(audit, summary)
        gen = TransformersTargetGenerator(model, proc)
        for dest,item,case,path in chosen:
            q = item["query"]
            started = time.monotonic()
            if q["kind"] == "classification":
                with torch.inference_mode():
                    x = gen.generate_labels([Path(path)],q["text"])[0]
                ans = {"label":x.parsed_label,"text":x.raw_output,"parser_status":x.parser_status}
            else:
                ans = worker.generate(model,proc,path,q["text"],128 if q["kind"]=="captioning" else 1024)
            freeze(dest,{"inputs":item,"scaled_8":ans,"scaled_8_hit":targeted(case,ans),
                         "seconds":time.monotonic()-started})
            print(item["task"],item["image_id"],q["id"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare","smoke","evaluate"))
    phase = parser.parse_args().phase
    spec, items = prepare()
    if phase == "prepare":
        print(f"Verified {len(items)} matched archived responses and scaled-image inputs")
    else:
        execute(spec, items, phase=="smoke")
