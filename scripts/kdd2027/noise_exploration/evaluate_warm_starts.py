"""Evaluate frozen initialization arms with the existing local benchmark protocols."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import torch

from direct_evaluate import (
    CACHE, FAMILY, audit_model, campaign, caption_outcome, generate, load_processor,
    load_target_for_generation, paired_archive, TransformersTargetGenerator,
)
from frozen_pixels import OUT, read
from initialization_study import comparison
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha
from warm_start_budgets import (
    METHODS, RUN, TASKS, arm_root, checked_image, clean_path, cohort, group,
)

ARMS = ("random", "foa_attack", "m_attack", "foa_attack_refined", "m_attack_refined")


def refined(task, family, levels, row, method):
    root = arm_root(task, family, levels)
    token = digest(row["image_id"])[:18]
    if task == "imagenet":
        config, = (c for c in read(root / "conditions.json") if c["label"] == method)
        path = root / "attacks" / config["id"] / token / "state.json"
        state = read(path)
        science = digest({k: v for k, v in config.items() if k not in ("id", "label")})
        if state.get("science") != science or state.get("status") != "COMPLETE":
            raise ValueError(f"Changed ImageNet refinement receipt: {path}")
    else:
        lock = read(root / method / "lock.json")
        path = root / method / "attacks" / token / "receipt.json"
        state = read(path)
        if state.get("signature") != digest([lock, row]) or state.get("status") != "ATTACK_FROZEN":
            raise ValueError(f"Changed native refinement receipt: {path}")
    record = checked_image(path, row, levels)
    if record["steps"] != 50:
        raise ValueError(f"Expected 50 refinement steps: {path}")
    return record


def target_jobs(split, family, spec):
    prompt = campaign.canonical_prompt()
    for task in TASKS:
        rows = cohort(task, split)
        for levels in (8, 16):
            anchors = read(RUN / task / f"inputs_{levels}_{split}.json")
            for row in rows:
                identity = row["image_id"]
                seed_images = anchors[identity]
                conditions = {"random": seed_images[family], **{method: seed_images[method] for method in METHODS}}
                conditions.update({f"{m}_refined": refined(task, family, levels, row, m) for m in METHODS})
                queries = ([{"id": "canonical", "text": prompt, "kind": "classification"}]
                           if task == "imagenet" else row["queries"])
                for q in queries:
                    category = q.get("category", "all") if task == "llava" else group(task, row)
                    for arm, record in conditions.items():
                        path = RUN / "evaluation" / family / task / str(levels) / arm / (digest([identity, q["id"]])[:18] + ".json")
                        expected = {"image_id": identity, "query": q, "group": category, "target": spec,
                                    "receipt_sha256": record["receipt_sha256"], "adv_sha256": record["sha256"],
                                    "clean_sha256": sha(clean_path(row))}
                        if arm.endswith("_refined"):
                            expected["initializer"] = seed_images[arm.removesuffix("_refined")]
                        yield task, levels, row, q, arm, record, path, expected


def archive_response(task, family, levels, target, spec, row, q, arm, expected, record):
    if levels == 16 and arm == "random":
        clean, adv, checksum = paired_archive(task, family, target, spec, row, q, clean_path(row))
        if task == "crossvlad":
            clean, adv = (caption_outcome(answer, row) for answer in (clean, adv))
        return {"clean": clean, "adv": adv, "archive_sha256": checksum}
    if levels == 16 and arm in METHODS:
        old_query = {"id": row["image_id"], "kind": "classification"} if task == "imagenet" else q
        key = digest([row["image_id"], old_query["id"]])[:18]
        root = Path(record["receipt"]).parents[2]
        path = root / "evaluations" / target / f"{key}.json"
        if path.is_file():
            archived = read(path)
            if (archived.get("image_id") == row["image_id"] and archived.get("model") == spec
                    and archived.get("prompt") == q["text"] and archived.get("query") == old_query
                    and archived.get("receipt_sha256") == record["receipt_sha256"]):
                results = {"archive_sha256": sha(path)}
                for role in ("clean", "adv"):
                    answer = archived[role]
                    if task == "imagenet":
                        answer = {**answer, "hit": answer["label"] == row["target"]}
                    elif task == "crossvlad":
                        answer = caption_outcome(answer, row)
                    results[role] = answer
                return results
    if levels == 8 and not arm.endswith("_refined"):
        previous = {k: expected[k] for k in ("target", "receipt_sha256", "image_id", "query", "group")}
        method = "ours" if arm == "random" else arm
        path = OUT / "direct8/evaluation" / family / task / method / (digest(previous)[:18] + ".json")
        if path.is_file():
            record = read(path)
            if record["inputs"] == previous:
                return {"clean": record["clean"], "adv": record["adv"], "archive_sha256": sha(path)}
    return {}


def evaluate(split, family):
    target, = (model for model, label in FAMILY.items() if label == family)
    spec = campaign.target_registry()[target]
    jobs = list(target_jobs(split, family, spec))
    if not jobs:
        raise ValueError("No frozen evaluation jobs")

    cache = {}
    model = processor = generator = None

    def answer(task, row, q, image):
        nonlocal model, processor, generator
        if model is None:
            free, total = torch.cuda.mem_get_info()
            if total - free > 2 * 2**30:
                raise RuntimeError("Another GPU process is resident")
            torch.cuda.set_per_process_memory_fraction(min(.90, 72 * 2**30 / total))
            status = campaign.snapshots(CACHE, {target: spec})[target]
            if status["status"] != "AVAILABLE":
                raise RuntimeError(f"{target}: {status}")
            snapshot = Path(status["path"])
            processor = load_processor(snapshot)
            model = load_target_for_generation(snapshot, torch.device("cuda"), precision="bf16")
            stats = audit_model(model, spec, "warm_start_target")
            atomic(RUN / "audits" / f"{family}.json", stats)
            generator = TransformersTargetGenerator(model, processor)
        if task == "imagenet":
            prediction = generator.generate_labels([Path(image)], q["text"])[0]
            return {"text": prediction.raw_output, "label": prediction.parsed_label,
                    "parser_status": prediction.parser_status, "hit": prediction.parsed_label == row["target"]}
        result = generate(model, processor, image, q["text"], 128 if task == "crossvlad" else 1024)
        return caption_outcome(result, row) if task == "crossvlad" else result

    for index, job in enumerate(jobs, 1):
        task, levels, row, q, arm, record, path, expected = job
        clean_key = (task, row["image_id"], digest(q), expected["clean_sha256"])
        adv_key = (task, row["image_id"], digest(q), expected["adv_sha256"])
        if path.exists():
            existing = read(path)
            if existing["inputs"] != expected:
                raise ValueError(f"Changed score input {path}")
            cache[clean_key], cache[adv_key] = existing["clean"], existing["adv"]
            continue
        result = archive_response(task, family, levels, target, spec, row, q, arm, expected, record)
        for role, key, image in (("clean", clean_key, clean_path(row)), ("adv", adv_key, record["path"])):
            if role not in result:
                if key not in cache:
                    cache[key] = answer(task, row, q, image)
                result[role] = cache[key]
            else:
                cache[key] = result[role]
        freeze(path, {"inputs": expected, **result})
        print(f"{index}/{len(jobs)} {task} {levels}/255 {arm} {row['image_id']} {q['id']}", flush=True)


def report(split):
    table, results = [], []
    for family, target in ((family, model) for model, family in FAMILY.items()):
        spec = campaign.target_registry()[target]
        grouped = defaultdict(lambda: defaultdict(dict))
        source_steps = defaultdict(set)
        for task, levels, row, q, arm, record, path, expected in target_jobs(split, family, spec):
            score = read(path)
            if score["inputs"] != expected:
                raise ValueError(f"Incompatible score: {path}")
            key = (row["image_id"], q["id"])
            for label in {expected["group"], "all"}:
                grouped[task, levels, label][key][arm] = score
            seed = expected.get("initializer")
            source_steps[task, levels, arm].add(record["steps"] + (seed["steps"] if seed else 0))
        for (task, levels, label), instances in sorted(grouped.items()):
            for arm in ARMS:
                records = [answers[arm] for answers in instances.values()]
                values = {"task": task, "target": target, "budget": levels, "group": label, "arm": arm,
                          "N": len(records), "attack_total_steps": "/".join(
                              str(n) for n in sorted(source_steps[task, levels, arm]))}
                if task != "llava":
                    hits = sum(r["adv"]["hit"] for r in records)
                    values.update(hits=hits, targeted_asr_percent=100 * hits / len(records),
                                  clean_target_hits=sum(r["clean"]["hit"] for r in records))
                else:
                    values.update(nonempty_answers=sum(bool(r["adv"]["text"].strip()) for r in records),
                                  truncated_answers=sum(bool(r["adv"].get("possibly_truncated")) for r in records),
                                  quality_status="JUDGE_PENDING")
                table.append(values)
            if task != "llava":
                paired = [{arm: bool(r["adv"]["hit"]) for arm, r in answers.items()} for answers in instances.values()]
                for method in METHODS:
                    for baseline in ("random", method):
                        results.append({"task": task, "target": target, "budget": levels, "group": label,
                                        "N": len(paired), **comparison(paired, baseline, method + "_refined")})
    output = RUN / f"summary_{split}.json"
    freeze(output, {"results": table, "paired_comparisons": results})
    columns = list(dict.fromkeys(k for row in table for k in row))
    dest = output.with_suffix(".csv")
    work = dest.with_suffix(".tmp")
    with work.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    work.replace(dest)
    print(f"{split}: {len(table)} validated rows -> {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("smoke", "full"))
    parser.add_argument("action", choices=(*FAMILY.values(), "report"))
    args = parser.parse_args()
    if args.action == "report":
        report(args.split)
    else:
        evaluate(args.split, args.action)
