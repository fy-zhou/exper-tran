"""Evaluate the frozen InternVL-disjoint warm starts under existing commercial protocols."""
import argparse
import csv
import os
from pathlib import Path
import sys

import commercial_baseline_8 as image_eval
import judge_luna_baseline_vqa as vqa
import luna_baseline_tables as tables
from evaluate_warm_starts import refined
from frozen_pixels import OUT, read
from primary_ml_cka.baselines.protocol import atomic, freeze
from warm_start_budgets import METHODS, cohort

ROOT = OUT / "commercial_warm_starts"
ARMS = tuple(method + "_refined" for method in METHODS)
FAMILY = "internvl"
LUNA = "gpt-6-luna"
CELLS = [
    (model, budget, task, arm)
    for model, budget, task in (
        (LUNA, 8, "imagenet"), ("gpt-6.2-sol", 8, "imagenet"), ("gpt-6.1-terra", 8, "imagenet"),
        (LUNA, 16, "imagenet"), (LUNA, 8, "crossvlad"), (LUNA, 16, "crossvlad"),
        (LUNA, 8, "llava"), (LUNA, 16, "llava"),
    )
    for arm in ARMS
]


def pack(budget, task, arm):
    return ROOT / str(budget) / "packs" / task / arm


def responses(model, task):
    return ROOT / "responses" / model / task


def prepare():
    client = image_eval.preflight()
    freeze(ROOT / "protocol.json", {"client": client, "effort": "low", "family": FAMILY,
                                     "cells": [list(cell) for cell in CELLS], "judge": [LUNA, "medium"],
                                     "source": "Frozen warm-start images from the archived InternVL-disjoint variant."})
    for budget, task, arm in sorted({(b, t, a) for _, b, t, a in CELLS}):
        tables.ROOT = ROOT / str(budget)
        tables.BUDGET = budget
        method = arm.removesuffix("_refined")
        paths = {r["image_id"]: refined(task, FAMILY, budget, r, method)["receipt"]
                 for r in cohort(task, "full")}
        tables.native_pack(task, arm, frozen=(cohort(task, "full"), lambda r: Path(paths[r["image_id"]])))


def report():
    output = []
    client = read(ROOT / "protocol.json")["client"]
    for model, budget, task, arm in CELLS:
        manifest = read(pack(budget, task, arm) / "private/manifest.json")
        declarations = {r["request_id"]: r for r in manifest["requests"]}
        records = []
        for case in manifest["cases"]:
            answers = {}
            for role, rid in case["requests"].items():
                path = responses(model, task) / rid / "result.json"
                if not path.is_file():
                    break
                result = read(path)
                identity = result["identity"]
                if (result["request_id"] != rid or identity["model"] != model
                        or identity["client"] != client
                        or any(identity[key] != declarations[rid][key] for key in ("image_sha256", "prompt_sha256"))):
                    raise ValueError(f"Commercial result provenance changed: {path}")
                answers[role] = result
            if len(answers) != 2:
                continue
            clean, adv = answers["clean"], answers["adversarial"]
            row = {**case, "clean": clean["raw_output"], "adv": adv["raw_output"]}
            if task == "imagenet":
                row["hit"] = adv["parsed_label"] == case["target_label"]
            elif task == "crossvlad":
                caption = row["adv"].lower()
                row["hit"] = case["target_category"].lower() in caption and case["transition"].lower() not in caption
            records.append(row)
        planned = len(manifest["cases"])
        hits = sum(r.get("hit", False) for r in records) if task != "llava" else None
        status = dict(model=model, budget=budget, task=task, method=arm, planned=planned,
                      completed_pairs=len(records), targeted_hits=hits,
                      targeted_asr_percent=100 * hits / planned if hits is not None and len(records) == planned else None)
        atomic(ROOT / str(budget) / "model_cells" / model / task / f"{arm}.json",
               {"summary": status, "records": records})
        output.append(status)
    tmp = ROOT / "table.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    tmp.replace(ROOT / "table.csv")
    return output


def judge(budget):
    tables.ROOT = ROOT / str(budget)
    tables.METHODS = {"llava": ARMS}
    vqa.configure()
    cells = tables.ROOT / "cells" / "llava"
    for arm in ARMS:
        path = tables.ROOT / "model_cells" / LUNA / "llava" / f"{arm}.json"
        freeze(cells / f"{arm}.json", read(path))
    vqa.prepare()
    vqa.judge.run(reuse_roots=(OUT / "luna_low_complete_tables_16/quality/judge",
                              ROOT / str(24 - budget) / "quality/judge"))
    vqa.score_table()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "report", "transport", "judge"))
    parser.add_argument("--budget", type=int, choices=(8, 16))
    parser.add_argument("--model")
    parser.add_argument("--task")
    parser.add_argument("--arm")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    elif args.phase == "report":
        rows = report()
        print(f"{sum(r['completed_pairs']==r['planned'] for r in rows)}/{len(rows)} cells complete", flush=True)
    elif args.phase == "judge":
        judge(args.budget)
    else:
        if (args.model, args.budget, args.task, args.arm) not in CELLS:
            parser.error("Unregistered commercial condition")
        os.environ["V7_DATA_ROOT"] = str(OUT.parent / "a100_precommercial_v7_targeted50")
        for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
            os.environ.pop(key, None)
        tables.native_transport(args.task, args.arm, model=args.model,
                                locations_override=(pack(args.budget, args.task, args.arm),
                                                    responses(args.model, args.task)))


if __name__ == "__main__":
    main()
