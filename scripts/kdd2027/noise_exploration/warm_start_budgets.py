"""Paired FOA and M-Attack initialization on the frozen local benchmarks."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

from archived_budget16 import source
from direct_ours import FAMILIES, ROOT, V7
from frozen_pixels import BASE, OUT, V8, pixels, read
from primary_ml_cka.baselines.protocol import digest, freeze, sha

RUN = OUT / "warm_start_budgets"
TASKS = {"imagenet": 150, "crossvlad": 85, "llava": 30}
METHODS = ("foa_attack", "m_attack")
NATIVE = ROOT / "scripts/kdd2027/native_tasks/worker.py"
STAGE12 = V7 / "stage12_joint24h"


def group(task, row):
    if task == "imagenet":
        return row["transition"]
    if task == "crossvlad":
        return row["source_category"] + "→" + row["target_category"]
    return "all"


def native_parent(task, family):
    if task == "crossvlad":
        archive = BASE / "crossvlad85"
        pattern = f"crossvlad_ours_{family}_*/lock.json"
    else:
        archive = BASE / "native_tasks_ours_first"
        pattern = f"llava_bench_coco_{family}_30_*/lock.json"
    parent, = (archive / "runs").glob(pattern)
    return archive, parent


def clean_path(row):
    return row.get("clean", row.get("path"))


def checked_image(path, row, levels):
    receipt = read(path)
    adv = receipt["adv"]
    hashes = receipt["png_hashes"]
    clean = receipt.get("clean") or next(p for p in hashes if p != adv)
    if receipt["image_id"] != row["image_id"] or receipt["target_access"] is not False:
        raise ValueError(f"Incorrect frozen image provenance: {path}")
    if any(sha(p) != hashes[p] for p in (clean, adv)):
        raise ValueError(f"Changed PNG: {path}")
    x = pixels(clean)
    bound = int(abs(pixels(adv) - x).max())
    if (pixels(clean_path(row)) != x).any() or bound > levels:
        raise ValueError(f"Wrong canvas or budget: {path}")
    return {"path": adv, "sha256": hashes[adv], "receipt": str(path), "receipt_sha256": sha(path),
            "steps": receipt["steps"], "linf_levels": bound}


def archived_control(task, family, levels, row):
    token = digest(row["image_id"])[:18]
    if task == "imagenet":
        folder = V8 if levels == 16 else OUT / "direct8/ours/imagenet"
        lock = (read(folder / "paper_closeout/final_method_lock.json")["families"][family]["uniform"]
                if levels == 16 else read(folder / f"{family}_lock.json"))
        condition = lock.get("condition", lock.get("config"))
        return folder / "attacks" / condition["id"] / token / "state.json"
    folder = native_parent(task, family)[1].parent if levels == 16 else OUT / "direct8/ours" / task / family
    return folder / "attacks" / token / "receipt.json"


def prepare(task):
    if task == "imagenet":
        parent = V8 / "manifests/final150.json"
        rows = read(parent)["images"]
        previous = read(OUT / "initialization_study_8/10/images.json")
    else:
        _, parent = native_parent(task, "internvl")
        rows = read(parent)["manifest"]["images"]
        previous = []
        for family in FAMILIES:
            other = read(native_parent(task, family)[1])["manifest"]["images"]
            if other != rows:
                raise ValueError(f"Target manifests differ for {task}")
    ids = {r["image_id"] for r in rows}
    if len(ids) != len(rows) or len(rows) != TASKS[task]:
        raise ValueError(f"Bad cohort size for {task}")
    groups = {group(task, row) for row in rows}
    old = {r["image_id"] for r in previous}
    smoke = []
    for label in sorted(groups):
        cases = [row for row in rows if row["image_id"] not in old and group(task, row) == label]
        smoke.extend(sorted(cases, key=lambda row: digest(["warm_start_budgets", 42, row["image_id"]]))
                     [:6 if task == "llava" else 2])
    planned = 6 if task == "llava" else 10
    if len(smoke) != planned:
        raise ValueError(f"Bad smoke size for {task}")
    freeze(RUN / task / "cohort.json", {"source_sha256": sha(parent), "rows": rows,
                                      "smoke_ids": [r["image_id"] for r in smoke]})
    print(f"COHORT {task}: smoke={planned}, full={len(rows)}", flush=True)


def cohort(task, split):
    data = read(RUN / task / "cohort.json")
    if split == "full":
        return data["rows"]
    ids = set(data["smoke_ids"])
    return [row for row in data["rows"] if row["image_id"] in ids]


def inputs(task, levels, split):
    rows = cohort(task, split)
    paths16 = {method: source(task, method)[1] for method in METHODS} if levels == 16 else {}
    results = {}
    for row in rows:
        identity = row["image_id"]
        results[identity] = {}
        for method in METHODS:
            if levels == 16:
                path = paths16[method](row)
            else:
                directory = OUT / "direct8"
                if task == "imagenet" and method == "foa_attack":
                    directory /= "recovery/imagenet_foa_pinned"
                path = directory / "baseline" / task / method / "attacks" / digest(identity)[:18] / "receipt.json"
            results[identity][method] = checked_image(path, row, levels)
        for family in FAMILIES:
            path = archived_control(task, family, levels, row)
            results[identity][family] = checked_image(path, row, levels)
    freeze(RUN / task / f"inputs_{levels}_{split}.json", results)
    return results


def arm_root(task, family, levels):
    return RUN / task / family / str(levels)


def initializer(row, clean, record):
    from primary_ml_cka.artifacts.png import load_png_tensor

    path = Path(record["path"])
    if sha(path) != record["sha256"] or sha(record["receipt"]) != record["receipt_sha256"]:
        raise ValueError("Initializer changed after manifest freeze")
    return load_png_tensor(path)[None].to(clean)


def image_configs(family, levels):
    root = arm_root("imagenet", family, levels)
    parent = V8 / "paper_closeout/final_method_lock.json"
    original = read(parent)["families"][family]["uniform"]["condition"]
    if (original["steps"], original["seed"], original["alpha"], original["pull"], original["push"]) != (
            50, 42, 1 / 255, .5, .5):
        raise ValueError("Uniform control settings differ")
    records = []
    for method in METHODS:
        config = {**original, "epsilon": levels / 255, "label": method, "split": "warm_start_budgets",
                  "parent_sha256": sha(parent), "engine_sha256": sha(Path(__file__).with_name("step_smoke.py")),
                  "initializer_driver_sha256": sha(__file__)}
        config["id"] = "warm_" + digest(config)[:19]
        records.append(config)
    freeze(root / "conditions.json", records)
    return records


def run_imagenet(family, levels, rows, seeds):
    import step_smoke as engine

    root = arm_root("imagenet", family, levels)
    engine.RUN = root
    os.environ["V8_OUTPUT_ROOT"] = str(root)
    sys.path.insert(0, str(STAGE12))
    from common import legal

    conditions = image_configs(family, levels)
    for c in conditions:
        legal(c["layers"], family)
    cache = root / "cache/refs"
    cache.mkdir(parents=True, exist_ok=True)
    for path in (V8 / "cache/refs").iterdir():
        if path.suffix in (".json", ".npz"):
            link = cache / path.name
            if not link.exists():
                link.symlink_to(path)
    engine.attack(conditions, rows, initial_state=lambda config, row, clean, rng: initializer(
        row, clean, seeds[row["image_id"]][config["label"]]))


def run_native(task, family, levels, rows, seeds):
    import torch

    sys.path.insert(0, str(NATIVE.parent))
    spec = importlib.util.spec_from_file_location("warm_native_worker", NATIVE)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    import vision_features

    archive, original = native_parent(task, family)
    parent = read(original)
    worker.OUT = archive
    if parent["target"] != worker.FAMILIES[family] or parent["reference_banks_sha256"] != sha(archive / "reference_banks.json"):
        raise ValueError("Wrong native target or reference bank")
    if (parent["config"]["steps"], parent["config"]["pull"], parent["config"]["push"]) != (50, .5, .5):
        raise ValueError("Native control settings differ")
    if any(parent["models"][name]["family"] == family for name in worker.POOLS[family]):
        raise ValueError("Overlapping proxy family")
    cap = float(os.environ.get("WARM_START_WORKER_GIB", "22")) * 2**30
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    for method in METHODS:
        root = arm_root(task, family, levels) / method
        config = {**parent["config"], "epsilon": levels / 255, "initializer": method}
        lock = {**parent, "config": config, "parent_sha256": sha(original), "driver_sha256": sha(__file__),
                "native_worker_sha256": sha(NATIVE)}
        freeze(root / "lock.json", lock)
        vision_features.OUT = root
        worker.attack(root, config, lock, {**parent["manifest"], "images": rows},
                      initial_state=lambda row, clean: initializer(row, clean, seeds[row["image_id"]][method]))


def attack(task, family, levels, split):
    rows = cohort(task, split)
    records = read(RUN / task / f"inputs_{levels}_{split}.json")
    if task == "imagenet":
        run_imagenet(family, levels, rows, records)
    else:
        run_native(task, family, levels, rows, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "inputs", "attack"))
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--levels", type=int, choices=(8, 16))
    parser.add_argument("--split", choices=("smoke", "full"), default="smoke")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.task)
    elif args.phase == "inputs":
        inputs(args.task, args.levels, args.split)
    else:
        attack(args.task, args.family, args.levels, args.split)


if __name__ == "__main__":
    main()
