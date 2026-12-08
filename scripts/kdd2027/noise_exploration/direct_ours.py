"""Replay the archived full-image method at a tighter saved-pixel budget."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

from primary_ml_cka.baselines.protocol import digest, freeze, sha
from frozen_pixels import BASE, OUT, V8, read

ROOT = Path(__file__).resolve().parents[3]
V7 = ROOT / "experiments/2026-10-a100-precommercial-v7-targeted-50"
RUN = OUT / "direct8"
FAMILIES = ("internvl", "qwen", "gemma4")
EPS = 8 / 255


def native_run(task, family, phase):
    native = ROOT / "scripts/kdd2027/native_tasks"
    sys.path.insert(0, str(native))
    spec = importlib.util.spec_from_file_location("direct8_native_worker", native / "worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    import vision_features

    archive = BASE / ("crossvlad85" if task == "crossvlad" else "native_tasks_ours_first")
    pattern = f"crossvlad_ours_{family}_*/lock.json" if task == "crossvlad" else f"llava_bench_coco_{family}_30_*/lock.json"
    source, = (archive / "runs").glob(pattern)
    original = read(source)
    if original["config"]["epsilon"] != 16 / 255:
        raise ValueError("Expected the archived 16/255 control")
    config = {**original["config"], "epsilon": EPS}
    lock = {**original, "config": config, "sources": original.get("sources", original.get("scientific_sources")),
            "parent_lock_sha256": sha(source), "budget_replay_driver_sha256": sha(__file__),
            "active_worker_sha256": sha(worker.__file__)}
    rows = lock["manifest"]
    expected = 85 if task == "crossvlad" else 30
    if len(rows["images"]) != expected or lock["target"] != worker.FAMILIES[family]:
        raise ValueError("Changed formal cohort or family")
    if lock["reference_banks_sha256"] != sha(archive / "reference_banks.json"):
        raise ValueError("Reference bank differs from original run")
    run = RUN / "ours" / task / family
    freeze(run / "lock.json", lock)
    worker.OUT = archive
    vision_features.OUT = run
    if phase == "attack":
        worker.attack(run, config, lock, rows)


def imagenet_run(family, phase):
    root = RUN / "ours" / "imagenet"
    parent = V8 / "paper_closeout/final_method_lock.json"
    original = read(parent)["families"][family]["uniform"]["condition"]
    if original["epsilon"] != 16 / 255:
        raise ValueError("Expected the archived Uniform method")
    parent_manifest = V8 / "manifests/final150.json"
    condition = {**original,"epsilon":EPS}
    condition["id"] = "budget8_" + digest([condition,sha(parent)])[:18]
    root.mkdir(parents=True, exist_ok=True)
    manifest = read(parent_manifest)
    if len(manifest["images"]) != 150:
        raise ValueError("Changed ImageNet formal cohort")
    freeze(root/"manifests/final150.json",manifest)
    freeze(root/f"{family}_lock.json",{"config":condition,"parent_lock_sha256":sha(parent),
                                     "manifest_sha256":sha(parent_manifest)})
    if phase == "prepare":
        return
    os.environ["V8_OUTPUT_ROOT"] = str(root)
    sys.path.insert(0,str(V7/"stage12_joint24h"))
    import worker
    import vision_features
    vision_features.OUT = root
    (root/"cache").mkdir(exist_ok=True)
    cache = root/"cache/refs"
    if not cache.exists():
        cache.mkdir()
        for path in (V8/"cache/refs").glob("*"):
            if path.suffix in (".npz",".json"):
                (cache/path.name).symlink_to(path)
    worker.legal(condition["layers"], family)
    worker.attack(condition, {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","attack"))
    parser.add_argument("task",choices=("imagenet","crossvlad","llava"))
    parser.add_argument("family",choices=FAMILIES)
    args=parser.parse_args()
    if args.phase == "attack" and "DIRECT8_WORKER_CAP_GIB" in os.environ:
        import torch
        cap = float(os.environ["DIRECT8_WORKER_CAP_GIB"]) * 2**30
        torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    if args.task=="imagenet":
        imagenet_run(args.family,args.phase)
    else:
        native_run(args.task,args.family,args.phase)
