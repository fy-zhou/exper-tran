"""Freeze a score-blind paired cohort and measure saved-pixel perturbations."""
import csv
import time
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from PIL import Image

from primary_ml_cka.baselines.protocol import digest, freeze, sha, valid_receipt

ROOT = Path("/home/ubuntu/exper-tran/outputs")
OUT = ROOT / "kdd2027_noise_method_exploration"
V8 = ROOT / "a100_precommercial_v8_joint_selection24h"
BASE = ROOT / "kdd2027_baseline_reproduction"
TARGET = "InternVL3.5-14B-HF"
SEED = 42


def read(path):
    return json.loads(path.read_bytes())


def chosen(rows, kind, per_group):
    groups = defaultdict(list)
    for row in rows:
        groups[kind(row)].append(row)
    return [row for key in sorted(groups)
            for row in sorted(groups[key], key=lambda r: digest([SEED, r["image_id"]]))[:per_group]]


def prescriptions():
    lock_v8 = V8 / "paper_closeout/final_method_lock.json"
    cond = read(lock_v8)["families"]["internvl"]["uniform"]["condition"]
    manifest = V8 / "manifests/final150.json"
    idx = {r["image_id"]: (p, r) for p in (V8 / "attacks" / cond["id"]).glob("*/state.json") if (r := read(p))}
    rows = []
    for row in chosen(read(manifest)["images"], lambda r: r["transition"], 2):
        path, state = idx[row["image_id"]]
        if (state["condition"] != cond["id"] or state["models"] != cond["model_order"]
                or state["layers"] != cond["layers"]):
            raise ValueError("Incorrect frozen ImageNet condition")
        rows.append(case("imagenet", row, path, state, manifest, lock_v8,
                         direction=row["transition"], target_label=row["target"], source_label=row["source"]))
    sources = {
        "crossvlad": BASE / "crossvlad85/runs/crossvlad_ours_internvl_4de474f0259f9a",
        "llava": BASE / "native_tasks_ours_first/runs/llava_bench_coco_internvl_30_8fa6b3d00fc76b",
    }
    for task, root in sources.items():
        lock_path = root / "lock.json"
        lock = read(lock_path)
        if lock["target"] != TARGET:
            raise ValueError("Target differs from the frozen reference")
        group = (lambda r: r["source_category"] + "→" + r["target_category"]) if task == "crossvlad" else lambda r: "all"
        for row in chosen(lock["manifest"]["images"], group, 2 if task == "crossvlad" else 8):
            receipt = root / "attacks" / digest(row["image_id"])[:18] / "receipt.json"
            if not valid_receipt(receipt, digest([lock, row])):
                raise ValueError(f"Invalid receipt: {receipt}")
            extra = {k: row[k] for k in ("source_category", "target_category")} if task == "crossvlad" else {}
            rows.append(case(task, row, receipt, read(receipt), lock_path, lock_path, direction=group(row),
                             queries=row["queries"], **extra))
    if len(rows) != 28:
        raise ValueError(f"Expected 10 ImageNet, 10 CrossVLAD and 8 LLaVA images, got {len(rows)}")
    return {"seed": SEED, "target": TARGET, "selection": "image-ID hash order within original directions before prediction access",
            "formal_cohort_use": "budget study only", "rows": rows}


def case(task, row, path, receipt, manifest, lock, **extra):
    if receipt["steps"] != 50 or receipt["target_access"] is not False or receipt["image_id"] != row["image_id"]:
        raise ValueError(f"Wrong provenance: {path}")
    images = {k: {"path": receipt[k], "sha256": receipt["png_hashes"][receipt[k]]} for k in ("clean", "adv")}
    for record in images.values():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError(f"Changed image: {record['path']}")
    return {"task":task, "image_id": row["image_id"], **extra, **images, "runtime_seconds": receipt["seconds"],
            "receipt":str(path), "receipt_sha256":sha(path), "manifest_sha256":sha(manifest), "method_lock_sha256":sha(lock)}


def pixels(path):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (224, 224):
            raise ValueError(f"Unexpected canvas: {path}")
        return np.asarray(image, dtype=np.int16)


def stats(delta):
    a = delta.astype(np.float64)
    power = np.square(np.abs(np.fft.fft2(a, axes=(0, 1)))).sum(axis=2)
    radius = np.hypot(np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None, :])
    total = power.sum()
    energy = np.square(a)
    h, w = a.shape[:2]
    edge = np.ones((h,w), dtype=bool)
    edge[16:-16,16:-16] = False
    return {"linf_levels":int(np.abs(delta).max()), "rms_levels":float(np.sqrt(energy.mean())),
            "mean_abs_levels":float(np.abs(a).mean()), "nonzero_fraction":float((delta!=0).mean()),
            "bound_fraction":float((np.abs(delta)==np.abs(delta).max()).mean()),
            "outer_16px_energy_fraction":float(energy[edge].sum()/energy.sum()),
            "low_frequency_fraction":float(power[radius<.125].sum()/total),
            "high_frequency_fraction":float(power[radius>=.25].sum()/total)}


def main():
    cohort = prescriptions()
    freeze(OUT / "budget_cohort.json", cohort)
    rows = []
    for case in cohort["rows"]:
        clean = pixels(case["clean"]["path"])
        delta = pixels(case["adv"]["path"]) - clean
        if not 0 < np.abs(delta).max() <= 16:
            raise ValueError("Archived PNG exceeds original budget")
        # Round using NumPy nearest-even on the integer pixel lattice.
        half = np.rint(delta / 2).astype(np.int16)
        scaled = (clean + half).astype(np.uint8)
        path = OUT / "scaled8" / case["task"] / (digest(case["image_id"])[:18] + ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        if not path.exists():
            tmp = path.with_suffix(".tmp.png")
            Image.fromarray(scaled).save(tmp)
            tmp.replace(path)
        saved = pixels(path)
        if not np.array_equal(saved, scaled) or not 0 < np.abs(saved-clean).max() <= 8:
            raise ValueError("Stored scaled PNG differs or exceeds the 8/255 budget")
        for role, step, image_path, diff, seconds in (
            ("archived_16", 16, case["adv"]["path"], delta, case["runtime_seconds"]),
            ("scaled_8", 8, path, saved-clean, time.monotonic()-start)
        ):
            rows.append({"task":case["task"],"image_id":case["image_id"],"direction":case["direction"],
                         "condition":role,"budget_levels":step,"image_path":str(image_path),"image_sha256":sha(image_path),
                         "seconds":seconds,**stats(diff)})
    dest = OUT / "budget_pixel_data.csv"
    temp = dest.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(dest)
    print(f"Verified {len(rows)} arrays across {len(cohort['rows'])} frozen paired images")


if __name__ == "__main__":
    main()
