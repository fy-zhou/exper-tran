"""Join archived LLaVA quality and match scores at the original question grain."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

CATEGORIES = ("conv", "detail", "complex")
LABEL = {"False": False, "True": True}


def index(path):
    rows = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["method"] != "ours":
                continue
            key = tuple(row[field] for field in ("model", "image", "question"))
            if key in rows:
                raise ValueError(f"Duplicate archived key {key}")
            rows[key] = row
    return rows


def relative(score, condition):
    reference = float(score[f"{condition}_reference_score"])
    if reference <= 0:
        raise ValueError("Nonpositive judge reference score")
    return 100 * float(score[f"{condition}_candidate_score"]) / reference


def join(archive):
    quality = index(archive / "quality_per_question.csv")
    match = index(archive / "ours_match_per_question.csv")
    if quality.keys() != match.keys() or len(match) != 270:
        raise ValueError("Expected the same 270 model-question records in both archives")
    rows = []
    for key, m in sorted(match.items()):
        q = quality[key]
        if m["category"] != q["category"]:
            raise ValueError(f"Category mismatch {key}")
        clean, adv = (LABEL[m[f"{role}_match"]] for role in ("clean", "adv"))
        clean_quality, adv_quality = (relative(q, role) for role in ("clean", "adv"))
        rows.append({"model": key[0], "image": key[1], "question": key[2], "category": m["category"],
                     "clean_match": clean, "adv_match": adv, "drop_pp": clean_quality - adv_quality})
    models = {r["model"] for r in rows}
    for model in models:
        by_image = defaultdict(list)
        for row in rows:
            if row["model"] == model:
                by_image[row["image"]].append(row["category"])
        if len(by_image) != 30 or any(sorted(cats) != sorted(CATEGORIES) for cats in by_image.values()):
            raise ValueError(f"Incomplete archived cohort {model}")
    if len(models) != 3:
        raise ValueError("Expected three archived models")
    return rows


def summarize(rows):
    counts = Counter((r["clean_match"], r["adv_match"]) for r in rows)
    drops = [r["drop_pp"] for r in rows if r["drop_pp"] > 0]
    drop_without_match = sum(r["drop_pp"] > 0 and not r["adv_match"] for r in rows)
    clusters = defaultdict(list)
    for row in rows:
        clusters[row["image"]].append(int(row["adv_match"]) - int(row["clean_match"]))
    deltas = [mean(cluster) for cluster in clusters.values()]
    if len({len(cluster) for cluster in clusters.values()}) != 1:
        raise ValueError("Image clusters have unequal size")
    rng = random.Random(42)
    samples = sorted(100 * mean(rng.choices(deltas, k=len(deltas))) for _ in range(10000))
    gained = [r["drop_pp"] for r in rows if r["adv_match"] and not r["clean_match"]]
    return {"rows": len(rows), "image_clusters": len(clusters), "gained": counts[False, True],
            "lost": counts[True, False], "retained": counts[True, True], "never": counts[False, False],
            "match_delta_pp": 100 * mean(deltas), "match_delta_bootstrap95_pp": [samples[250], samples[9749]],
            "quality_drops": len(drops), "quality_drop_without_adv_match": drop_without_match,
            "median_drop_pp_new_matches": median(gained) if gained else None,
            "median_drop_pp_never_matched": median(r["drop_pp"] for r in rows
                                                  if not r["clean_match"] and not r["adv_match"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    data = join(args.archive)
    hashes = {name: hashlib.sha256((args.archive / name).read_bytes()).hexdigest()
              for name in ("quality_per_question.csv", "ours_match_per_question.csv")}
    result = {"inputs_sha256": hashes, "all": summarize(data), "groups": {}}
    for model in ["pooled", *sorted({r["model"] for r in data})]:
        group = [r for r in data if model == "pooled" or r["model"] == model]
        result["groups"][model] = {cat: summarize([r for r in group if cat == "all" or r["category"] == cat])
                                    for cat in ("all", *CATEGORIES)}
    print(json.dumps(result, indent=2))
