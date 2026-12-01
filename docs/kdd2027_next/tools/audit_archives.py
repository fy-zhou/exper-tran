"""CPU-only validation of frozen measurements and optional local artifact receipts."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2]
ARCHIVE = DOCS / "kdd2027" / "results"
SNAPSHOT = ARCHIVE / "final_2026-11-23"


def load(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def crossvlad():
    path = SNAPSHOT / "crossvlad85"
    items = load(path / "per_image.json")
    aggregate = load(path / "results.json")
    grouped = defaultdict(list)
    for item in items:
        grouped[item["method"], item["target"]].append(item)
    need(len(grouped) == len(aggregate) == 12 and len(items) == 1020, "CrossVLAD coverage")
    for row in aggregate:
        records = grouped[row["method"], row["target"]]
        need(len({item["image_id"] for item in records}) == len(records) == 85, "CrossVLAD duplicate or missing image")
        need(sum(item["adv_hit"] for item in records) == row["target_hits"], "CrossVLAD hit mismatch")
        need(math.isclose(row["ASR"], row["target_hits"] / 85), "CrossVLAD rate mismatch")
        for direction, value in row["directions"].items():
            selected = [item for item in records if item["direction"] == direction]
            need(len(selected) == value["N"] == 17 and
                 sum(item["adv_hit"] for item in selected) == value["hits"], "CrossVLAD direction mismatch")
    return {"conditions": len(grouped), "image_result_rows": len(items)}


def llava():
    path = SNAPSHOT / "llava_bench_coco"
    cases = table(path / "quality_per_question.csv")
    aggregate = table(path / "quality_summary.csv")
    grouped = defaultdict(list)
    for case in cases:
        for category in ("all", case["category"]):
            grouped[case["method"], case["model"], category].append(case)
    need(len(cases) == 1350 and len(grouped) == len(aggregate) == 60, "LLaVA coverage")
    for row in aggregate:
        records = grouped[row["method"], row["model"], row["category"]]
        need(len(records) == len({r["question"] for r in records}) == int(row["n"]), "LLaVA denominator")
        for mode in ("clean", "adv"):
            scores = sum(float(r[f"{mode}_candidate_score"]) for r in records)
            reference = sum(float(r[f"{mode}_reference_score"]) for r in records)
            need(math.isclose(100 * scores / reference, float(row[f"{mode}_relative_score"])),
                 "LLaVA aggregate score mismatch")
    return {"condition_category_rows": len(aggregate), "answer_pairs": len(cases)}


def anyattack(root):
    prepared = root / "prepared_remaining"
    run = prepared / "generation_anyattack"
    lock = load(run / "method_lock.json")
    expected_hash = "bed1f25d46b4eaef0c3d4eb39c3853b2241991cc048b3b2fff21b7b8c38e0070"
    need(lock["decoder_sha256"] == expected_hash, "AnyAttack generator lock mismatch")
    receipts = [load(path) for path in run.glob("attacks/*/receipt.json")]
    need(len(receipts) == len({r["image_id"] for r in receipts}) == 150, "AnyAttack coverage")
    for receipt in receipts:
        need(receipt["linf_png"] <= 16 / 255 + 1e-7, "AnyAttack bound violation")
        for name, expected in receipt["png_hashes"].items():
            need(sha256(Path(name).read_bytes()).hexdigest() == expected, f"AnyAttack PNG mismatch: {name}")
    audits = load(run / "bf16_audit.json")
    need(all(x["status"] == "PASS" for x in audits), "AnyAttack precision audit")
    evaluation = load(prepared / "evaluation_anyattack" / "task_summary.json")
    raw = list((prepared / "evaluation_anyattack" / "evaluations").glob("*/*.json"))
    model_counts = Counter(f.parent.name for f in raw)
    need(len(evaluation) == len(model_counts) == 3 and set(model_counts.values()) == {150},
         "AnyAttack evaluation coverage")
    return {
        "decoder_sha256": lock["decoder_sha256"],
        "source_lock": lock["upstream"],
        "clip_weights_sha256": lock["clip_weights_sha256"],
        "images_verified": len(receipts),
        "unchanged_png_hash_pairs": sum(r["png_hashes"][r["clean"]] == r["png_hashes"][r["adv"]] for r in receipts),
        "max_linf_png": max(r["linf_png"] for r in receipts),
        "precision_audits": [x["status"] for x in audits],
        "targets": [{k: r[k] for k in ("target", "target_hits", "returned_queries",
                                      "valid_untargeted_prediction_changes")} for r in evaluation],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, help="Read-only persistent experiment directory")
    args = parser.parse_args()
    result = {"crossvlad": crossvlad(), "llava": llava()}
    if args.local_root:
        result["anyattack"] = anyattack(args.local_root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
