"""Evaluate the frozen 30-image development run on pinned local checkpoints."""
import argparse
from collections import Counter
import json
from pathlib import Path

import worker
from paired_screen import exact_sign
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt


def load(path):
    return json.loads(path.read_text())


def prepare(source, dest):
    packet_path = source.parent / "m_attack_v2_dev30_packet.json"
    original = load(source / "method_lock.json")
    if (original["method"], original["steps"], original["precision"], original["packet_sha256"]) != (
        "m_attack_v2", 50, "bf16_unquantized", sha(packet_path)
    ):
        raise ValueError("Unexpected 50-step generation lock")
    audits = load(source / "bf16_audit.json")
    if len(audits) != 4 or any(a["status"] != "PASS" for a in audits):
        raise ValueError("Expected four passing proxy precision audits")
    images = load(packet_path)["images"]
    counts = Counter(row["transition"] for row in images)
    if len({row["image_id"] for row in images}) != 30 or sorted(counts.values()) != [6] * 5:
        raise ValueError("Evaluation inputs differ from the registered development cohort")

    config = {
        "method": "m_attack_v2", "dataset": "imagenet", "variant": "default",
        "smoke_only": False, "steps": 50, "primary_goal": "targeted_feature_matching",
    }
    version = {
        "config": config, "scope": "dev30",
        "generation_lock_sha256": sha(source / "method_lock.json"),
        "debug_manifest_sha256": sha(packet_path),
        "prompt": campaign.canonical_prompt(), "targets": worker.REG,
        "evaluator_sha256": sha(__file__), "worker_sha256": sha(worker.__file__),
        "target_evaluator_sources": campaign.source_hashes(),
    }
    frozen = []
    for row in images:
        receipt = worker.receipt_path(source, row)
        if not valid_receipt(receipt, digest([original, row])):
            raise ValueError(f"Invalid frozen image: {receipt}")
        value = load(receipt)
        if (value["clean"], value["png_hashes"][value["clean"]], value["steps"]) != (
            row["clean"], row["clean_sha256"], 50
        ):
            raise ValueError(f"Frozen image and evaluation manifest differ: {receipt}")
        frozen.append((row, value, sha(receipt)))

    freeze(dest / "lock.json", version)
    for row, value, receipt_hash in frozen:
        freeze(worker.receipt_path(dest, row), {
            **value, "signature": worker.sig(version, row),
            "generation_receipt_sha256": receipt_hash,
        })
    return config, version, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = args.output_root / "m_attack_v2_50_dev30"
    dest = args.output_root / "m_attack_v2_50_dev30_evaluation"
    config, lock, images = prepare(source, dest)
    if args.check:
        print(f"Verified {len(images)} frozen inputs for {len(worker.REG)} targets.")
        return

    unavailable = {
        name: result for name, result in campaign.snapshots(worker.CACHE, worker.REG).items()
        if result["status"] != "AVAILABLE"
    }
    if unavailable:
        raise RuntimeError(f"Pinned target snapshots unavailable: {unavailable}")
    with campaign.gpu_owner(worker.OUT):
        worker.OUT = args.output_root
        worker.evaluations(config, dest, lock, {"images": images})

    summaries = {}
    for name, spec in worker.REG.items():
        records = []
        for row in images:
            query, = row["queries"]
            path = dest / "evaluations" / name / (digest([row["image_id"], query["id"]])[:18] + ".json")
            if not worker.valid_evaluation(path, dest, row, query, spec):
                raise ValueError(f"Missing or invalid target result: {path}")
            records.append(load(path))
        hits = sum(record["target_hit"] for record in records)
        directions = {}
        for direction in sorted({row["transition"] for row in images}):
            paired = [record for row, record in zip(images, records, strict=True)
                      if row["transition"] == direction]
            directions[direction] = {"hits": sum(record["target_hit"] for record in paired),
                                     "N": len(paired)}
        induced = sum(record["target_hit"] and record["clean"]["label"] != record["target_label"]
                      for record in records)
        clean_hits = sum(record["clean"]["label"] == record["target_label"] for record in records)
        losses = clean_hits - (hits - induced)
        summaries[name] = {
            "hits": hits, "N": len(records), "rate": hits / len(records),
            "clean_hits": clean_hits, "induced_hits": induced, "lost_hits": losses,
            "paired_gain": (induced - losses) / len(records),
            "paired_sign_p_unadjusted": exact_sign(induced, losses), "directions": directions,
        }
    atomic(dest / "summary.json", {"scope": lock["scope"], "targets": summaries})
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
