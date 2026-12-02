"""Score verified CRAFT smoke outputs on the pinned CrossVLAD local targets."""
from pathlib import Path

import worker
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt
from run_v2_benchmarks import cross_hit, load

OUT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")


def evaluate_frozen(source, dest, manifest, config, evaluator):
    original = load(source / "method_lock.json")
    if original["steps"] != 50 or original["manifest_sha256"] != sha(manifest):
        raise ValueError("Unexpected smoke provenance")
    if load(source / "bf16_audit.json")["status"] != "PASS":
        raise ValueError("Proxy precision audit failed")
    rows = load(manifest)["images"]
    lock = {"config": config, "generation_lock_sha256": sha(source / "method_lock.json"),
            "evaluator_sha256": sha(evaluator), "adapter_sha256": sha(__file__), "worker_sha256": sha(worker.__file__),
            "target_evaluator_sources": campaign.source_hashes(), "targets": worker.REG}
    verified = []
    for row in rows:
        receipt = worker.receipt_path(source, row)
        if not valid_receipt(receipt, digest([original, row])):
            raise ValueError(f"Invalid or missing frozen receipt: {receipt}")
        value = load(receipt)
        if value["png_hashes"].get(row["clean"]) != row["clean_sha256"]:
            raise ValueError(f"Unexpected canonical canvas: {receipt}")
        verified.append((row, value, sha(receipt)))
    freeze(dest / "lock.json", lock)
    for row, value, h in verified:
        freeze(worker.receipt_path(dest, row), {**value, "signature": worker.sig(lock, row),
                                               "generation_receipt_sha256": h})
    with campaign.gpu_owner(worker.OUT):
        worker.OUT = OUT
        worker.evaluations(config, dest, lock, {"images": rows})
    return original, rows


def main():
    source = OUT / "craft_crossvlad50_smoke"
    dest = OUT / "craft_crossvlad50_smoke_evaluation"
    manifest = worker.OUT / "protocol_smoke10_v2/crossvlad_manifest.json"
    config = {"method": "craft_224", "variant": "default", "smoke_only": False,
              "steps": 50, "scope": "crossvlad10"}
    original, rows = evaluate_frozen(source, dest, manifest, config, __file__)
    targets = {}
    for name, spec in worker.REG.items():
        counts = {"clean_hits": 0, "hits": 0, "N": len(rows)}
        for row in rows:
            query, = row["queries"]
            record = dest / "evaluations" / name / (digest([row["image_id"], query["id"]])[:18] + ".json")
            if not worker.valid_evaluation(record, dest, row, query, spec):
                raise ValueError(f"Invalid CRAFT target record: {record}")
            value = load(record)
            counts["clean_hits"] += cross_hit(value["clean"]["text"], row)
            counts["hits"] += cross_hit(value["adv"]["text"], row)
        counts["ASR"] = counts["hits"] / counts["N"]
        targets[name] = counts
    atomic(dest / "summary.json", {"method": original["method"], "steps": 50, "targets": targets})


if __name__ == "__main__":
    main()
