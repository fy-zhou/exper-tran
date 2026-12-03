"""Score verified CRAFT smoke outputs on the pinned CrossVLAD local targets."""
from pathlib import Path

import worker
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt
from run_v2_benchmarks import cross_hit, load

OUT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")


def smoke_sources(source, archive):
    if source.name == "apgd_llava50_formal":
        return (OUT / "apgd_llava50_smoke_evaluation",
                OUT / "m_attack_v2_llava10_packet.json", "reused_sha256")
    if source.name.endswith("_crossvlad50_formal"):
        prefix = source.name.removesuffix("_crossvlad50_formal")
        name = "craft_crossvlad50_smoke" if prefix == "craft_224" else f"{prefix}_crossvlad50_smoke"
        return (OUT / f"{name}_evaluation",
                archive / "protocol_smoke10_v2/crossvlad_manifest.json", "reused_generation_sha256")
    return None


def reuse_responses(source, dest, config, rows):
    prior = smoke_sources(source, worker.OUT)
    if prior is None:
        return
    old_eval, old_manifest, receipt_key = prior
    old_lock = load(old_eval / "lock.json")
    if (old_lock["targets"] != worker.REG or old_lock["worker_sha256"] != sha(worker.__file__)
            or old_lock["target_evaluator_sources"] != campaign.source_hashes()
            or any(old_lock["config"][k] != config[k] for k in ("method", "variant", "steps"))):
        raise ValueError("Previous evaluation differs from the formal protocol")
    old_rows = {row["image_id"]: row for row in load(old_manifest)["images"]}
    reused = 0
    for row, value, _ in rows:
        if receipt_key not in value:
            continue
        old_row = old_rows[row["image_id"]]
        old_receipt = worker.receipt_path(old_eval, old_row)
        if not valid_receipt(old_receipt, worker.sig(old_lock, old_row)):
            raise ValueError(f"Invalid smoke evaluation image: {old_receipt}")
        previous = load(old_receipt)
        if (previous["generation_receipt_sha256"] != value[receipt_key]
                or previous["png_hashes"][previous["adv"]] != value["png_hashes"][value["adv"]]
                or old_row["clean_sha256"] != row["clean_sha256"] or old_row["queries"] != row["queries"]):
            raise ValueError(f"Smoke evaluation input differs: {old_receipt}")
        new_receipt = worker.receipt_path(dest, row)
        for q in row["queries"]:
            name = digest([row["image_id"], q["id"]])[:18] + ".json"
            for target, spec in worker.REG.items():
                record = old_eval / "evaluations" / target / name
                destination = dest / "evaluations" / target / name
                if destination.exists():
                    if not worker.valid_evaluation(destination, dest, row, q, spec):
                        raise ValueError(f"Invalid existing formal evaluation: {destination}")
                    continue
                if not worker.valid_evaluation(record, old_eval, old_row, q, spec):
                    raise ValueError(f"Invalid smoke response: {record}")
                freeze(destination, {**load(record), "receipt_sha256": sha(new_receipt),
                                     "reused_evaluation_sha256": sha(record)})
                reused += 1
    print(f"Reused {reused} hash-matched model responses", flush=True)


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
    reuse_responses(source, dest, config, verified)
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
