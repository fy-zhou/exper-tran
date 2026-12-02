"""Freeze M-Attack-V2 task packets and evaluate hash-verified 50-step outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import worker
from metrics import rouge_l
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt
from prepare_or_generate import validate_packet

SCOPES = ("imagenet150", "crossvlad10", "llava10")


def load(path):
    return json.loads(path.read_text())


def inputs(scope):
    archive = worker.OUT
    manifests = archive / "extension/manifests"
    if scope == "imagenet150":
        source = archive / "prepared_remaining/m_attack_v2_final150.json"
        manifest = manifests / "imagenet.json"
        frozen = load(manifest)["images"]
        saved = {r["image_id"]: r for r in load(source)["images"]}
        if len(saved) != 150:
            raise ValueError("Unexpected ImageNet packet")
        if set(saved) != {r["image_id"] for r in frozen} or sorted(
            Counter(r["transition"] for r in frozen).values()
        ) != [30] * 5:
            raise ValueError("ImageNet packet must match all 150 final images")
        rows = []
        for r in frozen:
            s = saved[r["image_id"]]
            if (s["clean"], s["clean_sha256"]) != (r["clean"], r["clean_sha256"]):
                raise ValueError(f"ImageNet canvas mismatch: {r['image_id']}")
            rows.append({**r, **s})
        return rows, [source, manifest]

    cross = scope == "crossvlad10"
    reference_root = archive / ("crossvlad85" if cross else "native_tasks_ours_first")
    bank_path = reference_root / "reference_banks.json"
    pool_path = reference_root / "reference_pool.json"
    bank = load(bank_path)
    if bank["pool_sha256"] != sha(pool_path):
        raise ValueError("Frozen reference pool differs from bank")
    pool = load(pool_path)["images"]
    manifest = (
        archive / "protocol_smoke10_v2/crossvlad_manifest.json"
        if cross else manifests / "llava_bench_coco.json"
    )
    frozen = load(manifest)["images"]
    if not cross:
        frozen = sorted(frozen, key=lambda row: digest([42, row["image_id"]]))[:10]
    if len(frozen) != 10:
        raise ValueError("Expected fixed ten-image smoke")
    if cross and sorted(Counter(
        (row["source_category"], row["target_category"]) for row in frozen
    ).values()) != [2] * 5:
        raise ValueError("Expected the released five CrossVLAD directions")

    rows = []
    for row in frozen:
        key = row["image_id"]
        chosen = bank["banks"][key]
        if not cross and (row["clean_sha256"], row["target_reference_sha256"]) != (
            chosen["clean_sha256"], chosen["target_reference_sha256"]
        ):
            raise ValueError(f"LLaVA bank/manifest mismatch: {key}")
        primary = {"path": row["target_reference"], "sha256": row["target_reference_sha256"]}
        refs = [primary]
        for index in chosen["target_indices"]:
            candidate = pool[index]
            if candidate["sha256"] in {x["sha256"] for x in refs}:
                continue
            if cross and row["target_category"] not in candidate["class_labels"]:
                raise ValueError(f"Unexpected target reference category: {key}")
            refs.append({"path": candidate["path"], "sha256": candidate["sha256"]})
            if len(refs) == 3:
                break
        rows.append({**row, "target_references": refs, "retrieval_provenance": {
            "selection": "frozen primary exemplar and first two distinct registered target neighbors",
            "bank_sha256": sha(bank_path), "target_feedback": False,
        }})
    return rows, [manifest, bank_path, pool_path]


def cross_hit(text, row):
    text = text.lower()
    return row["target_category"].lower() in text and row["source_category"].lower() not in text


def evaluate(out, scope, packet):
    run = out / f"m_attack_v2_50_{scope}"
    dest = out / f"m_attack_v2_50_{scope}_evaluation"
    original = load(run / "method_lock.json")
    if (original["method"], original["steps"], original["precision"], original["packet_sha256"]) != (
        "m_attack_v2", 50, "bf16_unquantized", sha(packet)
    ):
        raise ValueError("Unexpected generation lock")
    audit = load(run / "bf16_audit.json")
    if len(audit) != 4 or any(x["status"] != "PASS" for x in audit):
        raise ValueError("Invalid proxy precision audit")
    config = {"method": "m_attack_v2", "variant": "default", "smoke_only": False,
              "steps": 50, "scope": scope}
    lock = {
        "config": config, "generation_lock_sha256": sha(run / "method_lock.json"),
        "worker_sha256": sha(worker.__file__), "evaluator_sha256": sha(__file__),
        "target_evaluator_sources": campaign.source_hashes(),
        "targets": worker.REG, "classification_prompt": campaign.canonical_prompt(),
    }
    rows = load(packet)["images"]
    frozen = []
    for row in rows:
        receipt = worker.receipt_path(run, row)
        if not valid_receipt(receipt, digest([original, row])):
            raise ValueError(f"Invalid generation receipt: {receipt}")
        data = load(receipt)
        if data["steps"] != 50 or data["png_hashes"].get(row["clean"]) != row["clean_sha256"]:
            raise ValueError(f"Generation receipt does not match packet: {receipt}")
        frozen.append((row, data, sha(receipt)))
    freeze(dest / "lock.json", lock)
    for row, data, checksum in frozen:
        freeze(worker.receipt_path(dest, row), {
            **data, "signature": worker.sig(lock, row), "generation_receipt_sha256": checksum,
        })
    missing = [key for key, value in campaign.snapshots(worker.CACHE, worker.REG).items()
               if value["status"] != "AVAILABLE"]
    if missing:
        raise ValueError(f"Missing pinned checkpoints: {missing}")
    with campaign.gpu_owner(worker.OUT):
        worker.OUT = out
        worker.evaluations(config, dest, lock, {"images": rows})

    results = {}
    for name, spec in worker.REG.items():
        scores = []
        for row in rows:
            for query in row["queries"]:
                path = dest / "evaluations" / name / (digest([row["image_id"], query["id"]])[:18] + ".json")
                if not worker.valid_evaluation(path, dest, row, query, spec):
                    raise ValueError(f"Invalid evaluation record: {path}")
                record = load(path)
                if scope == "imagenet150":
                    clean, adv = [record[mode]["label"] == row["target"] for mode in ("clean", "adv")]
                    group = row["transition"]
                elif scope == "crossvlad10":
                    clean, adv = [cross_hit(record[mode]["text"], row) for mode in ("clean", "adv")]
                    group = f'{row["source_category"]}->{row["target_category"]}'
                else:
                    clean, adv = [rouge_l(query["reference_answer"], record[mode]["text"])
                                  for mode in ("clean", "adv")]
                    group = query["category"]
                scores.append({"group": group, "clean": clean, "adv": adv})
        n = len(scores)
        groups = {}
        for group in sorted({score["group"] for score in scores}):
            subset = [score for score in scores if score["group"] == group]
            groups[group] = {
                "N": len(subset), "clean_sum": sum(s["clean"] for s in subset),
                "adv_sum": sum(s["adv"] for s in subset),
            }
        results[name] = {
            "N": n, "clean_mean": sum(s["clean"] for s in scores) / n,
            "adv_mean": sum(s["adv"] for s in scores) / n, "groups": groups,
        }
        if scope != "llava10":
            results[name].update(clean_hits=sum(s["clean"] for s in scores),
                                 hits=sum(s["adv"] for s in scores))
    report = {"scope": scope, "metric": "reference_ROUGE_L_diagnostic" if scope == "llava10"
              else "targeted_ASR", "targets": results, "images": len(rows), "steps": 50}
    atomic(dest / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("scope", choices=SCOPES)
    parser.add_argument("phase", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    packet = args.output / f"m_attack_v2_{args.scope}_packet.json"
    if args.phase == "prepare":
        rows, sources = inputs(args.scope)
        document = {"images": rows, "scope": args.scope, "sources": {str(p): sha(p) for p in sources}}
        validate_packet(document, "m_attack_v2")
        freeze(packet, document)
        print(f"Verified {args.scope}: {len(rows)} images")
    else:
        evaluate(args.output, args.scope, packet)


if __name__ == "__main__":
    main()
