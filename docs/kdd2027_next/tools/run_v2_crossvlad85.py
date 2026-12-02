"""Extend the frozen ten-image CrossVLAD run to the formal 85-image cohort."""
import argparse
from collections import Counter
from pathlib import Path

import worker
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt
from prepare_or_generate import validate_packet
from run_v2_benchmarks import cross_hit, load

SCOPE = "crossvlad85"
TOOLS = Path(__file__).resolve().parent
PREPARED = TOOLS.parents[2] / "scripts/kdd2027/prepared"


def prepare(out, old_run, run, packet):
    source = worker.OUT / "crossvlad85"
    paths = {
        "manifest": source / "crossvlad_manifest.json",
        "banks": source / "reference_banks.json",
        "pool": source / "reference_pool.json",
        "smoke_packet": out / "m_attack_v2_crossvlad10_packet.json",
        "smoke_lock": old_run / "method_lock.json",
    }
    cohorts = load(paths["manifest"])["images"]
    bank = load(paths["banks"])
    if bank["pool_sha256"] != sha(paths["pool"]) or bank["target_feedback"]:
        raise ValueError("Invalid CrossVLAD reference provenance")
    pool = load(paths["pool"])["images"]
    smoke = {r["image_id"]: r for r in load(paths["smoke_packet"])["images"]}
    counts = Counter((r["source_category"], r["target_category"]) for r in cohorts)
    if len({r["image_id"] for r in cohorts}) != 85 or sorted(counts.values()) != [17] * 5:
        raise ValueError("Invalid formal 85-image cohort")

    rows = []
    for row in cohorts:
        key = row["image_id"]
        if key in smoke:
            prior = smoke[key]
            if any(prior[k] != value for k, value in row.items() if k != "clean"):
                raise ValueError(f"Scientific input changed for {key}")
            if sha(row["clean"]) != row["clean_sha256"]:
                raise ValueError(f"Formal clean PNG changed for {key}")
            rows.append(prior)
            continue
        refs = [{"path": row["target_reference"], "sha256": row["target_reference_sha256"]}]
        for index in bank["banks"][key]["target_indices"]:
            candidate = pool[index]
            if row["target_category"] not in candidate["class_labels"]:
                raise ValueError(f"Unexpected reference category for {key}")
            if candidate["sha256"] not in {r["sha256"] for r in refs}:
                refs.append({"path": candidate["path"], "sha256": candidate["sha256"]})
            if len(refs) == 3:
                break
        rows.append({
            **row, "target_references": refs,
            "retrieval_provenance": {
                "selection": "frozen primary exemplar and first two distinct registered target neighbors",
                "bank_sha256": sha(paths["banks"]), "target_feedback": False,
            },
        })
    if len(smoke) != 10 or not smoke.keys() <= {r["image_id"] for r in rows}:
        raise ValueError("Frozen smoke cohort differs")
    data = {"scope": SCOPE, "images": rows, "sources": {k: sha(p) for k, p in paths.items()}}
    validate_packet(data, "m_attack_v2")
    freeze(packet, data)

    reuse_generation(old_run, run, packet, paths["smoke_packet"], smoke)
    print("85 verified inputs; reused 10 frozen generation receipts", flush=True)


def reuse_generation(old_run, run, packet, smoke_packet, smoke):
    old_lock = load(old_run / "method_lock.json")
    if (old_lock["packet_sha256"] != sha(smoke_packet) or old_lock["steps"] != 50
            or old_lock["precision"] != "bf16_unquantized"
            or any(sha(PREPARED / f) != h for f, h in old_lock["adapter_sources"].items())):
        raise ValueError("Smoke attack settings differ")
    new_lock = {**old_lock, "packet_sha256": sha(packet)}
    audits = load(old_run / "bf16_audit.json")
    if len(audits) != 4 or any(a["status"] != "PASS" for a in audits):
        raise ValueError("Smoke proxy precision audit failed")
    freeze(run / "method_lock.json", new_lock)
    for row in smoke.values():
        previous = worker.receipt_path(old_run, row)
        if not valid_receipt(previous, digest([old_lock, row])):
            raise ValueError(f"Invalid smoke receipt: {previous}")
        path = worker.receipt_path(run, row)
        freeze(path, {**load(previous), "signature": digest([new_lock, row]),
                      "reused_generation_receipt_sha256": sha(previous)})


def stage_evaluation(out, old_run, run, packet, smoke_scope, scope, evaluator):
    rows = load(packet)["images"]
    original = load(run / "method_lock.json")
    if original["packet_sha256"] != sha(packet) or original["steps"] != 50:
        raise ValueError("Invalid formal generation lock")
    audits = load(run / "bf16_audit.json")
    if len(audits) != 4 or any(a["status"] != "PASS" for a in audits):
        raise ValueError("Formal proxy precision audit failed")
    old_eval = out / f"m_attack_v2_50_{smoke_scope}_evaluation"
    dest = out / f"m_attack_v2_50_{scope}_evaluation"
    old_lock = load(old_eval / "lock.json")
    if (old_lock["targets"] != worker.REG or old_lock["worker_sha256"] != sha(worker.__file__)
            or old_lock["target_evaluator_sources"] != campaign.source_hashes()
            or old_lock["generation_lock_sha256"] != sha(old_run / "method_lock.json")):
        raise ValueError("Smoke evaluation protocol differs")
    config = {**old_lock["config"], "scope": scope}
    lock = {**old_lock, "config": config, "generation_lock_sha256": sha(run / "method_lock.json"),
            "smoke_parent_sha256": sha(old_eval / "lock.json"), "evaluator_sha256": sha(evaluator),
            "stage_source_sha256": sha(__file__)}
    freeze(dest / "lock.json", lock)
    for row in rows:
        receipt = worker.receipt_path(run, row)
        if not valid_receipt(receipt, digest([original, row])):
            raise ValueError(f"Invalid formal receipt: {receipt}")
        generation = load(receipt)
        linked = worker.receipt_path(dest, row)
        freeze(linked, {**generation, "signature": worker.sig(lock, row),
                        "generation_receipt_sha256": sha(receipt)})
        if "reused_generation_receipt_sha256" not in generation:
            continue
        old_link = worker.receipt_path(old_eval, row)
        if (not valid_receipt(old_link, worker.sig(old_lock, row))
                or load(old_link)["png_hashes"] != generation["png_hashes"]):
            raise ValueError(f"Smoke evaluation image mismatch: {row['image_id']}")
        for query in row["queries"]:
            key = digest([row["image_id"], query["id"]])[:18] + ".json"
            for target, spec in worker.REG.items():
                record = old_eval / "evaluations" / target / key
                if not worker.valid_evaluation(record, old_eval, row, query, spec):
                    raise ValueError(f"Invalid smoke evaluation: {record}")
                freeze(dest / "evaluations" / target / key,
                       {**load(record), "receipt_sha256": sha(linked),
                        "reused_evaluation_sha256": sha(record)})

    with campaign.gpu_owner(worker.OUT):
        worker.OUT = out
        worker.evaluations(config, dest, lock, {"images": rows})

    return dest, rows


def evaluate(out, old_run, run, packet):
    dest, rows = stage_evaluation(out, old_run, run, packet, "crossvlad10", SCOPE, __file__)
    results = {}
    for target, spec in worker.REG.items():
        groups = {}
        for row in rows:
            query, = row["queries"]
            key = digest([row["image_id"], query["id"]])[:18] + ".json"
            record = dest / "evaluations" / target / key
            if not worker.valid_evaluation(record, dest, row, query, spec):
                raise ValueError(f"Invalid formal evaluation: {record}")
            value = load(record)
            direction = f'{row["source_category"]}->{row["target_category"]}'
            group = groups.setdefault(direction, {"N": 0, "hits": 0, "clean_hits": 0})
            group["N"] += 1
            group["hits"] += cross_hit(value["adv"]["text"], row)
            group["clean_hits"] += cross_hit(value["clean"]["text"], row)
        totals = {k: sum(g[k] for g in groups.values()) for k in ("N", "hits", "clean_hits")}
        results[target] = {**totals, "ASR": totals["hits"] / totals["N"], "directions": groups}
    atomic(dest / "summary.json", {"scope": SCOPE, "metric": "targeted_ASR",
                                   "targets": results, "images": 85, "steps": 50,
                                   "reused_smoke_images": 10})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    out = args.output
    old_run = out / "m_attack_v2_50_crossvlad10"
    run = out / f"m_attack_v2_50_{SCOPE}"
    packet = out / f"m_attack_v2_{SCOPE}_packet.json"
    (prepare if args.phase == "prepare" else evaluate)(out, old_run, run, packet)


if __name__ == "__main__":
    main()
