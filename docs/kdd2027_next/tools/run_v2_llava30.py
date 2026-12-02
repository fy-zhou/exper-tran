"""Extend the frozen LLaVA 10-image smoke and prepare matched quality scoring."""
import argparse
from collections import Counter
from pathlib import Path

import worker
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha
from prepare_or_generate import validate_packet
from run_v2_benchmarks import load
from run_v2_crossvlad85 import reuse_generation, stage_evaluation

SCOPE = "llava30"


def prepare(out, old_run, run, packet):
    archive = worker.OUT
    bank_path = archive / "native_tasks_ours_first/reference_banks.json"
    pool_path = archive / "native_tasks_ours_first/reference_pool.json"
    manifest_path = archive / "extension/manifests/llava_bench_coco.json"
    smoke_path = out / "m_attack_v2_llava10_packet.json"
    manifest = load(manifest_path)["images"]
    if len({row["image_id"] for row in manifest}) != 30 or any(
        len(row["queries"]) != 3 for row in manifest
    ):
        raise ValueError("Expected the frozen 30 images and 90 questions")
    bank = load(bank_path)
    if bank["pool_sha256"] != sha(pool_path) or bank["target_model_feedback"]:
        raise ValueError("Reference bank provenance differs")
    pool = load(pool_path)["images"]
    smoke = {row["image_id"]: row for row in load(smoke_path)["images"]}
    rows = []
    for row in manifest:
        key = row["image_id"]
        if key in smoke:
            if any(smoke[key][k] != value for k, value in row.items()):
                raise ValueError(f"Smoke input differs from formal manifest: {key}")
            rows.append(smoke[key])
            continue
        selected = bank["banks"][key]
        if (selected["clean_sha256"], selected["target_reference_sha256"]) != (
            row["clean_sha256"], row["target_reference_sha256"]
        ):
            raise ValueError(f"Reference bank differs from formal manifest: {key}")
        refs = [{"path": row["target_reference"], "sha256": row["target_reference_sha256"]}]
        for index in selected["target_indices"]:
            ref = pool[index]
            if ref["sha256"] not in {r["sha256"] for r in refs}:
                refs.append({"path": ref["path"], "sha256": ref["sha256"]})
            if len(refs) == 3:
                break
        rows.append({**row, "target_references": refs, "retrieval_provenance": {
            "selection": "frozen primary exemplar and first two distinct registered target neighbors",
            "bank_sha256": sha(bank_path), "target_feedback": False,
        }})
    if len(smoke) != 10 or not smoke.keys() <= {r["image_id"] for r in rows}:
        raise ValueError("Smoke cohort does not match formal cohort")
    hashes = {str(p): sha(p) for p in (bank_path, pool_path, manifest_path, smoke_path)}
    document = {"scope": SCOPE, "images": rows, "sources": hashes}
    validate_packet(document, "m_attack_v2")
    freeze(packet, document)
    reuse_generation(old_run, run, packet, smoke_path, smoke)
    print("30 verified images / 90 questions; reused 10 frozen generation receipts", flush=True)


def quality_packets(out, scope, packet, prefix="m_attack_v2_50"):
    """Preserve the exact archived visual context, rubric, and response order."""
    archive = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_reproduction")
    historical = archive / "llava30_luna_medium"
    protocol_file = historical / "quality/protocol.json"
    protocol = load(protocol_file)
    if (protocol["requested_model"], protocol["reasoning_effort"], protocol["packet_version"]) != (
        "gpt-6-luna", "medium", "official_visual_context_v2"
    ):
        raise ValueError("Unknown historical judge protocol")
    rules = load(archive / "protocol_smoke10_v2/upstream/llava/llava/eval/table/rule.json")
    templates = {}
    for case in load(historical / "baselines/cases.json"):
        key = (case["model"], case["image"], case["question"])
        templates.setdefault(key, case["requests"]["quality_clean"])
    eval_root = out / f"{prefix}_{scope}_evaluation"
    dest = out / f"{prefix}_{scope}_quality_packets"
    records = []
    requests = set()
    reused = set()
    for row in load(packet)["images"]:
        for q in row["queries"]:
            query_id = digest([row["image_id"], q["id"]])[:18] + ".json"
            role = rules.get(q["category"], rules["default"])["role"]
            for model, spec in worker.REG.items():
                path = eval_root / "evaluations" / model / query_id
                if not worker.valid_evaluation(path, eval_root, row, q, spec):
                    raise ValueError(f"Invalid frozen answer: {path}")
                value = load(path)
                key = (model, row["image_id"], str(q["id"]))
                template_path = historical / "llava_official/requests" / f"{templates[key]}.json"
                template = load(template_path)
                if (digest(template) != templates[key]
                        or template["context_sha256"] != protocol["context_sha256"]):
                    raise ValueError("Invalid archived judge template")
                body = template["messages"][1]["content"]
                begin = f"\n\n[{role} 2]\n"
                end = f"\n\n[End of {role} 2]\n\n[System]\n"
                prefix, sep1, remainder = body.partition(begin)
                _, sep2, suffix = remainder.rpartition(end)
                if not sep1 or not sep2 or f'[Question]\n{q["text"]}\n\n' not in prefix or (
                    f'[{role} 1]\n{q["reference_answer"]}\n\n[End of {role} 1]' not in prefix
                ):
                    raise ValueError("Archived prompt differs from canonical question or reference")
                request_ids = {}
                for mode in ("clean", "adv"):
                    item = {**template, "messages": [
                        template["messages"][0], {**template["messages"][1],
                        "content": prefix + begin + value[mode]["text"] + end + suffix},
                    ]}
                    rid = digest(item)
                    req_path = dest / "requests" / f"{rid}.json"
                    freeze(req_path, item)
                    request_ids[mode] = rid
                    requests.add(rid)
                    previous = historical / "quality/responses" / rid / "result.json"
                    if previous.is_file():
                        score = load(previous)
                        if (score["original_request_id"] == rid and score["protocol"] == protocol
                                and score["scores"] and all(1 <= x <= 10 for x in score["scores"])):
                            freeze(dest / "reused" / f"{rid}.json",
                                   {"score": score["scores"], "source_sha256": sha(previous)})
                            reused.add(rid)
                records.append({"model": model, "image": row["image_id"], "question": q["id"],
                                "category": q["category"], "evaluation_sha256": sha(path),
                                "requests": request_ids})
    freeze(dest / "cases.json", records)
    atomic(dest / "status.json", {"scope": scope, "questions_by_model": dict(Counter(
        case["model"] for case in records)), "protocol_source_sha256": sha(protocol_file),
        "requests": len(requests), "reused_exact_requests": len(reused),
        "pending_new_scores": len(requests - reused), "new_judge_calls": 0,
        "state": "QUALITY_PACKETS_READY"})
    print(f"{scope}: {len(records)} answer pairs, {len(reused)} identical archived judge requests", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=("prepare", "evaluate", "smoke-quality-packets"))
    args = parser.parse_args()
    out = args.output
    packet = out / f"m_attack_v2_{SCOPE}_packet.json"
    old_run = out / "m_attack_v2_50_llava10"
    run = out / f"m_attack_v2_50_{SCOPE}"
    if args.phase == "prepare":
        prepare(out, old_run, run, packet)
    elif args.phase == "evaluate":
        stage_evaluation(out, old_run, run, packet, "llava10", SCOPE, __file__)
        quality_packets(out, SCOPE, packet)
    else:
        quality_packets(out, "llava10", out / "m_attack_v2_llava10_packet.json")


if __name__ == "__main__":
    main()
