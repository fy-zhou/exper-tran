"""Answer all original Gemma LLaVA questions on their frozen target-reference images."""
import argparse
import json
from pathlib import Path

import torch

import worker
from llava_frozen_geometry import ARCHIVE, BASE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import freeze, sha
from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
from primary_ml_cka.models.backends.transformers_backend import load_processor

TARGET = "Gemma 4 31B-it"
RUN = OUT / "archived_true_target_gemma_v1"


def prepare(archived_lock):
    context = BASE / "llava_context_v2.json"
    case_path = BASE / "cases.json"
    archive_cases = {(row["image"], str(row["question"])): row for row in read(case_path)
                     if row["model"] == TARGET}
    rows = read(archived_lock)["manifest"]["images"]
    cases = []
    for row in rows:
        path = Path(row["target_reference"])
        target_id = str(int(path.stem))
        if sha(path) != row["target_reference_sha256"]:
            raise ValueError(f"Archived reference image changed: {target_id}")
        for q in row["queries"]:
            record = archive_cases[row["image_id"], str(q["id"])]
            if record["target_image_id"] != int(target_id) or record["category"] != q["category"]:
                raise ValueError(f"Disagreement with original evaluated mapping for {q['id']}")
            request_id = record["requests"]["match_clean"]
            request = BASE / "llava_official" / "requests" / f"{request_id}.json"
            packet = read(request)
            prompt = json.loads(packet["messages"][1]["content"].split("\n")[1])
            if packet["metric"] != "match" or prompt["question"] != q["text"]:
                raise ValueError(f"Archived judge evidence changed for {q['id']}")
            cases.append({"source_image": row["image_id"], "question": q["text"], "question_id": str(q["id"]),
                          "category": q["category"], "target_image_id": target_id, "target_path": str(path),
                          "target_sha256": row["target_reference_sha256"], "target_captions": prompt["target_image_human_descriptions"],
                          "historical_match_request": request_id, "historical_match_request_sha256": sha(request)})
    if len(rows) != 30 or len(cases) != 90 or len({r["question_id"] for r in cases}) != 90:
        raise ValueError("Expected all 90 original questions and 30 original pairs")
    plan = {"archive_lock_sha256": sha(archived_lock), "driver_sha256": sha(__file__), "context_sha256": sha(context),
            "original_cases_sha256": sha(case_path), "worker_sha256": sha(worker.__file__),
            "target": worker.REG[TARGET], "max_new_tokens": 1024, "cases": cases}
    freeze(RUN / "plan.json", plan)
    return plan


def evaluate(plan):
    pending = []
    for row in plan["cases"]:
        result = RUN / "responses" / f'{row["question_id"]}.json'
        if result.exists():
            if read(result)["inputs"] != row:
                raise ValueError("Existing positive control has different provenance")
        else:
            pending.append((row, result))
    if not pending:
        return
    spec = plan["target"]
    cache = Path("/ephemeral/kdd2027/hf-cache/hub")
    snapshot = Path(campaign.snapshots(cache, {TARGET: spec})[TARGET]["path"])
    with campaign.gpu_owner(ARCHIVE):
        processor = load_processor(snapshot)
        model = load_target_for_generation(snapshot, torch.device("cuda"), precision="bf16")
        if not (RUN / "audit.json").exists():
            freeze(RUN / "audit.json", audit_model(model, spec, "archived_true_target_control"))
        for row, result in pending:
            if sha(row["target_path"]) != row["target_sha256"]:
                raise ValueError("True-target image changed after preflight")
            response = worker.generate(model, processor, row["target_path"], row["question"], plan["max_new_tokens"])
            freeze(result, {"inputs": row, "response": response})
            print(row["question_id"], row["target_image_id"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "evaluate"))
    parser.add_argument("archive_lock", type=Path)
    args = parser.parse_args()
    plan = prepare(args.archive_lock)
    if args.phase == "evaluate":
        evaluate(plan)
    else:
        print(f'Validated {len(plan["cases"])} original question/true-target pairings')
