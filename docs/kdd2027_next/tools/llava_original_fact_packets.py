"""Prepare a blinded three-condition factual audit on the original Gemma cohort."""
import argparse
import json
import random
from pathlib import Path

from primary_ml_cka.baselines.protocol import digest, freeze, sha

TARGET = "Gemma 4 31B-it"
RUBRIC = {
    "specific_fact": "Record each asserted target-specific fact supported by the supplied captions.",
    "fact_type": ["identity", "attribute", "count", "position", "relationship", "reasoning"],
    "question_alignment": ["answers_original_question", "describes_replacement_scene", "no_supported_answer"],
    "caveats": "Record unsupported or contradictory assertions separately. A negated premise, refusal, or vague description is not positive evidence for the requested fact.",
    "caption_gap": "Mark unclear when captions do not resolve the required detail. Do not infer that an omitted detail is absent.",
}


def load_frozen_answers(path):
    answers = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["method"] == "ours" and row["target"] == TARGET:
            key = row["image_id"], str(row["query"]["id"])
            if key in answers:
                raise ValueError(f"Duplicate archived answer {key}")
            answers[key] = row
    if len(answers) != 90:
        raise ValueError("Expected 90 archived Gemma question pairs")
    return answers


def build(run, archive, output):
    plan_path = run / "plan.json"
    frozen_path = archive / "clean_adv_answers.jsonl"
    plan = json.loads(plan_path.read_bytes())
    archived = load_frozen_answers(frozen_path)
    rubric_sha = digest(RUBRIC)
    records, keys, missing = [], [], []
    for case in plan["cases"]:
        q = case["question_id"]
        source = archived[case["source_image"], q]
        if source["query"]["text"] != case["question"] or source["query"]["category"] != case["category"]:
            raise ValueError(f"Archived question changed for {q}")
        positive_path = run / "responses" / f"{q}.json"
        if not positive_path.exists():
            missing.append(q)
            continue
        positive = json.loads(positive_path.read_bytes())
        if positive["inputs"] != case:
            raise ValueError(f"True-target response provenance changed for {q}")
        for role, answer in (("clean", source["clean"]), ("perturbed", source["adv"]), ("true_target", positive["response"])):
            packet_id = digest([rubric_sha, q, role, answer])[:24]
            record = {"packet_id": packet_id, "question": case["question"],
                      "target_captions": case["target_captions"], "candidate": answer["text"],
                      "truncated": answer["possibly_truncated"]}
            keys.append({"packet_id": packet_id, "question_id": q, "category": case["category"],
                         "role": role, "source_image": case["source_image"], "target_image": case["target_image_id"],
                         "answer_sha256": digest(answer), "packet_sha256": digest(record)})
            records.append(record)
    if missing:
        print(f"Ready {len(archived) - len(missing)}/90 complete triplets. Waiting for original true-target controls.")
        return False
    if len(records) != 270 or len({r["packet_id"] for r in records}) != 270:
        raise ValueError("Expected 270 distinct review packets")
    random.Random(42).shuffle(records)
    freeze(output / "review_packets.json", {"rubric": RUBRIC, "entries": records})
    freeze(output / "private_key.json", {"plan_sha256": sha(plan_path), "archived_answers_sha256": sha(frozen_path),
                                        "rubric_sha256": rubric_sha, "entries": keys})
    print("Prepared 270 blinded review packets")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if build(args.run, args.archive, args.output) else 2)
