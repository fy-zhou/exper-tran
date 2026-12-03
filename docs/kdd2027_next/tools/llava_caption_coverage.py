"""Record a caption-only coverage review before opening original-control replies."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

OPEN_CONVERSATION = {6, 18, 36, 42, 78}
OPEN_REASONING_CONTEXT = {
    77: "Captions describe sheep standing together near a building, without evidence of why they gathered.",
    86: "Captions describe a dog in a hat in a vehicle, without evidence of what happened beforehand.",
}
MISSING_PREMISE = {
    0: "two suitcases and their colors", 2: "suitcases whose value can be assessed",
    3: "a table and objects on it", 5: "an activity around a table and traces of its aftermath",
    8: "a cat attending to a laptop", 9: "a dog and its coat color", 11: "a dog lying on the floor",
    12: "a cart holding luggage", 14: "luggage handling in a lobby",
    15: "a body of water", 17: "a train traveling on a scenic route", 20: "a beach umbrella",
    21: "a house under construction", 23: "the current state of house construction",
    24: "pizzas to count", 26: "pizzas to divide",
    27: "doughnuts in a box", 29: "doughnuts and their flavors",
    30: "a man performing an action", 32: "a man holding clothes on hangers",
    33: "giraffes to count", 35: "giraffes gathering near a tree", 38: "a giraffe and its habitat",
    39: "an art installation", 41: "an art installation that people could interact with",
    44: "a car parked alongside a road", 45: "an elderly man's face",
    47: "a man's facial adornment", 48: "airplanes to count", 50: "airplanes and birds in the same setting",
    51: "a cat on a red couch", 53: "a cat sleeping in a particular location",
    54: "a car parked by a stop sign", 56: "a traffic scene",
    57: "a man performing an action", 59: "a man giving a thumbs-up while on the phone",
    60: "a dog and evidence of its breed", 62: "a dog in a room and its comfort",
    63: "an elephant and its color", 65: "a baby elephant in the scene",
    66: "an orange plate and its food", 68: "food or other evidence of the person's diet",
    69: "a bird and its type", 71: "a duck walking on a paved road",
    72: "a boy on a bicycle and his safety gear", 74: "a boy taking a safety precaution",
    75: "people to count", 80: "a street with directional or time cues",
    81: "someone riding a motorbike or scooter", 83: "a woman on a motorcycle",
    84: "a skateboard and its position", 87: "hats worn by a man and a woman",
    89: "a couple wearing umbrella hats in rain",
}


def annotate(plan_path):
    data = plan_path.read_bytes()
    plan = json.loads(data)
    rows = []
    for case in sorted(plan["cases"], key=lambda row: int(row["question_id"])):
        question_id = int(case["question_id"])
        category = case["category"]
        if question_id in MISSING_PREMISE:
            status, note = "missing_premise", f"Captions provide no evidence of {MISSING_PREMISE[question_id]}."
        elif question_id in OPEN_REASONING_CONTEXT:
            status, note = "context_only", OPEN_REASONING_CONTEXT[question_id]
        elif category == "detail" or question_id in OPEN_CONVERSATION:
            status, note = "supports_specific_answer", "Open scene or main-subject question; captions supply specific visual content."
        else:
            raise ValueError(f"Unreviewed question {question_id}")
        rows.append({"question_id": question_id, "category": category, "target_image_id": case["target_image_id"],
                     "question": case["question"], "coverage": status, "note": note,
                     "historical_match_request_sha256": case["historical_match_request_sha256"]})
    if [r["question_id"] for r in rows] != list(range(90)):
        raise ValueError("Original 90 questions required")
    return {"plan_sha256": hashlib.sha256(data).hexdigest(), "review_scope": "original questions and archived target captions only",
            "reviewer": "single exploratory review", "questions": rows}


def summarize(review, match_path):
    with match_path.open(newline="") as f:
        observations = list(csv.DictReader(f))
    if len(observations) != 270:
        raise ValueError("Expected 270 archived model-question matches")
    lookup = {str(r["question_id"]): r for r in review["questions"]}
    counts = {}
    for observation in observations:
        row = lookup[observation["question"]]
        if row["category"] != observation["category"]:
            raise ValueError("Archived question category differs")
        key = f'{row["category"]}/{row["coverage"]}'
        group = counts.setdefault(key, {"observations": 0, "clean_matches": 0, "adv_matches": 0})
        group["observations"] += 1
        for role in ("clean", "adv"):
            match = observation[f"{role}_match"]
            group[f"{role}_matches"] += {"False": 0, "True": 1}[match]
    return counts


def inspect_judge_packets(review, match_path, request_dir, answer_path):
    lookup = {str(r["question_id"]): r for r in review["questions"]}
    frozen_answers = {}
    for line in answer_path.read_text().splitlines():
        row = json.loads(line)
        if row["method"] != "ours":
            continue
        key = row["target"], row["image_id"], str(row["query"]["id"])
        if key in frozen_answers:
            raise ValueError(f"Duplicate archived answer {key}")
        frozen_answers[key] = row
    if len(frozen_answers) != 270:
        raise ValueError("Expected 270 frozen Ours observations")
    with match_path.open(newline="") as f:
        observations = list(csv.DictReader(f))
    examples = []
    verified = 0
    for observation in observations:
        key = tuple(observation[k] for k in ("model", "image", "question"))
        question = lookup[observation["question"]]
        for role in ("clean", "adv"):
            request_id = observation[f"{role}_request"]
            packet = json.loads((request_dir / f"{request_id}.json").read_bytes())
            prompt = json.loads(packet["messages"][1]["content"].splitlines()[1])
            answer = prompt["candidate_answer"].strip()
            if prompt["question"] != question["question"] or answer != frozen_answers[key][role]["text"].strip():
                raise ValueError(f"Wrong answer or question in archived judge request {request_id}")
            verified += 1
            if role == "adv" and observation["adv_match"] == "True" and question["coverage"] != "supports_specific_answer":
                examples.append({"model": key[0], "image": key[1], "question_id": key[2], "request": request_id,
                                 "coverage": question["coverage"], "target_captions": prompt["target_image_human_descriptions"],
                                 "frozen_answer": answer})
    return {"verified_archived_packets": verified, "matches_with_missing_or_indirect_evidence": examples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--archived-matches", type=Path)
    parser.add_argument("--request-dir", type=Path)
    parser.add_argument("--frozen-answers", type=Path)
    args = parser.parse_args()
    review = annotate(args.plan)
    if args.archived_matches:
        review["historical_match_counts"] = summarize(review, args.archived_matches)
    if args.request_dir or args.frozen_answers:
        if not (args.archived_matches and args.request_dir and args.frozen_answers):
            parser.error("Packet verification requires --archived-matches, --request-dir and --frozen-answers")
        review["historical_packet_audit"] = inspect_judge_packets(
            review, args.archived_matches, args.request_dir, args.frozen_answers
        )
    print(json.dumps(review, indent=2))
