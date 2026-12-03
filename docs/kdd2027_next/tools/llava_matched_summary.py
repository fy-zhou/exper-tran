"""Summarize frozen matched-pair diagnostics without running model inference."""
import argparse
import hashlib
import json
import re
from pathlib import Path

COUNT = re.compile(r"\b(one|two|three|four|five|[0-9]+)\s+giraffes?\b", re.I)
NUMBER = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five"}
COLOR = re.compile(r"\b(black|brown|white|tan|gray|grey|golden|beige|red|yellow|cream)\b", re.I)
NEGATION = re.compile(r"\b(no|not|without|neither|unclear|unsure|cannot)\b", re.I)


def fact(dimension, answer):
    response = answer["text"]
    if answer.get("possibly_truncated") or NEGATION.search(response):
        return None
    if dimension == "dog_color":
        values = {v.lower() for v in COLOR.findall(response)}
    elif dimension == "giraffe_count":
        values = {NUMBER.get(v.lower(), v.lower()) for v in COUNT.findall(response)}
    else:
        raise ValueError(f"Unknown diagnostic dimension {dimension}")
    return next(iter(values)) if len(values) == 1 else None


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(run, controls_path):
    plan_path = run / "plan.json"
    plan = read(plan_path)
    controls = read(controls_path)
    if plan["manifest_sha256"] != controls["manifest_sha256"]:
        raise ValueError("Control and attack manifests differ")
    by_case = {(r["case"].replace("/", "_"), r["role"]): r for r in controls["responses"]}
    arms = {}
    for arm in plan["arms"]:
        results = []
        for case in plan["cases"]:
            case_id = case["case"]
            source, target = (by_case[case_id, role] for role in ("source", "target"))
            dimension = case["dimension"]
            source_fact, target_fact = case["source_fact"], case["target_fact"]
            if any(
                control["image_sha256"] != case[role]["clean_sha256"]
                or control["question"] != case["question"]["text"]
                or control["fact"] != expected
                for role, control, expected in (
                    ("source", source, source_fact), ("target", target, target_fact)
                )
            ):
                raise ValueError(f"Mismatched control for {case_id}")
            eligible = fact(dimension, source["answer"]) == source_fact and fact(dimension, target["answer"]) == target_fact
            folder = run / arm / case_id
            if not (folder / "answer.json").exists():
                results.append({"case": case_id, "eligible": eligible, "status": "missing"})
                continue
            receipt = read(folder / "receipt.json")
            evaluation = read(folder / "answer.json")
            png_sha = sha(folder / "adv.png")
            if (
                receipt["status"] != "ATTACK_FROZEN"
                or receipt["target_access"]
                or receipt["steps"] != plan["steps"]
                or not 0 < receipt["linf_png"] <= plan["epsilon"]
                or receipt["png_hashes"][receipt["adv"]] != png_sha
                or evaluation["inputs"]["png_sha256"] != png_sha
                or evaluation["inputs"]["question"] != case["question"]["text"]
            ):
                raise ValueError(f"Invalid frozen provenance for {arm}/{case_id}")
            parsed = fact(dimension, evaluation["answer"])
            results.append({"case": case_id, "eligible": eligible, "status": "scored",
                            "target_fact": target_fact, "parsed_fact": parsed,
                            "hit": parsed == target_fact, "evaluation": evaluation,
                            "surrogate_scores": receipt["option_mean_logprob"],
                            "linf_png": receipt["linf_png"]})
        scored = [r for r in results if r["status"] == "scored"]
        arms[arm] = {"planned": len(results), "scored": len(scored),
                     "raw_hits": sum(r["hit"] for r in scored),
                     "eligible_planned": sum(r["eligible"] for r in results),
                     "eligible_scored": sum(r["eligible"] for r in scored),
                     "eligible_hits": sum(r["eligible"] and r["hit"] for r in scored),
                     "rows": results}
    return {"plan_sha256": sha(plan_path), "controls_sha256": sha(controls_path), "arms": arms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("controls", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, args.controls), indent=2))
