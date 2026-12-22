"""Prepare original-rubric LLaVA score packets, reusing identical judge requests."""
import argparse
import csv
import sys

import judge_direct8_llava as judge
from evaluate_warm_starts import ARMS, FAMILY
from frozen_pixels import OUT, read
from primary_ml_cka.baselines.protocol import sha
from warm_start_budgets import ROOT, RUN, cohort


def quality_packets(split, levels):
    judge.RUN = RUN / "quality_input" / split / str(levels)
    judge.DEST = RUN / "quality" / split / str(levels)
    judge.METHODS = set(ARMS)
    rows = cohort("llava", split)
    allowed = {(r["image_id"], str(q["id"])) for r in rows for q in r["queries"]}
    for model, family in FAMILY.items():
        incoming = RUN / "evaluation" / family / "llava" / str(levels)
        outgoing = judge.RUN / "evaluation" / family / "llava"
        for arm in ARMS:
            (outgoing / arm).mkdir(parents=True, exist_ok=True)
            observed = set()
            for path in (incoming / arm).glob("*.json"):
                record = read(path)["inputs"]
                key = (record["image_id"], str(record["query"]["id"]))
                if key in allowed:
                    if key in observed or record["target"]["family"] != family:
                        raise ValueError(f"Invalid LLaVA answer {path}: {model}")
                    observed.add(key)
                    link = outgoing / arm / path.name
                    if not link.exists():
                        link.symlink_to(path)
                    if link.resolve() != path.resolve():
                        raise ValueError(f"Changed judge source link: {link}")
            if observed != allowed:
                raise ValueError(f"Incomplete LLaVA packet input: {family}, {arm}")
    judge.prepare(expected_questions=len(allowed))
    return len(allowed)


def offline_summary(count):
    sys.path.insert(0, str(ROOT / "docs/kdd2027_next/tools"))
    from score_closeout_llava import accepted, aggregate

    protocol = read(judge.ARCHIVE / "quality/protocol.json")
    cases = read(judge.DEST / "cases.json")
    scores = {}
    for rid in {rid for row in cases for rid in row["requests"].values()}:
        prior = judge.DEST / "reused" / f"{rid}.json"
        if prior.exists():
            data = read(prior)
            if sha(judge.ARCHIVE / "quality/responses" / rid / "result.json") != data["source_sha256"]:
                raise ValueError(f"Changed archived rubric response {rid}")
            if accepted(data["score"]):
                scores[rid] = data["score"]
        else:
            exact = OUT / "direct8/llava_luna_medium/judge/responses" / rid / "result.json"
            if exact.is_file():
                result = read(exact)
                request = judge.DEST / "llava_official/requests" / f"{rid}.json"
                if (result["protocol"] == protocol and result["original_request_id"] == rid
                        and result["original_request_sha256"] == sha(request)
                        and result["trace_sha256"] == sha(exact.parent / "stdout.jsonl")
                        and accepted(result["scores"])):
                    scores[rid] = result["scores"]
    for arm in ARMS:
        aggregate(judge.DEST / "methods" / arm, [r for r in cases if r["method"] == arm], scores, protocol,
                  expected_questions=count)
    total = len({request for row in cases for request in row["requests"].values()})
    print(f"Archived score reuse: {len(scores)}/{total} unique requests", flush=True)


def score_table(split):
    table = []
    for budget in (8, 16):
        for arm in ARMS:
            path = RUN / "quality" / split / str(budget) / "scored_methods" / arm / "official_quality_summary.json"
            result = read(path)
            if not result["complete"] or set(result["targets"]) != set(FAMILY):
                raise ValueError(f"Incomplete warm-start scores: {path}")
            for model, scored in result["targets"].items():
                for category, row in scored["categories"].items():
                    table.append({"budget": budget, "arm": arm, "target": model, "category": category,
                                  "judge": result["protocol"]["requested_model"],
                                  "effort": result["protocol"]["reasoning_effort"], **row})
    dest = RUN / f"llava_quality_{split}.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("smoke", "full"))
    parser.add_argument("--authorized-luna-medium", action="store_true")
    args = parser.parse_args()
    for levels in (8, 16):
        count = quality_packets(args.split, levels)
        if args.authorized_luna_medium:
            reusable = [
                OUT / "direct8/llava_luna_medium/judge",
                OUT / "luna_low_baseline_tables_8/quality/judge",
                OUT / "luna_low_ours_8/quality/judge",
                OUT / "luna_low_complete_tables_16/quality/judge",
            ]
            reusable.extend(
                RUN / "quality" / previous / str(budget) / "judge"
                for previous in ("smoke", "full") for budget in (8, 16)
                if previous != args.split or budget != levels
            )
            judge.run(reuse_roots=reusable, expected_questions=count, summary_directory="scored_methods")
        else:
            offline_summary(count)
    if args.authorized_luna_medium:
        score_table(args.split)
