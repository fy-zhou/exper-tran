"""Score frozen quality packets with the archived subscription-CLI protocol."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time

from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha

PARENT = Path("/home/ubuntu/exper-tran-kdd2027")
JUDGE = PARENT / "scripts/kdd2027/protocol_smoke10/judge_cli.py"
ARCHIVE = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_reproduction/llava30_luna_medium")


def load(path):
    return json.loads(path.read_text())


def accepted(scores):
    return isinstance(scores, list) and len(scores) == 2 and all(
        type(x) in (int, float) and 1 <= x <= 10 for x in scores
    )


def aggregate(folder, cases, scores, protocol, *, expected_targets=3, expected_questions=90):
    targets = {}
    for target in sorted({r["model"] for r in cases}):
        records = [r for r in cases if r["model"] == target]
        if len(records) != len({r["question"] for r in records}) or len(records) != expected_questions:
            raise ValueError("Expected the declared number of distinct benchmark questions for every target")
        groups = {}
        for category in ["all", *sorted({r["category"] for r in records})]:
            relevant = [r for r in records if category == "all" or r["category"] == category]
            paired = [r for r in relevant if set(r["requests"].values()) <= scores.keys()]
            results = {"N": len(relevant), "scored_pairs": len(paired)}
            if len(paired) == len(relevant):
                for mode in ("clean", "adv"):
                    values = [scores[r["requests"][mode]] for r in paired]
                    results[mode] = 100 * sum(b for a, b in values) / sum(a for a, b in values)
                results["drop_points"] = results["clean"] - results["adv"]
                results["relative_decline_percent"] = 100 * results["drop_points"] / results["clean"]
            groups[category] = results
        targets[target] = {**groups["all"], "categories": groups}
    complete = len(targets) == expected_targets and all(r["scored_pairs"] == expected_questions for r in targets.values())
    result = {"complete": complete, "targets": targets, "comparison": "historical_matched_rubric",
              "historical_GPT4": False, "protocol": protocol}
    atomic(folder / "quality_progress.json", result)
    if complete:
        freeze(folder / "official_quality_summary.json", result)
    return complete


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packets", type=Path)
    p.add_argument("--deadline-utc-epoch", type=float, required=True)
    p.add_argument("--authorized-luna-medium", action="store_true")
    a = p.parse_args()
    if not a.authorized_luna_medium:
        p.error("This run requires explicit authorization for new subscription-CLI judge requests.")
    folder = a.packets.resolve()
    old_protocol = load(ARCHIVE / "quality/protocol.json")
    if sha(JUDGE) != old_protocol["source_sha256"]:
        raise ValueError("Historical judge implementation differs from its archive")
    import os

    os.environ["KDD_LLAVA_LUNA_MEDIUM"] = "1"
    sys.path.insert(0, str(JUDGE.parent))
    import judge_cli as cli

    cases = load(folder / "cases.json")
    requests = sorted({rid for r in cases for rid in r["requests"].values()})
    context = ARCHIVE / "llava_context_v2.json"
    if sha(context) != old_protocol["context_sha256"]:
        raise ValueError("Historical caption/box context differs")
    with (folder / "judge_owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (folder / "llava_official").mkdir(exist_ok=True)
        request_path = folder / "llava_official/requests"
        if not request_path.exists():
            request_path.symlink_to(folder / "requests", target_is_directory=True)
        if request_path.resolve() != (folder / "requests").resolve():
            raise ValueError("Unexpected request directory")
        context_copy = folder / context.name
        if not context_copy.exists():
            shutil.copyfile(context, context_copy)
        if sha(context_copy) != sha(context):
            raise ValueError("Local quality context differs")
        cli.OUT = folder
        cli.ROOT = folder / "judge"
        if (cli.MODEL, cli.EFFORT) != ("gpt-6-luna", "medium"):
            raise ValueError("Unexpected subscription model or reasoning effort")
        protocol = cli.preflight()
        scores = {}
        remaining = []
        for rid in requests:
            source = folder / "requests" / f"{rid}.json"
            if digest(load(source)) != rid:
                raise ValueError(f"Request changed: {rid}")
            prior = folder / "reused" / f"{rid}.json"
            if prior.is_file():
                reused = load(prior)
                old = ARCHIVE / "quality/responses" / rid / "result.json"
                if sha(old) != reused["source_sha256"] or not accepted(reused["score"]):
                    raise ValueError(f"Invalid archived score: {rid}")
                scores[rid] = reused["score"]
            else:
                saved = cli.ROOT / "responses" / rid / "result.json"
                if saved.is_file():
                    record = cli.run_one(rid, protocol)
                    if accepted(record["scores"]):
                        scores[rid] = record["scores"]
                else:
                    remaining.append(rid)
        aggregate(folder, cases, scores, protocol)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for offset in range(0, len(remaining), 2):
                if a.deadline_utc_epoch - time.time() < 650:
                    break
                jobs = [(rid, pool.submit(cli.run_one, rid, protocol)) for rid in remaining[offset:offset + 2]]
                failure = False
                for rid, job in jobs:
                    try:
                        value = job.result()
                    except Exception as exc:
                        atomic(folder / "judge_failure.json", {"request_id": rid, "error": str(exc)})
                        failure = True
                        continue
                    if accepted(value["scores"]):
                        scores[rid] = value["scores"]
                aggregate(folder, cases, scores, protocol)
                if failure:
                    break
        return 0 if aggregate(folder, cases, scores, protocol) else 2


if __name__ == "__main__":
    raise SystemExit(main())
