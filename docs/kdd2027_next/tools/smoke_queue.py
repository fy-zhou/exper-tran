"""Run registered engineering jobs and report replacement candidates by task."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

DOC = Path(__file__).resolve().parents[1]
REPO = DOC.parents[1]
ROOT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")
CACHE = Path("/ephemeral/kdd2027-next")
PYTHON = Path("/home/ubuntu/exper-tran/.venv-a100/bin/python")


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(data, indent=2) + "\n")
    part.replace(path)


def selection(matrix, evidence):
    result = {}
    terminal = {"NONQUALIFYING", "INCOMPATIBLE", "OVER_BUDGET", "BLOCKED"}
    for task, candidates in matrix["tasks"].items():
        measured = evidence.get(task, {})
        admitted = [m for m in candidates if measured.get(m) == "DEVELOPMENT_PASS"]
        eligible = [m for m in candidates if m not in admitted and measured.get(m) not in terminal]
        result[task] = {"qualified_count": len(admitted), "qualified": admitted,
                        "remaining_slots": max(0, matrix["target_per_task"] - len(admitted)),
                        "next_audited_candidates": eligible}
    return result


def run():
    matrix = load(DOC / "data/smoke_queue_candidates.json")
    ROOT.mkdir(exist_ok=True)
    state_path = ROOT / "smoke_queue_state.json"
    jobs = {
        "anyattack": {
            "engineering": "PASS" if (ROOT / "anyattack_engineering/bf16_audit.json").exists() else "MISSING",
            "effect": "NONQUALIFYING",
            "scope": "30-pair exploratory same-encoder COCO diagnostic",
        },
        "craft": {
            "engineering": "CLEAN_LOADER_PASS" if (ROOT / "craft_load_smoke/results.json").exists() else "MISSING",
            "effect": "BLOCKED",
            "reason": "CRAFT generation profile and disjoint development annotations are not validated",
        },
        "mpcattack": {"engineering": "BLOCKED", "reason": "Native objective and family-compatible BF16 profile not yet validated"},
        "v_attack": {"engineering": "BLOCKED", "reason": "Training asset and concept protocol parity unverified"},
        "iau_foa": {"engineering": "HISTORICAL_PILOT", "reason": "Source terms and proxy contract unresolved"},
        "chain_of_attack": {"engineering": "BLOCKED", "reason": "Reference-text route and local scorer unvalidated"},
        "advdiffvlm": {"engineering": "SEPARATE_TRACK", "reason": "Native unrestricted perturbation budget"},
    }
    evidence = {task: {"anyattack": "NONQUALIFYING"} for task in matrix["tasks"]}
    state = {"status": "RUNNING", "engineering": jobs, "formal": selection(matrix, evidence),
             "updated": time.time()}
    save(state_path, state)
    v2 = ROOT / "m_attack_v2_engineering"
    command = [
        "bash", str(DOC / "tools/run_v2_engineering.sh"), str(v2),
    ]
    jobs["m_attack_v2"] = {"engineering": "RUNNING", "scope": "two debug images, two iterations"}
    save(state_path, state)
    with (ROOT / "m_attack_v2_engineering.log").open("a") as log:
        code = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    jobs["m_attack_v2"].update(engineering="PASS" if code == 0 else "FAILED", exit_code=code)
    state.update(status="ENGINEERING_QUEUE_FINISHED", updated=time.time())
    save(state_path, state)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        print((ROOT / "smoke_queue_state.json").read_text())
        return 0
    with (ROOT / "smoke_queue.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run()


if __name__ == "__main__":
    sys.exit(main())
