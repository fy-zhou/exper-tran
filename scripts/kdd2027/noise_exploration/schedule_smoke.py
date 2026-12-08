"""A single fixed step-size change on the predeclared 8/255 development smoke."""
import argparse
from collections import Counter
from math import comb
import os
import sys

from frozen_pixels import OUT, read
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha
import step_smoke as engine

ROOT = OUT / "schedule_smoke_8_v2"
ARCHIVE = engine.RUN
BASELINE_GENERATION = ("kdd-direct8-v2-recovery", "kdd-direct8-foa-recovery", "kdd-direct8-florence")


def phase_step(config, i):
    return config["alpha"] if i < config["step_change_at"] else config["alpha_after"]


def prepare():
    trial = ARCHIVE / "protocol.json"
    manifest = ARCHIVE / "manifests/smoke.json"
    data = read(trial)
    examples = read(manifest)["images"]
    control = next(engine.conditions(data["settings"], "smoke"))
    assert Counter(r["transition"] for r in examples) == dict.fromkeys(("T01","T03","T05","T07","T09"),2)
    for r in examples:
        if sha(r["path"]) != r["image_sha256"]:
            raise ValueError(f"Development input changed: {r['image_id']}")
    protocol = {
        "source_sha256": sha(__file__),
        "runner_sha256":sha(engine.__file__),
        "fixed_manifest_sha256":sha(manifest),
        "archived_protocol_sha256":sha(trial),
        "only_change": "steps 26 through 50 use 0.5/255. Steps 1 through 25 use 1/255.",
        "control":control,
        "confirm_threshold": "At least 2 net paired targeted hits out of 10. No significance claim on smoke.",
    }
    freeze(ROOT/"protocol.json",protocol)
    condition = dict(control, label="two_stage", step_change_at=25, alpha_after=0.5/255,
                     schedule_protocol_sha256=sha(ROOT/"protocol.json"))
    condition["id"] = "step8_schedule_" + digest(condition)[:12]
    cache = ROOT/"cache/refs"
    cache.mkdir(parents=True,exist_ok=True)
    for p in (ARCHIVE/"cache/refs").iterdir():
        if not (cache/p.name).exists() and p.suffix in (".npz",".json"):
            (cache/p.name).symlink_to(p.resolve())
    return control,condition,examples


def report(control, condition, examples):
    from common import valid_receipt, REG

    results = []
    for r in examples:
        cases = []
        for root,c in ((ARCHIVE,control),(ROOT,condition)):
            key = digest(r["image_id"])[:18]
            receipt = root/"attacks"/c["id"]/key/"state.json"
            pred = read(root/"validation"/c["id"]/f"{key}.json")
            inputs = pred["inputs"]
            if not valid_receipt(receipt,c) or inputs["receipt_sha256"] != sha(receipt) or (
                inputs["image_id"],inputs["target"],inputs["validator"]
            ) != (r["image_id"],r["target"],REG[c["validator"]]):
                raise ValueError("Mismatch between evaluation and frozen image")
            cases.append(pred)
        if cases[0]["inputs"]["prompt"] != cases[1]["inputs"]["prompt"]:
            raise ValueError("Prompt differs")
        results.append({"image_id":r["image_id"],"direction":r["transition"],"control_hit":cases[0]["hit"],
                        "schedule_hit":cases[1]["hit"],"control_label":cases[0]["label"],"schedule_label":cases[1]["label"]})
    won = sum(r["schedule_hit"] and not r["control_hit"] for r in results)
    lost = sum(r["control_hit"] and not r["schedule_hit"] for r in results)
    n = won + lost
    p = min(1., 2 * sum(comb(n,k) for k in range(min(won,lost)+1)) / 2**n)
    summary = dict(N=len(results), control_hits=sum(r["control_hit"] for r in results),
                   schedule_hits=sum(r["schedule_hit"] for r in results), paired_wins=won, paired_losses=lost,
                   exploratory_p=p, passes_confirmation_gate=won-lost>=2, results=results)
    atomic(ROOT/"summary.json",summary)
    print({k:v for k,v in summary.items() if k!="results"},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","attack","evaluate","report"))
    args = parser.parse_args()
    os.environ["V8_OUTPUT_ROOT"] = str(ROOT)
    engine.RUN = ROOT
    engine.BASELINE_SESSIONS = BASELINE_GENERATION
    sys.path.insert(0,str(engine.EXP/"stage12_joint24h"))
    from common import ROOT as worker_root
    if worker_root != ROOT:
        raise RuntimeError("Worker output root differs")
    control,condition,examples = prepare()
    if args.phase == "attack":
        engine.attack([condition],examples,step_size=phase_step)
    elif args.phase == "evaluate":
        engine.evaluate([condition],examples)
    elif args.phase == "report":
        report(control,condition,examples)


if __name__ == "__main__":
    main()
