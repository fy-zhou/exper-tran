"""Confirm the fixed schedule on 50 separate development inputs after its smoke gate."""
import argparse
from collections import Counter
import os
import sys

from frozen_pixels import OUT, V8, read
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha
import schedule_smoke as pilot
import step_smoke as engine

ROOT = OUT / "schedule_confirm_8"


def prepare():
    smoke_result = pilot.ROOT / "summary.json"
    archived = pilot.ARCHIVE
    smoke_manifest = archived / "manifests/smoke.json"
    manifest = archived / "manifests/confirm.json"
    control = read(pilot.ROOT / "protocol.json")["control"]
    examples = read(manifest)["images"]
    tally = Counter(r["transition"] for r in examples)
    if tally != {r["transition"]: 10 for r in read(smoke_manifest)["images"]} or len(tally) != 5:
        raise ValueError("Expected 10 confirmation images per transition")
    final_images = read(V8 / "manifests/final150.json")["images"]
    smoke_images = read(smoke_manifest)["images"]
    excluded_ids = {r["image_id"] for r in final_images + smoke_images}
    excluded_hashes = {r.get("image_sha256") or sha(r["path"]) for r in final_images + smoke_images}
    if len({r["image_id"] for r in examples}) != 50 or len({r["image_sha256"] for r in examples}) != 50:
        raise ValueError("Confirmation includes duplicates")
    for r in examples:
        if r["image_id"] in excluded_ids or r["image_sha256"] in excluded_hashes or r["image_sha256"] != sha(r["path"]):
            raise ValueError("Confirmation pixels changed or overlap a reserved cohort")
    freeze(ROOT / "protocol.json", {
        "confirmation_manifest_sha256": sha(manifest),
        "smoke_protocol_sha256": sha(pilot.ROOT / "protocol.json"),
        "drivers": {p: sha(p) for p in (__file__, pilot.__file__, engine.__file__)},
        "test": "exact two-sided McNemar p < 0.05 with a positive paired net gain",
        "smoke_gate": "10 complete pairs and at least 2 net schedule wins",
        "fixed_schedule": [25, 1/255, 0.5/255],
        "cohort_scope": "separate from the smoke and formal benchmarks; previously used in historical development",
    })
    control.update(split="confirm", confirmation_protocol_sha256=sha(ROOT/"protocol.json"))
    control["id"] = "step8_confirm_control_" + digest(control)[:12]
    alternate = dict(control, label="two_stage", step_change_at=25, alpha_after=0.5/255)
    alternate["id"] = "step8_confirm_schedule_" + digest(alternate)[:12]
    if smoke_result.exists():
        result = read(smoke_result)
        freeze(ROOT / "smoke_decision.json", {
            "result_sha256":sha(smoke_result), "eligible":result["N"] == 10 and result["paired_wins"] - result["paired_losses"] >= 2,
        })
    cache = ROOT / "cache/refs"
    cache.mkdir(parents=True,exist_ok=True)
    for path in (archived/"cache/refs").iterdir():
        if path.suffix in (".npz",".json") and not (cache/path.name).exists():
            (cache/path.name).symlink_to(path.resolve())
    return control, alternate, examples


def report(control, alternate, examples):
    pilot.ROOT = pilot.ARCHIVE = ROOT
    pilot.report(control,alternate,examples)
    result = read(ROOT/"summary.json")
    won,lost = result["paired_wins"],result["paired_losses"]
    p = result["exploratory_p"]
    atomic(ROOT/"confirmation_result.json", {"N":result["N"],"paired_wins":won,"paired_losses":lost,
        "control_hits":result["control_hits"],"schedule_hits":result["schedule_hits"],
        "p":p,"statistically_supported":result["N"]==50 and won>lost and p<.05,"paired_result_sha256":sha(ROOT/"summary.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","attack","evaluate","report"))
    args = parser.parse_args()
    os.environ["V8_OUTPUT_ROOT"] = str(ROOT)
    engine.RUN = ROOT
    engine.BASELINE_SESSIONS = pilot.BASELINE_GENERATION
    sys.path.insert(0,str(engine.EXP/"stage12_joint24h"))
    from common import ROOT as worker_root
    if worker_root != ROOT:
        raise RuntimeError("Worker output root differs")
    control, alternate, examples = prepare()
    if args.phase == "prepare":
        return
    decision = ROOT / "smoke_decision.json"
    if not decision.exists() or not read(decision)["eligible"]:
        raise SystemExit("The completed 10-image smoke has not passed the confirmation gate")
    configs = [control,alternate]
    if args.phase == "attack":
        engine.attack(configs,examples,step_size=lambda c,i:pilot.phase_step(c,i) if c["label"]=="two_stage" else c["alpha"])
    elif args.phase == "evaluate":
        engine.evaluate(configs,examples)
    else:
        report(control,alternate,examples)


if __name__ == "__main__":
    main()
