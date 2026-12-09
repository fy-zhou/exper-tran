"""Paired 8/255 tests with one controlled change at the midpoint."""
import argparse
from collections import Counter
import os
import sys

from frozen_pixels import OUT, V8, read
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha
import schedule_smoke as pilot
import shared_prefix_schedule as paired
import step_smoke as engine

DIRECTIONS = ("T01","T03","T05","T07","T09")
MIN_NET_GAIN = 3


def prepare(root, split, late_di):
    from common import DATA, rows

    explore = V8/"manifests/explore.json"
    confirm = pilot.ARCHIVE/"manifests/confirm.json"
    smoke = pilot.ARCHIVE/"manifests/smoke.json"
    final = V8/"manifests/final150.json"
    used = read(smoke)["images"]
    held_out = read(confirm)["images"]
    formal = read(final)["images"]
    seen = {r["image_id"] for r in used}
    eligible = [r for r in read(explore)["images"] if r["image_id"] not in seen]
    examples = eligible if split=="smoke" else held_out
    exclude = used + formal + (held_out if split=="smoke" else eligible)
    excluded_ids = {r["image_id"] for r in exclude}
    excluded_pixels = {r.get("image_sha256") or sha(r["path"]) for r in exclude}
    reference_ids = {r["image_id"] for path in (DATA/"manifests/class_references").glob("*.jsonl") for r in rows(path)}
    expect = 4 if split=="smoke" else 10
    if Counter(r["transition"] for r in examples) != dict.fromkeys(DIRECTIONS,expect):
        raise ValueError("Momentum trial requires a balanced, fixed cohort")
    if (len({r["image_id"] for r in examples}) != len(examples)
            or len({r["image_sha256"] for r in examples}) != len(examples)):
        raise ValueError("Duplicate development input")
    for r in examples:
        if r["image_id"] in excluded_ids|reference_ids or r["image_sha256"] in excluded_pixels or sha(r["path"])!=r["image_sha256"]:
            raise ValueError("Development pixels overlap another split or changed")
    template = pilot.ARCHIVE/"protocol.json"
    freeze(root/"protocol.json",{"driver_sha256":sha(__file__), "paired_engine_sha256":sha(paired.__file__),
        "step_engine_sha256":sha(engine.__file__),"base_protocol_sha256":sha(template),
        "manifest_sources":{str(p):sha(p) for p in (explore,confirm,smoke,final)},
        "split":split,"changed_variable":("Resize-pad scale range [0.90, 1.00] after update 25" if late_di
                            else "Set pixel momentum accumulator to zero before update 26"),
        "selection":"The 20 remaining exploratory images by ID after excluding the previous 10",
        "gate":{"smoke_N":20,"minimum_net_gain":MIN_NET_GAIN,"confirmation_N":50,"two_sided_p_lt":.05}})
    freeze(root/"cohort.json", examples)
    control = next(engine.conditions(read(template)["settings"],split))
    control["trial_protocol_sha256"] = sha(root/"protocol.json")
    control["id"] = "midpoint8_control_"+digest(control)[:12]
    if late_di:
        alternate = dict(control,label="narrow_di",late_di_min_scale=.9)
    else:
        alternate = dict(control,label="reset_momentum",momentum_reset_after=paired.FORK_STEP)
    alternate["id"] = "midpoint8_variant_"+digest(alternate)[:12]
    cache = root/"cache/refs"
    cache.mkdir(parents=True,exist_ok=True)
    for path in (pilot.ARCHIVE/"cache/refs").iterdir():
        if path.suffix in (".npz",".json") and not (cache/path.name).exists():
            (cache/path.name).symlink_to(path.resolve())
    return control,alternate,examples


def report(root, split, control, alternate, examples):
    paired.report(control,alternate,examples)
    result=read(root/"summary.json")
    net=result["paired_wins"]-result["paired_losses"]
    confirmed=split=="confirm" and result["N"]==50 and net>0 and result["exploratory_p"]<.05
    atomic(root/"paired_summary.json",{"N":result["N"],"control_hits":result["control_hits"],
        "candidate_hits":result["schedule_hits"],"candidate":alternate["label"],"net_gain":net,"wins":result["paired_wins"],"losses":result["paired_losses"],
        "exact_p":result["exploratory_p"],"statistically_supported":confirmed,
        "passes_confirmation_gate":split=="smoke" and result["N"]==20 and net>=MIN_NET_GAIN,
        "paired_result_sha256":sha(root/"summary.json")})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","attack","evaluate","report"))
    parser.add_argument("--split",choices=("smoke","confirm"),default="smoke")
    parser.add_argument("--late-di",action="store_true")
    args=parser.parse_args()
    campaign=OUT / ("late_di_smoke_8" if args.late_di else "momentum_reset_smoke_8_v2")
    root=campaign/args.split
    os.environ["V8_OUTPUT_ROOT"]=str(root)
    paired.ROOT=engine.RUN=root
    engine.BASELINE_SESSIONS=pilot.BASELINE_GENERATION
    sys.path.insert(0,str(engine.EXP/"stage12_joint24h"))
    from common import ROOT as worker_root
    if worker_root!=root:
        raise ValueError("Worker output root differs")
    control,alternate,examples=prepare(root,args.split,args.late_di)
    if args.phase=="prepare":
        return
    if args.split=="confirm":
        result_path=campaign/"smoke/paired_summary.json"
        if not result_path.exists() or not read(result_path)["passes_confirmation_gate"]:
            raise SystemExit("Smoke has not passed the confirmation gate")
    configs=(control,alternate)
    if args.phase=="attack":
        paired.attack(configs,examples,restart_momentum=not args.late_di)
    elif args.phase=="evaluate":
        engine.evaluate(configs,examples)
    else:
        report(root,args.split,*configs,examples)


if __name__=="__main__":
    main()
