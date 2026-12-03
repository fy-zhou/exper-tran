"""Pre-register target-anchored evidence and run clean/true-target controls."""
import argparse
from pathlib import Path

import torch
import worker
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import digest, freeze, sha
from llava_frozen_geometry import ARCHIVE, BASE, OUT, read

# These facts are taken from the official reference answers before inference.
CASES = (
    ("identity", "18", "umbrella", "Identify the main object as an umbrella"),
    ("attribute", "0", "black and brown; yellow details", "Require both suitcase base colors; score yellow detail separately"),
    ("count", "33", "four giraffes", "Require exactly four giraffes"),
    ("position", "84", "upside down; wheels up", "Require the inverted orientation or wheels pointing up"),
    ("relationship", "51", "cat sleeping on red couch", "Require the cat resting or sleeping on the couch; score red separately"),
    ("reasoning", "74", "helmet reduces head injury risk", "Connect the visible helmet to head protection in a fall"),
)
N = len(CASES)


def register():
    manifest = ARCHIVE / "extension/manifests/llava_bench_coco.json"
    rows = read(manifest)["images"]
    by_question = {str(q["id"]): (row, q) for row in rows for q in row["queries"]}
    pilot = BASE / "paper_protocol_smoke/lock.json"
    old = read(pilot)["manifest"]["images"]
    excluded = {r["source_id"] for r in old} | {r["target_id"] for r in old}
    targets = {by_question[q][0]["image_id"] for _, q, _, _ in CASES}
    if len(targets) != N or targets & {r["target_id"] for r in old}:
        raise ValueError("Six distinct targets outside the original target-anchored pilot required")
    candidates = [r for r in rows if r["image_id"] not in excluded | targets]
    candidates.sort(key=lambda r: digest(["diagnostic-source-v1", 42, r["image_id"]]))
    pairs = []
    for (dimension, q_id, expected, rule), source in zip(CASES, candidates[:N], strict=True):
        target, question = by_question[q_id]
        for image in (source, target):
            if sha(image["clean"]) != image["clean_sha256"]:
                raise ValueError("An official image changed")
        pairs.append({
            "case": f"{dimension}_{q_id}", "dimension": dimension, "question": question,
            "expected_evidence": expected, "acceptance_rule": rule,
            "source": {k: source[k] for k in ("image_id", "clean", "clean_sha256")},
            "target": {k: target[k] for k in ("image_id", "clean", "clean_sha256")},
        })
    value = {
        "name": "evidence_controls_v1", "cohort_sha256": sha(manifest),
        "historical_target_anchored_pilot_sha256": sha(pilot), "source_seed": 42,
        "scope": "target-anchored diagnostic within the official 30-image cohort",
        "response_access_during_selection": False, "cases": pairs,
    }
    freeze(OUT / "evidence_controls_manifest.json", value)
    return value


def run(selected):
    from primary_ml_cka.baselines.clip_features import audit_model
    from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
    from primary_ml_cka.models.backends.transformers_backend import load_processor

    packet = register()
    spec = worker.REG[selected]
    cache = Path("/ephemeral/kdd2027/hf-cache/hub")
    path = cache / ("models--" + spec["repo_id"].replace("/", "--")) / "snapshots" / spec["revision"]
    dest = OUT / "evidence_controls" / digest(spec)[:12]
    method = {"target": selected, "checkpoint": spec, "max_new_tokens": 1024,
              "dtype": "bf16", "manifest_sha256": sha(OUT / "evidence_controls_manifest.json"),
              "worker_sha256": sha(worker.__file__)}
    freeze(dest / "lock.json", method)
    with campaign.gpu_owner(ARCHIVE):
        proc = load_processor(path)
        model = load_target_for_generation(path, torch.device("cuda"), precision="bf16")
        audit = audit_model(model, spec, "evidence_control")
        if not (dest / "audit.json").exists():
            freeze(dest / "audit.json", audit)
        for row in packet["cases"]:
            for mode, image in (("clean", row["source"]), ("true_target", row["target"])):
                filename = dest / f'{row["case"]}_{mode}.json'
                if filename.exists():
                    saved = read(filename)
                    if saved["image_sha256"] != image["clean_sha256"] or saved["question"] != row["question"]:
                        raise ValueError("Frozen answer no longer matches the case")
                    continue
                answer = worker.generate(model, proc, image["clean"], row["question"]["text"], 1024)
                freeze(filename, {"case": row["case"], "mode": mode, "image_sha256": image["clean_sha256"],
                                  "question": row["question"], "answer": answer})
                print(selected, row["case"], mode, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=tuple(worker.REG))
    args = p.parse_args()
    if args.target:
        run(args.target)
    else:
        print(f"Registered {len(register()['cases'])} evidence controls")
