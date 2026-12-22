"""Compare two step sizes on matched development inputs at a fixed 8/255."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from frozen_pixels import OUT, V8, chosen, pixels, read
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha

EXP = Path(__file__).resolve().parents[3] / "experiments/2026-10-a100-precommercial-v7-targeted-50"
RUN = OUT / "step_smoke_8"
RADIUS = 8 / 255
STEPS = {"control": 1 / 255, "relative": 0.5 / 255}
BASELINE_SESSIONS = ("kdd-direct8-baselines", "kdd-direct8-remaining")


def prepare():
    parent = V8 / "paper_closeout/final_method_lock.json"
    original = read(parent)["families"]["internvl"]["uniform"]["condition"]
    if (original["epsilon"], original["alpha"], original["steps"], original["seed"]) != (16 / 255, 1 / 255, 50, 42):
        raise ValueError("Archived controls differ")
    manifests = V8 / "manifests"
    final = read(manifests / "final150.json")["images"]
    explor = read(manifests / "explore.json")["images"]
    confirm = read(manifests / "confirm.json")["images"]
    final_ids = {r["image_id"] for r in final}
    final_pixels = {r.get("image_sha256") or sha(r["path"]) for r in final}
    datasets = {"smoke": chosen(explor, lambda r: r["transition"], 2), "confirm": confirm}
    selected_ids = set()
    from common import DATA, rows
    references = {r["image_id"] for path in (DATA / "manifests/class_references").glob("*.jsonl") for r in rows(path)}
    lock = {path.name: sha(path) for path in (parent, manifests / "explore.json", manifests / "confirm.json", manifests / "final150.json", Path(__file__))}
    for split, cohort in datasets.items():
        expected_n = {"smoke": 10, "confirm": 50}[split]
        ids = {row["image_id"] for row in cohort}
        if len(ids) != len(cohort) or len(ids) != expected_n or ids & (final_ids | selected_ids | references):
            raise ValueError(f"Invalid development split {split}")
        for row in cohort:
            if sha(row["path"]) != row["image_sha256"] or row["image_sha256"] in final_pixels:
                raise ValueError(f"Invalid development pixel provenance: {row['image_id']}")
        selected_ids.update(ids)
        freeze(RUN / "manifests" / f"{split}.json", {"images": cohort, "used_for_selection": split == "smoke"})
    freeze(RUN / "protocol.json", {"scope": "held-out public development images; never use formal model responses",
        "sources": lock, "only_changed_variable": "alpha", "relative_ratio_matches_original": True,
        "confirm_gate": "at least two net wins out of ten; confirmation uses a separate fixed cohort",
        "test": "two-sided exact paired McNemar on confirmation at p<0.05 and positive improvement",
        "settings": original, "radius": RADIUS, "step_sizes": STEPS})
    cache = RUN / "cache/refs"
    cache.mkdir(parents=True, exist_ok=True)
    for path in (V8 / "cache/refs").iterdir():
        if path.suffix in (".npz", ".json") and not (cache / path.name).exists():
            (cache / path.name).symlink_to(path)
    return original


def conditions(original, split):
    for name, alpha in STEPS.items():
        condition = dict(original, epsilon=RADIUS, alpha=alpha, split=split)
        condition["label"] = name
        condition["id"] = f"step8_{split}_{name}_" + digest(condition)[:12]
        yield condition


def baseline_running():
    return any(subprocess.run(["tmux", "has-session", "-t", f"={name}"], capture_output=True).returncode == 0
               for name in BASELINE_SESSIONS)


def use_gpu(cap_gib):
    import torch
    free, total = torch.cuda.mem_get_info()
    reserve = max(8 * 2**30, int(total * .1))
    if free < cap_gib * 2**30 + reserve:
        raise RuntimeError(f"Need {cap_gib} GiB plus GPU headroom, only {free / 2**30:.1f} GiB free")
    if baseline_running():
        # The baseline owner is allowed three workers capped at 20 GiB each.
        # Admit only if the observed phase and this slot fit under its next-phase
        # worst-case budget, or when evaluation has priority and owns the GPU.
        evaluator = subprocess.run(
            ["pgrep", "-f", r"python([^ ]*) .*[/](direct_evaluate|resume_evaluation)\.py "],
            capture_output=True,
        )
        if evaluator.returncode == 0:
            raise RuntimeError("Baseline target evaluation has priority")
        # Refuse to hold a second large model when a baseline target has loaded.
        if total - free > 32 * 2**30:
            raise RuntimeError("Baseline GPU working set exceeds the smoke admission ceiling")
    torch.cuda.set_per_process_memory_fraction(cap_gib * 2**30 / total)


def attack(conditions_list, cohort, *, step_size=None, initial_state=None):
    import torch
    from attack_optimizers import differentiable_resize_pad, normalize_pixel_gradients
    from primary_ml_cka.artifacts.png import assert_png_linf, save_png_tensor
    from pp4_objective import objective
    from vision_features import audit_loaded_model
    import vision_features, strict_model_audit
    from common import image_receipt, legal, scientific, seed, valid_receipt
    from worker import load_models, tensor

    def audit(model, **kwargs):
        kwargs["output_dir"] = RUN
        return audit_loaded_model(model, **kwargs)

    vision_features.audit_loaded_model = audit
    strict_model_audit.audit_loaded_model = audit
    cfg = dict(loss="pull_push", patch_weight=0, projector_weight=0, pull_weight=.5, push_weight=.5)
    for condition in conditions_list:
        legal(condition["layers"], condition["validator"])
    remaining = [(c, r) for r in cohort for c in conditions_list
                 if not valid_receipt(image_receipt(c, r["image_id"]), c)]
    if not remaining:
        return
    use_gpu(16)
    models = load_models(conditions_list[0])
    try:
        for c, r in remaining:
            radius = float(c["epsilon"])
            clean = tensor(r)
            rng = torch.Generator(device="cuda").manual_seed(seed(r["image_id"], "start"))
            di = torch.Generator().manual_seed(seed(r["image_id"], "DI"))
            if initial_state is None:
                adv = (clean + torch.empty_like(clean).uniform_(-radius, radius, generator=rng)).clamp(0, 1)
            else:
                adv = initial_state(c, r, clean, rng)
                adv = torch.maximum(torch.minimum(adv, clean + radius), clean - radius).clamp(0, 1)
            momentum = torch.zeros_like(adv)
            backward = 0
            trace = []
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            sharing = baseline_running()
            for step in range(c["steps"]):
                tick = time.monotonic()
                adv = adv.detach().requires_grad_(True)
                rng_state = di.get_state()
                gradients, losses = [], []
                for model in models:
                    if not model._v8resident:
                        model.to("cuda")
                    di.set_state(rng_state)
                    cfg["layers"] = model.layers
                    view = differentiable_resize_pad(adv, generator=di)
                    loss, _ = objective(model, view, r["source"], r["target"], cfg)
                    grad = torch.autograd.grad(loss.sum(), adv)[0].detach().float()
                    if not torch.isfinite(grad).all() or not grad.abs().sum():
                        raise RuntimeError("Zero or nonfinite pixel gradient")
                    gradients.append(grad)
                    losses.append(float(loss.detach().mean()))
                    backward += 1
                    del loss, view
                    if not model._v8resident:
                        model.to("cpu")
                momentum += normalize_pixel_gradients(torch.stack(gradients)).mean(0)
                alpha = c["alpha"] if step_size is None else step_size(c, step)
                adv = torch.maximum(torch.minimum(adv - momentum.sign() * alpha, clean + radius), clean - radius).clamp(0, 1)
                trace.append(losses)
                if sharing:
                    time.sleep(3 * (time.monotonic() - tick))
            dest = image_receipt(c, r["image_id"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            files = {}
            for name, tensor_value in (("clean", clean), ("adv", adv)):
                path = dest.parent / f"{name}.png"
                temporary = path.with_suffix(".tmp.png")
                save_png_tensor(tensor_value.detach()[0], temporary)
                os.replace(temporary, path)
                files[name] = str(path)
            linf = assert_png_linf(files["clean"], files["adv"], epsilon=radius)
            delta = abs(pixels(files["adv"]) - pixels(files["clean"]))
            atomic(dest, dict(status="COMPLETE", science=digest(scientific(c)), condition=c["id"], image_id=r["image_id"],
                steps=c["steps"], alpha=c["alpha"], target_access=False, linf_png=linf, **files,
                png_hashes={p: sha(p) for p in files.values()}, trace=trace, bound_fraction=float((delta == round(radius * 255)).mean()),
                model_backward_calls=backward, seconds=time.monotonic()-started,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
            print("FROZEN", c["label"], r["image_id"], flush=True)
    finally:
        for model in models:
            model.close()


def evaluate(conditions_list, cohort):
    import torch
    from common import REG, eval_path, image_receipt, legal, valid_receipt
    from primary_ml_cka.baselines.campaign import canonical_prompt
    from primary_ml_cka.baselines.clip_features import audit_model
    from primary_ml_cka.domain.identifiers import MODEL_REVISIONS
    from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
    from primary_ml_cka.models.backends.transformers_backend import load_processor
    from primary_ml_cka.models.common.loading import local_snapshot
    from primary_ml_cka.models.targets.generation import TransformersTargetGenerator

    validator = conditions_list[0]["validator"]
    spec = REG[validator]
    prompt = canonical_prompt()
    pending = []
    for condition in conditions_list:
        legal(condition["layers"], validator)
        for row in cohort:
            receipt = image_receipt(condition, row["image_id"])
            if not valid_receipt(receipt, condition) or abs(pixels(receipt.parent / "adv.png") - pixels(receipt.parent / "clean.png")).max() > 8:
                raise ValueError(f"Evaluation requires a valid frozen image: {receipt}")
            output = eval_path(condition).with_suffix("") / f"{receipt.parent.name}.json"
            fingerprint = {"receipt_sha256": sha(receipt), "validator": spec, "prompt": prompt,
                           "source": row["source"], "target": row["target"], "image_id": row["image_id"],
                           "transition": row["transition"]}
            if output.exists():
                if read(output)["inputs"] != fingerprint:
                    raise ValueError(f"Evaluation provenance changed: {output}")
            else:
                pending.append((output, receipt.parent / "adv.png", fingerprint))
    if not pending:
        return
    MODEL_REVISIONS[spec["repo_id"]] = spec["revision"]
    snapshot = local_snapshot(Path(os.environ["HF_HOME"]), spec["repo_id"], spec["revision"])
    use_gpu(25)
    model = load_target_for_generation(snapshot, torch.device("cuda"), precision="bf16")
    audit = audit_model(model, spec, "step_smoke_development_validation")
    atomic(RUN / "validator_bf16.json", audit)
    gen = TransformersTargetGenerator(model, load_processor(snapshot))
    for output, image, fingerprint in pending:
        started = time.monotonic()
        with torch.inference_mode():
            result = gen.generate_labels([image], prompt)[0]
        freeze(output, {"inputs":fingerprint, "hit":result.parsed_label == fingerprint["target"],
                        "raw":result.raw_output, "label":result.parsed_label, "parser_status":result.parser_status})
        print("SCORED", output.parent.name, fingerprint["image_id"], flush=True)
        if baseline_running():
            time.sleep(3 * (time.monotonic() - started))


def summarize(conditions_list, split):
    from common import eval_path
    records = [{r["inputs"]["image_id"]: r for p in eval_path(c).with_suffix("").glob("*.json") if (r := read(p))}
               for c in conditions_list]
    expected = {r["image_id"] for r in read(RUN / "manifests" / f"{split}.json")["images"]}
    if any(set(group) != expected for group in records):
        raise ValueError("Paired report requires both full cohorts")
    counts = {}
    rows = [(records[0][iid], records[1][iid]) for iid in sorted(expected)]
    for direction in ("all", *sorted({a["inputs"]["transition"] for a, _ in rows})):
        matched = [(a["hit"], b["hit"]) for a, b in rows if direction in ("all", a["inputs"]["transition"])]
        won, lost = sum(b and not a for a, b in matched), sum(a and not b for a, b in matched)
        discordant = won + lost
        p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(won, lost) + 1)) / (2**discordant))
        counts[direction] = dict(N=len(matched), control=sum(a for a, _ in matched), relative=sum(b for _, b in matched),
                                  improved=won, regressed=lost, exact_mcnemar_p=p)
    summary = {"split": split, "conditions": conditions_list, "counts": counts}
    atomic(RUN / f"{split}_summary.json", summary)
    print(counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "attack", "evaluate", "report"))
    parser.add_argument("--split", choices=("smoke", "confirm"), default="smoke")
    args = parser.parse_args()
    os.environ["V8_OUTPUT_ROOT"] = str(RUN)
    sys.path.insert(0, str(EXP / "stage12_joint24h"))
    original = prepare()
    if args.phase == "prepare":
        return
    if args.split == "confirm":
        result = read(RUN / "smoke_summary.json")["counts"]["all"]
        if result["improved"] - result["regressed"] < 2:
            raise SystemExit("Smoke did not pass the predeclared confirmation gate")
    configs = list(conditions(original, args.split))
    cohort = read(RUN / "manifests" / f"{args.split}.json")["images"]
    if args.phase == "report":
        summarize(configs, args.split)
    elif args.phase == "attack":
        attack(configs, cohort)
    else:
        evaluate(configs, cohort)


if __name__ == "__main__":
    main()
