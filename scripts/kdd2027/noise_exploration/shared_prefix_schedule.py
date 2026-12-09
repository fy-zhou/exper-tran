"""Compare fixed and tapered steps with exactly the same first 25 updates."""
import argparse
import os
import sys
import time

from frozen_pixels import OUT, pixels, read
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha
import schedule_smoke as pilot
import step_smoke as engine

CAMPAIGN = OUT / "shared_prefix_schedule_8_v1"
ROOT = CAMPAIGN
FORK_STEP = 25


def setup(split):
    lock_path = pilot.ROOT / "protocol.json"
    lock = read(lock_path)
    manifest = pilot.ARCHIVE / "manifests" / f"{split}.json"
    examples = read(manifest)["images"]
    if len(examples) != {"smoke":10, "confirm":50}[split]:
        raise ValueError("Unexpected paired cohort")
    for row in examples:
        if sha(row["path"]) != row["image_sha256"]:
            raise ValueError("Image checksum differs")
    if split == "confirm":
        setup_result = read(CAMPAIGN / "smoke" / "summary.json")
        if setup_result["N"] != 10 or setup_result["paired_wins"] - setup_result["paired_losses"] < 2:
            raise SystemExit("The shared-prefix smoke has not passed the confirmation gate")
        smoke_images = read(pilot.ARCHIVE/"manifests/smoke.json")["images"]
        from frozen_pixels import V8
        excluded = smoke_images + read(V8/"manifests/final150.json")["images"]
        if ({row["image_id"] for row in examples} & {row["image_id"] for row in excluded}
                or {row["image_sha256"] for row in examples} & {r.get("image_sha256") or sha(r["path"]) for r in excluded}):
            raise ValueError("Confirmation must be disjoint from smoke and formal evaluation")
    provenance = {
        "inputs":sha(manifest), "original_protocol":sha(lock_path), "runner":sha(__file__),
        "base_engine":sha(engine.__file__), "shared_updates":FORK_STEP,"split":split,
        "analysis":"paired exact McNemar; smoke gate >=2 net wins; confirmation p < .05 and positive net gain",
    }
    freeze(ROOT/"protocol.json",provenance)
    control = dict(lock["control"], split=split, shared_prefix_protocol_sha256=sha(ROOT/"protocol.json"))
    control["id"] = "shared_step8_control_"+digest(control)[:12]
    candidate = dict(control, label="two_stage", alpha_after=.5/255, step_change_at=FORK_STEP)
    candidate["id"] = "shared_step8_schedule_"+digest(candidate)[:12]
    cache = ROOT/"cache/refs"
    cache.mkdir(parents=True,exist_ok=True)
    for path in (pilot.ARCHIVE/"cache/refs").iterdir():
        if path.suffix in (".npz",".json") and not (cache/path.name).exists():
            (cache/path.name).symlink_to(path.resolve())
    return control,candidate,examples


def attack(configs, cohort, *, restart_momentum=False):
    import torch
    from common import image_receipt, legal, scientific, seed, valid_receipt
    import worker
    import strict_model_audit
    import vision_features
    from pp4_objective import objective
    from attack_optimizers import differentiable_resize_pad, normalize_pixel_gradients
    from primary_ml_cka.artifacts.png import save_png_tensor, assert_png_linf

    original_audit = strict_model_audit.audit_loaded_model
    def audit(model, **kwargs):
        kwargs["output_dir"] = ROOT
        return original_audit(model, **kwargs)
    vision_features.audit_loaded_model = strict_model_audit.audit_loaded_model = audit
    control, candidate = configs
    legal(control["layers"],control["validator"])
    cases = [r for r in cohort if not all(valid_receipt(image_receipt(c,r["image_id"]),c) for c in configs)]
    if not cases:
        return
    engine.use_gpu(16)
    models = worker.load_models(control)
    cfg = dict(loss="pull_push", patch_weight=0, projector_weight=0, pull_weight=.5, push_weight=.5)
    radius = control["epsilon"]

    def advance(clean, adv, momentum, di, row, c, begin, end):
        trace = []
        for step in range(begin,end):
            tick = time.monotonic()
            adv = adv.detach().requires_grad_(True)
            state = di.get_state()
            gradients, losses = [], []
            for model in models:
                if not model._v8resident:
                    model.to("cuda")
                di.set_state(state)
                cfg["layers"] = model.layers
                min_scale = c.get("late_di_min_scale", .8) if step >= FORK_STEP else .8
                view = differentiable_resize_pad(adv, min_scale=min_scale, generator=di)
                loss,_ = objective(model,view,row["source"],row["target"],cfg)
                gradient = torch.autograd.grad(loss.sum(),adv)[0].detach().float()
                if not torch.isfinite(gradient).all() or not gradient.abs().sum():
                    raise ValueError("Nonfinite or zero gradient")
                gradients.append(gradient)
                losses.append(float(loss.detach().mean()))
                del loss,view
                if not model._v8resident:
                    model.to("cpu")
            momentum = momentum + normalize_pixel_gradients(torch.stack(gradients)).mean(0)
            alpha = c["alpha_after"] if "alpha_after" in c and step>=FORK_STEP else c["alpha"]
            adv = torch.maximum(torch.minimum(adv-momentum.sign()*alpha,clean+radius),clean-radius).clamp(0,1)
            trace.append(losses)
            if sharing:
                time.sleep(3*(time.monotonic()-tick))
        return adv.detach(), momentum, trace

    try:
        for row in cases:
            iid = row["image_id"]
            start = time.monotonic()
            sharing = engine.baseline_running()
            clean = worker.tensor(row)
            rng = torch.Generator(device="cuda").manual_seed(seed(iid,"start"))
            di = torch.Generator().manual_seed(seed(iid,"DI"))
            initial = (clean+torch.empty_like(clean).uniform_(-radius,radius,generator=rng)).clamp(0,1)
            torch.cuda.reset_peak_memory_stats()
            key = digest(iid)[:18]
            fork = ROOT/"forks"/f"{key}.pt"
            fork.parent.mkdir(parents=True,exist_ok=True)
            temporary = fork.with_suffix(".tmp.pt")
            # Reuse the exact checkpoint if a partial pair resumes.
            identity = digest([iid, row["image_sha256"], scientific(control), FORK_STEP])
            if fork.exists():
                data = torch.load(fork,map_location="cpu",weights_only=True)
                if data["identity"] != identity or len(data["trace"]) != FORK_STEP:
                    raise ValueError("Stored optimizer checkpoint differs from this pair")
                adv,momentum,prefix = data["adv"].cuda(),data["momentum"].cuda(),data["trace"]
                di.set_state(data["di"])
            else:
                adv,momentum,prefix = advance(clean,initial,torch.zeros_like(clean),di,row,control,0,FORK_STEP)
                torch.save(dict(identity=identity,adv=adv.cpu(),momentum=momentum.cpu(),trace=prefix,di=di.get_state()),temporary)
                os.replace(temporary,fork)
            di_state = di.get_state()
            fork_hash = sha(fork)
            for c in configs:
                path = image_receipt(c,iid)
                if valid_receipt(path,c):
                    if read(path)["shared_prefix_sha256"] != fork_hash:
                        raise ValueError("Paired result was produced from a different fork")
                    continue
                di.set_state(di_state)
                fork_momentum = torch.zeros_like(momentum) if restart_momentum and c is candidate else momentum.clone()
                final,_,suffix = advance(clean,adv.clone(),fork_momentum,di,row,c,FORK_STEP,c["steps"])
                path.parent.mkdir(parents=True,exist_ok=True)
                files = {}
                for name,image in (("clean",clean),("adv",final)):
                    output = path.parent/f"{name}.png"
                    tmp = output.with_suffix(".tmp.png")
                    save_png_tensor(image.detach()[0],tmp)
                    os.replace(tmp,output)
                    files[name]=str(output)
                linf = assert_png_linf(files["clean"],files["adv"],epsilon=radius)
                channels = (abs(pixels(files["adv"])-pixels(files["clean"]))==8).mean()
                atomic(path,dict(status="COMPLETE",science=digest(scientific(c)),condition=c["id"],image_id=iid,
                    steps=c["steps"],target_access=False,linf_png=linf,**files,png_hashes={p:sha(p) for p in files.values()},
                    shared_prefix_sha256=fork_hash,trace=prefix+suffix,bound_fraction=float(channels),
                    seconds=time.monotonic()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
                print("FROZEN",c["label"],iid,flush=True)
    finally:
        for model in models:
            model.close()


def report(control,candidate,cohort):
    from common import image_receipt

    for row in cohort:
        key = digest(row["image_id"])[:18]
        records = [read(image_receipt(c,row["image_id"])) for c in (control,candidate)]
        expected = sha(ROOT/"forks"/f"{key}.pt")
        if ({r["shared_prefix_sha256"] for r in records} != {expected}
                or records[0]["trace"][:FORK_STEP] != records[1]["trace"][:FORK_STEP]):
            raise ValueError("Comparison requires the same optimizer prefix")
    pilot.ROOT = pilot.ARCHIVE = ROOT
    pilot.report(control,candidate,cohort)
    r = read(ROOT/"summary.json")
    atomic(ROOT/"decision.json",{
        "N":r["N"], "shared_prefix_verified":True,"net_gain":r["paired_wins"]-r["paired_losses"],
        "p":r["exploratory_p"],"statistically_supported":r["N"]==50 and r["paired_wins"]>r["paired_losses"] and r["exploratory_p"]<.05,
    })


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","attack","evaluate","report"))
    parser.add_argument("--split",choices=("smoke","confirm"),default="smoke")
    args = parser.parse_args()
    ROOT = ROOT/args.split
    os.environ["V8_OUTPUT_ROOT"] = str(ROOT)
    engine.RUN = ROOT
    engine.BASELINE_SESSIONS = pilot.BASELINE_GENERATION
    sys.path.insert(0,str(engine.EXP/"stage12_joint24h"))
    from common import ROOT as worker_root
    if worker_root != ROOT:
        raise RuntimeError("Worker root differs")
    control,candidate,cohort = setup(args.split)
    if args.phase=="attack":
        attack((control,candidate),cohort)
    elif args.phase=="evaluate":
        engine.evaluate((control,candidate),cohort)
    elif args.phase=="report":
        report(control,candidate,cohort)


if __name__=="__main__":
    main()
