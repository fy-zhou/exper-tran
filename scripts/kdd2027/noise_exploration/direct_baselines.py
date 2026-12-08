"""Reproduce compatible formal baseline rows with only the L-infinity limit changed."""
import argparse
from pathlib import Path
import sys
import time

from frozen_pixels import BASE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import PROXIES, atomic, digest, freeze, sha, valid_receipt

EPS = 8 / 255
CACHE = Path("/ephemeral/kdd2027-noise/hub")
UPSTREAM = Path("/home/ubuntu/baseline-upstreams")
ROOT = Path(__file__).resolve().parents[3]
RUN = OUT / "direct8"

SUPPORTED = {
    "imagenet": ("pgd", "mi_fgsm", "m_attack", "foa_attack"),
    "crossvlad": ("m_attack", "foa_attack"),
    "llava": ("pgd", "mi_fgsm", "m_attack", "foa_attack"),
}


def archive(task, method):
    steps = 300 if method in ("m_attack", "foa_attack") and task != "llava" else 50
    if task == "imagenet":
        name = "final150_300_87488fbb38aae77f36" if steps == 300 else "final150_50_206015cb1202ed50f1"
        old = BASE / "runs" / name / "method_lock.json"
        manifest = BASE / "manifests/final150.json"
        lock = read(old)
        if lock["manifest_sha256"] != sha(manifest) or lock["steps"] != steps or lock["models"] != PROXIES:
            raise ValueError("Archived ImageNet lock mismatch")
        return old, read(manifest)["images"], steps
    if task == "crossvlad":
        directory = BASE / "crossvlad85/runs"
        pattern = f"crossvlad_{method}_all_*/lock.json"
    else:
        directory = BASE / "nov21_dataset_expansion/runs"
        pattern = f"llava_bench_coco_{method}_30_50_*/lock.json"
    old, = sorted(directory.glob(pattern))
    lock = read(old)
    if lock["config"]["steps"] != steps or lock["config"]["epsilon"] != 16 / 255:
        raise ValueError("Archived baseline budget mismatch")
    return old, lock["manifest"]["images"], steps


def job(task, method):
    if method not in SUPPORTED[task]:
        raise ValueError("Method is not implemented for this archived task")
    old, rows, steps = archive(task, method)
    if len(rows) != {"imagenet":150,"crossvlad":85,"llava":30}[task]:
        raise ValueError("Unexpected formal denominator")
    root = RUN / "baseline" / task / method
    lock = {"parent":str(old),"parent_sha256":sha(old),"rows":rows,"epsilon":EPS,"steps":steps,
            "method":method,"proxies":PROXIES,"seed":42,"driver_sha256":sha(__file__),
            "core_sha256":sha(ROOT/"src/primary_ml_cka/baselines/feature_attacks.py"),
            "scope":"direct reduced-budget replay of the archived formal baseline"}
    freeze(root/"lock.json",lock)
    return root,lock,rows


def attack(task, method, limit):
    import torch
    from primary_ml_cka.baselines.clip_features import ClipFeatures
    from primary_ml_cka.baselines import feature_attacks
    root,lock,rows=job(task,method)
    if limit:
        rows=rows[:limit]
    pending=[]
    for row in rows:
        dest=root/"attacks"/digest(row["image_id"])[:18]
        signature=digest([lock,row])
        if not valid_receipt(dest/"receipt.json",signature):
            pending.append((row,dest,signature))
    if not pending:
        return
    if method=="foa_attack" and task!="imagenet":
        sys.path.insert(0,str(ROOT/"scripts/kdd2027/extension"))
        import native_methods
        feature_attacks.bounded_kmeans=native_methods.pinned_kmeans(UPSTREAM)
    if any(v["status"]!="AVAILABLE" for v in campaign.snapshots(CACHE,PROXIES).values()):
        raise ValueError("Pinned baseline weights are incomplete")
    models=[ClipFeatures(name,CACHE) for name in PROXIES]
    atomic(root/"bf16_proxies.json",[model.audit for model in models])
    for row,dest,signature in pending:
        try:
            for role in ("clean","target_reference"):
                if sha(row[role])!=row[role+"_sha256"]:
                    raise ValueError("Changed archived input")
            clean, reference=(campaign.load_image(row[k]) for k in ("clean","target_reference"))
            seed=int(digest([42,row["image_id"],method])[:8],16)
            started=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            adv,trace=feature_attacks.run_feature_attack(method,models,clean,reference,steps=lock["steps"],
                                   seed=seed,upstream_root=UPSTREAM,epsilon=EPS)
            if not torch.isfinite(adv).all() or (adv-clean).abs().max()>EPS+1e-7:
                raise ValueError("Invalid raw-pixel result")
            dest.mkdir(parents=True,exist_ok=True)
            png=dest/"adv.png"
            campaign.save_png(png,adv)
            linf=float((campaign.load_image(png)-clean).abs().max())
            if linf>EPS+1e-7:
                raise ValueError("Saved PNG exceeds the reduced budget")
            atomic(dest/"optimization.json",trace)
            atomic(dest/"receipt.json",{"signature":signature,"image_id":row["image_id"],
                "status":"ATTACK_FROZEN","target_access":False,"adv":str(png),"linf_png":linf,"steps":lock["steps"],
                "seed":seed,"png_hashes":{row["clean"]:row["clean_sha256"],str(png):sha(png)},
                "seconds":time.monotonic()-started,"peak_reserved_bytes":torch.cuda.max_memory_reserved()})
            print("FROZEN",task,method,row["image_id"],flush=True)
        except Exception as error:
            atomic(dest/"failure.json",{"type":type(error).__name__,"reason":str(error)})
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","attack"))
    parser.add_argument("task",choices=SUPPORTED)
    parser.add_argument("method")
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    if args.phase=="prepare":
        job(args.task,args.method)
    else:
        with campaign.gpu_owner(BASE):
            attack(args.task,args.method,args.limit)
