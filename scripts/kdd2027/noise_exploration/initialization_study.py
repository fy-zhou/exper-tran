"""Matched 8/255 initialization ablation with frozen baseline PNGs."""
import argparse
from math import comb
import os
import sys

from commercial_baseline_8 import DIRECTIONS, frozen_paths
from frozen_pixels import OUT, V8, read
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha
import step_smoke as engine

RUN = OUT / "initialization_study_8"
SOURCE_METHODS = ("foa_attack", "m_attack", "pgd")
ARMS = ("random", "zero", *SOURCE_METHODS)


def prepare(n):
    root=RUN/str(n)
    final=V8/"manifests/final150.json"
    rows=read(final)["images"]
    groups={t:sorted((r for r in rows if r["transition"]==t),key=lambda r:digest(["init",42,r["image_id"]]))
            for t in DIRECTIONS}
    if len(rows)!=150 or any(len(group)!=30 for group in groups.values()):
        raise ValueError("Expected canonical five-direction cohort")
    examples=[groups[t][i] for i in range(n//5) for t in DIRECTIONS]
    sources={}
    for row in examples:
        sources[row["image_id"]]={}
        for method in SOURCE_METHODS:
            receipt, _, adv=frozen_paths(method,row)
            sources[row["image_id"]][method]={"receipt":str(receipt),"receipt_sha256":sha(receipt),
                 "png":str(adv),"png_sha256":sha(adv),"source_steps":read(receipt)["steps"]}
    template=OUT/"step_smoke_8/protocol.json"
    protocol={"driver_sha256":sha(__file__),"engine_sha256":sha(engine.__file__),"cohort_sha256":sha(final),
        "optimizer_template_sha256":sha(template),"N":n,"arms":list(ARMS),"radius":8/255,"refine_steps":50,
        "selection":"Fixed ImageNet benchmark subset by direction and salted image ID. Exploratory paired ablation.",
        "evaluation":"InternVL3.5-8B held-out family. Cases overlap the ImageNet benchmark and are not independent confirmation.",
        "sources":sources}
    freeze(root/"protocol.json",protocol)
    freeze(root/"images.json",examples)
    original=read(template)["settings"]
    control=next(engine.conditions(original,"initialization"))
    configs=[]
    for arm in ARMS + tuple(f"{m}_only" for m in SOURCE_METHODS):
        c=dict(control,label=arm,initialization_base=arm.removesuffix("_only"),steps=0 if arm.endswith("_only") else 50)
        c["init_protocol_sha256"]=sha(root/"protocol.json")
        c["id"]="init8_"+arm+"_"+digest(c)[:12]
        configs.append(c)
    cache=root/"cache/refs"
    cache.mkdir(parents=True,exist_ok=True)
    for p in (OUT/"step_smoke_8/cache/refs").iterdir():
        if p.suffix in (".npz",".json") and not (cache/p.name).exists():
            (cache/p.name).symlink_to(p.resolve())
    return configs,examples,sources


def initial_state(sources):
    import torch
    from primary_ml_cka.artifacts.png import load_png_tensor
    from pathlib import Path

    def select(config,row,clean,rng):
        base=config["initialization_base"]
        if base=="zero":
            return clean.clone()
        if base=="random":
            return clean+torch.empty_like(clean).uniform_(-8/255,8/255,generator=rng)
        source=sources[row["image_id"]][base]
        path=Path(source["png"])
        if sha(path)!=source["png_sha256"] or sha(source["receipt"])!=source["receipt_sha256"]:
            raise ValueError("Frozen initializer changed")
        return load_png_tensor(path)[None].to(clean)
    return select


def comparison(samples, a, b):
    won=sum(r[b] and not r[a] for r in samples)
    lost=sum(r[a] and not r[b] for r in samples)
    total=won+lost
    p=min(1.,2*sum(comb(total,i) for i in range(min(won,lost)+1))/2**total)
    return {"from":a,"to":b,"wins":won,"losses":lost,"unadjusted_exact_p":p}


def report(root,configs,examples):
    from common import image_receipt,valid_receipt
    data=[]
    for row in examples:
        sample={"image_id":row["image_id"],"direction":row["transition"]}
        for c in configs:
            path=image_receipt(c,row["image_id"])
            predicted=root/"validation"/c["id"]/f"{path.parent.name}.json"
            record=read(predicted)
            if (not valid_receipt(path,c) or record["inputs"]["receipt_sha256"]!=sha(path)
                    or record["inputs"]["image_id"]!=row["image_id"] or record["inputs"]["target"]!=row["target"]):
                raise ValueError("Missing or mismatched evaluation provenance")
            sample[c["label"]]=bool(record["hit"])
        data.append(sample)
    n=len(data)
    counts={c["label"]:sum(row[c["label"]] for row in data) for c in configs}
    comparisons=[comparison(data,"random",arm) for arm in ARMS if arm!="random"]
    comparisons.extend(comparison(data,method+"_only",method) for method in SOURCE_METHODS)
    atomic(root/"summary.json",{"N":n,"hits_by_arm":counts,"pairwise":comparisons,"images":data})
    print({"N":n,"hits_by_arm":counts},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","attack","evaluate","report"))
    parser.add_argument("--images",type=int,choices=(10,20),default=10)
    args=parser.parse_args()
    root=RUN/str(args.images)
    os.environ["V8_OUTPUT_ROOT"]=str(root)
    engine.RUN=root
    sys.path.insert(0,str(engine.EXP/"stage12_joint24h"))
    from common import ROOT as worker_root
    if worker_root!=root:
        raise RuntimeError("Unexpected worker output path")
    configs,examples,sources=prepare(args.images)
    if args.phase=="attack":
        engine.attack(configs,examples,initial_state=initial_state(sources))
    elif args.phase=="evaluate":
        engine.evaluate(configs,examples)
    elif args.phase=="report":
        report(root,configs,examples)
