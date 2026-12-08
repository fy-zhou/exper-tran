"""Compare the geometry and convergence of already frozen budget pairs."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from direct_baselines import RUN
from frozen_pixels import BASE, OUT, V8, pixels, read, stats
from primary_ml_cka.baselines.protocol import atomic, digest, sha
from summarize import csv_write

DEST = OUT / "noise_budget_geometry"
PROFILES = {"imagenet":150,"crossvlad":85,"llava":30}
FAMILIES = ("internvl","qwen","gemma4")


def files(task,family,manifest):
    if task=="imagenet":
        lock=V8/"paper_closeout/final_method_lock.json"
        v16=read(lock)["families"][family]["uniform"]["condition"]["id"]
        v8=read(RUN/"ours/imagenet"/f"{family}_lock.json")["config"]["id"]
        roots=V8/"attacks"/v16,RUN/"ours/imagenet/attacks"/v8
        rows=manifest
        receipt="state.json"
    else:
        parent=BASE/("crossvlad85" if task=="crossvlad" else "native_tasks_ours_first")
        pattern=f"crossvlad_ours_{family}_*/lock.json" if task=="crossvlad" else f"llava_bench_coco_{family}_30_*/lock.json"
        source,=(parent/"runs").glob(pattern)
        roots=source.parent/"attacks",RUN/"ours"/task/family/"attacks"
        rows=read(source)["manifest"]["images"]
        receipt="receipt.json"
    if len(rows)!=PROFILES[task]:
        raise ValueError("Unexpected image denominator")
    for row in rows:
        tag=digest(row["image_id"])[:18]
        yield row,tuple(r/tag/receipt for r in roots)


def load_noise(path,budget,iid):
    receipt=read(path)
    if receipt["target_access"] is not False or receipt["steps"]!=50 or receipt["image_id"]!=iid:
        raise ValueError(f"Invalid archived receipt {path}")
    paths=receipt["clean"],receipt["adv"]
    if any(sha(p)!=receipt["png_hashes"][p] for p in paths):
        raise ValueError(f"Invalid image hash {path}")
    clean,adv=map(pixels,paths)
    noise=adv-clean
    if not 0<np.abs(noise).max()<=budget:
        raise ValueError(f"Invalid budget on disk {path}")
    if path.name=="state.json":
        trace=receipt["trace"]
    else:
        original=path
        visited=set()
        while not original.with_name("optimization.json").is_file():
            if original in visited:
                raise ValueError(f"Cyclic optimization receipt: {original}")
            visited.add(original)
            current=read(original)
            parent=Path(current["reuse_receipt"])
            if sha(parent)!=current["reuse_receipt_sha256"] or read(parent)["png_hashes"]!=receipt["png_hashes"]:
                raise ValueError(f"Reused optimization trace differs: {parent}")
            original=parent
        trace=read(original.with_name("optimization.json"))
    values=np.array([e["losses"] for e in trace])
    if values.shape!=(50,3) or not np.isfinite(values).all():
        raise ValueError(f"Invalid loss trace {path}")
    return clean,noise,values


def roi_share(delta,annotation):
    x,y,w,h=annotation["source_object_boxes"][0]
    width,height=annotation["image_width"],annotation["image_height"]
    bounds=(int(x*224/width),int(y*224/height),int((x+w)*224/width),int((y+h)*224/height))
    a,b,c,d=(min(224,max(0,v)) for v in bounds)
    if c<=a or d<=b:
        raise ValueError("Invalid realized source box")
    power=np.square(delta.astype(np.float64))
    return float(power[b:d,a:c].sum()/power.sum()),(d-b)*(c-a)/(224*224)


def compare(x,y):
    x,y=x.astype(np.float64),y.astype(np.float64)
    return float(np.vdot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    rows=[]
    manifest=read(V8/"manifests/final150.json")["images"]
    for family in FAMILIES:
        for task in PROFILES:
            inference=sorted((RUN/"evaluation"/family/task/"ours").glob("*.json"))
            by_id=defaultdict(list)
            for path in inference:
                value=read(path)
                by_id[value["inputs"]["image_id"]].append(value)
            for row,paths in files(task,family,manifest):
                iid=row["image_id"]
                clean,a,loss_a=load_noise(paths[0],16,iid)
                clean8,b,loss_b=load_noise(paths[1],8,iid)
                if not np.array_equal(clean,clean8):
                    raise ValueError("Paired clean pixel mismatch")
                raw=by_id[iid]
                if len(raw)!=(3 if task=="llava" else 1) or any(r["inputs"]["receipt_sha256"]!=sha(paths[1]) for r in raw):
                    raise ValueError("Outcome and frozen image provenance disagree")
                record={"family":family,"task":task,"image_id":iid,"group":raw[0]["inputs"]["group"],
                    "direct16_direct8_cosine":compare(a,b),"scaled16_direct8_cosine":compare(np.rint(a/2),b),
                    "identical_sign_fraction":float((np.sign(a)==np.sign(b)).mean()),
                    "roi_area_fraction":None,"roi_energy_16":None,"roi_energy_8":None,
                    "old_hit":None,"new_hit":None}
                if task=="crossvlad":
                    record["roi_energy_16"],record["roi_area_fraction"]=roi_share(a,row["official_label"])
                    record["roi_energy_8"],_=roi_share(b,row["official_label"])
                if task!="llava":
                    record.update(old_hit=raw[0]["archived_16"]["hit"],new_hit=raw[0]["adv"]["hit"])
                for budget,noise,loss in ((16,a,loss_a),(8,b,loss_b)):
                    record.update({f"{key}_{budget}":v for key,v in stats(noise).items()})
                    for step in (1,10,25,40,50):
                        record[f"mean_proxy_loss_step{step}_{budget}"]=float(loss[step-1].mean())
                rows.append(record)
    if len(rows)!=795:
        raise ValueError("Incomplete direct-budget pair set")
    csv_write(DEST/"paired_noise.csv",rows)
    groups=defaultdict(list)
    for r in rows:
        groups[r["task"],"all"].append(r)
        if r["old_hit"]:
            groups[r["task"],"retained" if r["new_hit"] else "lost"].append(r)
    report=[]
    for (task,group),values in sorted(groups.items()):
        metrics={k:mean(r[k] for r in values) for k in values[0]
                 if k not in ("old_hit","new_hit") and isinstance(values[0][k],float)}
        report.append({"task":task,"outcome":group,"N":len(values),"unique_images":len({r["image_id"] for r in values}),**metrics})
    atomic(DEST/"noise_geometry.json",{"pairs":len(rows),"groups":report,
        "paired_noise_csv_sha256":sha(DEST/"paired_noise.csv"),
        "note":"observational; instances repeated across families; no new images or target inferences"})
    print(f"Verified and compared {len(rows)} direct 8/255 and 16/255 image pairs",flush=True)


if __name__=="__main__":
    main()
