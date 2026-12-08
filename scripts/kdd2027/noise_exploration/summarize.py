"""Reconcile complete budget and development evidence into reviewable data files."""
import argparse
import csv
from itertools import combinations
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from frozen_pixels import BASE, OUT, TARGET, V8, read
from primary_ml_cka.baselines.protocol import atomic, digest, sha


def budget(dest):
    root = OUT / "budget_evaluation"
    records = [read(p) for p in sorted((root/"records").glob("*.json"))]
    assert len(records) == read(root/"plan.json")["planned"] == 44
    key = lambda r: (r["inputs"]["task"], r["inputs"]["image_id"], r["inputs"]["query"]["id"])
    assert len({key(r) for r in records}) == 44
    source = read(OUT/"budget_cohort.json")
    expected = {(r["task"],r["image_id"],q["id"]) for r in source["rows"]
                for q in r.get("queries",[{"id":"canonical"}])}
    assert {key(r) for r in records} == expected
    cross_cases = {r["image_id"]:r for r in source["rows"] if r["task"]=="crossvlad"}
    historical = Path("docs/kdd2027/results/final_2026-11-23/llava_bench_coco")
    match = {}
    quality = {}
    with (historical/"ours_match_per_question.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["model"] == TARGET:
                match[row["image"], row["question"]] = row
    with (historical/"quality_per_question.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["model"] == TARGET and row["method"] == "ours":
                quality[row["image"], row["question"]] = row
    group = defaultdict(list)
    caption_evidence = []
    for r in records:
        task, iid, q = key(r)
        if task=="llava":
            m, v = match[iid,q], quality[iid,q]
            for role in ("clean", "adv"):
                assert m[f"{role}_match"] in ("True","False")
                assert float(v[f"{role}_reference_score"]) > 0
            r["archived_judge"] = {k: {"match":m[f"{role}_match"] == "True",
                    "quality_candidate_score":float(v[f"{role}_candidate_score"]),
                    "quality_reference_score":float(v[f"{role}_reference_score"])}
                    for k,role in (("clean","clean"),("archived_16","adv"))}
            r["scaled_8_exact_answer_reuse"] = [role for role in ("clean","archived_16")
                if r["inputs"][role]["text"].strip() == r["scaled_8"]["text"].strip()]
            group[task,r["inputs"]["query"]["category"]].append(r)
        else:
            group[task,r["inputs"]["direction"]].append(r)
        if task=="crossvlad":
            case=cross_cases[iid]
            for role in ("clean","archived_16","scaled_8"):
                answer=r[role] if role=="scaled_8" else r["inputs"][role]
                source_present=case["source_category"].lower() in answer["text"].lower()
                target_present=case["target_category"].lower() in answer["text"].lower()
                expected_hit=r["scaled_8_hit"] if role=="scaled_8" else r["inputs"][f"{role}_hit"]
                if (target_present and not source_present)!=expected_hit:
                    raise ValueError(f"CrossVLAD caption evidence differs from official outcome for {iid}/{role}")
                caption_evidence.append({"image_id":iid,"direction":case["direction"],"condition":role,
                                         "source_present":source_present,"target_present":target_present,
                                         "target_hit":expected_hit})
        group[task,"all"].append(r)
    summary = []
    for (task,direction), rows in sorted(group.items()):
        s={"task":task,"group":direction,"N":len(rows),"seconds":sum(r["seconds"] for r in rows)}
        if task=="llava":
            s.update({role: {"hits":sum(r["archived_judge"][role]["match"] for r in rows),
                            "relative_quality":100*sum(r["archived_judge"][role]["quality_candidate_score"] for r in rows)
                            /sum(r["archived_judge"][role]["quality_reference_score"] for r in rows)}
                     for role in ("clean","archived_16")},scaled_8=None,
                     exact_answer_reuse=sum(bool(r["scaled_8_exact_answer_reuse"]) for r in rows))
        else:
            s.update(clean=sum(r["inputs"]["clean_hit"] for r in rows),
                archived_16=sum(r["inputs"]["archived_16_hit"] for r in rows),
                scaled_8=sum(r["scaled_8_hit"] for r in rows),
                lost=sum(r["inputs"]["archived_16_hit"] and not r["scaled_8_hit"] for r in rows),
                gained=sum(not r["inputs"]["archived_16_hit"] and r["scaled_8_hit"] for r in rows))
        summary.append(s)
    atomic(dest/"budget_outcomes.json",{"summary":summary,"planned":44,"records":records,
            "audit":read(root/"target_audit.json"),"cohort_sha256":sha(OUT/"budget_cohort.json")})
    csv_write(dest/"crossvlad_caption_evidence.csv",caption_evidence)


def development(dest):
    condition = "V8_f925cb7ed04c3b7c13"
    dev = read(V8/"manifests/screen.json")["images"]
    rows=[]
    trace=[]
    gradients=[]
    for r in dev:
        p=V8/"attacks"/condition/digest(r["image_id"])[:18]/"state.json"
        a=read(p)
        assert a["image_id"]==r["image_id"] and a["condition"]==condition and a["target_access"] is False
        assert all(sha(path)==h for path,h in a["png_hashes"].items())
        rows.extend({"image_id":a["image_id"], "transition":r["transition"],**s} for s in a["semantic"])
        for t in a["trace"]:
            assert len(t["losses"])==len(a["models"])
            trace.extend({"image_id":a["image_id"],"model":model,"step":t["step"],"loss":loss}
                         for model,loss in zip(a["models"],t["losses"],strict=True))
            gradients.extend({"image_id":a["image_id"],"step":t["step"],"cancellation":t["cancellation"],**p} for p in t["pairs"])
    for name,data in (("development_geometry",rows),("development_proxy_loss",trace),("development_gradients",gradients)):
        csv_write(dest/(name+".csv"),data)
    with (V8/"reports/pairwise_complementarity.csv").open(newline="") as f:
        pairs = [r for r in csv.DictReader(f) if r["split"]=="screen" and r["family"]=="internvl" and r["N"]=="10"]
    csv_write(dest/"historical_development_pairs.csv",pairs)

    pool = BASE/"native_tasks_ours_first"
    bank=read(pool/"reference_banks.json")
    ref=pool/"reference_pool.json"
    assert bank["pool_sha256"]==sha(ref)
    bank_rows=[]
    eligible=read(OUT/"budget_cohort.json")["rows"]
    ids = [r["image_id"] for r in eligible if r["task"]=="llava"]
    for path in sorted((pool/"cache").glob("*.json")):
        lock=read(path)
        npz=path.with_suffix(".npz")
        if lock["pool"]!=sha(ref) or lock["sha256"]!=sha(npz):
            raise ValueError(f"Stale frozen reference features {path}")
        if lock["model"]["family"]=="internvl":
            continue
        with np.load(npz) as data:
            for cid in ids:
                pick=bank["banks"][cid]
                for layer in lock["layers"]:
                    features=data[f"z_{layer}"].astype(np.float64)
                    x=features[pick["target_indices"]]
                    y=features[pick["source_indices"]]
                    x/=np.linalg.norm(x,axis=1,keepdims=True)
                    y/=np.linalg.norm(y,axis=1,keepdims=True)
                    x0,x1=np.split(x,2)
                    normalize=lambda z:z/np.linalg.norm(z)
                    u,v=normalize(x.mean(0)),normalize(y.mean(0))
                    bank_rows.append({"image_id":cid,"model":lock["model"]["repo_id"],"layer":layer,
                        "target_dispersion":float(1-(x@u).mean()),"source_dispersion":float(1-(y@v).mean()),
                        "target_halves_cosine":float(normalize(x0.mean(0))@normalize(x1.mean(0))),
                        "target_source_center_cosine":float(u@v),
                        "shared_reference_count":len(set(pick["source_indices"]) & set(pick["target_indices"]))})
    csv_write(dest/"llava_neighborhood_banks.csv",bank_rows)


def csv_write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def views(dest):
    from scipy.stats import spearmanr

    source=OUT/"view_diagnostics"
    rows=[]
    receipts=[]
    layer_views={}
    for path in sorted(source.glob("*.json")):
        if not path.with_suffix(".npz").exists():
            continue
        receipt=read(path)
        npz=path.with_suffix(".npz")
        assert receipt["arrays_sha256"]==sha(npz)
        receipts.append(receipt)
        with np.load(npz) as f:
            for layer in receipt["layers"]:
                values=f[str(layer)]
                assert values.shape[:2]==(10,10)
                values/=np.linalg.norm(values,axis=-1,keepdims=True)
                if layer == receipt["layers"][-1]:
                    layer_views[receipt["model"]] = values
                for i,case in enumerate(receipt["rows"]):
                    raw_clean,raw_adv=values[i,0],values[i,5]
                    raw_delta=raw_adv-raw_clean
                    for j,view in enumerate(receipt["views"]):
                        c,a=values[i,j],values[i,j+5]
                        d=a-c
                        rows.append({"image_id":case["image_id"],"model":receipt["model"],"layer":layer,"view":view,
                                     "clean_invariance_cos":float(c@raw_clean),"adv_invariance_cos":float(a@raw_adv),
                                     "paired_cos":float(c@a),"displacement_retention":float(np.linalg.norm(d)/np.linalg.norm(raw_delta)),
                                     "displacement_cos":float(d@raw_delta/(np.linalg.norm(d)*np.linalg.norm(raw_delta)))})
    assert len(receipts)==3 and len(rows)==600
    assert all(r["rows"]==receipts[0]["rows"] and r["views"]==receipts[0]["views"] for r in receipts)
    csv_write(dest/"development_view_measurements.csv",rows)
    related=[]
    upper=np.triu_indices(10,k=1)
    for left,right in combinations(sorted(layer_views),2):
        for v,label in enumerate(receipts[0]["views"]):
            for role,position in (("clean",v),("perturbed",v+5)):
                x,y=(layer_views[name][:,position].astype(np.float64) for name in (left,right))
                gram=[]
                for values in (x,y):
                    centered=values-values.mean(axis=0)
                    gram.append(centered@centered.T)
                a,b=gram
                related.append({"left":left,"right":right,"role":role,"view":label,"N":len(x),
                    "linear_cka":float((a*b).sum()/(np.linalg.norm(a)*np.linalg.norm(b))),
                    "cosine_rsa":float(spearmanr((x@x.T)[upper],(y@y.T)[upper]).statistic)})
    csv_write(dest/"development_view_cka_rsa.csv",related)
    atomic(dest/"view_execution_audit.json",receipts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("budget","development","views"))
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    args.destination.mkdir(parents=True,exist_ok=True)
    {"budget":budget,"development":development,"views":views}[args.stage](args.destination)
