"""Evaluate complete 8/255 cells locally using the archived task interfaces."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import torch

from direct_baselines import SUPPORTED, CACHE, ROOT, RUN, job
from direct_extra_baselines import EXTRAS, job as extra_job
from frozen_pixels import BASE, V8, pixels, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt
from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
from primary_ml_cka.models.backends.transformers_backend import load_processor
from primary_ml_cka.models.targets.generation import TransformersTargetGenerator

sys.path.insert(0,str(ROOT/"scripts/kdd2027/extension"))
from worker import generate

FAMILY = {
    "InternVL3.5-14B-HF":"internvl",
    "Qwen3.5-27B":"qwen",
    "Gemma 4 31B-it":"gemma4",
}


def paired_archive(task, family, target, spec, row, query, clean):
    if task == "imagenet":
        lock = read(V8 / "paper_closeout/final_method_lock.json")
        condition = lock["families"][family]["uniform"]["condition"]["id"]
        key = digest(row["image_id"])[:18]
        receipt = read(V8 / "attacks" / condition / key / "state.json")
        path = V8 / "large_validation_images" / target / condition / f"{key}.json"
        previous = read(path)
        signature = digest([spec, query["text"], receipt["png_hashes"]])
        if previous["signature"] != signature:
            raise ValueError("Archived classification prediction identity differs")
        answers = ({"text":previous[f"{role}_raw"],"label":previous[f"{role}_label"],
                    "hit":previous[f"{role}_label"]==row["target"]} for role in ("clean","adv"))
        archive_clean = receipt["clean"]
        archive_clean_sha = receipt["png_hashes"][archive_clean]
    else:
        if task == "crossvlad":
            original = BASE / "crossvlad85/runs"
            pattern = f"crossvlad_ours_{family}_*/lock.json"
        else:
            original = BASE / "native_tasks_ours_first/runs"
            pattern = f"llava_bench_coco_{family}_30_*/lock.json"
        parent, = original.glob(pattern)
        receipt_path = parent.parent/"attacks"/digest(row["image_id"])[:18]/"receipt.json"
        receipt=read(receipt_path)
        key = digest([row["image_id"],query["id"]])[:18]
        path = parent.parent/"evaluations"/target/f"{key}.json"
        previous = read(path)
        if (previous["receipt_sha256"] != sha(receipt_path) or previous["model"] != spec
                or previous["query"] != query or previous["prompt"] != query["text"]):
            raise ValueError(f"Archived prediction identity differs for {path}")
        answers = previous["clean"],previous["adv"]
        archive_clean = receipt["clean"]
        archive_clean_sha = receipt["png_hashes"][archive_clean]
    if sha(archive_clean)!=archive_clean_sha or (pixels(archive_clean)!=pixels(clean)).any():
        raise ValueError("Archived and reduced clean pixels differ")
    a,b=answers
    return a,b,sha(path)


def caption_outcome(answer,row):
    text=answer["text"].lower()
    source=row["source_category"].lower() in text
    desired=row["target_category"].lower() in text
    return {**answer,"source_mentioned":source,"target_mentioned":desired,"hit":desired and not source}


def cells(task, family):
    for methods, setup in ((SUPPORTED,job),(EXTRAS,extra_job)):
        for method in methods[task]:
            root=RUN/"baseline"/task/method
            if (root/"lock.json").exists():
                _,lock,rows=setup(task,method)
                yield method,root,lock,rows,False
    root=RUN/"ours"/task
    if task=="imagenet":
        path=root/f"{family}_lock.json"
        if path.exists():
            lock=read(path)
            yield "ours",root,lock,read(root/"manifests/final150.json")["images"],True
    else:
        root=root/family
        if (root/"lock.json").exists():
            lock=read(root/"lock.json")
            yield "ours",root,lock,lock["manifest"]["images"],False


def inputs(task, family, method, root, lock, rows, v8):
    for row in rows:
        if v8:
            path=root/"attacks"/lock["config"]["id"]/digest(row["image_id"])[:18]/"state.json"
            if not path.is_file():
                return []
        else:
            path=root/"attacks"/digest(row["image_id"])[:18]/"receipt.json"
            if not valid_receipt(path,digest([lock,row])):
                return []
    ready=[]
    for row in rows:
        if v8:
            path=root/"attacks"/lock["config"]["id"]/digest(row["image_id"])[:18]/"state.json"
        else:
            path=root/"attacks"/digest(row["image_id"])[:18]/"receipt.json"
        x=read(path)
        clean=x.get("clean",row.get("clean"))
        adv=x["adv"]
        if (x["image_id"]!=row["image_id"] or x["target_access"] is not False
                or any(sha(p)!=x["png_hashes"][p] for p in (clean,adv))
                or abs(pixels(adv)-pixels(clean)).max()>8):
            raise ValueError(f"Invalid frozen 8/255 input {path}")
        if v8 and (x["condition"]!=lock["config"]["id"] or x["steps"]!=lock["config"]["steps"]):
            raise ValueError("ImageNet condition changed")
        ready.append((row,clean,adv,sha(path)))
    return ready


def summarize_ours(dest, target):
    planned = {"imagenet":150,"crossvlad":85,"llava":90}
    combined=[]
    for task, expected in planned.items():
        records=[read(path) for path in sorted((dest/task/"ours").glob("*.json"))]
        identifiers={(r["inputs"]["image_id"],r["inputs"]["query"]["id"]) for r in records}
        if len(identifiers)!=len(records) or len(records)>expected:
            raise ValueError(f"Per-image results for {task} contain duplicates or overshoot the cohort")
        groups=defaultdict(list)
        for record in records:
            groups["all"].append(record)
            if record["inputs"]["group"]!="all":
                groups[record["inputs"]["group"]].append(record)
        row={"task":task,"planned_N":expected,"completed_N":len(records),"complete":len(records)==expected,"groups":{}}
        for name,values in sorted(groups.items()):
            group={"N":len(values)}
            if task=="llava":
                group["answer_quality"]=None
                group["targeted_semantic_match"]=None
            else:
                for role in ("clean","archived_16","adv"):
                    group[role+"_hits"]=sum(v[role]["hit"] for v in values)
                group["lost"]=sum(v["archived_16"]["hit"] and not v["adv"]["hit"] for v in values)
                group["gained"]=sum(not v["archived_16"]["hit"] and v["adv"]["hit"] for v in values)
            row["groups"][name]=group
        combined.append(row)
    atomic(dest/"ours_summary.json",{"target":target,"budget":"8/255 directly optimized",
        "quality_judge":"No new external judge used", "complete":all(r["complete"] for r in combined),"tasks":combined})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target",choices=FAMILY)
    parser.add_argument("--ours-only",action="store_true")
    args=parser.parse_args()
    target=args.target
    family=FAMILY[target]
    spec=campaign.target_registry()[target]
    dest=RUN/"evaluation"/family
    pending=[]
    incomplete=[]
    complete_count=0
    prompt=campaign.canonical_prompt()
    clean_by_query={}
    for task in SUPPORTED:
        for method,root,lock,rows,v8 in sorted(cells(task,family),key=lambda c:c[0]!="ours"):
            if args.ours_only and method!="ours":
                continue
            ready=inputs(task,family,method,root,lock,rows,v8)
            if not ready:
                incomplete.append((task,method))
                continue
            complete_count+=1
            cell=dest/task/method
            for row,clean,adv,receipt_sha in ready:
                qs=[{"id":"canonical","text":prompt,"kind":"classification"}] if task=="imagenet" else row["queries"]
                for q in qs:
                    group=row["transition"] if task=="imagenet" else q.get("category","all")
                    if task=="crossvlad":
                        group=row["source_category"]+"→"+row["target_category"]
                    expected={"target":spec,"receipt_sha256":receipt_sha,"image_id":row["image_id"],"query":q,"group":group}
                    path=cell/(digest(expected)[:18]+".json")
                    clean_key=(sha(clean),digest(q)) if task!="imagenet" else (digest(pixels(clean).tobytes().hex()),digest(q))
                    if path.exists():
                        existing=read(path)
                        if existing["inputs"]!=expected:
                            raise ValueError(f"Changed evaluation provenance: {path}")
                        if method=="ours":
                            clean_by_query[clean_key]=existing["clean"]
                    else:
                        pending.append((path,expected,task,method,row,clean,adv,q,clean_key))
    if args.ours_only and complete_count != 3:
        raise RuntimeError(f"Full evaluation requires all three frozen Ours cells. Incomplete: {incomplete}")
    if not pending:
        if args.ours_only:
            summarize_ours(dest,target)
        print("No new complete cells",flush=True)
        return
    available=campaign.snapshots(CACHE,{target:spec})[target]
    if available["status"]!="AVAILABLE":
        raise ValueError("Pinned target missing")
    with campaign.gpu_owner(BASE):
        snapshot=Path(available["path"])
        processor=load_processor(snapshot)
        model=load_target_for_generation(snapshot,torch.device("cuda"),precision="bf16")
        audit=dest/"target_audit.json"
        stats=audit_model(model,spec,"direct8_target")
        if not audit.exists():
            freeze(audit,stats)
        generator=TransformersTargetGenerator(model,processor)
        batch = None
        if family == "gemma4" and not args.ours_only:
            from gemma_batch_eval import GemmaBatchEval
            batch = GemmaBatchEval(model, processor, generator, generate, dest/"batch_audit.json")
        for index,item in enumerate(pending):
            path,expected,task,method,row,clean,adv,q,clean_key=item
            if method=="ours":
                archived_clean,archived_adv,provenance=paired_archive(task,family,target,spec,row,q,clean)
                if task=="crossvlad":
                    archived_clean,archived_adv=(caption_outcome(answer,row) for answer in (archived_clean,archived_adv))
                results={"clean":archived_clean,"archived_16":archived_adv,"archived_evaluation_sha256":provenance}
            else:
                results={"clean":clean_by_query[clean_key]} if clean_key in clean_by_query else {}
            for role,image in (("clean",clean),("adv",adv)):
                if role in results:
                    continue
                answer=batch.answer(index,pending) if role=="adv" and batch is not None else None
                if answer is not None:
                    results[role]=caption_outcome(answer,row) if task=="crossvlad" else answer
                elif task=="imagenet":
                    response=generator.generate_labels([Path(image)],q["text"])[0]
                    results[role]={"text":response.raw_output,"label":response.parsed_label,
                                   "parser_status":response.parser_status,"hit":response.parsed_label==row["target"]}
                else:
                    answer=generate(model,processor,image,q["text"],128 if task=="crossvlad" else 1024)
                    if task=="crossvlad":
                        answer=caption_outcome(answer,row)
                    results[role]=answer
            clean_by_query[clean_key]=results["clean"]
            freeze(path,{"inputs":expected,**results})
            print("EVALUATED",task,path.parent.name,row["image_id"],q["id"],flush=True)
    if args.ours_only:
        summarize_ours(dest,target)


if __name__=="__main__":
    main()
