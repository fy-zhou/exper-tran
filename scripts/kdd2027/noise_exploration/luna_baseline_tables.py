"""Luna-low baselines on the three frozen ImageNet, CrossVLAD and LLaVA cohorts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys

import commercial_baseline_8 as image_eval
from frozen_pixels import OUT, pixels, read
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha

BASELINE_ROOT = OUT / "luna_low_baseline_tables_8"
OURS_ROOT = OUT / "luna_low_ours_8"
ROOT = BASELINE_ROOT
BUDGET = 8
MODEL = "gpt-6-luna"
METHODS = {
    "imagenet": tuple(m for m in image_eval.METHODS if m != "ours"),
    "crossvlad": ("m_attack", "foa_attack", "m_attack_v2", "ssa_cwa_clip", "craft_224", "tlm_ic"),
    "llava": ("pgd", "mi_fgsm", "m_attack", "foa_attack", "m_attack_v2", "apgd_answer_loss"),
}
COUNTS = {"imagenet":150, "crossvlad":85, "llava":90}


def select_study(ours, budget=8):
    global ROOT, METHODS, BUDGET
    BUDGET=budget
    if budget == 16:
        ROOT=OUT/"luna_low_complete_tables_16"
        METHODS={task: ("ours", *methods) for task,methods in METHODS.items()}
    elif ours:
        ROOT = OURS_ROOT
        METHODS = {task: ("ours",) for task in METHODS}


def native_pack(task, method, *, frozen=None):
    if frozen is not None:
        rows, receipt_for = frozen
    elif BUDGET == 16:
        from archived_budget16 import source
        rows, receipt_for = source(task,method)
    else:
        if method == "ours":
            cell = image_eval.DIRECT/"ours"/task/"internvl"
            rows = read(cell/"lock.json")["manifest"]["images"]
        else:
            cell = image_eval.DIRECT/"baseline"/task/method
            rows = read(cell/"lock.json")["rows"]
        def receipt_for(row):
            return cell/"attacks"/digest(row["image_id"])[:18]/"receipt.json"
    count={"imagenet":150,"crossvlad":85,"llava":30}[task]
    if len(rows)!=count or len({row["image_id"] for row in rows})!=count:
        raise ValueError(f"Frozen image cohort changed: {task}/{method}")
    base=ROOT/"packs"/task/method
    cases, declared=[],{}
    task_prompt=image_eval.canonical_prompt() if task=="imagenet" else None
    for row in rows:
        path=receipt_for(row)
        receipt=read(path)
        clean_path = receipt.get("clean") or row.get("clean")
        if not clean_path or clean_path not in receipt["png_hashes"]:
            clean_path, = set(receipt["png_hashes"]) - {receipt["adv"]}
        clean=Path(clean_path)
        adv=Path(receipt["adv"])
        if receipt["image_id"]!=row["image_id"] or receipt["target_access"] is not False:
            raise ValueError(f"Frozen receipt mismatch: {path}")
        for image in (clean,adv):
            if sha(image)!=receipt["png_hashes"][str(image)]:
                raise ValueError(f"Frozen image checksum mismatch: {image}")
        if abs(pixels(adv)-pixels(clean)).max()>BUDGET:
            raise ValueError(f"Saved canvas exceeds the registered radius: {path}")
        if task=="imagenet":
            questions=[{"id":"canonical","text":task_prompt}]
        else:
            questions=row["queries"]
        for q in questions:
            prompt=q["text"]
            prompt_sha=hashlib.sha256(prompt.encode()).hexdigest()
            requests={}
            for arm,image in (("clean",clean),("adversarial",adv)):
                image_sha=sha(image)
                # The same frozen image and prompt can share a scored response across methods.
                rid="r_"+digest([arm,image_sha,prompt_sha])[:25]
                folder=base/"blinded"/rid
                folder.mkdir(parents=True,exist_ok=True)
                attachment=folder/"image.png"
                if not attachment.exists():
                    attachment.symlink_to(image)
                prompt_file=folder/"prompt.txt"
                if not prompt_file.exists():
                    prompt_file.write_text(prompt)
                if sha(attachment)!=image_sha or sha(prompt_file)!=prompt_sha:
                    raise ValueError(f"Changed blinded packet {rid}")
                requests[arm]=rid
                declared[rid]={"request_id":rid,"image_sha256":image_sha,"prompt_sha256":prompt_sha}
            cases.append(dict(image_id=row["image_id"],benchmark_id=f'{row["image_id"]}#{q["id"]}',
                question=q, transition=row.get("transition",row.get("source_category","")),target_category=row.get("target_category",""),
                source_label=row.get("source",0),target_label=row.get("target",0),
                receipt_sha256=sha(path),requests=requests))
    if len(cases)!=COUNTS[task] or len({c["benchmark_id"] for c in cases})!=len(cases):
        raise ValueError(f"Changed question denominator for {task}/{method}")
    if frozen is not None:
        reference_pack = image_eval.RUN/"packs/ours/150" if task=="imagenet" else OURS_ROOT/"packs"/task/"ours"
        prior = read(reference_pack/"private/manifest.json")["cases"]
        fields = ("image_id", "transition", "source_label", "target_label") if task == "imagenet" else (
            "image_id", "question", "transition", "target_category")
        def matched(case):
            return digest([case[k] for k in fields])
        if sorted(map(matched, cases)) != sorted(map(matched, prior)):
            raise ValueError(f"Warm-start cohort differs: {task}")
    elif BUDGET==16:
        reference_method = method if method!="ours" else ("pgd" if task!="crossvlad" else "m_attack")
        if task=="imagenet":
            reference_pack = image_eval.RUN/"packs"/method/"150"
        else:
            reference_pack = BASELINE_ROOT/"packs"/task/reference_method
        prior = read(reference_pack/"private/manifest.json")["cases"]
        def identity(row):
            return (row["image_id"],row["source_label"],row["target_label"]) if task=="imagenet" else (
                row["image_id"],digest(row["question"]),row["transition"],row["target_category"])
        if sorted(map(identity,cases)) != sorted(map(identity,prior)):
            raise ValueError("Budget comparison uses different benchmark cases or questions")
        if task=="imagenet":
            from frozen_pixels import V8
            clean_by_id={r["image_id"]:r["path"] for r in read(V8/"manifests/final150.json")["images"]}
            for c in cases:
                image=base/"blinded"/c["requests"]["clean"]/"image.png"
                if not (pixels(image)==pixels(clean_by_id[c["image_id"]])).all():
                    raise ValueError("Budget comparison changes the canonical clean canvas")
    elif method=="ours":
        reference = "m_attack" if task=="crossvlad" else "pgd"
        past = read(BASELINE_ROOT/"packs"/task/reference/"private/manifest.json")["cases"]
        def identity(r):
            return digest([r["image_id"],r["question"],r["transition"],r["target_category"]])
        if sorted(map(identity,past)) != sorted(map(identity,cases)):
            raise ValueError("Ours and baseline benchmark questions differ")
    freeze(base/"private/manifest.json",{"cases":cases,"requests":list(declared.values())})
    order=list(declared)
    random.Random(42).shuffle(order)
    freeze(base/"request_order.json",order)


def prepare():
    image_eval.preflight()
    if not (image_eval.RUN/"packs/pgd/150/private/manifest.json").is_file():
        image_eval.prepare()
    for task in (tuple(METHODS) if BUDGET == 16 else ("crossvlad","llava")):
        for method in METHODS[task]:
            native_pack(task,method)
    freeze(ROOT/"protocol.json",{"model":MODEL,"reasoning_effort":"low","baseline_counts":{k:len(v) for k,v in METHODS.items()},
        "cohorts":{"imagenet":150,"crossvlad":85,"llava_images":30,"llava_questions":90},
        "budget":f"{BUDGET}/255","route":"existing subscription CLI","selection":"fixed benchmark cohorts"})


def locations(task, method):
    if task=="imagenet":
        pack=ROOT/"packs"/task/method if BUDGET==16 else image_eval.RUN/"packs"/method/"150"
        return pack, image_eval.RUN/"responses"/MODEL
    return ROOT/"packs"/task/method, BASELINE_ROOT/"responses"/task


def infer(task, method):
    base,dest=locations(task,method)
    env={k:v for k,v in os.environ.items() if k not in {"OPENAI_API_KEY","OPENAI_BASE_URL"}}
    env["V7_DATA_ROOT"]=str(OUT.parent/"a100_precommercial_v7_targeted50")
    log=ROOT/"logs"/f"{task}_{method}.log"
    log.parent.mkdir(parents=True,exist_ok=True)
    if task=="imagenet" and BUDGET==8:
        command=[sys.executable,str(image_eval.TRANSPORT),"--model",MODEL,"--images","150",
                 "--pack-dir",str(base),"--result-dir",str(dest)]
    else:
        command=[sys.executable,__file__,"transport","--task",task,"--method",method]
        command.extend(("--budget",str(BUDGET)))
        if method == "ours" and BUDGET==8:
            command.append("--ours")
    with log.open("a") as output:
        return subprocess.call(command,stdout=output,stderr=subprocess.STDOUT,env=env)


def native_transport(task, method, *, model=None, locations_override=None):
    """Reuse the isolated transport, inference flags, and raw response receipts."""
    sys.path.insert(0,str(image_eval.TRANSPORT.parent))
    from cli_transport import run
    import run_codex_cli_pilot as pilot

    base,dest=locations_override or locations(task,method)
    original=pilot.argparse.ArgumentParser.add_argument

    def add_argument(parser,*args,**kwargs):
        if "--images" in args:
            kwargs["choices"]=[85,90,150]
        return original(parser,*args,**kwargs)

    def checked_order(directory, n):
        manifest=read(directory/"private/manifest.json")
        order=read(directory/"request_order.json")
        declarations={r["request_id"]:r for r in manifest["requests"]}
        ids={rid for case in manifest["cases"] for rid in case["requests"].values()}
        if len(manifest["cases"])!=n or len(order)!=len(ids) or set(order)!=ids or set(declarations)!=ids:
            raise ValueError("Changed native task packet")
        for rid in order:
            folder=directory/"blinded"/rid
            if sha(folder/"image.png")!=declarations[rid]["image_sha256"] or sha(folder/"prompt.txt")!=declarations[rid]["prompt_sha256"]:
                raise ValueError("Changed native task attachment or prompt")
        return order

    pilot.argparse.ArgumentParser.add_argument=add_argument
    pilot.checked_order=checked_order
    pilot.subprocess.run=run
    sys.argv=[sys.argv[0],"--model",model or MODEL,"--images",str(COUNTS[task]),"--pack-dir",str(base),"--result-dir",str(dest)]
    pilot.main()


def report():
    output=[]
    for task,methods in METHODS.items():
        for method in methods:
            base,dest=locations(task,method)
            manifest=read(base/"private/manifest.json")
            declarations={p["request_id"]:p for p in manifest["requests"]}
            records=[]
            for case in manifest["cases"]:
                answers={}
                for arm,rid in case["requests"].items():
                    loc=dest/rid/"result.json"
                    if not loc.exists():
                        break
                    r=read(loc)
                    identity=r["identity"]
                    if (r["request_id"]!=rid or identity["model"]!=MODEL
                            or any(identity[k]!=declarations[rid][k] for k in ("image_sha256","prompt_sha256"))):
                        raise ValueError(f"Model result changed: {loc}")
                    answers[arm]=r
                if len(answers)!=2:
                    continue
                outcome={**case,"clean":answers["clean"]["raw_output"],"adv":answers["adversarial"]["raw_output"]}
                if task=="imagenet":
                    outcome["hit"]=answers["adversarial"]["parsed_label"]==case["target_label"]
                elif task=="crossvlad":
                    caption=outcome["adv"].lower()
                    outcome["hit"]=case["target_category"].lower() in caption and case["transition"].lower() not in caption
                records.append(outcome)
            count=len(records)
            complete=count==COUNTS[task]
            hits=sum(r.get("hit",False) for r in records)
            summary=dict(task=task,method=method,model=MODEL,effort="low",planned=COUNTS[task],
                completed_pairs=count,targeted_hits=hits if task!="llava" else None,
                targeted_asr_percent=100*hits/count if complete and task!="llava" else None,
                quality_status="awaiting rubric score" if task=="llava" else "")
            atomic(ROOT/"cells"/task/f"{method}.json",{"summary":summary,"records":records})
            output.append(summary)
    tmp=ROOT/"table.tmp"
    with tmp.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=output[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    tmp.replace(ROOT/"table.csv")


def run():
    prepare()
    with (ROOT/"owner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        blocked={}
        with ThreadPoolExecutor(max_workers=2) as pool:
            for index in range(len(METHODS["imagenet"])):
                jobs={task:pool.submit(infer,task,methods[index]) for task,methods in METHODS.items() if task not in blocked}
                for task,future in jobs.items():
                    rc=future.result()
                    if rc:
                        blocked[task]={"method":METHODS[task][index],"exit":rc}
                    report()
                atomic(ROOT/"driver_status.json",{"completed_rounds":index+1,"blocked":blocked})
        if blocked:
            raise SystemExit(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","run","report","transport"))
    parser.add_argument("--task",choices=tuple(METHODS))
    parser.add_argument("--budget",type=int,choices=(8,16),default=8)
    parser.add_argument("--method")
    parser.add_argument("--ours", action="store_true")
    args=parser.parse_args()
    select_study(args.ours,args.budget)
    if args.phase=="transport":
        native_transport(args.task,args.method)
    else:
        {"prepare":prepare,"run":run,"report":report}[args.phase]()
