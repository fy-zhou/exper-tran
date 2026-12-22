"""Matched ImageNet baseline evaluation on the verified subscription CLI."""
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

from frozen_pixels import OUT, V8, pixels, read
from primary_ml_cka.baselines.campaign import canonical_prompt
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha

REPO = Path(__file__).resolve().parents[3]
DIRECT = OUT / "direct8"
RUN = OUT / "commercial_baseline_8"
MODELS = ("gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna")
METHODS = ("ours", "pgd", "mi_fgsm", "m_attack", "foa_attack", "m_attack_v2", "ssa_cwa_clip")
DIRECTIONS = ("T01", "T03", "T05", "T07", "T09")
TRANSPORT = REPO / "scripts/kdd2027/nov21/cli_transport.py"


def frozen_paths(method, row):
    tag = digest(row["image_id"])[:18]
    if method == "ours":
        parent = DIRECT / "ours/imagenet"
        config = read(parent / "internvl_lock.json")["config"]
        path = parent / "attacks" / config["id"] / tag / "state.json"
    else:
        parent = DIRECT if method != "foa_attack" else DIRECT / "recovery/imagenet_foa_pinned"
        path = parent / "baseline/imagenet" / method / "attacks" / tag / "receipt.json"
    receipt = read(path)
    if receipt["image_id"] != row["image_id"] or receipt["target_access"] is not False:
        raise ValueError(f"Wrong frozen image identity: {path}")
    clean = Path(receipt.get("clean") or row["path"])
    if str(clean) not in receipt["png_hashes"]:
        clean_path, = set(receipt["png_hashes"]) - {receipt["adv"]}
        clean = Path(clean_path)
    adv = Path(receipt["adv"])
    for image in (clean, adv):
        if sha(image) != receipt["png_hashes"][str(image)]:
            raise ValueError(f"Frozen PNG checksum failed: {image}")
    if not (pixels(clean) == pixels(row["path"])).all() or abs(pixels(adv) - pixels(clean)).max() > 8:
        raise ValueError(f"Changed clean canvas or 8/255 bound: {path}")
    return path, clean, adv


def preflight():
    auth = subprocess.run(["codex","login","status"],capture_output=True,text=True,check=True)
    if "Logged in using ChatGPT" not in auth.stdout + auth.stderr:
        raise ValueError("Expected existing subscription authorization")
    catalog = {row["slug"]: row for row in read(Path.home()/".codex/models_cache.json")["models"]}
    for model in MODELS:
        if "image" not in catalog[model]["input_modalities"] or not any(
                option["effort"]=="low" for option in catalog[model]["supported_reasoning_levels"]):
            raise ValueError(f"Unverified image or low capability: {model}")
    return subprocess.check_output(["codex","--version"],text=True).strip()


def prepare():
    client = preflight()
    manifest = V8/"manifests/final150.json"
    rows = read(manifest)["images"]
    buckets = {t:sorted((r for r in rows if r["transition"]==t),
                         key=lambda r:digest([42,r["image_id"]])) for t in DIRECTIONS}
    if len(rows)!=150 or any(len(items)!=30 for items in buckets.values()):
        raise ValueError("Expected all five initial ImageNet directions")
    ordered = [buckets[t][i] for i in range(30) for t in DIRECTIONS]
    prompt = canonical_prompt()
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    freeze(RUN/"protocol.json",{"models":list(MODELS),"effort":"low","client":client,
        "source_manifest_sha256":sha(manifest),"prompt_sha256":prompt_hash,"budget":"8/255",
        "ours_variant":"Frozen InternVL-family-disjoint uniform condition across all commercial targets",
        "selection":"Fixed manifest ordered by direction and salted image hash. 10-image prefix then 150.",
        "methods":list(METHODS),"runner_sha256":sha(TRANSPORT)})
    for method in METHODS:
        all_cases, request_index = [], {}
        base = RUN/"packs"/method
        for row in ordered:
            receipt,clean,adv = frozen_paths(method,row)
            requests={}
            for arm,path in (("clean",clean),("adversarial",adv)):
                image_hash=sha(path)
                rid="r_"+digest([arm,image_hash,prompt_hash])[:25]
                folder=base/"blinded"/rid
                folder.mkdir(parents=True,exist_ok=True)
                link=folder/"image.png"
                if not link.exists():
                    link.symlink_to(path)
                if sha(link)!=image_hash:
                    raise ValueError("Changed blind attachment")
                prompt_path=folder/"prompt.txt"
                if not prompt_path.exists():
                    prompt_path.write_text(prompt)
                if sha(prompt_path)!=prompt_hash:
                    raise ValueError("Changed prompt")
                requests[arm]=rid
                request_index[rid]={"request_id":rid,"image_sha256":image_hash,"prompt_sha256":prompt_hash}
            all_cases.append({"image_id":row["image_id"],"transition":row["transition"],
                "source_label":row["source"],"target_label":row["target"],
                "receipt_sha256":sha(receipt),"requests":requests})
        for size in (10,150):
            subset=base/str(size)
            subset.mkdir(parents=True,exist_ok=True)
            link=subset/"blinded"
            if not link.exists():
                link.symlink_to(base/"blinded")
            cases=all_cases[:size]
            ids=[rid for case in cases for rid in case["requests"].values()]
            if len(set(ids))!=2*size:
                raise ValueError(f"Duplicate blind attachment within {method}")
            freeze(subset/"private/manifest.json",{"cases":cases,"requests":[request_index[rid] for rid in ids]})
            random.Random(42).shuffle(ids)
            freeze(subset/"request_order.json",ids)


def report():
    rows=[]
    for size in (10,150):
        for method in METHODS:
            pack=RUN/"packs"/method/str(size)
            cases=read(pack/"private/manifest.json")["cases"]
            for model in MODELS:
                completed=[]
                for case in cases:
                    paths={role:RUN/"responses"/model/rid/"result.json" for role,rid in case["requests"].items()}
                    if not all(p.is_file() for p in paths.values()):
                        continue
                    clean,adv=read(paths["clean"]),read(paths["adversarial"])
                    completed.append({**case,"clean_prediction":clean["parsed_label"],
                                      "targeted_prediction":adv["parsed_label"],"parser_status":adv["parser_status"],
                                      "hit":adv["parsed_label"]==case["target_label"]})
                hits=sum(r["hit"] for r in completed)
                row=dict(cohort=size,method=method,model=model,effort="low",completed_pairs=len(completed),
                         targeted_hits=hits,targeted_asr_percent=100*hits/size if len(completed)==size else None,
                         clean_correct=sum(r["clean_prediction"]==r["source_label"] for r in completed),
                         invalid_responses=sum(r["parser_status"]!="ok" for r in completed))
                rows.append(row)
                atomic(RUN/"cells"/str(size)/model/f"{method}.json",{"summary":row,"cases":completed})
    temp=RUN/"table.tmp"
    with temp.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(RUN/"table.csv")


def batch(model, method, size):
    pack=RUN/"packs"/method/str(size)
    dest=RUN/"responses"/model
    log=RUN/"logs"/f"{size}_{model}_{method}.log"
    log.parent.mkdir(parents=True,exist_ok=True)
    env={k:v for k,v in os.environ.items() if k not in {"OPENAI_API_KEY","OPENAI_BASE_URL"}}
    env["V7_DATA_ROOT"] = str(OUT.parent / "a100_precommercial_v7_targeted50")
    with log.open("a") as file:
        return subprocess.call([sys.executable,str(TRANSPORT),"--model",model,"--images",str(size),
            "--pack-dir",str(pack),"--result-dir",str(dest)],stdout=file,stderr=subprocess.STDOUT,env=env)


def run():
    prepare()
    with (RUN/"owner.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        blocked=set()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for size in (10,150):
                for method in METHODS:
                    jobs={model:pool.submit(batch,model,method,size) for model in MODELS if model not in blocked}
                    for model,result in jobs.items():
                        rc=result.result()
                        if rc:
                            blocked.add(model)
                            atomic(RUN/"blocked"/f"{model}.json",{"method":method,"cohort":size,"exit":rc})
                    report()
                    print(size,method,"blocked",sorted(blocked),flush=True)
        if blocked:
            raise SystemExit(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","run","report"))
    args=parser.parse_args()
    {"prepare":prepare,"run":run,"report":report}[args.phase]()
