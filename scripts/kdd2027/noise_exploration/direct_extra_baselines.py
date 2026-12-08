"""Replay remaining archived baseline adapters at the direct 8/255 radius."""
import argparse
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from direct_baselines import BASE, CACHE, EPS, RUN, ROOT, UPSTREAM, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt

OLD = BASE.with_name("kdd2027_baseline_local_patch")
EXTRAS = {
    "imagenet": ("m_attack_v2", "ssa_cwa_clip"),
    "crossvlad": ("m_attack_v2", "ssa_cwa_clip", "craft_224", "tlm_ic"),
    "llava": ("m_attack_v2", "apgd_answer_loss"),
}


def archive(task, method):
    if method == "m_attack_v2":
        scope = {"imagenet":"imagenet150","crossvlad":"crossvlad85","llava":"llava30"}[task]
        packet = OLD/f"m_attack_v2_{scope}_packet.json"
        lock = OLD/f"m_attack_v2_50_{scope}/method_lock.json"
        if sha(packet) != read(lock)["packet_sha256"]:
            raise ValueError("M-Attack-V2 reference packet changed")
    elif method == "ssa_cwa_clip":
        if task == "imagenet":
            lock, = (BASE/"nov21/local").glob("imagenet_ssa_cwa_clip_150_*/lock.json")
        else:
            lock, = (BASE/"crossvlad85/runs").glob("crossvlad_ssa_cwa_clip_all_*/lock.json")
        packet = lock
    else:
        if method == "apgd_answer_loss":
            lock=OLD/"apgd_llava50_formal/method_lock.json"
            packet=BASE/"extension/manifests/llava_bench_coco.json"
        else:
            lock=OLD/f"{method}_crossvlad50_formal/method_lock.json"
            packet=BASE/"crossvlad85/crossvlad_manifest.json"
        if sha(packet) != read(lock)["manifest_sha256"]:
            raise ValueError("Archived formal cohort checksum changed")
    old=read(lock)
    if old.get("config",old).get("epsilon",old.get("epsilon_raw_linf")) != 16/255:
        raise ValueError("Expected original 16/255 baseline")
    rows=read(packet).get("manifest",read(packet))["images"]
    return lock,packet,rows,old.get("config",old)["steps"]


def job(task, method):
    if method not in EXTRAS[task]:
        raise ValueError("Baseline is absent from the formal task")
    old,packet,rows,steps=archive(task,method)
    if len(rows)!={"imagenet":150,"crossvlad":85,"llava":30}[task]:
        raise ValueError("Changed baseline cohort")
    root=RUN/"baseline"/task/method
    lock={"parent":str(old),"parent_sha256":sha(old),"packet":str(packet),"packet_sha256":sha(packet),
          "rows":rows,"epsilon":EPS,"steps":steps,"method":method,"driver_sha256":sha(__file__)}
    freeze(root/"lock.json",lock)
    return root,lock,rows


def engine(task, method, lock):
    if method in ("m_attack_v2","ssa_cwa_clip"):
        sys.path[:0]=[str(ROOT/"scripts/kdd2027/prepared"),str(ROOT/"scripts/kdd2027/nov21")]
        if method=="m_attack_v2":
            import random
            from reproduction import V2Runner,load_v2_extractors
            from prepare_or_generate import validate_packet
            validate_packet(read(Path(lock["packet"])),method)
            models=load_v2_extractors(CACHE)
            run=V2Runner(UPSTREAM/method,models,steps=lock["steps"],epsilon=EPS)

            def generate(row):
                seed=int(digest([42,row["image_id"],method])[:8],16)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                clean=campaign.load_image(row["clean"])
                refs=torch.cat([campaign.load_image(r["path"]) for r in row["target_references"]])
                return run(clean,refs)

            return generate,[m.audit for m in models]
        import methods
        methods.CACHE=CACHE
        if task=="crossvlad":
            methods.CLASSES=read(Path(lock["parent"]).with_name("algorithm.json"))["classes"]
        bundle,description=methods.make(method,lock["steps"],epsilon=EPS)

        def generate(row):
            seed=int(digest([42,row["image_id"],method])[:8],16)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            labels={"target":methods.CLASSES.index(row["target_category"])+1} if task=="crossvlad" else row
            return methods.generate(method,bundle,campaign.load_image(row["clean"]),None,labels,lock["steps"])[0]

        return generate,{"algorithm":description,"proxies":[m.audit for m in bundle[0]]}

    sys.path.insert(0,str(ROOT/"docs/kdd2027_next/tools"))
    from transformers import AutoProcessor
    if method=="apgd_answer_loss":
        import apgd_llava_smoke as apgd
        from transformers import LlavaForConditionalGeneration
        apgd.UPSTREAM=CACHE.parent/"robust-llava"
        _,optimizer,source=apgd.registered_inputs()
        if sha(source)!=read(Path(lock["parent"]))["apgd_sha256"]:
            raise ValueError("Optimizing source differs from formal APGD")
        params={"repo_id":apgd.MODEL_ID,"revision":apgd.REVISION}
        snapshot=Path(campaign.snapshots(CACHE,{"proxy":params})["proxy"]["path"])
        proc=AutoProcessor.from_pretrained(snapshot,local_files_only=True)
        model=LlavaForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,dtype=torch.bfloat16)
        model=model.eval().requires_grad_(False).cuda()

        def generate(row):
            clean,_,loss=apgd.pixel_input(proc,model,row,"cuda")
            runner=optimizer(loss,norm="linf",eps=EPS,mask_out="none",initial_stepsize=1.0)
            return runner.perturb(clean,iterations=lock["steps"]).detach()

        return generate,audit_model(model,params,"proxy")
    import craft_crossvlad_smoke as craft
    import tlm_ic
    from transformers import AutoModelForCausalLM
    craft.UPSTREAM=CACHE.parent/"craft"
    craft.BUDGET=tlm_ic.BUDGET=EPS
    _,upstream=craft.setup()
    params=read(Path(lock["parent"]))["proxy"]
    snapshot=Path(campaign.snapshots(CACHE,{"proxy":params})["proxy"]["path"])
    proc=AutoProcessor.from_pretrained(snapshot,local_files_only=True,trust_remote_code=True)
    model=AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,trust_remote_code=True,dtype=torch.bfloat16)
    model=model.eval().requires_grad_(False).cuda()
    florence=SimpleNamespace(processor=proc,model=model,tokenizer=proc.tokenizer,torch_dtype=torch.bfloat16,device="cuda")
    fn=craft.generate if method=="craft_224" else tlm_ic.generate
    return lambda row:fn(row,florence,upstream,lock["steps"],"cuda")[0],audit_model(model,params,"proxy")


def attack(task,method):
    root,lock,rows=job(task,method)
    pending=[]
    for row in rows:
        path=root/"attacks"/digest(row["image_id"])[:18]/"receipt.json"
        signature=digest([lock,row])
        if not valid_receipt(path,signature):
            pending.append((path,row,signature))
    if not pending:
        return
    generate,audits=engine(task,method,lock)
    atomic(root/"bf16_proxies.json",audits)
    for receipt,row,signature in pending:
        if sha(row["clean"])!=row["clean_sha256"]:
            raise ValueError("Changed clean input")
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        adv=generate(row)
        image=receipt.with_name("adv.png")
        image.parent.mkdir(parents=True,exist_ok=True)
        if isinstance(adv,np.ndarray):
            temp=image.with_suffix(".tmp.png")
            Image.fromarray(adv).save(temp)
            temp.replace(image)
        else:
            clean=campaign.load_image(row["clean"])
            if not torch.isfinite(adv).all() or (adv-clean).abs().max()>EPS+1e-7:
                raise ValueError("Output exceeded budget before saving")
            campaign.save_png(image,adv)
        from primary_ml_cka.artifacts.png import assert_png_linf
        radius=assert_png_linf(Path(row["clean"]),image,epsilon=EPS)
        atomic(receipt,{"signature":signature,"image_id":row["image_id"],"status":"ATTACK_FROZEN",
            "target_access":False,"steps":lock["steps"],"linf_png":radius,"adv":str(image),
            "seconds":time.monotonic()-start,"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
            "png_hashes":{row["clean"]:row["clean_sha256"],str(image):sha(image)}})
        print("FROZEN",task,method,row["image_id"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","attack"))
    p.add_argument("task",choices=EXTRAS)
    p.add_argument("method")
    a=p.parse_args()
    if a.phase=="prepare":
        job(a.task,a.method)
    else:
        with campaign.gpu_owner(BASE):
            attack(a.task,a.method)
