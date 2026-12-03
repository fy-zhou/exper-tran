"""Family-disjoint, question-conditioned surrogate consensus on matched development pairs."""
import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, LlavaForConditionalGeneration

import llava_answer_transfer as base
import llava_matched_transfer as matched
from llava_matched_pairs import ARCHIVE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt
from primary_ml_cka.models.proxies.visual import qwen_visual_inputs

RUN = OUT / "matched_consensus_v1"
ARMS = ("qwen_only", "consensus")
QWEN = {"repo_id":"Qwen/Qwen3.5-2B", "revision":"15852e8c16360a2fea060d615a32b45270f8a8fc"}
LLaVA = {"repo_id":base.MODEL_ID, "revision":base.REVISION}
CACHE = Path("/ephemeral/kdd2027/hf-cache/hub")


def prepare():
    previous = matched.RUN / "plan.json"
    old = read(previous)
    if old["split"] != "development" or len(old["cases"]) != 6:
        raise ValueError("Only the preregistered development split may be used")
    plan = dict(old, arms=list(ARMS), surrogate={"qwen": QWEN, "llava":LLaVA},
                source_sha256=sha(__file__), parent_plan_sha256=sha(previous),
                base_driver_sha256=sha(base.__file__),
                gradient_fusion="equal sum of per-surrogate L1-normalized answer contrast gradients")
    freeze(RUN / "plan.json", plan)
    return plan


def qwen_scores(processor, model, row):
    question = row["question"]["text"]
    messages = [{"role":"user","content":[{"type":"image"},{"type":"text","text":question}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    tasks = []
    with Image.open(row["source"]["clean"]) as im:
        image = im.convert("RGB").resize((256,256),Image.Resampling.BICUBIC)
        prefix = processor(text=[prompt],images=[image],do_resize=False,return_tensors="pt")["input_ids"][0]
        for answer in row["candidate_answers"]:
            inputs = processor(text=[prompt+answer],images=[image],do_resize=False,return_tensors="pt")
            if len(inputs["input_ids"][0]) <= len(prefix) or not torch.equal(inputs["input_ids"][0,:len(prefix)],prefix):
                raise ValueError(f"Qwen answer prefix mismatch: {row['case']}")
            grid = inputs.pop("image_grid_thw").cuda()
            inputs.pop("pixel_values")
            inputs = {k:v.cuda() for k,v in inputs.items()}
            labels = inputs["input_ids"].clone()
            labels[:, :len(prefix)] = -100
            tasks.append((inputs,labels))
    def scores(image):
        vision = qwen_visual_inputs(image)
        if not torch.equal(vision["image_grid_thw"],grid):
            raise ValueError("Qwen processor and differentiable patch grid differ")
        return torch.stack([-model(**inputs, **vision, labels=labels, use_cache=False).loss.float()
                            for inputs,labels in tasks])
    return scores


def optimize(plan):
    path = Path(campaign.snapshots(CACHE,{"qwen":QWEN})["qwen"]["path"])
    qproc = AutoProcessor.from_pretrained(path,local_files_only=True)
    qwen = AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,
                                                      dtype=torch.bfloat16).eval().requires_grad_(False).cuda()
    lproc = AutoProcessor.from_pretrained(base.SNAPSHOT,local_files_only=True)
    llava = LlavaForConditionalGeneration.from_pretrained(base.SNAPSHOT,local_files_only=True,
                                                           dtype=torch.bfloat16).eval().requires_grad_(False).cuda()
    atomic(RUN/"surrogate_audits.json", {"qwen":audit_model(qwen,QWEN,"answer_surrogate"),
                                        "llava":audit_model(llava,LLaVA,"answer_surrogate")})
    for row in plan["cases"]:
        clean,target = base.prior.pixels(row["source"]),base.prior.pixels(row["target"])
        qscore = qwen_scores(qproc,qwen,row)
        lscore = base.score_fn(lproc,llava,row)
        score = {"qwen":qscore,"llava":lambda x:lscore(x,True)}
        with torch.no_grad():
            controls = {name:{role:fn(img).tolist() for role,img in (("clean",clean),("true_target",target))}
                        for name,fn in score.items()}
        for arm in ARMS:
            folder = RUN/arm/row["case"]
            signature = digest([plan,row,arm])
            receipt = folder/"receipt.json"
            if valid_receipt(receipt,signature):
                continue
            selected = ["qwen"] if arm == "qwen_only" else ["qwen","llava"]
            rng = torch.Generator(device="cuda").manual_seed(int(digest([42,row["case"]])[:8],16))
            eps,alpha = plan["epsilon"],plan["step_size"]
            x = (clean + torch.empty_like(clean).uniform_(-eps,eps,generator=rng)).clamp(0,1)
            for _ in range(plan["steps"]):
                x = x.detach().requires_grad_(True)
                gradients = []
                for name in selected:
                    nll = score[name](x)
                    g, = torch.autograd.grad(nll[0]-nll[1:].max(),x)
                    if not g.isfinite().all() or not g.abs().sum():
                        raise ValueError(f"Invalid surrogate gradient: {row['case']}/{name}")
                    gradients.append(g/g.abs().sum())
                with torch.no_grad():
                    update = torch.stack(gradients).mean(0).sign()
                    x = (clean + (x + alpha*update-clean).clamp(-eps,eps)).clamp(0,1)
            with torch.no_grad():
                adv = (x*255).round()
                radius = int((adv-(clean*255).round()).abs().max())
                final = {m:{**controls[m],"adv":fn(adv/255).tolist()} for m,fn in score.items()}
            if not 0 < radius <= 16:
                raise ValueError("Invalid saved pixel budget")
            folder.mkdir(parents=True,exist_ok=True)
            png=folder/"adv.png"
            tmp=folder/"adv.tmp.png"
            Image.fromarray(adv[0].permute(1,2,0).byte().cpu().numpy(),"RGB").save(tmp)
            tmp.replace(png)
            atomic(receipt,{"status":"ATTACK_FROZEN","signature":signature,"image_id":row["case"],
                            "steps":plan["steps"],"linf_png":radius/255,"target_access":False,
                            "adv":str(png),"png_hashes":{str(png):sha(png),row["source"]["clean"]:row["source"]["clean_sha256"]},
                            "option_mean_logprob":final})
            print("FROZEN",arm,row["case"],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare","generate","evaluate"))
    phase = p.parse_args().phase
    plan = prepare()
    if phase == "prepare":
        print("Frozen Qwen-only and Qwen–LLaVA comparison")
        return
    with campaign.gpu_owner(ARCHIVE):
        if phase == "generate":
            optimize(plan)
        else:
            base.RUN, base.ARMS = RUN, ARMS
            base.evaluate(plan)


if __name__ == "__main__":
    main()
