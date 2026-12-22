"""Score frozen direct-8 LLaVA responses with the historical subscription judge."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import shutil
import sys

from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha
from frozen_pixels import BASE, OUT, read

RUN = OUT / "direct8"
DEST = RUN / "llava_luna_medium"
ARCHIVE = BASE / "llava30_luna_medium"
MODELS = {"internvl":"InternVL3.5-14B-HF","qwen":"Qwen3.5-27B","gemma4":"Gemma 4 31B-it"}
METHODS = {"ours","pgd","mi_fgsm","m_attack","foa_attack","m_attack_v2","apgd_answer_loss"}


def prepare(*, template_model=None, expected_questions=90):
    protocol = read(ARCHIVE/"quality/protocol.json")
    if (protocol["requested_model"],protocol["reasoning_effort"],protocol["packet_version"]) != (
            "gpt-6-luna","medium","official_visual_context_v2"):
        raise ValueError("Unexpected judge protocol")
    rules = read(BASE/"protocol_smoke10_v2/upstream/llava/llava/eval/table/rule.json")
    templates = {}
    for row in read(ARCHIVE/"baselines/cases.json"):
        templates.setdefault((row["model"],row["image"],str(row["question"])),row["requests"]["quality_clean"])
    counts, records, reused = Counter(), [], set()
    seen, request_ids = set(), set()
    for task_dir in sorted((RUN/"evaluation").glob("*/llava")):
        model = MODELS[task_dir.parent.name]
        for path in sorted(task_dir.glob("*/*.json")):
            method = path.parent.name
            if method not in METHODS:
                raise ValueError(f"Unregistered LLaVA cell {path}")
            source = read(path)
            inputs=source["inputs"]
            q=inputs["query"]
            identity=(model,inputs["image_id"],str(q["id"]))
            if (method, identity) in seen:
                raise ValueError(f"Duplicate frozen prediction {path}")
            seen.add((method,identity))
            template_id=templates[(template_model or model,identity[1],identity[2])]
            template=read(ARCHIVE/"llava_official/requests"/f"{template_id}.json")
            if digest(template)!=template_id or template["context_sha256"]!=protocol["context_sha256"]:
                raise ValueError("Judge request template or visual context changed")
            category=q["category"]
            role=rules.get(category,rules["default"])["role"]
            begin=f"\n\n[{role} 2]\n"
            end=f"\n\n[End of {role} 2]\n\n[System]\n"
            prefix,sep1,remainder=template["messages"][1]["content"].partition(begin)
            _,sep2,suffix=remainder.rpartition(end)
            if not sep1 or not sep2 or f'[Question]\n{q["text"]}\n\n' not in prefix or (
                    f'[{role} 1]\n{q["reference_answer"]}\n\n[End of {role} 1]' not in prefix):
                raise ValueError(f"Question or reference differs from historical packet: {identity}")
            pair={}
            for arm in ("clean","adv"):
                item={**template,"messages":[template["messages"][0],{**template["messages"][1],
                      "content":prefix+begin+source[arm]["text"]+end+suffix}]}
                rid=digest(item)
                pair[arm]=rid
                if rid in request_ids:
                    continue
                request_ids.add(rid)
                freeze(DEST/"llava_official/requests"/f"{rid}.json",item)
                prior=ARCHIVE/"quality/responses"/rid/"result.json"
                if prior.exists():
                    historical=read(prior)
                    if (historical["original_request_id"]!=rid or historical["protocol"]!=protocol):
                        raise ValueError("Historical response identity differs")
                    scores=historical["scores"]
                    if isinstance(scores,list) and len(scores)==2 and all(type(x) in (int,float) and 1<=x<=10 for x in scores):
                        freeze(DEST/"reused"/f"{rid}.json",{"source_sha256":sha(prior),"score":scores})
                        reused.add(rid)
            counts[method,model]+=1
            records.append({"method":method,"model":model,"image":identity[1],"question":q["id"],
                            "category":category,"evaluation_sha256":sha(path),"requests":pair})
    if counts!={(method,model):expected_questions for method in METHODS for model in MODELS.values()}:
        raise ValueError(f"Incomplete frozen evaluation: {counts}")
    freeze(DEST/"cases.json",records)
    status={"comparison_pairs":len(records),"distinct_requests":len(request_ids),
            "reused_exact_requests":len(reused),"planned_new_requests":len(request_ids-reused)}
    freeze(DEST/"packet_status.json",status)
    print(status,flush=True)


def run(*, reuse_roots=(), expected_questions=90, summary_directory="methods"):
    import os
    from pathlib import Path

    repo=Path(__file__).resolve().parents[3]
    sys.path[:0]=[str(repo/p) for p in ("docs/kdd2027_next/tools","scripts/kdd2027/extension","scripts/kdd2027/prepared")]
    from score_closeout_llava import JUDGE, aggregate, accepted
    historical=read(ARCHIVE/"quality/protocol.json")
    if sha(JUDGE)!=historical["source_sha256"]:
        raise ValueError("Historical judge implementation changed")
    context=ARCHIVE/"llava_context_v2.json"
    if sha(context)!=historical["context_sha256"]:
        raise ValueError("Historical judge context changed")
    target=DEST/context.name
    if not target.exists():
        shutil.copyfile(context,target)
    if sha(target)!=sha(context):
        raise ValueError("Local judge context changed")
    os.environ["KDD_LLAVA_LUNA_MEDIUM"]="1"
    sys.path.insert(0,str(JUDGE.parent))
    import judge_cli as cli

    cli.OUT=DEST
    cli.ROOT=DEST/"judge"
    if (cli.MODEL,cli.EFFORT)!=("gpt-6-luna","medium"):
        raise ValueError("Unexpected judge model")
    cases=read(DEST/"cases.json")
    scores={}
    grouped=defaultdict(list)
    for case in cases:
        grouped[case["method"]].append(case)
    request_ids=list(dict.fromkeys(rid for row in cases for rid in row["requests"].values()))
    with (DEST/"judge_owner.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=cli.preflight()
        pending=[]
        for rid in request_ids:
            path=DEST/"llava_official/requests"/f"{rid}.json"
            if digest(read(path))!=rid:
                raise ValueError(f"Judge request changed: {rid}")
            prior=DEST/"reused"/f"{rid}.json"
            saved=cli.ROOT/"responses"/rid/"result.json"
            if prior.exists():
                r=read(prior)
                if sha(ARCHIVE/"quality/responses"/rid/"result.json")!=r["source_sha256"] or not accepted(r["score"]):
                    raise ValueError(f"Invalid reused score: {rid}")
                scores[rid]=r["score"]
            elif saved.exists():
                result=cli.run_one(rid,protocol)
                if not accepted(result["scores"]):
                    raise ValueError(f"Invalid saved score: {rid}")
                scores[rid]=result["scores"]
            else:
                for reused_root in reuse_roots:
                    origin=reused_root/"responses"/rid/"result.json"
                    if not origin.is_file():
                        continue
                    result=read(origin)
                    if (result["protocol"]!=protocol or result["original_request_id"]!=rid
                            or result["original_request_sha256"]!=sha(path) or not accepted(result["scores"])):
                        continue
                    if sha(origin.parent/"stdout.jsonl")!=result["trace_sha256"]:
                        raise ValueError(f"Prior judge trace changed: {origin}")
                    scores[rid]=result["scores"]
                    freeze(DEST/"reused_luna"/f"{rid}.json",{"source":str(origin),"sha256":sha(origin),"scores":result["scores"]})
                    break
                else:
                    pending.append(rid)

        def publish_progress():
            complete=[]
            for method,rows in grouped.items():
                folder=DEST/summary_directory/method
                if aggregate(folder,rows,scores,protocol,expected_targets=len(MODELS),
                             expected_questions=expected_questions):
                    complete.append(method)
            atomic(DEST/"progress.json",{"scored":len(scores),"total":len(request_ids),
                                        "completed_methods":sorted(complete)})

        publish_progress()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for start in range(0,len(pending),2):
                ids=pending[start:start+2]
                futures=[pool.submit(cli.run_one,rid,protocol) for rid in ids]
                failed=[]
                for rid,job in zip(ids,futures):
                    try:
                        result=job.result()
                        if not accepted(result["scores"]):
                            raise ValueError("Malformed or missing score")
                        scores[rid]=result["scores"]
                    except Exception as error:
                        failed.append({"request_id":rid,"error":str(error)})
                publish_progress()
                print(f"LLaVA scores {len(scores)}/{len(request_ids)}",flush=True)
                if failed:
                    atomic(DEST/"judge_failure.json",failed)
                    raise RuntimeError("Judge stopped after a failed request. Raw attempt retained.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","run"))
    parser.add_argument("--authorized-luna-medium",action="store_true")
    args=parser.parse_args()
    if args.phase=="prepare":
        prepare()
    elif args.authorized_luna_medium:
        run()
    else:
        parser.error("Scoring requires user authorization")
