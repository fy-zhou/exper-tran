"""Publish cohort-matched Luna-low tables for both input budgets."""
import argparse
import csv
from pathlib import Path

from frozen_pixels import OUT
from luna_baseline_tables import METHODS, COUNTS

BASE8 = OUT/"luna_low_baseline_tables_8"
OURS8 = OUT/"luna_low_ours_8"
RUN16 = OUT/"luna_low_complete_tables_16"
DEST = OUT/"luna_low_budget_comparison"


def rows_at(path):
    if path.is_file():
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle))
    return []


def write_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def combine(*, require_complete):
    DEST.mkdir(exist_ok=True)
    generation={}
    scores={}
    for budget, roots in ((8,(BASE8,OURS8)),(16,(RUN16,))):
        for root in roots:
            for row in rows_at(root/"table.csv"):
                generation[budget,row["task"],row["method"]]=row
            for row in rows_at(root/"llava_quality.csv"):
                scores[budget,row["method"],row["category"]]=row
    outputs={}
    for task in ("imagenet","crossvlad"):
        records=[]
        for method in ("ours", *METHODS[task]):
            r={"method":method,"N":COUNTS[task]}
            for budget in (8,16):
                key=f"epsilon_{budget}_"
                value=generation.get((budget,task,method),{})
                count=int(value.get("completed_pairs",0))
                if require_complete and count!=COUNTS[task]:
                    raise ValueError(f"Incomplete {task}/{method}/{budget}")
                r[key+"completed"]=count
                r[key+"hits"]=value.get("targeted_hits","") if count==COUNTS[task] else ""
                r[key+"ASR_percent"]=value.get("targeted_asr_percent","") if count==COUNTS[task] else ""
            a,b=(r[f"epsilon_{budget}_ASR_percent"] for budget in (8,16))
            r["delta_16_minus_8_pp"]=float(b)-float(a) if a!="" and b!="" else ""
            records.append(r)
        outputs[task]=records
    quality=[]
    cats=["all",*sorted({r["category"] for r in scores.values() if r["category"]!="all"})]
    if require_complete and len(cats)!=4:
        raise ValueError("Expected all three official question categories")
    for method in ("ours", *METHODS["llava"]):
        for category in cats:
            row={"method":method,"category":category,"model":"gpt-6-luna","model_effort":"low",
                 "judge":"gpt-6-luna","judge_effort":"medium"}
            for budget in (8,16):
                results=scores.get((budget,method,category),{})
                if require_complete and not results:
                    raise ValueError(f"Incomplete quality scores: {method}/{budget}/{category}")
                for field in ("N","clean","adv","drop_points","relative_decline_percent"):
                    row[f"epsilon_{budget}_{field}"]=results.get(field,"")
            quality.append(row)
    outputs["llava_quality"]=quality
    for task,rows in outputs.items():
        write_table(DEST/f"{task}.csv",rows)
    complete=sum(int(r["completed_pairs"])==int(r["planned"]) for r in generation.values())
    print(f"{complete}/42 inference cells complete. {len(scores)}/56 quality category rows ready.",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete",action="store_true")
    args=parser.parse_args()
    combine(require_complete=args.require_complete)
