"""Apply the archived answer-quality rubric to the Luna-low VQA baseline table."""
import argparse
import csv

import judge_direct8_llava as judge
import luna_baseline_tables as tables
from luna_baseline_tables import MODEL
from frozen_pixels import read
from primary_ml_cka.baselines.protocol import digest, freeze


def configure():
    judge.RUN=tables.ROOT/"quality_input"
    judge.DEST=tables.ROOT/"quality"
    judge.MODELS={"luna":MODEL}
    judge.METHODS=set(tables.METHODS["llava"])


def prepare():
    for method in tables.METHODS["llava"]:
        source=read(tables.ROOT/"cells/llava"/f"{method}.json")
        cases=source["records"]
        if len(cases)!=90 or len({c["benchmark_id"] for c in cases})!=90:
            raise ValueError(f"Missing VQA answers: {method}")
        folder=judge.RUN/"evaluation/luna/llava"/method
        for row in cases:
            key=digest(row["benchmark_id"])[:18]
            freeze(folder/f"{key}.json",{"inputs":{"image_id":row["image_id"],"query":row["question"]},
                  "clean":{"text":row["clean"]},"adv":{"text":row["adv"]}})
    judge.prepare(template_model="Gemma 4 31B-it")


def score_table():
    table=tables.ROOT/"llava_quality.csv"
    reports=[]
    for method in tables.METHODS["llava"]:
        path=judge.DEST/"methods"/method/"official_quality_summary.json"
        score=read(path)["targets"][MODEL]
        for category, r in score["categories"].items():
            reports.append(dict(method=method,target=MODEL,target_effort="low",judge=MODEL,judge_effort="medium",
                category=category,N=r["N"],clean=r["clean"],adv=r["adv"],drop_points=r["drop_points"],
                relative_decline_percent=r["relative_decline_percent"]))
    tmp=table.with_suffix(".tmp")
    with tmp.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=reports[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(reports)
    tmp.replace(table)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","run"))
    parser.add_argument("--ours", action="store_true")
    parser.add_argument("--budget",type=int,choices=(8,16),default=8)
    args=parser.parse_args()
    tables.select_study(args.ours,args.budget)
    configure()
    prepare()
    if args.phase=="run":
        candidates=(tables.BASELINE_ROOT,tables.OURS_ROOT)
        judge.run(reuse_roots=[root/"quality/judge" for root in candidates if root!=tables.ROOT])
        score_table()
