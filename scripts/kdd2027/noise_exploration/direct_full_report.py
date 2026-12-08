"""Assemble archived-control and direct-8 results without shrinking denominators."""
import csv
from pathlib import Path

from direct_baselines import ROOT,RUN,SUPPORTED
from direct_extra_baselines import EXTRAS
from direct_evaluate import FAMILY
from frozen_pixels import read
from primary_ml_cka.baselines.protocol import atomic

LABELS={
 "ours":"Uniform four-layer Prototype Pull–Push","pgd":"PGD","mi_fgsm":"MI-FGSM",
 "m_attack":"M-Attack","foa_attack":"FOA","m_attack_v2":"M-Attack-V2","ssa_cwa_clip":"SSA-CWA",
 "craft_224":"CRAFT (box-guided, 224px adaptation)","tlm_ic":"TLM-IC","apgd_answer_loss":"APGD (answer-loss adaptation)",
}
TASKS={"imagenet":("imagenet10",150),"crossvlad":("crossvlad",85),"llava":("llava_bench_coco",90)}


def main():
    old=ROOT/"docs/kdd2027_next/data/formal_3x6/scores.csv"
    with old.open(newline="") as f:
        controls={(r["task"],r["method"],r["target"]):r for r in csv.DictReader(f)}
    results=[]
    for task,(archive,n) in TASKS.items():
        for method in ("ours",*SUPPORTED[task],*EXTRAS[task]):
            for target,fam in FAMILY.items():
                root=RUN/"evaluation"/fam
                records=[read(p) for p in sorted((root/task/method).glob("*.json"))]
                ids={(r["inputs"]["image_id"],r["inputs"]["query"]["id"]) for r in records}
                if len(ids)!=len(records) or len(records)>n:
                    raise ValueError("Duplicated or oversized evaluation cohort")
                if len(records)==n and task!="llava":
                    hits=sum(r["adv"]["hit"] for r in records)
                else:
                    hits=None
                archived=controls.get((archive,LABELS[method],target))
                previous_hits=archived and archived["hits"] or None
                previous_percent=archived and archived["value_percent"] or None
                if method=="ours" and task!="llava" and len(records)==n:
                    previous_hits=sum(r["archived_16"]["hit"] for r in records)
                    previous_percent=100*previous_hits/n
                results.append({"task":task,"method":LABELS[method],"target":target,"planned":n,"completed":len(records),
                                "complete":len(records)==n,"original_hits":previous_hits,"original_percent":previous_percent,
                                "direct8_hits":hits,"direct8_percent":100*hits/n if hits is not None else None,
                                "metric":"official caption ASR" if task=="crossvlad" else "targeted ASR" if task=="imagenet"
                                    else "relative quality decline at 16/255, no judge at 8/255" if method!="ours"
                                    else "raw answers, no 8/255 judgment"})
    summary={"ours_complete":all(r["complete"] for r in results if r["method"]==LABELS["ours"]),
             "baseline_complete_local":all(r["complete"] for r in results if r["method"]!=LABELS["ours"]),
             "rows":results}
    atomic(RUN/"formal_summary.json",summary)
    dest=RUN/"formal_summary.csv"
    temp=dest.with_suffix(".tmp")
    with temp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=results[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    temp.replace(dest)
    print(f"Ours complete {summary['ours_complete']}; baseline local inference complete {summary['baseline_complete_local']}")
    return summary


if __name__=="__main__":
    main()
