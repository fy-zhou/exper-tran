"""Pair direct and scaled 8/255 results on the predetermined-budget subset."""
from collections import defaultdict

from direct_baselines import RUN, ROOT
from frozen_pixels import OUT, read
from primary_ml_cka.baselines.protocol import atomic, sha
from summarize import csv_write

TGT = "internvl"


def main():
    orig = ROOT/"docs/kdd2027_noise_exploration/data/budget_outcomes.json"
    original = read(orig)["records"]
    status = read(RUN/"evaluation"/TGT/"ours_summary.json")
    if not status["complete"]:
        raise ValueError("Direct-budget evaluation must finish first")
    pairs = []
    direct = {}
    for task in ("imagenet","crossvlad","llava"):
        for path in (RUN/"evaluation"/TGT/task/"ours").glob("*.json"):
            r=read(path)
            direct[task,r["inputs"]["image_id"],r["inputs"]["query"]["id"]]=r
    for r in original:
        info=r["inputs"]
        task,iid,q=info["task"],info["image_id"],info["query"]
        new=direct[task,iid,q["id"]]
        for condition in ("clean","archived_16"):
            if info[condition]["text"]!=new[condition]["text"]:
                raise ValueError("Archived output differs between comparison arms")
        if q!=new["inputs"]["query"]:
            raise ValueError("Prompt differs")
        pairs.append({"task":task,"image_id":iid,"question_id":q["id"],"group":new["inputs"]["group"],
                      "archived_16_hit":info["archived_16_hit"],"scaled_8_hit":r["scaled_8_hit"],
                      "direct_8_hit":new["adv"].get("hit"),
                      "scaled_direct_answer_exact":r["scaled_8"]["text"].strip()==new["adv"]["text"].strip()})
    if len(pairs)!=44:
        raise ValueError("Expected 44 originally frozen comparisons")
    dest=OUT/"noise_budget_geometry"
    grouped=defaultdict(list)
    for pair in pairs:
        grouped[pair["task"]].append(pair)
    summary={}
    for task,rows in sorted(grouped.items()):
        tally={"N":len(rows),"identical_answers":sum(r["scaled_direct_answer_exact"] for r in rows)}
        if task!="llava":
            tally.update({role:sum(r[role+"_hit"] for r in rows) for role in ("archived_16","scaled_8","direct_8")})
            tally["direct_only"]=sum(r["direct_8_hit"] and not r["scaled_8_hit"] for r in rows)
            tally["scaled_only"]=sum(r["scaled_8_hit"] and not r["direct_8_hit"] for r in rows)
        summary[task]=tally
    csv_write(dest/"scaled_vs_direct.csv",pairs)
    atomic(dest/"scaled_vs_direct.json",{"source_sha256":sha(orig),"matched_records":len(pairs),"summary":summary})
    print(summary)


if __name__=="__main__":
    main()
