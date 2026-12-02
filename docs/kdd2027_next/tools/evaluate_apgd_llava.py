"""Collect APGD raw responses and archived-rubric packets for LLaVA screening."""
from pathlib import Path

import worker
from evaluate_craft_crossvlad import evaluate_frozen
from metrics import rouge_l
from primary_ml_cka.baselines.protocol import atomic, digest
from run_v2_benchmarks import load
from run_v2_llava30 import quality_packets

OUT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")


def main():
    source = OUT / "apgd_llava50_smoke"
    dest = OUT / "apgd_llava50_smoke_evaluation"
    packet = OUT / "m_attack_v2_llava10_packet.json"
    config = {"method": "apgd_answer_loss", "scope": "llava10", "steps": 50,
              "variant": "default", "smoke_only": False}
    original, rows = evaluate_frozen(source, dest, packet, config, __file__)
    targets = {}
    for name, spec in worker.REG.items():
        scores = []
        for row in rows:
            for q in row["queries"]:
                path = dest / "evaluations" / name / (digest([row["image_id"], q["id"]])[:18] + ".json")
                if not worker.valid_evaluation(path, dest, row, q, spec):
                    raise ValueError(f"Invalid APGD target record: {path}")
                value = load(path)
                scores.append([rouge_l(q["reference_answer"], value[mode]["text"]) for mode in ("clean", "adv")])
        targets[name] = {"N": len(scores), "clean_mean": sum(p[0] for p in scores) / len(scores),
                         "adv_mean": sum(p[1] for p in scores) / len(scores)}
    atomic(dest / "summary.json", {"method": original["method"], "metric": "reference_ROUGE_L_diagnostic",
                                   "steps": 50, "targets": targets})
    quality_packets(OUT, "smoke", packet, prefix="apgd_llava50")


if __name__ == "__main__":
    main()
