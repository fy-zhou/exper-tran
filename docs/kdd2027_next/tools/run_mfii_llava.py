"""Run the reviewed 50-step AttackVLM MF-ii LLaVA fallback."""
import argparse
from pathlib import Path
import time

from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import atomic, digest, freeze, sha, valid_receipt

import methods  # Existing KDD baseline implementation under scripts/kdd2027/nov21.

OUT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch")
ARCHIVE = OUT.parent / "kdd2027_baseline_reproduction"
PREFIX = "attackvlm_mfii_llava50"


def main():
    import torch
    import worker
    from evaluate_craft_crossvlad import evaluate_frozen
    from metrics import rouge_l
    from run_v2_benchmarks import load
    from run_v2_llava30 import quality_packets

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("smoke", "formal"))
    parser.add_argument("phase", choices=("generate", "evaluate"))
    a = parser.parse_args()
    packet = (OUT / "m_attack_v2_llava10_packet.json" if a.scope == "smoke"
              else ARCHIVE / "extension/manifests/llava_bench_coco.json")
    rows = load(packet)["images"]
    folder = OUT / f"{PREFIX}_{a.scope}"
    dest = folder.with_name(folder.name + "_evaluation")
    expected = 10 if a.scope == "smoke" else 30
    if len({r["image_id"] for r in rows}) != expected or any(len(r["queries"]) != 3 for r in rows):
        raise ValueError("Unexpected LLaVA benchmark cohort")
    if a.phase == "generate":
        settings = {"method": "AttackVLM MF-ii (50-step fixed exemplar)", "steps": 50,
                    "source": methods.ATTACKVLM_PIN, "driver": sha(__file__),
                    "methods": sha(methods.__file__), "manifest_sha256": sha(packet),
                    "input_canvas": 224, "epsilon_raw_linf": 16/255, "scope": a.scope}
        freeze(folder / "method_lock.json", settings)
        with campaign.gpu_owner(ARCHIVE):
            bundle, spec = methods.make("attackvlm_mfii", 50)
            atomic(folder / "bf16_audit.json", {"status": "PASS", "proxies": [m.audit for m in bundle],
                                               "settings": spec})
            for row in rows:
                receipt = worker.receipt_path(folder, row)
                key = digest([settings, row])
                if valid_receipt(receipt, key):
                    continue
                if (sha(row["clean"]) != row["clean_sha256"]
                        or sha(row["target_reference"]) != row["target_reference_sha256"]):
                    raise ValueError("Frozen MF-ii inputs differ")
                clean = campaign.load_image(row["clean"])
                target = campaign.load_image(row["target_reference"])
                began = time.monotonic()
                image, _ = methods.generate("attackvlm_mfii", bundle, clean, target, row, 50)
                if not torch.isfinite(image).all():
                    raise FloatingPointError("Nonfinite MF-ii image")
                adv = receipt.parent / "adv.png"
                receipt.parent.mkdir(parents=True, exist_ok=True)
                temporary = adv.with_suffix(".tmp.png")
                campaign.save_png(temporary, image)
                radius = float((campaign.load_image(temporary) - clean).abs().max())
                if not 0 < radius <= 16/255 + 1e-7:
                    raise ValueError("Invalid MF-ii pixel budget")
                temporary.replace(adv)
                atomic(receipt, {"status": "ATTACK_FROZEN", "signature": key, "image_id": row["image_id"],
                                 "clean": row["clean"], "adv": str(adv), "steps": 50, "linf_png": radius,
                                 "target_access": False, "seconds": time.monotonic() - began,
                                 "png_hashes": {row["clean"]: row["clean_sha256"], str(adv): sha(adv)}})
                print("FROZEN MF-ii", row["image_id"], flush=True)
        return
    cfg = {"method": "attackvlm_mfii", "variant": "default", "steps": 50,
           "smoke_only": False, "scope": a.scope}
    _, rows = evaluate_frozen(folder, dest, packet, cfg, __file__)
    result = {}
    for target, spec in worker.REG.items():
        pairs = []
        for row in rows:
            for q in row["queries"]:
                key = digest([row["image_id"], q["id"]])[:18] + ".json"
                f = dest / "evaluations" / target / key
                if not worker.valid_evaluation(f, dest, row, q, spec):
                    raise ValueError(f"Invalid MF-ii evaluation: {f}")
                answer = load(f)
                pairs.append([rouge_l(q["reference_answer"], answer[mode]["text"]) for mode in ("clean", "adv")])
        result[target] = {"N": len(pairs), "clean_mean": sum(p[0] for p in pairs)/len(pairs),
                          "adv_mean": sum(p[1] for p in pairs)/len(pairs)}
    atomic(dest / "summary.json", {"metric": "reference_ROUGE_L_diagnostic", "targets": result})
    quality_packets(OUT, a.scope, packet, prefix=PREFIX)


if __name__ == "__main__":
    main()
