"""Compare existing whole-image CLIP losses on the registered left/right controls."""
import argparse

import llava_fact_transfer as base
from llava_matched_pairs import ARCHIVE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import freeze, sha

PARENT = OUT / "spatial_answer_transfer_v1" / "plan.json"
RUN = OUT / "spatial_global_transfer_v1"


def prepare():
    pairs = OUT / "matched_relations_v1.json"
    parents = read(PARENT)
    metadata = {f"spatial_{r['image_id']}": r for r in read(pairs)["pairs"] if r["split"] == "development"}
    rows = []
    for row in parents["cases"]:
        label = metadata[row["case"]]
        if row["target_fact"] != label["target_fact"] or row["source_fact"] != label["source_fact"]:
            raise ValueError("Spatial evaluation direction differs from registered labels")
        subject, landmark = label["subject"], label["landmark"]
        sides = [f"a photo of a {subject} to the {row[k]} of a {landmark}" for k in ("target_fact", "source_fact")]
        rows.append({**row, "box": [0, 0, 1, 1], "fact": sides[0],
                     "alternatives": [sides[1], f"a photo of a {subject} next to a {landmark}"]})
    if len(rows) != 4 or parents["split"] != "development":
        raise ValueError("Expected all four registered development pairs")
    prior_path = base.RUN / "plan.json"
    prior = read(prior_path)
    plan = {**prior, "cases": rows, "parent_spatial_plan_sha256": sha(PARENT), "base_fact_plan_sha256": sha(prior_path),
            "driver_sha256": sha(__file__), "base_driver_sha256": sha(base.__file__),
            "spatial_manifest_sha256": sha(pairs), "pooling_scope": "entire image for both existing CLIP arms"}
    freeze(RUN / "plan.json", plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "generate", "evaluate"))
    args = parser.parse_args()
    plan = prepare()
    if args.phase == "prepare":
        print("Prepared both existing CLIP losses on all four spatial pairs")
    else:
        base.RUN = RUN
        with campaign.gpu_owner(ARCHIVE):
            (base.generate if args.phase == "generate" else base.evaluate)(plan)
