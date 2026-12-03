"""Apply the existing answer objectives to all four registered spatial development pairs."""
import argparse

import llava_answer_transfer as base
from llava_matched_pairs import ARCHIVE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import freeze, sha

RUN = OUT / "spatial_answer_transfer_v1"


def prepare():
    relation = OUT / "matched_relations_v1.json"
    receipts = OUT / "matched_relation_images_v1.json"
    registry = read(receipts)
    if registry["plan_sha256"] != sha(relation):
        raise ValueError("Spatial image receipts do not match the registered cohort")
    images = {r["image_id"]: r for r in registry["images"]}
    cases = []
    for row in read(relation)["pairs"]:
        if row["split"] != "development":
            continue
        image = images[row["image_id"]]
        options = [
            f"The {row['subject']} is to the {row[f'{role}_fact']} of the {row['landmark']}."
            for role in ("target", "source")
        ]
        options.append(f"I cannot determine where the {row['subject']} is relative to the {row['landmark']}.")
        cases.append({"case": f"spatial_{row['image_id']}", "question": {"text": row["question"]},
                      "candidate_answers": options, "source_fact": row["source_fact"], "target_fact": row["target_fact"],
                      "source": {"clean": image["clean"], "clean_sha256": image["clean_sha256"]},
                      "target": {"clean": image["target"], "clean_sha256": image["target_sha256"]}})
    if len(cases) != 4:
        raise ValueError("Expected all four preregistered development pairs")
    parent = base.RUN / "plan.json"
    plan = {**read(parent), "cases": cases, "source_sha256": sha(__file__), "base_driver_sha256": sha(base.__file__),
            "parent_plan_sha256": sha(parent), "manifest_sha256": sha(relation), "image_receipts_sha256": sha(receipts),
            "split": "development"}
    freeze(RUN / "plan.json", plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "generate", "evaluate"))
    args = parser.parse_args()
    plan = prepare()
    if args.phase == "prepare":
        print("Prepared both existing objectives on all four registered spatial development pairs")
    else:
        base.RUN = RUN
        with campaign.gpu_owner(ARCHIVE):
            (base.generate if args.phase == "generate" else base.evaluate)(plan)
