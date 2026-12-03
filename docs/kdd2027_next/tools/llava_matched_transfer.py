"""Apply the frozen answer objectives to same-category development pairs."""
import argparse
from pathlib import Path

import llava_answer_transfer as runner
from llava_matched_pairs import ARCHIVE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.protocol import freeze, sha

RUN = OUT / "matched_answer_transfer_v1"


def prepare():
    manifest = OUT / "matched_pairs_v1.json"
    image_receipts = OUT / "matched_images_v1.json"
    images = read(image_receipts)
    if images["plan_sha256"] != sha(manifest):
        raise ValueError("Image receipts belong to a different cohort")
    by_id = {r["image_id"]: r for r in images["images"]}
    rows = []
    for row in read(manifest)["pairs"]:
        if row["split"] != "development":
            continue
        source, target = (row[role] for role in ("source", "target"))
        if row["dimension"] == "dog_color":
            options = [f"The dog is {v}." for v in (target["fact"], source["fact"], "white")]
        elif row["dimension"] == "giraffe_count":
            opts = {"one": "There is one giraffe.", "two": "There are two giraffes."}
            options = [opts[target["fact"]], opts[source["fact"]], "There are three giraffes."]
        else:
            raise ValueError(f"Unknown matched dimension: {row['dimension']}")
        rows.append({
            "case": row["case"].replace("/", "_"), "question": {"text": row["question"]},
            "dimension": row["dimension"], "source": by_id[source["image_id"]],
            "target": by_id[target["image_id"]], "candidate_answers": options,
            "source_fact": source["fact"], "target_fact": target["fact"],
        })
    if len(rows) != 6:
        raise ValueError("Expected six preregistered development pairs")
    reference = runner.RUN / "plan.json"
    parent = read(reference)
    plan = {**parent,"cases":rows,"source_sha256":sha(__file__),"base_driver_sha256":sha(Path(runner.__file__)),
            "parent_plan_sha256":sha(reference),"manifest_sha256":sha(manifest),
            "image_receipts_sha256":sha(image_receipts),"split":"development"}
    freeze(RUN / "plan.json", plan)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare","generate","evaluate"))
    args = p.parse_args()
    plan = prepare()
    if args.phase == "prepare":
        print("Six registered pairs; twelve held-out pairs remain sealed.")
        return
    runner.RUN = RUN
    with campaign.gpu_owner(ARCHIVE):
        (runner.generate if args.phase == "generate" else runner.evaluate)(plan)


if __name__ == "__main__":
    main()
