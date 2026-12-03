"""Freeze annotation-only same-object spatial controls from untouched COCO val images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
import zipfile
from collections import defaultdict

from PIL import Image, ImageOps

from llava_matched_images import retrieve
from llava_matched_pairs import ANNOTATIONS, EXPECTED, OUT, exclude, read
from primary_ml_cka.baselines.protocol import freeze, sha

MIN_AREA = 0.03
MIN_SEPARATION = 0.22
MIN_GAP = 0.02
# Common cross-object relations with an unambiguous singular subject and landmark.
PAIRS = (("dog", "person"), ("cat", "person"), ("cup", "bottle"), ("chair", "person"),
         ("bicycle", "person"), ("laptop", "person"), ("cup", "laptop"), ("dog", "chair"),
         ("car", "person"), ("bottle", "person"), ("cup", "person"), ("bird", "person"))
SPLITS = {"development": 2, "held_out": 4}


def bounds(instance, image):
    x, y, w, h = instance["bbox"]
    W, H = image["width"], image["height"]
    return (x / W, y / H, (x + w) / W, (y + h) / H)


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def center(box, axis):
    return (box[axis] + box[axis + 2]) / 2


def order(subject, landmark, axis):
    s, l = center(subject, axis), center(landmark, axis)
    if abs(s - l) < MIN_SEPARATION:
        return None
    if subject[axis + 2] + MIN_GAP <= landmark[axis]:
        return "before"
    if landmark[axis + 2] + MIN_GAP <= subject[axis]:
        return "after"
    return None


def pool(excluded):
    with zipfile.ZipFile(ANNOTATIONS) as archive:
        annotations = json.loads(archive.read("annotations/instances_val2017.json"))
    categories = {row["id"]: row["name"] for row in annotations["categories"]}
    images = {r["id"]: r for r in annotations["images"] if r["id"] not in excluded}
    objects = defaultdict(lambda: defaultdict(list))
    for row in annotations["annotations"]:
        if row["image_id"] in images:
            objects[row["image_id"]][categories[row["category_id"]]].append(row)
    pools = defaultdict(list)
    for image_id, image in sorted(images.items()):
        for pair in PAIRS:
            annotated = [objects[image_id].get(category, []) for category in pair]
            if any(len(matches) != 1 or matches[0]["iscrowd"] for matches in annotated):
                continue
            subject, landmark = (bounds(matches[0], image) for matches in annotated)
            if min(area(subject), area(landmark)) < MIN_AREA:
                continue
            label = order(subject, landmark, 0)
            if label is None:
                continue
            pools[label].append({
                "image_id": image_id, "file_name": image["file_name"], "width": image["width"],
                "height": image["height"], "fact": {"before": "left", "after": "right"}[label],
                "boxes": [subject, landmark], "subject": pair[0], "landmark": pair[1],
            })
    return pools


def register():
    if sha(ANNOTATIONS) != EXPECTED:
        raise ValueError("Unexpected annotation archive")
    excluded, exclusions = exclude()
    prior = OUT / "matched_pairs_v1.json"
    excluded.update(row[role]["image_id"] for row in read(prior)["pairs"] for role in ("source", "target"))
    candidates = pool(excluded)
    rng = random.Random(42)
    used = set()
    rows = []
    for split, n in SPLITS.items():
        for label in ("before", "after"):
            options = {r["image_id"]: r for r in candidates[label] if r["image_id"] not in used}
            selected = rng.sample(sorted(options), n)
            for image_id in selected:
                row = options[image_id]
                source_fact = row["fact"]
                target_fact = "right" if source_fact == "left" else "left"
                subject, landmark = row["subject"], row["landmark"]
                mirrored_boxes = [[1 - x1, y0, 1 - x0, y1] for x0, y0, x1, y1 in row["boxes"]]
                rows.append({**row, "split": split, "source_fact": source_fact, "target_fact": target_fact,
                             "target_boxes": mirrored_boxes,
                             "question": f"Is the {subject} to the left or to the right of the {landmark} in the image?"})
                used.add(image_id)
    if len(rows) != 12 or len(used) != 12 or used & excluded:
        raise ValueError("Spatial pairs are incomplete or overlap another cohort")
    plan = {"cohort": "supplemental COCO horizontal-reflection spatial controls",
            "annotation_sha256": EXPECTED, "source_sha256": sha(__file__), "seed": 42,
            "excluded_manifest_hashes": {str(p): sha(p) for p in [*exclusions, prior]},
            "min_center_separation": MIN_SEPARATION, "min_box_gap": MIN_GAP, "min_object_area": MIN_AREA,
            "pairs": rows}
    freeze(OUT / "matched_relations_v1.json", plan)
    return plan


def prepare_image(row):
    root = OUT / "matched_relation_images_v1"
    image = retrieve((row["image_id"], row["file_name"], row["width"], row["height"]), root=root)
    target = root / f'{row["image_id"]}_mirrored.png'
    with Image.open(image["clean"]) as source:
        flipped = ImageOps.mirror(source)
    if target.exists():
        with Image.open(target) as saved:
            if flipped.size != saved.size or flipped.tobytes() != saved.tobytes():
                raise ValueError("Frozen spatial control differs from the exact horizontal flip")
    else:
        temp = target.with_suffix(".tmp.png")
        flipped.save(temp)
        temp.replace(target)
    return {**image, "target": str(target), "target_sha256": sha(target)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-images", action="store_true")
    args = parser.parse_args()
    plan = register()
    if args.prepare_images:
        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(prepare_image, plan["pairs"]))
        freeze(OUT / "matched_relation_images_v1.json",
               {"plan_sha256": sha(OUT / "matched_relations_v1.json"), "images": receipts})
        print(f"Verified {len(receipts)} source images and their PNG mirrors")
    else:
        print(f'Registered {len(plan["pairs"])} disjoint spatial controls')
