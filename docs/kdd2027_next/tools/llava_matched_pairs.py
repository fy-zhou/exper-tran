"""Freeze independent COCO validation pairs with the same object and opposite facts."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import zipfile

from primary_ml_cka.baselines.protocol import freeze, sha

ARCHIVE = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_reproduction")
OUT = ARCHIVE.parent / "kdd2027_baseline_local_patch/llava_fine_grained"
ANNOTATIONS = Path("/ephemeral/kdd2027/datasets/annotations_trainval2017.zip")
EXPECTED = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
DESIGN = {
    "dog_color": ("What color is the dog in the image?", ("black", "brown")),
    "giraffe_count": ("How many giraffes are depicted in the image?", ("one", "two")),
}


def read(path):
    return json.loads(path.read_text())


def exclude():
    paths = list((ARCHIVE / "extension/manifests").glob("*.json"))
    paths += [ARCHIVE / "native_tasks_ours_first/reference_pool.json",
              ARCHIVE / "crossvlad85/reference_pool.json",
              ARCHIVE / "crossvlad85/crossvlad_manifest.json"]
    result = set()
    # Earlier manifests use both namespaced image IDs and zero-padded path names.
    for path in paths:
        values = re.findall(r'(?:llava_coco|coco2017|crossvlad)/(\d+)|(?:/|")0{5,}(\d+)\.(?:jpg|png)',
                            path.read_text())
        result.update(int(a or b) for a, b in values)
        pool = read(path)
        if isinstance(pool, dict):
            result.update(r["image_id"] for r in pool.get("images", []) if isinstance(r["image_id"], int))
    return result, paths


def pools():
    if sha(ANNOTATIONS) != EXPECTED:
        raise ValueError("Unexpected COCO archive hash")
    excluded, paths = exclude()
    with zipfile.ZipFile(ANNOTATIONS) as z:
        boxes = json.loads(z.read("annotations/instances_val2017.json"))
        caps = json.loads(z.read("annotations/captions_val2017.json"))
    cats = {r["id"]: r["name"] for r in boxes["categories"]}
    im = {r["id"]: r for r in boxes["images"] if r["id"] not in excluded}
    objects = defaultdict(lambda: defaultdict(list))
    descriptions = defaultdict(list)
    for row in boxes["annotations"]:
        if row["image_id"] in im:
            objects[row["image_id"]][cats[row["category_id"]]].append(row)
    for row in caps["annotations"]:
        if row["image_id"] in im:
            descriptions[row["image_id"]].append(row["caption"])
    output = defaultdict(list)
    for iid, metadata in sorted(im.items()):
        width, height = metadata["width"], metadata["height"]
        for dimension, category in (("dog_color", "dog"), ("giraffe_count", "giraffe")):
            instances = objects[iid][category]
            if not instances or any(b["iscrowd"] for b in instances):
                continue
            if dimension == "dog_color":
                if len(instances) != 1:
                    continue
                mentions = {color: sum(re.search(rf"\b{color}\s+dog\b", text.lower()) is not None
                                       for text in descriptions[iid]) for color in ("black","brown")}
                if sum(n > 0 for n in mentions.values()) != 1:
                    continue
                fact = max(mentions, key=mentions.get)
            else:
                if len(instances) not in (1,2):
                    continue
                fact = ("one","two")[len(instances)-1]
            normalized = []
            for inst in instances:
                x, y, w, h = inst["bbox"]
                if w*h/(width*height) < .035:
                    break
                normalized.append([x/width,y/height,(x+w)/width,(y+h)/height])
            if len(normalized) != len(instances):
                continue
            union = [min(x[0] for x in normalized),min(x[1] for x in normalized),
                     max(x[2] for x in normalized),max(x[3] for x in normalized)]
            output[dimension, fact].append({"image_id":iid,"fact":fact,"file_name":metadata["file_name"],
                                             "boxes": normalized,"union":union,"captions":descriptions[iid]})
    return output, paths


def register():
    candidates, exclusions = pools()
    rng = random.Random(42)
    used = set()
    rows = []
    for dimension, (question, facts) in DESIGN.items():
        # The strict validation-only color pool has six eligible black-dog images.
        # Reserve four for held-out pairs before any target responses are produced.
        sizes = (1, 2) if dimension == "dog_color" else (2, 4)
        for phase, n in zip(("development", "held_out"), sizes, strict=True):
            for t in facts:
                s, = [v for v in facts if v != t]
                targets = [r for r in candidates[dimension,t] if r["image_id"] not in used]
                rng.shuffle(targets)
                if len(targets) < n:
                    raise ValueError(f"Insufficient disjoint targets for {phase}/{dimension}/{t}")
                for target in targets[:n]:
                    available = [r for r in candidates[dimension,s] if r["image_id"] not in used]
                    if not available:
                        raise ValueError(f"Insufficient disjoint sources for {phase}/{dimension}/{s}")
                    def geometry(row):
                        x0,y0,x1,y1 = row["union"]
                        return math.log((x1-x0)*(y1-y0)),(x0+x1)/2,(y0+y1)/2
                    a = geometry(target)
                    source = min(available,key=lambda p:(sum((v-u)**2 for u,v in zip(a,geometry(p))),p["image_id"]))
                    used.update((source["image_id"],target["image_id"]))
                    rows.append({"case":f"{dimension}/{source['image_id']}/{target['image_id']}",
                                 "split":phase,"dimension":dimension,"question":question,
                                 "source":source,"target":target})
    data={"cohort":"supplementary COCO2017-val matched pairs", "seed":42, "source_sha256":sha(__file__),
          "annotations_sha256":EXPECTED, "excluded_manifests":{str(p):sha(p) for p in exclusions},
          "target_responses_accessed_for_selection":False,
          "eligible_pools":{f"{k[0]}:{k[1]}":len(v) for k,v in candidates.items()},"pairs":rows}
    freeze(OUT/"matched_pairs_v1.json",data)
    print(data["eligible_pools"])
    print(f"Frozen {len(rows)} pairs across two facts; {len(used)} unique images")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    register()
