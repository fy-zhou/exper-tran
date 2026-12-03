"""Retrieve and freeze the image bytes for the registered auxiliary COCO pairs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import zipfile

from PIL import Image
from llava_matched_pairs import ANNOTATIONS, EXPECTED, OUT
from primary_ml_cka.baselines.protocol import freeze, sha


def retrieve(record):
    iid, name, width, height = record
    if not re.fullmatch(r"[0-9]{12}\.jpg", name) or int(Path(name).stem) != iid:
        raise ValueError("Unexpected COCO image path")
    root = OUT / "matched_images_v1"
    raw = root / name
    png = raw.with_suffix(".png")
    receipt = raw.with_suffix(".json")
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if sha(raw) != old["source_sha256"] or sha(png) != old["clean_sha256"]:
            raise ValueError(f"Frozen COCO image changed: {name}")
        return old
    root.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        temp = raw.with_suffix(".jpg.partial")
        url = "http://images.cocodataset.org/val2017/" + name
        subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "60", "-o", str(temp), url], check=True)
        temp.replace(raw)
    with Image.open(raw) as im:
        if im.size != (width, height):
            raise ValueError(f"COCO image dimensions differ from annotations: {name}")
        tmp = raw.with_suffix(".tmp.png")
        im.convert("RGB").resize((224,224), Image.Resampling.BICUBIC).save(tmp)
        tmp.replace(png)
    result = {"image_id": iid, "source_sha256": sha(raw), "clean": str(png), "clean_sha256": sha(png)}
    freeze(receipt, result)
    return result


def main():
    if sha(ANNOTATIONS) != EXPECTED:
        raise ValueError("COCO annotation archive mismatch")
    plan = OUT / "matched_pairs_v1.json"
    pairs = json.loads(plan.read_text())["pairs"]
    ids = {p[role]["image_id"] for p in pairs for role in ("source", "target")}
    with zipfile.ZipFile(ANNOTATIONS) as archive:
        data = json.loads(archive.read("annotations/instances_val2017.json"))
    rows = sorted((r["id"], r["file_name"], r["width"], r["height"]) for r in data["images"] if r["id"] in ids)
    if len(rows) != len(ids):
        raise ValueError("Missing registered COCO image")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(retrieve, rows))
    freeze(OUT / "matched_images_v1.json", {"plan_sha256": sha(plan), "images": results})
    print(f"Verified {len(results)} registered COCO images")


if __name__ == "__main__":
    main()
