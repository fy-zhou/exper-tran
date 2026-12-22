"""Locate the archived formal 16/255 images corresponding to the direct-8 table."""
from frozen_pixels import BASE, V8, read
from primary_ml_cka.baselines.protocol import digest, sha

from direct_baselines import SUPPORTED, archive as standard_archive
from direct_extra_baselines import archive as extra_archive


def source(task, method):
    if method == "ours":
        if task == "imagenet":
            record = read(V8/"paper_closeout/final_method_lock.json")
            condition = record["families"]["internvl"]["uniform"]["condition"]
            if condition["epsilon"] != 16/255:
                raise ValueError("Archived Ours condition has a different radius")
            folder = V8/"attacks"/condition["id"]
            rows = read(V8/"manifests/final150.json")["images"]
            def receipt(row):
                return folder/digest(row["image_id"])[:18]/"state.json"
            return rows, receipt
        if task == "crossvlad":
            folder, = (BASE/"crossvlad85/runs").glob("crossvlad_ours_internvl_*")
        else:
            folder, = (BASE/"native_tasks_ours_first/runs").glob("llava_bench_coco_internvl_30_*")
        rows = read(folder/"lock.json")["manifest"]["images"]
        directory = folder/"attacks"
    elif task == "imagenet" and method == "foa_attack":
        folder = BASE/"extension/runs/imagenet_foa_attack_29c5c7cef8fc733e71"
        manifest = BASE/"extension/manifests/imagenet.json"
        if read(folder/"lock.json")["manifest_sha256"] != sha(manifest):
            raise ValueError("Archived FOA cohort checksum changed")
        rows = read(manifest)["images"]
        directory = folder/"attacks"
    elif method in SUPPORTED[task]:
        lock, rows, _ = standard_archive(task,method)
        directory = lock.parent/"attacks"
        if task == "imagenet":
            directory = directory/method
    else:
        lock, _, rows, _ = extra_archive(task,method)
        directory = lock.parent/"attacks"
    def receipt(row):
        return directory/digest(row["image_id"])[:18]/"receipt.json"
    return rows, receipt
