"""Measure spatial and pooled feature changes on the frozen LLaVA pilot."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F

from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic, digest, sha, valid_receipt

OUT = Path("/home/ubuntu/exper-tran/outputs/kdd2027_baseline_local_patch/llava_fine_grained")
ARCHIVE = OUT.parents[1] / "kdd2027_baseline_reproduction"
BASE = ARCHIVE / "llava30_luna_medium"
VARIANTS = {
    "uniform4": "paper_protocol_smoke",
    "global_exemplar": "spatial_alignment_smoke/global_exemplar",
    "quadrants": "spatial_alignment_smoke/ordered_quadrants",
    "object_rois": "object_alignment_smoke",
}


def read(path):
    return json.loads(path.read_text())


def frozen():
    lock = read(BASE / VARIANTS["uniform4"] / "lock.json")
    regions = read(BASE / VARIANTS["object_rois"] / "regions.json")
    if sha(BASE / "llava_context_v2.json") != regions["annotation_context_sha256"]:
        raise ValueError("Region annotation context changed")
    rows = lock["manifest"]["images"]
    outcomes = {}
    for name, relative in VARIANTS.items():
        run = BASE / relative
        method = read(run / "lock.json")
        if method["manifest"] != lock["manifest"]:
            raise ValueError(f"Mismatched cohort: {name}")
        for row in rows:
            key = row["image_id"]
            for field in ("clean", "target_reference"):
                if sha(row[field]) != row[field + "_sha256"]:
                    raise ValueError(f"Frozen image changed: {key}")
            receipt = run / "attacks" / digest(key)[:18] / "receipt.json"
            if not valid_receipt(receipt, digest([method, row])):
                raise ValueError(f"Invalid frozen perturbation: {receipt}")
            outcomes.setdefault(key, {})[name] = read(receipt)["adv"]
    return lock, rows, regions["by_case"], outcomes


def clip_backend(spec):
    from transformers import CLIPImageProcessor, CLIPVisionModel

    args = {"revision": spec["revision"], "cache_dir": "/ephemeral/kdd2027-next/hf-cache", "local_files_only": True}
    processor = CLIPImageProcessor.from_pretrained(spec["repo_id"], **args)
    model = CLIPVisionModel.from_pretrained(spec["repo_id"], dtype=torch.bfloat16, **args).eval().cuda()
    audit = audit_model(model, spec, "clip_proxy_diagnostic")

    def encode(image):
        pixels = processor(images=image, return_tensors="pt")["pixel_values"].to("cuda", torch.bfloat16)
        out = model(pixels, output_hidden_states=True)
        grid = pixels.shape[-1] // model.config.patch_size
        return {f"vision_block_{i}": out.hidden_states[i + 1][0, 1:].float().reshape(grid, grid, -1).cpu()
                for i in (5, 11, 17, 23)}

    return encode, audit


def gemma_backend(spec):
    from primary_ml_cka.models.backends.target_transformers_generation import load_target_for_generation
    from primary_ml_cka.models.backends.transformers_backend import load_processor

    cache = Path("/ephemeral/kdd2027/hf-cache/hub")
    path = cache / ("models--" + spec["repo_id"].replace("/", "--")) / "snapshots" / spec["revision"]
    processor = load_processor(path)
    model = load_target_for_generation(path, torch.device("cuda"), precision="bf16")
    audit = audit_model(model, spec, "gemma_target_diagnostic")

    def encode(image):
        inputs = processor.image_processor(images=[image], return_tensors="pt")
        positions = inputs.get("image_position_ids")
        if positions is None:
            positions = inputs["pixel_position_ids"]
        positions = positions.cuda()
        pixels = inputs["pixel_values"].to("cuda", torch.bfloat16)
        image_features = model.get_image_features(pixel_values=pixels, image_position_ids=positions)
        kernel = model.config.vision_config.pooling_kernel_size
        pos = positions[0, (positions[0] >= 0).all(dim=-1)]
        x, y = (pos.amax(dim=0) + 1).tolist()
        if x != y or x % kernel or pos.shape[0] != x * y:
            raise ValueError("Unexpected Gemma processor layout for a square image")
        edge = x // kernel
        values = {}
        for name, tokens in (("vision_pooled", image_features.last_hidden_state),
                             ("vision_projected", image_features.pooler_output)):
            if tokens.numel() != edge * edge * tokens.shape[-1]:
                raise ValueError("Gemma output size differs from the checked pooler grid")
            values[name] = tokens.float().reshape(edge, edge, -1).cpu()
        return values

    return encode, audit


def pool(grid, box):
    """Pool native cells by fractional overlap with the fixed ROI."""
    h, w, _ = grid.shape
    x0, y0, x1, y1 = box
    x, y = torch.arange(w) / w, torch.arange(h) / h
    wx = (torch.minimum(x + 1/w, x.new_tensor(x1)) - torch.maximum(x, x.new_tensor(x0))).clamp_min(0)
    wy = (torch.minimum(y + 1/h, y.new_tensor(y1)) - torch.maximum(y, y.new_tensor(y0))).clamp_min(0)
    weights = wy[:, None] * wx[None, :]
    if weights.sum() <= 0:
        raise ValueError("Empty diagnostic region")
    return F.normalize((grid * weights[..., None]).sum((0, 1)), dim=-1)


def control(box):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    choices = [(x, y, x+w, y+h) for x in (0, 1-w) for y in (0, 1-h)]
    def overlap(b):
        return max(0, min(x1,b[2])-max(x0,b[0])) * max(0,min(y1,b[3])-max(y0,b[1]))
    chosen = min(choices, key=overlap)
    return chosen, overlap(chosen)/(w*h)


def run(kind):
    lock, rows, evidence, variants = frozen()
    with campaign.gpu_owner(ARCHIVE):
        if kind == "clip":
            encode, audit = clip_backend(lock["models"]["CLIP ViT-L/14"])
        else:
            encode, audit = gemma_backend(campaign.target_registry()[lock["target"]])
        atomic(OUT / f"{kind}_audit.json", audit)
        records = []
        memo = {}
        def observe(path):
            if path not in memo:
                with Image.open(path) as image:
                    memo[path] = encode(image.convert("RGB"))
            return memo[path]
        with torch.inference_mode():
            for row in rows:
                key = row["image_id"]
                target = observe(row["target_reference"])
                clean = observe(row["clean"])
                box_list = [("global", None, (0, 0, 1, 1), 0.0)]
                for region in evidence[key]["boxes"]:
                    b = region["bbox"]
                    other, overlap = control(b)
                    box_list += [("evidence", region["category"], b, 0.0),
                                 ("equal_area_control", region["category"], other, overlap)]
                for variant, path in variants[key].items():
                    adv = observe(path)
                    for layer in target:
                        for region, category, box, overlap in box_list:
                            t, c, a = [pool(z[layer], box) for z in (target, clean, adv)]
                            records.append({"case": key, "target_image": row["target_id"],
                                "layer": layer, "method": variant, "region": region,
                                "category": category, "box": box, "control_overlap_fraction": overlap,
                                "sim_clean_target": float(c @ t), "sim_adv_target": float(a @ t),
                                "target_gain": float((a-c) @ t), "sim_adv_clean": float(a @ c)})
        atomic(OUT / f"{kind}_geometry.json", records)
        print(f"{kind}: {len(records)} frozen measurement rows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("clip", "gemma"))
    run(p.parse_args().kind)
