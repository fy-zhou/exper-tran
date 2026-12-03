"""Measure frozen object-location evidence before and after vision-language projection."""
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from llava_answer_transfer import SNAPSHOT
from llava_frozen_geometry import gemma_backend, pool
from llava_matched_pairs import ARCHIVE, OUT, read
from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import digest, freeze, sha, valid_receipt

RUN = OUT / "spatial_answer_transfer_v1"


def llava_backend(spec):
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    proc = AutoProcessor.from_pretrained(SNAPSHOT, local_files_only=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        SNAPSHOT, dtype=torch.bfloat16, local_files_only=True
    ).eval().cuda()
    audit = audit_model(model, spec, "llava_surrogate_spatial_diagnostic")
    inner = model.model

    def encode(image):
        pixels = proc.image_processor(images=[image], return_tensors="pt")["pixel_values"].cuda().bfloat16()
        tokens = inner.vision_tower(pixels, output_hidden_states=True).hidden_states[model.config.vision_feature_layer]
        if model.config.vision_feature_select_strategy != "default":
            raise ValueError("Expected LLaVA visual features without the CLS token")
        tokens = tokens[:, 1:]
        side = pixels.shape[-1] // model.config.vision_config.patch_size
        return {"vision_native": tokens[0].float().reshape(side, side, -1).cpu(),
                "vision_projected": inner.multi_modal_projector(tokens)[0].float().reshape(side, side, -1).cpu()}
    return encode, audit


def placement(grid, source_grid, target_grid, source_boxes, target_boxes):
    evidence = []
    for role, source_box, target_box in zip(("subject", "landmark"), source_boxes, target_boxes, strict=True):
        anchor = F.normalize(pool(source_grid, source_box) + pool(target_grid, target_box), dim=0)
        a = pool(grid, source_box)
        b = pool(grid, target_box)
        evidence.append({"role": role, "source_box_similarity": float(a @ anchor),
                         "target_box_similarity": float(b @ anchor), "target_minus_source": float((b - a) @ anchor)})
    return evidence


def collect_inputs(plan):
    registered = {f"spatial_{r['image_id']}": r for r in read(OUT / "matched_relations_v1.json")["pairs"]
                  if r["split"] == "development"}
    result = []
    for case in plan["cases"]:
        cid = case["case"]
        paths = {k: case[k]["clean"] for k in ("source", "target")}
        for role, path in paths.items():
            if sha(path) != case[role]["clean_sha256"]:
                raise ValueError(f"Changed spatial control: {cid}/{role}")
        for arm in plan["arms"]:
            path = RUN / arm / cid / "receipt.json"
            if not valid_receipt(path, digest([plan, case, arm])):
                raise ValueError(f"Unfrozen spatial input: {cid}/{arm}")
            paths[arm] = read(path)["adv"]
        result.append((cid, paths, registered[cid]))
    if len(result) != 4:
        raise ValueError("Expected four development cases")
    return result


def main():
    plan_path = RUN / "plan.json"
    plan = read(plan_path)
    inputs = collect_inputs(plan)
    dest = RUN / "spatial_geometry"
    freeze(dest / "lock.json", {"plan_sha256": sha(plan_path), "driver_sha256": sha(__file__),
                               "roi_metric": "reference mean semantic template; target box cosine minus source box cosine"})
    encoders = {"llava": (llava_backend, plan["surrogate"]),
                "gemma": (gemma_backend, read(RUN / "target_audit.json")["model"])}
    for name, (load, spec) in encoders.items():
        result_path = dest / f"{name}.json"
        if result_path.exists():
            continue
        with campaign.gpu_owner(ARCHIVE), torch.inference_mode():
            encode, audit = load(spec)
            records = []
            for case, paths, boxes in inputs:
                grids = {}
                for role, path in paths.items():
                    with Image.open(path) as image:
                        grids[role] = encode(image.convert("RGB"))
                for role, stages in grids.items():
                    for stage, grid in stages.items():
                        evidence = placement(grid, grids["source"][stage], grids["target"][stage],
                                             boxes["boxes"], boxes["target_boxes"])
                        records.append({"case": case, "role": role, "stage": stage, "evidence": evidence,
                                        "placement_margin": sum(r["target_minus_source"] for r in evidence) / 2})
            freeze(result_path, {"audit": audit, "rows": records})
            print(f"{name}: {len(records)} verified geometry rows", flush=True)
            del encode
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
