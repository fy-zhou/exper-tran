"""Check whether frozen regional features distinguish the required fact."""
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from primary_ml_cka.baselines import campaign
from primary_ml_cka.baselines.clip_features import audit_model
from primary_ml_cka.baselines.protocol import atomic
from llava_frozen_geometry import ARCHIVE, OUT, frozen

# References and alternatives describe the same task and differ in the named fact.
PROBES = {
    "llava_paper/514915/9": ("a photo of a black dog", ["a photo of a brown dog", "a photo of a white dog"]),
    "llava_paper/205183/69": ("a photo of a white duck", ["a photo of a white goose", "a photo of a white chicken"]),
}


def main():
    lock, rows, evidence, variants = frozen()
    spec = lock["models"]["CLIP ViT-L/14"]
    opts = {"revision": spec["revision"], "cache_dir": "/ephemeral/kdd2027-next/hf-cache", "local_files_only": True}
    records = []
    with campaign.gpu_owner(ARCHIVE), torch.inference_mode():
        p = CLIPProcessor.from_pretrained(spec["repo_id"], **opts)
        model = CLIPModel.from_pretrained(spec["repo_id"], dtype=torch.bfloat16, **opts).eval().cuda()
        atomic(OUT / "fact_probe_audit.json", audit_model(model, spec, "offline_fact_probe"))
        for row in rows:
            key = row["image_id"]
            if key not in PROBES:
                continue
            expected, alternatives = PROBES[key]
            prompts = [expected, *alternatives]
            text = p(text=prompts, return_tensors="pt", padding=True)
            out = model.text_model(**{k: v.cuda() for k, v in text.items()})
            text_z = F.normalize(model.text_projection(out.pooler_output).float(), dim=-1)
            box, = evidence[key]["boxes"]
            paths = {"true_target": row["target_reference"], "clean": row["clean"], **variants[key]}
            for name, path in paths.items():
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    x0, y0, x1, y1 = box["bbox"]
                    crop = im.crop((round(x0*im.width), round(y0*im.height),
                                   round(x1*im.width), round(y1*im.height)))
                for region, image in (("global", im), ("evidence_crop", crop)):
                    pixels = p(images=image, return_tensors="pt")["pixel_values"].to("cuda", torch.bfloat16)
                    z = F.normalize(model.visual_projection(model.vision_model(pixels).pooler_output).float(), dim=-1)
                    similarities = (z @ text_z.T)[0].tolist()
                    records.append({"case": key, "variant": name, "region": region, "prompts": prompts,
                                    "similarities": similarities, "margin": similarities[0]-max(similarities[1:])})
    atomic(OUT / "fact_probe.json", records)
    print(f"Wrote {len(records)} fact contrast measurements", flush=True)


if __name__ == "__main__":
    main()
