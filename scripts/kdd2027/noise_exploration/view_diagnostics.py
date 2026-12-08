"""Forward-only view stability probes on frozen ImageNet development images."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from attack_optimizers import differentiable_resize_pad
import vision_features
from frozen_pixels import V8, OUT, pixels, read
from primary_ml_cka.baselines.protocol import digest, freeze, sha

CONDITION = "V8_f925cb7ed04c3b7c13"
VIEWS = ("identity", "resize_pad", "horizontal_flip", "brightness_90", "downsample_112")


def variants(image, seed):
    return torch.cat((image, differentiable_resize_pad(image, generator=torch.Generator().manual_seed(seed)),
                      image.flip((-1,)), image * 0.9,
                      F.interpolate(F.interpolate(image, (112, 112), mode="bilinear", align_corners=False, antialias=True),
                                    (224, 224), mode="bilinear", align_corners=False)), dim=0)


@torch.inference_mode()
def run(name):
    vision_features.OUT = OUT / "view_diagnostics"
    out = vision_features.OUT
    condition_path = V8 / "conditions" / f"{CONDITION}.json"
    manifest_path = V8 / "manifests" / "screen.json"
    condition = read(condition_path)
    if name not in condition["layers"] or vision_features.REGISTRY[name]["family"] == condition["family"]:
        raise ValueError("Wrong or non-disjoint development surrogate")
    if len(read(manifest_path)["images"]) != 10:
        raise ValueError("Expected exact archived development screen")
    file_name = digest(name)[:12]
    path = out / f"{file_name}.npz"
    receipt = out / f"{file_name}.json"
    if receipt.exists():
        saved = read(receipt)
        if (saved["arrays_sha256"] != sha(path) or saved["condition_sha256"] != sha(condition_path)
                or saved["manifest_sha256"] != sha(manifest_path)):
            raise ValueError("Changed view diagnostic artifact")
        return
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model = vision_features.VisionProxy(name, [.25,.50,.75,1.], patch_k=1, role="frozen_view_diagnostic")
    model.to("cuda")
    if model.layers != condition["layers"][name]:
        raise ValueError("Frozen layer taps differ")
    features = []
    inputs = []
    for row in read(manifest_path)["images"]:
        case = V8 / "attacks" / CONDITION / digest(row["image_id"])[:18] / "state.json"
        state = read(case)
        if state["condition"] != CONDITION or state["image_id"] != row["image_id"] or state["target_access"] is not False:
            raise ValueError("Changed development provenance")
        view_seed = int(digest([42,row["image_id"],"posthoc_view"])[:15],16)
        batch = []
        for role in ("clean", "adv"):
            image_path = state[role]
            if sha(image_path) != state["png_hashes"][image_path]:
                raise ValueError(f"Changed frozen development PNG: {image_path}")
            image = torch.from_numpy(pixels(image_path)).permute(2,0,1)[None].cuda().float()/255
            batch.append(variants(image,view_seed))
        features.append({str(layer):value[0].detach().cpu().float()
                         for layer,value in model.features(torch.cat(batch)).items()})
        inputs.append({"image_id":row["image_id"],"directions":row["transition"],"case_sha256":sha(case),"view_seed":view_seed})
    arrays = {l:torch.stack([x[l] for x in features]).numpy() for l in features[0]}
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,**arrays)
    temp.replace(path)
    freeze(receipt, {"model": name, "revision":model.spec, "views":list(VIEWS),
        "layers":model.layers,"rows":inputs,"arrays_sha256":sha(path),"condition_sha256":sha(condition_path),
        "manifest_sha256":sha(manifest_path), "seconds":time.monotonic()-start,
        "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"image_forwards":model.image_forwards})
    print(name,len(inputs),model.layers,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    run(parser.parse_args().model)
