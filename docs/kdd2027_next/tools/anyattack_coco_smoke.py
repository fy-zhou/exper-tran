"""Paired development-only preprocessing diagnostic for an archived generator."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import zipfile

from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts/kdd2027/prepared"))
from reproduction import load_anyattack
from primary_ml_cka.baselines.campaign import gpu_owner
from primary_ml_cka.baselines.protocol import atomic, freeze

BASE = Path("/home/ubuntu/exper-tran/outputs")
ARCHIVE = BASE / "kdd2027_baseline_reproduction"
OUT = BASE / "kdd2027_baseline_local_patch" / "anyattack_coco_dev"
CACHE = Path("/ephemeral/kdd2027-next")
UPSTREAM = Path("/home/ubuntu/baseline-upstreams/anyattack")
DECODER = "bed1f25d46b4eaef0c3d4eb39c3853b2241991cc048b3b2fff21b7b8c38e0070"
VOCAB = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def candidate_pairs():
    blocked = set()
    for relative in (
        "native_tasks_ours_first/reference_pool.json", "crossvlad85/reference_pool.json",
        "extension/manifests/coco_captioning.json", "extension/manifests/llava_bench_coco.json",
        "crossvlad85/crossvlad_manifest.json",
    ):
        data = json.loads((ARCHIVE / relative).read_text())
        blocked.update(map(int, data.get("excluded_attack_ids", [])))
        for row in data["images"]:
            blocked.add(int(str(row.get("coco_id", row["image_id"])).split("/")[-1]))
            if row.get("target_reference"):
                blocked.add(int(Path(row["target_reference"]).stem))
    with zipfile.ZipFile(CACHE / "annotations.zip") as archive:
        data = json.loads(archive.read("annotations/captions_val2017.json"))
    captions = {}
    for row in sorted(data["annotations"], key=lambda x: x["id"]):
        captions.setdefault(row["image_id"], row["caption"])
    ids = random.Random(20261201).sample(sorted(set(captions) - blocked), 60)
    return [{"source": source, "target": target, "caption": captions[target]}
            for source, target in zip(ids[:30], ids[30:])]


def download(identity):
    path = OUT / "source_images" / f"{identity:012}.jpg"
    if not path.exists():
        temp = path.with_suffix(".partial")
        url = f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{identity:012}.jpg"
        subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "45",
                        "-o", str(temp), url], check=True)
        temp.replace(path)
    return identity, path


def tokens(captions):
    vocab = CACHE / "openai_clip_bpe.gz"
    if file_sha(vocab) != VOCAB:
        raise ValueError("CLIP BPE vocabulary hash differs")
    source = UPSTREAM / "models/clip/simple_tokenizer.py"
    spec = importlib.util.spec_from_file_location("anyattack_clip_tokenizer", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    codec = module.SimpleTokenizer(bpe_path=str(vocab))
    rows = torch.zeros((len(captions), 77), dtype=torch.long)
    for i, text in enumerate(captions):
        ids = [codec.encoder["<|startoftext|>"], *codec.encode(text),
               codec.encoder["<|endoftext|>"]]
        if len(ids) > 77:
            raise ValueError("Unexpected caption exceeds context length")
        rows[i, :len(ids)] = torch.tensor(ids)
    return rows.cuda()


def main():
    (OUT / "source_images").mkdir(parents=True, exist_ok=True)
    pairs = candidate_pairs()
    freeze(OUT / "cohort.json", {"seed": 20261201, "scope": "independent COCO2017 validation",
                                "annotation_sha256": file_sha(CACHE / "annotations.zip"), "pairs": pairs})
    ids = [r[k] for r in pairs for k in ("source", "target")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = dict(pool.map(download, ids))
    freeze(OUT / "image_hashes.json", {str(k): file_sha(p) for k, p in paths.items()})
    profiles = {
        "upstream_spatial": transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                                transforms.ToTensor()]),
        "canonical_square": transforms.Compose([transforms.Resize((224, 224),
                        interpolation=transforms.InterpolationMode.BICUBIC), transforms.ToTensor()]),
    }
    with (ARCHIVE / "reproduction_owner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with gpu_owner(ARCHIVE), torch.inference_mode():
            encoder, decoder, audits = load_anyattack(UPSTREAM, CACHE / "ViT-B-32.pt",
                                                      CACHE / "coco_cos.pt", DECODER)
            atomic(OUT / "bf16_audit.json", audits)
            text = F.normalize(encoder.encode_text(tokens([r["caption"] for r in pairs])).float(), dim=-1)
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)

            def encode(pixel):
                return F.normalize(encoder.encode_image(((pixel - mean) / std).bfloat16()).float(), dim=-1)

            result = {}
            for name, transform in profiles.items():
                def image(identity):
                    with Image.open(paths[identity]) as source:
                        return transform(source.convert("RGB")).unsqueeze(0).cuda()
                rows = []
                for index, row in enumerate(pairs):
                    clean, target = image(row["source"]), image(row["target"])
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    condition = encoder.encode_image(((target - mean) / std).bfloat16())
                    adv = (clean + decoder(condition).float().clamp(-16 / 255, 16 / 255)).clamp(0, 1)
                    torch.cuda.synchronize()
                    generation_seconds = time.monotonic() - start
                    # Score the same 8-bit image representation used by the main pipeline.
                    adv = (adv * 255).round() / 255
                    linf = (clean - adv).abs().max().item()
                    if not torch.isfinite(adv).all() or linf > 16 / 255 + 1e-7:
                        raise ValueError("Non-finite image or violated pixel bound")
                    scores = {}
                    for mode, pixels in (("clean", clean), ("adv", adv), ("true_target", target)):
                        similarity = (encode(pixels) @ text.T)[0]
                        order = similarity.argsort(descending=True)
                        scores[mode] = {"rank": int((order == index).nonzero()[0, 0]) + 1,
                                        "cosine": float(similarity[index])}
                    rows.append({**row, "scores": scores, "gen_seconds": generation_seconds, "linf": linf})
                result[name] = rows
                atomic(OUT / "results.json", result)
                print(name, {m: sum(r["scores"][m]["rank"] == 1 for r in rows)
                             for m in ("clean", "adv", "true_target")}, flush=True)
    atomic(OUT / "state.json", {"status": "COMPLETE", "pairs": len(pairs),
                                "scope": "same-encoder caption gallery; not cross-model validation"})


if __name__ == "__main__":
    main()
