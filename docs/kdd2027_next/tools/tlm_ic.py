"""CrossVLAD TLM-IC caption-loss objective on the pinned Florence-2 surrogate."""
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from primary_ml_cka.baselines.protocol import digest

BUDGET = 16 / 255


def generate(row, florence, upstream, steps, device):
    del upstream
    with Image.open(row["clean"]) as image:
        image = image.convert("RGB")
        pixels = np.asarray(image).copy()
        prompt = florence.processor(text="<CAPTION>", images=image, return_tensors="pt")
    if pixels.shape != (224, 224, 3) or not row["target_caption"].strip():
        raise ValueError("TLM-IC requires canonical RGB and a frozen target caption")
    native_size = prompt.pop("pixel_values").shape[-2:]
    input_ids = prompt["input_ids"].to(device)
    labels = florence.tokenizer(row["target_caption"], return_tensors="pt")["input_ids"].to(device)
    clean = torch.from_numpy(pixels).to(device, torch.float32).permute(2, 0, 1)[None] / 255
    processor = florence.processor.image_processor
    mean = clean.new_tensor(processor.image_mean)[None, :, None, None]
    std = clean.new_tensor(processor.image_std)[None, :, None, None]
    seed = int(digest([42, row["image_id"], "tlm_ic"])[:8], 16)
    delta = torch.zeros_like(clean)
    best = (float("inf"), None)
    for step in range(steps + 1):
        delta.requires_grad_(True)
        resized = F.interpolate(clean + delta, size=native_size, mode="bicubic",
                                align_corners=False, antialias=True).clamp(0, 1)
        output = florence.model(input_ids=input_ids, labels=labels, use_cache=False,
                                pixel_values=((resized - mean) / std).to(torch.bfloat16))
        loss = output.loss.float()
        if not loss.isfinite():
            raise FloatingPointError("Non-finite Florence caption loss")
        if float(loss.detach()) < best[0]:
            best = (float(loss.detach()), delta.detach().clone())
        if step == steps:
            break
        gradient, = torch.autograd.grad(loss, delta)
        if not gradient.isfinite().all() or (step == 0 and not gradient.abs().max()):
            raise FloatingPointError("Invalid Florence caption gradient")
        with torch.no_grad():
            delta = (delta - gradient.sign() / 255).clamp(-BUDGET, BUDGET)
            delta = (clean + delta).clamp(0, 1) - clean
    image = ((clean + best[1])[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
    bound = int(np.abs(image.astype(np.int16) - pixels).max())
    if not 0 < bound <= 16:
        raise ValueError("TLM-IC generated an identical or out-of-budget image")
    return image, bound / 255, best[0], seed
