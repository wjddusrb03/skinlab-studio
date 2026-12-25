"""Check eyewear with two nondestructive close-ups in prepared-image coordinates."""

from PIL import ImageOps, Image
import numpy as np
from src.inference.review import square

PROMPTS = {
    "frames": (
        "a character wearing glasses with thin frames and clear lenses",
        "round spectacles connected by a bridge over the nose",
        "rectangular eyeglass frames around both eyes",
    ),
    "eyes": (
        "large anime eyes with dark eyelashes and eyebrows",
        "a face with bare eyes and long bangs",
        "detailed eyes with black eyeliner and thin eyebrows",
    ),
    "covered": (
        "an opaque black blindfold covering the eyes",
        "a face with dark sunglasses",
        "a mask across the eyes",
    ),
}


def views(image, audit):
    eye = audit.get("regions", {}).get("eyes", {})
    if not eye.get("box") or not eye.get("similarities"):
        return {}
    x, y, r, b = eye["box"]
    w, h = r - x, b - y
    if min(w, h) < 18 or x < 0 or y < 0 or r > image.width or b > image.height:
        return {}
    # Face width stays bounded even with long hair or outstretched arms.
    center = (x + r) * 0.5
    chip = image.crop((x, y, r, b)).convert("RGB")
    a = np.asarray(chip, dtype=float)
    R, G, B = a.transpose(2, 0, 1)
    rows, cols = np.ogrid[:h, :w]
    near = (R >= G) & (G >= B - 10) & (R - B > 12) & (R - B < 95) & (R - G < 68) & (R > 68)
    mid = near & (rows > h * 0.28) & (rows < h * 0.83)
    if mid.sum() > max(20, h * h * 0.02):
        center = x + np.median(np.nonzero(mid)[1])

    def box(k, top, end):
        rad = min(w * 0.5, h * k)
        cx = max(x + rad, min(r - rad, center))
        return [round(cx - rad), round(y + h * top), round(cx + rad), round(y + h * end)]

    return {"head": box(0.49, 0.03, 0.98), "eyes": box(0.35, 0.24, 0.80)}


def tiles(image, boxes):
    # Prepared references include transparency. Preserve the same matte as the reviewer.
    return [
        square(ImageOps.contain(image.crop(tuple(box)), (360, 360), Image.Resampling.LANCZOS))
        for box in boxes.values()
    ]


def observe(image, audit, reviewer):
    boxes = views(image, audit)
    if not boxes:
        return {}
    import torch

    captions = [
        "a close-up anime illustration of " + p for group in PROMPTS.values() for p in group
    ]
    text = reviewer.tokenizer(
        captions, padding=True, truncation=True, max_length=77, return_tensors="pt"
    ).to("cuda")
    inputs = reviewer.pre(images=tiles(image, boxes), return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = reviewer.model(**text, **inputs)
        values = (out.image_embeds.float() @ out.text_embeds.float().T).cpu().numpy()
    scores = {
        k: {
            name: round(float(v), 6)
            for name, v in zip(PROMPTS, row.reshape(-1, 3).mean(1), strict=True)
        }
        for k, row in zip(boxes, values, strict=True)
    }
    return dict(boxes=boxes, scores=scores)
