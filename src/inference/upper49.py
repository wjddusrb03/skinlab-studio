"""Estimate visible sleeve length and neckwear independently from lower body visibility."""

from PIL import Image
from src.inference.reference import subject
from src.inference.review import square

PROMPTS = {
    "open": (
        "a sleeveless outfit revealing bare shoulders and arms",
        "a short sleeve ending above a bare elbow",
        "a short sleeved shirt with exposed arms",
    ),
    "covered": (
        "a long sleeve to the wrist",
        "a long sleeved garment with cuffs",
        "a coat fully covering the arms",
    ),
    "hidden": (
        "a tightly cropped headshot with the arms out of view",
        "a face and shoulders only, the elbows are cut off",
        "a portrait where both arms are hidden",
    ),
    "bow": (
        "two loops of a bow at the neck",
        "a school uniform with a ribbon tied at the collar",
        "a small butterfly bow tie under the chin",
    ),
    "tie": (
        "a long pointed necktie down the chest",
        "a knotted business necktie on a collared shirt",
        "a narrow necktie hanging from the collar",
    ),
    "other": (
        "a plain shirt without neck accessories",
        "an open neckline without ties",
        "a scarf or wrap around the neck",
    ),
}


def windows(image, audit, ev):
    if not ev or audit["description"]["framing"] != "upper":
        return {}
    figure, _ = subject(image)
    w, h = figure.size
    if h < w * 0.86 or min(w, h) < 32:
        return {}
    cx, y = ev["origin"]
    width, length = ev["scale"]

    # Include both upper arms and the parts of a collar above the old torso box.
    def rectangle(radius, top, end):
        return [
            max(0, round(cx - width * radius)),
            max(0, round(y + length * top)),
            min(w, round(cx + width * radius)),
            min(h, round(y + length * end)),
        ]

    regions = {"shoulders": rectangle(1.15, -0.44, 1.04), "collar": rectangle(0.43, -0.32, 0.52)}
    return {k: r for k, r in regions.items() if min(r[2] - r[0], r[3] - r[1]) >= 16}


def observe(image, audit, ev, reviewer):
    boxes = windows(image, audit, ev)
    if len(boxes) != 2:
        return {}
    import torch

    im, mask = subject(image)
    im = im.convert("RGBA")
    im.putalpha(Image.fromarray(mask.astype("uint8") * 255))
    images = [square(im.crop(tuple(box))) for box in boxes.values()]
    captions = ["an anime illustration showing " + p for group in PROMPTS.values() for p in group]
    text = reviewer.tokenizer(
        captions, padding=True, truncation=True, max_length=77, return_tensors="pt"
    ).to("cuda")
    inputs = reviewer.pre(images=images, return_tensors="pt").to("cuda")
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
