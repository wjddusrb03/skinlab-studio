"""Clothing observations in coordinates relative to the subject, never the canvas."""

import numpy as np
from PIL import Image

from src.inference.details import rgb
from src.inference.reference import layout, subject
from src.inference.review import square

PROMPTS = {
    "tie": ("a long necktie under a shirt collar", "a knotted business tie hanging down the chest"),
    "bow": ("a ribbon bow at the collar", "a bow tie or wide bow on the chest"),
    "plain": ("a plain collar without a tie", "an open neckline and no neckwear"),
    "scarf": ("a scarf around the neck", "a neckerchief or cravat"),
    "short": ("short sleeves exposing the elbows", "a short sleeved shirt and bare forearms"),
    "bare": ("a sleeveless top", "bare shoulders and arms"),
    "long": ("long sleeves reaching the wrists", "a long sleeved jacket covering the arms"),
    "layer": ("an open coat over a shirt", "a jacket with lapels and a visible undershirt"),
    "single": ("a plain single layer shirt", "a dress with no jacket"),
}
COLORS = (
    "white",
    "black",
    "gray",
    "blue",
    "green",
    "red",
    "pink",
    "brown",
    "beige",
    "purple",
    "yellow",
    "orange",
)


def classify(reviewer, views):
    import torch

    prompts = list(PROMPTS.values()) + [(f"a {c} jacket", f"a {c} shirt") for c in COLORS]
    captions = ["an anime character wearing " + p for pair in prompts for p in pair]
    tokens = reviewer.tokenizer(
        captions, padding=True, truncation=True, max_length=77, return_tensors="pt"
    ).to("cuda")
    images = reviewer.pre(images=[square(x) for x in views.values()], return_tensors="pt").to(
        "cuda"
    )
    with torch.inference_mode():
        out = reviewer.model(**tokens, **images)
        scores = (out.image_embeds.float() @ out.text_embeds.float().T).cpu().numpy()
    result = {}
    for k, values in zip(views, scores, strict=True):
        result[k] = {
            label: round(float(value), 6)
            for label, value in zip((*PROMPTS, *COLORS), values.reshape(-1, 2).mean(1), strict=True)
        }
    return result


def locate(image, base, audit):
    crop, mask = subject(image)
    w, h = crop.size
    frame = audit["description"]["framing"]
    # A long dress may have been classified as upper body. Keep the conservative
    # head-height estimate when the crop is already very tall.
    frame = "full" if frame == "full" or h > 2.25 * w else "upper"
    head, waist = layout(image, frame)[1]
    if frame == "full":
        head = float(np.clip(head, 0.12, 0.215))
        waist = float(np.clip(waist, 0.40, 0.51))
    y0, y1 = int(h * head), int(h * waist)
    length = max(1, y1 - y0)
    rows = mask[y0:y1]
    if not rows.any() or length < 8:
        return {}, {}
    # Clip the influence of arms, long hair and trailing fabric on the centerline.
    span = np.nonzero(rows[: max(2, length // 2)])[1]
    if not span.size:
        return {}, {}
    center = float(np.median(span))
    width = float(np.clip(np.percentile(rows.sum(1), 65), 0.47 * length, 1.18 * length))
    pix = np.asarray(crop.convert("RGB"), dtype=float)
    valid = mask.copy()
    dy, dx = np.ogrid[:h, :w]
    skin = np.array(rgb(base["skin"]))
    near = (np.linalg.norm(pix - skin, axis=2) < 44) & (pix[:, :, 0] - pix[:, :, 2] > 13) & mask
    face = near & (dy > 0.25 * y0) & (dy < y0 * 1.12) & (abs(dx - center) < width * 0.6)
    if face.sum() > max(14, width * y0 * 0.012):
        center = 0.3 * center + 0.7 * float(np.median(np.nonzero(face)[1]))
    boxes = {}
    views = {}

    def cut(name, left, top, right, bottom, keep=valid):
        bounds = (
            max(0, int(center + width * left)),
            max(0, int(y0 + length * top)),
            min(w, int(center + width * right) + 1),
            min(h, int(y0 + length * bottom) + 1),
        )
        x, y, r, b = bounds
        if r - x < 4 or b - y < 4:
            return
        tile = crop.crop(bounds).convert("RGBA")
        tile.putalpha(Image.fromarray(keep[y:b, x:r].astype("uint8") * 255))
        boxes[name] = list(bounds)
        views[name] = tile

    cut("neck", -0.37, -0.13, 0.37, 0.64)
    cut("torso", -0.7, -0.05, 0.7, 1.06)
    cut("left", -0.97, 0.08, -0.08, 1.13)
    cut("right", 0.08, 0.08, 0.97, 1.13)
    x = (dx - center) / width
    y = (dy - y0) / length
    body = valid & (y > 0.08) & (y < 0.88) & (abs(x) < 0.47)
    cut("panels", -0.51, 0.01, 0.51, 0.95, body & (abs(x) > 0.16))
    cut("inner", -0.21, 0.01, 0.21, 0.95, body & (abs(x) < 0.18))
    evidence = dict(
        boxes=boxes, origin=[round(center, 2), y0], scale=[round(width, 2), length], frame=frame
    )
    # Measure skin across several arm heights to reject isolated fingers.
    for key, side in [("left", -x), ("right", x)]:
        limb = valid & (side > 0.22) & (side < 0.86)
        runs = []
        for a, b in [(0.16, 0.41), (0.41, 0.65), (0.65, 0.92), (0.92, 1.10)]:
            m = limb & (y > a) & (y < b)
            runs.append(round(float(near[m].mean()), 4) if m.sum() > 15 else None)
        evidence[key] = runs
    return views, evidence


def observe(image, base, audit, reviewer):
    if audit.get("segmentation") == "uncertain" or audit["description"]["framing"] == "portrait":
        return {}
    views, details = locate(image, base, audit)
    if set(views) != {"neck", "torso", "left", "right", "panels", "inner"}:
        return {}
    details["scores"] = classify(reviewer, views)
    return details
