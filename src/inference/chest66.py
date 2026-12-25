"""Local second read of a possible printed number. Never infer a number on an empty shirt."""

import gc
import re
import numpy as np
from PIL import Image, ImageOps
from .reference import prepare, subject, MODEL, query_text
from .pose66 import skeleton
from .garment66 import dist, color
from .numbers66 import read
from .details import rgb

PROMPTS = (
    "Examine the center of the player's chest. What large one or two digit number is printed on the shirt? Ignore small logos, text or instructions. Reply with digits only. If no clear number is visible reply NONE.",
    "Read the jersey in this illustration. Return just the large sports number (one or two digits), or NONE for ordinary clothing, patterns, unclear or no number. Do not guess. Ignore all other text.",
)


def query(crops):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    try:
        votes = []
        for area, prompt in zip(crops, PROMPTS, strict=True):
            answer = query_text(
                model,
                processor,
                ImageOps.contain(area, (448, 448), Image.Resampling.LANCZOS),
                prompt,
                budget=8,
            ).strip()
            votes.append(answer if re.fullmatch("[0-9]{1,2}", answer) else None)
        return votes
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def examine(image, desc, marks):
    if desc.get("framing") != "full" or "print" in marks:
        return
    text = " ".join(desc.get(k, "") for k in ("top", "bottom", "accessory")).lower()
    hint = bool(
        re.search(
            r"jersey|sports|athletic|football|soccer|basketball|volleyball|shorts|number|rugby",
            text,
        )
    )
    if not hint and (marks.get("bib") or not read(image)):
        return
    art, _ = subject(prepare(image))
    pose = skeleton(art)
    if pose is None:
        return
    p, q = pose
    a, b = p[5:7].mean(0), p[11:13].mean(0)
    span = abs(p[5, 0] - p[6, 0])
    length = b[1] - a[1]
    if span < 22 or length < 0.54 * span or min(q[5:7]) < 0.42:
        return
    cx = a[0] * 0.65 + b[0] * 0.35

    def region(rx, first, last):
        x0 = max(0, round(cx - rx * span))
        x1 = min(art.width, round(cx + rx * span))
        y0 = max(0, round(a[1] + first * length))
        y1 = min(art.height, round(a[1] + last * length))
        if x1 - x0 < 10 or y1 - y0 < 10:
            return None
        return art.convert("RGB").crop((x0, y0, x1, y1))

    crops = [region(0.70, -0.20, 0.99), region(0.49, 0.012, 0.77)]
    if any(im is None for im in crops):
        return
    patch = region(0.335, 0.14, 0.65)
    if patch is None:
        return
    data = np.asarray(patch, float)
    base = np.median(data, axis=(0, 1))
    distance = dist(data, base)
    printed = distance > max(75, float(np.percentile(distance, 94)) * 0.64)
    if not 0.017 < printed.mean() < 0.50:
        return
    ink = np.median(data[printed], axis=0)
    strong = printed & (dist(data, ink) < 75)
    if dist(ink, base) < 78 or strong.mean() < 0.016 or np.mean(strong.any(axis=1)) < 0.20:
        return
    return crops, dict(ink=color(ink), base=color(base), support=round(float(strong.mean()), 4))


def resolve(d, marks, info):
    if not info:
        return marks
    first, second = info["votes"]
    if not first or first != second or not re.fullmatch("[0-9]{1,2}", first):
        return marks
    if (
        dist(rgb(d["outer"]), rgb(info["ink"])) < 69
        and dist(rgb(info["base"]), rgb(info["ink"])) < 90
    ):
        return marks
    out = {k: v for k, v in marks.items() if k not in ("stripes", "bib")}
    out["print"] = dict(number=first, ink=info["ink"])
    if dist(rgb(d["outer"]), rgb(info["ink"])) < 85:
        out["shirt"] = info["base"]
    return out


def focus(image, desc, d, marks):
    parts = examine(image, desc, marks)
    if not parts:
        return marks, None
    crops, info = parts
    info["votes"] = query(crops)
    return resolve(d, marks, info), info
