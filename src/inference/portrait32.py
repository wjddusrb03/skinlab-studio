"""Independent face and non-frontal head edits for attributed human skins."""

from functools import lru_cache
from pathlib import Path
import re

import numpy as np
from PIL import Image
from src.data.skin_format import get_body_parts
from src.inference.details import block, rgb, shade
from src.inference.reference import visible
from src.inference.retouch import region_mask, validate_skin
from src.inference.wardrobe import fill

WEIGHTS = Path("checkpoints/head_v32/head.safetensors")
VIEWS = ("left", "back", "right", "top")


@lru_cache(maxsize=1)
def _load(path, mtime):
    from safetensors.torch import load_file
    from src.models.head_views import HeadViews, VIEWS as order

    if order != VIEWS:
        raise ValueError("Invalid panel order")
    net = HeadViews()
    net.load_state_dict(load_file(path, device="cpu"))
    return net.eval().requires_grad_(False)


def predict(front):
    import torch

    net = _load(str(WEIGHTS.resolve()), WEIGHTS.stat().st_mtime_ns)
    x = torch.from_numpy(np.array(front.convert("RGB"))).permute(2, 0, 1)[None].float() / 127.5 - 1
    with torch.inference_mode():
        return (net(x)[0].permute(0, 2, 3, 1).clamp(-1, 1).numpy() + 1) * 127.5


def fringe(style, beard):
    if "braid" in style:
        return (4, 2, 2, 1, 1, 2, 2, 4)
    if "bang" in style:
        return (5, 3, 4, 3, 4, 4, 3, 5)
    if "curl" in style:
        return (4, 2, 1, 2, 2, 3, 2, 4) if beard else (4, 3, 2, 3, 4, 2, 3, 5)
    if "wav" in style:
        return (4, 3, 3, 2, 1, 2, 3, 4)
    if "bob" in style:
        return (6, 4, 3, 3, 4, 3, 4, 6)
    return (4, 2, 1, 2, 3, 2, 2, 3)


def color(c, scale, glint=0):
    return tuple(np.clip(np.rint(np.array(c) * scale + glint), 0, 255).astype(int))


def face(a, p, info, c):
    skin, hair = c["face"], c["hair"]
    style = info["hair"].lower()
    text = (info.get("accessory", "") + " " + info.get("headwear", "")).lower()
    specs = bool(re.search("glasses|spectacles", text))
    text = re.sub(
        r"\b(?:no|without|not a)\s+(?:a\s+)?(?:beard|goatee|moustache|mustache)\b", "", text
    )
    beard = bool(re.search(r"\bbeard(?:ed)?\b", text))
    base = block(a, p, "head")
    layer = block(a, p, "hat")
    depths = fringe(style, beard)
    ink = shade(hair, 0.65 if max(hair) < 165 else 0.39)
    for x, d in enumerate(depths):
        for y in range(8):
            # Carry cheek lighting through the jaw. A one-pixel rim reads as a beard at 8x8.
            level = 1.025 if x in (2, 3, 4) else 0.97
            if y == d and y < 4:
                level *= 0.87
            fill(base, y, x, skin, level)
            if y < d:
                fill(base, y, x, hair, 0.72 if y == d - 1 else 0.9)
            if "hat" in c and y < 3:
                continue
            if specs and 4 <= y <= 6:
                continue
            if y < 4 or (x in (0, 7) and y < 6):
                layer[y, x] = 0
                if y < d and (y != d - 1 or x in (0, 7) or (x % 3 == 1 and y > 1)):
                    shine = y == 1 and x in (1, 2, 5)
                    k = 1.13 if shine else (0.83, 1.04, 0.94, 1.08)[(x + 2 * y) % 4]
                    fill(layer, y, x, color(hair, k, 13 if shine else 0))
    eyes = info.get("eyes", "").lower()
    iris = next(
        (
            v
            for k, v in {
                "blue": (56, 111, 155),
                "green": (54, 115, 84),
                "gray": (90, 100, 112),
                "black": (44, 34, 39),
                "purple": (118, 69, 154),
            }.items()
            if k in eyes
        ),
        (108, 57, 38),
    )
    lashes = "braid" in style or "bob" in style or "bang" in style
    for x, step in [(2, -1), (5, 1)]:
        # Two-pixel high iris with a dark lash. The raised rim stays on its own layer.
        fill(base, 4, x, iris, 0.45)
        fill(base, 5, x, iris, 1.07 if lashes else 0.82)
        fill(base, 5, x + step, (255, 244, 222))
        fill(base, 4, x + step, ink if lashes else (210, 197, 180))
        if not specs and depths[x] <= 3:
            fill(base, 3, x, ink if beard else shade(hair, 0.74))
            if beard:
                fill(base, 3, x + step, ink)
        blush = color(np.array(skin) * [1.02, 0.79, 0.84], 1)
        if not beard:
            fill(base, 6, x + step, blush)
    if beard:
        fill(base, 7, slice(None), hair, 0.71)
        for x in (0, 1, 6, 7):
            fill(base, 6, x, hair, 0.86)
        for x in (0, 7):
            fill(layer, slice(5, 8), x, hair, 0.78)
    if beard or re.search("moustache|mustache", text):
        fill(base, 6, slice(2, 6), hair, 0.94)
        fill(base, 6, slice(3, 5), hair, 0.57)
    elif "goatee" in text:
        fill(base, 7, slice(2, 6), skin, 0.42)
        fill(base, 6, slice(3, 5), skin, 0.68)
    else:
        fill(base, 6, slice(3, 5), color(np.array(skin) * [0.81, 0.53, 0.56], 1))
    if "earring" in text:
        for x in (0, 7):
            fill(layer, 6, x, (255, 199, 74))
    if specs and "blue" in text:
        for y in (4, 5, 6):
            for x in range(8):
                if layer[y, x, 3] and (y < 6 or x not in (0, 7)):
                    fill(layer, y, x, (32, 75, 133), 1.25 if y == 4 else 0.84)


def hidden(a, p, info, c, proposals):
    """Anchor network brightness to the observed palette. Leave accessories intact."""
    hair = np.array(c["hair"], dtype=float)
    style = info["hair"].lower()
    specs = bool(
        re.search(
            "glasses|spectacles", info.get("accessory", "") + " " + info.get("headwear", ""), re.I
        )
    )
    for view, pred in zip(VIEWS, proposals, strict=True):
        tile = block(a, p, "head", view)
        outer = block(a, p, "hat", view)
        if view == "top" and "hat" in c:
            continue
        side = view in ("left", "right")
        lum = pred @ np.array([0.25, 0.6, 0.15])
        center = np.median(lum)
        for y, x in np.ndindex((8, 8)):
            if "hat" in c and y <= 3:
                continue
            if side and specs and y == 5:
                continue
            # Keep exposed skin, including ear pixels and the neck line.
            if (
                side
                and y >= 4
                and np.linalg.norm(tile[y, x, :3].astype(float) - c["face"])
                < np.linalg.norm(tile[y, x, :3] - hair)
            ):
                continue
            if view == "back" and y == 7 and "short" in style:
                continue
            # A small number of steps keeps 8px hair readable under angled lighting.
            step = np.clip(np.rint((lum[y, x] - center) / 9), -2, 2)
            tuft = (x + (y // 2 if "curl" in style else 0)) % 4
            relief = 0.09 if tuft == 1 else -0.13 if tuft == 0 else 0
            if "braid" in style:
                relief = (0.13, -0.09, -0.21, 0.04)[(x + y % 2) % 4]
            level = (1.05 if view == "top" else 0.98 - 0.022 * y) + 0.10 * step + relief
            if y in (1, 2) and tuft in (1, 2):
                level += 0.1
            tint = np.clip(pred[y, x] - lum[y, x] - (hair - hair.mean()), -28, 28) * 0.17
            val = color(hair, level, tint + (max(0, level - 0.93) * 38))
            fill(tile, y, x, val, 0.87 if outer[y, x, 3] else 1)
            if outer[y, x, 3] and (
                not side or y != 6 or "earring" not in info.get("accessory", "").lower()
            ):
                fill(outer, y, x, val, 1.04)


def portrait_options(skin, arm, info, colors):
    """Return combined, front-only and hidden-only choices, in that order."""
    hair = info.get("hair", "")
    if (
        not WEIGHTS.is_file()
        or not visible(hair)
        or re.search("helmet|mask|bald|hood", hair + " " + info.get("headwear", ""), re.I)
    ):
        return []
    validate_skin(skin, arm)
    c = {k: rgb(colors[k]) for k in ("face", "hair", "hat") if k in colors}
    p = get_body_parts(arm)
    a = np.array(skin.convert("RGBA"))
    front = Image.alpha_composite(*(Image.fromarray(block(a, p, n)) for n in ("head", "hat")))
    just_face, just_hidden = a.copy(), a.copy()
    face(just_face, p, info, c)
    hidden(just_hidden, p, info, c, predict(front))
    both = just_hidden.copy()
    for n in ("head", "hat"):
        block(both, p, n)[:] = block(just_face, p, n)
    mask = region_mask("head", arm)
    result = []
    for item in (both, just_face, just_hidden):
        if not np.array_equal(item[~mask], a[~mask]):
            raise ValueError("Changed body")
        output = Image.fromarray(item)
        validate_skin(output, arm)
        result.append(output)
    return result
