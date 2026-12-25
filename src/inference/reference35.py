"""Reference-guided alternative for new artwork. Keep the 3.0 garment and 3.2 portrait."""

import re

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts
from src.inference.accessories import SKIRT
from src.inference.atelier import enhance
from src.inference.details import block
from src.inference.garment34 import spans
from src.inference.illustration36 import accent, swatches
from src.inference.portrait32 import portrait_options
from src.inference.reference import subject, visible
from src.inference.retouch import validate_skin
from src.inference.wardrobe import extract, fill, hint, sample, to_hex, variants


def distance(a, b):
    return np.linalg.norm(np.asarray(a, dtype=float) - b, axis=-1)


def quantile(pixels, q=0.5):
    return tuple(int(v) for v in np.quantile(pixels, q, axis=0))


def measurements(ref, info, colors):
    """Estimate swatches using relative positions on one isolated standing subject."""
    c = dict(colors)
    marks = {}
    if info.get("framing") != "full" or ref.info.get("segmentation") == "uncertain":
        return c, marks
    image, mask = subject(ref)
    h, w = mask.shape
    if h < 90 or w < 20 or h < 1.65 * w:
        return c, marks
    pixels = np.asarray(image.convert("RGB"))
    y = np.arange(h)[:, None] / h
    x = np.arange(w)[None, :] / w

    def take(lo, hi, center=0.5):
        return pixels[mask & (y >= lo) & (y < hi) & (np.abs(x - 0.5) < center)]

    # Do not let eyebrows and forehead dominate the hair or the crown of a hat.
    crown = take(0, 0.046)
    if len(crown) > 32 and visible(info["hair"]):
        observed = quantile(crown, 0.6)
        if "hat" in c and visible(info["headwear"]):
            if distance(observed, c["hat"]) > 43 and np.median(distance(crown, observed)) < 55:
                c["hat"] = observed
        elif not visible(info["headwear"]):
            pale = re.search("blond|silver|white|mint|green|pastel|pink", info["hair"], re.I)
            if (
                pale
                and distance(observed, c["hair"]) > 38
                and np.median(distance(crown, observed)) < 72
            ):
                c["hair"] = observed
    top = info["top"].lower()
    if "top" in c and "stripe" in c and re.search("knit|sweater|pullover|jumper", top):
        # Verify a short transverse band surrounded by the ground colour.
        ground, accent = c["top"], c["stripe"]
        shirt = take(0.22, 0.415, 0.29)
        if len(shirt) > 60:
            if (distance(shirt, accent) < 48).sum() > (distance(shirt, ground) < 48).sum() * 1.4:
                ground, accent = accent, ground
            field = mask & (np.abs(x - 0.5) < 0.32)

            def cover(col):
                return ((distance(pixels, col) < 55) & field).sum(1) / np.maximum(1, field.sum(1))

            inside = (y[:, 0] > 0.19) & (y[:, 0] < 0.43)
            runs = spans((cover(accent) > 0.46) & inside, max(3, int(0.015 * h)))
            if len(runs) == 1:
                start, end = runs[0]
                above = cover(ground)[max(0, start - int(0.05 * h)) : start]
                below = cover(ground)[end : end + int(0.05 * h)]
                if above.size and below.size and min(above.mean(), below.mean()) > 0.47:
                    c["top"], c["stripe"] = ground, accent
                    marks["band"] = [
                        int(np.clip(round(12 * (start / h - 0.16) / 0.31), 2, 7)),
                        int(np.clip(round(12 * (end - start) / (0.31 * h)), 1, 3)),
                    ]
    if (
        "bottom" in c
        and "top" in c
        and "coat" in top
        and visible(info["bottom"])
        and not re.search(SKIRT, info["bottom"], re.I)
    ):
        # An extended coat can cover most of the conventional trouser crop.
        lower = take(0.797, 0.87)
        if len(lower) > 50 and distance(c["bottom"], c["top"]) < 38:
            leg = sample(lower, c["bottom"], hint(info["bottom"]))
            contrast = distance(leg, c["top"])
            if contrast >= 19:
                p = pixels.astype(float)
                near = distance(p, c["top"]) + contrast * 0.12 < distance(p, leg)
                ratio = (near & mask).sum(1) / np.maximum(mask.sum(1), 1)
                hits = spans((ratio > 0.54) & (y[:, 0] > 0.49) & (y[:, 0] < 0.82), round(0.09 * h))
                if hits:
                    start, end = hits[0]
                    if start / h < 0.57 and 0.6 < end / h < 0.803:
                        c["bottom"] = leg
                        marks["coat_rows"] = int(np.clip(round((end / h - 0.48) / 0.43 * 9), 2, 7))
    if "bottom" in c and re.search(SKIRT, info["bottom"], re.I) and "stockings" in c:
        # A blanket sample at knee height can mistakenly colour the socks like the skirt.
        if distance(c["bottom"], c["stockings"]) < 33:
            lower = take(0.86, 0.913)
            calf = take(0.803, 0.85)
            if len(lower) > 24 and len(calf) > 24:
                socks = quantile(lower, 0.6)
                if distance(socks, c["bottom"]) > 60 and distance(quantile(calf), c["face"]) < 54:
                    c["stockings"] = socks
                    marks["calf"] = True
    return c, marks


def apply_marks(skin, arm, colors, marks):
    a = np.array(skin.convert("RGBA"))
    p = get_body_parts(arm)
    if "band" in marks:
        start, length = marks["band"]
        fields = [("body", "jacket"), ("left_arm", "left_sleeve"), ("right_arm", "right_sleeve")]
        for under, over in fields:
            for side in ("front", "back", "right", "left"):
                panel = block(a, p, under, side)
                shell = block(a, p, over, side)
                for y in sorted(set(range(4, 7)) | set(range(start, start + length))):
                    active = start <= y < start + length
                    color = colors["stripe" if active else "top"]
                    level = 0.91 if active and y == start + length - 1 else 1.0
                    fill(panel, y, slice(None), color, level)
                    if active:
                        existing = shell[y, :, 3] > 0
                        old = distance(shell[y, :, :3], colors["top"]) < 48
                        shell[y, existing & old] = panel[y, existing & old]
    for side in ("left", "right"):
        for plane in ("front", "back", "right", "left"):
            leg = block(a, p, side + "_leg", plane)
            shell = block(a, p, side + "_pants", plane)
            if "coat_rows" in marks:
                n = marks["coat_rows"]
                for y in range(n):
                    for x in range(4):
                        seam = x == (0 if side == "left" else 3) and plane == "front"
                        light = (0.74 if seam else (0.92, 1.06, 1.0, 0.88)[x]) * (
                            0.79 if y == n - 1 else 1.0
                        )
                        fill(shell, y, x, colors["top"], light)
            if "calf" in marks and not shell[7, :, 3].any():
                fill(leg, 7, slice(None), colors["face"])
                fill(leg, 8, slice(None), colors["stockings"])
    result = Image.fromarray(a)
    validate_skin(result, arm)
    return result


def reference_style(skin, arm, ref, info):
    """Build a separate candidate. The previous baseline and user selections stay untouched."""
    validate_skin(skin, arm)
    before = extract(ref, info)
    colors, marks = measurements(ref, info, before)
    colors = swatches(ref, info, colors)
    edits, profile = variants(skin, arm, ref, info, colors=colors)
    matched = edits.get("full", edits.get("coat", skin))
    result = enhance(matched, arm, ref, info, profile)
    if "coat" not in profile["regions"]:
        marks.pop("band", None)
    if "legs" not in profile["regions"]:
        marks.pop("coat_rows", None)
        marks.pop("calf", None)
    result = apply_marks(result, arm, colors, marks)
    heads = (
        portrait_options(result, arm, info, profile["colors"])
        if "head" in profile["regions"]
        else []
    )
    output, features = accent(heads[0] if heads else result, arm, colors, info, profile["regions"])
    return output, dict(
        features=features,
        portrait=bool(heads),
        marks=marks,
        regions=profile["regions"],
        colors={k: [to_hex(before[k]), to_hex(v)] for k, v in colors.items() if before[k] != v},
    )
