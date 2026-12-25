"""Optional local jersey OCR using measured ink components and font silhouettes."""

from functools import lru_cache
import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .garment66 import dist, color
from .pose66 import skeleton
from .reference import prepare, subject
from .tailor66 import DIGITS


def norm(mask):
    patch = Image.fromarray(np.uint8(mask) * 255)
    return (
        np.asarray(patch.crop(patch.getbbox()).resize((18, 28), Image.Resampling.BILINEAR), float)
        / 255.0
    )


@lru_cache(maxsize=1)
def templates():
    refs = [[norm(np.array([list(row) for row in pat.split()]) == "1")] for pat in DIGITS]
    for fontfile in (
        "arialbd.ttf",
        "impact.ttf",
        "bahnschrift.ttf",
        "segoeuib.ttf",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(fontfile, 70)
        except OSError:
            continue
        for i in range(10):
            canvas = Image.new("L", (110, 110))
            ImageDraw.Draw(canvas).text((55, 55), str(i), font=font, fill=255, anchor="mm")
            refs[i].append(norm(np.asarray(canvas) > 128))
    return np.stack(refs)


def classify(mask):
    score = np.mean(abs(templates() - norm(mask)), axis=(2, 3)).min(1)
    best, runner = score.argsort()[:2]
    return str(best), float(score[best]), float(score[runner] - score[best])


def glyphs(mask):
    h, w = mask.shape
    space = set(zip(*np.nonzero(mask)))
    while space:
        start = space.pop()
        shape = [start]
        for y, x in shape:
            for v in range(y - 1, y + 2):
                for u in range(x - 1, x + 2):
                    if (v, u) in space:
                        shape.append((v, u))
                        space.remove((v, u))
        if len(shape) < 0.006 * h * w:
            continue
        top, left = np.min(shape, 0)
        height, width = np.ptp(shape, axis=0) + 1
        if not 0.22 * h <= height <= 0.94 * h or not 0.11 < width / height < 1.04:
            continue
        if left == 0 or left + width >= w or top + height == h:
            continue
        patch = np.zeros((height, width), bool)
        y, x = np.asarray(shape).T
        patch[y - top, x - left] = True
        if not 0.16 < patch.mean() < 0.90:
            continue
        yield int(left), int(top), int(width), int(height), patch


def read_patch(data):
    base = np.median(data, axis=(0, 1))
    diff = dist(data, base)
    mask = diff > max(85, np.percentile(diff, 94) * 0.59)
    if not 0.014 < mask.mean() < 0.48:
        return
    ink = np.median(data[mask], axis=0)
    if dist(ink, base) < 85:
        return
    mark = mask & (dist(data, ink) < 0.65 * dist(ink, base))
    shapes = sorted(glyphs(mark), key=lambda x: x[0])
    if len(shapes) not in (1, 2):
        return
    h, w = mask.shape
    left, t, _, a, _ = shapes[0]
    r, b, width, z, _ = shapes[-1]
    if (
        abs((left + r + width) / 2 - w / 2) > 0.23 * w
        or abs(t - b) > 0.13 * h
        or min(a, z) < 0.73 * max(a, z)
    ):
        return
    result = [classify(comp[-1]) for comp in shapes]
    number = "".join(x[0] for x in result)
    err = max(s[1] for s in result)
    margin = min(s[2] for s in result)
    return dict(number=number, ink=color(ink), error=round(err, 4), gap=round(margin, 4))


def read(image):
    art, _ = subject(prepare(image))
    pose = skeleton(art)
    if pose is None:
        return
    p, q = pose
    a, b = p[5:7].mean(0), p[11:13].mean(0)
    w = np.linalg.norm(p[5] - p[6])
    if w < 26 or min(q[5:7]) < 0.42 or b[1] - a[1] < w * 0.55:
        return
    y, x = np.indices((112, 112))
    ratio = 0.102 + 0.64 * y / 112
    u = np.rint(a[0] + (b[0] - a[0]) * ratio + (0.0066 * x - 0.37) * w).astype(int)
    v = np.rint(a[1] + (b[1] - a[1]) * ratio).astype(int)
    if u.min() < 0 or u.max() >= art.width or v.min() < 0 or v.max() >= art.height:
        return
    # Keep the native aspect of each glyph for the component filters.
    patch = np.asarray(art.convert("RGB"))[v, u]
    hh = int(np.clip(112 * 0.64 * (b[1] - a[1]) / (w * 0.74), 75, 224))
    return read_patch(
        np.asarray(Image.fromarray(patch).resize((112, hh), Image.Resampling.BILINEAR))
    )


def enhance(image, desc, marks):
    if desc.get("framing") != "full":
        return marks, None
    words = (desc.get("top", "") + " " + desc.get("bottom", "")).lower()
    if not re.search(
        r"jersey|sports|athletic|basketball|soccer|football|volleyball|uniform|shorts", words
    ):
        return marks, None
    vote = read(image)
    if not vote:
        return marks, None
    if vote["error"] > 0.24 or vote["gap"] < 0.025 or "stripes" in marks:
        return marks, dict(vote, status="uncertain")
    if "print" in marks:
        return marks, dict(
            vote, status="agree" if marks["print"]["number"] == vote["number"] else "conflict"
        )
    if "bib" in marks and "jersey" not in words:
        return marks, dict(vote, status="uncertain")
    clean = {k: v for k, v in marks.items() if k != "bib"}
    return dict(clean, print=dict(number=vote["number"], ink=vote["ink"])), dict(
        vote, status="added"
    )


def sports(image, desc, d, marks):
    """Read the contrast trim at the neck and the two knees independently."""
    from .details import rgb

    marks, decision = enhance(image, desc, marks)
    text = " ".join(desc.get(k, "") for k in ("top", "bottom", "accessory")).lower()
    if not (
        "print" in marks
        or re.search(r"jersey|athletic|soccer|basketball|volleyball|knee pad", text)
    ):
        return marks, decision
    marks = dict(marks)
    if "jersey" in text:
        marks.pop("bib", None)
    art, mask = subject(prepare(image))
    pose = skeleton(art)
    if pose is None:
        return marks, decision
    p, q = pose
    span = np.linalg.norm(p[5] - p[6])
    if min(q[5:7]) < 0.45 or span < 20:
        return marks, decision
    pixels = np.array(art.convert("RGB"), float)

    def rect(center, sx, sy):
        x, y = center
        patch = np.s_[
            max(0, round(y - sy * span)) : max(0, round(y + sy * span)),
            max(0, round(x - sx * span)) : max(0, round(x + sx * span)),
        ]
        return pixels[patch][mask[patch].astype(bool)]

    head = p[5:7].mean(0)
    collar = rect(head - [0, 0.04 * span], 0.34, 0.14)
    skin = rgb(marks.get("skin", d["skin"]))
    base = np.array(rgb(d["outer"]), float)

    # Reject shadows of the jersey itself in normalized chromaticity.
    def chromatic(c):
        return c / np.maximum(c.sum(axis=-1, keepdims=True), 10)

    if len(collar) > 50:
        good = (
            (dist(collar, skin) > 68)
            & (dist(collar, base) > 94)
            & (dist(chromatic(collar), chromatic(base)) > 0.12)
        )
        selected = collar[good & ((np.ptp(collar, axis=1) > 47) | (collar.min(axis=1) > 180))]
        if len(selected) > 0.018 * len(collar):
            trim = np.median(selected, axis=0)
            if (dist(selected, trim) < 52).mean() > 0.41:
                marks["trim"] = color(trim)
    if min(q[13:17]) > 0.44 and "shorts" in marks and "knee" in text:
        pads = dict(marks["shorts"]["pads"])
        for i, side in enumerate(("left", "right")):
            part = rect(p[13 + i], 0.064, 0.082)
            if len(part) < 15:
                continue
            ink = np.median(part, axis=0)
            if dist(ink, skin) > 93 and (dist(part, ink) < 54).mean() > 0.58:
                pads[side] = color(ink)
        marks["shorts"] = dict(pads=pads)
    return marks, decision
