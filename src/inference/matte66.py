"""Foreground selection for a single full figure. All corrections are alpha-only."""

import numpy as np
from PIL import Image, ImageOps, ImageFilter
from .atelier41 import identify
from .cutout65 import predict
from .pose66 import skeleton
from .refine65 import extract as baseline, connected


def recovery(art):
    """Retry compact or JPEG sources in a larger context at half scale."""
    rgb = Image.new("RGB", art.size, "white")
    rgb.paste(art, mask=art.getchannel("A"))
    w, h = rgb.size
    pad = round(max(w, h) / 2)
    for variant in ("sharp", "contrast"):
        image = (
            rgb.filter(ImageFilter.UnsharpMask(1.4, 135, 2))
            if variant == "sharp"
            else ImageOps.autocontrast(rgb, cutoff=2)
        )
        field = ImageOps.expand(image, pad, fill="#808080")
        prob = Image.fromarray(predict(field)).resize(field.size, Image.Resampling.BILINEAR)

        p = np.asarray(prob.crop((pad, pad, w + pad, h + pad)))
        n = (p >= 0.5).sum()
        if (
            not 0.025 * p.size < n < 0.88 * p.size
            or (p > 0.75).sum() < n * 0.70
            or (p > 0.15).sum() > n * 1.37
        ):
            continue
        alpha = np.uint8(255 * np.clip((p - 0.18) / 0.64, 0, 1) + 0.5)
        kept, uncertain = connected(
            Image.fromarray(np.minimum(alpha, np.asarray(art.getchannel("A"))))
        )
        if uncertain or (np.asarray(kept) >= 128).sum() < 0.8 * n:
            continue
        cut = art.copy()
        cut.putalpha(kept)
        return cut, variant


def gaps(a, rgb, points):
    """Only reduce a continuous uncertain valley bracketed by two confident, similarly coloured legs."""
    h, w = a.shape
    y0 = max(0, round(points[11:13, 1].mean()))
    y1 = min(h, round(points[15:17, 1].min()))
    if y1 - y0 < 0.2 * h:
        return
    lines = []
    for side in range(2):
        p = points[11 + side : 17 : 2]
        if min(np.diff(p[:, 1])) <= 0:
            return
        lines.append(np.interp(np.arange(y0, y1), p[:, 1], p[:, 0]))
    left, right = np.sort(lines, axis=0)
    y = np.arange(y0, y1)[:, None]

    # Sparse local samples prevent dark outline pixels from driving the decision.
    def sample(x):
        dx = np.arange(-max(1, h // 180), max(1, h // 180) + 1)
        col = np.clip(np.rint(x).astype(int)[:, None] + dx, 0, w - 1)
        return np.median(rgb[y, col], axis=1), np.median(a[y, col], axis=1)

    lc, la = sample(left)
    rc, ra = sample(right)
    eligible = (
        (np.linalg.norm(lc - rc, axis=1) < 82)
        & (la > 190)
        & (ra > 190)
        & (right - left > 0.035 * h)
    )
    xs = np.arange(w)
    rel = (xs - left[:, None]) / np.maximum(1, (right - left)[:, None])
    zone = eligible[:, None] & (rel > 0.15) & (rel < 0.85)
    patch = a[y0:y1]
    region = rgb[y0:y1].astype(np.float32)
    delta = np.minimum(
        np.linalg.norm(region - lc[:, None], axis=2), np.linalg.norm(region - rc[:, None], axis=2)
    )
    seed = zone & (patch < 211) & (delta > 53)
    strong = seed & (patch < 186) & (patch > 42) & (rel > 0.24) & (rel < 0.76)
    if (strong.sum(axis=1) > 0.004 * h).sum() < 0.047 * h:
        return
    # For a true gap, require repeated evidence in the neighbouring rows.
    active = Image.fromarray(np.uint8(seed) * 255).filter(ImageFilter.BoxBlur(max(1, h // 220)))
    valley = zone & (np.asarray(active) > 51) & (patch < 220) & ((delta > 30) | (patch < 174))
    patch[valley] = np.maximum(0, patch[valley].astype(np.int16) - 210)


def reflection(a, rgb, p, q):
    """Find a horizontal sole boundary only if the matte extends well beyond both toes."""
    h, w = a.shape
    tips = p[[17, 18, 20, 21], 1]
    if min(q[17], q[20]) < 0.52 or np.ptp(tips) > 0.055 * h:
        return
    y = round(max(tips))
    end = np.flatnonzero((a >= 128).sum(1) > 0.012 * h)
    if not len(end) or end[-1] - y < 0.048 * h or end[-1] - y > 0.20 * h:
        return
    start = max(2, y - round(0.006 * h))
    stop = min(h - 4, y + round(0.033 * h))
    if stop <= start:
        return
    lum = rgb[start - 2 : stop + 4].mean(axis=2)
    visible = a[start - 2 : stop + 4] > 170
    count = visible.sum(1)
    mean = (lum * visible).sum(1) / np.maximum(count, 1)
    # Sole line darker than both the shoe above and its continuation below.
    j = np.argmin(mean[2:-4]) + 2
    if count[j] < 0.035 * h or mean[j] > 104 or min(mean[j - 2], mean[j + 4]) - mean[j] < 8:
        return
    edge = start + j
    if edge < y or edge >= h - 1:
        return
    a[edge] = a[edge] // 2
    a[edge + 1 :] = 0


def sharpen(cut):
    """Bound memory for large sources. Map the removal mask back at native resolution."""
    if cut.height < 256 or cut.width > cut.height * 1.5:
        return cut, {}
    sub = cut.copy()
    sub.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    bg = Image.new("RGB", sub.size, "white")
    bg.paste(sub, mask=sub.getchannel("A"))
    pose = skeleton(bg)
    if pose is None:
        return cut, {}
    p, q = pose
    h = sub.height
    if (
        min(q[[11, 12, 13, 14, 15, 16]]) < 0.45
        or (p[15:17, 1].mean() - p[11:13, 1].mean()) < 0.26 * h
    ):
        return cut, {}
    src = np.array(sub.getchannel("A"))
    rgb = np.asarray(sub.convert("RGB"))
    a = src.copy()
    gaps(a, rgb, p)
    gap = int((a != src).sum())
    reflection(a, rgb, p, q)
    total = int((a != src).sum())
    if not total or (a >= 128).sum() < 0.91 * (src >= 128).sum():
        return cut, {}
    delta = Image.fromarray(np.where(a < src, a, 255).astype("uint8")).resize(
        cut.size, Image.Resampling.BILINEAR
    )
    out = cut.copy()
    out.putalpha(Image.fromarray(np.minimum(np.asarray(delta), np.asarray(cut.getchannel("A")))))
    return out, dict(leg_gap=gap, sole=total - gap)


def improve(cut, meta):
    if meta["strategy"] in ("alpha", "off"):
        return cut, dict(meta, mode="detail")
    edits = {}
    small = max(cut.size) < 320
    if meta["strategy"] == "fallback" and max(cut.size) <= 512:
        result = recovery(cut)
        if result is not None:
            cut, edits["rescue"] = result
            meta = dict(
                meta,
                strategy="rescue",
                warning="낮은 해상도에서 다시 분리했습니다. 손발 윤곽을 확인하세요.",
            )
    if meta["strategy"] != "fallback":
        cut, actions = sharpen(cut)
        edits.update(actions)
    warning = meta.get("warning")
    if small and not warning:
        warning = "세로 320픽셀 이상의 전신 그림을 권장합니다."
    return cut, dict(
        meta,
        mode="detail",
        edits=edits,
        output=identify(cut),
        warning=warning,
        fraction=round(float((np.asarray(cut.getchannel("A")) >= 128).mean()), 6),
    )


def extract(image):
    return improve(*baseline(image))
