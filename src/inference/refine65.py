"""Optional second-pass matte for low confidence and disconnected scenery.
Operates only on alpha. Never fills gaps between limbs or attempts to redraw edges.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from src.inference.cutout65 import extract as first_pass, predict
from src.inference.atelier41 import identify


def connected(alpha):
    # Confirm a dominant component before erasing islands separated by a
    # visible gap. Multiple comparable subjects require a manual decision.
    small = alpha.copy()
    small.thumbnail((416, 416), Image.Resampling.BILINEAR)
    a = np.asarray(small)
    support = a > 100
    if support.sum() < 20:
        return alpha, False
    w, h = small.size
    joined = Image.fromarray(np.uint8(support) * 255).filter(ImageFilter.MaxFilter(3))
    # The median support pixel in each axis is often in a gap. Find the
    # nearest high-confidence interior point without relying on frame center.
    y, x = np.nonzero(support)
    cx, cy = np.median(x), np.median(y)
    seed = np.argmin(((x - cx) / w) ** 2 + ((y - cy) / h) ** 2 + (255.0 - a[y, x]) / 500.0)
    ImageDraw.floodfill(joined, (int(x[seed]), int(y[seed])), 127)
    main = np.asarray(joined) == 127
    if (main & support).sum() < 0.75 * support.sum():
        return alpha, True
    keep = Image.fromarray(main.astype("uint8") * 255).filter(ImageFilter.MaxFilter(3))
    region = keep.resize(alpha.size, Image.Resampling.NEAREST)
    return Image.fromarray(np.minimum(np.asarray(region), np.asarray(alpha))), False


def retry(art):
    # A second scale changes field of view while retaining the original aspect.
    rgb = Image.new("RGB", art.size, "white")
    rgb.paste(art, mask=art.getchannel("A"))
    rgb.thumbnail((1024, 1024))
    pad = round(max(rgb.size) / 4)
    expanded = ImageOps.expand(rgb, pad, fill="#808080")
    score = Image.fromarray(predict(expanded)).resize(expanded.size, Image.Resampling.BILINEAR)
    prob = np.asarray(score.crop((pad, pad, pad + rgb.width, pad + rgb.height)))
    support = prob >= 0.5
    if not 0.02 <= support.mean() <= 0.96 or (prob > 0.9).sum() < 0.65 * support.sum():
        return None
    matte = Image.fromarray(np.uint8(np.clip((prob - 0.13) / 0.74, 0, 1) * 255 + 0.5)).resize(
        art.size, Image.Resampling.BILINEAR
    )
    return Image.fromarray(np.minimum(np.asarray(matte), np.asarray(art.getchannel("A"))))


def refine(cut, meta):
    if meta["strategy"] in ("alpha", "off"):
        return cut, meta
    source = cut.getchannel("A")
    recovered = meta["strategy"] == "fallback"
    alpha = retry(cut) if recovered else source
    if alpha is None:
        return cut, meta
    before = np.asarray(alpha)
    clean, ambiguous = connected(alpha)
    kept = np.asarray(clean)
    fraction = float((kept >= 128).mean())
    if fraction < 0.02 or (ambiguous and recovered):
        return cut, meta
    out = cut.copy()
    out.putalpha(clean)
    warning = (
        "여러 영역이 감지돼 분리 결과를 확인해야 합니다." if ambiguous else meta.get("warning")
    )
    if recovered:
        warning = "첫 분리가 불확실해 다른 크기로 다시 분리했습니다. 윤곽을 확인하세요."
    return out, dict(
        meta,
        strategy="retry" if recovered else "clean",
        initial=meta["strategy"],
        output=identify(out),
        fraction=round(fraction, 6),
        removed=int((before > kept).sum()),
        warning=warning,
    )


def extract(image, mode="auto"):
    return refine(*first_pass(image, mode))
