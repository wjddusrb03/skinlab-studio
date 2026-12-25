"""Center-weighted foreground estimate for a single upright character."""

import numpy as np
from PIL import Image, ImageFilter, ImageDraw


def foreground(image):
    # Fit a plane to the outermost pixels. Reject textured borders rather than
    # forcing scenery through the clothing color sampler as a reliable mask.
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    cached = image.info.get("_subject_alpha")
    if isinstance(cached, Image.Image) and cached.size == image.size:
        return np.asarray(cached) > 0, "alpha"
    alpha = image.getchannel("A") if "A" in image.getbands() else None
    if alpha is not None and (np.asarray(alpha) < 32).mean() > 0.03:
        return np.asarray(alpha) > 24, "alpha"
    y, x = np.indices((h, w), dtype=np.float32)
    edge = (y == 0) | (y == h - 1) | (x == 0) | (x == w - 1)
    basis = np.stack([np.ones_like(y), y / h, x / w], axis=-1)
    matrix = basis[edge]
    pixels = rgb[edge]
    good = np.ones(len(pixels), bool)
    for _ in range(3):
        fit = np.linalg.lstsq(matrix[good], pixels[good], rcond=None)[0]
        dist = np.abs(matrix @ fit - pixels).max(axis=1)
        good = dist <= max(12, np.percentile(dist, 82))
    if (dist < 18).mean() < 0.82:
        return np.ones((h, w), bool), "uncertain"
    limit = np.clip(np.percentile(dist, 80) * 2 + 10, 14, 35)
    return np.abs(rgb - basis @ fit).max(axis=2) > limit, "border"


def silhouette(image):
    mask, method = foreground(image)
    h, w = mask.shape
    if method == "uncertain" or mask.mean() < 0.02 or mask.mean() > 0.96:
        return (0, 0, w, h), np.ones((h, w), bool), "uncertain"
    # Join tiny gaps. Label only components touching a central band. Keep
    # substantial detached elements such as boots, discard specks at the edges.
    joined = Image.fromarray(mask.astype("uint8") * 255).filter(ImageFilter.MaxFilter(3))
    scale = max(1, max(w, h) // 300)
    small = joined.resize((max(1, w // scale), max(1, h // scale)), Image.Resampling.NEAREST)
    sw, sh = small.size
    for fy in (0.43, 0.25, 0.62, 0.08, 0.81, 0.95):
        for fx in (0.5, 0.42, 0.58, 0.3, 0.7):
            p = int(fx * sw), int(fy * sh)
            if small.getpixel(p) == 255:
                ImageDraw.floodfill(small, p, 128)
    kept = np.asarray(small) == 128
    if kept.mean() > 0.5 * (np.asarray(small) > 0).mean():
        component = Image.fromarray(kept.astype("uint8") * 255).resize(
            (w, h), Image.Resampling.NEAREST
        )
        mask = mask & (np.asarray(component.filter(ImageFilter.MaxFilter(5))) > 0)
    ys, xs = np.nonzero(mask)
    if not len(xs) or np.ptp(xs) < 6 or np.ptp(ys) < 6:
        return (0, 0, w, h), np.ones((h, w), bool), "uncertain"
    return (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)), mask, method


def isolate(image):
    box, mask, method = silhouette(image)
    if method == "uncertain":
        return image.convert("RGB"), method
    # Fill enclosed highlights such as white shirts; discard connected background.
    canvas = Image.new("L", (image.width + 2, image.height + 2))
    canvas.paste(
        Image.fromarray(mask.astype("uint8") * 255).filter(ImageFilter.MaxFilter(3)), (1, 1)
    )
    # Downsample the flood fill for large references.
    size = canvas.size
    canvas.thumbnail((384, 384), Image.Resampling.NEAREST)
    ImageDraw.floodfill(canvas, (0, 0), 128)
    bg = canvas.resize(size, Image.Resampling.NEAREST).crop(
        (1, 1, image.width + 1, image.height + 1)
    )
    use = mask | (np.asarray(bg) != 128)
    if method == "alpha":
        use = mask
    result = Image.new("RGB", image.size, "white")
    result.paste(image.convert("RGB"), mask=Image.fromarray(use))
    result = result.crop(box)
    pad = max(2, round(0.035 * max(result.size)))
    out = Image.new("RGB", (result.width + pad * 2, result.height + pad * 2), "white")
    out.paste(result, (pad, pad))
    if method == "alpha":
        # Keep white garments visible to layout() after compositing onto white.
        cached = Image.new("L", out.size)
        cached.paste(Image.fromarray(mask.astype("uint8")).crop(box), (pad, pad))
        out.info["_subject_alpha"] = cached
    return out, method
