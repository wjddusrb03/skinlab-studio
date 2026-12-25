"""Optional pixel-art facial presets, trim and exact region transfer."""

import numpy as np
from PIL import Image, ImageColor

from src.data.skin_format import get_body_parts, uv_masks
from src.inference.retouch import combine, region_mask, validate_skin

STYLES = {
    "fringe": (
        "hHHhhhhH",
        "HHhhhHhh",
        "hhdhhdhh",
        "hdsddsdh",
        "heesseeh",
        "hwissiwh",
        "sbssssbs",
        "ssssssss",
    ),
    "parted": (
        "hHHhhhHH",
        "Hhhdhdhh",
        "hhdssdhd",
        "hdssssdh",
        "heesseeh",
        "hwissiwh",
        "sbssssbs",
        "ssssssss",
    ),
}


def shade(rgb, factor):
    return tuple(np.clip(np.rint(np.array(rgb) * factor), 0, 255).astype(int))


def rgb(value):
    if not isinstance(value, str) or len(value) != 7 or not value.startswith("#"):
        raise ValueError("색상은 #RRGGBB 형식이어야 합니다.")
    return ImageColor.getrgb(value)


def block(arr, parts, key, side="front"):
    x, y, u, v = parts[key].faces()[side]
    return arr[y:v, x:u]


def face_pixels(arr, parts, style, tone, eyes, hair):
    base = block(arr, parts, "head")
    outer = block(arr, parts, "hat")
    if hair is None:
        head = Image.alpha_composite(Image.fromarray(base), Image.fromarray(outer))
        hair = tuple(np.median(np.asarray(head)[:2, :, :3], axis=(0, 1)).astype(int))
    palette = {
        "s": tone,
        "d": shade(tone, 0.80),
        "b": tuple(np.rint(np.asarray(tone) * [1, 0.8, 0.82]).astype(int)),
        "h": hair,
        "H": shade(hair, 1.18),
        "e": shade(eyes, 0.42),
        "i": eyes,
        "w": (249, 248, 244),
    }
    outer[:] = 0
    for y, line in enumerate(STYLES[style]):
        for x, c in enumerate(line):
            base[y, x] = (*palette[c], 255)
            if c in ("h", "H"):
                # Mirror the hair onto a raised plane and keep its colour beneath.
                outer[y, x] = (*palette[c], 255)
                base[y, x, :3] = shade(hair, 0.82)


def trim(arr, parts):
    """Give collar, hem and cuffs thickness without replacing existing outer paint."""
    for part, shell in (
        ("body", "jacket"),
        ("left_arm", "left_sleeve"),
        ("right_arm", "right_sleeve"),
    ):
        for side in ("front", "back", "left", "right"):
            base = block(arr, parts, part, side)
            layer = block(arr, parts, shell, side)
            yy, xx = np.indices(base.shape[:2])
            if part == "body":
                highlight = (yy == 0) | (yy == 10)
                if side == "front":
                    highlight |= ((yy == 1) & ((xx == 2) | (xx == 5))) | (
                        (yy == 2) & ((xx == 3) | (xx == 4))
                    )
                shadow = yy == 11
            else:
                highlight = yy == 8
                shadow = yy == 9
            for selection, factor in ((highlight, 1.14), (shadow, 0.72)):
                use = selection & (layer[:, :, 3] == 0)
                layer[use, :3] = np.clip(np.rint(base[use, :3] * factor), 0, 255).astype(np.uint8)
                layer[use, 3] = 255


def detail_skin(
    image,
    arm,
    style="keep",
    tone="#F0BD99",
    eyes="#326BAF",
    hair=None,
    raised=False,
    donor=None,
    regions=(),
):
    validate_skin(image, arm)
    if style not in {"keep", *STYLES}:
        raise ValueError("알 수 없는 얼굴 스타일입니다.")
    if not regions and style == "keep" and not raised:
        raise ValueError("얼굴 스타일, 겉옷 또는 가져올 부위를 선택해 주세요.")
    if regions and donor is None:
        raise ValueError("부위를 가져올 64×64 PNG가 필요합니다.")
    if style != "keep" and {"head", "face"}.intersection(regions):
        raise ValueError("얼굴을 가져올 때는 얼굴 스타일을 ‘유지’로 선택해 주세요.")
    work = image.convert("RGBA")
    allowed = np.zeros((64, 64), dtype=bool)
    for region in regions:
        work = combine(work, donor, region, arm)
        allowed |= region_mask(region, arm)
    parts = get_body_parts(arm)
    arr = np.array(work)
    if style != "keep":
        face_pixels(arr, parts, style, rgb(tone), rgb(eyes), rgb(hair) if hair else None)
        allowed |= region_mask("face", arm)
    if raised:
        trim(arr, parts)
        allowed |= region_mask("coat", arm) & ~uv_masks(arm)[1]
    delta = (arr != np.asarray(image.convert("RGBA"))).any(axis=2)
    if (delta & ~allowed).any():
        raise ValueError("Protected pixels changed")
    result = Image.fromarray(arr)
    validate_skin(result, arm)
    return result, int(delta.sum())
