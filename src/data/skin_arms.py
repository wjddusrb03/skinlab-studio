"""Resample arm faces independently, including the transparent second layer."""

from PIL import Image

from src.data.skin_format import get_body_parts, uv_masks


def convert_arms(image, source, target):
    uv_masks(source)
    uv_masks(target)
    if image.size != (64, 64):
        raise ValueError("Expected a 64x64 atlas")
    atlas = image.convert("RGBA")
    if source == target:
        return atlas
    after = get_body_parts(target)
    out = Image.new("RGBA", (64, 64))
    for name, part in get_body_parts(source).items():
        for side, box in part.faces().items():
            left, top, right, bottom = after[name].faces()[side]
            tile = atlas.crop(box)
            size = (right - left, bottom - top)
            if tile.size != size:
                tile = tile.resize(size, Image.Resampling.NEAREST)
            out.paste(tile, (left, top))
    return out
