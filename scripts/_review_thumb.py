"""Small review sheets used by the historical batch tools."""

from pathlib import Path

from PIL import Image


def make_review_thumb(path):
    source = Path(path)
    out = source.with_name(source.stem + "_review.png")
    with Image.open(source) as image:
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        image.save(out)
    return out
