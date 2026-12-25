"""Render a new original image with the post-review clothing study."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image
from scripts.batch41 import decode
from src.data.skin_glb import export_glb
from src.inference.atelier41 import VIEWS, identify
from src.inference.auto64 import read_design
from src.inference.consistency64 import review_flags, sleeve_review, describe
from src.inference.pilot64 import paint, refine
from src.inference.reference import prepare
from src.inference.review import Reviewer
from src.inference.studio import blender_job


def run(image, out):
    if out.exists():
        raise FileExistsError("새 결과 폴더를 지정하세요.")
    original = decode(image.stat().st_size, image.read_bytes)
    return generate(original, out, Reviewer())


def generate(original, out, reviewer):
    """Share the single-image pipeline between the command line and the GPU queue."""
    if out.exists():
        raise FileExistsError("새 결과 폴더를 지정하세요.")
    old, a = read_design(original, reviewer)
    new, features = refine(prepare(original), old, a, a["pose55"], a["local64"])
    skin = paint(new, features)
    out.mkdir(exist_ok=False, parents=True)
    skin.save(out / "skin.png")
    (out / "skin.glb").write_bytes(export_glb(skin, "classic"))
    blender_job(out / "skin.glb", out / "views", four_views=True)
    files = ["skin.png", "skin.glb", "review.json"]
    for v in VIEWS:
        with Image.open(out / "views" / (v + ".png")) as im:
            box = im.getchannel("A").getbbox()
            if im.size != (360, 480) or not box or box[3] - box[1] < 300:
                raise ValueError("Blender 렌더를 확인하세요.")
        files.append("views/" + v + ".png")
    record = dict(
        reader="6.4-pilot",
        reference=identify(original),
        prior=old,
        design=new,
        features=features,
        sleeve_review=sleeve_review(new, a, features),
        review_flags=review_flags(new, a, features),
        pixels=identify(skin),
        analysis=a,
    )
    (out / "review.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), "utf8")
    with ZipFile(out / "result.zip", "x", ZIP_DEFLATED) as z:
        for f in files:
            z.write(out / f, f)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    result = run(opts.image, opts.out)
    print(describe(result))
    print(result["features"])
    if result["review_flags"]:
        print("원화와 대조할 부분　" + ", ".join(result["review_flags"]))
