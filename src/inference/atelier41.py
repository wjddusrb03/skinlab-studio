"""Preview, verify and export Classic designs from 4.0 through 4.2."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference.auto42 import read_design
from src.inference.studio import blender_job
from src.inference.tailoring import build, check_skin

VIEWS = ("front", "back", "left", "right")


def parse(text):
    try:
        d = json.loads(text)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("설계 JSON 한 개를 입력하세요. 색상은 #RRGGBB로 적어 주세요.") from exc
    if isinstance(d, dict) and "design" in d:
        d = d["design"]
    if not isinstance(d, dict):
        raise ValueError("예시 목록에서 설계 한 개를 선택해 붙여 넣으세요.")
    return d


def identify(image):
    if image is None:
        return None
    rgba = image.convert("RGBA")
    return hashlib.sha256(str(rgba.size).encode() + rgba.tobytes()).hexdigest()


def inspect_design(design, reference=None, evidence=None):
    skin = build(design)
    stats = check_skin(skin, design)
    state = dict(
        design=design,
        reference=identify(reference),
        pixels=identify(skin),
        stats=stats,
        analysis=evidence,
    )
    return render_montage(skin, scale=10, gap=16), state


def export(folder, design, state, reference=None):
    if not state or state["design"] != design or state["reference"] != identify(reference):
        raise ValueError("원화나 설계가 바뀌었습니다. 미리보기를 다시 만들어 주세요.")
    skin = build(design)
    check_skin(skin, design)
    if state["pixels"] != identify(skin):
        raise ValueError("미리보기와 픽셀이 다릅니다.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    skin.save(folder / "skin.png")
    (folder / "skin.glb").write_bytes(export_glb(skin, "classic"))
    blender_job(folder / "skin.glb", folder / "views", four_views=True)
    names = ["skin.png", "skin.glb", "design.json", "review.json"]
    for view in VIEWS:
        name = f"views/{view}.png"
        with Image.open(folder / name) as img:
            bbox = img.convert("RGBA").getchannel("A").getbbox()
            if img.size != (360, 480) or not bbox or bbox[3] - bbox[1] < 300:
                raise ValueError("Blender 렌더가 비어 있거나 잘렸습니다.")
        names.append(name)
    for name, data in (("design", design), ("review", state)):
        (folder / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8")
    with ZipFile(folder / "result.zip", "x", ZIP_DEFLATED) as bundle:
        for name in names:
            bundle.write(folder / name, name)
    return folder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path)
    src.add_argument("--design", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    reference = evidence = None
    if args.image:
        from src.inference.review import Reviewer

        with Image.open(args.image) as im:
            reference = im.copy()
        design, evidence = read_design(reference, Reviewer())
    else:
        design = parse(args.design.read_bytes())
    preview, state = inspect_design(design, reference, evidence)
    export(args.output, design, state, reference)
    preview.save(args.output / "preview.png")
    print(args.output / "skin.png")


if __name__ == "__main__":
    main()
