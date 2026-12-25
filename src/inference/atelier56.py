"""Classic schema for independently verifiable gloves, folds and waist details."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier55
from src.inference.atelier41 import VIEWS, identify

from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.details import rgb


from src.inference.pilot55 import paint
from src.inference.stitch42 import Canvas, _ramp


def parent(design):
    if design.get("version") != "5.6":
        return design
    d = design.copy()
    marks = d.pop("accents", None)
    if not isinstance(marks, dict):
        raise ValueError("5.6의 의상 세부 정보가 필요합니다.")
    sides = {"bracelet": "band", "strap": "band", "elbow_glove": "long"}
    for name, value in marks.items():
        if name == "belt":
            rgb(value)
        elif name in sides:
            if (
                value not in ("left", "right")
                or d.get("handwear", {}).get(value, {}).get("kind") != sides[name]
            ):
                raise ValueError("손목 장식과 착용 방향을 확인하세요.")
        elif (
            name
            not in (
                "piping",
                "shirt",
                "cuffs",
                "crossed",
                "hem",
                "boots",
                "collar",
                "lapel",
                "pouch",
                "laces",
            )
            or value is not True
        ):
            raise ValueError("지원하지 않는 의상 세부 정보입니다.")
    for key, top in (("collar", "shirt"), ("lapel", "jacket"), ("pouch", "hoodie")):
        if marks.get(key) and (d.get("top") != top or (key != "pouch" and not d.get("tie"))):
            raise ValueError("옷깃 또는 주머니와 상의 조합을 확인하세요.")
    if marks.get("laces") and d.get("footwear") != "boots":
        raise ValueError("끈 장식은 부츠에만 지정하세요.")
    if marks.get("shirt") and (d.get("top") != "shirt" or not d.get("rolled")):
        raise ValueError("소매를 걷은 셔츠에만 앞섶을 지정할 수 있습니다.")
    if marks.get("piping") and (
        d.get("bare")
        or d.get("arm_length") != "short"
        or d.get("bow")
        or d.get("tie")
        or d.get("sailor")
    ):
        raise ValueError("흰 테두리는 목 장식이 없는 반팔에만 사용할 수 있습니다.")
    if marks.get("shirt") and marks.get("piping"):
        raise ValueError("앞섶 설정 중복")
    return dict(d, version="5.5")


def base(design):
    return atelier55.base(parent(design))


def _paint(design):
    d = parent(design)
    marks = design["accents"]
    c = Canvas(paint(d, marks), d)
    if marks.get("laces"):
        c.ink.update(_ramp(d["shoe"], "PQSTUV"))
        for side in ("left", "right"):
            leg = side + "_pants"
            c.put(leg, "QjVQ SVjS QjVQ QSSQ", y=8, flip=side == "right")
            c.put(leg, "QTSQ SSSQ SSSQ PQQP", side, 8, flip=side == "right")
    if marks.get("lapel"):
        c.ink.update(_ramp(d["tie"], "PQSTUV"))
        c.put("body", "dmqssqmd dhzTTzhd dmzSSzmd adqQTqda adaQSada")
        c.put(
            "jacket",
            ".hq..qh. .mz..zm. .lz..zl. ..q..q.. ..h..h.. ...mn... ...n.... ....m...",
            clear=False,
        )
    if marks.get("collar"):
        c.ink.update(_ramp(d["tie"], "PQSTUV"))
        c.put("body", "adassada dahTThad daaQSaaa")
        c.put("jacket", ".ha..ah. .lh..hl. .dm..md. ..d..d..")
    if marks.get("pouch"):
        c.tile("jacket")[6:11] = 0
        c.put("jacket", "..lhhh.. .mhhaam. nhaaahhn dhaaahah .mddddm.", y=6)
    return Image.fromarray(c.pixels)


def check_skin(image, d):
    if d.get("version") != "5.6":
        return atelier55.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_paint(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "5.6":
        return atelier55.build(d)
    skin = _paint(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "5.6":
        return atelier55.inspect_design(design, reference, evidence)
    skin = build(design)
    state = dict(
        design=design,
        reference=identify(reference),
        pixels=identify(skin),
        stats=check_skin(skin, design),
        analysis=evidence,
    )
    return render_montage(skin, scale=10, gap=16), state


def export(folder, design, state, reference=None):
    if not isinstance(design, dict) or design.get("version") != "5.6":
        return atelier55.export(folder, design, state, reference)
    if not state or state["design"] != design or identify(reference) != state["reference"]:
        raise ValueError("원화 또는 설계가 바뀌었습니다. 다시 미리보기를 실행하세요.")
    skin = build(design)
    if identify(skin) != state["pixels"]:
        raise ValueError("미리보기와 저장할 스킨의 픽셀이 다릅니다.")
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    skin.save(folder / "skin.png")
    (folder / "skin.glb").write_bytes(export_glb(skin, "classic"))
    blender_job(folder / "skin.glb", folder / "views", four_views=True)
    for v in VIEWS:
        with Image.open(folder / "views" / (v + ".png")) as im:
            box = im.getchannel("A").getbbox()
            if im.size != (360, 480) or not box or box[3] - box[1] < 300:
                raise ValueError("Blender 렌더를 확인해 주세요.")
    for name, data in (("design", design), ("review", state)):
        (folder / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), "utf8"
        )
    with ZipFile(folder / "result.zip", "x", ZIP_DEFLATED) as archive:
        for name in (
            "skin.png",
            "skin.glb",
            "design.json",
            "review.json",
            *[f"views/{v}.png" for v in VIEWS],
        ):
            archive.write(folder / name, name)
    return folder
