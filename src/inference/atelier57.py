"""Classic 5.7. Validate opt-in clothing details and hand placement before drawing."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier56
from src.inference.atelier41 import VIEWS, identify
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.details import rgb
from src.inference.pilot56 import paint
from src.inference.stitch42 import Canvas


def parent(design):
    if design.get("version") != "5.7":
        return design
    d = design.copy()
    marks = d.pop("finishing", None)
    if not isinstance(marks, dict):
        raise ValueError("5.7 의상 보정 항목을 확인하세요.")
    for k, v in marks.items():
        if k in ("tufts", "topknot", "waves"):
            expected = {"tufts": "spikes", "topknot": "knot", "waves": "classic"}
            if (
                v is not True
                or d.get("fringe") != expected[k]
                or (k == "waves" and d.get("wear") != "specs")
                or (k == "tufts" and d.get("wear") != "band")
            ):
                raise ValueError("머리 모양과 마감이 서로 다릅니다.")
        elif k == "short_pair":
            if (
                not isinstance(v, list)
                or len(v) != 2
                or any(
                    d.get("handwear", {}).get(side) != {"kind": "wrist", "ink": ink}
                    for side, ink in zip(("left", "right"), v)
                )
            ):
                raise ValueError("양손의 짧은 장갑 설정이 다릅니다.")
        elif k in ("watch", "bracelet"):
            if (
                v not in ("left", "right")
                or d.get("handwear", {}).get(v, {}).get("kind") != "band"
                or (k == "watch" and not marks.get("lining"))
                or (k == "bracelet" and not marks.get("cap"))
            ):
                raise ValueError("손목 장식의 방향을 확인하세요.")
        elif k == "cap":
            if v is not True or d.get("bare") or d.get("arm_length") != "short":
                raise ValueError("캡 소매는 반팔에만 적용됩니다.")
        elif k in ("ribbon", "vest", "lining", "binding"):
            rgb(v)
            if (
                k == "ribbon"
                and (not marks.get("cap") or d.get("bow") != v)
                or k == "vest"
                and (not d.get("bare") or d.get("tie") != v)
                or k == "lining"
                and not d.get("rolled")
                or k == "binding"
                and (not d.get("bare") or d.get("tie") or d.get("bow") or d.get("sailor"))
            ):
                raise ValueError("보정 값이 의상 설정과 일치하지 않습니다.")
        else:
            raise ValueError("지원하지 않는 5.7 장식입니다.")
    return dict(d, version="5.6")


def base(design):
    return atelier56.base(parent(design))


def _paint(design):
    marks = design["finishing"]
    c = Canvas(paint(parent(design), marks), design)
    if marks.get("tufts"):
        c.put("hat", "4.352.45 45342453 32313243")
        c.put(
            "hat",
            "...2..1. .323443. .454234. 24353542 33435344 .453544. .321323. .2..3..2",
            "top",
            clear=True,
        )
        for side in ("left", "right"):
            c.put("hat", "45243524 34352453 22312132", side, flip=side == "right")
    if marks.get("topknot"):
        c.put("hat", "..453... ..2321.. ..0000.. ...11...", "back")
        c.put("hat", "..354... ..2432.. ..0110.. ...21...", "top", y=3, clear=True)
        for side in ("left", "right"):
            c.put("hat", "...452.. ..2331.. ..10002.", side, flip=side == "right")
    if marks.get("waves"):
        # Retain the spectacle frame, show the cheek below it.
        c.tile("hat")[6:] = 0
        c.put("head", "rbssssbr rssssssr", y=6)
        c.put("hat", "25334532 32453.42 24.2..13")
        for side in ("left", "right"):
            c.tile("hat", side)[5:] = 0
            c.put("hat", "...13222 ....112. .....1..", side, 5, side == "right")
            c.put("head", "rrrsr232 rsssr122 rssrrr11", side, 5, side == "right")
        c.tile("hat", "back")[6:] = 0
        c.put("hat", ".121321. ...1....", "back", 6)
    return Image.fromarray(c.pixels)


def check_skin(image, d):
    if d.get("version") != "5.7":
        return atelier56.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_paint(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "5.7":
        return atelier56.build(d)
    skin = _paint(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "5.7":
        return atelier56.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "5.7":
        return atelier56.export(folder, design, state, reference)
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
