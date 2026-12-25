"""Independent Classic shoulders, wrist gloves and short bow ties."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier52
from src.inference.atelier41 import VIEWS, identify
from src.inference.blueprint import RIM
from src.inference.stitch42 import Canvas, _ramp
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.details import rgb


FIELDS = frozenset({"rolled", "bare", "compact", "glove", "glove_ink"})


def base(design):
    if design.get("version") != "5.3":
        return atelier52.base(design)
    if not FIELDS <= design.keys() or "cuff" in design:
        raise ValueError("5.3 설계의 소매와 목 장식 필드를 확인하세요.")
    d = design.copy()
    for key in ("rolled", "bare", "compact"):
        if type(d[key]) is not bool:
            raise ValueError("소매 접기·민소매·나비넥타이는 true 또는 false입니다.")
    length = d.get("arm_length")
    if d["rolled"] and length != "long" or d["bare"] and length != "short":
        raise ValueError("걷은 소매는 long, 민소매는 short입니다.")
    glove = d["glove"]
    if glove not in (None, "wrist", "long") or glove == "long" and length != "short":
        raise ValueError("장갑 길이를 확인하세요. 긴 장갑은 short에만 쓸 수 있습니다.")
    if (glove is None) != (d["glove_ink"] is None):
        raise ValueError("장갑을 착용할 때만 장갑 색을 지정하세요.")
    if glove:
        rgb(d["glove_ink"])
    if d["compact"] and not d.get("bow"):
        raise ValueError("나비넥타이의 bow 색이 필요합니다.")
    return dict({k: v for k, v in d.items() if k not in FIELDS}, version="4.8")


def _paint(design):
    source = base(design)
    # First validate the complete collar, including mutually exclusive items.
    if design["compact"]:
        atelier52.build(source)
        source = dict(source, bow=None)
    if design["rolled"] or design["glove"] == "long":
        source = dict(
            source,
            version="5.2",
            cuff="rolled" if design["rolled"] else "gloves",
            glove_ink=None if design["rolled"] else design["glove_ink"],
        )
    c = Canvas(atelier52.build(source), design)
    if design["compact"]:
        c.ink.update(_ramp(design["bow"], "PQSTUV"))
        c.put("body", "..qssq.. ..zqqz.. ..qzzq..")
        c.put("jacket", "..z--z.. .UT--TU. .TQVUQS. .SP--PQ.")
    if design["glove"] == "wrist":
        c.ink.update(_ramp(design["glove_ink"], "PQSTUV"))
    for side in ("left", "right"):
        arm, sleeve = side + "_arm", side + "_sleeve"
        if design["bare"]:
            c.put(arm, "rrrs rsss ssss sssr", "top")
            c.tile(sleeve, "top")[:] = 0
            for face in RIM:
                c.tile(sleeve, face)[:5] = 0
                c.put(
                    arm,
                    "rssr ssss rsss rsss rrss"
                    if face in (side, "front")
                    else "rrrs rrss rrss rrss rrrs",
                    face,
                    flip=side == "right",
                )
        if design["glove"] == "wrist":
            for face in RIM:
                c.tile(sleeve, face)[9:] = 0
                c.put(arm, "QSSQ STSQ PQQP", face, 9, side == "right")
                c.put(sleeve, "STTQ", face, 9, side == "right")
            c.put(arm, "PQQP QSSQ QSSQ PQQP", "bottom")
            c.tile(sleeve, "bottom")[:] = 0
    return Image.fromarray(c.pixels)


def check_skin(image, d):
    if d.get("version") != "5.3":
        return atelier52.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_paint(d)):
        raise ValueError("스킨과 목 장식 또는 소매 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "5.3":
        return atelier52.build(d)
    skin = _paint(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "5.3":
        return atelier52.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "5.3":
        return atelier52.export(folder, design, state, reference)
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
