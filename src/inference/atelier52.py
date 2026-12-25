"""Editable Classic arm finishes. Unchanged designs retain their 4.x export path."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier48
from src.inference.atelier41 import VIEWS, identify
from src.inference.blueprint import RIM
from src.inference.stitch42 import Canvas, _ramp
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.details import rgb


def base(design):
    if design.get("version") != "5.2":
        return design
    d = design.copy()
    style = d.pop("cuff", None)
    ink = d.pop("glove_ink", None)
    if not {"cuff", "glove_ink"} <= design.keys() or style not in ("rolled", "gloves"):
        raise ValueError("팔 마감은 rolled 또는 gloves로 지정해 주세요.")
    if (style == "rolled" and (d.get("arm_length") != "long" or ink is not None)) or (
        style == "gloves" and (d.get("arm_length") != "short" or not isinstance(ink, str))
    ):
        raise ValueError("접은 소매는 long, 긴 장갑은 short 및 장갑 색이 필요합니다.")
    if ink is not None:
        rgb(ink)
    d["version"] = "4.8"
    return d


def _paint(design):
    d = base(design)
    c = Canvas(atelier48.build(d), d)
    rolled = design["cuff"] == "rolled"
    exposed = Canvas(atelier48.build(dict(d, arm_length="short")), d) if rolled else None
    c.ink.update(_ramp(d["sleeve"] if rolled else design["glove_ink"], "PQSTUV"))
    for side in ("left", "right"):
        arm, sleeve = side + "_arm", side + "_sleeve"
        for face in RIM:
            flip = side == "right"
            outer = face in ("front", side)
            if rolled:
                c.tile(arm, face)[7:] = exposed.tile(arm, face)[7:]
                c.tile(sleeve, face)[5:] = 0
                c.put(arm, "SSTQ QSSQ", face, 5, flip)
                c.put(sleeve, "UTTS QSSQ" if outer else "TSSQ QSSQ", face, 5, flip)
            else:
                # Leave the upper arm open above the glove welt.
                c.tile(arm, face)[1:5] = c.tile(arm, face)[5:6]
                c.tile(sleeve, face)[1:] = 0
                band = (
                    "TUTS QSSQ STTQ QTSQ STSQ QSSQ PQQP"
                    if outer
                    else "STTS QSSQ QSSQ QSTQ QSSQ QQSQ PQQP"
                )
                c.put(arm, band, face, 5, flip)
                c.put(sleeve, "STTS .Q.Q", face, 5, flip)
        if not rolled:
            c.put(arm, "PQQP QSSQ QSSQ PQQP", "bottom")
            c.tile(sleeve, "bottom")[:] = 0
    return Image.fromarray(c.pixels)


def check_skin(image, d):
    if d.get("version") != "5.2":
        return atelier48.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_paint(d)):
        raise ValueError("스킨과 소매 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "5.2":
        return atelier48.build(d)
    skin = _paint(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "5.2":
        return atelier48.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "5.2":
        return atelier48.export(folder, design, state, reference)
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
