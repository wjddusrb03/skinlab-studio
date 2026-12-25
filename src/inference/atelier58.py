"""Classic 5.8. Validate opt-in clothing details and hand placement before drawing."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier57
from src.inference.atelier41 import VIEWS, identify
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.details import rgb
from src.inference.pilot57 import paint
from src.inference.stitch42 import Canvas, _ramp
from src.inference.blueprint import RIM
import numpy as np


def parent(design):
    if design.get("version") != "5.8":
        return design
    d = dict(design, version="5.7")
    marks = d.pop("tailoring", None)
    if not isinstance(marks, dict):
        raise ValueError("5.8의 부위별 마감을 확인하세요.")
    atelier57.base(d)
    hands = d["handwear"]

    def require(ok):
        if not ok:
            raise ValueError("부위별 마감과 설계가 다릅니다.")

    for k, v in marks.items():
        if k in ("palms", "bands"):
            expected = "wrist" if k == "palms" else "band"
            require(
                isinstance(v, dict)
                and set(v) == {"left", "right"}
                and all(hands[t] == dict(kind=expected, ink=ink) for t, ink in v.items())
            )
        elif k in ("opera", "bangle"):
            require(
                v in ("left", "right") and hands[v]["kind"] == ("long" if k == "opera" else "band")
            )
        elif k in ("edging", "shoe", "welt"):
            rgb(v)
            if k == "welt":
                require(d["rolled"])
            elif k == "shoe":
                require(v == d["shoe"])
            else:
                require(v == d["bow"] and d["arm_length"] == "short" and not d["bare"])
        else:
            require(
                v is True
                and {
                    "gold": d["bare"] and bool(d["tie"]),
                    "flaps": d["pockets"] and d["rolled"],
                    "nape": bool(d["finishing"].get("waves")),
                    "wave_bob": d["haircut"] == "bob" and d["wear"] == "none",
                    "chignon": d["haircut"] == "bun" and d["fringe"] == "knot",
                    "calf": d["legs"] == "pleats" and not d["long_skirt"] and not d["tights"],
                    "curls": d["haircut"] == "coils" and d["wear"] == "none",
                    "side_stripe": d["legs"] != "pleats",
                }.get(k, False)
            )
    return d


def base(design):
    return atelier57.base(parent(design))


def _paint(design):
    d = parent(design)
    marks = design["tailoring"]
    c = Canvas(paint(d, marks), d)
    if marks.get("welt"):
        c.ink.update(_ramp(marks["welt"], "PQSTUV"))
        for side in ("left", "right"):
            for face in RIM:
                c.put(side + "_arm", "QSSQ QTTQ", face, 5)
                c.put(side + "_sleeve", "TUTS SQSS", face, 5, side == "right")
    if marks.get("curls") or marks.get("nape"):
        # A dark neutral base needs less blue in its shadow than a light strand.
        color = rgb(d["hair"])
        if max(color) < 90 and np.ptp(color) < 26:
            for face in (*RIM, "top"):
                tile = c.tile("hat", face)
                # Avoid recolouring the face or frame.
                t = tile if face == "top" else tile[:4]
                values = t[:, :, :3].astype(float)
                t[:, :, :3] = np.rint(0.40 * values + 0.60 * values.mean(2, keepdims=True))
        if marks.get("curls"):
            for side in ("left", "right"):
                tile = c.tile("hat", side)
                for x in range(8):
                    if tile[4, x, 3] and not tile[3, x, 3]:
                        tile[4, x] = 0
    if marks.get("chignon"):
        c.put("hat", "...54... ..4542.. ..1211..", "back")
        for side in ("left", "right"):
            c.put("hat", "...45... ..2432.. .121011.", side, flip=side == "right")
    return Image.fromarray(c.pixels)


def check_skin(image, d):
    if d.get("version") != "5.8":
        return atelier57.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_paint(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "5.8":
        return atelier57.build(d)
    skin = _paint(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "5.8":
        return atelier57.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "5.8":
        return atelier57.export(folder, design, state, reference)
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
