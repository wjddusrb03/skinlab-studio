"""Classic 6.0. Validate opt-in clothing details and hand placement before drawing."""

from functools import lru_cache
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier59
from src.inference.atelier41 import VIEWS, identify
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.pilot59 import paint
from src.inference.stitch42 import Canvas, _ramp
import re
from src.inference.blueprint import RIM


def parent(design):
    if design.get("version") != "6.0":
        return design
    d = dict(design, version="5.9")
    marks = d.pop("details60", None)
    if not isinstance(marks, dict):
        raise ValueError("6.0 마감 설정이 필요합니다.")
    atelier59.base(d)
    for k, value in marks.items():
        if k in ("lining", "braces"):
            ok = (d["rolled"] and isinstance(value, str)
                  and re.fullmatch(r"#[0-9A-Fa-f]{6}", value))
        elif k in ("dial", "watch"):
            ok = (value in ("left", "right") and d["handwear"][value]["kind"] == "band")
        elif k == "locks":
            ok = (value in ("crop", "shoulders", "long") and d["wear"] == "specs"
                  and not d["beard"])
        else:
            ok = value is True and {
                "long": d["arm_length"] == "long" and not d["rolled"],
                "gloves": d["glove"] == "wrist",
                "shirt": d["tie"] and d["rolled"],
                "workshirt": d["rolled"] and d["pockets"] and d["glove"] == "wrist",
                "ribbon": d["bow"] and not d["compact"],
                "shoes": d["shoe"],
                "rim": d["wear"] == "specs" and not d["beard"],
                "short_hair": d["haircut"] == "waves" and d["wear"] == "none",
                "crown": d["updo"] == "bun",
                "knot": d["tie"] and d["top"] == "shirt" and marks.get("locks"),
                "ruby": marks.get("locks") and d["wear"] == "specs",
            }.get(k)
        if not ok:
            raise ValueError("6.0 장식과 의상 또는 얼굴이 일치하지 않습니다.")
    return d


def base(design):
    return atelier59.base(parent(design))


def _paint(design):
    d = parent(design)
    marks = design["details60"]
    c = Canvas(paint(d, marks), d)
    if marks.get("locks") == "long":
        # Broken edges leave some of the shirt visible between curls.
        c.put("hat", "34342343 45433454 33232323 22343432 34322343 23434232 32323423 21232212",
              "back", clear=True)
        c.put("jacket", "32322323 43433432 34232343 23134232 32321223 21.23.32 1.12..21 ...1..1.", "back")
        c.put("jacket", "3......3 23....32 3......3 12....21 2......2 1.......")
    if marks.get("ruby"):
        c.ink.update(_ramp("#A32939", "PQSTUV"))
        c.put("hat", ".SQ..QS. T..SS..T U......U", y=3)
        for side in ("left", "right"):
            c.put("hat", "TQQS....", side, 4, side == "right")
    if marks.get("rim") and marks.get("crown"):
        c.put("hat", "2YY--YY2 H--YY--H H------H", y=3)
    side = marks.get("dial")
    if side:
        # Narrow strap with a two-pixel face only on the outside of the wrist.
        c.ink.update(_ramp(d["handwear"][side]["ink"], "PQSTUV"))
        c.ink.update(Z=(211, 220, 224), K=(94, 108, 129))
        for face in RIM:
            c.put(side + "_arm", "rssr QSTQ rssr", face, 8)
            c.put(side + "_sleeve", "---- QSTQ ----", face, 8)
        c.put(side + "_sleeve", ".KZ. QZKQ", side, 8)
    return Image.fromarray(c.pixels)


@lru_cache(maxsize=64)
def _rendered(key):
    # Keep only immutable pixels. Never return a shared editable PIL image.
    return _paint(json.loads(key)).convert("RGBA").tobytes()


def _expected(design):
    parent(design)
    key = json.dumps(design, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return Image.frombytes("RGBA", (64, 64), _rendered(key))


def check_skin(image, d):
    if d.get("version") != "6.0":
        return atelier59.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_expected(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "6.0":
        return atelier59.build(d)
    skin = _expected(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "6.0":
        return atelier59.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "6.0":
        return atelier59.export(folder, design, state, reference)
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
