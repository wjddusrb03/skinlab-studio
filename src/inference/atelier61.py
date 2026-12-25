"""Classic 6.1. Validate opt-in clothing details and hand placement before drawing."""

from functools import lru_cache
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier60
from src.inference.atelier41 import VIEWS, identify
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.pilot60 import paint
from src.inference.stitch42 import Canvas, _ramp
import re
from src.inference.blueprint import RIM


def parent(design):
    if design.get("version") != "6.1":
        return design
    d = dict(design, version="6.0")
    marks = d.pop("details61", None)
    if not isinstance(marks, dict):
        raise ValueError("6.1 마감 설정이 필요합니다.")
    atelier60.base(d)
    specs = d["wear"] == "specs" and not d["beard"]
    for k, v in marks.items():
        if k in ("turnback", "frame"):
            ok = (isinstance(v, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", v)
                  and (specs if k == "frame" else d["rolled"]))
        elif k in ("gold", "watch"):
            ok = v in ("left", "right") and d["handwear"][v]["kind"] == "band"
        else:
            ok = v is True and {
                "open_tips": all(h["kind"] == "wrist" for h in d["handwear"].values()),
                "tie": d["tie"] and marks.get("crop"),
                "placket": d["tie"] and d["top"] == "shirt",
                "crop": specs and d["haircut"] == "waves",
                "high": specs and d["updo"] == "bun",
                "chestnut": specs and d["bow"],
                "tails": d["bow"] and not d["compact"] and d["legs"] == "pleats",
                "braces": d["rolled"] and not d["tie"] and not d["bow"],
                "fabric": d["top"] == "shirt",
                "tousled": d["haircut"] == "bob" and d["wear"] == "none",
                "flaps": d["pockets"] and marks.get("crop"),
            }.get(k)
        if not ok:
            raise ValueError("6.1 장식과 의상 또는 얼굴이 일치하지 않습니다.")
    return d


def base(design):
    return atelier60.base(parent(design))


def _paint(design):
    d = parent(design)
    marks = design["details61"]
    c = Canvas(paint(d, marks), d)
    if marks.get("open_tips"):
        for side in ("left", "right"):
            for face in RIM:
                c.put(side + "_arm", "rssr", face, 11)
                c.tile(side + "_sleeve", face)[11] = 0
            c.put(side + "_arm", "rssr slls ssrs rssr", "bottom")
    if marks.get("frame"):
        c.ink.update(_ramp(marks["frame"], "PQSTUV"))
        # Bridge, temples and a one-pixel lower rim, keeping both irises exposed.
        c.put("head", "2rrssrr2 rwpsspwr swissiws srrssrrs rssssssr", y=3)
        c.put("hat", ".ST..TS. Q--SS--Q T------T .QQ..QQ.", y=3)
        for side in ("left", "right"):
            c.put("hat", "TSQQ....", side, 4, side == "right")
    if marks.get("flaps"):
        c.put("body", "ahaaaaha ddaaaadd aaaaaaaa", y=3)
        c.put("jacket", "hhh..hhh dcd..dcd .ad..da.", y=3)
    if marks.get("placket"):
        c.ink.update(_ramp(d["tie"], "PQSTUV"))
        c.put("jacket", ".lh..hl. ..hUTh.. ...QS... ...ST... ...TT... ...ST... ...TS... ...TT... ...QS... ....Q...")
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
    if d.get("version") != "6.1":
        return atelier60.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_expected(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "6.1":
        return atelier60.build(d)
    skin = _expected(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "6.1":
        return atelier60.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "6.1":
        return atelier60.export(folder, design, state, reference)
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
