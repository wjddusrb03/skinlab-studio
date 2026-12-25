"""Classic 6.3. Validate opt-in clothing details and hand placement before drawing."""

from functools import lru_cache
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier62
from src.inference.atelier41 import VIEWS, identify
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.pilot62 import paint
from src.inference.stitch42 import Canvas, _ramp
import re
from src.inference.blueprint import RIM


from src.inference.pilot60 import cropped


def parent(design):
    if design.get("version") != "6.3":
        return design
    d=dict(design,version="6.2")
    marks=d.pop("details63",None)
    if not isinstance(marks,dict):
        raise ValueError("6.3 마감 설정이 필요합니다.")
    atelier62.base(d)
    for k,v in marks.items():
        if k in ("turnback","ivory","knot"):
            ok = isinstance(v,str) and re.fullmatch(r"#[0-9A-Fa-f]{6}",v) and {
                "turnback": d["rolled"] and d["arm_length"]=="long",
                "ivory": d["glove"]=="wrist" and v==d["glove_ink"] and d["tie"],
                "knot": v==d["bow"] and (marks.get("crown") or marks.get("waves")),
            }[k]
        elif k=="dial":
            ok = v in ("left","right") and d["handwear"][v]["kind"]=="band" and marks.get("turnback")
        else:
            ok = v is True and {
                "fold": d["rolled"] and d["arm_length"]=="long",
                "cross": d["rolled"] and d["top"]=="shirt",
                "straps": marks.get("cross") and not d["tie"] and not d["bow"],
                "crop": d["wear"]=="none" and (d["tie"] or marks.get("cross")),
                "studs": d["top"]=="shirt" and d["rolled"],
                "offset": d["top"]=="shirt" and d["tie"],
                "crown": d["legs"]=="pleats" and d["bow"] and d["wear"]=="specs",
                "waves": d["legs"]=="pleats" and d["haircut"]=="waves" and not marks.get("crown"),
                "ankles": d["legs"]=="pleats" and not d["tights"],
                "curls": d["wear"]=="specs" and marks.get("turnback"),
            }.get(k)
        if not ok:
            raise ValueError("소매와 머리 마감이 설계와 다릅니다.")
    return d


def base(design):
    return atelier62.base(parent(design))


def _paint(design):
    d=parent(design)
    marks=design["details63"]
    tex=paint(d,marks)
    if not marks.get("turnback"):
        return tex
    c=Canvas(tex,d)
    if marks.get("curls"):
        cropped(c,True)
    c.ink.update(_ramp(marks["turnback"],"PQSTUV"))
    for side in ("left","right"):
        for face in RIM:
            flip=side=="right"
            c.put(side+"_arm","aahd ddad rrsr",face,3,flip)
            c.put(side+"_sleeve","-had STUS QQSQ",face,3,flip)
            if side==marks.get("dial"):
                c.put(side+"_sleeve","GGGG",face,9,flip)
        if side==marks.get("dial"):
            c.put(side+"_sleeve",".GG. GhVG .GG.",side,8)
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
    if d.get("version") != "6.3":
        return atelier62.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_expected(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "6.3":
        return atelier62.build(d)
    skin = _expected(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "6.3":
        return atelier62.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "6.3":
        return atelier62.export(folder, design, state, reference)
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
