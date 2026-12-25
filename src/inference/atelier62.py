"""Classic 6.2. Validate opt-in clothing details and hand placement before drawing."""

from functools import lru_cache
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier61
from src.inference.atelier41 import VIEWS, identify
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.pilot61 import paint
from src.inference.stitch42 import Canvas, _ramp
import re
from src.inference.blueprint import RIM


def parent(design):
    if design.get("version") != "6.2":
        return design
    d = dict(design, version="6.1")
    marks = d.pop("details62", None)
    if not isinstance(marks, dict):
        raise ValueError("6.2 마감 설정이 필요합니다.")
    atelier61.base(d)
    for k,v in marks.items():
        if k in ("temples","ribbon"):
            ok = (isinstance(v,str) and re.fullmatch(r"#[0-9A-Fa-f]{6}",v)
                  and (d["wear"]=="specs" if k=="temples" else v==d["bow"]))
        elif k in ("chest","watch"):
            ok = v in ("left","right") and (d["handwear"][v]["kind"]=="band" if k=="watch"
                                          else d["tie"] and d["top"]=="shirt")
        else:
            ok = v is True and {
                "length": d["arm_length"]=="long" and not d["rolled"],
                "fold": d["rolled"] and d["arm_length"]=="long",
                "shadow": d["glove"] is None,
                "paired_white": not d["rolled"] and all(h["kind"]=="wrist" for h in d["handwear"].values()),
                "calves": d["legs"]=="pleats" and not d["tights"],
                "layers": marks.get("calves") and d["details60"].get("locks")=="long",
                "straps": d["rolled"] and not d["tie"] and not d["bow"],
                "brass": d["pockets"] and d["top"]=="shirt",
            }.get(k)
        if not ok:
            raise ValueError("6.2 소매 또는 장식 상태를 확인하세요.")
    return d


def base(design):
    return atelier61.base(parent(design))


def _paint(design):
    d = parent(design)
    marks = design["details62"]
    tex = paint(d, marks)
    if marks.get("length") and not marks.get("paired_white"):
        c = Canvas(tex,d)
        for side in ("left","right"):
            for face in RIM:
                c.put(side+"_arm","daah ahad ddad",face,6,side=="right")
                c.put(side+"_sleeve","---- aahd hhaa",face,6,side=="right")
        tex = Image.fromarray(c.pixels)
    return tex


@lru_cache(maxsize=64)
def _rendered(key):
    # Keep only immutable pixels. Never return a shared editable PIL image.
    return _paint(json.loads(key)).convert("RGBA").tobytes()


def _expected(design):
    parent(design)
    key = json.dumps(design, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return Image.frombytes("RGBA", (64, 64), _rendered(key))


def check_skin(image, d):
    if d.get("version") != "6.2":
        return atelier61.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_expected(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "6.2":
        return atelier61.build(d)
    skin = _expected(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "6.2":
        return atelier61.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "6.2":
        return atelier61.export(folder, design, state, reference)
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
