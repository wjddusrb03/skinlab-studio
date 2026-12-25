"""Classic 6.4. Validate opt-in garment layers and silhouettes before drawing."""

from functools import lru_cache
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier63
from src.inference.atelier41 import VIEWS, identify
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.pilot63 import paint, straps
from src.inference.stitch42 import Canvas
import re
from src.inference.blueprint import RIM


from src.inference.pilot60 import cropped


def parent(design):
    if design.get("version") != "6.4":
        return design
    d = dict(design, version="6.3")
    marks = d.pop("details64", None)
    if not isinstance(marks, dict) or not marks:
        raise ValueError("6.4 마감 설정이 필요합니다.")
    atelier63.base(d)
    detail = d["details63"]
    for k,v in marks.items():
        if k in ("lapels","webbing","lining","ivory","tone"):
            ok = isinstance(v,str) and re.fullmatch(r"#[0-9A-Fa-f]{6}",v) and {
                "lapels": d["inner"]==v and not (d["tie"] or d["bow"]),
                "webbing": detail.get("straps"),
                "lining": detail.get("turnback")==v,
                "ivory": d["glove_ink"]==v and d["glove"]=="wrist",
                "tone": v==d["hair"] and marks.get("trim"),
            }[k]
        elif k in ("watch","fold_shadow"):
            ok = v in ("left","right") and (detail.get("dial")==v if k=="watch"
                                              else not d["handwear"][v]["kind"])
        else:
            ok = v is True and {
                "curls": d["wear"]=="specs",
                "straps": detail.get("straps"),
                "crop": detail.get("crop"),
                "trim": d["wear"]=="none",
                "puff": d["arm_length"]=="short" and not (d["bare"] or d["rolled"]),
                "hem": d["legs"]=="pleats" and d["long_skirt"] and not d["tights"],
                "bun": d["haircut"]=="bun" or d["updo"],
            }.get(k)
        if not ok:
            raise ValueError(f"원래 설계와 맞지 않는 마감입니다 ({k}).")
    return d


def base(design):
    return atelier63.base(parent(design))


def _paint(design):
    d = parent(design)
    marks = design["details64"]
    tex = paint(d, marks)
    c = Canvas(tex,d)
    if marks.get("trim"):
        cropped(c,False)
        c.put("hat","32334323 25433442 31.21..2 2......2 1......1",clear=True)
        if marks.get("webbing"):
            straps(c,marks["webbing"])
    if marks.get("bun"):
        # The outer head layer suggests a raised coil without extending down the neck.
        c.put("hat","...232.. .234543. .325432. ..3212.. ...11...", "back", clear=True)
        c.put("hat","..2332.. .345432. .235543. .123432. ..1211..", "top", clear=True)
        for side in ("left","right"):
            c.put("hat","...23432 ....2132 ......11",side,flip=side=="right")
        c.tile("jacket","back")[:6]=0
    if marks.get("puff"):
        for side in ("left","right"):
            for face in RIM:
                c.put(side+"_arm","daha aahd adha dadd maad rrsr sssr ssss rsss sssr",
                      face,flip=side=="right")
                c.put(side+"_sleeve",".lh. h.ah .adh dmam .hh. ---- ---- ---- ---- ----",
                      face,flip=side=="right",clear=True)
    if marks.get("hem"):
        for side in ("left","right"):
            for face in RIM:
                flip=side=="right"
                c.put(side+"_leg","ufut tfvt tfut ufvt ufvt tfvu uftu tfut tfut rssr",face,flip=flip)
                c.put(side+"_pants","..t. ..t. ..v. ..t. ..t. ..v. ..t. ..v. fuff ----",
                      face,flip=flip,clear=True)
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
    if d.get("version") != "6.4":
        return atelier63.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_expected(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "6.4":
        return atelier63.build(d)
    skin = _expected(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "6.4":
        return atelier63.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "6.4":
        return atelier63.export(folder, design, state, reference)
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
