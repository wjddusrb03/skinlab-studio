"""Versioned Classic exports with independently editable sleeve length and bow color."""

import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier47
from src.inference.atelier41 import VIEWS, identify
from src.inference.blueprint import RIM
from src.inference.stitch42 import Canvas, _ramp
from src.inference.details import rgb
from src.inference.studio import blender_job
from src.inference.tailoring import check_skin as verify

EXTENSIONS = frozenset(("arm_length", "bow"))


def upgrade(d):
    if d.get("version") not in ("4.2", "4.7"):
        return d.copy()
    return dict(d, version="4.8", arm_length="short" if d["top"] == "tee" else "long", bow=None)


def short(d):
    return d["arm_length"] == "short" if d.get("version") == "4.8" else d["top"] == "tee"


def _source(d):
    if not EXTENSIONS.issubset(d) or d["arm_length"] not in ("short", "long"):
        raise ValueError(
            "소매 길이는 short 또는 long을 지정하고 리본 색은 #RRGGBB 또는 null로 적어 주세요."
        )
    if d["bow"] is not None:
        rgb(d["bow"])
        if d.get("tie") or d.get("high_collar") or d.get("scarf") != "none":
            raise ValueError("리본과 넥타이, 높은 옷깃, 스카프를 겹쳐 지정할 수 없습니다.")
    return atelier47.finish(
        dict({k: v for k, v in d.items() if k not in EXTENSIONS}, version="4.2")
    )


def check_skin(skin, d):
    # The original verifier uses tee as a proxy. Keep all its hand, chin,
    # palette and UV checks and set only that proxy for the arm audit.
    proxy = "tee" if short(d) else ("shirt" if d["top"] == "tee" else d["top"])
    return verify(skin, dict(d, top=proxy))


def _arms(c, d):
    if short(d) == (d["top"] == "tee"):
        return
    # Use only the distal part of the sleeve donor. Patch, shoulder and
    # the complete front and back of the shirt remain untouched.
    donor = dict(
        c.d,
        top="tee" if short(d) else "shirt",
        high_collar=False,
        double_buttons=False,
        scarf="none",
        tie=None,
        badge="none",
        badge_ink=None,
    )
    arm = Canvas(atelier47.build(donor), donor)
    for side in ("left", "right"):
        for part in (side + "_arm", side + "_sleeve"):
            for face in (*RIM, "bottom"):
                first = 0 if face == "bottom" else 3
                if (
                    part.endswith("_sleeve")
                    and d["badge"] == "sleeve_" + side
                    and face in (side, "front")
                ):
                    first = 4
                c.tile(part, face)[first:] = arm.tile(part, face)[first:]


def _bow(c, ink):
    # Collared shirt, two folded loops, a raised knot and staggered tails.
    c.ink.update(_ramp(ink, "PQSTUV"))
    c.put("body", "..qssq.. .zqzzqz. ..qSSq.. ..Q..Q..", y=0)
    c.put("jacket", "..z--z.. .U----U. .TQVTPS. .SPTQPS. .P-SU-P. ..T--S.. ..Q--T.. .S...Q..")


def build(d):
    if not isinstance(d, dict) or d.get("version") != "4.8":
        return atelier47.build(d)
    source = _source(d)
    canvas = Canvas(atelier47.build(source), source)
    _arms(canvas, d)
    if d["bow"] is not None:
        _bow(canvas, d["bow"])
    skin = Image.fromarray(canvas.pixels)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "4.8":
        return atelier47.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "4.8":
        return atelier47.export(folder, design, state, reference)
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
