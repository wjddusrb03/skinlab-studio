"""Optional Classic finishing pass. Older design files keep their exact UV maps."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier41
from src.inference.atelier41 import identify, VIEWS
from src.inference.blueprint import RIM
from src.inference.stitch42 import Canvas
from src.inference.studio import blender_job
from src.inference.tailoring import build as legacy, check_skin


def gathered(d):
    return d.get("fringe") == "knot" and not d.get("beard") and d.get("wear") in ("none", "specs")


def finish(d):
    if d.get("version") == "4.2" and (d.get("long_skirt") or gathered(d)):
        return dict(d, version="4.7")
    return d.copy()


def _maxi(c):
    # A shallow, stepped hem leaves the laces visible. Keep a continuous
    # central panel across both legs even at the mirrored UV boundary.
    for limb in ("left", "right"):
        for face in RIM:
            flip = (limb == "left") != (face == "back")
            side = face in ("left", "right")
            base = "utuf utuf utuf utuf utuf vtuf vtuf vtuf utfu BCCB"
            outer = (
                "utuf utuf utuf utuf vt.. vt.. vt.. vt.. uuuf"
                if side
                else "utuu utuu utuu utuu vt.u vt.u vt.u vt.u utfu"
            )
            c.put(limb + "_leg", base, face, flip=flip)
            c.put(limb + "_pants", outer, face, flip=flip, clear=True)
            if c.d["footwear"] == "boots":
                c.ink["L"] = tuple(min(255, v + 89) for v in c.ink["D"])
                shoe = "fLBC CBLB DBCC" if face == "front" else "BCBf CBDD AAAA"
            else:
                shoe = "fCBB CDDC BBCC"
            c.put(limb + "_pants", shoe, face, 9, flip)


def _topknot(c):
    # A Classic hat has half a pixel of clearance. Give the tie a dark root
    # and let the crown show through on the two sides of the tuft.
    c.put("hat", "...55... 23.21.32 34200243 32..21.3 1...1..2 1......1", "front", clear=True)
    c.put(
        "hat", "...55... ..3542.. 23100123 43323324 23233223 32122212 .1..1.1.", "back", clear=True
    )
    c.put(
        "hat",
        "...43... ...55... ..3542.. ..3431.. ...31... ...10... ...31... ...54...",
        "top",
        clear=True,
    )
    for face in ("left", "right"):
        c.put(
            "hat",
            "...55... 23421331 24300332 32.22123 2..21232 1....12. ......1.",
            face,
            flip=face == "right",
            clear=True,
        )


def build(d):
    if not isinstance(d, dict) or d.get("version") != "4.7":
        return legacy(d)
    source = dict(d, version="4.2")
    c = Canvas(legacy(source), source)
    if d["long_skirt"]:
        _maxi(c)
    if gathered(d):
        _topknot(c)
    skin = Image.fromarray(c.pixels)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "4.7":
        return atelier41.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "4.7":
        return atelier41.export(folder, design, state, reference)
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
