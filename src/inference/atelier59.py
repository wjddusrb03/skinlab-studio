"""Classic 5.9. Validate opt-in clothing details and hand placement before drawing."""

from functools import lru_cache
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier58
from src.inference.atelier41 import VIEWS, identify
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.pilot58 import paint
from src.inference.stitch42 import Canvas, _ramp
import numpy as np


def parent(design):
    if design.get("version") != "5.9":
        return design
    d = dict(design, version="5.8")
    marks = d.pop("couture", None)
    if not isinstance(marks, dict):
        raise ValueError("5.9 마감 설정이 필요합니다.")
    atelier58.base(d)
    trim = d["tailoring"]
    ends = d["finishing"]
    for k, value in marks.items():
        if k == "school":
            ok = (
                d["tie"]
                and d["top"] == "shirt"
                and (
                    value == "plain"
                    or (value == "edged" and d["arm_length"] == "short" and not d["bare"])
                )
            )
        elif k == "spectacles":
            ok = (
                value in ("wine", "graphite")
                and d["wear"] == "specs"
                and not d["beard"]
                and d["fringe"] == "classic"
            )
        elif k in ("strap", "ribbon", "seam", "fold", "light_gloves", "bands", "fingers"):
            ok = (
                bool(value)
                and value
                == {
                    "strap": ends.get("watch"),
                    "ribbon": ends.get("ribbon"),
                    "seam": ends.get("binding"),
                    "fold": trim.get("welt") or ends.get("lining"),
                    "bands": trim.get("bands"),
                    "light_gloves": trim.get("palms"),
                    "fingers": trim.get("palms"),
                }[k]
            )
        else:
            ok = value is True and {
                "pocket": d["rolled"] and d["pockets"] and d["top"] == "shirt",
                "suspenders": d["rolled"] and d["top"] == "shirt",
                "crop": marks.get("suspenders") and d["wear"] == "specs",
                "calf": trim.get("calf"),
                "bun": trim.get("chignon"),
                "waves": d["haircut"] == "waves" and d["wear"] == "none",
            }.get(k)
        if not ok:
            raise ValueError("5.9 장식과 의상 또는 얼굴이 일치하지 않습니다.")
    return d


def base(design):
    return atelier58.base(parent(design))


def _paint(design):
    d = parent(design)
    marks = design["couture"]
    c = Canvas(paint(d, marks), d)
    if marks.get("school"):
        c.ink.update(_ramp(d["tie"], "PQSTUV"))
        c.put(
            "jacket",
            "z......z qz....zq .ST..TS. ..QTTQ.. ...QS... ...ST... ...TS... ...TS... ...SQ... ...P....",
        )
        if marks["school"] == "edged":
            for side in ("left", "right"):
                for face in ("left", "right", "back", "front"):
                    for part in ("arm", "sleeve"):
                        c.put(side + "_" + part, "qzzq", face, 2)
    if marks.get("spectacles"):
        # Render the lens opening on the outer layer so iris and whites
        # survive the half-pixel offset in a three-quarter view.
        c.ink.update(_ramp("#982E40" if marks["spectacles"] == "wine" else "#403848", "PQSTUV"))
        c.ink["Z"] = tuple(
            np.rint(0.47 * np.array(c.ink["T"]) + 0.53 * np.array(c.ink["s"])).astype(int)
        )
        c.put("head", "23324323 34232432 211r21r2 1rrssrr1 rwpsspwr swissiws sbrssrbs rssssssr")
        c.put("hat", "34534354 53245423 32..2..2 1QP..PQ1 T..QQ..T Z......Z .ZZ..ZZ.", clear=True)
        for side in ("left", "right"):
            c.put("hat", "TQQS.... -.......", side, y=4, flip=side == "right")
    if marks.get("bun"):
        c.put("hat", "..4543.. .342123. 23.10.42 3..2...3 2......2 2......1 1.......", clear=True)
        c.put(
            "hat",
            "..4553.. .353243. .231312. ..1011.. 12....21 23312322 .122231. ..1111..",
            "back",
            clear=True,
        )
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
    if d.get("version") != "5.9":
        return atelier58.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_expected(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "5.9":
        return atelier58.build(d)
    skin = _expected(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "5.9":
        return atelier58.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "5.9":
        return atelier58.export(folder, design, state, reference)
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
