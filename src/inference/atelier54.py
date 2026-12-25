"""Classic layered hair and folded sailor neckerchief with validated arm finishes."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier53
from src.inference.atelier41 import VIEWS, identify
from src.inference.stitch42 import Canvas, _ramp
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.details import rgb


def parent(design):
    if design.get("version") != "5.4":
        return design
    if not {"updo", "sailor"} <= design.keys():
        raise ValueError("5.4 머리와 스카프 필드가 필요합니다.")
    d = design.copy()
    cut = d.pop("updo")
    neck = d.pop("sailor")
    if (
        cut not in (None, "pony", "bun")
        or cut
        and (d.get("fringe") != "knot" or d.get("haircut") != "bun")
    ):
        raise ValueError("묶은 머리는 bun과 knot에만 쓸 수 있습니다.")
    if neck is not None:
        rgb(neck)
        if d.get("tie") or d.get("bow") or d.get("high_collar") or d.get("scarf") != "none":
            raise ValueError("세일러 스카프와 다른 목 장식을 겹칠 수 없습니다.")
    return dict(d, version="5.3")


def base(design):
    return atelier53.base(parent(design))


def _paint(design):
    c = Canvas(atelier53.build(parent(design)), design)
    if design["updo"]:
        c.put("hat", "..2332.. .234543. .243343. ..2101.. ...11...", "top", 3)
        if design["updo"] == "pony":
            c.put(
                "hat",
                "..2332.. .234543. .134431. ..1001.. ..3443.. ..3432.. ..2432.. ..2421..",
                "back",
            )
            c.put(
                "jacket",
                "..2432.. ..2432.. ..2342.. ..1342.. ..1232.. ...232.. ...231.. ...32... ...21... ...1....",
                "back",
            )
        else:
            c.put("hat", "..3443.. .343543. .232342. .123321. ..1001.. .212212. ..1..1..", "back")
            for side in ("left", "right"):
                c.put("hat", ".....343 .....244 ......21", side, flip=side == "right")
    if design["sailor"]:
        c.ink.update(_ramp(design["sailor"], "PQSTUV"))
        c.put(
            "jacket",
            "z......z qz....zq .ST..TS. ..QTTQ.. ...SQ... ...TS... ...TS... ...SQ... ...Q....",
        )
    return Image.fromarray(c.pixels)


def check_skin(image, d):
    if d.get("version") != "5.4":
        return atelier53.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_paint(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "5.4":
        return atelier53.build(d)
    skin = _paint(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "5.4":
        return atelier53.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "5.4":
        return atelier53.export(folder, design, state, reference)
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
