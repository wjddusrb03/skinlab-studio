"""Asymmetric wrist details and side edges for tied hair."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image
from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference import atelier54
from src.inference.atelier41 import VIEWS, identify
from src.inference.stitch42 import Canvas, _ramp
from src.inference.studio import blender_job
from src.inference.finish import audit
from src.inference.details import rgb


from src.inference.blueprint import RIM
from src.inference.pilot54 import paint


def parent(design):
    if design.get("version") != "5.5":
        return design
    d = design.copy()
    f = d.pop("features", None)
    h = d.pop("handwear", None)
    if not isinstance(f, dict) or any(
        v is not True
        or k not in {"contrast_cuffs", "trim", "calf", "boots", "wrist", "kerchief", "bodice"}
        for k, v in f.items()
    ):
        raise ValueError("의상 마감 설정을 확인하세요.")
    if (
        f.get("contrast_cuffs")
        and not d.get("rolled")
        or f.get("trim")
        and (d.get("bare") or d.get("arm_length") != "short" or not d.get("sailor"))
        or f.get("boots")
        and d.get("footwear") != "boots"
        or f.get("calf")
        and not d.get("long_skirt")
    ):
        raise ValueError("의상 마감과 소매·하의 설정이 일치하지 않습니다.")
    if not isinstance(h, dict) or set(h) != {"left", "right"}:
        raise ValueError("양손 설정이 필요합니다.")
    for r in h.values():
        if (
            not isinstance(r, dict)
            or set(r) != {"kind", "ink"}
            or r["kind"] not in (None, "long", "wrist", "band")
        ):
            raise ValueError("손목 장식 종류를 확인하세요.")
        if r["kind"] == "band" and d.get("arm_length") != "short" and not d.get("rolled"):
            raise ValueError("팔찌는 손목이 드러난 소매에서만 쓸 수 있습니다.")
        if r["kind"]:
            rgb(r["ink"])
        elif r["ink"] is not None:
            raise ValueError("맨손에는 장갑 색을 지정할 수 없습니다.")
    kind = next((k for k in ("long", "wrist") if any(r["kind"] == k for r in h.values())), None)
    if d.get("glove") != kind or d.get("glove_ink") not in [
        r["ink"] for r in h.values() if r["kind"] == kind
    ] + ([None] if not kind else []):
        raise ValueError("장갑 요약과 양손 설정이 일치하지 않습니다.")
    return dict(d, version="5.4")


def base(design):
    return atelier54.base(parent(design))


def _paint(design):
    d = parent(design)
    features = design["features"]
    c = Canvas(paint(d, features), d)
    for side, r in design["handwear"].items():
        kind = r["kind"] if r["kind"] != "band" else None
        ink = r["ink"] if kind else None
        if (kind, ink) != (d["glove"], d["glove_ink"]):
            variant = dict(d, glove=kind, glove_ink=ink)
            alt = Canvas(paint(variant, features), variant)
            for part in (side + "_arm", side + "_sleeve"):
                for face in (*RIM, "top", "bottom"):
                    c.tile(part, face)[:] = alt.tile(part, face)
        if r["kind"] == "band":
            c.ink.update(_ramp(r["ink"], "PQSTUV"))
            for face in RIM:
                c.put(side + "_arm", "QSSQ PQQP", face, 8, side == "right")
                c.put(side + "_sleeve", "STTQ QSSQ", face, 8, side == "right")
        if d["updo"] == "pony":
            c.put(
                "hat",
                "..3543.. .234543. .124431. ..0000.. ..2342.. ..1343.. ..1342.. ..2431..",
                "back",
            )
            c.put(
                "hat",
                "....3454 .....232 ......00 .....243 ......32 ........ ........",
                side,
                1,
                side == "right",
            )
    return Image.fromarray(c.pixels)


def check_skin(image, d):
    if d.get("version") != "5.5":
        return atelier54.check_skin(image, d)
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("기본 레이어 또는 UV 오류입니다.")
    # Rebuild from the validated 4.8 base so even an opaque pixel on an
    # exposed forearm or a stray UV on the back is rejected during export.
    if identify(image) != identify(_paint(d)):
        raise ValueError("스킨과 머리 또는 의상 설계가 다릅니다.")
    return stats


def build(d):
    if not isinstance(d, dict) or d.get("version") != "5.5":
        return atelier54.build(d)
    skin = _paint(d)
    check_skin(skin, d)
    return skin


def inspect_design(design, reference=None, evidence=None):
    if not isinstance(design, dict) or design.get("version") != "5.5":
        return atelier54.inspect_design(design, reference, evidence)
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
    if not isinstance(design, dict) or design.get("version") != "5.5":
        return atelier54.export(folder, design, state, reference)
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
