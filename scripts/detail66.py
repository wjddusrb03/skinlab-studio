"""6.6 Classic output stage, called by scripts.cutout65 after matte validation."""

from PIL import Image
from src.data.skin_glb import export_glb
from src.inference.atelier41 import VIEWS, identify
from src.inference.auto64 import read_design
from src.inference.consistency64 import review_flags, sleeve_review
from src.inference.garment66 import inspect
from src.inference.pilot64 import refine
from src.inference.reference import prepare
from src.inference.studio import blender_job
from src.inference.tailor66 import render

LABELS = {
    "bib": "멜빵과 가슴받이",
    "print": "가슴 번호",
    "trim": "유니폼 배색",
    "skin": "얼굴색",
    "shirt": "상의 색",
    "stripes": "가로 줄무늬",
    "shorts": "반바지",
}


def generate(original, out, reviewer, *, kit=False, combined=False, focused=False):
    prior, a = read_design(original, reviewer)
    d, features = refine(prepare(original), prior, a, a["pose55"], a["local64"])
    marks = inspect(original, d, a["description"])
    chest = None
    decision = None
    if kit:
        from src.inference.numbers66 import sports

        marks, decision = sports(original, a["description"], d, marks)
    if combined:
        from src.inference.layers66 import reinforced, draw

        marks = reinforced(original, d, a["description"], marks)
        if focused:
            from src.inference.chest66 import focus

            marks, chest = focus(original, a["description"], d, marks)
        skin = draw(d, features, marks)
    else:
        skin = render(d, features, marks)
    out.mkdir(exist_ok=False, parents=True)
    skin.save(out / "skin.png")
    (out / "skin.glb").write_bytes(export_glb(skin, "classic"))
    blender_job(out / "skin.glb", out / "views", four_views=True)
    for key in VIEWS:
        with Image.open(out / "views" / (key + ".png")) as im:
            box = im.getchannel("A").getbbox()
            if im.size != (360, 480) or not box or box[3] - box[1] < 300:
                raise ValueError("Blender 렌더를 확인하세요.")
    return dict(
        reader="6.6-auto"
        if focused
        else "6.6-plus"
        if combined
        else "6.6-sports"
        if kit
        else "6.6",
        **({"ocr66": decision} if kit else {}),
        **({"chest66": chest} if focused else {}),
        reference=identify(original),
        prior=prior,
        design=d,
        features=features,
        detail66=marks,
        pixels=identify(skin),
        analysis=a,
        sleeve_review=sleeve_review(d, a, features),
        review_flags=review_flags(d, a, features),
    )
