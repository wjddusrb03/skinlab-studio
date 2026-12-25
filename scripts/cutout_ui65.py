"""Gradio entry point. Existing 6.4 panels remain unchanged."""

from uuid import uuid4
import gradio as gr
from scripts.atelier_ui64 import LABELS
from scripts.cutout65 import generate
from scripts.review_ui import get_reviewer
from src.inference.atelier41 import VIEWS

CHOICES = [
    ("자동 분리", "auto"),
    ("잔여물 정리 · 실패 시 재시도", "clean"),
    ("투명 원화도 다시 분리", "force"),
    ("원본으로 비교", "off"),
]
STATUS = {
    "rescue": "저해상도 원화를 다시 분리했습니다.",
    "alpha": "기존 투명 배경을 유지했습니다.",
    "retry": "다른 크기로 다시 분리했습니다.",
    "clean": "인물에서 떨어진 배경 조각을 정리했습니다.",
    "isnet": "인물 배경을 자동으로 제거했습니다.",
    "fallback": "원본을 사용했습니다.",
    "off": "기존 6.4 방식으로 원본을 처리했습니다.",
}


def panel(session, release):
    _tab(session, release, True)
    _tab(session, release, False)


def _tab(session, release, detail):
    version = "66" if detail else "65"

    def process(image, mode, only):
        if image is None:
            raise gr.Error("한 명이 나오는 그림을 올려 주세요.")
        path = session / ("cutout" + version + "_" + uuid4().hex)
        try:
            if not only:
                release()
            r = generate(image, path, None if only else get_reviewer(), mode=mode, only=only)
        except (ValueError, RuntimeError, OSError) as exc:
            raise gr.Error(str(exc)) from exc
        info = r["cutout"]
        text = info["warning"] or STATUS[info["strategy"]]
        if detail and mode in ("detail", "kit", "plus", "full"):
            edits = info.get("edits", {})
            if edits.get("leg_gap"):
                text += " 다리 사이를 정리했습니다."
            if edits.get("sole"):
                text += " 신발 아래를 정리했습니다."
            if not only:
                from scripts.detail66 import LABELS as names

                marks = r["detail66"]
                items = [names[name] for name in marks]
                if marks.get("shorts", {}).get("pads"):
                    items.append("무릎 보호대")
                if "print" in marks:
                    items[items.index(names["print"])] += " " + marks["print"]["number"]
                text += "\n" + (
                    "추가 반영　" + ", ".join(items)
                    if items
                    else "추가로 확인된 옷 디테일이 없어 기본 표현을 유지했습니다."
                )
        if not only:
            if mode == "kit" or (
                mode in ("plus", "full") and (r.get("ocr66") or "print" in r.get("detail66", {}))
            ):
                text += "\n가슴의 한두 자리 숫자만 판독합니다. 번호와 보호대를 원화와 대조하세요."
                if (r.get("ocr66") or {}).get("status") == "conflict":
                    text += " 두 판독이 달라 원래 설명의 번호를 유지했습니다."
            if r["analysis"]["description"]["framing"] != "full":
                text += " 화면 밖의 하의와 신발은 추정했습니다."
            if r["review_flags"]:
                text += "\n원화와 대조할 부분　" + ", ".join(r["review_flags"])
        views = (
            []
            if only
            else [
                (str(path / "views" / (key + ".png")), label)
                for key, label in zip(VIEWS, LABELS, strict=True)
            ]
        )
        cut = str(path / "cutout.png")
        return (
            text,
            cut,
            cut,
            views,
            None if only else str(path / "skin.png"),
            str(path / "result.zip"),
        )

    with gr.Tab("6.6 · 정밀 누끼와 의상" if detail else "6.5 · 자동 누끼"):
        gr.Markdown(
            "### 전신 그림에서 의상 디테일 살리기\n"
            "한 명의 전신 원화를 올리세요. 다리 사이와 신발 밑을 확인하고 가로 줄무늬, 멜빵, 가슴 번호, 반바지 등을 찾습니다. "
            "자동 복원은 가슴 번호와 멜빵을 추가로 확인합니다. ‘6.5 잔여물 정리’로 같은 원화와 비교할 수 있습니다. 실험 기능입니다."
            if detail
            else "### 배경이 있는 원화 한 장으로 Classic 스킨 만들기\n"
            "실험 기능입니다. 이 PC에서 배경을 분리한 뒤 6.4 자동 보정으로 스킨을 만듭니다. "
            "배경이 남으면 ‘잔여물 정리’를 선택하세요. 세로 320픽셀 이상의 한 명 전신 그림을 권장합니다. "
            "손에 든 물건이나 다른 인물이 함께 남을 수 있어요."
        )
        with gr.Row():
            original = gr.Image(
                label="원화",
                sources=["upload"],
                type="pil",
                image_mode="RGBA",
                format="png",
                height=320,
            )
            preview = gr.Image(
                label="분리 결과",
                type="filepath",
                image_mode="RGBA",
                format="png",
                interactive=False,
                height=320,
            )
            with gr.Column():
                mode = gr.Radio(
                    choices=[
                        ("6.6 자동 복원 · 번호와 멜빵 확인", "full"),
                        ("6.6 정밀 분리 · 추가 판독 끄기", "detail"),
                        ("6.5 잔여물 정리", "clean"),
                    ]
                    if detail
                    else CHOICES,
                    value="full" if detail else "auto",
                    label="처리 방식" if detail else "배경 처리",
                )
                run = gr.Button("배경 제거부터 스킨 생성까지", variant="primary")
                single = gr.Button("누끼만 확인")
                status = gr.Textbox(label="처리 결과", interactive=False)
        with gr.Row():
            cut = gr.File(label="판독에 사용한 원화 PNG", interactive=False)
            skin = gr.File(label="Classic 64×64 스킨 PNG", interactive=False)
            zipfile = gr.File(label="전체 결과 ZIP", interactive=False)
        gallery = gr.Gallery(
            label="Blender 네 방향", columns=4, rows=1, height=330, interactive=False
        )
        outputs = [status, preview, cut, gallery, skin, zipfile]
        for trigger, fn, name in [
            (run, lambda im, m: process(im, m, False), "skin" + version),
            (single, lambda im, m: process(im, m, True), "matte" + version),
        ]:
            trigger.click(
                fn,
                [original, mode],
                outputs,
                api_name=name,
                concurrency_id="gpu",
                concurrency_limit=1,
            )
        for item in (original, mode):
            item.input(
                lambda: ("", None, None, [], None, None),
                outputs=outputs,
                queue=False,
                api_name=False,
            )
