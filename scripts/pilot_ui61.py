"""Optional one-click pilot kept separate from the sealed Classic reader."""
from uuid import uuid4
import gradio as gr
from scripts.atelier_ui61 import LABELS
from scripts.review_ui import get_reviewer
from scripts.try_pilot61 import generate
from src.inference.atelier41 import VIEWS

NAMES = {
    "paired_white": "흰 장갑과 긴소매",
    "chest": "가슴 주머니",
    "brass": "금색 단추",
    "temples": "안경테와 옆머리",
    "watch": "손과 손목시계",
    "ribbon": "리본 색",
    "straps": "멜빵",
    "calves": "치마 아래 다리",
    "layers": "긴 머리와 치마 주름",
}


def panel(session, release):
    def run(image):
        if image is None:
            raise gr.Error("원화 한 장을 올려 주세요.")
        out = session / ("pilot61_" + uuid4().hex)
        release()
        try:
            record = generate(image, out, get_reviewer())
        except (ValueError, RuntimeError, OSError) as e:
            raise gr.Error(str(e)) from e
        views = [(str(out / "views" / (v + ".png")), name)
                 for v, name in zip(VIEWS, LABELS, strict=True)]
        detail = " · ".join(NAMES[k] for k in record["features"])
        msg = "후속 보정 적용　" + detail if detail else "추가 보정 없이 6.1 결과를 유지했습니다."
        if record["analysis"]["description"]["framing"] != "full":
            msg += "　보이지 않는 신발과 하의는 추정했습니다."
        return msg, views, str(out / "skin.png"), str(out / "result.zip")

    with gr.Tab("6.1 · 자동 보정"):
        gr.Markdown("### 원화 한 장으로 Classic 스킨 만들기\n"
                    "후속 개발본입니다. 손이 가려진 경우, 소매와 가슴 주머니, 안경과 리본을 다시 확인합니다. "
                    "생성된 64×64 PNG를 Classic 모델에 사용하세요.")
        with gr.Row():
            image = gr.Image(label="인물 한 명의 원화", sources=["upload"], type="pil",
                             image_mode="RGBA", format="png", height=310)
            with gr.Column():
                button = gr.Button("스킨 만들고 네 방향 확인하기", variant="primary")
                message = gr.Textbox(label="보정 내역", interactive=False)
                png = gr.File(label="게임용 스킨 PNG", interactive=False)
                archive = gr.File(label="PNG · GLB · 판독 기록 · 렌더 ZIP", interactive=False)
        gallery = gr.Gallery(label="Blender · 캐릭터 기준 네 방향", columns=4, rows=1,
                             height=345, interactive=False)
        outputs = [message, gallery, png, archive]
        button.click(run, image, outputs, api_name="pilot61", concurrency_id="gpu", concurrency_limit=1)
        image.input(lambda: ("", [], None, None), outputs=outputs, queue=False, api_name=False)
