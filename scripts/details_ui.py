"""Direct controls for face, outer-layer and reference-skin edits."""

import time
import gradio as gr

from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference.details import detail_skin
from src.inference.studio import blender_job, read_pair, preview


def panel(session, source, arm):
    with gr.Tab("얼굴 · 입체감 · 부위 복사"):
        gr.Markdown("검사 탭의 스킨을 가져오거나 64×64 PNG를 올리세요. 원본은 그대로 남습니다.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(
                    label="작업 스킨",
                    image_mode="RGBA",
                    type="pil",
                    format="png",
                    height=145,
                    sources=["upload"],
                )
                model = gr.Radio(["classic", "slim"], value="classic", label="팔 형태")
                load = gr.Button("검사 탭에서 가져오기")
                load.click(lambda x, m: (x, m), [source, arm], [image, model])
                style = gr.Radio(
                    [("유지", "keep"), ("앞머리", "fringe"), ("가르마", "parted")],
                    value="keep",
                    label="사람 얼굴 · 정면 기본층과 겉 레이어를 교체합니다",
                )
                with gr.Row():
                    tone = gr.ColorPicker(value="#F0BD99", label="피부")
                    iris = gr.ColorPicker(value="#2586C7", label="눈동자")
                    hair = gr.ColorPicker(value="#385891", label="앞머리")
                match = gr.Checkbox(value=True, label="기존 이마 위쪽에서 머리색 추출")
                trim = gr.Checkbox(
                    value=False, label="옷깃 · 밑단 · 소매 끝의 빈 겉 레이어에 입체감 추가"
                )
                with gr.Accordion("다른 스킨의 부위 그대로 가져오기", open=False):
                    donor = gr.Image(
                        type="pil",
                        format="png",
                        image_mode="RGBA",
                        height=130,
                        label="같은 팔 형태의 64×64 참고 스킨",
                    )
                    regions = gr.CheckboxGroup(
                        [
                            ("얼굴 정면", "face"),
                            ("머리 전체", "head"),
                            ("상의·팔", "coat"),
                            ("하의·다리", "legs"),
                        ],
                        label="기본층과 겉 레이어 함께 복사",
                        value=[],
                    )
                    gr.Markdown(
                        "부위 복사 후 입체감을 적용합니다. 원래 색을 그대로 복사하려면 입체감 옵션을 끄세요."
                    )
                render = gr.Checkbox(value=True, label="Blender로 전후 비교 및 프로젝트 저장")
                run = gr.Button("새 스킨 만들기", variant="primary")
            with gr.Column(scale=2):
                message = gr.Markdown("적용 결과가 이곳에 표시됩니다.")
                with gr.Row():
                    old = gr.Image(label="원본", type="pil", format="png")
                    new = gr.Image(label="결과", type="pil", format="png")
                result = gr.Image(
                    label="완성 스킨",
                    type="pil",
                    format="png",
                    image_mode="RGBA",
                    height=156,
                    interactive=False,
                )
                download = gr.File(
                    label="PNG · GLB · 선택 시 Blender 프로젝트", file_count="multiple"
                )
                saved_arm = gr.State()
                send = gr.Button("결과를 검사 탭으로 보내기")

                def use_result(skin, saved):
                    if skin is None or not saved:
                        raise gr.Error("먼저 스킨을 만들어 주세요.")
                    return skin, saved

                send.click(use_result, [result, saved_arm], [source, arm])

    def process_details(image, model, style, tone, iris, hair, match, trim, donor, regions, render):
        if image is None or image.size != (64, 64):
            raise gr.Error("64×64 스킨이 필요합니다.")
        try:
            out, total = detail_skin(
                image, model, style, tone, iris, None if match else hair, trim, donor, regions or []
            )
            root = session / f"details_{time.time_ns()}"
            root.mkdir(parents=True)
            out.save(root / "skin.png")
            glb = root / "skin.glb"
            glb.write_bytes(export_glb(out, model))
            paths = [str(root / "skin.png"), str(glb)]
            if render:
                (root / "before.glb").write_bytes(export_glb(image, model))
                blender_job(root / "before.glb", root / "before")
                blender_job(glb, root / "after", blend=True)
                paths.append(str(root / "after/skin.blend"))
                views = [preview(read_pair(root / key)) for key in ("before", "after")]
            else:
                views = [render_montage(im, model=model, scale=6) for im in (image, out)]
            return f"변경 {total}픽셀 · 선택 범위 밖 변경 0픽셀", *views, out, paths, model
        except (ValueError, OSError, RuntimeError) as exc:
            raise gr.Error(str(exc)) from exc

    run.click(
        process_details,
        [image, model, style, tone, iris, hair, match, trim, donor, regions, render],
        [message, old, new, result, download, saved_arm],
        concurrency_limit=1,
    )
