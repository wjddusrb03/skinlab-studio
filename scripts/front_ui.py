"""Standalone CPU refinement for imported skins and selected candidates."""

import uuid

import gradio as gr
import numpy as np

from src.data.skin_glb import export_glb
from src.data.skin_render import render_view
from src.inference.front_detail import REGIONS, available, refine

MODELS = {"regression": "정면 복원", "flow": "무늬 변형"}
ZONES = [("머리", "head"), ("상의와 팔", "coat"), ("하의와 신발", "legs")]


def detail_choices(include_off=False):
    methods = available()
    options = [(MODELS[k], k) for k in methods]
    if include_off:
        options.insert(0, ("추가하지 않음", "off"))
        if len(methods) == 2:
            options.append(("첫 후보에 두 모델 적용", "both"))
            options.insert(0, ("완성본 3종 비교 · 추천", "final"))
    return options


def method_name(label):
    for key, title in MODELS.items():
        if label.startswith(key + "-"):
            return title + " · " + method_name(label[len(key) + 1 :])
    return "도안 적용" if label.startswith("preset-") else label


def panel(session, source, arm):
    def apply(image, body, method, regions, strength, protect, seed):
        if image is None:
            raise gr.Error("64×64 스킨을 올리거나 검사 탭에서 불러오세요.")
        try:
            result = refine(
                image,
                body,
                method=method,
                regions=regions,
                strength=strength,
                protect_eyes=protect,
                seed=int(seed),
            )
        except (ValueError, OSError) as exc:
            raise gr.Error(str(exc)) from exc
        folder = session / ("detail_" + uuid.uuid4().hex[:12])
        folder.mkdir(exist_ok=False, parents=True)
        atlas = folder / "skin.png"
        mesh = folder / "skin.glb"
        result.save(atlas)
        mesh.write_bytes(export_glb(result, body))
        changed = int(np.any(np.asarray(image.convert("RGBA")) != np.asarray(result), axis=2).sum())
        return (
            render_view(image, model=body, scale=12),
            render_view(result, model=body, scale=12),
            f"{MODELS[method]} · {body.title()} · 정면 {changed}픽셀 변경",
            str(atlas),
            str(mesh),
            (atlas, body),
        )

    def transfer(state):
        if state is None:
            raise gr.Error("보정을 먼저 실행하세요.")
        path, body = state
        return (
            str(path),
            body,
            "검사 탭에 보정본을 보냈습니다. Blender에서 앞뒤를 확인할 수 있어요.",
        )

    with gr.Tab("AI 정면 보정 · 실험"):
        options = detail_choices()
        if not options:
            gr.Markdown(
                "보정 가중치가 없습니다. docs/legacy.md에 따라 설치한 뒤 앱을 다시 실행하세요."
            )
            return
        state = gr.State()
        gr.Markdown(
            "정면의 선택한 부위에만 적용합니다. **정면 복원**은 픽셀이 뭉친 스킨에, "
            "**무늬 변형**은 다른 질감을 시도할 때 써 보세요. 작은 문양이 흐려질 수 있습니다."
        )
        with gr.Row():
            with gr.Column():
                inp = gr.Image(
                    type="pil",
                    format="png",
                    image_mode="RGBA",
                    label="64×64 스킨 PNG",
                    height=175,
                    sources=["upload", "clipboard"],
                )
                body = gr.Radio(["classic", "slim"], value="classic", label="팔 형태")
                fetch = gr.Button("검사 탭의 스킨과 팔 형태 불러오기")
                method = gr.Radio(options, value=options[0][1], label="모델")
                regions = gr.CheckboxGroup(ZONES, value=list(REGIONS), label="보정할 부위")
                strength = gr.Slider(0, 1, step=0.05, value=0.6, label="강도")
                protect = gr.Checkbox(value=True, label="눈과 안경 보호 · 얼굴 4~7행 고정")
                seed = gr.Number(
                    value=42, precision=0, minimum=0, maximum=2**31 - 1, label="무늬 변형용 시드"
                )
                submit = gr.Button("정면 보정 비교", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    before = gr.Image(label="원본", height=386, format="png", interactive=False)
                    after = gr.Image(label="보정본", height=386, format="png", interactive=False)
                status = gr.Markdown()
                with gr.Row():
                    png = gr.File(label="게임용 PNG")
                    glb = gr.File(label="3D 모델")
                send = gr.Button("보정본을 검사 탭으로 보내기")
                sent = gr.Markdown()
        outputs = [before, after, status, png, glb, state]
        inp.change(
            lambda: (None, None, "", None, None, None, ""),
            outputs=outputs + [sent],
            api_name=False,
            queue=False,
        )
        fetch.click(lambda s, b: (s, b), [source, arm], [inp, body], api_name="detail_import")
        submit.click(
            apply,
            [inp, body, method, regions, strength, protect, seed],
            outputs,
            api_name="detail_apply",
            concurrency_limit=1,
        )
        send.click(transfer, [state], [source, arm, sent], api_name="detail_transfer")
