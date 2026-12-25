"""Optional local editor. Always render a selection from an immutable input PNG."""

import uuid

import gradio as gr
from PIL import Image

from scripts.review_ui import get_reviewer
from src.data.skin_render import render_view
from src.inference.attribute_read import fingerprint
from src.inference.feature_plan import LABELS, apply, design, package
from src.inference.reference import analyze, parse, prepare
from src.inference.retouch import validate_skin

LOCKS = [("머리", "head"), ("상의·팔", "coat"), ("하의", "legs"), ("신발", "shoes")]
STATUS = {
    "locked": "잠금",
    "disabled": "제외",
    "unchanged": "변경 없음",
    "conflict": "다른 항목과 겹침",
}


def source_skin(upload, state, body, identity):
    if body not in ("classic", "slim"):
        raise ValueError("팔 형태를 확인하세요.")
    if upload is not None:
        skin = upload.convert("RGBA")
        name = "올린 PNG"
    else:
        if not state:
            raise ValueError("기준 스킨 PNG를 올리거나 위에서 스킨을 먼저 생성하세요.")
        folder, original_body = state
        if (
            original_body != body
            or (folder / "reference.sha256").read_text(encoding="ascii") != identity
        ):
            raise ValueError("원화나 팔 형태가 바뀌었습니다. 기준 PNG를 다시 지정해 주세요.")
        path = folder / "signature.png"
        if not path.is_file():
            path = folder / "skin.png"
        name = path.name
        with Image.open(path) as im:
            skin = im.convert("RGBA")
    validate_skin(skin, body)
    return skin, name


def edit(session, release, image, text, previous, state, body, upload, enabled, locked, cache):
    im = prepare(image)
    identity = fingerprint(im)
    base, name = source_skin(upload, state, body, identity)
    override = parse(text, manual=True) if (text or "").strip() else None
    if previous and override == previous["description"] and previous["source"] == "auto":
        if previous["image"] != identity or previous["version"] != "3.7":
            override = None
    if not cache or cache["image"] != identity or cache["override"] != override:
        release()
        audit = {}
        info = analyze(
            im,
            details=True,
            reviewer=None if override else get_reviewer(),
            audit=audit,
            garment=True,
            info_override=override,
        )
        cache = dict(
            image=identity,
            override=override,
            description=info,
            garment=audit["garment"],
            ops=design(im, info, audit["garment"]),
        )
    result, report = apply(base, body, cache["ops"], enabled=enabled, locked=locked)
    folder = session / ("edit_" + uuid.uuid4().hex[:12])
    report.update(
        reference=identity,
        description=cache["description"],
        observations=cache["garment"],
        baseline=name,
    )
    package(folder, base, result, report)
    rows = [f"기준 {name} · 총 {report['changed']}픽셀 변경"]
    for op in report["operations"]:
        label = STATUS.get(op["status"], str(op["pixels"]) + "픽셀")
        rows.append(op["title"] + " · " + label + ("  " + op["why"] if op["pixels"] else ""))
    if not report["operations"]:
        rows.append("원화에서 확실히 구별할 수 있는 항목이 없어 기준 스킨을 유지했어요.")
    return (
        render_view(result, "front", body, 8),
        render_view(result, "back", body, 8),
        "\n".join(rows),
        str(folder / "skin.png"),
        str(folder / "edit.zip"),
        cache,
    )


def panel(session, release, image, description, previous, state, body):
    def run(*args):
        try:
            return edit(session, release, *args)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        except (OSError, ImportError) as exc:
            raise gr.Error("원화와 기준 파일, 로컬 Qwen 설치 상태를 확인하세요.") from exc

    with gr.Accordion("3.8 · 기존 스킨에서 특징만 보완", open=False):
        gr.Markdown(
            "위의 참고 이미지와 팔 형태를 먼저 선택하세요. 기준 PNG를 비우면 방금 생성한 3.7 도안을 우선 사용하고, 도안이 없으면 생성 원본을 씁니다. 매번 같은 기준에서 시작해요."
        )
        cache = gr.State()
        with gr.Row():
            upload = gr.Image(
                label="기준 스킨 · 64 × 64 PNG",
                type="pil",
                image_mode="RGBA",
                format="png",
                height=200,
                sources=["upload"],
            )
            with gr.Column():
                enabled = gr.CheckboxGroup(
                    choices=[(v, k) for k, v in LABELS.items()],
                    value=list(LABELS),
                    label="원화에서 확인되면 적용할 항목",
                )
                locked = gr.CheckboxGroup(
                    choices=LOCKS, value=[], label="변경하지 않을 부위 · 잠금 우선"
                )
                submit = gr.Button("보완본 만들기", variant="primary")
        with gr.Row():
            front = gr.Image(label="앞면", height=280, format="png", interactive=False)
            back = gr.Image(label="뒷면", height=280, format="png", interactive=False)
        notes = gr.Textbox(label="변경 내역", interactive=False)
        with gr.Row():
            png = gr.File(label="보완본 PNG")
            bundle = gr.File(label="기준·보완본·변경 위치·기록 ZIP")
        results = [front, back, notes, png, bundle]
        submit.click(
            run,
            [image, description, previous, state, body, upload, enabled, locked, cache],
            results + [cache],
            api_name="reference_edit38",
            concurrency_id="gpu",
            concurrency_limit=1,
        )
        for item in (image, description, body, upload, enabled, locked, state):
            item.change(
                lambda: (None, None, "", None, None), outputs=results, queue=False, api_name=False
            )
