"""Local, single-character workflow for the Gradio app."""

import json
import uuid
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image
from scripts.skin_studio import export_advice
from src.inference.adviser import layers_from_reference, parse_counts, saved_counts
from src.inference.attribute_read import AREAS, explanation, fingerprint, zoom

import gradio as gr

from scripts.front_ui import detail_choices, method_name
from scripts.feature_ui import panel as edits_panel
from scripts.review_ui import REGION_NAMES, get_reviewer
from src.inference.front_detail import METHODS, available
from src.inference.reference import analyze, layout, palette, parse, prepare
from src.inference.reference_flow import generate_all
from src.inference.studio import BLENDER, preview, read_pair


def describe(info):
    return json.dumps(info, indent=2, ensure_ascii=False)


def resolve_info(im, text, focused, previous, extract):
    """Only reuse a generated caption for the matching image and analysis mode."""
    version = "3.7" if focused else "3.6"
    digest = fingerprint(im)
    if (text or "").strip():
        info = parse(text, manual=True)
        if not previous or previous["description"] != info or previous["source"] == "manual":
            return info, dict(version=version, image=digest, source="manual", description=info)
        if previous["image"] == digest and previous["version"] == version:
            return info, previous
    audit = {}
    info = extract(im, focused, audit)
    audit.update(version=version, image=digest, source="auto", description=info)
    return info, audit


def evidence(im, audit):
    if audit["version"] != "3.7":
        return "", []
    tiles = [(zoom(im, item["box"]), AREAS[key]) for key, item in audit.get("regions", {}).items()]
    return explanation(audit), tiles


def package_analysis(folder, audit):
    if audit["version"] == "3.7":
        path = folder / "attributes.json"
        path.write_text(describe(audit), encoding="utf-8")
        with ZipFile(folder / "result.zip", "a", compression=ZIP_DEFLATED) as bundle:
            bundle.write(path, path.name)


def summary(history):
    first, *edits = history["steps"]
    top = first["rows"][first["order"][0]]
    lines = [
        history["arm"].title() + " · 64 × 64",
        f"처음 선택한 후보는 {top['index'] + 1}번입니다.  (비교 점수 {top['fit']:.4f})",
    ]
    if history["segmentation"] == "uncertain":
        lines.append(
            "배경이 복잡해 원본 구도를 사용했습니다. 인물 주변을 잘라 다시 시도할 수 있어요."
        )
    for step in edits:
        winner = step["rows"][step["order"][0]]
        change = f"{winner['changed']}픽셀 변경" if winner["index"] else "이전 결과 유지"
        lines.append(f"{REGION_NAMES[step['region']]} · {change} · {winner['fit']:.4f}")
    return "\n".join(lines)


def panel(session, get_pipe, release, variants, source, arm):
    def extract(im, focused, audit):
        release()
        try:
            return analyze(
                im, details=True, reviewer=get_reviewer() if focused else None, audit=audit
            )
        except (ValueError, OSError, ImportError) as exc:
            raise gr.Error(
                "자동 분석에 실패했습니다. Qwen 캐시를 확인하거나 아래 설명 칸에 영어 JSON을 입력하세요."
            ) from exc

    def inspect(image, focused=False):
        im = prepare(image)
        info, audit = resolve_info(im, "", focused, None, extract)
        parts, _ = layout(im, info["framing"])
        return describe(info), palette(parts, info), audit, *evidence(im, audit)

    def generate(
        image,
        description,
        extra,
        variant,
        seed,
        count,
        rounds,
        scale,
        style,
        body="classic",
        detail="off",
        preferences="",
        focused=False,
        previous=None,
        progress=gr.Progress(),
    ):
        if not BLENDER.is_file():
            raise gr.Error("Blender 경로를 확인하세요.")
        try:
            im = prepare(image)
            counts = parse_counts(preferences) if style else None
            progress(0.02, desc="원화 분석")
            info, audit = resolve_info(im, description, focused, previous, extract)
            progress(0.13, desc="생성 모델 준비")
            folder = session / ("ref_" + uuid.uuid4().hex[:12])
            history, pairs = generate_all(
                get_pipe(variant),
                get_reviewer(),
                im,
                info,
                folder,
                variant=variant,
                arm=body,
                seed=int(seed),
                count=int(count),
                rounds=int(rounds),
                scale=float(scale),
                use_style=style,
                detail=detail,
                extra=extra or "",
                progress=lambda n, msg: progress(n, desc=msg),
            )
            (folder / "reference.sha256").write_text(fingerprint(im), encoding="ascii")
            if style:
                base = Image.open(folder / "skin.png").convert("RGBA")
                inputs = layers_from_reference(base, body, im, info)
                additions = export_advice(
                    folder, image, im, info, inputs, body, counts, get_reviewer()
                )
                with ZipFile(folder / "result.zip", "a", compression=ZIP_DEFLATED) as z:
                    for name in additions:
                        z.write(folder / name, name)
            package_analysis(folder, audit)
        except (ValueError, FileNotFoundError) as exc:
            raise gr.Error(str(exc)) from exc
        first = history["steps"][0]
        gallery = []
        for row, pair in zip(first["rows"], pairs, strict=True):
            method = method_name(row["method"])
            gallery.append((preview(pair), f"{row['index'] + 1} · {method} · {row['fit']:.4f}"))
        options = []
        if history.get("finishes"):
            options.append((preview(read_pair(folder / "project")), "선택 원본"))
            for key in history["finishes"]:
                title = "정면 복원" if key == "regression" else "무늬 변형"
                options.append((preview(read_pair(folder / "finishes" / "renders" / key)), title))
        return (
            preview(read_pair(folder / "project")),
            summary(history),
            gallery,
            describe(info),
            history["colors"],
            str(folder / "skin.png"),
            str(folder / "result.zip"),
            str(folder / "history.json"),
            (folder, body),
            options,
            str(folder / "preferred.png") if style else None,
            str(folder / "studio.html") if style else None,
            audit,
            *evidence(im, audit),
            str(folder / "signature.png") if style and focused else None,
        )

    def transfer(result):
        if result is None:
            raise gr.Error("먼저 스킨을 생성해 주세요.")
        folder, body = result
        return str(folder / "skin.png"), body, "검사 탭으로 보냈습니다."

    def pick(result, evt: gr.SelectData):
        if result is None or not isinstance(evt.index, int) or not 0 <= evt.index < 9:
            return gr.skip(), gr.skip(), gr.skip()
        folder, body = result
        path = folder / "initial" / f"{evt.index}.png"
        if not path.is_file():
            return gr.skip(), gr.skip(), gr.skip()
        return str(path), body, f"{evt.index + 1}번 후보를 검사 탭으로 보냈습니다."

    def pick_finish(result, evt: gr.SelectData):
        if result is None or not isinstance(evt.index, int) or not 0 <= evt.index <= len(METHODS):
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        folder, body = result
        path = (
            folder / "skin.png"
            if evt.index == 0
            else folder / "finishes" / (METHODS[evt.index - 1] + ".png")
        )
        if not path.is_file():
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return str(path), body, "선택한 완성본을 검사 탭에 보냈습니다.", str(path)

    with gr.Tab("원화 한 장 · 자동 생성"):
        state = gr.State()
        previous = gr.State()
        gr.Markdown(
            "배경이 단순하고 한 명이 정면을 보는 전신 원화가 가장 좋아요. 게임에서도 같은 팔 형태를 선택하세요."
        )
        with gr.Row():
            with gr.Column(scale=2):
                image = gr.Image(
                    type="pil", image_mode="RGBA", label="참고 이미지", height=340, format="png"
                )
                body = gr.Radio(
                    [("Classic · 4픽셀", "classic"), ("Slim · 3픽셀", "slim")],
                    value="classic",
                    label="팔 형태",
                )
                focused = gr.Checkbox(
                    label="3.7 부위별 판독 · 실험",
                    value=False,
                    info="눈가리개·후드·치마를 확대해 확인합니다. 끄면 기존 3.6을 사용해요.",
                )
                submit = gr.Button("원화에서 스킨 만들기", variant="primary")
                with gr.Accordion("인식 결과 확인 · 수정", open=False):
                    check = gr.Button("원화에서 특징 다시 읽기 · 아래 설명 교체")
                    gr.Markdown(
                        "설명을 비워 두면 자동 분석합니다. 영어 값을 수정해 다시 생성할 수도 있습니다. "
                        "framing은 전신 full, 상반신 upper, 얼굴 위주 portrait 중에서 고르세요."
                    )
                    description = gr.Textbox(
                        label="인식 정보 (JSON)",
                        lines=11,
                        placeholder='{"framing":"upper","hair":"teal bangs","top":"orange jacket"}',
                    )
                    swatches = gr.JSON(label="추출한 색")
                    notes = gr.Textbox(label="3.7 판독 근거", interactive=False, lines=3)
                    tiles = gr.Gallery(
                        label="판독에 사용한 위치",
                        columns=3,
                        height=180,
                        interactive=False,
                        format="png",
                    )
                with gr.Accordion("생성 설정", open=False):
                    extra = gr.Textbox(label="추가 설명 (영어)")
                    variant = gr.Dropdown(
                        list(variants),
                        value="pa_v4" if "pa_v4" in variants else "pa_v2",
                        label="모델",
                        info="paired_v27은 pa_v4에 정면 이미지와 스킨을 짝지어 추가 학습한 실험 모델입니다."
                        if "paired_v27" in variants
                        else None,
                    )
                    seed = gr.Number(
                        value=42, precision=0, minimum=0, maximum=2**31 - 1, label="시드"
                    )
                    count = gr.Slider(1, 4, value=3, step=1, label="SDXL 후보 수")
                    rounds = gr.Slider(0, 3, value=2, step=1, label="부분 수정 시도 횟수")
                    scale = gr.Slider(0, 1, value=0.4, step=0.05, label="IP-Adapter 강도")
                    style = gr.Checkbox(
                        value=True, label="원화 색을 적용한 픽셀 도안과 3.6 작업실 추가"
                    )
                    preferences = gr.Textbox(
                        value=saved_counts(),
                        lines=2,
                        label="선호 기록 JSON · 맞춤, 3.0 순서",
                        info="선호 기록을 비우면 3.0 조합으로 시작해요.",
                    )
                    detail = gr.Dropdown(
                        detail_choices(include_off=True),
                        value="final" if set(available()) == set(METHODS) else "off",
                        label="AI 정면 보정 · 실험",
                        info="완성본 비교는 모든 부분 수정을 마친 뒤 적용합니다. 다른 보정 옵션은 첫 후보를 보정해 자동 순위에 포함합니다.",
                    )
            with gr.Column(scale=3):
                final = gr.Image(
                    label="추천 결과 · Blender", format="png", height=390, interactive=False
                )
                report = gr.Textbox(label="선택 및 수정 기록", interactive=False)
                with gr.Row():
                    png = gr.File(label="게임용 PNG")
                    bundle = gr.File(label="후보 · GLB · Blender")
                    record = gr.File(label="비교 기록")
                with gr.Row():
                    preferred = gr.File(label="부위별 선호 조합 PNG")
                    editor = gr.File(label="3.6 작업실 HTML · 내려받아 열기")
                signature = gr.File(label="3.7 판독을 적용한 도안 PNG · 원화 색 적용 시")
                send = gr.Button("추천 스킨을 검사 탭으로 보내기")
                sent = gr.Markdown()
        finishes = gr.Gallery(
            label="완성본 비교 · 클릭하면 아래에서 저장하거나 검사 탭에서 수정할 수 있습니다",
            columns=3,
            format="png",
            allow_preview=False,
            height="auto",
        )
        chosen = gr.File(label="직접 고른 완성본 PNG")
        gallery = gr.Gallery(
            label="처음 생성한 후보 · 클릭하면 검사 탭으로 보냅니다",
            columns=3,
            format="png",
            allow_preview=False,
        )
        outputs = [
            final,
            report,
            gallery,
            description,
            swatches,
            png,
            bundle,
            record,
            state,
            finishes,
            preferred,
            editor,
            previous,
            notes,
            tiles,
            signature,
        ]
        image.input(
            lambda: (
                None,
                None,
                [],
                "",
                None,
                None,
                None,
                None,
                None,
                [],
                None,
                None,
                None,
                "",
                [],
                None,
                "",
                None,
            ),
            outputs=outputs + [sent, chosen],
            queue=False,
            api_name=False,
        )
        check.click(
            inspect,
            [image, focused],
            [description, swatches, previous, notes, tiles],
            api_name="reference_inspect",
            concurrency_id="gpu",
            concurrency_limit=1,
        )
        submit.click(
            generate,
            [
                image,
                description,
                extra,
                variant,
                seed,
                count,
                rounds,
                scale,
                style,
                body,
                detail,
                preferences,
                focused,
                previous,
            ],
            outputs,
            api_name="reference_generate",
            concurrency_id="gpu",
            concurrency_limit=1,
        )
        finishes.change(lambda: (None, ""), outputs=[chosen, sent], api_name=False, queue=False)
        finishes.select(pick_finish, [state], [source, arm, sent, chosen], api_name=False)
        gallery.select(pick, [state], [source, arm, sent], api_name=False)
        send.click(transfer, [state], [source, arm, sent], api_name="reference_transfer")
        edits_panel(session, release, image, description, previous, state, body)
    return image, description
