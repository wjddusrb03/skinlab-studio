"""Gradio panel for local review and non-destructive SDXL retouching."""

import base64
import io
import time
from functools import lru_cache

import gradio as gr
from PIL import Image

from src.inference.retouch import inpaint, validate_skin
from src.inference.review import Reviewer, suggest_region
from src.inference.studio import BLENDER, preview, review_batch

REGION_NAMES = {
    "face": "얼굴 앞면",
    "head": "머리 전체",
    "coat": "상의와 양팔",
    "legs": "하의와 다리",
}


@lru_cache(maxsize=1)
def get_reviewer():
    return Reviewer()


def unpack(images):
    if not images:
        raise ValueError("해당 생성 탭에서 먼저 스킨을 만들어 주세요.")
    return [Image.open(io.BytesIO(base64.b64decode(s))).convert("RGBA") for s in images]


def choose_ranked(state, evt: gr.SelectData):
    if not state or evt.index is None or not 0 <= evt.index < len(state[0]):
        return gr.skip(), gr.skip()
    return state[0][evt.index], state[1]


def describe(report):
    rows = report["rows"]
    winner = report["order"][0]
    area = report["region"]
    label = "원본 유지" if area and winner == 0 else f"후보 {winner if area else winner + 1} 추천"
    message = [f"### {label}"]
    if report["settings"].get("skip"):
        message = [
            "### 원본 유지",
            "자동 수정할 단색 영역을 찾지 못했습니다. 필요하면 직접 영역을 골라 주세요.",
        ]
    elif report["settings"].get("auto"):
        message.append(f"자동 선택 부위 · {REGION_NAMES[area]} (단색에 가까움)")
    if area:
        message.append(
            f"{REGION_NAMES[area]}에서 {rows[winner]['changed']}픽셀 변경 · 잠근 영역 변경 0픽셀"
        )
        if winner == 0:
            message.append("개선 기준을 통과한 수정본이 없어 원본을 먼저 표시합니다.")
        elif report["prefer_balance"] and area in ("face", "head"):
            message.append(
                "얼굴 후보의 점수가 비슷하면 눈 높이의 좌우 색 차이가 작은 쪽을 우선합니다."
            )
    if report["reference"]:
        message.append("설명 65%와 참고 이미지 35%를 반영했습니다.")
    message.append(
        "유사도는 같은 설명으로 만든 후보끼리 비교하세요. 단색 표시는 명암 차이가 적은 영역입니다."
    )
    return "\n\n".join(message)


def panel(
    session_dir, get_pipe, pa_images, gepo_images, prompt, gtext, reference, source, model, variant
):
    with gr.Tab("AI 비교 · 부분 재생성"):
        rank_state = gr.State()
        gr.Markdown(
            "생성 탭의 최신 후보를 Blender로 렌더링해 비교합니다. "
            "후보를 클릭하면 아래 작업 스킨이 바뀝니다. 직접 올린 PNG로도 시작할 수 있습니다."
        )
        with gr.Row():
            with gr.Column():
                brief = gr.Textbox(
                    label="영어 설명",
                    lines=2,
                    placeholder="비워 두고 비교하면 각 생성 탭의 현재 설명을 가져옵니다.",
                )
                ref = gr.Image(
                    type="pil", image_mode="RGBA", height=150, label="참고 이미지 · 선택 사항"
                )
                copy_ref = gr.Button("Generate의 참고 이미지 가져오기", size="sm")
                copy_ref.click(lambda im: im, reference, ref)
                simple = gr.Checkbox(value=True, label="얼굴·상의·하의가 단색에 가까운 후보 후순위")
                with gr.Row():
                    pa = gr.Button("SDXL 후보 비교")
                    ge = gr.Button("Gepo 후보 비교")
                gr.Markdown("### 작업 스킨")
                work = gr.Image(
                    type="pil",
                    image_mode="RGBA",
                    format="png",
                    height=148,
                    sources=["upload"],
                    label="64×64 PNG · 비교 후 추천 후보가 들어옵니다",
                )
                arm = gr.Radio(["classic", "slim"], value="classic", label="작업 스킨의 팔 형태")
                with gr.Row():
                    take = gr.Button("검사 탭 입력 가져오기")
                    send = gr.Button("검사 탭으로 보내기")
                take.click(lambda x, m: (x, m), [source, model], [work, arm])
                send.click(lambda x, m: (x, m), [work, arm], [source, model])
                gr.Markdown("### 선택 영역 다시 그리기 · Classic / Slim")
                region = gr.Radio(
                    [("자동 · 단색 영역 1곳", "auto")] + [(v, k) for k, v in REGION_NAMES.items()],
                    value="face",
                    label="수정할 영역",
                )
                gr.Markdown(
                    "Generate에서 고른 모델로 그립니다. 상의는 손, 하의는 신발도 바뀝니다. 자동은 명암 차가 작은 부위 한 곳을 찾습니다."
                )
                balance = gr.Checkbox(
                    value=True, label="얼굴 점수가 비슷할 때 양쪽 눈 높이의 대칭 선호"
                )
                with gr.Row():
                    seed = gr.Number(
                        value=42, precision=0, minimum=0, maximum=2147483647, label="시작 시드"
                    )
                    count = gr.Radio([1, 2, 3], value=2, label="새 후보 수")
                strength = gr.Slider(0.3, 1, value=0.95, step=0.05, label="다시 그리는 강도")
                redraw = gr.Button("선택 영역 재생성 후 원본과 비교", variant="primary")
            with gr.Column(scale=2):
                summary = gr.Markdown(
                    "후보를 비교하거나 작업 스킨에서 다시 그릴 영역을 선택하세요."
                )
                gallery = gr.Gallery(
                    label="앞 · 뒤 | 추천 결과 우선",
                    height=490,
                    columns=2,
                    object_fit="contain",
                    format="png",
                    allow_preview=False,
                )
                table = gr.Dataframe(
                    headers=["스킨", "종합", "설명", "참고", "단색에 가까운 곳", "변경 픽셀"],
                    datatype=["str", "number", "number", "str", "str", "str"],
                    interactive=False,
                )
                files = gr.File(
                    label="64×64 PNG · 표와 같은 순서, 원본 포함", file_count="multiple"
                )
                log = gr.File(label="설정과 평가 기록")
                gr.Markdown(
                    "작업 스킨을 검사 탭으로 보낸 뒤 Blender 파일로도 저장할 수 있습니다. "
                    "점수는 CLIP 유사도이며 확률이나 그림의 완성도를 나타내지 않습니다."
                )

    def run_review(
        mode,
        text,
        ref_image,
        protect,
        current,
        style,
        target,
        prefer,
        base,
        n,
        amount,
        latest_pa,
        latest_ge,
        pa_prompt,
        ge_prompt,
        variant,
        progress=gr.Progress(),
    ):
        try:
            if not BLENDER.is_file():
                raise ValueError("Blender 경로를 확인해 주세요.")
            cfg = {"mode": mode}
            text = (text or "").strip()
            if ref_image is not None:
                ref_image = ref_image.copy()
                ref_image.thumbnail((768, 768), Image.Resampling.LANCZOS)
            if mode == "pa":
                images = unpack(latest_pa)
                style = "classic"
                text = text or pa_prompt
            elif mode == "gepo":
                if not latest_ge:
                    raise ValueError("Gepo 탭에서 먼저 생성해 주세요.")
                images = unpack(latest_ge[0])
                style = latest_ge[1]
                text = text or ge_prompt
            elif mode == "edit":
                if current is None or current.size != (64, 64):
                    raise ValueError("부분 재생성은 Classic과 Slim 64×64 PNG를 지원합니다.")
                validate_skin(current, style)
                if target == "auto":
                    target = suggest_region(current, style, text)
                    cfg["auto"] = True
                    if target is None:
                        cfg["skip"] = True
                if n not in (1, 2, 3) or (target not in REGION_NAMES and not cfg.get("skip")):
                    raise ValueError("후보 수와 영역을 확인해 주세요.")
                images = [current.convert("RGBA")]
            else:
                raise ValueError("Unknown operation")
            if not text or not text.strip():
                raise ValueError("영어 설명을 입력해 주세요.")
            progress(0.02, desc="로컬 CLIP 준비 중")
            reviewer = get_reviewer()
            if mode == "edit" and target is not None:
                cfg.update(
                    variant=variant,
                    seed=int(base),
                    strength=amount,
                    count=n,
                    ref_scale=0.4 if ref_image else 0,
                )
                for i in range(int(n)):
                    progress(0.1 + 0.6 * i / n, desc=f"선택 영역 재생성 {i + 1}/{n}")
                    images.append(
                        inpaint(
                            get_pipe(variant),
                            images[0],
                            text,
                            target,
                            int(base) + i,
                            amount,
                            ref_image.convert("RGB") if ref_image else None,
                            arm=style,
                        )
                    )
            area = target if mode == "edit" else None
            progress(0.76, desc="Blender 앞뒤 렌더 및 CLIP 비교 중")
            folder = session_dir / f"review_{time.time_ns()}"
            result, pairs = review_batch(
                reviewer, folder, images, style, text, ref_image, area, protect, prefer, cfg
            )
            tiles, rows, paths = [], [], []
            for i in result["order"]:
                row = result["rows"][i]
                name = "원본" if area and i == 0 else f"후보 {i if area else i + 1}"
                low = ", ".join(REGION_NAMES[k] for k, v in row["edges"].items() if v < 0.04)
                tiles.append((preview(pairs[i]), name))
                rows.append(
                    [
                        name,
                        round(row["score"], 4),
                        round(row["text"], 4),
                        "–" if row["reference"] is None else f"{row['reference']:.4f}",
                        low or "–",
                        str(row["changed"]) if area else "–",
                    ]
                )
                dst = folder / (
                    "original.png" if area and i == 0 else f"candidate_{i if area else i + 1}.png"
                )
                images[i].save(dst)
                paths.append(str(dst))
            ordered = [images[i] for i in result["order"]]
            return (
                text,
                ordered[0],
                style,
                describe(result),
                tiles,
                rows,
                paths,
                str(folder / "review.json"),
                (ordered, style),
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise gr.Error(str(exc)) from exc

    for button, action in ((pa, "pa"), (ge, "gepo"), (redraw, "edit")):
        button.click(
            run_review,
            [
                gr.State(action),
                brief,
                ref,
                simple,
                work,
                arm,
                region,
                balance,
                seed,
                count,
                strength,
                pa_images,
                gepo_images,
                prompt,
                gtext,
                variant,
            ],
            [brief, work, arm, summary, gallery, table, files, log, rank_state],
            api_name=f"review_{action}",
            concurrency_id="gpu",
            concurrency_limit=1,
        )
    gallery.select(choose_ranked, rank_state, [work, arm])
