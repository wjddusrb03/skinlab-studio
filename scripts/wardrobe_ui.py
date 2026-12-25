"""Compare an existing skin with local reference-guided variants."""

import uuid
from zipfile import ZIP_DEFLATED, ZipFile

import gradio as gr
from PIL import Image

from scripts.compare_wardrobe import case
from scripts.skin_studio import export_advice
from src.inference.adviser import parse_counts, saved_counts
from scripts.review_ui import get_reviewer
from scripts.pack_dual import page, sample
from src.inference.reference import analyze, parse, prepare
from src.inference.studio import BLENDER, preview

NAMES = {
    "detail": "3.0 디테일",
    "selected": "선택 원본",
    "coat": "상의와 팔만 맞춤",
    "head": "상의 + 머리",
    "legs": "상의 + 하의",
    "full": "인식된 부위 전체 맞춤",
}


def export(folder, keys, additions):
    with ZipFile(folder / "wardrobe.zip", "w", compression=ZIP_DEFLATED) as z:
        for name in additions:
            z.write(folder / name, name)
        z.write(folder / "compare.html", "compare.html")
        z.write(folder / "profile.json", "profile.json")
        for k in keys:
            names = [k + ".png", "models/" + k + ".glb"] + [
                f"renders/{k}/{name}" for name in ("front.png", "back.png", "skin.blend")
            ]
            for name in names:
                z.write(folder / name, name)


def panel(session, source, arm, ref, description, release):
    def compare(skin, body, reference, text, preferences=""):
        if skin is None or reference is None:
            raise gr.Error("스킨 PNG와 비교할 원화를 모두 준비하세요.")
        if not BLENDER.is_file():
            raise gr.Error("Blender 경로를 확인하세요.")
        folder = session / ("wardrobe_" + uuid.uuid4().hex[:12])
        try:
            counts = parse_counts(preferences)
            if (text or "").strip():
                info = parse(text, manual=True)
            else:
                release()
                info = analyze(prepare(reference), details=True)
            pairs, profile = case(folder, reference, skin, info, body, mix=True, detailed=True)
            keys = list(pairs)
            reference.save(folder / "ref.png")
            classic = [k for k in keys if k != "detail"]
            comparisons = classic[1:] if "coat" in classic and "full" in classic else classic
            content = page([sample(folder, comparisons, body, profile.get("changes"))])
            (folder / "compare.html").write_text(content, encoding="utf-8")
            layers = [
                Image.open(folder / (k + ".png")).convert("RGBA")
                for k in ("selected", classic[-1], keys[-1])
            ]
            try:
                reviewer = get_reviewer()
            except (OSError, ImportError, RuntimeError):
                reviewer = None
            additions = export_advice(
                folder,
                reference,
                prepare(reference),
                info,
                layers,
                body,
                counts,
                reviewer,
                "index.html",
            )
            export(folder, keys, additions)
        except (ValueError, OSError, RuntimeError) as exc:
            raise gr.Error(str(exc)) from exc
        images = [(preview(pair), NAMES[k]) for k, pair in pairs.items()]
        return images, profile, str(folder / "wardrobe.zip"), (folder, body, keys), None, ""

    def choose(state, evt: gr.SelectData):
        if not state or not isinstance(evt.index, int) or not 0 <= evt.index < len(state[2]):
            return (gr.skip(),) * 4
        folder, body, keys = state
        key = keys[evt.index]
        path = str(folder / (key + ".png"))
        return path, path, body, NAMES[key] + " 버전을 검사 탭에 보냈습니다."

    def reuse(s, b, r, t):
        if s is None or r is None:
            raise gr.Error("검사 탭에 사용할 스킨을 지정하고 원화 한 장 탭에 원화를 올려 주세요.")
        return s, b, r, t or "", [], None, None, None, None, ""

    with gr.Tab("원화로 옷 바꾸기"):
        state = gr.State()
        gr.Markdown(
            "좋아하는 스킨을 기준으로 원화의 겉옷, 안쪽 옷, 소매 색을 따로 읽습니다. "
            "**상의와 팔만 맞춤**은 머리와 하의를 그대로 둡니다. 머리와 하의를 모두 바꿀 수 있으면 두 조합을 더 만듭니다. ZIP의 **index.html**에서 3D로 돌려 보고 머리·상의·하의·신발을 조합하세요. **compare.html**은 2.9 방식의 두 단계 비교입니다."
        )
        with gr.Row():
            with gr.Column():
                skin = gr.Image(
                    type="pil",
                    format="png",
                    image_mode="RGBA",
                    height=176,
                    label="기준 스킨 · 64×64 PNG",
                    sources=["upload", "clipboard"],
                )
                body = gr.Radio(["classic", "slim"], label="팔 형태", value="classic")
            reference = gr.Image(
                type="pil",
                format="png",
                image_mode="RGBA",
                height=260,
                label="전체 옷이 보이는 원화",
            )
            with gr.Column():
                fetch = gr.Button("검사 탭 스킨과 자동 생성 탭 원화 불러오기")
                with gr.Accordion("기존 인식 정보 사용", open=False):
                    text = gr.Textbox(
                        lines=6,
                        label="영어 JSON · 비우면 자동 분석",
                        placeholder='{"framing":"full","top":"purple varsity jacket","inner":"black shirt"}',
                    )
                    prefs = gr.Textbox(
                        value=saved_counts(), lines=2, label="선호 기록 JSON · 맞춤, 3.0 순서"
                    )
                go = gr.Button("원본과 맞춤 스킨 비교", variant="primary")
                package = gr.File(label="전체 결과 · 비교 페이지, PNG, GLB, Blender")
        gallery = gr.Gallery(
            label="앞뒤 비교 · 클릭하면 PNG 저장과 검사 탭 편집이 가능합니다",
            columns=3,
            allow_preview=False,
            format="png",
            height="auto",
        )
        with gr.Row():
            png = gr.File(label="선택한 PNG")
            msg = gr.Markdown()
        with gr.Accordion("부위와 추출한 색 확인", open=False):
            report = gr.JSON(label="측정 기록")
        results = [gallery, report, package, state, png, msg]
        fetch.click(
            reuse,
            [source, arm, ref, description],
            [skin, body, reference, text, *results],
            api_name="wardrobe_import",
        )
        reference.input(
            lambda: ("", [], None, None, None, None, ""),
            outputs=[text, *results],
            queue=False,
            api_name=False,
        )
        for item in (skin, body, text, prefs):
            item.input(
                lambda: ([], None, None, None, None, ""),
                outputs=results,
                queue=False,
                api_name=False,
            )
        go.click(
            compare,
            [skin, body, reference, text, prefs],
            results,
            api_name="wardrobe_compare",
            concurrency_id="gpu",
            concurrency_limit=1,
        )
        gallery.select(choose, [state], [png, source, arm, msg], api_name=False)
