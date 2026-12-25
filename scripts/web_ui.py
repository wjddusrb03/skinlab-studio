"""Gradio web UI for the Minecraft skin generator (B-scenario MVP).

Workflow:
  1. User types a text prompt
  2. Optionally uploads a reference image (any image — anime art, animal photo,
     other skin) to influence palette/style via IP-Adapter
  3. Adjusts knobs (variations count, IP-Adapter strength, seed, etc.)
  4. Clicks Generate → grid of N candidates
  5. Clicks a candidate to view enlarged + download the 64x64 skin PNG

Launch:
    uv run python scripts/web_ui.py
    # then open http://localhost:7860 in browser

The selected pipeline is loaded lazily and released when switching models.
"""
from __future__ import annotations

import base64
import gc
import html
import io
import json
import os
import random as pyrandom
import time
from pathlib import Path

# URI fragments in some Windows temp paths break Gradio file downloads.
if "#" in os.getenv("TEMP", "") or "#" in os.getenv("TMP", ""):
    os.environ.setdefault("GRADIO_TEMP_DIR", str(Path("generated/gradio-cache").resolve()))

import gradio as gr
import torch
from PIL import Image

from src.data.skin_glb import export_glb
from src.data.skin_render import render_montage
from src.inference.generate_sdxl import generate_skin_sdxl, load_sdxl_pipeline
from src.data.skin_format import get_body_parts
from src.models.paired_lora import MODEL_PATH as PAIRED_PATH
from src.inference.finish import audit, finish_skin, filter_shells
from src.inference.gepo import load_gepo
from src.inference.studio import BLENDER, blender_job
from scripts.review_ui import panel
from scripts.details_ui import panel as details_panel
from scripts.front_ui import panel as front_panel
from scripts.wardrobe_ui import panel as wardrobe_panel
from scripts.reference_ui import panel as reference_panel
from scripts.atelier_ui64 import panel as atelier_panel
from scripts.pilot_ui64 import panel as pilot_panel
from scripts.cutout_ui65 import panel as cutout_panel
from src.inference.region_edit import apply_edits

LORA_DIR = Path(os.getenv("SKIN_LORA_DIR", "checkpoints/sdxl_lora_pa_v2/final"))
SESSION_DIR = Path("generated/web_ui_session")
DEFAULT_NEGATIVE = "blurry, photo, realistic, smooth shading, anti-aliased"

# Load one SDXL adapter at a time, with IP-Adapter attached.
# When user supplies no reference, we pass a blank dummy image + scale=0 which
# nullifies the IP-Adapter contribution. This avoids the slow reload-on-toggle
# behavior of an earlier design.
_pipe = None
_active_variant = None
_gepo = None
VARIANTS = {"pa_v2": LORA_DIR}
for _version in ("pa_v3", "pa_v4", "pa_v5"):
    _folder = LORA_DIR.parents[1] / f"sdxl_lora_{_version}" / "final" if len(LORA_DIR.parents)>1 else None
    if _folder and (_folder / "unet/adapter_model.safetensors").is_file():
        VARIANTS[_version] = _folder
if "pa_v4" in VARIANTS and PAIRED_PATH.is_file():
    VARIANTS["paired_v27"] = VARIANTS["pa_v4"]
GEPO_DIR = Path(os.getenv("SKIN_GEPO_DIR", "checkpoints/gepo"))
# Tiny gray placeholder used when no reference image is supplied — IP-Adapter
# still requires *some* image_embeds in added_cond_kwargs even at scale=0.
_BLANK_REF = Image.new("RGB", (256, 256), (128, 128, 128))


def release_models():
    global _pipe, _gepo, _active_variant
    _pipe = _gepo = _active_variant = None
    gc.collect()
    torch.cuda.empty_cache()


def get_pipe(variant="pa_v2"):
    global _pipe, _gepo, _active_variant
    if variant not in VARIANTS or not VARIANTS[variant].is_dir():
        raise gr.Error("선택한 가중치 폴더를 확인해 주세요.")
    if _gepo is not None or (_pipe is not None and _active_variant != variant):
        release_models()
    if _pipe is None:
        print(f"[ui] loading pipeline ({variant} + IP-Adapter-plus)...")
        _pipe = load_sdxl_pipeline(
            lora_dir=VARIANTS[variant],
            paired_path=PAIRED_PATH if variant == "paired_v27" else None,
            enable_ip_adapter=True,
            ip_adapter_scale=0.6,
            dtype=torch.bfloat16,
        )
        _active_variant = variant
        print("[ui] pipeline ready.")
    return _pipe


def _prep_reference(image: Image.Image) -> Image.Image:
    img = image.convert("RGB") if image.mode != "RGB" else image
    if max(img.size) > 768:
        r = 768 / max(img.size)
        img = img.resize((int(img.size[0] * r), int(img.size[1] * r)),
                          Image.LANCZOS)
    return img


def _to_base64(skin: Image.Image) -> str:
    """Encode a 64x64 RGBA skin as base64 PNG data URL payload."""
    buf = io.BytesIO()
    skin.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _empty_3d_html() -> str:
    return (
        "<div style='display:flex;align-items:center;justify-content:center;"
        "height:420px;color:#888;font-size:13px;background:#f5f5f5;"
        "border-radius:6px;'>3D preview will appear here after generation. "
        "Click any variation tile to view it.</div>"
    )


_IFRAME_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  html,body{margin:0;padding:0;background:#fafafa;height:100%;width:100%;
    display:flex;align-items:center;justify-content:center;
    font-family:system-ui,sans-serif;}
  #c{display:block;cursor:grab;}
  #c:active{cursor:grabbing;}
  #err{color:#a33;padding:12px;font-size:13px;text-align:center;display:none;}
</style></head>
<body>
  <canvas id="c" width="320" height="420"></canvas>
  <div id="err"></div>
<script type="module">
  try {
    const skinview3d = await import("https://cdn.jsdelivr.net/npm/skinview3d@3.4.0/+esm");
    const viewer = new skinview3d.SkinViewer({
      canvas: document.getElementById("c"),
      width: 320, height: 420,
      skin: "data:image/png;base64,__B64__",
    });
    viewer.autoRotate = true;
    viewer.autoRotateSpeed = 0.6;
    viewer.zoom = 0.85;
  } catch (e) {
    document.getElementById("c").style.display = "none";
    const err = document.getElementById("err");
    err.style.display = "block";
    err.textContent = "3D viewer failed to load: " + (e.message || e);
  }
</script>
</body></html>"""


def _build_3d_html(b64: str, unique_tag: str) -> str:
    """Self-contained iframe (srcdoc) that loads skinview3d from CDN and
    renders a rotating 3D Minecraft character with the given skin.

    Using iframe srcdoc instead of inline <script> because Gradio's gr.HTML
    sanitizes script tags for security — but iframes are allowed and run their
    own document context, where scripts execute normally.
    """
    inner = _IFRAME_TEMPLATE.replace("__B64__", b64)
    escaped = html.escape(inner, quote=True)
    # unique_tag forces Gradio to recognize value change so the iframe reloads
    return (
        f"<iframe data-tag='{unique_tag}' srcdoc=\"{escaped}\" "
        "style='width:340px;height:440px;border:1px solid #e0e0e0;"
        "border-radius:6px;display:block;margin:0 auto;'></iframe>"
    )


def _build_pair(skin: Image.Image, model="classic") -> Image.Image:
    """Build the preview and atlas for the gallery."""
    preview = render_montage(skin, model=model, scale=6, with_outer=True)
    # Composite skin + preview into one image: preview big on top, skin small
    pw, ph = preview.size
    sw, sh = skin.size
    # Upscale 64x64 to a viewable size (×4 = 256)
    skin_up = skin.resize((sw * 4, sh * 4), Image.NEAREST)
    su, suh = skin_up.size
    gap = 8
    canvas_w = max(pw, su)
    canvas_h = ph + gap + suh
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (245, 245, 248, 255))
    canvas.paste(preview, ((canvas_w - pw) // 2, 0))
    canvas.paste(skin_up, ((canvas_w - su) // 2, ph + gap))
    return canvas


def generate(prompt: str, reference: Image.Image | None, ref_scale: float,
              n_variations: int, base_seed: int, steps: int, guidance: float,
              quantize: int, symmetry: float, negative: str,
              sampling="nearest", save_raw=False, variant="pa_v2", shell="preserve",
              progress=gr.Progress()):
    if not prompt or not prompt.strip():
        return [], "⚠️ Please enter a prompt.", [], _empty_3d_html()

    pipe = get_pipe(variant)
    if reference is not None:
        pipe.set_ip_adapter_scale(float(ref_scale))
        ref = _prep_reference(reference)
    else:
        # IP-Adapter is loaded but we don't want its influence — pass a blank
        # gray dummy and set scale=0 to nullify the contribution.
        pipe.set_ip_adapter_scale(0.0)
        ref = _BLANK_REF
    use_ipa = reference is not None

    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.time_ns()

    gallery_items: list[tuple[Image.Image, str]] = []
    b64_list: list[str] = []  # raw 64x64 skin base64, used by 3D viewer

    progress(0, desc="warming up...")
    for i in range(int(n_variations)):
        seed = int(base_seed) + i
        progress(i / int(n_variations),
                  desc=f"generating {i+1}/{int(n_variations)} (seed={seed})...")
        skin = generate_skin_sdxl(
            pipe, prompt, seed=seed,
            num_inference_steps=int(steps), guidance_scale=float(guidance),
            negative_prompt=negative if negative.strip() else None,
            reference_image=ref, sampling=sampling,
            raw_path=SESSION_DIR / f"{timestamp}_s{seed}_raw.png" if save_raw else None,
        )
        skin = finish_skin(filter_shells(skin, policy=shell), colors=int(quantize), symmetry=float(symmetry))

        out_path = SESSION_DIR / f"{variant}_{shell}_{timestamp}_s{seed}.png"
        skin.save(out_path)
        b64_list.append(_to_base64(skin))

        display = _build_pair(skin)
        caption = f"{variant} · {shell} · seed {seed}"
        gallery_items.append((display, caption))

    progress(1.0)
    info = (f"✓ {variant} · {shell} · Generated {len(gallery_items)} variations for: "
            f"\"{prompt}\"\nSaved to: {SESSION_DIR}/")
    if use_ipa:
        info += f"\nReference strength: {ref_scale}"

    # Default 3D viewer shows the first variation
    initial_3d = _build_3d_html(b64_list[0], f"{timestamp}_0")
    return gallery_items, info, b64_list, initial_3d


def on_gallery_select(b64_list: list[str], evt: gr.SelectData):
    """When user clicks a tile in the gallery: update the 3D viewer AND
    populate the Edit tab's canvas with that skin (upscaled 8× for editing)."""
    if not b64_list or evt.index is None or evt.index >= len(b64_list):
        return _empty_3d_html(), None
    idx = evt.index
    tag = f"{int(time.time()*1000)}_{idx}"
    html_str = _build_3d_html(b64_list[idx], tag)
    # Decode base64 back to PIL and upscale 8× for the editor canvas
    raw = base64.b64decode(b64_list[idx])
    skin = Image.open(io.BytesIO(raw)).convert("RGBA")
    editor_value = skin.resize((512, 512), Image.NEAREST)
    return html_str, editor_value


def commit_edit(editor_value, selected_original):
    """User clicked 'Save edited skin' — downscale 512->64 NEAREST, save,
    and expose a download link + render in-game preview."""
    if editor_value is None:
        return None, None, None, "Nothing to save — pick a skin in the Generate tab first."

    # gr.ImageEditor returns a dict in newer Gradio (background, layers, composite).
    # In simpler mode it returns a PIL image. Handle both.
    if isinstance(editor_value, dict):
        # Prefer composite, fall back to background
        img = editor_value.get("composite") or editor_value.get("background")
    else:
        img = editor_value
    if img is None:
        return None, None, None, "No edited image found."
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)

    # Downscale to 64x64 with NEAREST to keep hard pixels
    skin64 = img.convert("RGBA").resize((64, 64), Image.NEAREST)

    # Manual painting preserves all changes, including partial overlay alpha.
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SESSION_DIR / f"edited_{time.time_ns()}.png"
    skin64.save(out_path)

    preview = render_montage(skin64, scale=8, with_outer=True)

    info = f"✓ Saved edited skin to: {out_path}"
    return skin64, preview, str(out_path), info


def process_skin(image, model, colors, symmetry, selected, commands, action):
    if image is None or image.size != (64, 64):
        raise gr.Error("64×64 PNG 스킨을 선택해 주세요.")
    try:
        if action == "repair":
            result = finish_skin(image, model=model, colors=int(colors), symmetry=float(symmetry))
        elif action == "edit":
            result = apply_edits(image, json.loads(commands), selected or [], model)
        else:
            raise ValueError("Unknown operation")
    except (ValueError, TypeError) as exc:
        raise gr.Error(str(exc)) from exc
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    output = SESSION_DIR / f"{action}_{time.time_ns()}.png"
    result.save(output)
    glb = output.with_suffix(".glb")
    glb.write_bytes(export_glb(result, model))
    metrics = {"before": audit(image, model), "after": audit(result, model)}
    return (result, render_montage(result, model=model, scale=7), str(output),
            metrics, _build_3d_html(_to_base64(result), str(time.time_ns())), str(glb))


def selected_skin(images, evt: gr.SelectData):
    if not images or evt.index is None or evt.index >= len(images):
        return None
    return Image.open(io.BytesIO(base64.b64decode(images[evt.index]))).convert("RGBA")


def generate_gepo(text, arm, seed, count, cfg, progress=gr.Progress()):
    global _gepo, _pipe
    if not text or not text.strip():
        raise gr.Error("영어로 스킨을 설명해 주세요.")
    if not (GEPO_DIR / "gepo.safetensors").is_file():
        raise gr.Error("Gepo 모델이 없습니다. docs/legacy.md를 확인해 주세요.")
    if arm not in ("classic", "slim") or count not in (1, 2, 4) or not 1 <= cfg <= 6:
        raise gr.Error("팔 형태, 후보 수와 강도를 확인해 주세요.")
    progress(0, desc="Gepo 준비 중")
    if _pipe is not None:
        _pipe = None
        gc.collect()
        torch.cuda.empty_cache()
    if _gepo is None:
        _gepo = load_gepo(GEPO_DIR)
    gallery_items, encoded, files = [], [], []
    directory = SESSION_DIR / f"gepo_{time.time_ns()}"
    directory.mkdir(parents=True)
    for i in range(int(count)):
        value = int(seed) + i
        progress(i / count, desc=f"스킨 생성 중 · {i+1}/{int(count)}")
        try:
            raw, skin, meta = _gepo.sample(text, "steve" if arm == "classic" else "alex",
                                           value, guidance_scale=cfg)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        path = directory / f"{arm}_s{value}.png"
        raw.save(path.with_suffix(".raw.png"))
        skin.save(path)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        gallery_items.append((_build_pair(skin, arm), f"{arm} · seed {value}"))
        encoded.append(_to_base64(skin))
        files.append(str(path))
    return gallery_items, files, (encoded, arm), _build_3d_html(encoded[0], str(time.time_ns()))


def choose_gepo(state, evt: gr.SelectData):
    if not state:
        raise gr.Error("먼저 스킨을 생성해 주세요.")
    images, arm = state
    skin = selected_skin(images, evt)
    if skin is None:
        return gr.skip(), gr.skip(), gr.skip()
    return skin, arm, _build_3d_html(images[evt.index], str(time.time_ns()))


def render_blender(image, arm):
    if image is None or image.size != (64, 64):
        raise gr.Error("입력 스킨에 64×64 PNG를 선택해 주세요.")
    if not BLENDER.is_file():
        raise gr.Error("Blender 실행 파일을 찾지 못했습니다. SKIN_BLENDER 경로를 확인해 주세요.")
    directory = (SESSION_DIR / f"blender_{time.time_ns()}").resolve()
    directory.mkdir(parents=True)
    source = directory / "skin.glb"
    source.write_bytes(export_glb(image, arm))
    out = directory / "render"
    try:
        blender_job(source, out, blend=True)
    except (RuntimeError, FileNotFoundError) as exc:
        raise gr.Error(str(exc)) from exc
    return str(out / "front.png"), str(out / "back.png"), str(out / "skin.blend"), str(source)


def randomize_seed():
    return pyrandom.randint(0, 999_999)


# Minimal CSS — only enough to make the layout breathe a bit. No cards, no
# gradients, no rounded corners beyond Gradio defaults.
CSS = """
.gradio-container { max-width: 1400px !important; }
"""


with gr.Blocks(title="Skin Lab Studio 6.6") as app:
    gr.Markdown("## Skin Lab Studio 6.6\n원화 한 장으로 시작하려면 **6.6 · 정밀 누끼와 의상** 탭을 선택하세요.")

    b64_state = gr.State([])  # shared: base64 list of all variations

    with gr.Tabs():
        # ============================================================
        # TAB 1: Generate
        # ============================================================
        with gr.Tab("Generate · SDXL"):
            with gr.Row():
                # LEFT: inputs
                with gr.Column(scale=1):
                    prompt = gr.Textbox(
                        label="Prompt",
                        placeholder="anime ninja with red scarf and black hood",
                        lines=2,
                    )

                    variant = gr.Dropdown(
                        list(VARIANTS), value="pa_v4" if "pa_v4" in VARIANTS else "pa_v2",
                        label="생성 · 부분 재생성 모델",
                    )
                    shell = gr.Radio(
                        [("유지", "preserve"), ("과도한 겉층 제거", "auto"), ("기본층만", "base")],
                        value="auto", label="새 스킨의 겉 레이어",
                        info="겉층이 80% 이상 채워진 부위만 제거합니다. 모자와 장식이 사라진다면 유지를 선택하세요.")
                    n_variations = gr.Radio(
                        choices=[1, 2, 4, 6, 9], value=4,
                        label="Variations",
                    )

                    generate_btn = gr.Button("Generate", variant="primary")

                    gr.Markdown("### Reference image (optional)")
                    reference = gr.Image(label="Reference", type="pil", height=200)
                    ref_scale = gr.Slider(
                        0.1, 1.0, value=0.6, step=0.05,
                        label="Reference strength",
                        info="0.3 subtle / 0.6 balanced / 0.9 strong",
                    )

                    with gr.Accordion("Advanced settings", open=False):
                        sampling = gr.Radio(["nearest", "median"], value="nearest",
                                            label="64×64 sampling")
                        save_raw = gr.Checkbox(label="Keep 768×768 raw PNG", value=False)
                        with gr.Row():
                            seed = gr.Number(label="Base seed", value=0,
                                              precision=0, scale=3)
                            random_seed_btn = gr.Button("Random", scale=1)
                        gr.Markdown(
                            "<sub>Variations use base, base+1, base+2, … "
                            "(different seeds → different designs)</sub>"
                        )
                        steps = gr.Slider(15, 60, value=28, step=1,
                                           label="Diffusion steps")
                        guidance = gr.Slider(3.0, 12.0, value=7.0, step=0.5,
                                              label="Guidance scale")
                        quantize = gr.Slider(0, 64, value=32, step=4,
                                              label="Quantize colors (0 = off)")
                        symmetry = gr.Slider(0.0, 1.0, value=0.6, step=0.05,
                                              label="Symmetry strength")
                        negative = gr.Textbox(
                            label="Negative prompt",
                            value=DEFAULT_NEGATIVE,
                            lines=2,
                        )

                # RIGHT: results
                with gr.Column(scale=2):
                    with gr.Row():
                        with gr.Column(scale=3):
                            gallery = gr.Gallery(
                                label="Results (click tile to view in 3D → "
                                      "switch to Edit tab to pixel-edit)",
                                columns=3, rows=3, object_fit="contain",
                                height=420, allow_preview=True,
                            )
                        with gr.Column(scale=2):
                            viewer_3d = gr.HTML(label="3D preview",
                                                 value=_empty_3d_html())
                    info = gr.Textbox(label="Info", interactive=False, lines=3)

        # ============================================================
        # TAB 2: Edit
        # ============================================================
        with gr.Tab("Edit"):
            gr.Markdown(
                "Pick a skin from the **Generate** tab gallery — it loads here "
                "automatically (upscaled 8× for pixel-level editing). Paint, then "
                "click **Save** to render the final 64×64 skin."
            )
            with gr.Row():
                with gr.Column(scale=3):
                    editor = gr.ImageEditor(
                        label="Canvas (512×512, paints at 8 px/raw pixel)",
                        type="pil",
                        sources=["upload", "clipboard"],
                        transforms=[],
                        brush=gr.Brush(
                            default_size=8,
                            colors=["#000000", "#ffffff", "#7f3f1a",
                                     "#c08060", "#ffd700", "#ff5050",
                                     "#3070ff", "#30c050", "#a050d0"],
                        ),
                        eraser=gr.Eraser(default_size=8),
                        height=560,
                    )
                    save_btn = gr.Button("Save edited skin (downscale to 64×64)",
                                          variant="primary")
                    edit_info = gr.Textbox(label="", interactive=False, lines=2)
                with gr.Column(scale=2):
                    edited_skin_img = gr.Image(label="Result 64×64",
                                                type="pil", height=200)
                    edited_preview = gr.Image(label="In-game preview",
                                               type="pil", height=300)
                    edited_download = gr.File(label="Download skin PNG")

        with gr.Tab("Gepo · 실험"):
            gr.Markdown("영어 설명으로 스킨을 만듭니다. 결과를 클릭하면 검사 탭에 전달됩니다. "
                        "참고 이미지가 있으면 Generate 탭을 사용하세요.")
            gstate = gr.State()
            with gr.Row():
                with gr.Column():
                    gtext = gr.Textbox(label="영어 설명", lines=2,
                                       placeholder="arctic explorer, blue parka, heavy boots")
                    garm = gr.Radio(["classic", "slim"], value="classic", label="팔 형태")
                    gseed = gr.Number(value=42, precision=0, minimum=0, maximum=2147483647, label="시드")
                    gcount = gr.Radio([1, 2, 4], value=2, label="후보 수")
                    gcfg = gr.Slider(1, 6, step=0.5, value=2, label="설명 반영 강도 · 높을수록 채도가 강해질 수 있음")
                    gbutton = gr.Button("Gepo로 생성", variant="primary")
                    gfiles = gr.File(file_count="multiple", label="64×64 PNG")
                with gr.Column(scale=2):
                    ggallery = gr.Gallery(label="후보 선택", format="png", columns=2,
                                          object_fit="contain", height=490, allow_preview=False)
                with gr.Column():
                    gview = gr.HTML(value=_empty_3d_html())

        with gr.Tab("검사 · 보정 · 부위 편집"):
            gr.Markdown("생성 결과를 선택하거나 64×64 PNG를 올리세요. 원본은 유지됩니다. "
                        "후처리와 부위 편집은 각각 입력 스킨에 적용됩니다.")
            with gr.Row():
                with gr.Column():
                    source = gr.Image(type="pil", image_mode="RGBA", format="png",
                                      label="입력 스킨", height=190, sources=["upload"])
                    model = gr.Radio(["classic", "slim"], value="classic", label="팔 형태")
                    palette = gr.Slider(0, 128, value=32, step=1, label="최대 색 수 · 0은 제한 없음")
                    mirror = gr.Slider(0, 1, value=0, step=0.05, label="좌우 대칭 강도")
                    repair_btn = gr.Button("UV · 투명도 · 색상 보정", variant="primary")
                    with gr.Accordion("에이전트가 작성한 JSON으로 부위 편집", open=False):
                        gr.Markdown("선택하지 않은 부위는 잠깁니다. 예시는 Classic 재킷과 소매용입니다.")
                        allowed = gr.CheckboxGroup(list(get_body_parts()),
                            value=["jacket", "left_sleeve", "right_sleeve"], label="수정 허용")
                        ops = gr.Textbox(lines=7, label="수정 명령", value=(
                            Path(__file__).resolve().parents[1] / "examples/jacket.json"
                        ).read_text(encoding="utf-8"))
                        apply_btn = gr.Button("선택한 부위만 편집")
                with gr.Column():
                    flat_preview = gr.Image(type="pil", format="png", label="앞 · 뒤 · 왼쪽 · 오른쪽")
                    texture = gr.Image(type="pil", format="png", image_mode="RGBA",
                                       label="결과", height=124)
                    download = gr.File(label="64×64 PNG 다운로드")
                    blender_file = gr.File(label="Blender용 3D 모델 · GLB")
                    reuse = gr.Button("결과를 다음 입력으로 사용")
                    gr.Markdown("colors 색 수 · base_gaps 기본층 누락 · unused 미사용 영역 잔여 · "
                                "partial_outer 겉 레이어 반투명")
                    report = gr.JSON(label="전후 비교")
                with gr.Column():
                    scene = gr.HTML(label="3D", value=_empty_3d_html())
            for button, mode in ((repair_btn, "repair"), (apply_btn, "edit")):
                button.click(process_skin,
                             inputs=[source, model, palette, mirror, allowed, ops, gr.State(mode)],
                             outputs=[texture, flat_preview, download, report, scene, blender_file])
            reuse.click(lambda x: x, inputs=texture, outputs=source)
            gallery.select(lambda: "classic", inputs=[], outputs=model)
            gallery.select(selected_skin, inputs=[b64_state], outputs=source)
            with gr.Accordion("Blender · 앞뒤 렌더와 프로젝트 파일", open=False):
                gr.Markdown("위의 입력 스킨을 렌더링합니다. 보정본은 먼저 ‘결과를 다음 입력으로 사용’을 누르세요.")
                bbutton = gr.Button("입력 스킨을 Blender로 렌더링")
                with gr.Row():
                    front = gr.Image(label="앞", height=320, format="png")
                    back = gr.Image(label="뒤", height=320, format="png")
                    with gr.Column():
                        project = gr.File(label="Blender 프로젝트")
                        mesh = gr.File(label="GLB 모델")
                bbutton.click(render_blender, [source, model], [front, back, project, mesh],
                              concurrency_limit=1)
            gbutton.click(generate_gepo, [gtext, garm, gseed, gcount, gcfg],
                          [ggallery, gfiles, gstate, gview], concurrency_id="gpu", concurrency_limit=1)
            ggallery.select(choose_gepo, inputs=[gstate], outputs=[source, model, gview])

        panel(SESSION_DIR, get_pipe, b64_state, gstate, prompt, gtext, reference, source, model, variant)
        details_panel(SESSION_DIR, source, model)
        ref_image, ref_info = reference_panel(SESSION_DIR, get_pipe, release_models, VARIANTS, source, model)
        cutout_panel(SESSION_DIR, release_models)
        atelier_panel(SESSION_DIR, release_models)
        pilot_panel(SESSION_DIR, release_models)
        wardrobe_panel(SESSION_DIR, source, model, ref_image, ref_info, release_models)
        front_panel(SESSION_DIR, source, model)

    # ============================================================
    # Event wiring (across tabs)
    # ============================================================
    generate_btn.click(
        generate,
        inputs=[prompt, reference, ref_scale, n_variations, seed,
                steps, guidance, quantize, symmetry, negative, sampling, save_raw, variant, shell],
        outputs=[gallery, info, b64_state, viewer_3d],
        concurrency_id="gpu", concurrency_limit=1,
    )

    # When user clicks a gallery tile: update 3D viewer + populate editor canvas
    gallery.select(
        on_gallery_select,
        inputs=[b64_state],
        outputs=[viewer_3d, editor],
    )

    random_seed_btn.click(randomize_seed, inputs=[], outputs=[seed])

    # Save edited skin → 64×64 + preview + download
    save_btn.click(
        commit_edit,
        inputs=[editor, b64_state],
        outputs=[edited_skin_img, edited_preview, edited_download, edit_info],
    )

    gr.Markdown(
        "<sub>Saved to <code>generated/web_ui_session/</code>. "
        "Tip: upload anime/animal/character art as reference for specific themes.</sub>"
    )


if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=int(os.environ.get("SKIN_PORT", "7860")), inbrowser=True,
                css=CSS)
