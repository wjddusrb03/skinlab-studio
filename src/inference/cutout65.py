"""Local anime foreground extraction. Inference never downloads models or redraws RGB."""

from functools import lru_cache
from threading import Lock
import sys

import numpy as np
from PIL import Image, ImageOps

from scripts.fetch_cutout65 import WEIGHTS, SHA256, verify
from scripts.fetch_pose55 import WEIGHTS as POSE
from src.inference.atelier41 import identify

SIZE = 1024
MODES = ("auto", "force", "off")
_LOCK = Lock()


@lru_cache(maxsize=1)
def _engine():
    if not WEIGHTS.is_file():
        raise RuntimeError(
            "배경 제거 모델이 없습니다. python -m scripts.fetch_cutout65 로 설치하세요."
        )
    verify(WEIGHTS)
    runtime = POSE.parent / "runtime"
    if runtime.is_dir() and str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("ONNX Runtime을 설치하세요. uv sync --locked") from exc
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 5
    opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    try:
        return ort.InferenceSession(str(WEIGHTS), opt, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise RuntimeError("배경 제거 모델을 불러오지 못했습니다.") from exc


def predict(image):
    # Pad to square without stretching, invert using exactly the same extents.
    width, height = image.size
    scale = SIZE / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (SIZE - w) // 2, (SIZE - h) // 2
    tile = np.zeros((1, 3, SIZE, SIZE), dtype=np.float32)
    sample = image.resize((w, h), Image.Resampling.BILINEAR)
    tile[0, :, y : y + h, x : x + w] = (
        np.asarray(sample, dtype=np.float32).transpose(2, 0, 1) / 255.0
    )
    with _LOCK:
        engine = _engine()
        try:
            pred = engine.run(["mask"], {"img": tile})[0]
        except Exception as exc:
            raise RuntimeError("배경 제거 추론에 실패했습니다.") from exc
    if pred.shape != (1, 1, SIZE, SIZE) or not np.isfinite(pred).all():
        raise RuntimeError("배경 제거 모델 출력이 올바르지 않습니다.")
    return np.clip(pred[0, 0, y : y + h, x : x + w], 0, 1)


def extract(image, mode="auto"):
    if mode not in MODES:
        raise ValueError("지원하지 않는 배경 제거 방식입니다.")
    if (
        image is None
        or min(image.size) < 32
        or max(image.size) > 12 * min(image.size)
        or image.width * image.height > 32_000_000
    ):
        raise ValueError("한 사람이 보이는 32메가픽셀 이내의 원화를 선택하세요.")
    art = ImageOps.exif_transpose(image).convert("RGBA")
    alpha = np.asarray(art.getchannel("A"))
    if not np.any(alpha > 24):
        raise ValueError("원화 전체가 투명합니다.")
    info = dict(mode=mode, source=identify(art), size=list(art.size), warning=None)

    def result(out, strategy, warning=None):
        a = np.asarray(out.getchannel("A"))
        return out, dict(
            info,
            strategy=strategy,
            warning=warning,
            output=identify(out),
            fraction=round(float((a > 127).mean()), 6),
        )

    if mode == "off":
        return result(art, "off")
    if mode == "auto" and (alpha < 32).mean() > 0.03:
        return result(art, "alpha")
    rgb = Image.new("RGB", art.size, "white")
    rgb.paste(art, mask=art.getchannel("A"))
    prob = predict(rgb)
    mask = prob >= 0.5
    yy, xx = np.nonzero(mask)
    ratio = float(mask.mean())
    info.update(model="skytnt/anime-seg", sha256=SHA256, coverage=round(ratio, 6))
    if not 0.02 <= ratio <= 0.96 or len(yy) < 32 or min(np.ptp(xx), np.ptp(yy)) < 6:
        return result(art, "fallback", "인물 영역을 확정하지 못해 원본을 사용했습니다.")
    uncertain = float(((prob > 0.15) & (prob < 0.85)).sum() / max(1, len(yy)))
    info["uncertain"] = round(uncertain, 5)
    if uncertain > 0.48:
        return result(art, "fallback", "경계가 불확실해 원본을 사용했습니다.")
    m = np.clip((prob - 0.13) / 0.74, 0, 1)
    matte = Image.fromarray(np.rint(m * 255).astype("uint8")).resize(
        art.size, Image.Resampling.BILINEAR
    )
    data = np.minimum(alpha, np.asarray(matte))
    if (data > 127).mean() < 0.02:
        return result(art, "fallback", "남은 영역이 너무 작아 원본을 사용했습니다.")
    out = art.copy()
    out.putalpha(Image.fromarray(data))
    return result(
        out, "isnet", "머리카락과 소품의 경계를 확인하세요." if uncertain > 0.16 else None
    )
