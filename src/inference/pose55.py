"""DWPose whole-body inference for a single, already segmented person.

The 133-point COCO-WholeBody layout has anatomical left/right shoulders
5/6, elbows 7/8, wrists 9/10, and the two 21-point hands starting at 91.
"""

from functools import lru_cache
import hashlib
import sys
import numpy as np
from PIL import Image
from scripts.fetch_pose55 import WEIGHTS, SHA256
from src.inference.reference import subject


@lru_cache(maxsize=1)
def session():
    path = WEIGHTS.parent / "runtime"
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise RuntimeError("ONNX Runtime 설치를 확인하세요. uv sync --locked") from e
    if not WEIGHTS.is_file() or hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError(
            "DWPose 가중치가 없거나 잘못되었습니다. scripts.fetch_pose55를 실행하세요."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(WEIGHTS), sess_options=opts, providers=["CPUExecutionProvider"])


def detect(image):
    pic, _ = subject(image)
    scale = min(288 / pic.width, 384 / pic.height) / 1.18
    w, h = round(pic.width * scale), round(pic.height * scale)
    if min(w, h) < 12:
        return {}
    x0, y0 = (288 - w) // 2, (384 - h) // 2
    tile = Image.new("RGB", (288, 384), "white")
    tile.paste(pic.convert("RGB").resize((w, h), Image.Resampling.BICUBIC), (x0, y0))
    frames = np.asarray(tile, np.float32)
    pair = np.stack((frames, frames[:, ::-1]))
    batch = (pair - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    sx, sy = session().run(
        None, {"input": np.ascontiguousarray(batch.transpose(0, 3, 1, 2), np.float32)}
    )
    if sx.shape != (2, 133, 576) or sy.shape != (2, 133, 768):
        raise RuntimeError("Unexpected DWPose output")
    scores = np.minimum(sx.max(axis=2), sy.max(axis=2))
    px = sx.argmax(axis=2) / 2.0
    px[1] = 287 - px[1]
    points = np.stack(
        ((px - x0) * pic.width / w, (sy.argmax(axis=2) * 0.5 - y0) * pic.height / h), axis=2
    )
    out = {}
    for side, i in [("left", 0), ("right", 1)]:

        def indices(j):
            return [5 + j, 7 + j, 9 + j, *range(91 + j * 21, 112 + j * 21)]

        a, b = indices(i), indices(1 - i)
        p, q = points[0, a], points[1, b]
        u, v = scores[0, a].clip(0.001), scores[1, b].clip(0.001)
        center = (p * u[:, None] + q * v[:, None]) / (u + v)[:, None]
        out[side] = (
            np.column_stack((center, np.minimum(u, v), np.linalg.norm(p - q, axis=1)))
            .round(3)
            .tolist()
        )
    return dict(size=list(pic.size), joints=out)
