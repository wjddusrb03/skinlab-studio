"""Fetch only the pinned DWPose weights. Inference is entirely offline."""

from pathlib import Path
import requests
import hashlib

WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints/pose55/dw-ll_ucoco_384.onnx"
SHA256 = "724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843"
URL = "https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx"

if __name__ == "__main__":
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if not WEIGHTS.exists():
        with requests.get(URL, stream=True, timeout=70) as response:
            if not response.ok:
                raise RuntimeError(response.status_code)
            part = WEIGHTS.with_suffix(".download")
            digest = hashlib.sha256()
            with part.open("wb") as out:
                for b in response.iter_content(chunk_size=1024 * 1024):
                    digest.update(b)
                    out.write(b)
                    if out.tell() > 140000000:
                        raise ValueError("Unexpected size")
        if digest.hexdigest() != SHA256:
            raise ValueError("Unexpected weights")
        part.rename(WEIGHTS)
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Model mismatch")
    print(WEIGHTS.name, WEIGHTS.stat().st_size, "verified")
