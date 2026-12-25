"""One-time installation. No requests at runtime. Apache-2.0, skytnt/anime-seg."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints/cutout65/isnetis.onnx"
REVISION = "493cb60893f47441b26ec4fb9a306bce9e342982"
URL = f"https://huggingface.co/skytnt/anime-seg/resolve/{REVISION}/isnetis.onnx"
SHA256 = "f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99"
SIZE = 176069933


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError("배경 제거 모델 크기가 다릅니다.")
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("배경 제거 모델 해시가 다릅니다.")


def install():
    import requests

    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if not WEIGHTS.exists():
        with requests.get(URL, stream=True, timeout=(12, 90)) as r:
            r.raise_for_status()
            with NamedTemporaryFile(dir=WEIGHTS.parent, delete=False) as f:
                path = Path(f.name)
                try:
                    for data in r.iter_content(1024 * 1024):
                        if f.tell() + len(data) > SIZE:
                            raise ValueError("Unexpected file length")
                        f.write(data)
                    f.close()
                    verify(path)
                    path.rename(WEIGHTS)
                finally:
                    f.close()
                    path.unlink(missing_ok=True)
    verify(WEIGHTS)
    print(WEIGHTS.name, SIZE, "verified")


if __name__ == "__main__":
    install()
