"""Replay raw captures using a separate checkout for the original pipeline."""

import argparse
import base64
import csv
import html
import io
import json
import statistics
import subprocess
import sys
from pathlib import Path

from PIL import Image

from src.data.skin_render import render_montage
from src.inference.finish import audit, decode_atlas, finish_skin

LEGACY = """
from pathlib import Path
from PIL import Image
from src.training.preprocess import apply_uv_mask, downscale_from_inference
from src.inference.quantize import quantize_skin
from src.inference.symmetry import enforce_symmetry
import sys
for p in Path(sys.argv[1]).glob("*.png"):
    im = apply_uv_mask(downscale_from_inference(Image.open(p)))
    enforce_symmetry(quantize_skin(im, 32), strength=.6).save(Path(sys.argv[2])/p.name)
"""


def preview(image):
    stream = io.BytesIO()
    render_montage(image, scale=1, gap=3).save(stream, "PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy-dir", required=True, type=Path, help="Trusted checkout of ca32899"
    )
    parser.add_argument("--capture", type=Path, default=Path("eval/capture"))
    parser.add_argument("--out", type=Path, default=Path("eval/comparison"))
    args = parser.parse_args()
    variants = {
        "legacy": "기존",
        "nearest": "보정",
        "asymmetric": "대칭 끄기",
        "median": "중앙값 축소",
    }
    paths = sorted(args.capture.glob("*.png"))
    if not paths:
        parser.error("No raw PNGs. Run scripts.capture_pa first.")
    if args.legacy_dir.resolve() == Path.cwd().resolve():
        parser.error("Use the original checkout for --legacy-dir")
    for key in variants:
        (args.out / key).mkdir(exist_ok=True, parents=True)
    # -E makes the legacy process ignore PYTHONPATH from the new checkout.
    subprocess.run(
        [
            sys.executable,
            "-E",
            "-B",
            "-c",
            LEGACY,
            str(args.capture.resolve()),
            str((args.out / "legacy").resolve()),
        ],
        cwd=args.legacy_dir,
        check=True,
    )
    rows, blocks, times, memory = [], [], [], []
    for path in paths:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        times.append(info["seconds"])
        memory.append(info["peak_mib"])
        name = html.escape(path.stem, quote=True)
        prompt = html.escape(info["prompt"].split(", ", 1)[-1])
        blocks.append(f"<section><h3>{name}　{prompt}</h3><div>")
        with Image.open(path) as raw:
            for key, label in variants.items():
                dst = args.out / key / path.name
                if key == "legacy":
                    im = Image.open(dst).convert("RGBA")
                else:
                    decoded = decode_atlas(raw, sampling="median" if key == "median" else "nearest")
                    im = finish_skin(decoded, symmetry=0 if key == "asymmetric" else 0.6)
                    im.save(dst)
                metrics = audit(im)
                rows.append({"sample": path.stem, "mode": key, **metrics})
                texture = base64.b64encode(dst.read_bytes()).decode("ascii")
                blocks.append(
                    f'<figure><b>{label}</b><img alt="{label} {name}" '
                    f'src="data:image/png;base64,{preview(im)}">'
                    f"{metrics['colors']}색 · 기본층 누락 {metrics['base_gaps']} · "
                    f"잔여 {metrics['unused']}<br>"
                    f'<a href="data:image/png;base64,{texture}" download="{name}_{key}.png">'
                    '스킨 PNG 저장</a></figure>'
                )
        blocks.append("</div></section>")
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for key in variants:
        group = [r for r in rows if r["mode"] == key]
        summary[key] = {
            metric: sum(r[metric] > (32 if metric == "colors" else 0) for r in group)
            for metric in ("colors", "base_gaps", "unused", "partial_outer")
        }
        print(key, summary[key])
    speed = f"생성 시간 중앙값 {statistics.median(times):.2f}초 · PyTorch 할당 메모리 최대 {max(memory):,.0f} MiB"
    print(speed)
    page = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>스킨 생성기 · 후처리 비교</title>
<style>body{margin:3%;color:#17323a;font:15px/1.65 'Malgun Gothic',sans-serif}
section{border-top:1px solid #cdd7d9;padding-bottom:24px;break-inside:avoid}
h1{letter-spacing:-1px}div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,248px),1fr));gap:16px}
figure{margin:0;font-size:13px}img{display:block;width:100%;image-rendering:pixelated;background:#e6edee;
padding:12px 0;margin:6px 0}b{color:#0d6958}p{max-width:900px}small{color:#536970}a{color:#0d6958}td,th{padding:6px 12px;border-bottom:1px solid #d4dfdf;text-align:right}table{font-size:14px;border-collapse:collapse}</style>
<h1>같은 원본으로 비교한 네 가지 후처리</h1>"""
    page += f"<p>pa_v2 원본 {len(paths)}개 · Classic · 768×768 → 64×64<br>{speed}</p>"
    page += """<p>각 칸은 앞, 뒤, 왼쪽, 오른쪽 순서입니다. 보정은 대칭 0.6 적용 후 최대 32색으로
제한합니다. 대칭 끄기와 중앙값 축소는 보정에서 한 가지 설정씩 바꾼 결과입니다.</p>
<p><small>색 수는 유효 영역의 α &gt; 0 기준입니다. 기본층 누락은 α &lt; 255인 기본 픽셀,
잔여는 미사용 좌표에 남은 픽셀 수입니다. 얼굴과 의상, 옆면 연결도 함께 비교하세요.</small></p>"""
    page += "<table><tr><th>처리 방식</th><th>32색 초과</th><th>기본층 누락</th><th>미사용 잔여</th></tr>"
    for key, label in variants.items():
        counts = summary[key]
        page += f"<tr><td>{label}</td>" + "".join(
            f"<td>{counts[m]} / {len(paths)}</td>" for m in ("colors", "base_gaps", "unused")
        ) + "</tr>"
    page += "</table><p>표는 해당 문제가 한 픽셀 이상 있는 파일 개수입니다. 아래에서 원하는 스킨을 저장할 수 있습니다.</p>"
    (args.out / "comparison.html").write_text(page + "".join(blocks) + "</html>", encoding="utf-8")


if __name__ == "__main__":
    main()
