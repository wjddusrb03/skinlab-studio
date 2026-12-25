"""Replay common 64x64 postprocessing and compare four pa adapters on Blender renders."""

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.compare_gepo import png, preview
from src.data.skin_format import uv_masks
from src.data.skin_glb import export_glb
from src.inference.finish import decode_atlas, finish_skin, audit, filter_shells
from src.inference.review import Reviewer, VIEW_WEIGHTS, inspect_pixels
from src.inference.studio import blender_job, read_pair

KEYS = ("v2", "v3", "v4", "v5")
SETTINGS = (
    "prompt",
    "seed",
    "width",
    "height",
    "num_inference_steps",
    "guidance_scale",
    "negative_prompt",
)


def prepare(args):
    dest = args.out
    for folder in ("png", "models"):
        (dest / folder).mkdir(parents=True, exist_ok=True)
    cases = []
    valid, base = uv_masks("classic")
    outer = valid & ~base
    for path in sorted(args.source.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec["seed"] not in args.seeds:
            continue
        for version in args.versions:
            source = path if version == "v2" else args.variants / version / path.name
            info = json.loads(source.read_text(encoding="utf-8"))
            if any(info[k] != rec[k] for k in SETTINGS) or info.get("version", "v2") != version:
                raise ValueError(f"Unmatched {source}")
            name = f"{path.stem}_{version}"
            with Image.open(source.with_suffix(".png")) as raw:
                decoded = decode_atlas(raw)
                skin = finish_skin(
                    filter_shells(decoded, policy=args.policy), colors=32, symmetry=0.6
                )
            report = audit(skin)
            if report["base_gaps"] or report["unused"]:
                raise ValueError(f"Invalid skin {name}")
            glb = dest / "models" / (name + ".glb")
            data = export_glb(skin)
            if glb.exists() and glb.read_bytes() != data:
                raise ValueError("Stale output, specify a new --out")
            glb.write_bytes(data)
            skin.save(dest / "png" / (name + ".png"))
            edges = inspect_pixels(skin, "classic")
            cases.append(
                dict(
                    name=name,
                    version=version,
                    seed=rec["seed"],
                    prompt=rec["prompt"].removeprefix("mcskin_v1, "),
                    raw_gaps=audit(decoded)["base_gaps"],
                    flat_face=edges["face"] < 0.04,
                    outer_pixels=int((np.asarray(skin)[:, :, 3][outer] > 0).sum()),
                    fingerprint=hashlib.sha256(skin.tobytes()).hexdigest(),
                )
            )
    if not cases:
        raise ValueError("No matching captures")
    blender_job(dest / "models", dest / "renders", batch=True)
    return cases


def render_report(dest, rows, stats, policy):
    page = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>스킨 비교 · pa_v2 ~ pa_v5</title>
<style>
body{font:15px/1.6 system-ui,sans-serif;background:#f3f5f7;color:#142d3c;margin:auto;max-width:1220px;padding:3%}
h1{font-size:clamp(24px,4vw,38px);letter-spacing:-1.6px;margin:4px 0}h2{font-size:19px;margin:32px 0 8px}
small{color:#026b63;font-weight:650;letter-spacing:2px}p{color:#425565;margin:8px 0}
section{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
article,table{background:white;border-radius:10px;padding:10px;border:1px solid #dce1e7}
article.best{border-color:#148273;background:#e3f5ef}img{width:50%;display:block;background:#dce5eb}
div{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;margin:6px 0}
table{width:100%;text-align:right;font-variant-numeric:tabular-nums;margin:20px 0 8px}th,td{padding:6px;border-bottom:1px solid #e5e9eb}
th:first-child,td:first-child{text-align:left}a{color:#106458;text-underline-offset:3px}nav{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}nav a{padding:4px 10px;background:white}
@media(max-width:850px){section{grid-template-columns:repeat(2,minmax(0,1fr))}table{font-size:12px;padding:0}th,td{padding:5px}article{font-size:13px}}
</style><small>SKIN LAB　 /　 2.3</small><h1>같은 설명으로 비교한 네 모델</h1>
<p>같은 시드, 768×768 생성, 28단계, 강도 7로 만든 Classic 스킨입니다. 최종 PNG에 32색과 좌우 대칭 강도 0.6을 적용하고 Blender로 앞뒤를 렌더링했습니다.</p>
<table><tr><th>모델</th><th>평균 유사도</th><th>설명 검색 성공</th><th>조건별 최고점</th><th>단색에 가까운 얼굴</th></tr>"""
    label = {"preserve": "유지", "auto": "과도한 겉층 제거", "base": "기본층만"}[policy]
    page = page.replace("같은 설명으로 비교한 네 모델", f"네 모델 비교 · {label}")
    for v, m in stats.items():
        page += f"<tr><td>pa_{v}</td><td>{m['avg']:.4f}</td><td>{m['hits']} / {m['n']}</td><td>{m['win']}</td><td>{m['flat']}</td></tr>"
    page += """</table><p>설명 검색은 각 스킨과 가장 가까운 문장을 전체 설명 중에서 고르는 실험입니다. 초록색은 같은 조건에서 CLIP 유사도가 가장 높은 후보입니다. 점수에는 색과 주제도 반영되므로 눈과 옷의 경계, 뒷모습을 직접 비교하세요.</p>
<p>겉층 수치는 보이는 겉 레이어 픽셀의 개수입니다. 얼굴 정면에서 명암 또는 색상 차이가 뚜렷한 이웃 쌍이 4% 미만이면 단색에 가깝다고 표시합니다. 한정된 표본에 대한 비교이며 사람의 선호는 평가하지 않았습니다.</p><nav>"""
    for i, r in enumerate(rows[::4], 1):
        page += f'<a href="#s{i}">{i:02}</a>'
    page += "</nav>"
    for j in range(0, len(rows), 4):
        group = rows[j : j + 4]
        ix = j // 4 + 1
        page += f'<h2 id="s{ix}">{ix:02}　{html.escape(group[0]["prompt"])}</h2><p>시드 {group[0]["seed"]}</p><section>'
        for row in group:
            name = row["name"]
            views = "".join(
                f'<img alt="{v}" loading="lazy" src="{preview(dest / "renders" / name / (v + ".png"))}">'
                for v in ("front", "back")
            )
            tag = "best" if row["top"] else ""
            page += f'<article class="{tag}"><div><b>pa_{row["version"]}</b><span>{row["score"]:.4f}</span></div><div>{views}</div><div>겉층 {row["outer_pixels"]} px<a download="{name}.png" href="{png(dest / "png" / (name + ".png"))}">PNG 저장</a></div></article>'
        page += "</section>"
    (dest / "comparison.html").write_text(page + "</html>", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("eval/capture"))
    ap.add_argument("--variants", type=Path, default=Path("eval/variants"))
    ap.add_argument("--out", type=Path, default=Path("eval/pa23"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--policy", choices=["preserve", "base", "auto"], default="preserve")
    ap.add_argument("--versions", choices=KEYS, nargs="+", default=KEYS)
    args = ap.parse_args()
    rows = prepare(args)
    prompts = list(dict.fromkeys(r["prompt"] for r in rows))
    images = [im for r in rows for im in read_pair(args.out / "renders" / r["name"])]
    vec, text = Reviewer().encode(images, prompts)
    scores = np.average(vec.reshape(len(rows), 2, -1) @ text.T, axis=1, weights=VIEW_WEIGHTS)
    for row, sims in zip(rows, scores, strict=True):
        row.update(
            score=float(sims[prompts.index(row["prompt"])]),
            hit=prompts[int(sims.argmax())] == row["prompt"],
            top=False,
        )
    width = len(args.versions)
    for i in range(0, len(rows), width):
        group = rows[i : i + width]
        max(group, key=lambda r: r["score"])["top"] = True
    stats = {}
    for v in args.versions:
        group = [r for r in rows if r["version"] == v]
        stats[v] = dict(
            avg=float(np.mean([r["score"] for r in group])),
            hits=sum(r["hit"] for r in group),
            win=sum(r["top"] for r in group),
            flat=sum(r["flat_face"] for r in group),
            n=len(group),
        )
    print(stats)
    with (args.out / "scores.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if width == 4:
        render_report(args.out, rows, stats, args.policy)


if __name__ == "__main__":
    main()
