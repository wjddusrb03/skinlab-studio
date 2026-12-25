"""Offline gallery bundled with each run. No scripts or remote resources."""

from html import escape

LABELS = {"head": "머리", "coat": "상의와 팔", "legs": "하의와 신발"}
COLORS = {
    "hair": "머리카락",
    "face": "얼굴",
    "top": "상의",
    "inner": "안쪽 옷",
    "bottom": "하의",
    "shoes": "신발",
    "hat": "모자",
    "knee": "무릎",
    "stockings": "양말·스타킹",
}
STYLE = """
*{box-sizing:border-box}
body{background:#f7f6f2;color:#183736;font:16px/1.6 system-ui,sans-serif;margin:0;word-break:keep-all}
main{max-width:1080px;margin:auto;padding:4vw}
h1,h2{line-height:1.25;letter-spacing:-.04em;margin:8px 0 16px}
h1{font-size:clamp(32px,5vw,56px)}
h2{font-size:23px;margin-top:38px}
small{display:block;font-size:13px;color:#546361}
label,strong{font-size:13px;letter-spacing:.08em;font-weight:700}
.hero,.grid,.pair,.palette{display:grid;gap:14px}
.hero{grid-template-columns:1fr 1.5fr;align-items:center}
.pair,.grid{grid-template-columns:repeat(2,minmax(0,1fr))}
.pair{background:#e6ece8;border-radius:12px;gap:0}
img{display:block;width:100%;height:auto}
.palette{grid-template-columns:repeat(3,1fr);gap:8px;margin:22px 0}
i{display:block;border-radius:5px;height:18px}
a{color:#126556;text-underline-offset:4px}
.primary{display:inline-block;background:#145d50;color:white;padding:10px 18px;border-radius:8px;text-decoration:none;margin:6px 0}
article{background:white;padding:14px;border-radius:16px;border:2px solid transparent}
article.chosen{border-color:#167364}
b{float:right;color:#146355}
article .pair{margin:10px 0}
article small{margin:5px 0}
@media(max-width:680px){.hero,.grid{grid-template-columns:1fr}main{padding:22px}}
"""


def pair(path):
    return f'<div class="pair"><img alt="앞면" src="{path}/front.png"><img alt="뒷면" src="{path}/back.png"></div>'


def card(step, row):
    i = row["index"]
    stage = escape(step["stage"])
    chosen = i == step["order"][0]
    method = row["method"]
    if method == "keep":
        title = "이전 결과"
    elif method.startswith("inpaint"):
        title = "AI 부분 재생성"
    elif method.startswith("from-"):
        title = "다른 후보에서 복사"
    elif method.startswith(("regression-", "flow-")):
        model, source = method.split("-", 1)
        title = "정면 복원" if model == "regression" else "무늬 변형"
        title += " · 도안" if source.startswith("preset-") else " · SDXL"
    elif method.startswith("preset"):
        title = "원화 색상과 픽셀 도안"
    else:
        title = escape(method.upper())
    local = " &nbsp; ".join(f"{LABELS[name]} {value:.3f}" for name, value in row["local"].items())
    change = f" · {row['changed']}픽셀 변경" if row["changed"] else ""
    return f"""<article class="{"chosen" if chosen else ""}">
    <b>{"선택 · " if chosen else ""}{row["fit"]:.4f}</b>
    <strong>{i + 1} &nbsp; {title}</strong>
    {pair(f"{stage}/renders/{i}")}
    <small>{local}</small>
    <a href="{stage}/{i}.png" download>이 버전 PNG</a>{change}</article>"""


def render_report(history):
    sections = []
    for n, step in enumerate(history["steps"]):
        title = f"{n}차 수정 · {LABELS[step['region']]}" if n else "처음 만든 후보"
        cards = "".join(card(step, row) for row in step["rows"])
        sections.append(f'<h2>{title}</h2><section class="grid">{cards}</section>')
    finishes = ""
    if history.get("finishes"):
        cards = []
        for key, label in (("regression", "정면 복원"), ("flow", "무늬 변형")):
            if key in history["finishes"]:
                cards.append(f"""<article><strong>{label}</strong>{pair(f"finishes/renders/{key}")}
                <a download href="finishes/{key}.png">PNG</a> · <a href="finishes/models/{key}.glb">GLB</a> ·
                <a href="finishes/renders/{key}/skin.blend">Blender</a></article>""")
        finishes = (
            '<h2>완성본 비교</h2><p>위의 추천 스킨을 동일한 강도로 보정한 결과입니다.</p><section class="grid">'
            + "".join(cards)
            + "</section>"
        )
    chips = "".join(
        f'<div><i style="background:{escape(value)}"></i><small>{COLORS[k]} {escape(value)}</small></div>'
        for k, value in history["colors"].items()
    )
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>스킨 작업 기록 · 2.7</title><style>{STYLE}</style>
<main><section class="hero"><div><strong>SKIN STUDIO &nbsp; / &nbsp; 2.7</strong>
<h1>추천 스킨</h1>
<small>{history["arm"].title()} · 64 × 64 · {escape(history["variant"])} · 시드 {history["seed"]}</small>
<div class="palette">{chips}</div>
<a class="primary" href="skin.png" download>게임용 PNG 받기</a>
<p><a href="skin.glb" download>3D 모델</a> &nbsp; <a href="project/skin.blend" download>Blender 프로젝트</a> &nbsp; <a href="history.json">상세 기록</a></p></div>
{pair("project")}</section>{finishes}
<p>초록색 테두리는 각 단계의 추천 결과입니다. 원하는 후보의 PNG를 직접 선택해도 됩니다.
점수는 같은 원화를 기준으로 구도, 설명, 부위별 색과 모양을 비교한 값입니다. 미세한 차이는 눈으로 확인해 주세요.</p>
{"".join(sections)}</main></html>"""
