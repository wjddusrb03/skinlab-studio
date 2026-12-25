"""Optional Classic design panel, isolated from the existing diffusion workflow."""

import json
import uuid

import gradio as gr

from scripts.review_ui import get_reviewer
from src.inference.atelier41 import VIEWS, parse
from src.inference.atelier64 import export, inspect_design
from src.inference.auto42 import read_design as read42
from src.inference.auto43 import read_design as read43
from src.inference.auto44 import read_design as read44
from src.inference.auto45 import read_design as read45
from src.inference.auto46 import read_design as read46
from src.inference.auto47 import read_design as read47
from src.inference.auto48 import read_design as read48
from src.inference.auto49 import read_design as read49
from src.inference.auto50 import read_design as read50
from src.inference.auto51 import read_design as read51
from src.inference.auto52 import read_design as read52
from src.inference.auto53 import read_design as read53
from src.inference.auto64 import read_design as read64
from src.inference.auto63 import read_design as read63
from src.inference.auto62 import read_design as read62
from src.inference.auto61 import read_design as read61
from src.inference.auto60 import read_design as read60
from src.inference.auto59 import read_design as read59
from src.inference.auto58 import read_design as read58
from src.inference.auto57 import read_design as read57
from src.inference.auto56 import read_design as read56
from src.inference.auto55 import read_design as read55
from src.inference.auto54 import read_design as read54
from src.inference.stitch42 import BADGES, FRINGES
from src.inference.tailoring import CHOICES

LABELS = ("앞", "뒤", "왼쪽", "오른쪽")
DEFAULT_READER = "5.0"


def select_reader(version):
    if isinstance(version, bool):
        version = "4.3" if version else "4.2"
    choices = {
        "4.2": read42,
        "4.3": read43,
        "4.4": read44,
        "4.5": read45,
        "4.6": read46,
        "4.7": read47,
        "4.8": read48,
        "4.9": read49,
        "5.0": read50,
        "5.1": read51,
        "5.2": read52,
        "5.3": read53,
        "6.4": read64,
        "6.3": read63,
        "6.2": read62,
        "6.1": read61,
        "6.0": read60,
        "5.9": read59,
        "5.8": read58,
        "5.7": read57,
        "5.6": read56,
        "5.5": read55,
        "5.4": read54,
    }
    if version not in choices:
        raise ValueError("판독 버전을 선택하세요.")
    return choices[version]


def panel(session, release):
    def run(image, text, state, *, automatic=False, save=False, version=DEFAULT_READER):
        try:
            if automatic:
                if image is None:
                    raise ValueError("한 명이 보이는 원화를 먼저 올려 주세요.")
                release()
                reader = select_reader(version)
                design, evidence = reader(image, get_reviewer())
            else:
                design, evidence = parse(text), None
            if save and not automatic:
                preview = gr.skip()
            else:
                preview, state = inspect_design(design, image, evidence)
            files = [[], None, None]
            if save:
                dest = export(session / ("classic_" + uuid.uuid4().hex), design, state, image)
                views = [
                    (str(dest / "views" / (v + ".png")), k)
                    for v, k in zip(VIEWS, LABELS, strict=True)
                ]
                files = [views, str(dest / "skin.png"), str(dest / "result.zip")]
            record = state.get("analysis") or {}
            message = "64 × 64 Classic · 기본 레이어, UV, 손, 턱 검사 통과"
            if record.get("reader") in {
                "4.3",
                "4.4",
                "4.5",
                "4.6",
                "4.7",
                "4.8",
                "4.9",
                "5.0",
                "5.1",
                "5.2",
                "6.4",
                "6.3",
                "6.2",
                "6.1",
                "6.0",
                "5.9",
                "5.8",
                "5.7",
                "5.6",
                "5.5",
                "5.4",
                "5.3",
            }:
                message += f"\n{record['reader']} 의상 판독 적용"
                changes = record.get("revisions", {})
                if "outer" in changes:
                    old, new = changes["outer"]
                    message += (
                        f" · 겉옷 {old} → {new} (겹쳐 입은 옷은 안쪽 색이 선택될 수 있습니다)"
                    )
                if "legs" in changes:
                    message += " · 하의 형태 변경"
                current = record["reader"] in {"4.5", "4.6", "4.7"}
                delta = record.get("changes" + record["reader"].replace(".", ""), {})
                if record["reader"] in (
                    "4.6",
                    "4.7",
                    "4.8",
                    "4.9",
                    "5.0",
                    "5.1",
                    "5.2",
                    "5.3",
                    "6.4",
                    "6.3",
                    "6.2",
                    "6.1",
                    "6.0",
                    "5.9",
                    "5.8",
                    "5.7",
                    "5.6",
                    "5.5",
                    "5.4",
                ):
                    message += (
                        "\n목·몸통·양팔·겉옷·안쪽 옷 분석 완료"
                        if record.get("local46")
                        else "\n부위별 분석 보류 · 전체 원화 기준"
                    )
                if record["reader"] in (
                    "4.7",
                    "4.8",
                    "4.9",
                    "5.0",
                    "5.1",
                    "5.2",
                    "5.3",
                    "5.4",
                    "6.4",
                    "6.3",
                    "6.2",
                    "6.1",
                    "6.0",
                    "5.9",
                    "5.8",
                    "5.7",
                    "5.6",
                    "5.5",
                ):
                    m = record.get("local47", {})
                    if "face" in m:
                        message += "\n얼굴 주변 색상과 좌우 소매·손목 대조 완료"
                    if "neck_span" in m:
                        message += " · 목 장식 폭 확인"
                if record.get("local48"):
                    message += "\n얼굴과 눈 주변을 확대해 안경 확인"
                if record.get("local50"):
                    details = record["local50"]
                    action = (
                        "원화에서 다시 선택" if details["hair"].get("accept") else "기존 색 유지"
                    )
                    message += f"\n머리색 {design['hair']} · {action}"
                    if details["blindfold"]:
                        message += "\n눈을 가로지르는 안대를 확인했습니다."
                    if "tie" in delta and design.get("tie"):
                        message += f"\n옷깃에서 넥타이 색 {design['tie']}을 확인했습니다."
                if record.get("local51"):
                    detail = record["local51"]
                    if "left" in detail:
                        message += "\n양팔의 피부색 연속 구간과 옷감 대조 완료"
                    if detail["hood"]:
                        message += " · 후드 끈 반영"
                if record.get("local52"):
                    detail = record["local52"]
                    if detail.get("scores"):
                        message += "\n옷깃과 가슴, 양팔을 확대해 확인했습니다."
                    if detail["collar"]["action"] == "bow":
                        message += " · 목 리본 반영"
                if record.get("visible49"):
                    parts = record["visible49"]
                    if record["local49"]["upper"]:
                        message += "\n어깨와 옷깃을 따로 확인했습니다."
                    if parts["length"] == "estimated":
                        message += (
                            "\n소매 길이는 추정입니다. 팔꿈치가 보이는 원화에서 더 정확합니다."
                        )
                    message += f"\n상의 주색 {design['outer']} · 보조색 후보 {parts['secondary'] or '없음'}"
                if delta:
                    fields = {
                        "hair": "머리색",
                        "scarf": "스카프",
                        "accent": "강조색",
                        "outer": "겉옷",
                        "inner": "안쪽 옷",
                        "tie": "넥타이",
                        "top": "상의 형태",
                        "sleeve": "소매",
                        "arm_length": "소매 길이",
                        "bow": "리본",
                        "wear": "얼굴·머리 장식",
                        "band_ink": "안대 색",
                        "badge": "패치 위치",
                        "badge_ink": "패치 색",
                        "glove_ink": "장갑 색",
                        "cuff": "팔 마감",
                        "updo": "묶은 머리",
                        "sailor": "세일러 스카프",
                        "compact": "나비넥타이",
                        "glove": "장갑 길이",
                        "rolled": "소매 접기",
                        "bare": "민소매",
                        "version": "설계 형식",
                        "legs": "하의 형태",
                        "cloth": "하의 색",
                        "long_skirt": "긴 치마",
                        "tights": "스타킹",
                    }
                    prior = (
                        "6.3" if record["reader"] == "6.4" else "6.2" if record["reader"] == "6.3" else "6.1" if record["reader"] == "6.2" else "6.0" if record["reader"] == "6.1" else "5.9"
                        if record["reader"] == "6.0"
                        else "5.8"
                        if record["reader"] == "5.9"
                        else "5.7"
                        if record["reader"] == "5.8"
                        else "5.6"
                        if record["reader"] == "5.7"
                        else "5.5"
                        if record["reader"] == "5.6"
                        else "5.4"
                        if record["reader"] == "5.5"
                        else "5.3"
                        if record["reader"] == "5.4"
                        else "5.2"
                        if record["reader"] == "5.3"
                        else "5.1"
                        if record["reader"] == "5.2"
                        else "5.0"
                        if record["reader"] == "5.1"
                        else "4.9"
                        if record["reader"] == "5.0"
                        else "4.7"
                        if record["reader"] in ("4.8", "4.9")
                        else ("4.4" if current else "4.3")
                    )
                    message += f"\n{prior} 대비 변경　" + " · ".join(
                        f"{fields.get(k, k)} {old or '없음'} → {new or '없음'}"
                        for k, (old, new) in delta.items()
                        if k not in {"features", "handwear", "accents", "finishing"}
                    )
            if record.get("local56"):
                detail = record.get("local64") or record.get("local63") or record.get("local62") or record.get("local61") or record.get("local60") or record.get(
                    "local59", record.get("local58", record.get("local57", record["local56"]))
                )
                for key, name in (("left", "왼쪽"), ("right", "오른쪽")):
                    v = detail["profiles"].get(key)
                    if not v or not v["hand"]:
                        message += f"\n{name} 손은 위치나 가림 때문에 판독이 불확실합니다."
                    elif v["edge"] is not None:
                        message += f"\n{name} 소맷단 경계 추정 · " + (
                            "위팔" if v["edge"] < 18 else "아래팔"
                        )
                labels = {
                    "laces": "부츠 끈",
                    "piping": "흰 테두리",
                    "collar": "셔츠 깃",
                    "lapel": "재킷 깃",
                    "shirt": "앞섶",
                    "strap": "손목 띠",
                    "crossed": "교차한 팔",
                    "pouch": "주머니",
                    "cuffs": "접힌 안감",
                    "elbow_glove": "긴 장갑",
                    "hem": "치맛단",
                    "belt": "벨트",
                    "bracelet": "팔찌",
                    "boots": "긴 부츠",
                }
                if detail["accents"]:
                    message += "\n세부 표현　" + " · ".join(
                        labels.get(k, k) for k in detail["accents"]
                    )
            if record.get("local57"):
                info = record.get("local64") or record.get("local63") or record.get("local62") or record.get("local61") or record.get("local60") or record.get("local59", record.get("local58", record["local57"]))
                labels = {
                    "vest": "조끼",
                    "short_pair": "양손 장갑",
                    "cap": "짧은 소매",
                    "ribbon": "목 리본",
                    "lining": "소맷단 안감",
                    "watch": "손목시계",
                    "bracelet": "팔찌",
                    "binding": "테두리",
                    "waves": "옆머리",
                    "topknot": "정수리 묶음",
                    "tufts": "앞머리",
                    "plait": "땋은 머리",
                }
                if info["finishing"]:
                    message += "\n세부 보정　" + " · ".join(labels[k] for k in info["finishing"])
                if info["ribbon"]:
                    message += f"\n목 장식　양쪽 고리 {info['ribbon']['wings']}행 · 분리된 두 가닥 {info['ribbon']['tails']}행"
            if record.get("segmentation") == "uncertain":
                message += "\n배경 분리가 불확실합니다. 인물 주변의 여백을 줄여 보세요."
            if record and record["description"]["framing"] != "full":
                message += "\n전신으로 판독되지 않아 보이지 않는 옷과 신발은 추정했습니다."
            if record.get("local58"):
                info = record.get("local64") or record.get("local63") or record.get("local62") or record.get("local61") or record.get("local60") or record.get("local59", record["local58"])
                marks = {
                    "nape": "뒷머리",
                    "wave_bob": "단발",
                    "calf": "종아리",
                    "bangle": "팔찌",
                    "chignon": "올림머리",
                    "edging": "소매 끝",
                    "opera": "긴 장갑",
                    "bands": "손목 띠",
                    "palms": "교차한 손",
                    "flaps": "주머니",
                    "gold": "금색 단추",
                    "shoe": "신발",
                    "side_stripe": "바지 옆선",
                    "welt": "접은 안감",
                    "curls": "곱슬머리",
                }
                message += "\n5.8 추가 마감　" + (
                    ", ".join(marks.get(k, k) for k in info["tailoring"]) or "없음"
                )
            if record.get("local59"):
                detail = record["local59"]
                names = {
                    "school": "세일러 깃",
                    "spectacles": "안경테",
                    "bun": "올림머리",
                    "suspenders": "멜빵",
                    "crop": "짧은 머리",
                    "pocket": "가슴 주머니",
                    "seam": "어깨선",
                    "calf": "맨다리",
                    "strap": "시계",
                    "waves": "웨이브",
                    "fold": "접힌 소매",
                    "bands": "손목 띠",
                    "fingers": "장갑",
                    "light_gloves": "밝은 장갑",
                    "ribbon": "목 리본",
                    "tie_drop": "긴 넥타이",
                    "wide_knot": "넓은 리본",
                    "dark_knot": "나비넥타이",
                    "past_elbow": "긴소매",
                    "free_elbow": "반팔",
                }
                message += "\n5.9 판독 및 마감　" + (
                    ", ".join(names[k] for k in [*detail["decisions"], *detail["couture"]])
                    or "유지"
                )
            if record.get("local60"):
                detail = record["local60"]
                names = {
                    "one_tail": "일반 넥타이", "waist_bow": "허리 리본 제외",
                    "collar_bow": "목 리본", "upper_hem": "반팔", "long": "긴소매",
                    "gloves": "흰 장갑", "watch": "시계", "dial": "시계판",
                    "shirt": "셔츠 색", "braces": "멜빵", "workshirt": "가슴 주머니",
                    "ribbon": "리본 매듭", "shoes": "구두 색", "rim": "안경테",
                    "short_hair": "짧은 머리", "crown": "올림머리", "knot": "넥타이 매듭",
                    "ruby": "붉은 안경테", "locks": "곱슬머리와 안경", "lining": "접은 안감",
                }
                message += "\n6.0 판독 및 마감　" + (
                    ", ".join(names[k] for k in [*detail["decisions"], *detail["details60"]])
                    or "유지"
                )
            if record.get("local61"):
                detail = record["local61"]
                names = {"shirt_panels": "셔츠와 넥타이 분리", "white_wrists": "흰 장갑", "paired_cuffs": "양손 장갑", "open_tips": "반장갑", "trouser_overlap": "손 가림",
                         "gold": "금색 시계", "watch": "손목시계", "flaps": "주머니 덮개", "frame": "안경테",
                         "tie": "넥타이", "placket": "셔츠 앞단", "crop": "짧은 곱슬", "high": "올림머리",
                         "chestnut": "갈색 머리", "tails": "리본 끝", "braces": "멜빵", "fabric": "옷감",
                         "tousled": "앞머리", "turnback": "접힌 소매"}
                message += "\n6.1 판독 및 마감　" + (
                    ", ".join(names[k] for k in [*detail["decisions"], *detail["details61"]]) or "유지")
            if record.get("local62"):
                detail = record["local62"]
                names = {"length":"손목까지 이어진 소매", "fold":"걷은 소매", "shadow":"천에 가린 손",
                         "paired_white":"흰 장갑", "chest":"가슴 주머니", "watch":"손목시계",
                         "straps":"멜빵", "brass":"금속 단추", "temples":"안경 다리",
                         "calves":"종아리", "layers":"긴 옆머리", "ribbon":"리본색"}
                message += "\n6.2 소매와 마감　" + (
                    ", ".join(names[k] for k in detail["details62"]) or "유지")
            if record.get("local64"):
                names={"lapels":"재킷 속옷감","straps":"멜빵","webbing":"멜빵색","lining":"접힌 안감",
                       "watch":"손목시계","fold_shadow":"팔 그림자","ivory":"장갑","crop":"짧은 머리",
                       "curls":"곱슬머리","trim":"목선","tone":"머리색","puff":"퍼프소매","hem":"긴 치맛단","bun":"올림머리"}
                marks = record["local64"]["details64"]
                message += "\n6.4 옷과 머리　" + (", ".join(names[k] for k in marks) or "유지")
            if record.get("local63"):
                names={"fold":"걷은 소매","cross":"팔짱 아래 셔츠","straps":"멜빵","turnback":"접힌 재킷 안감",
                       "dial":"시계","curls":"짧은 곱슬머리","crop":"목선","ivory":"장갑색","offset":"사선 넥타이",
                       "studs":"금속 단추","ankles":"발목","crown":"올림머리","waves":"옆머리","knot":"리본"}
                message += "\n6.3 소매와 머리　" + (
                    ", ".join(names[k] for k in record["local63"]["details63"]) or "유지")
            if design.get("version") in ("5.3", "5.4", "5.5", "5.6", "5.7", "5.8", "5.9", "6.0", "6.1", "6.2", "6.3", "6.4"):
                length = (
                    "민소매"
                    if design["bare"]
                    else "걷은 긴소매"
                    if design["rolled"]
                    else "반팔"
                    if design["arm_length"] == "short"
                    else "긴소매"
                )
                neck = (
                    "세일러 스카프"
                    if design.get("sailor")
                    else "나비넥타이"
                    if design["compact"]
                    else "리본"
                    if design["bow"]
                    else "넥타이"
                    if design.get("tie")
                    else "기본 옷깃"
                )
                hand = {"long": "긴 장갑", "wrist": "손목 장갑", None: "장갑 없음"}[design["glove"]]
                message += f"\n{design['version']} 설계 형식 · {length} · {neck} · {hand}"
                if design.get("handwear"):
                    names = {
                        None: "맨손",
                        "band": "손목 띠",
                        "long": "긴 장갑",
                        "wrist": "짧은 장갑",
                    }
                    for label, side in (("왼손", "left"), ("오른손", "right")):
                        message += f" · {label} {names[design['handwear'][side]['kind']]}"
                if design.get("updo"):
                    message += " · " + {"pony": "포니테일", "bun": "올림머리"}[design["updo"]]
            elif design.get("version") == "5.2":
                finish = "접어 올린 긴소매" if design["cuff"] == "rolled" else "긴 장갑"
                message += f"\n5.2 설계 형식 · {finish} · 리본 {design['bow'] or '없음'}"
            elif design.get("version") == "4.8":
                length = "반팔" if design["arm_length"] == "short" else "긴소매"
                message += f"\n4.8 설계 형식 · {length} · 리본 {design['bow'] or '없음'}"
            elif design.get("version") == "4.7":
                message += "\n4.7 설계 형식 · 긴 치마 밑단 또는 정수리 묶음 표현 적용"
            elif record and design.get("version") == "4.2":
                message += "\n4.2 설계 형식 · 눈동자 색과 옆·뒷모습은 추정값입니다."
            elif record:
                message += "\n세부 판독을 적용할 수 없어 4.1 기본 설계를 사용했습니다."
            return (
                json.dumps(design, indent=2, ensure_ascii=False),
                preview,
                message,
                state,
                record.get("description"),
                *files,
            )
        except (ValueError, RuntimeError, ImportError, OSError) as exc:
            raise gr.Error(str(exc)) from exc

    def auto_preview(image, version=DEFAULT_READER):
        return run(image, None, None, automatic=True, version=version)

    def auto_save(image, version=DEFAULT_READER):
        return run(image, None, None, automatic=True, save=True, version=version)

    def manual_preview(image, text):
        return run(image, text, None)

    def manual_save(image, text, state):
        return run(image, text, state, save=True)

    with gr.Tab("Skin Lab 6.4 · Classic"):
        state = gr.State()
        gr.Markdown(
            "전신 또는 상반신 원화 한 장을 올리고 **원화로 바로 만들기**를 누르세요. "
            "옆과 뒤는 추정합니다. 모든 작업은 이 PC에서 새 폴더에 저장됩니다."
        )
        with gr.Row():
            with gr.Column(scale=2):
                image = gr.Image(
                    type="pil",
                    image_mode="RGBA",
                    format="png",
                    sources=["upload"],
                    height=330,
                    label="원화 한 장",
                )
                revised = gr.Radio(
                    choices=[
                        "6.4",
                        "6.3",
                        "6.2",
                        "6.1",
                        "6.0",
                        "5.9",
                        "5.8",
                        "5.7",
                        "5.6",
                        "5.5",
                        "5.4",
                        "5.3",
                        "5.2",
                        "5.1",
                        "5.0",
                        "4.9",
                        "4.8",
                        "4.7",
                        "4.6",
                        "4.5",
                        "4.4",
                        "4.3",
                        "4.2",
                    ],
                    value=DEFAULT_READER,
                    label="원화 판독 버전",
                    info="6.4는 열린 재킷 안쪽의 옷, 멜빵, 퍼프소매와 긴 치마를 구분하는 실험판입니다. 기본값은 "
                    + DEFAULT_READER
                    + "입니다.",
                )
                generate = gr.Button("원화로 바로 만들기", variant="primary")
                read = gr.Button("원화 분석 후 미리보기")
                with gr.Accordion("판독한 특징", open=False):
                    details = gr.JSON(label="원화 설명")
            with gr.Column(scale=3):
                preview = gr.Image(
                    label="미리보기 · 앞 / 뒤 / 왼쪽 / 오른쪽",
                    format="png",
                    height=310,
                    interactive=False,
                )
                status = gr.Textbox(label="검사 결과", interactive=False)
                with gr.Accordion("설계 직접 입력 · 색과 형태 수정", open=False):
                    gr.Markdown(
                        "4.0, 4.1, 4.2, 4.7 또는 4.8의 design 객체 한 개를 붙여 넣고 미리보세요. "
                        "6.4는 안쪽 옷과 멜빵 색, 퍼프소매 및 머리와 치맛단을 `details64`에 기록합니다. 6.3은 안감, 멜빵, 올림머리 등 보정을 `details63`에 기록합니다. 6.2는 소매와 가려진 손의 보정을 `details62`에 기록합니다. 6.1은 안경테와 의상 보정을 `details61`에 기록합니다. 6.0은 소매와 장갑, 목 장식, 머리와 안경 보정을 `details60`에 기록합니다. 5.9는 안경과 의상 마감을 `couture`에 기록합니다. 5.8은 손과 옷의 보정을 `tailoring`에 기록합니다. 5.7은 추가 보정을 `finishing`에 기록합니다. "
                        "5.6은 의상 장식을 `accents`에 기록합니다. 손목 방향은 캐릭터 기준입니다. "
                        "5.5는 캐릭터 기준 `handwear`의 left, right마다 `kind`와 `ink`를 기록합니다. band는 손목 띠입니다. "
                        "5.4부터 `updo`에 bun, pony 또는 null, `sailor`에 스카프 색이나 null을 지정합니다. 묶은 머리는 haircut bun, fringe knot와 함께 사용합니다. "
                        "5.3과 5.4는 나비넥타이 `compact`, 민소매 `bare`, 걷은 소매 `rolled`를 true 또는 false로 지정합니다. "
                        "장갑 `glove`는 wrist, long 또는 null이며 장갑 색은 `glove_ink`입니다. "
                        "4.8은 소매 길이 `arm_length`에 `short` 또는 `long`, 리본 `bow`에 색 또는 `null`을 넣습니다. "
                        "리본은 넥타이, 스카프, 높은 옷깃과 함께 쓸 수 없습니다. "
                        "4.7은 4.2와 같은 항목을 쓰며 긴 치마 밑단과 묶은 머리의 표현이 다릅니다. "
                        "위 원화 버튼은 설계를 교체합니다. 색은 `#RRGGBB`로 지정하세요.\n\n"
                        "**색상**　skin 피부 · hair 머리 · iris 눈 · outer 겉옷 · inner 안쪽 · "
                        "cloth 하의 · shoe 신발\n\n"
                        "**4.1 추가 항목**　sleeve 소매 · accent 목도리 색 · scarf 화면 기준 방향 · "
                        "tights 스타킹 색 또는 null · finish 세부 마감 · beard 수염은 true 또는 false\n\n"
                        "**4.2 추가 항목**　tie 넥타이 · badge_ink 패치 · hood_ink 후드 · band_ink 안대는 색 또는 null, "
                        "high_collar 높은 옷깃 · double_buttons 두 줄 단추 · pockets 주머니 · long_skirt 긴 치마는 true 또는 false"
                    )
                    text = gr.Textbox(label="설계 JSON", lines=12, max_lines=25)
                    gr.Markdown(
                        "\n\n".join(
                            f"**{k}**　" + " · ".join(v)
                            for k, v in {**CHOICES, "fringe": FRINGES, "badge": BADGES}.items()
                        )
                    )
                    refresh = gr.Button("입력한 설계로 미리보기")
                save = gr.Button("미리본 설계로 PNG와 Blender 렌더 저장")
        gallery = gr.Gallery(
            label="Blender · 캐릭터 기준 네 방향",
            interactive=False,
            columns=4,
            rows=1,
            height=335,
            format="png",
            object_fit="contain",
        )
        with gr.Row():
            png = gr.File(label="게임용 PNG")
            bundle = gr.File(label="PNG · 설계 · GLB · 4방향 렌더 ZIP")
        outputs = [text, preview, status, state, details, gallery, png, bundle]
        for button, fn, inputs, name in (
            (read, auto_preview, [image, revised], "read41"),
            (generate, auto_save, [image, revised], "classic41"),
            (refresh, manual_preview, [image, text], "preview41"),
            (save, manual_save, [image, text, state], "save41"),
        ):
            button.click(
                fn, inputs, outputs, api_name=name, concurrency_id="gpu", concurrency_limit=1
            )
        image.input(
            lambda: ("", None, "", None, None, [], None, None),
            outputs=outputs,
            queue=False,
            api_name=False,
        )
        revised.input(
            lambda: (
                "",
                None,
                "판독 버전이 바뀌었습니다. 원화를 다시 분석하세요.",
                None,
                None,
                [],
                None,
                None,
            ),
            outputs=outputs,
            queue=False,
            api_name=False,
        )
        text.input(
            lambda: (None, "수정한 설계를 미리보세요.", None, None, [], None, None),
            outputs=outputs[1:],
            queue=False,
            api_name=False,
        )
