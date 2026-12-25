"""Non-mutating review hints. A caption is evidence, never a ground-truth label."""
import re
from .auto55 import distance
from .auto58 import hints


def review_flags(d, analysis, marks):
    if analysis["description"]["framing"] != "full":
        return []
    text = hints(analysis)
    info = analysis["local64"]
    ends = d if marks else info["ends"]
    hands = (d if marks else info).get("handwear", {})
    flags = []
    if not ends.get("rolled") and re.search(r"\b(?:rolled(?:[- ]up)? sleeves?|sleeves? rolled)\b", text):
        flags.append("걷은 소매")
    if (re.search(r"\b(?:wrist)?watch\b", text)
            and not any(h["kind"] == "band" for h in hands.values())
            and not (d if marks else info).get("finishing", {}).get("watch")):
        flags.append("손목시계")
    if re.search(r"\bgloves?\b",text) and not ends.get("glove"):
        flags.append("장갑")
    if (re.search(r"\bsuspenders\b", text) and not (marks.get("straps")
            or d.get("details63",{}).get("straps") or d.get("details62",{}).get("straps") or d.get("details61",{}).get("braces")
            or d.get("details60",{}).get("braces") or d.get("couture",{}).get("suspenders"))):
        flags.append("멜빵")
    if "puff" in text and ends.get("arm_length")=="long":
        flags.append("퍼프소매 길이")
    if "open jacket" in text and not (d.get("details64",{}).get("lapels") or marks.get("lapels")):
        flags.append("재킷 안쪽 색")
    sleeve = d.get("sleeve")
    if (sleeve and ends.get("arm_length")=="long" and not ends.get("bare")
            and distance(sleeve,d["skin"])<31 and distance(sleeve,d["outer"])>65):
        flags.append("소매에 섞인 피부색")
    return flags


def sleeve_review(d, analysis, marks):
    """Describe observations separately from the resulting arm design."""
    info=analysis["local64"]
    end=d if marks else info["ends"]
    kind=("민소매" if end.get("bare") else "걷은 긴소매" if end.get("rolled") else
          "반팔" if end.get("arm_length")=="short" else "긴소매")
    labels={"left":"왼팔","right":"오른팔"}
    hands=(d if marks else info).get("handwear",{})
    items={"band":"손목 장식","wrist":"장갑","long":"긴 장갑"}
    details=[]
    for k,label in labels.items():
        action=items.get(hands.get(k,{}).get("kind"))
        if action:
            details.append(label+" "+action)
    tracks=analysis.get("local55",{}).get("measurements",{})
    visible=[labels[k] for k in labels if tracks.get(k,{}).get("reliable")
             and k in info.get("profiles",{})]
    notes=[]
    if len(visible)<2:
        notes.append("팔 위치를 확인한 쪽은 "+visible[0]+"뿐입니다." if visible else
                     "두 팔의 위치가 불확실해 소매 길이는 추정했습니다.")
    prior=d.get("details63",{})
    if prior.get("cross") or marks.get("straps"):
        notes.append("팔이 겹친 부분은 양쪽 위팔과 어깨의 옷감을 참고했습니다.")
    if prior.get("turnback"):
        notes.append("소매 끝에서 안감과 피부색을 분리했습니다.")
    return dict(length=kind,handwear=details,tracked=visible,notes=notes)


def describe(row):
    review=row["sleeve_review"]
    text=" · ".join([review["length"], *review["handwear"]])
    if review["notes"]:
        text+="\n"+" ".join(review["notes"])
    return text
