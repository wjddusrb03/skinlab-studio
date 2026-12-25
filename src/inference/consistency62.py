"""Non-mutating review hints. A caption is evidence, never a ground-truth label."""
import re
from .auto55 import distance
from .auto58 import hints


def review_flags(d, analysis, marks):
    if analysis["description"]["framing"] != "full":
        return []
    text = hints(analysis)
    info = analysis["local62"]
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
            or d.get("details62",{}).get("straps") or d.get("details61",{}).get("braces")
            or d.get("details60",{}).get("braces") or d.get("couture",{}).get("suspenders"))):
        flags.append("멜빵")
    sleeve = d.get("sleeve")
    if (sleeve and ends.get("arm_length")=="long" and not ends.get("bare")
            and distance(sleeve,d["skin"])<31 and distance(sleeve,d["outer"])>65):
        flags.append("소매에 섞인 피부색")
    return flags
