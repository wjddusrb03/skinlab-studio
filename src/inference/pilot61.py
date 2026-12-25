"""Post-review experiment. Evaluate independently of the locked reader."""
from copy import deepcopy

import numpy as np
from PIL import Image

from .atelier61 import build, base
from .auto55 import distance
from .auto58 import SIDES, hints
from .auto61 import pale_wrist
from .blueprint import RIM
from .details import rgb
from .finish import audit
from .neck57 import window
from .pilot58 import unpack
from .pilot59 import median
from .pilot60 import watch_side
from .reference import subject
from .stitch42 import Canvas, _ramp


def layers(old, info):
    if old.get("version") in ("5.9", "6.0", "6.1"):
        d = deepcopy(old)
    else:
        d = dict(unpack(old, info), couture=deepcopy(info["couture"]))
    d["version"] = "6.1"
    d.setdefault("details60", {})
    d.setdefault("details61", {})
    return d


def seam(patch):
    """Check for a short horizontal seam next to the placket. Ignore the outer arm."""
    if not patch:
        return
    pixels, valid = patch
    value = pixels.mean(2)
    line = (value[4:] + value[:-4] - 2 * value[2:-2] > 9) & valid[2:-2]
    counts = [line[40:63, x:x+28].sum(1).max() for x in (10, 62)]
    if min(counts) <= 12 and max(counts) >= 17:
        return "left" if counts[1] > counts[0] else "right"


def ribbon(patch, d):
    if not patch:
        return
    art, valid = patch
    swatch = art[26:61, 36:64]
    ok = valid[26:61, 36:64].copy()
    for k in ("skin","outer"):
        ok &= np.linalg.norm(swatch - rgb(d[k]), axis=2) > 64
    if ok.sum() > 265 and min(ok[:, :10].sum(), ok[:, -10:].sum()) > 45:
        ink = median(swatch[ok])
        if (distance(ink, d["bow"]) > 54 and
            (np.linalg.norm(swatch - rgb(ink), axis=2)[ok] < 48).mean() > .60):
            return ink


def lower_legs(im, d):
    if not d["tights"] or distance(d["tights"], d["cloth"]) > 36:
        return False
    art, valid = subject(im)
    valid = valid.astype(bool)
    match = np.linalg.norm(np.asarray(art.convert("RGB"), float) - rgb(d["skin"]),axis=2) < 48
    for y in (.81, .87):
        sl = np.s_[round(y * art.height):round((y+.05)*art.height)]
        if valid[sl].sum() < 20 or match[sl][valid[sl]].mean() < .62:
            return False
    return True


def white_fold(im, pose, side):
    if pale_wrist(im,pose,side):
        return True
    # Segmentation may cut out very pale glove fills. Require neutral midtones
    # distinct from white background, a contour and some foreground at both points.
    src, mask = subject(im)
    p = np.array(pose["joints"][side])
    if len(p)<13 or p[2,2]<.52:
        return False
    data = np.asarray(src.convert("RGB"), float)
    r = max(3, round(src.height * .019))
    for t in (.25,.45):
        x,y = np.rint(p[2,:2]*(1-t)+p[12,:2]*t).astype(int)
        box = np.s_[max(0,y-r):y+r,max(0,x-r):x+r]
        pix = data[box]
        if len(pix.reshape(-1,3)) < r*r:
            return False
        white = (pix.min(2)>207) & (np.ptp(pix,axis=2)<21)
        if ((white & (pix.max(2)<250)).mean()<.21 or (white & mask[box].astype(bool)).mean()<.06
                or (pix.mean(2)<155).mean()<.015):
            return False
    return True


def small_dial(im,pose,profiles):
    """At thumbnail scale, favour the luminous dial over the strap's desaturated yellow."""
    src,mask = subject(im)
    if src.height > 420:
        return
    side = min(SIDES,key=lambda k: profiles[k]["wrist_skin"])
    other = next(k for k in SIDES if k!=side)
    if profiles[other]["wrist_skin"] - profiles[side]["wrist_skin"] < .3:
        return
    pix = np.array(src.convert("RGB"),float)
    radius = max(3,round(src.height*.018))
    x,y = np.rint(pose["joints"][side][2][:2]).astype(int)
    box = np.s_[max(0,y-radius):y+radius,max(0,x-radius):x+radius]
    samples = pix[box][mask[box].astype(bool)]
    if len(samples)<radius*radius:
        return
    r,g,b = samples.T
    dial = (b>185) & (g>186)
    brass = (g>b+36) & (r>b+60) & (g>118)
    if dial.mean()>.06 and brass.mean()>.08:
        return side


def correct_hands(im, pose, d, samples, profiles, words, marks):
    if (d["top"] != "shirt" or d["arm_length"] != "long" or len(samples) != 2 or
        len(profiles) != 2 or not all(s["reliable"] for s in samples.values())):
        return
    if (any(h["kind"] not in ("wrist",None) for h in d["handwear"].values()) or
            d["tailoring"].get("palms") or d["finishing"].get("palms")):
        return
    over = [k for k,m in samples.items() if m["palm"]["ink"] and
            distance(m["palm"]["ink"], d["cloth"]) <= 30 and m["palm"]["skin"] < .1
            and .34 < pose["joints"][k][2][1] / pose["size"][1] < .54]
    if not over:
        return
    if (len(over)==2 and d["rolled"] and d["glove"]=="wrist" and
            "glove" not in words and "watch" in words and
            min(s["forearm"] for s in profiles.values())>.66 and
            min(s["wrist_skin"] for s in profiles.values())>.30):
        side = watch_side(im,pose) or small_dial(im,pose,profiles)
        if side:
            d.update(glove=None,glove_ink=None)
            for h in d["handwear"].values():
                h.update(kind=None,ink=None)
            for k in ("gloves","workshirt"):
                d["details60"].pop(k,None)
            d["details61"].pop("open_tips",None)
            d["handwear"][side].update(kind="band",ink="#C89B44")
            d["accents"]["strap"]=side
            d["details61"]["gold"]=side
            marks["watch"]=side
        return
    if (len(over)!=1 or not d["tie"] or d["rolled"] and (
            d["features"].get("contrast_cuffs") or d["tailoring"].get("welt") or
            d["details61"].get("turnback") or d["details60"].get("shirt"))):
        return
    # A sleeve that is still the upper-arm colour at the wrist covers the forearm.
    if not all(m["arm"][i]["ink"] and distance(m["arm"][i]["ink"], d["sleeve"]) < 44
               for m in samples.values() for i in (6,7,8)):
        return
    palm = next(m["palm"] for k,m in samples.items() if k not in over)
    if (palm["light"] < .38 or palm["skin"] > .12 or not palm["ink"] or
            np.ptp(rgb(palm["ink"])) > 28 or not all(white_fold(im,pose,k) for k in SIDES)):
        return
    if d["glove"]=="wrist" and not d["rolled"] and all(
            v["ink"] and min(rgb(v["ink"])) > 199 for v in d["handwear"].values()):
        return
    d.update(rolled=False,glove="wrist",glove_ink="#E8E8EE")
    for hand in d["handwear"].values():
        hand.update(kind="wrist", ink=d["glove_ink"])
    marks["paired_white"]=True


def refine(im, old, a, pose, info):
    if not pose or a["description"]["framing"] != "full":
        return old, {}
    d = layers(old, info)
    marks = {}
    words = hints(a)
    samples = a["local55"]["measurements"]
    correct_hands(im,pose,d,samples,info["profiles"],words,marks)
    if d["tie"] and not d["bow"] and d["top"]=="shirt" and not d["pockets"]:
        side = seam(window(im,pose))
        if side:
            marks["chest"]=side
    if d["rolled"] and "black suspenders" in words and not (d["bow"] or d["tie"]):
        marks["straps"] = True
    if d["pockets"] and d["top"]=="shirt" and "gold button" in words and not d["tie"]:
        marks["brass"]=True
    if d["wear"]=="specs" and d["bow"] and d["legs"]=="pleats" and not d["compact"] and not d["beard"]:
        if d["haircut"]=="bun" or d["updo"]=="bun":
            marks["temples"]=d["details61"].get("frame","#332A38")
        if d["haircut"]=="waves" and "long" in a["description"]["hair"].lower():
            if lower_legs(im,d):
                d["tights"]=None
                marks["calves"]=True
            if d["details60"].get("locks")=="shoulders" and marks.get("calves"):
                d["details60"]["locks"]="long"
                marks["layers"]=True
        if marks.get("temples") or marks.get("layers"):
            color = ribbon(window(im, pose), d)
            if color:
                marks["ribbon"] = d["bow"] = color
    if not marks:
        return old, {}
    base(d)
    return d, marks


def hair_and_wire(c, d, frame):
    # Narrow broken line below the irises. Side locks leave a sliver of temple visible.
    c.ink.update(_ramp(frame, "PQSTUV"))
    c.put("hat", "..4553.. .432124. 32.21.23 2ST..TS3 Q..ST..Q T......T 2......3 1......2", clear=True)
    c.put("head", "2rrssrr2 rwpsspwr swissiws rSrssrSr rssssssr", y=3)
    for side in SIDES:
        c.put("hat", "TSSQ....", side, 4, side=="right")
    c.put("hat","..3443.. .454234. .342113. ..1011.. 12.23.21 23312322 .122231. ..1111..","back",clear=True)
    c.put("jacket","2......3 1......2 .......1")


def office(c, d, marks):
    if marks.get("chest"):
        side = marks["chest"] == "right"
        c.put("jacket", ".....hhh .....d-a .....-dd", y=4, flip=side)
        c.put("body", ".....aha .....daa .....add", y=4, flip=side)
    if marks.get("brass"):
        c.put("jacket","..h--h.. ...--... ...G.... hhh--hhh dGdG-dGd .ad--da. ...G.... ...--... ...G....")
    if marks.get("straps"):
        c.ink.update(_ramp("#352E37","PQSTUV"))
        c.put("jacket",".Th..hT. .Sh..hS. .S....S. .U....U. .S....S. .T....T. .S....S. .S....S. .P....P. .G....G.")
        c.put("jacket",".T....T. .S....S. .T....T. ..S..S.. ..Q..Q.. ...TT... ...QS... ...SS... ...QQ...","back")
    if marks.get("paired_white") or marks.get("watch"):
        c.ink.update(_ramp("#523B32", "PQSTUV"))
        for face in RIM:
            band = {"left":"TSQS","right":"SQST","back":"STQSSTQS"}.get(face,"TSQccQST")
            c.put("jacket", band, face, y=10)
    if marks.get("paired_white"):
        for side in SIDES:
            for face in RIM:
                c.put(side+"_arm","daah ahad ddad",face,6,side=="right")
                c.put(side+"_sleeve","---- aahd hhaa",face,6,side=="right")


def paint(d, marks):
    tex = build(d)
    if not marks:
        return tex
    c = Canvas(tex,d)
    office(c,d,marks)
    if marks.get("temples"):
        hair_and_wire(c,d,marks["temples"])
    if marks.get("layers"):
        from .pilot60 import pleats
        pleats(c,d)
        for side in SIDES:
            for face in RIM:
                c.put(side+"_leg", "rssr rssr", face, 8)
                c.tile(side+"_pants", face)[8:10] = 0
        c.put("jacket","3......3 2......2 3......2 1......3 2......1 1......2")
    tex = Image.fromarray(c.pixels)
    stats = audit(tex)
    if any(stats[k] for k in ("base_gaps","unused","partial_outer")):
        raise ValueError("스킨 UV 검사 실패")
    return tex
