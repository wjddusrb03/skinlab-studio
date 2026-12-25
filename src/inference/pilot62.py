"""Post-freeze checks for a fold below the elbow and exposed forearms."""

from copy import deepcopy
import re
from PIL import Image
from .auto55 import distance
from .auto58 import hints, SIDES
import numpy as np
from .reference import subject
from .details import rgb
from .neck57 import window
from .pilot59 import median
from .pilot60 import cropped, pleats
from .pilot61 import office, hair_and_wire, ribbon
from .atelier62 import build, base
from .pilot61 import layers as earlier
from .finish import audit
from .blueprint import RIM
from .stitch42 import Canvas, _ramp


def layers(old, info):
    if old.get("version")=="6.2":
        return deepcopy(old)
    return dict(earlier(old,info),version="6.2",details62={})


def edge(d, s, p):
    """Vote only for a cloth-to-skin step, not a cuff with skin on both sides."""
    if (not s["reliable"] or p["wrist_skin"] < .45 or p["upper_skin"] > .27
            or p["elbow_cloth"] < .35 or p["forearm"] < .30):
        return
    fabric,skin = d["sleeve"],d["skin"]
    row = [a["ink"] for a in s["arm"]]
    if len(row)<10 or not all(row[2:9]) or distance(fabric,skin)<25:
        return

    def matches(color, ref, other):
        return distance(color,ref)<52 and distance(color,ref)+9<distance(color,other)

    if sum(matches(x,fabric,skin) for x in row[1:5] if x)<2:
        return
    for i in range(5,8):
        if (any(matches(x,fabric,skin) for x in row[i-3:i])
                and all(matches(x,skin,fabric) for x in row[i:i+2])):
            return i


def folds(d,samples,profiles,words):
    if (d["arm_length"]!="long" or d["rolled"] or d["glove"] or d["bare"]
            or d["details62"].get("length") or d["details60"].get("long")
            or re.search(r"\b(kimono|dress|robe|cape|poncho|gown)\b",words)):
        return False
    edges = {k:edge(d,samples[k],p) for k,p in profiles.items() if k in samples}
    hits = [n for n in edges.values() if n]
    if len(hits)==2:
        return max(hits)-min(hits) <= 2
    # Short or missing second track. One visible arm must show both borders.
    if len(hits)!=1 or not re.search(r"\b(shirt|blouse|jacket|coat|sleeves)\b",words):
        return False
    k = next(k for k in edges if edges[k])
    p = profiles[k]
    other = [o for j,o in profiles.items() if j!=k]
    return (not other or other[0]["wrist_skin"] < .2) and (
        p["elbow_cloth"]>.72 and p["forearm"]>.60 and p["wrist_skin"]>.62
        and p["upper_skin"]<.15 and p["end_cloth"]<.2)


def angled_tie(d, samples, patch, words):
    """Slide the placket search sideways. The adjacent fabric must match both upper arms."""
    if (not patch or d["top"]!="shirt" or not d["tie"] or d["bow"] or "shirt" not in words
            or re.search(r"\b(?:coat|jacket|blazer|vest|cardigan)\b", words)):
        return
    shirts = [s["arm"][i]["ink"] for s in samples.values() for i in range(3)]
    if len(shirts)!=6 or not all(shirts):
        return
    fabric = median([rgb(k) for k in shirts])
    if distance(fabric,d["outer"])<70 or max(distance(k,fabric) for k in shirts)>46:
        return
    im,valid=patch
    stripe=(np.linalg.norm(im-rgb(d["outer"]),axis=2)<48)&valid
    cloth=(np.linalg.norm(im-rgb(fabric),axis=2)<49)&valid
    lines=[]
    for y in range(32, min(len(im),91)):
        xs=np.flatnonzero(stripe[y,15:85])+15
        if not 5<=len(xs)<=26 or np.ptp(xs)>len(xs)+6:
            continue
        l,r=int(xs.min()),int(xs.max())
        if min(cloth[y,l-13:l-1].mean(),cloth[y,r+2:r+14].mean())>.55:
            lines.append((np.median(xs),im[y,xs]))
    if len(lines)<32 or np.std([x for x,_ in lines])>9:
        return
    return fabric,median(np.concatenate([row for _,row in lines]))


def porcelain(im, pose, d, samples):
    """Allow ivory as well as white, sampling past the wrist but before the hidden fingers."""
    if (not d["tie"] or d["top"]!="shirt" or d["rolled"] or d["arm_length"]!="long"
            or d["details61"].get("open_tips") or d["details62"].get("paired_white")
            or any(h["kind"] not in (None,"wrist") for h in d["handwear"].values())
            or sum(bool(s["palm"]["ink"] and distance(s["palm"]["ink"],d["cloth"])<30)
                   for s in samples.values())!=1):
        return
    if not all(s["arm"][i]["ink"] and distance(s["arm"][i]["ink"],d["sleeve"])<65
               for s in samples.values() for i in (6,7,8)):
        return
    art,valid=subject(im)
    data=np.array(art.convert("RGB"),float)
    rad=max(2,round(.012*art.height))
    inks=[]
    for side in SIDES:
        p=np.array(pose["joints"][side])
        if len(p)<13 or p[2,2]<.53:
            return
        good=[]
        for t in (.16,.28,.42,.56,.68):
            x,y=np.rint(p[2,:2]*(1-t)+p[12,:2]*t).astype(int)
            sl=np.s_[max(0,y-rad):y+rad,max(0,x-rad):x+rad]
            pix=data[sl]
            if pix.size<rad*rad*3 or valid[sl].mean()<.14:
                continue
            col=median(pix.reshape(-1,3))
            if (min(rgb(col))>=194 and max(rgb(col))<250 and np.ptp(rgb(col))<38
                    and distance(col,d["skin"])>23 and distance(col,d["sleeve"])>39
                    and np.ptp(rgb(d["skin"]))-np.ptp(rgb(col))>12):
                good.append(col)
        if len(good)<2:
            return
        inks.extend(good)
    color=median([rgb(k) for k in inks])
    if all(v["ink"] and distance(v["ink"],color)<28 for v in d["handwear"].values()):
        return
    return color


def crossing(d,pose,samples,profiles,words):
    if (d["rolled"] or d["glove"] or not ("shirt" in words or "blouse" in words)
            or re.search(r"short.sleeve|sleeveless|tank top",words)
            or min(p["forearm"] for p in profiles.values())<.60):
        return
    l,r=[pose["joints"][k] for k in SIDES]
    if (l[1][0]-r[1][0])*(l[2][0]-r[2][0])>=0:
        return
    top=[s["arm"][i]["ink"] for s in samples.values() for i in (0,1,3)]
    if not all(top):
        return
    fabric=median([rgb(c) for c in top])
    if (distance(fabric,d["skin"])<35 or distance(d["outer"],d["skin"])>40
            or max(distance(x,fabric) for x in top)>28):
        return
    if all(s["arm"][i]["ink"] and distance(s["arm"][i]["ink"],d["skin"])<32
           for s in samples.values() for i in (5,6,7,8)):
        return fabric


def dress(im,pose,d,a,words,marks):
    if d["wear"]!="specs" or not d["bow"] or d["compact"] or d["legs"]!="pleats" or d["beard"]:
        return
    art,valid=subject(im)
    pixels=np.asarray(art.convert("RGB"),float)
    def fraction(ref,lo,hi):
        sl=np.s_[round(art.height*lo):round(art.height*hi)]
        ok=valid[sl].astype(bool)
        if ok.sum()<15:
            return 0.
        return float((np.linalg.norm(pixels[sl][ok]-rgb(ref),axis=1)<48).mean())

    if d["tights"] and distance(d["tights"],d["cloth"])<40 and min(
            fraction(d["skin"],y,y+.025) for y in (.88,.91))>.55:
        d["tights"]=None
        marks["ankles"]=True
    if (d["fringe"]=="braid" and d["haircut"]=="bob" and
            fraction(d["hair"],0,.04)>.68 and fraction(d["hair"],.135,.17)<.24):
        marks["crown"]=True
    if d["haircut"]=="waves" and "long" in a["description"]["hair"].lower() and (
            d["details60"].get("locks")=="shoulders" and d["long_skirt"]):
        marks["waves"]=True
    if marks.get("waves") or marks.get("crown"):
        patch=window(im,pose)
        ink=ribbon(patch,d)
        if ink:
            marks["knot"]=d["bow"]=ink


def tailor(im,pose,d,a,samples,profiles,words,marks):
    if (set(samples)==set(profiles)==set(SIDES) and all(s["reliable"] for s in samples.values())):
        if d["tie"] and d["top"]=="shirt":
            colors=angled_tie(d,samples,window(im,pose),words)
            if colors:
                fabric,neck=colors
                d.update(outer=fabric,sleeve=fabric,inner=fabric,tie=neck)
                marks["offset"]=True
            ink=porcelain(im,pose,d,samples)
            if ink:
                d.update(glove="wrist",glove_ink=ink)
                for h in d["handwear"].values():
                    h.update(kind="wrist",ink=ink)
                marks["ivory"]=ink
            if (ink or colors) and d["wear"]=="none" and "short" in a["description"]["hair"].lower():
                marks["crop"]=True
        color=crossing(d,pose,samples,profiles,words)
        if color:
            d.update(top="shirt",outer=color,sleeve=color,inner=color,
                     bare=False,rolled=True,arm_length="long")
            marks["cross"]=True
            if "suspender" in words:
                marks["straps"]=True
    if (d["top"]=="shirt" and "gold button" in words and not (d["tie"] or d["bow"])
            and d["rolled"] and not d["details62"].get("brass")):
        marks["studs"]=True
    dress(im,pose,d,a,words,marks)


def refine(im,old,a,pose,info):
    if not pose or a["description"]["framing"]!="full":
        return old,{}
    d = layers(old,info)
    marks = {}
    samples = a["local55"]["measurements"]
    profiles = info["profiles"]
    words = hints(a)
    if folds(d,samples,profiles,words):
        trial = dict(d,rolled=True)
        try:
            base(trial)
        except ValueError:
            pass
        else:
            d = trial
            marks["fold"] = True
    trial,extra=deepcopy(d),{}
    tailor(im,pose,trial,a,samples,profiles,words,extra)
    if extra:
        try:
            base(trial)
        except ValueError:
            pass
        else:
            d=trial
            marks.update(extra)
    if not marks:
        return old,{}
    base(d)
    return d,marks


def paint(d,marks):
    tex=build(d)
    if not marks:
        return tex
    c=Canvas(tex,d)
    if marks.get("crop"):
        cropped(c,False)
    if marks.get("offset") or marks.get("ivory"):
        office(c,d,dict(chest=d["details62"].get("chest"),paired_white=True))
        c.ink.update(_ramp(d["tie"],"PQSTUV"))
        c.put("jacket",".lh..hl. ..hUTh.. ...QS... ...ST... ...TT... ...ST... ...TS... ...TT... ...QS... ....Q...")
        if marks.get("offset") and d["details62"].get("chest"):
            flip=d["details62"]["chest"]=="right"
            c.put("jacket",".....mmm .....hdm .....mdm ......m.",y=3,flip=flip)
        c.put("jacket","..hGGh..",y=10)
        for side in SIDES:
            c.put(side+"_sleeve","..h. ..G.",side,7,side=="right")
    if marks.get("studs") or marks.get("straps"):
        office(c,d,dict(brass=marks.get("studs"),straps=marks.get("straps")))
    if marks.get("crown") or marks.get("waves") or marks.get("ankles"):
        pleats(c,d)
        if d["long_skirt"]:
            for side in SIDES:
                for face in RIM:
                    c.put(side+"_leg","ufut otfo rssr",face,7,side=="right")
                    c.put(side+"_pants","..v. fuff",face,7,side=="right")
                    c.tile(side+"_pants",face)[9]=0
        if marks.get("crown"):
            cropped(c,False)
            hair_and_wire(c,d,"#341E2A")
            c.put("hat","..3434.. .324321. 12234322 21123211 .121121.", "back",clear=True)
            c.put("hat","..2332.. .235543. .345432. .213321. ..1221.. ........ ........ ........","top",clear=True)
            c.put("hat","..3543.. .234232. 21.21.22 2PQ..QP3 P..QP..P SPP..PPS 2......3 1......2",clear=True)
            for side in SIDES:
                c.put("hat","...243.. ..34232. .212342. 2..21121 PQPP..12 .....1..",side,
                      flip=side=="right",clear=True)
            c.put("hat","..3432.. .234523. .342342. ..2321.. ..121...", "back",clear=True)
            c.put("jacket","2......3 1......2")
            # The ribbon must stay on top of the blouse after cleaning the braid.
            c.ink.update(_ramp(d["bow"],"PQSTUV"))
            c.put("jacket",".UT-STU. .TQVUQS. ..S--T.. ..U..S.. .T...S.. .S....T. .Q....S.",y=2)
        if marks.get("waves"):
            c.put("jacket","3......3 2......2 3......2 1......3 2......1 1......2")
            c.put("jacket","..1..2.. .23..32. .12..23. ..1...2. ......1.", "back",y=3)
    tex=Image.fromarray(c.pixels)
    stats=audit(tex)
    if any(stats[k] for k in ("base_gaps","unused","partial_outer")):
        raise ValueError("스킨 UV 검사 실패")
    return tex
