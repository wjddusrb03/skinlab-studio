"""Optional second pass. Resolve the hem against the visible lower-leg silhouette."""
from copy import deepcopy
import re
import numpy as np
from PIL import Image

from .atelier64 import build, base
from .auto58 import hints, SIDES
from .blueprint import RIM
from .details import rgb
from .finish import audit
from .pilot63 import layers as earlier, cream, straps
from .pilot60 import cropped
from .neck57 import window
from .auto55 import distance
from .auto64 import centre_panel, pair_colour
from .pilot59 import median
from .reference import subject
from .stitch42 import Canvas, _ramp


def layers(old, info):
    if old.get("version")=="6.4":
        return deepcopy(old)
    return earlier(old,info)


def hemline(image, cloth):
    """Estimate the bottom of a broad skirt. Require both legs to narrow below it."""
    art,mask=subject(image)
    pixels=np.asarray(art.convert("RGB"),float)
    valid=mask.astype(bool)
    same=(np.linalg.norm(pixels-rgb(cloth),axis=2)<54)&valid
    def band(i):
        sl=slice(round(i*art.height/100),round((i+2)*art.height/100))
        width=valid[sl].sum(1)
        return float(np.median(width)), same[sl].sum()/max(1,width.sum())
    width,match=band(69)
    if match<.50 or width<.12*art.height:
        return
    for i in range(72,91):
        w,c=band(i)
        w2,c2=band(i+2)
        if max(w,w2)<width*.56 and min(w,w2)>.022*art.height and (c<.5 or w<width*.38):
            return i


def shirt_width(patch,ink):
    if not patch:
        return False
    pixels,valid=patch
    core=(np.linalg.norm(pixels[42:88]-rgb(ink),axis=2)<43)&valid[42:88]
    return bool(((core[:,27:73].sum(1)>=28)&(core[:,44:56].sum(1)>=9)).sum()>=21)


def nape_clear(im,d):
    art,mask=subject(im)
    sl=slice(round(.135*art.height),round(.173*art.height))
    pix=np.asarray(art.convert("RGB"),float)[sl][mask[sl].astype(bool)]
    return len(pix)>48 and (np.linalg.norm(pix-rgb(d["hair"]),axis=1)<43).mean()<.12


def jacket_gloves(im,d,a,pose,info):
    if (not d["tie"] or d["top"]!="jacket" or d["rolled"] or d["glove"]
            or d["arm_length"]!="long" or any(h["kind"] for h in d["handwear"].values())):
        return
    samples=a["local55"]["measurements"]
    if not all(s in samples and samples[s]["reliable"] and info["profiles"].get(s,{}).get("end_cloth",0)>.64 for s in SIDES):
        return
    light,dark=sorted(SIDES,key=lambda k:-samples[k]["palm"]["light"])
    shown,hidden=[samples[k]["palm"] for k in (light,dark)]
    if (shown["light"]<.48 or shown["skin"]>.10 or hidden["skin"]>.21 or
            hidden["dark"]<.63 or not hidden["ink"] or distance(hidden["ink"],d["outer"])>36):
        return
    tone=cream(im,pose,d,light,dark)
    if tone:
        return tone
    # Small images mix the rim with the pocket. Check for pale pixels at both cuffs.
    art,mask=subject(im)
    if art.height>420 or shown["light"]<.70 or not shown["ink"]:
        return
    data=np.asarray(art.convert("RGB"),float)
    radius=max(2,round(art.height*.014))
    def palm(side,t):
        joints=np.asarray(pose["joints"][side])
        if len(joints)<13 or joints[2,2]<.56:
            return np.empty((0,3))
        x,y=np.rint(joints[2,:2]*(1-t)+joints[12,:2]*t).astype(int)
        sl=np.s_[max(0,y-radius):y+radius,max(0,x-radius):x+radius]
        return data[sl][mask[sl].astype(bool)]
    def pale(px):
        return (px.min(1)>175)&(np.ptp(px,axis=1)<25)
    hidden_hits=[pale(palm(dark,t)).sum() for t in (.2,.35)]
    exposed=[palm(light,t) for t in (.35,.53,.69)]
    if (min(hidden_hits)>=.40*radius**2 and min(map(len,exposed))>=radius**2*2 and
            all(pale(p).mean()>.65 for p in exposed)):
        return median(np.concatenate(exposed))


def collar_tie(patch,d):
    if not patch or not d["tie"] or distance(d["tie"],d["outer"])>28:
        return
    a,valid=patch
    stripes=a[37:73,46:54]
    if valid[37:73,46:54].mean()<.95:
        return
    ink=median(stripes.reshape(-1,3))
    if (min(distance(d[k],ink) for k in ("outer","skin","inner"))>64 and
            (np.linalg.norm(stripes-rgb(ink),axis=2)<44).mean()>.70):
        return ink


def rolled_jacket(d,a,info,words,marks):
    if (d["rolled"] or d["arm_length"]!="long" or d["glove"] or
            distance(d["sleeve"],d["skin"])>37 or distance(d["outer"],d["sleeve"])<73):
        return
    samples=a["local55"]["measurements"]
    shadows={}
    for side in SIDES:
        s=samples.get(side)
        if not s or not s["reliable"] or info["profiles"][side]["forearm"]<.51:
            return
        line=[item["ink"] for item in s["arm"]]
        if len(line)<10 or not all(line[:10]):
            return
        if (max(distance(x,d["outer"]) for x in line[:5])>59 or
                max(distance(x,d["skin"]) for x in line[5:9])>39):
            return
        shadows[side]=distance(line[9],d["skin"])
    d.update(top="jacket",sleeve=d["outer"],rolled=True)
    marks["fold"]=True
    side=max(shadows,key=shadows.get)
    if ("watch" in words and shadows[side]>32 and min(shadows.values())<19
            and not any(h["kind"] for h in d["handwear"].values())):
        d["handwear"][side].update(kind="band",ink="#BB8A40")
        d["accents"]["strap"]=side
        marks["watch"]=side


def adjust(im,d,a,pose,info,marks):
    details=d.get("details64",{})
    hair=a["description"]["hair"].lower()
    words=hints(a)
    patch=window(im,pose)
    if ("suspender" in words and d["arm_length"]=="short" and not d["bare"] and
            not (d["tie"] or d["bow"] or d["glove"] or d["sailor"]) and
            re.search("shirt|blouse",words) and not re.search("short.sleeve",words)):
        left,right=[pose["joints"][k] for k in SIDES]
        overlap=(left[1][0]-right[1][0])*(left[2][0]-right[2][0])<0
        ink=pair_colour(patch,d["inner"])
        if (overlap and ink and all(info["profiles"].get(k,{}).get("forearm",0)>.55 for k in SIDES)
                and distance(d["outer"],d["skin"])<40):
            d.update(top="shirt",arm_length="long",rolled=True,outer=d["inner"],sleeve=d["inner"])
            marks.update(straps=ink,fold=True)
    if ("jacket" in words and d["top"] in ("jacket","varsity") and
            not (d["tie"] or d["bow"] or d["sailor"] or details.get("lapels"))):
        inside=centre_panel(patch,d)
        if inside:
            rolled_jacket(d,a,info,words,marks)
            if shirt_width(patch,inside):
                d["inner"]=inside
                marks["open"]=inside
    if d["top"]=="jacket":
        tie=collar_tie(patch,d)
        if tie:
            d["tie"]=tie
            marks["knot"]=tie
    if details.get("lapels") and shirt_width(patch,d["inner"]):
        marks["open"]=d["inner"]
    glove=jacket_gloves(im,d,a,pose,info)
    if glove:
        d.update(glove="wrist",glove_ink=glove)
        for h in d["handwear"].values():
            h.update(kind="wrist",ink=glove)
        marks["ivory"]=glove
    if ((details.get("webbing") or glove or marks.get("fold") or details.get("lapels") or ("short" in hair and d["rolled"] and d["top"]=="shirt" and d["handwear"] and "watch" in words)) and
            d["haircut"] in ("bob","waves") and d["wear"] in ("none","specs")
            and not re.search("long|braid|bun|ponytail",hair) and (nape_clear(im,d) or ("short" in hair and glove))):
        marks["crop"]=True
    knot=details.get("bun") or d.get("details63",{}).get("crown")
    if (d["haircut"]=="bun" and d["wear"]=="specs" and d["bow"] and d["legs"]=="pleats"
            and d.get("finishing",{}).get("topknot") and nape_clear(im,d)):
        knot=True
    if knot:
        marks["coil"]=True
    if (knot and d["legs"]=="pleats" and not details.get("hem") and
            (not d["tights"] or distance(d["cloth"],d["tights"])<30)):
        cut=hemline(im,d["cloth"])
        if cut and cut>=82:
            art,mask=subject(im)
            sl=slice(round((cut+.5)*art.height/100),round((cut+3)*art.height/100))
            px=np.asarray(art.convert("RGB"),float)[sl][mask[sl].astype(bool)]
            palette=np.asarray(rgb(d["skin"]))
            shadow=palette*np.array([.86,.76,.72])
            if len(px)>20 and (np.minimum(np.linalg.norm(px-palette,axis=1),np.linalg.norm(px-shadow,axis=1))<42).mean()>.47:
                d.update(tights=None,long_skirt=True)
                marks["ankles"]=True
    if details.get("hem"):
        cut=hemline(im,d["cloth"])
        if cut and cut<=81:
            marks["calves"]=True


def refine(im,old,a,pose,info):
    if not pose or a["description"]["framing"]!="full":
        return old,{}
    d,marks=layers(old,info),{}
    adjust(im,d,a,pose,info,marks)
    if not marks:
        return old,{}
    try:
        base(d)
    except ValueError:
        return old,{}
    return d,marks


def bun(c):
    # The side rim and cap meet on the top of the head. Leave glasses at eye level intact.
    c.ink.update(_ramp(c.d["hair"],"PQSTUV"))
    c.put("hat","..3443.. .354453. .543334. .342123. ..0000.. ........ ........ ........",
          "top",clear=True)
    c.put("hat","..3543.. .254432. .432321. ..0110.. ........ ........ ........ ........",
          "back",clear=True)
    c.put("head","11111111 11011011 21000112 32100123 32122332 12233221 1r1111r1 rrssssrr","back")
    c.tile("hat")[0]=0
    c.put("hat","..3453.. .321123.")
    for side in SIDES:
        c.tile("hat",side)[:3]=0
        c.put("hat","....3452 ...24321 ...1121.",side,flip=side=="right")
        c.put("head","21210111 32321111 32122122",side,flip=side=="right")
    # A dark arc around the bun keeps the coil legible on low-contrast hair.
    for key,factor in [("Q",.48),("U",1.2)]:
        c.ink[key]=tuple(np.clip(np.round(np.array(c.ink["3"])*factor),0,255).astype(int))
    c.put("hat","..3553.. .U52341. .43232Q. ..QQQQ..","back")
    c.put("hat","..3432.. .345543. .232121. .Q1231Q. ..QQQQ..","top")
    for side in SIDES:
        c.put("hat","....3453 ...Q4321 ....QQQ.",side,flip=side=="right")


def paint(d,marks):
    tex=build(d)
    if not marks:
        return tex
    c=Canvas(tex,d)
    if marks.get("crop"):
        cropped(c,d["wear"]=="specs")
        if d.get("details64",{}).get("webbing"):
            straps(c,d["details64"]["webbing"])
        if d["wear"]=="none":
            c.put("hat","..32..31 .22.33.2 2.1..2.1 1......2 .......1")
    if marks.get("straps"):
        straps(c,marks["straps"])
    if marks.get("open"):
        c.ink.update(_ramp(marks["open"],"PQSTUV"))
        c.put("body","adrrrrda adSTTSda dmSTTShd haTUTTah adTUTTda daSTTSad amSTUTma adSTTTdh daTTUSad dmSTTSma adXGGXda mdotufam")
        c.put("jacket",".hh--hh. .ha--ah. .ad--da. dd----dd hm----mh ad----da .h----h. .a----a. .d----d. .m----m. .a----d. hd----ah",clear=True)
    if marks.get("knot"):
        c.ink.update(_ramp(marks["knot"],"PQSTUV"))
        c.put("jacket","...UT... ...QS... ...ST... ...TT... ...US... ...TS... ...QS...",y=1)
    if marks.get("ivory"):
        c.ink.update(_ramp(marks["ivory"],"PQSTUV"))
        for side in SIDES:
            for face in RIM:
                c.put(side+"_arm","QTUS STTU STTS",face,9,side=="right")
                c.put(side+"_sleeve","STUT .TS. ----",face,9,side=="right")
            c.put(side+"_arm","TSST TUTS STTS QSST","bottom")
    if marks.get("ankles"):
        for side in SIDES:
            for face in RIM:
                c.put(side+"_leg","tfut ufut tfut tfvt ufvt tfvu uftu tfut tfut rssr",face,flip=side=="right")
                c.put(side+"_pants","..t. ..t. ..v. ..t. ..t. ..v. ..t. ..v. fuff ----",face,flip=side=="right",clear=True)
    if marks.get("coil"):
        bun(c)
    if marks.get("calves"):
        for side in SIDES:
            for face in RIM:
                c.put(side+"_leg","ufut rssr sssr",face,7,side=="right")
                c.put(side+"_pants","fuff ---- ----",face,7,side=="right")
    tex=Image.fromarray(c.pixels)
    stats=audit(tex)
    if any(stats[k] for k in ("base_gaps","unused","partial_outer")):
        raise ValueError("마감 단계에서 스킨 UV가 달라졌습니다.")
    return tex
