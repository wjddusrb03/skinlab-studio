"""Secondary clothing analysis. Confirm the front opening and parallel straps in the art."""
from copy import deepcopy
import re

import numpy as np
from PIL import Image
from .atelier63 import build, base
from .auto55 import distance
from .auto63 import dial
from .reference import subject
from .auto58 import hints, SIDES
from .details import rgb
from .finish import audit
from .neck57 import window
from .pilot59 import median
from .pilot62 import layers as previous
from .pilot61 import white_fold
from .stitch42 import Canvas, _ramp


def layers(old, info):
    if old["version"]=="6.3":
        return deepcopy(old)
    return dict(previous(old,info),version="6.3",details63={})


def opening(patch, d):
    """An open coat exposes a continuous shirt between matching left and right panels."""
    if not patch or d["tie"] or d["bow"] or d["high_collar"]:
        return
    im,valid=patch
    rows=im[44:94]
    side=(np.linalg.norm(rows-rgb(d["outer"]),axis=2)<52)&valid[44:94]
    good=(side[:,9:32].mean(1)>.54)&(side[:,68:91].mean(1)>.54)
    if good.sum()<28:
        return
    chosen=[]
    for i in np.flatnonzero(good):
        values=rows[i,43:57][valid[i+44,43:57]]
        if len(values)<10:
            continue
        ink=median(values)
        if (distance(ink,d["skin"])>42 and distance(ink,d["outer"])>71
                and np.mean(np.linalg.norm(values-rgb(ink),axis=1)<46)>.65):
            chosen.append((i,ink))
    if len(chosen)<27:
        return
    tone=median([rgb(x) for _,x in chosen])
    hits=[i for i,c in chosen if distance(tone,c)<36]
    if len(hits)>=25 and min(hits)<12 and max(hits)>38:
        return tone


def fasteners(patch, fabric):
    """Find two slim parallel strips. Require visible shirt fabric between them."""
    if not patch:
        return
    im,valid=patch
    out=[]
    for y in range(31,71):
        row=im[y]
        delta=np.linalg.norm(row-rgb(fabric),axis=1)
        contrast=(delta>78)&valid[y]&(row.mean(1)<np.mean(rgb(fabric))-45)
        if ((delta[33:67]<55)&valid[y,33:67]).mean()<.52:
            continue
        tracks=[]
        for lo in (8,61):
            xs=np.flatnonzero(contrast[lo:lo+31])+lo
            bands=[b for b in np.split(xs,np.where(np.diff(xs)>2)[0]+1) if 4<=len(b)<=19]
            if not bands:
                break
            line=max(bands,key=len)
            tracks.append((np.median(line),median(row[line])))
        if len(tracks)==2 and distance(tracks[0][1],tracks[1][1])<48:
            out.append(tracks)
    if len(out)<19:
        return
    for side in (0,1):
        if np.std([t[side][0] for t in out])>5.4:
            return
    return median([rgb(col) for t in out for _,col in t])


def arm_fabric(samples,profiles,skin):
    """Use the mode around each shoulder rather than the median of a crossed forearm."""
    if set(samples)!=set(SIDES) or set(profiles)!=set(SIDES):
        return
    top=[]
    for side in SIDES:
        s,p=samples[side],profiles[side]
        line=[v["ink"] for v in s["arm"]]
        if (not s["reliable"] or p["upper_skin"]>.28 or p["forearm"]<.40
                or p["wrist_skin"]<.16 or len(line)<9 or not all(line[:3]+line[5:9])):
            return
        if sum(distance(x,skin)<55 for x in line[5:9])<3:
            return
        top.extend(line[:3])
    ink=median([rgb(x) for x in top])
    if sum(distance(x,ink)<49 for x in top)>=5 and distance(ink,skin)>46:
        return ink


def visible_lining(samples,hood,skin):
    """Find a cuff of similar colour at slightly different heights on either arm."""
    def edges(side):
        line=[v["ink"] for v in samples[side]["arm"]]
        for i in range(3,7):
            x=line[i]
            if (x and line[i-1] and line[i+1] and distance(line[i-1],hood)<72
                    and distance(line[i+1],skin)<52 and distance(x,hood)>61
                    and distance(x,skin)>36):
                yield x
    for left in edges("left"):
        for right in edges("right"):
            if distance(left,right)<45:
                return median([rgb(left),rgb(right)])


def upper(im,d,a,pose,info,words,marks):
    if (d["glove"] or d["details62"].get("length") or
            re.search(r"short.sleeve|sleeveless|tank top",words)):
        return
    samples=a["local55"]["measurements"]
    cloth=arm_fabric(samples,info["profiles"],d["skin"])
    if not cloth:
        return
    if (not d["details63"].get("straps") and ("suspender" in words or
            distance(d["outer"],d["skin"])<43) and re.search("shirt|blouse",words)):
        l,r=[pose["joints"][k] for k in SIDES]
        crossed=(l[1][0]-r[1][0])*(l[2][0]-r[2][0])<0
        ink=fasteners(window(im,pose),cloth)
        if (ink and crossed and (distance(d["outer"],cloth)>50 or "rolled" in words)
                and min(v["forearm"] for v in info["profiles"].values())>.50):
            d.update(top="shirt",outer=cloth,inner=cloth,sleeve=cloth,rolled=True,arm_length="long")
            d["details63"].update(cross=True,straps=True)
            marks["straps"]=True
    elif ("jacket" in words and d["top"] in ("varsity","jacket","field","shirt")
            and not d["details63"].get("turnback") and distance(d["outer"],cloth)<54):
        cuff=visible_lining(samples,cloth,d["skin"])
        if cuff:
            d.update(top="jacket",sleeve=d["outer"],rolled=True,arm_length="long")
            d["details63"]["turnback"]=cuff
            marks["lining"]=cuff
            if "watch" in words and not any(h["kind"] for h in d["handwear"].values()):
                side=dial(im,pose)
                if side:
                    d["handwear"][side].update(kind="band",ink="#C89B44")
                    d["details63"]["dial"]=side
                    marks["watch"]=side
            if d["wear"]=="specs" and "curly" in a["description"]["hair"].lower():
                d["details60"].pop("locks",None)
                d["details63"]["curls"]=True


def cream(im,pose,d,shown,hidden):
    """A warm white glove is sometimes lost against paper. Check inside the contour."""
    art,mask=subject(im)
    data=np.array(art.convert("RGB"),float)
    w=max(3,round(.016*art.height))
    def zone(side,t):
        p=np.array(pose["joints"][side])
        if len(p)<13 or p[2,2]<.51:
            return np.empty((0,3))
        x,y=np.rint(p[2,:2]*(1-t)+p[12,:2]*t).astype(int)
        sl=np.s_[max(0,y-w):y+w,max(0,x-w):x+w]
        return data[sl][mask[sl].astype(bool)]
    parts=[zone(shown,t) for t in (.36,.53,.69)]
    if min(map(len,parts))<w*w*1.6:
        return
    color=median(np.concatenate(parts))
    if (min(rgb(color))<192 or max(rgb(color))>253 or np.ptp(rgb(color))>47
            or distance(color,d["skin"])<49 or distance(color,d["sleeve"])<41):
        return
    def count(arr):
        return np.count_nonzero(np.linalg.norm(arr-rgb(color),axis=1)<34)
    if (min(count(arr)/len(arr) for arr in parts)>.5 and
            min(count(zone(hidden,t)) for t in (.20,.35))>.27*w*w):
        return color


def tucked_hand(im,d,a,pose,info,marks):
    """Require a pale region at both cuffs even when one palm falls inside a pocket."""
    if (not d["tie"] or d["top"]!="shirt" or d["arm_length"]!="long" or d["rolled"]
            or d["glove"] not in (None,"wrist") or d["details61"].get("open_tips")
            or any(h["kind"]=="band" for h in d["handwear"].values())
            or all(h["ink"] and min(rgb(h["ink"]))>198 for h in d["handwear"].values())):
        return
    samples=a["local55"]["measurements"]
    profiles=info["profiles"]
    if set(samples)!=set(SIDES) or set(profiles)!=set(SIDES):
        return
    light,dark=sorted(SIDES,key=lambda k:-samples[k]["palm"]["light"])
    palm=samples[light]["palm"]
    hidden=samples[dark]["palm"]
    if (not hidden["ink"] or distance(hidden["ink"],d["cloth"])>49
            or hidden["dark"]<.60 or hidden["skin"]>.12 or palm["skin"]>.14
            or not palm["ink"] or not all(samples[k]["reliable"] and
                profiles[k]["end_cloth"]>.46 and profiles[k]["wrist_skin"]<.18 for k in SIDES)):
        return
    if (palm["light"]>=.34 and np.ptp(rgb(palm["ink"]))<=32
            and all(white_fold(im,pose,k) for k in SIDES)):
        tone="#E7E5EA"
    elif np.ptp(rgb(palm["ink"]))<=47 and min(rgb(palm["ink"]))>=150:
        tone=cream(im,pose,d,light,dark)
    else:
        return
    if not tone:
        return
    d.update(glove="wrist",glove_ink=tone)
    for h in d["handwear"].values():
        h.update(kind="wrist",ink=d["glove_ink"])
    d["details63"]["ivory"]=d["glove_ink"]
    marks["ivory"]=d["glove_ink"]
    if d["wear"]=="none" and d["haircut"]=="bob" and not re.search("long|braid|bob",a["description"]["hair"].lower()):
        art,mask=subject(im)
        sl=slice(round(.13*art.height),round(.17*art.height))
        pix=np.array(art.convert("RGB"),float)[sl][mask[sl].astype(bool)]
        if len(pix)>36 and (np.linalg.norm(pix-rgb(d["hair"]),axis=1)<43).mean()<.14:
            d["details63"]["crop"]=True
            marks["crop"]=True


def adjust(im,d,a,pose,info,marks):
    words=hints(a)
    tucked_hand(im,d,a,pose,info,marks)
    if d["bare"] or d["sailor"] or d["bow"] or d["tie"]:
        return
    upper(im,d,a,pose,info,words,marks)
    if d["details63"].get("turnback") or (
            d["rolled"] and re.search(r"\b(jacket|coat)\b",words)):
        lining=opening(window(im,pose),d)
        if lining:
            d.update(inner=lining)
            marks["lapels"]=lining
            if (d["wear"]=="specs" and "curly" in a["description"]["hair"].lower()
                    and d["haircut"]=="waves"):
                marks["curls"]=True
    if d["details63"].get("straps"):
        ink=fasteners(window(im,pose),d["outer"])
        if ink:
            marks["webbing"]=ink
            if (not re.search("watch|band|bracelet",words) and not dial(im,pose)
                    and d["accents"].get("strap") and d["details63"].get("cross")):
                side=d["accents"]["strap"]
                h=d["handwear"][side]
                if h["kind"]=="band" and np.ptp(rgb(h["ink"]))>40 and max(rgb(h["ink"]))<140:
                    h.update(kind=None,ink=None)
                    d["accents"].pop("strap")
                    marks["fold_shadow"]=side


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


def lapels(c,ink):
    c.ink.update(_ramp(ink,"PQSTUV"))
    c.put("body","mdrssrdm adUTTVda haSTTShh damUTmad dmdTTamd daaUSdad haddTadh daadUhad aadUSdaa mhdTTdah adXGGXda mdatvdam")
    c.put("jacket","..h--h.. .ha--ah. ..d--d.. hhG--Ghh adm--mda mda--adm ..d--h.. ..m--d.. .hd--dh. .ad--da. .d----d. dm----md",clear=True)
    for side in SIDES:
        c.put(side+"_sleeve","..h. .ahd ..ad",side,0,flip=side=="right")


def straps(c,ink):
    c.ink.update(_ramp(ink,"PQSTUV"))
    c.put("jacket",".Th..hT. .Td..dS. .T....T. .Q....S. .G....G. .T....S. .T....S. .S....T. .Q....Q. .G....G.")
    c.put("jacket",".S....T. .T....S. .S....S. ..T..T.. ..S..Q.. ...TS... ...GQ... ...ST... ...QQ... ...SS...", "back")
    c.put("jacket",".T....T. .S....S. .Q....Q. .S....S.", "top")
    for face in ("front","back","left","right"):
        c.put("jacket",{"front":"YXHGcHXY","back":"YXXYYXXY"}.get(face,"YXXY"),face,10)


def detail(c,d,marks):
    if marks.get("lapels"):
        lapels(c,marks["lapels"])
    if marks.get("curls"):
        c.put("hat","34....23 2......3 3......2 ........ ........ ........ 2......1 1......2")
        c.put("hat",".21..23. 21232112 1.11..12", "back",5)
        for side in SIDES:
            c.put("hat","..211323 ..G.2121 .2..121. ..1..21.",side,4,flip=side=="right")
    if marks.get("webbing"):
        straps(c,marks["webbing"])


def paint(d,marks):
    tex=build(d)
    if not marks:
        return tex
    c=Canvas(tex,d)
    detail(c,d,marks)
    tex=Image.fromarray(c.pixels)
    stats=audit(tex)
    if any(stats[k] for k in ("base_gaps","unused","partial_outer")):
        raise ValueError("보정 후 스킨의 UV가 유효하지 않습니다.")
    return tex
