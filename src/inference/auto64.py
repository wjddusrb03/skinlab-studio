"""Track cloth through occlusion and check silhouette against the upper and lower contours."""
from copy import deepcopy
import re

import numpy as np

from .atelier64 import base
from .auto52 import changes
from .auto55 import distance
from .auto58 import SIDES, hints
from .auto63 import read_design as previous
from .details import rgb
from .neck57 import window
from .pilot59 import median
from .pilot63 import layers, refine
from .reference import prepare, subject


def pair_colour(patch, cloth):
    """Find two long similar tracks, allowing a shifted centre on a turned torso."""
    if patch is None:
        return
    pixels, valid = patch
    rows = []
    for y in range(26, 72):
        p = pixels[y]
        delta = np.linalg.norm(p - rgb(cloth), axis=1)
        xs = np.flatnonzero((delta > 84) & valid[y] & (p.mean(1) < np.mean(rgb(cloth))-42))
        runs = [b for b in np.split(xs, np.where(np.diff(xs)>2)[0]+1) if 4<=len(b)<=18]
        pairs = []
        for i,left in enumerate(runs):
            for right in runs[i+1:]:
                mid = slice(left[-1]+1, right[0])
                width = right.mean()-left.mean()
                if not 33<width<82 or np.mean((delta[mid]<53)&valid[y,mid])<.52:
                    continue
                a,b = median(p[left]), median(p[right])
                if distance(a,b)<40:
                    pairs.append((left.mean(),right.mean(),a,b))
        if pairs:
            rows.append(max(pairs,key=lambda v:v[1]-v[0]))
    if len(rows)<18:
        return
    pos = np.array([v[:2] for v in rows])
    ink = median([rgb(c) for v in rows for c in v[2:]])
    keep = np.max(abs(pos-np.median(pos,axis=0)),axis=1)<9
    if sum(ok and max(distance(ink,c) for c in v[2:])<40 for ok,v in zip(keep,rows))>=16:
        return ink


def centre_panel(patch, d):
    if patch is None or d["high_collar"]:
        return
    pixels,valid = patch
    rows = pixels[44:92]
    side = (np.linalg.norm(rows-rgb(d["outer"]),axis=2)<63)&valid[44:92]
    good = (side[:,4:21].mean(1)>.47)&(side[:,79:96].mean(1)>.47)
    if good.sum()<27:
        return
    for x in (50,42,58):
        band = rows[:,x-8:x+8]
        tone = median(band[good].reshape(-1,3))
        if min(distance(tone,d[k]) for k in ("skin","outer"))<68:
            continue
        support = (np.linalg.norm(band-rgb(tone),axis=2)<45)&valid[44:92,x-8:x+8]
        hits = np.flatnonzero(good & (support.mean(1)>.66))
        if len(hits)>=25 and hits[0]<11 and hits[-1]>36:
            return tone


def fasten(im,d,a,pose,info,words,marks):
    if d["tie"] or d["bow"] or d["sailor"] or d["bare"]:
        return
    if "suspender" in words and d["rolled"] and not marks.get("webbing"):
        samples = a["local55"]["measurements"]
        if not all(k in samples and samples[k]["reliable"] for k in SIDES):
            return
        swatches = [t["ink"] for k in SIDES for t in samples[k]["arm"][:3] if t["ink"]]
        if len(swatches)<5:
            return
        cloth = median([rgb(x) for x in swatches])
        if sum(distance(x,cloth)<47 for x in swatches)<5:
            return
        straps = pair_colour(window(im,pose),cloth)
        if straps:
            d.update(top="shirt",sleeve=cloth,outer=cloth,inner=cloth)
            d["details63"].update(cross=True,straps=True)
            marks.update(webbing=straps,straps=True)
    elif re.search(r"\b(jacket|coat|blazer)\b",words) and not marks.get("lapels"):
        if d["rolled"] or "open" in words:
            shirt = centre_panel(window(im,pose),d)
            if shirt:
                d.update(inner=shirt)
                marks["lapels"]=shirt


def silhouette(im,d,a,pose,info,words,marks):
    hair = a["description"]["hair"].lower()
    bun = re.search(r"updo|\bbun\b|top.?knot",hair)
    puff = re.search(r"puff(?:ed|y)?[ -](?:short[ -])?sleeve",words)
    if puff and not (d["rolled"] or d["glove"] or d["bare"]):
        if all(p.get("upper_cloth",0)>.32 and p.get("forearm",0)>.57 and
               p.get("wrist_skin",0)>.35 for p in (info["profiles"].get(k,{}) for k in SIDES)):
            d["arm_length"]="short"
            marks["puff"]=True
    if not (bun or puff or "short" in hair or d["legs"]=="pleats"):
        return
    art,mask=subject(im)
    data=np.asarray(art.convert("RGB"),float)
    def band(y,z):
        sl=slice(round(y*art.height),round(z*art.height))
        return data[sl][mask[sl].astype(bool)]
    if d["legs"]=="pleats" and not d["tights"] and d["long_skirt"] and (puff or bun):
        if all(len(zone)>30 and (np.linalg.norm(zone-rgb(d["cloth"]),axis=1)<50).mean()>.57
               for zone in (band(.68,.72),band(.75,.79))):
            marks["hem"]=True
    if bun and d["haircut"]=="bun" and d["wear"] in ("specs","none"):
        top=band(.005,.038)
        if len(top)>25 and distance(d["hair"],median(top))<64:
            marks["bun"]=True
    if (not bun and "short" in hair and d["wear"]=="none" and
            distance(d["hair"],d["skin"])<39 and not d["beard"]):
        top=band(.004,.025)
        if len(top)>38:
            shade=median(top)
            if max(rgb(shade))<104 and distance(shade,d["skin"])>64:
                d["hair"]=shade
                marks.update(trim=True,tone=shade)


def combine(im,old,a,pose,info):
    revised,marks=refine(im,old,a,pose,info)
    d=layers(revised,info)
    if pose and a["description"]["framing"]=="full":
        words=hints(a)
        for rule in (fasten,silhouette):
            trial,extra=deepcopy(d),marks.copy()
            rule(im,trial,a,pose,info,words,extra)
            if extra!=marks:
                try:
                    base(dict(trial,version="6.4",details64=extra))
                except ValueError:
                    continue
                d,marks=trial,extra
    meta=dict(info,ends={k:d[k] for k in info["ends"]},
              **{k:d[k] for k in ("handwear","sailor","compact","updo","features",
                  "accents","finishing","tailoring","couture","details60","details61","details62","details63")},
              decisions=list(marks),details64=marks)
    if not marks:
        return old,meta
    return dict(d,version="6.4",details64=marks),meta


def read_design(reference,reviewer):
    old,a=previous(reference,reviewer)
    d,info=combine(prepare(reference),old,a,a["pose55"],a["local63"])
    delta=changes(old,d)
    return d,dict(a,reader="6.4",local64=info,changes64=delta,since63=delta)
