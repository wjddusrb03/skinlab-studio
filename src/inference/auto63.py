"""Separate sleeve fabric, turned lining and skin even when the torso is occluded."""
from copy import deepcopy
import re
import numpy as np
from .auto52 import changes
from .auto55 import distance
from .auto58 import hints, SIDES
from .auto62 import read_design as previous
from .atelier62 import base
from .pilot59 import median
from .pilot62 import refine, layers
from .details import rgb
from .reference import prepare, subject


def rolled_material(d, pose, samples, profiles, words):
    """Use both upper arms, not the skin or accessory in front of the sternum."""
    if (not re.search(r"\b(?:rolled(?:[ -]up)?|pushed up) sleeves?\b", words)
            or re.search(r"short.sleeve|sleeveless|tank top", words)
            or d["glove"] or d["bare"] or d["details62"].get("length")
            or set(samples) != set(SIDES) or set(profiles) != set(SIDES)):
        return
    straps = "suspender" in words
    if straps:
        l,r = [pose["joints"][k] for k in SIDES]
        if ((l[1][0]-r[1][0])*(l[2][0]-r[2][0]) >= 0
                or d["tie"] or d["bow"] or not re.search("shirt|blouse",words)):
            return
    elif "jacket" not in words or d["top"] not in ("jacket","varsity","shirt","field","zip"):
        return
    tops, trims = [], []
    for side in SIDES:
        p,s = profiles[side],samples[side]
        line = [x["ink"] for x in s["arm"]]
        if (not s["reliable"] or len(line)<9 or not all(line[:9])
                or p["upper_skin"]>.23 or p["forearm"]<.49 or p["wrist_skin"]<.28
                or p["end_cloth"]>.22):
            return
        tops.extend(line[:3])
        trims.append(line[3])
        if sum(distance(d["skin"], x)<60 for x in line[4:9])<4:
            return
    fabric = median([rgb(x) for x in tops])
    if distance(fabric,d["skin"])<43 or max(distance(fabric,x) for x in tops)>56:
        return
    if straps:
        return fabric, None
    if distance(d["outer"],fabric)>65:
        return
    trim = median([rgb(x) for x in trims])
    lining = (distance(*trims)<40 and distance(trim,d["skin"])>44 and distance(trim,fabric)>51)
    return d["outer"], trim if lining else None


def dial(im,pose):
    art,valid=subject(im)
    pixels=np.array(art.convert("RGB"),float)
    rad=max(3,round(art.height*.022))
    scores={}
    for k in SIDES:
        x,y=np.rint(pose["joints"][k][2][:2]).astype(int)
        sl=np.s_[max(0,y-rad):y+rad,max(0,x-rad):x+rad]
        q=pixels[sl][valid[sl].astype(bool)]
        if len(q)<rad*rad:
            return
        r,g,b=q.T
        scores[k]=((g-b>52)&(r-g<53)&(r>172)).mean()
    if max(scores.values())>.08 and min(scores.values())<max(scores.values())*.32:
        return max(scores,key=scores.get)


def contour(im,d,marks):
    art,valid=subject(im)
    pixels=np.asarray(art.convert("RGB"),float)
    def band(lo,hi):
        sl=slice(round(art.height*lo),round(art.height*hi))
        return pixels[sl][valid[sl].astype(bool)]
    upper,neck=band(0,.036),band(.133,.17)
    if min(len(upper),len(neck))<22:
        return
    def fraction(zone):
        return (np.linalg.norm(zone-rgb(d["hair"]),axis=1)<52).mean()
    if (d["wear"]=="specs" and d["bow"] and not d["compact"] and d["legs"]=="pleats"
            and d["fringe"]=="braid" and d["haircut"]=="bob" and not d["beard"]
            and fraction(upper)>.32 and fraction(neck)<.14):
        marks["crown"]=True
    if marks.get("cross") and d["wear"]=="none" and d["haircut"]=="waves":
        tone=median(upper)
        if (fraction(upper)<.16 and max(rgb(tone))<95 and distance(tone,d["skin"])>70):
            d["hair"]=tone
        marks["crop"]=True


def correct(im,d,a,pose,info,marks):
    words=hints(a)
    material=rolled_material(d,pose,a["local55"]["measurements"],info["profiles"],words)
    if material:
        cloth,trim=material
        d.update(outer=cloth,sleeve=cloth,arm_length="long",rolled=True)
        if "suspender" in words:
            d.update(top="shirt",inner=cloth)
            marks.update(cross=True,straps=True)
        else:
            if d["top"]=="varsity":
                d.update(top="jacket")
            marks["turnback"]=trim or cloth
            if "watch" in words and not any(h["kind"] for h in d["handwear"].values()):
                side=dial(im,pose)
                if side:
                    d["handwear"][side].update(kind="band",ink="#CB9A42")
                    marks["dial"]=side
            if "curly" in a["description"]["hair"].lower() and d["wear"]=="specs":
                d["details60"].pop("locks",None)
                marks["curls"]=True
    if marks.get("cross") or d["fringe"]=="braid":
        contour(im,d,marks)


def combine(im,old,a,pose,info):
    revised, marks = refine(im,old,a,pose,info)
    d = layers(revised,info)
    if pose and a["description"]["framing"]=="full":
        trial, details = deepcopy(d),marks.copy()
        correct(im,trial,a,pose,info,details)
        if details!=marks or trial!=d:
            try:
                base(trial)
            except ValueError:
                pass
            else:
                d,marks=trial,details
    meta=dict(info,ends={k:d[k] for k in info["ends"]},
              **{k:d[k] for k in ("handwear","sailor","compact","updo","features",
                  "accents","finishing","tailoring","couture","details60","details61","details62")},
              decisions=list(marks),details63=marks)
    if not marks:
        return old,meta
    return dict(d,version="6.3",details63=marks),meta


def read_design(reference,reviewer):
    old,a=previous(reference,reviewer)
    d,info=combine(prepare(reference),old,a,a["pose55"],a["local62"])
    delta=changes(old,d)
    return d,dict(a,reader="6.3",local63=info,changes63=delta,since62=delta)
