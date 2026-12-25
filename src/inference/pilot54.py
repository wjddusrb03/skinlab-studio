"""Opt-in fabric detail study after 5.4. Never used by the locked reader."""

import re
import numpy as np
from PIL import Image

from src.inference.atelier54 import build, base
from src.inference.auto49 import extend
from src.inference.auto54 import finish
from src.inference.details import rgb
from src.inference.finish import audit
from src.inference.reference import subject
from src.inference.stitch42 import Canvas
from src.inference.blueprint import RIM


def sample(pic, ev, d):
    if not ev.get("origin") or min(ev["scale"]) < 32:
        return {}
    art, mask = subject(pic)
    u, v = ev["origin"]
    w, h = ev["scale"]
    yy, xx = np.nonzero(mask)
    x, y = (xx - u) / w, (yy - v) / h
    p = np.asarray(art.convert("RGB"))[yy, xx].astype(float)
    white = (p.min(axis=1) > 196) & (np.ptp(p, axis=1) < 19)

    def density(zone):
        return float(white[zone].mean()) if zone.sum() > 12 else 0.0

    def median(zone):
        return np.median(p[zone], axis=0) if zone.sum() > 12 else np.array([-500.0] * 3)

    cuffs = []
    trim = []
    for arm in [x, -x]:
        section = (arm > 0.36) & (arm < 1.15)
        cuffs.append(density(section & (y > 0.62) & (y < 0.98)))
        trim.append(density(section & (y > 0.25) & (y < 0.67)))
    calf = median((yy / art.height > 0.825) & (yy / art.height < 0.92))
    textile = median((abs(x) < 0.30) & (y > 0.73) & (y < 0.95))
    return dict(cuffs=min(cuffs), trim=min(trim), calf=calf.tolist(), textile=textile.tolist())


def refine(pic, old, a, ev, meta):
    desc = a["description"]
    features = {}
    if desc["framing"] != "full":
        return old, features
    d = extend(old)
    text = " ".join([desc["top"], a.get("focus", {}).get("detail", "")]).lower()
    m = sample(pic, ev, d)
    if not m:
        return old, features
    ends = finish(d)
    if (
        ends["rolled"]
        and m["cuffs"] > 0.10
        and re.search(r"(white|ivory|cream)", text)
        and min(rgb(d["sleeve"])) < 220
    ):
        features["contrast_cuffs"] = True
    if d.get("tie") and "sailor" in text and not d.get("bow"):
        d = dict(
            base(d),
            version="5.4",
            updo=d.get("updo"),
            compact=False,
            sailor=d["tie"],
            tie=None,
            **ends,
        )
        features["kerchief"] = True
    if (
        d.get("sailor")
        and d["arm_length"] == "short"
        and not ends["bare"]
        and m["trim"] > 0.02
        and "white" in text
    ):
        features["trim"] = True
    if (
        d.get("glove") == "long"
        and d.get("bare")
        and len(meta.get("bands", {})) == 2
        and min(min(side["forearm"], side["wrist"]) for side in meta["bands"].values()) > 0.46
    ):
        d = dict(d, glove="wrist")
        features["wrist"] = True
    if d.get("long_skirt") and d.get("legs") == "pleats":
        if (
            np.linalg.norm(np.subtract(m["calf"], rgb(d["skin"]))) < 23
            and np.linalg.norm(np.subtract(m["calf"], rgb(d["cloth"]))) > 30
        ):
            features["calf"] = True
        if (
            d.get("bare")
            and "dress" in text
            and np.linalg.norm(np.subtract(rgb(d["skin"]), rgb(d["outer"]))) < 20
            and np.linalg.norm(np.subtract(m["textile"], rgb(d["cloth"]))) < 26
            and np.linalg.norm(np.subtract(m["textile"], rgb(d["skin"]))) > 29
        ):
            d = dict(d, outer=d["cloth"], sleeve=d["cloth"])
            features["bodice"] = True
    if (
        d.get("footwear") == "boots"
        and d["legs"] != "pleats"
        and re.search(r"high|tall", desc["shoes"], re.I)
    ):
        if np.linalg.norm(np.subtract(m["calf"], rgb(d["shoe"]))) < 30:
            features["boots"] = True
    return (d if features else old), features


def paint(d, features):
    skin = build(d)
    if not features:
        return skin
    c = Canvas(skin, d)
    for side in ("right", "left"):
        arm, sleeve = side + "_arm", side + "_sleeve"
        leg, trouser = side + "_leg", side + "_pants"
        for face in RIM:
            flip = side == "left"
            if features.get("contrast_cuffs"):
                c.put(arm, "qwwq cqqc", face, 5, flip)
                c.put(sleeve, "qwwq wqqc", face, 5, flip)
            if features.get("trim"):
                c.put(arm, "qzzq", face, 2, flip)
                c.put(sleeve, "qzzq", face, 2, flip)
            if features.get("calf"):
                c.tile(trouser, face)[6:9] = 0
                c.put(leg, "rrrs rsss sssr", face, 6, flip)
                c.put(trouser, "utfu", face, 5, flip)
            if features.get("boots"):
                c.tile(trouser, face)[5:10] = 0
                c.put(leg, "BCDB BCCB BDCC BBCB BCDB", face, 5, flip)
                c.put(trouser, "CDDC B..B .D.. B..B BCCB", face, 5, flip)
    result = Image.fromarray(c.pixels)
    stats = audit(result)
    if any(stats[k] for k in ("base_gaps", "unused", "partial_outer")):
        raise ValueError("UV coverage failed")
    return result
