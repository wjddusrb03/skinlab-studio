"""Classic design renderer. Versionless designs retain the original 4.0 pixel contract."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts
from src.inference.blueprint import OPTIONS, PIGMENTS, RIM, build as build40, paint, stamp
from src.inference.details import block, rgb, shade
from src.inference.finish import audit

PARTS = get_body_parts("classic")
CUTS = ("zip", "jacket", "shirt", "coat", "varsity", "knit")
CHOICES = {
    **OPTIONS,
    "top": OPTIONS["top"] + CUTS,
    "wear": OPTIONS["wear"] + ("hood",),
    "scarf": ("none", "left", "right"),
}
COLORS = (*PIGMENTS, "sleeve", "accent")
KEYS = set(CHOICES) | set(COLORS) | {"tights", "version", "beard"}


def _ramp(colour, keys):
    # Slightly cooler shade and brighter highlights keep folded dark fabric readable.
    ramp = {}
    for k, f, delta in zip(
        keys,
        (0.56, 0.74, 0.90, 1, 1.09, 1.18),
        ((0, 0, 5), (0, 0, 4), (0, 0, 2), (0, 0, 0), (6, 5, 5), (12, 10, 7)),
        strict=True,
    ):
        ramp[k] = tuple(np.clip(np.rint(np.multiply(colour, f) + delta), 0, 255).astype(int))
    return ramp


def _portrait(tile, c, d):
    head, shell = tile("head"), tile("hat")
    ink = _ramp(c["hair"], "nmdahl") | _ramp(c["outer"], "012345")
    ink.update(
        s=c["skin"],
        w=(255, 248, 233),
        i=c["iris"],
        p=shade(c["iris"], 0.41),
        k=(44, 33, 40),
        g=(85, 59, 52),
        r=shade(c["skin"], 0.84),
    )
    if not d["beard"]:
        # Leave skin visible below the eyes, even with the outer layer off.
        paint(head[6:, 1:7], c["skin"])
        blush = tuple(round(a * f) for a, f in zip(c["skin"], (1.0, 0.845, 0.84)))
        head[6, (1, 6)] = (*blush, 255)
        ink.update(e=shade(c["iris"], 1.47))
        stamp(head, ink, "rppssppr swissiws", y=4)
        if d["wear"] in {"none", "hood"}:
            stamp(head, ink, "rmmssmmr swpsspws swessews", y=3)
            head[3, (1, 2, 5, 6)] = (*shade(c["hair"], 0.53), 255)
    if d["haircut"] in {"bob", "waves"} and d["wear"] in {"none", "specs"}:
        loose = d["haircut"] == "waves"
        for side in ("left", "right", "back"):
            hair = tile("hat", side)
            stamp(
                hair,
                ink,
                "mdaahadm daahlhad aahhadha hhadmahl hdamdahl madmahad ddmahama mnaaadmd"
                if loose
                else "maahddam dahhlahd ahlaahha hhaadmha daammdad mdadhadm mddhaamm ndamdmnd",
                flip=side == "right",
            )
        if loose:
            stamp(
                shell,
                ink,
                "mdahhmdh dahha--a aha---dh hm-----a a------h h------a l------d d------m",
            )
        else:
            stamp(
                shell,
                ink,
                "mdahhadm dahllhad hhahdaha mddmdmdm d------d a------a d------d m------m",
            )
    if d["wear"] == "specs":
        # Align the lower rims with the pupils on the base UV to avoid parallax.
        ink["u"] = tuple(round(a * 0.58 + b * 0.42) for a, b in zip(c["skin"], ink["k"]))
        stamp(shell, ink, ".kk..kk. k--kk--k g------g .--..--.", y=3)
        if not d["beard"]:
            stamp(head, ink, "hwissiwh huussuuh", y=5)
        for face in ("left", "right"):
            stamp(tile("hat", face), ink, "kkkg....", y=4, flip=face == "right")
    if d["wear"] == "hood":
        for face in ("left", "right", "back", "top"):
            material = tile("hat", face)
            lines = {
                "back": "34423443 33423433 23323332 23333332 12333321 21233212 34211243 12344321",
                "top": "23322332 33423433 33423443 43323334 43333334 33333333 33444433 23333332",
            }.get(face, "33444433 21333433 10333332 01234332 01233321 10232112 21331223 32123331")
            stamp(material, ink, lines, flip=face == "right")
            tile("head", face)[:] = material
        paint(shell, c["outer"])
        stamp(shell, ink, "34455443 32----23 1-l-hl-1 0------0 0------0 1------1 2------2 3------3")
        stamp(head, ink, "nnnnnnnn nmdahdmn dhldmhhd")
        if not d["beard"]:
            stamp(head, ink, "mppssppm", y=3)
    if d["haircut"] == "sweep" and d["wear"] == "none":
        # The part and the fringe turn over the outer edge of the crown.
        stamp(
            tile("hat", "top"),
            ink,
            "daaaamda ahhhadah hllhaadh llhaamda hhaadmah ahhhdmda dahhhdma mdalhdmh",
        )
        stamp(shell, ink, "mdalhdmh dahhd-ma aham--dh ha-----d m------m")
        if not d["beard"]:
            stamp(head, ink, "hppsspph", y=3)
        for side in ("left", "right", "back"):
            stamp(
                tile("hat", side), ink, "mdahhhad dahllhaa aahhadad mddmddmm", flip=side == "right"
            )
            if side != "back":
                stamp(tile("hat", side), ink, "md---mdd m-----mm", y=3, flip=side == "right")
                if not d["beard"]:
                    stamp(
                        tile("head", side),
                        ink,
                        "ddmmmdam mssdmmdm rssssmmd ssssssrr",
                        y=3,
                        flip=side == "right",
                    )
            else:
                stamp(tile("hat", side), ink, "mdamddmd .mm.nmm. ..n..n..", y=3)


def _coat(tile, d, ink):
    for plane in RIM:
        body = tile("body", plane)
        layer = tile("jacket", plane)
        layer[:] = 0
        if body.shape[1] == 4:
            stamp(body, ink, "daaa aahd aadd daam daam daam daad daad addm dham ddad mmmm")
        else:
            stamp(
                body,
                ink,
                "daaaaadd ahhaaaad dhhaaaad daaaadad daaadaad mdadaadm mdadaadm "
                "ddaaadad dahaaadd aadaadda dddaaadd mmmmmmmm",
            )
        if d["top"] == "varsity":
            stamp(
                layer,
                ink,
                "cccc aaaa cccc" if body.shape[1] == 4 else "cccccccc aaaaaaaa cccccccc",
                y=9,
            )
        if d["top"] == "shirt" and d["legs"] == "pleats":
            for y, key in enumerate("fbv", 9):
                body[y] = (*ink[key], 255)
    upper = tile("body")
    front = tile("jacket")
    back = tile("jacket", "back")
    top = d["top"]
    if top in {"zip", "varsity", "jacket"}:
        stamp(
            upper,
            ink,
            "aassssaa aaiiiiaa darijrad daqiiqad daqiiqad daqijqad daqiiqad "
            "daqiiqad daqriqad ddqiiqdd ddqiiqdd mmqrrqmm",
        )
        if top == "zip":
            stamp(
                upper,
                ink,
                "nmssssmn nmirrimn damiimad damijmad damijmad damijmad damiimad "
                "damrimad damiimad damiimad mdmirmdm mmmiimmm",
            )
            stamp(
                front,
                ink,
                "lh....hl .w....w. .w....w. .w....w. .w....w. .g....g. "
                "..n..n.. .ln..nl. hdm..mdh adm..mda ddd..gdd mmm..mmm",
            )
            if d["wear"] != "hood":
                stamp(back, ink, "mhhaaahm daaaaaad .mdaadm. ..mddm.. ...mm...")
            else:
                stamp(back, ink, "nmmddmmn dlhddhld .dhhhhd. ..dddd..")
        elif top == "varsity":
            stamp(
                front,
                ink,
                "ac....ca .ac..ca. ..c..c.. ..a..a.. ..c..c.. ..a..a.. .ca..ac. "
                "c.c..c.c ..a..a.. cca..acc aaa..aaa ccg..gcc",
            )
            stamp(back, ink, "maccccam ..maam..")
        else:
            stamp(
                front,
                ink,
                "ahl..lha .lh..hl. .am..ma. ..m..m.. ..m..g.. ..m..m.. "
                ".hm..mg. dm....md ..m..m.. ..m..g.. dad..dad mmm..mmm",
            )
    elif top == "shirt":
        stamp(
            upper,
            ink,
            "aassssaa aaasssad daassnad daamdahd daaadaad ddamdaad adaddadd dahmdada mddmadam",
        )
        stamp(
            front,
            ink,
            ".hm..mh. .lh..hl. .hn..nh. ...mt... ....l... ...md... ....l... ...md... ....l...",
        )
        stamp(back, ink, ".maaaam. .hhhhhh. ...dd...")
        if d["legs"] == "pleats":
            stamp(front, ink, "ffvffvff bbbggbbb vffvvffv", y=9)
    elif top == "coat":
        stamp(
            front,
            ink,
            "hhaaaahh dhdiidhd .alrrla. .llnnll. .nllln.. ..nlm... "
            "...k.... .l.m..l. hm.k..mh nm.m..mn ...k.... ...m....",
        )
        stamp(
            back,
            ink,
            "mhhaahhm .mddddm. ...nm... ...mh... ...mh... ...mh... ...mh... ...mh... mmmmmmmm",
        )
        # Carry the coat hem around the thighs, preserving the denim below.
        for side in ("left", "right"):
            for plane in RIM:
                layer = tile(side + "_pants", plane)
                layer[:4] = 0
                stamp(layer, ink, "haam daam mmmn", flip=(side == "left") == (plane == "front"))
    elif top == "knit":
        stamp(front, ink, ".mssssm. ..maam..")
        for plane in RIM:
            tile("jacket", plane)[10:] = (*ink["d"], 255)


def _sleeves(tile, d, c, ink):
    for side in ("left", "right"):
        for plane in (*RIM, "top"):
            base = tile(side + "_arm", plane)
            layer = tile(side + "_sleeve", plane)
            layer[:] = 0
            if plane == "top":
                paint(base, c["sleeve"])
                stamp(layer, ink, "yccc cyyc yyyc cccc")
                continue
            flip = (side == "left") != (plane == "back")
            stamp(base, ink, "yccx ccxx yccx cccx ccyx yxxx xycc ccxx yccx xxxx", flip=flip)
            stamp(layer, ink, "yycc ycc. .... .... ..x. .x.. yy..", flip=flip)
            stamp(
                layer,
                ink,
                "xxxx uuux" if d["top"] != "varsity" else "aaaa cccc aaaa",
                y=8 if d["top"] != "varsity" else 7,
            )
            if d["top"] == "shirt" and plane == "front":
                stamp(layer, ink, ".l..", y=9, flip=flip)


def _accessories(tile, c, d, ink):
    front = tile("jacket")
    if d["haircut"] == "waves" and d["top"] in CUTS:
        ink.update(_ramp(c["hair"], "012345"))
        stamp(front, ink, "342....3 453....2 341....1 53...... 432..... 143..... .32..... .1......")
        stamp(
            tile("jacket", "back"),
            ink,
            "12432432 23434354 35423443 44312431 43124324 31243143 .1432142 .232.13. ..1.....",
        )
    if d["scarf"] != "none":
        ink.update(_ramp(c["accent"], "012345"))
        for plane in RIM:
            lines = "4343 3223" if plane in ("left", "right") else "43344334 22323322"
            stamp(tile("jacket", plane), ink, lines)
        stamp(
            front,
            ink,
            "23445432 34222345 32345231 .112431. ....432. ....432. ....432. "
            "....431. ....321. ....1.1.",
            flip=d["scarf"] == "left",
        )
        for side in ("left", "right"):
            stamp(tile(side + "_sleeve"), ink, "3... 2...", flip=side == "right")
            stamp(tile(side + "_sleeve", "back"), ink, "3... 2...", flip=side == "left")
    if d["footwear"] == "boots" and d["legs"] != "pleats":
        for side in ("left", "right"):
            boot = tile(side + "_pants")
            for plane in RIM:
                panel = tile(side + "_pants", plane)
                paint(panel[7], c["cloth"], 0.64)
                paint(panel[8], c["cloth"], 1.06)
                paint(tile(side + "_leg", plane)[8], c["cloth"])
            paint(boot[9], c["shoe"], 0.68)
            paint(boot[9, 1:3], c["shoe"], 1.46)
            paint(boot[10, 1:3], c["shoe"], 1.18)
    if d["legs"] == "cargo" and d["top"] != "coat":
        for side in ("left", "right"):
            leg = tile(side + "_pants")
            outside = tile(side + "_pants", side)
            for y, factor in enumerate((1.1, 0.66, 0.97, 0.96, 0.76), 2):
                paint(leg[y, :2] if side == "right" else leg[y, -2:], c["cloth"], factor)
                paint(outside[y, 1:] if side == "right" else outside[y, :3], c["cloth"], factor)
    if d["legs"] == "pleats" and d["tights"] is not None:
        for side in ("left", "right"):
            for plane in RIM:
                skirt = tile(side + "_pants", plane)
                under = tile(side + "_leg", plane)
                skirt[6:10] = 0
                for x, f in enumerate((0.80, 1, 1.07, 0.89)):
                    paint(under[6:10, x], c["tights"], f * 0.8)
                    paint(under[6, x], c["tights"], f * 0.6)
                paint(skirt[5], c["cloth"], 0.89)
                if plane == "front":
                    paint(skirt[10, 1:3], c["shoe"], 1.55)
    if d["footwear"] == "sneakers" and d["legs"] != "pleats":
        for side in ("left", "right"):
            stamp(tile(side + "_pants"), ink, ".ww. ....", y=9)


def _finishing(tile, c, d):
    """Individual finishing touches, kept separate so reviewed drafts can be replayed."""
    if d["wear"] == "specs" and not d["beard"]:
        lenses = dict(
            w=(247, 237, 221), p=shade(c["iris"], 0.39), i=c["iris"], r=(83, 51, 48), s=c["skin"]
        )
        stamp(tile("head"), lenses, ".wpsspw. .wissiw. .rrssrr.", y=4)
    for side in ("left", "right"):
        front = tile(side + "_pants")
        mirror = side == "left"
        if d["legs"] == "cargo" and d["top"] != "coat":
            # Wrap the shadow under the flap around the forward edge.
            fabric = _ramp(c["cloth"], "012345")
            stamp(front, fabric, "54.. 11.. 42.. 32.. 21..", y=2, flip=mirror)
            stamp(tile(side + "_pants", side), fabric, ".445 .111 .234 .233 .112", y=2, flip=mirror)
        if d["legs"] == "pleats" and d["tights"] and d["footwear"] == "loafers":
            leather = _ramp(c["shoe"], "012345")
            for face in RIM:
                panel = tile(side + "_pants", face)
                stamp(panel, leather, "1111 3443 0000", y=9)
            stamp(front, leather, "1551 3543", y=9, flip=mirror)


def check_skin(image, d):
    """Reject holes, bleed beyond UVs, and foreign pigment on exposed hands or chin."""
    stats = audit(image)
    if any(stats[k] for k in ("base_gaps", "partial_outer", "unused")):
        raise ValueError("기본 레이어 또는 UV에 오류가 있어 내보내기를 중단했습니다.")
    a = np.asarray(image)
    skin = rgb(d["skin"])
    if not d["beard"]:
        base, overlay = (block(a, PARTS, part) for part in ("head", "hat"))
        if (
            not np.all(base[7, 1:7, :3] == skin)
            or overlay[7, 1:7, 3].any()
            or not np.all(base[6, 3:5, :3] == skin)
            or overlay[6, 3:5, 3].any()
        ):
            raise ValueError("턱에 피부색 이외의 픽셀이 있습니다.")
    short = d["top"] == "tee"
    for side in ("left", "right"):
        for plane in (*RIM, "bottom"):
            arm = block(a, PARTS, side + "_arm", plane)
            sleeve = block(a, PARTS, side + "_sleeve", plane)
            first = 0 if plane == "bottom" else 4 if short else 10
            factors = (
                [0.93] * 4
                if not first
                else ([0.91, 1, 1, 1, 0.98, 1, 1, 0.94] if short else [0.92, 1])
            )
            target = np.array([shade(skin, f) for f in factors])
            if sleeve[first:, :, 3].any() or not np.all(arm[first:, :, :3] == target[:, None]):
                raise ValueError("노출된 팔 또는 손에 옷 색이 있습니다.")
    return stats


def build(d):
    if not isinstance(d, dict):
        raise ValueError("설계 JSON 객체 한 개를 입력하세요.")
    if "version" not in d:
        return build40(d)
    if d["version"] == "4.2":
        from src.inference.stitch42 import build as build42

        return build42(d)
    if (
        set(d) - {"finish"} != KEYS
        or d["version"] != "4.1"
        or type(d.get("finish", False)) is not bool
    ):
        raise ValueError("4.1 설계 항목을 확인하세요.")
    for key, choices in CHOICES.items():
        if d[key] not in choices:
            raise ValueError(key + " · " + ", ".join(choices))
    c = {k: rgb(d[k]) for k in COLORS}
    if d["tights"] is not None:
        c["tights"] = rgb(d["tights"])
    legacy = {k: d[k] for k in (*OPTIONS, *PIGMENTS, "beard")}
    if d["top"] in CUTS:
        legacy["top"] = "field"
    if d["wear"] == "hood":
        legacy["wear"] = "none"
    a = np.array(build40(legacy))

    def tile(part, plane="front"):
        return block(a, PARTS, part, plane)

    _portrait(tile, c, d)
    ink = _ramp(c["outer"], "nmdahl") | _ramp(c["inner"], "oqrijz") | _ramp(c["sleeve"], "euxcyw")
    ink.update(
        s=c["skin"],
        w=(255, 245, 218),
        g=(217, 182, 111),
        k=(24, 21, 26),
        t=shade(c["outer"], 1.12),
        f=c["cloth"],
        v=shade(c["cloth"], 0.84),
        b=shade(c["shoe"], 0.83),
    )
    if d["top"] in CUTS:
        _coat(tile, d, ink)
    if d["top"] in CUTS or d["top"] == "puffer":
        _sleeves(tile, d, c, ink)
    _accessories(tile, c, d, ink)
    if d.get("finish"):
        _finishing(tile, c, d)
    result = Image.fromarray(a)
    check_skin(result, d)
    return result
