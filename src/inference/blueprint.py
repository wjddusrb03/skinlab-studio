"""Build a new Classic atlas using a human-readable design brief and a fixed UV rig.

All style choices are explicit. The builder sees no case identifiers or base skins.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image

from src.data.skin_format import get_body_parts
from src.inference.details import block, rgb, shade
from src.inference.legwear import draw_legs
from src.inference.retouch import validate_skin


OPTIONS = {
    "haircut": ("crop", "sweep", "bun", "bob", "coils", "waves"),
    "wear": ("none", "band", "shades", "specs", "beret"),
    "top": ("field", "tee", "stripe", "hoodie", "cardigan", "puffer"),
    "legs": ("cargo", "jeans", "wide", "pleats"),
    "footwear": ("boots", "sneakers", "loafers"),
}
PIGMENTS = ("skin", "hair", "iris", "outer", "inner", "cloth", "shoe")
RIM = ("front", "right", "left", "back")


def swatches(base):
    return [shade(base, f) for f in (0.61, 0.8, 0.93, 1.0, 1.12, 1.26)]


def stamp(tile, ink, lines, *, y=0, x=0, flip=False):
    for j, line in enumerate(lines.split(), y):
        for i, c in enumerate(line[::-1] if flip else line, x):
            if c != ".":
                tile[j, i] = (*ink[c], 255) if c != "-" else 0


def paint(tile, c, f=1):
    tile[...] = (*shade(c, f), 255)


def strands(tile, base, offset=0):
    y, x = np.indices(tile.shape[:2])
    k = np.array([0.96, 1.04, 1.02, 0.95, 1.02, 1.07, 0.94, 1.0])
    weight = k[(x + (y // 3) + offset) % 8] + 0.033 * ((2 * x + y * 5 + offset) % 5 - 2)
    tile[:, :, :3] = np.clip(np.multiply.outer(weight, base), 0, 255).astype(np.uint8)
    tile[:, :, 3] = 255


FRINGES = {
    "crop": "hHhlHlhH HlHhhlhl hhhlhmhh .m...m..",
    "sweep": "hllhHlhl hHll..lh Hhl....h hl.....h h.......",
    "bun": "nHlhmHlm hllmmHhl hlm..mhl hh....hh m......h h......m",
    "coils": "hHHmhllh HhmHHhhl mhHlHhmH H..m.h.h h.......",
    "bob": "hlhhlhlH HlHllHlH llhllhll hhmhmhhm h......h h......h l......m m......m",
    "waves": "lHhhmlhl mhl..HlH ll....hh hh....ll h......h l......h h......m m......h",
}


def portrait(view, c, style, wear, beard):
    h0, h1, h2, h3, h4, h5 = swatches(c["hair"])
    skin = c["skin"]
    ink = {
        "m": h1,
        "h": h3,
        "l": h4,
        "H": h5,
        "n": h0,
        "s": skin,
        "d": shade(skin, 0.89),
        "b": tuple(round(v * f) for v, f in zip(skin, (1, 0.825, 0.82))),
        "w": (255, 249, 245),
        "p": shade(c["iris"], 0.40),
        "i": c["iris"],
        "k": (29, 26, 33),
        "g": (53, 52, 61),
        "q": (88, 89, 96),
        "z": (190, 135, 181),
        "Z": (215, 165, 210),
        "v": (146, 94, 139),
    }
    if style == "bun":
        ink.update(L=shade(c["hair"], 1.64), U=shade(c["hair"], 1.99))
    for face in ("back", "top", "left", "right", "bottom", "front"):
        base = view("head", face)
        shell = view("hat", face)
        if face == "bottom":
            paint(base, skin)
            paint(base[5:], h1)
            if style in ("bob", "waves"):
                paint(base[:, :1], h2)
                paint(base[:, -1:], h2)
            continue
        strands(base, h2)
        if face == "front":
            paint(base, skin)
            stamp(
                base, ink, "ssssssss dddddddd ssssssss ssssssss sppsspps swissiws sbssssbs ssssssss"
            )
            stamp(shell, ink, FRINGES[style])
            filled = shell[:, :, 3] > 0
            base[filled, :3] = np.clip(shell[filled, :3] * 0.80, 0, 255)
            if style == "bun":
                shell[0] = 0
                stamp(base, ink, "mmnllnmm")
                stamp(shell, ink, ".lHnnHl. Lh....hL h......h", y=1)
            if beard:
                stamp(base, ink, "hwissiwh mhlddlhm shhmmhhs", y=5)
            if wear == "band":
                stamp(shell, ink, "ggkkkkgg kkkkkkkk kkkkkkkk", y=3)
            if wear == "shades":
                stamp(shell, ink, "gkkggkkg kqk..kqk .kk..kk.", y=3)
            if wear == "specs":
                ink.update(o=(73, 46, 38), u=(100, 62, 45))
                stamp(base, ink, "swissiws hwissiwh hhlsslhh", y=4)
                stamp(shell, ink, ".oo..oo. o-.oo.-o o-.--.-o .uu..uu.", y=3)
            if wear == "beret":
                stamp(shell, ink, "zZZZZZzz ZZZzzzvv zzv..... zv......")
            continue
        if face == "top":
            strands(shell, h3, 2)
            if style in {"sweep", "crop", "coils"}:
                stamp(
                    shell,
                    ink,
                    "hhlhlhll hhlmhhhl hmhhlhHl llhhmlhh lhhhlhhl hllhhlhl lHllhlmh hlHhllhl",
                )
            if style == "bun":
                shell[:] = 0
                stamp(
                    shell,
                    ink,
                    "..mLLm.. .hLUHLh. .LLhLHl. .hHlHhm. ..nlln.. ...nn... ........ ........",
                )
            if wear == "beret":
                strands(shell, ink["z"])
                stamp(shell, ink, "..zzz... .zZZZzz. zZzzzzzz ...zzz..")
            continue
        rear = face == "back"
        flip = face == "right"
        tall = style in ("bob", "waves")
        strands(shell, h3, 1)
        stamp(shell, ink, "hlhhmlhl hhlhhlhl lhlhlhhl", flip=flip)
        if not tall:
            if rear:
                shell[4:] = 0
                stamp(base, ink, "mhmmhmmh dmhmhhmd ssddddss ssssssss", y=4)
            else:
                shell[3:] = 0
                stamp(
                    base,
                    ink,
                    "sddhhmhm ssddhhhh ssdsdmhm ssssssdd ssssssss",
                    y=3,
                    flip=flip,
                )
                stamp(shell, ink, ".h....h.", y=3, flip=flip)
        if style == "bun":
            if rear:
                shell[:] = 0
                stamp(
                    base,
                    ink,
                    "mnhhllmm hmnnnnmh hlmnnmlh mlhmmhlm mmlhhlnm mhmlhhmh smhhhhms ssdmmdss",
                )
                stamp(shell, ink, "..hLLh.. .hLUHLh. .lHLHLl. .nhllhn. ..nnnn.. ...mm...")
            else:
                stamp(
                    shell, ink, "-------- ...hHLnl ..hlmnnh .h...m.. h....... m.......", flip=flip
                )
        if tall:
            if not rear:
                stamp(base, ink, "ssmmmhhm sshhhhhm", y=6, flip=flip)
                stamp(shell, ink, "h.h.lh.h m-hmh.mm", y=6, flip=flip)
            else:
                stamp(shell, ink, "hlhmhlmh .hmhmhm.", y=6)
        if wear == "band":
            stamp(shell, ink, "gggggggg kkkkkkkk kkkkkkkk", y=3)
        if wear in ("shades", "specs") and not rear:
            stamp(shell, ink, "kkk.....", y=4, flip=flip)
        if wear == "beret":
            stamp(
                shell,
                ink,
                "zzZZzzzz zzzzzzzv vvvvv... vv......"
                if (rear or flip)
                else "zzzzzZZz vzzzzzzv ......vv",
                flip=flip,
            )
        if beard and not rear:
            stamp(base, ink, "h....... hh...... hhh.....", y=5, flip=flip)


def clothes(view, c, top, style, legs):
    a = c["outer"]
    b = c["inner"]
    ink = dict(zip("ntdalf", swatches(a), strict=True))
    ink.update(dict(zip("qwibxy", swatches(b), strict=True)))
    ink.update(
        s=c["skin"],
        p=shade(c["skin"], 0.89),
        g=(226, 189, 117),
        r=shade(c["cloth"], 0.75),
        u=c["cloth"],
        v=shade(c["cloth"], 1.11),
        k=(49, 39, 41),
        z=(218, 212, 192),
    )
    vest = top == "puffer"
    short = top == "tee"
    arm = b if vest else a
    for plane in (*RIM, "top", "bottom"):
        body = view("body", plane)
        layer = view("jacket", plane)
        strands(body, a)
        if plane == "bottom":
            paint(body, a, 0.77)
        elif plane == "top":
            paint(layer, a, 1.03)
        else:
            width = body.shape[1]
            paint(body[-1], a, 0.82)
            paint(body[8, :1], a, 0.82)
            paint(body[9, -2:], a, 0.88)
            if top == "stripe":
                for x in [1, 4, 6]:
                    if x < width:
                        paint(body[1:10, x], a, 0.93)
                        paint(body[2:10:3, x], a, 1.04)
                strands(body[3:5], b)
                strands(layer[3:5], b)
                strands(layer[10:], shade(a, 0.92))
            if short:
                paint(body[10], a, 0.87)
                paint(body[11], c["cloth"], 0.84)
                if legs == "wide":
                    paint(body[9:], c["cloth"])
                    strands(layer[9:11], shade(c["cloth"], 0.83))
            if vest:
                strands(layer, a)
                for y in [1, 4, 7, 10]:
                    paint(layer[y], a, 1.10)
                    paint(layer[y + 1], a, 0.73)
            if top == "field":
                paint(layer[-1], a, 0.76)
            if top == "hoodie":
                paint(layer[10], a, 0.88)
                paint(layer[11], a, 0.81)
                if plane == "back":
                    stamp(layer, ink, "tllllllt tlaaaalt .tlaalt. ..taat.. ...tt...")
                if width == 4:
                    stamp(layer, ink, "llaa daad")
            if top == "cardigan":
                if plane == "front":
                    paint(body[7:], c["cloth"])
                strands(layer[10:], shade(a, 0.9))
                if plane == "back":
                    strands(layer, a)
        for side in ["right", "left"]:
            flip = side == "left"
            raw = view(side + "_arm", plane)
            ov = view(side + "_sleeve", plane)
            if plane == "bottom":
                paint(raw, c["skin"], 0.93)
                continue
            strands(raw, arm, int(flip))
            if plane == "top":
                if not vest:
                    strands(ov, arm)
                continue
            if short:
                paint(raw[4:], c["skin"])
                paint(raw[4], c["skin"], 0.91)
                paint(raw[8, :], c["skin"], 0.98)
                paint(raw[11], c["skin"], 0.94)
                strands(ov[:3], a)
                paint(ov[3], a, 0.86)
            else:
                paint(raw[10:], c["skin"])
                paint(raw[10], c["skin"], 0.92)
                strands(ov[:2], arm)
                paint(ov[8], arm, 0.86)
                paint(ov[9], arm, 0.74)
                paint(raw[6, :2], arm, 0.86)
                paint(raw[7, 1:], arm, 1.07)
                if top == "stripe":
                    strands(ov[3:5], b)
                    strands(raw[3:5], b)
                    paint(ov[9], arm, 0.89)
                if top == "field":
                    stamp(ov, ink, "ttgt", flip=flip)
                if vest and plane == "front":
                    stamp(ov, ink, ".g..", y=9, flip=flip)
    raw = view("body", "front")
    ov = view("jacket", "front")
    if top == "field":
        stamp(
            raw,
            ink,
            "aabppbaa adbibbda adtbbtda daadtaad daadtada daatadaa daadtada daadtaad daatadaa daadtaad daatadaa tttttttt",
        )
        stamp(
            ov,
            ink,
            ".n....n. .lt..tl. ..n..n.. all.nlla dkd..dkd tdt..tdt ...t.... ....n... lll..lll dkd..dkd tat..tat ddd.n.dd",
        )
    if short:
        stamp(
            raw,
            ink,
            "aappppaa aattttaa laaaaadl adaaaald adaaaaad aaaaaaad adlaaaad alaaadda daalddal ddaaddad",
        )
        stamp(ov, ink, ".d....d. ..dddd..")
        if legs == "wide":
            stamp(ov, ink, "rrvrrvrr ruurruur", y=9)
        else:
            stamp(raw, ink, "rrrzzrrr", y=11)
    if top == "stripe":
        stamp(raw, ink, "adlaadla dadaadad adlaadla dadaadad", y=5)
        stamp(raw, ink, "llappall")
        stamp(ov, ink, "..tllt.. ...dd...")
    if top == "hoodie":
        stamp(
            raw,
            ink,
            "aabbbbaa daabbald daalwlad daadtlad aaaatald daaataad daadtlad daaltlad daaltlad daadtlad laaatlad daadtaad",
        )
        stamp(
            ov,
            ink,
            "lt....tl .f....f. .b.lt.b. .b....b. .i....i. .i....i. .w....w. ........ ........ ........ dtdltdtd dddltddd",
        )
    if vest:
        stamp(
            raw,
            ink,
            "dbbppbbd aabbbbaa aabbbbaa aaawibaa aaabibaa aaawibaa aaabibaa aaawibaa aaabibaa aaawibaa aaabibaa ttawibtt",
        )
        stamp(
            ov,
            ink,
            "lat--tal aad--daa ttt--ttt aal--laa aal--laa ttd--dtt aal--laa tad--dat ntt--ttn tad--dat aal--laa ttt--ttt",
        )
    if top == "cardigan":
        stamp(
            raw,
            ink,
            "aabppbaa aabbbbaa aabwwbaa aabbibaa aabbwbaa aabbibaa aabbwbaa uuuuuuuu uvuuuvuu uvuuuvuu uvuuuvuu uvuuuvuu",
        )
        stamp(
            ov,
            ink,
            "ll....ll ad....da ad....da td....na ad....da ad....na ad....da ad....na lt....tl at....nd ad----da td----dt",
        )
    if top == "hoodie":
        stamp(ov, ink, "..ldtdl. .la.t.al tl..t..l", y=7)
    if style == "waves":
        ink.update(dict(zip("123456", swatches(c["hair"]), strict=True)))
        stamp(ov, ink, "45....34 343...23 254....2 34.....3 254..... .32..... 43...... .2......")
        stamp(
            view("jacket", "back"),
            ink,
            "35454534 23454543 43543453 34545343 23453453 43454532 .3343432 23.2434. .2..23.2 .....2..",
        )


def build(brief):
    """Render an independent 64x64 RGBA classic texture from validated attributes."""
    if not isinstance(brief, dict) or set(brief) != set(OPTIONS) | set(PIGMENTS) | {"beard"}:
        raise ValueError("Supply all design attributes, without identifiers")
    if type(brief["beard"]) is not bool:
        raise ValueError("Expected a boolean for beard")
    for k, choices in OPTIONS.items():
        if brief[k] not in choices:
            raise ValueError("Invalid " + k)
    c = {k: rgb(brief[k]) for k in PIGMENTS}
    parts = get_body_parts("classic")
    arr = np.zeros((64, 64, 4), np.uint8)

    def view(name, side):
        return block(arr, parts, name, side)

    draw_legs(arr, parts, brief["legs"], c["cloth"], brief["footwear"], c["shoe"], c["skin"])
    clothes(view, c, brief["top"], brief["haircut"], brief["legs"])
    portrait(view, c, brief["haircut"], brief["wear"], brief["beard"])
    result = Image.fromarray(arr)
    validate_skin(result, "classic")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "design", type=Path, help="JSON design object, or a collection with code and design"
    )
    p.add_argument("output", type=Path)
    p.add_argument("--code")
    args = p.parse_args()
    design = json.loads(args.design.read_bytes())
    if isinstance(design, list):
        matches = [v["design"] for v in design if v.get("code") == args.code]
        if len(matches) != 1:
            p.error("Pick one --code from your collection")
        design = matches[0]
    result = build(design)
    with args.output.open("xb") as f:
        result.save(f, "PNG")


if __name__ == "__main__":
    main()
