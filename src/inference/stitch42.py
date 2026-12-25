"""Independent, palette-driven pixel motifs for the Classic rig.

The renderer only receives editable attributes. A shirt, a tie, a braid and an
emblem can be mixed independently. Legacy designs keep the original renderer.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.inference.blueprint import RIM, stamp
from src.inference.details import block, rgb, shade
from src.inference.tailoring import PARTS, build as base_skin, check_skin

FRINGES = ("classic", "spikes", "knot", "part", "swept", "braid", "bob", "straight")
BADGES = ("none", "sleeve_left", "sleeve_right", "chest_left", "chest_right")
SWITCHES = ("high_collar", "long_skirt", "double_buttons", "pockets")
EXTENSIONS = frozenset((*SWITCHES, "fringe", "tie", "badge", "badge_ink", "hood_ink", "band_ink"))


def _legacy(d):
    if d.get("version") != "4.2" or not EXTENSIONS.issubset(d):
        raise ValueError("4.2 설계에 필요한 항목을 확인하세요.")
    if (
        any(type(d[k]) is not bool for k in SWITCHES)
        or d["fringe"] not in FRINGES
        or d["badge"] not in BADGES
    ):
        raise ValueError("앞머리와 패치, 세부 장식 항목을 확인하세요.")
    if (d["badge"] == "none") != (d["badge_ink"] is None):
        raise ValueError("패치가 있을 때만 패치 색을 지정하세요.")
    for k in ("tie", "badge_ink", "hood_ink", "band_ink"):
        if d[k] is not None:
            rgb(d[k])
    if d["long_skirt"] and d.get("legs") != "pleats":
        raise ValueError("긴 치마에는 pleats 하의를 선택하세요.")
    if d["high_collar"] and (d.get("top") != "knit" or d["tie"]):
        raise ValueError("높은 옷깃에는 넥타이가 없는 knit 상의를 선택하세요.")
    return dict({k: v for k, v in d.items() if k not in EXTENSIONS}, version="4.1")


def _ramp(value, keys, hair=False):
    color = np.array(rgb(value), dtype=float)
    # Bright hair needs much gentler falloff than a dark coat. Cool highlights
    # retain separation on black cloth, even at game scale.
    if hair:
        dark = np.maximum([12, 10, 12], 0.28 * color)
        bright = np.minimum([62, 61, 59], 0.16 * color + 24)
        if np.ptp(color) < 28:
            dark += [12, 9, -6]
            if color.mean() > 160:
                color = np.clip(color + [-2, 0, 6], 0, 255)
                dark += [0, 0, -6]
            elif color.mean() < 90:
                color = np.clip(color + [-9, -6, -1], 0, 255)
                bright *= 0.82
        elif color[0] > color[2] + 45:
            dark += [0, 25, 4]
            if color[1] < color[2] + 32:
                color = np.clip(color + [-9, -27, -31], 0, 255)
                bright *= [1.13, 1.09, 0.72]
            if color[1] > color[2] + 32:
                color = np.clip(color + [22, -6, -18], 0, 255)
        rows = [
            color - dark,
            color - 0.66 * dark,
            color - 0.30 * dark,
            color,
            color + 0.50 * bright,
            color + bright,
        ]
    else:
        rows = [
            color * f + shift
            for f, shift in zip(
                (0.54, 0.72, 0.89, 1, 1.08, 1.16),
                ((0, 0, 5), (0, 0, 4), (0, 0, 2), (0, 0, 0), (5, 5, 6), (12, 12, 14)),
                strict=True,
            )
        ]
    return {
        k: tuple(rgb8)
        for k, rgb8 in zip(keys, np.clip(np.rint(rows), 0, 255).astype(int), strict=True)
    }


class Canvas:
    def __init__(self, skin, d):
        self.pixels = np.array(skin)
        self.d = d
        self.ink = (
            _ramp(d["hair"], "012345", hair=True)
            | _ramp(d["outer"], "nmdahl")
            | _ramp(d["cloth"], "ofutvg")
            | _ramp(d["shoe"], "ABCDEF")
        )
        skin = rgb(d["skin"])
        iris = rgb(d["iris"])
        # A single lit pixel is the only midtone visible under the eyelashes.
        lit = shade(iris, 1.14)
        if iris[2] > iris[0] + 42 and iris[2] > iris[1]:
            lit = tuple(np.clip(np.array(iris) * [0.89, 1.18, 0.88], 0, 255).astype(int))
        if iris[0] > 1.55 * iris[1] and iris[1] > iris[2]:
            warm = rgb(d["hair"])[0] > rgb(d["hair"])[2] + 48
            lit = tuple(
                np.minimum(
                    np.array(iris) * ([2.38, 2.96, 1.5] if warm else [1.28, 1.36, 1.24]), 255
                ).astype(int)
            )
        self.ink.update(
            s=skin,
            r=shade(skin, 0.89),
            b=tuple(round(v * f) for v, f in zip(skin, (1, 0.84, 0.81))),
            w=(255, 249, 238),
            p=shade(iris, 0.42),
            i=lit,
            k=(37, 31, 42),
            x=(28, 27, 36),
            z=(250, 245, 233),
            q=(226, 218, 204),
            c=(188, 183, 176),
            j=(151, 143, 139),
            K=(15, 14, 22),
            G=(209, 167, 84),
            H=(81, 68, 76),
            X=(136, 96, 88),
            Y=(50, 41, 54),
            N=(42, 43, 52),
            y=(56, 52, 68),
        )

    def tile(self, part, side="front"):
        return block(self.pixels, PARTS, part, side)

    def put(self, part, pattern, side="front", y=0, flip=False, clear=False):
        tile = self.tile(part, side)
        if clear:
            tile[:] = 0
        stamp(tile, self.ink, pattern, flip=flip, y=y)


# Front, side, back, then crown. Dots expose the lower layer.
CROWN = "23332332 34233443 34423454 43532434 45342334 53443343 34432454 23321334"
HAIR = {
    "bob": (
        "343..134 34....43 43.....4 43.....3 3......2 3......2 4......3 2......1",
        "34323432 45433443 43443544 34344343 34334233 33433233 43243232 2.32.2.1",
        "23423343 45434534 34343443 32343233 32343233 23134232 13123231 12.121.2",
        CROWN,
    ),
    "spikes": (
        "51252523 55454545 34243543 2..1..12 1......1",
        "53543524 54534545 33432332 23..1232 1..12321 .....212 ......1.",
        "42354343 45454554 34454345 23234322 12132321 21213212 .1..1.1.",
        "34423423 25434334 43143344 43432434 23244334 34323443 43243334 43332433",
    ),
    "knot": (
        "...54... 23101232 34233243 32..21.3 1...1..2 1......1",
        "........ 23433231 24324332 32.22123 2..21232 1....12. ......1.",
        "...54... 22354322 23100123 43323324 23233223 32122212 .1..1.1.",
        "...54... ...43... ...31... ...00...",
    ),
    "part": (
        "334..343 454..354 43....35 3.....24 3......3 2......2 1.......",
        "23343232 34534343 45443454 32334323 3..33232 2...2112 .....1..",
        "23234232 34433443 34534454 43344323 33233232 .122212. ..1..1..",
        CROWN,
    ),
    "swept": (
        "12321232 34.2..43 2......3 1......2",
        "23344323 34453433 22334323 1..23332 ....1221 .....11.",
        "12333321 23454432 33434343 23233232 12123212 .112211. ..1..1..",
        CROWN,
    ),
    "braid": (
        "23322432 34443443 43352343 23.32.34 3..1...2 3......3 2......2 1......1",
        "23343232 34334323 43443332 32223212 3..21231 3...2112 2....12. 1.......",
        "23433432 34345343 43334434 23233232 .211112. ..2002.. ..2331.. ...12...",
        CROWN,
    ),
}


def _head(c):
    d = c.d
    if d["beard"] or d["wear"] in ("beret", "hood", "shades"):
        return
    cut = "bob" if d["fringe"] == "straight" else d["fringe"]
    if cut != "classic":
        front, side, back, top = HAIR[cut]
        c.put("head", "22333322 211rr112 1rssssr1 r00ss00r rwpsspwr swissiws sbssssbs ssssssss")
        c.put(
            "head",
            "22222322 32332332 23323232 32222322 22221221 12212112 r1r11r1r rssrrssr",
            "back",
        )
        c.put(
            "head", "22212221 32221222 23322232 22323223 23223232 22232332 22222122 11222211", "top"
        )
        if cut == "knot":
            c.put(
                "head",
                "21211212 12100121 21100112 32211223 33211233 33222233 33233233 23323232",
                "top",
            )
            c.put("head", "00000000", y=0)
        if cut == "bob":
            c.put("head", "11122211 12212122 11221121", "back", 5)
            c.put("head", "rkksskkr swissiws", y=4)
        if cut == "braid":
            c.put("head", "skpsspks", y=4)
        for plane in ("left", "right"):
            base = (
                "23222332 33232223 23222332 22323222 22212222 11222212 12211221 11221111"
                if cut == "bob"
                else "23233332 22343223 23332322 11222222 rssr1222 ssrsr111 sssrrr11 sssssrrr"
            )
            c.put("head", base, plane, flip=plane == "right")
            c.put("hat", side, plane, flip=plane == "right", clear=True)
        for plane, pattern in (("front", front), ("top", top), ("back", back)):
            c.put("hat", pattern, plane, clear=True)
        if d["fringe"] == "straight":
            c.put("hat", "34323443 35434434 43324333 33232343 2..1...2")
            c.put("head", "rwpsspwr swissiws", y=4)
    if d["wear"] == "band":
        band = rgb(d["band_ink"] or "#17151F")
        c.ink.update(K=shade(band, 0.66), x=band, H=shade(band, 1.7), y=shade(band, 1.35))
        for plane in RIM:
            c.put("head", "KKKKKKKK KKKKKKKK KKKKKKKK", plane, 3)
            c.put(
                "hat",
                "xHxxyxxH KKKxKKKK .KKxxKK." if plane == "front" else "xxxHxxxx KKKKKKKK xKKKKKKx",
                plane,
                3,
            )
            if plane != "front":
                c.put("head", "11222112 12212211", plane, 6)
                c.put("hat", "11122112 12.12.21", plane, 6)
        c.put("head", "rssssssr", y=6)
        c.ink["K"] = (15, 14, 22)
    elif d["wear"] == "specs" and cut != "classic":
        c.ink["X"] = tuple((0.36 * np.array(c.ink["s"]) + 0.64 * np.array(c.ink["H"])).astype(int))
        c.ink["i"] = rgb(d["iris"])
        c.put("hat", "-YY--YY- Y--YY--Y H------H -XX--XX-", y=3)
        c.put("head", "rrrssrrr rwpsspwr swissiws srrssrrs", y=3)
        for plane in ("left", "right"):
            c.put("hat", "YYY.....", plane, 4, plane == "right")


def _shirt(c):
    if c.d["top"] not in {"hoodie", "tee", "shirt", "jacket", "knit"}:
        return
    feature = c.d["tie"] or c.d["high_collar"] or c.d["top"] in {"hoodie", "tee"}
    if not feature or c.d["scarf"] != "none":
        return
    short = c.d["top"] == "tee"
    for plane in RIM:
        small = plane in ("left", "right")
        c.tile("jacket", plane)[:] = 0
        c.put(
            "body",
            "daam ahad aaad daam addm daam madd daam addm dama daam mddm"
            if small
            else "daaaaadd ahhaaaad dhaaaadd daaadahd daaadaad mdaaaaad ddaaahad dhadaadd ddahhaad madaddam dahaaadd mdmmdddm",
            plane,
        )
        for arm in ("left", "right"):
            flip = (arm == "left") != (plane == "back")
            sleeve = arm + "_sleeve"
            if short:
                c.put(arm + "_arm", "hhha aahd aadd dddm", plane, flip=flip)
                c.put(sleeve, "ahha hhaa a..d dddm", plane, flip=flip, clear=True)
            else:
                c.put(
                    arm + "_arm",
                    "hhha haaa haaa aaad aadd hhaa haad daad daaa addd",
                    plane,
                    flip=flip,
                )
                c.put(
                    sleeve,
                    "hhaa ha.. .... .... .... .... ..a. .... aahd addd",
                    plane,
                    flip=flip,
                    clear=True,
                )
        if c.d["top"] == "hoodie":
            c.put("jacket", "dddd mmdd" if small else "hhaaadah mddddmdm", plane, 10)
        if c.d["top"] == "shirt" and not c.d["long_skirt"]:
            c.put("body", "uuuu ffff" if small else "futtttuf fuuuuuuf", plane, 10)
            c.put("jacket", "ofuo" if small else "ofuuffuo", plane, 10)
    if short:
        c.put(
            "body",
            "aassssaa aarrraah daaahaad aaaaaahd ahhaaaad aaaaadad haaaddaa daadaaah aaddahad admadaad hhaaddad ddddmadd",
        )
        c.put(
            "jacket",
            ".d....d. ..dddd.. ........ ........ ........ ........ .......d h.....d. .dd..... ..a..... .......d daahhaad",
        )
        c.put(
            "jacket",
            "..ddmd.. ...aa... ........ .......d ......d. ........ .a...... ......ha h....aa. .da..... ..dd....",
            "back",
        )
    if c.d["top"] == "hoodie":
        c.put(
            "body",
            "mdmssmdm aaarrhaa ahhaahaa daaaahad dhhaaaad daaaaaad ddaaahad aammmmaa adaaaada daahaahd aaaaaaaa mdddmddm",
        )
        c.put(
            "jacket",
            "mhmssmhm ahhddhha .mz..zm. ..z..z.. ..z..z.. ..q..q.. ..hhhh.. .mh..hm. md....dm hh....hh dhhhahhd mdddddmm",
        )
        c.put("jacket", "mhhaaaah hlaaaaaa .hdaaaa. ..dddam. ...mnm..", "back")
        for side in ("left", "right"):
            c.put(side + "_sleeve", "mhah ddaa ..md", side, flip=side == "right")


def _formal(c):
    d = c.d
    if d["long_skirt"]:
        for plane in RIM:
            small = plane in ("left", "right")
            c.put(
                "body",
                "ofuf futu utut utuv ttfu fffu"
                if small
                else "offuuffo fuuttutf fuvtuutf fuuttutf uttutfut tuftutfu",
                plane,
                6,
            )
            c.put(
                "jacket",
                "uuuf tttt tutt uuuu" if small else "fuuuuuff uttuttuu utuuttuu uuuuufuu",
                plane,
                6,
            )
    if d["tie"]:
        c.ink.update(_ramp(d["tie"], "MOUVWR"))
        if max(rgb(d["tie"])) < 68:
            for key in "MOUVWR":
                c.ink[key] = tuple(
                    np.clip(np.array(c.ink[key]) * [0.64, 0.59, 0.86], 0, 255).astype(int)
                )
        if d["top"] == "jacket":
            light = tuple(
                np.minimum(255, np.array(rgb(d["inner"])) * [1.09, 1.06, 1.015]).astype(int)
            )
            c.ink.update(z=light, q=shade(light, 0.94))
            c.put(
                "body",
                "azqssqza aqqVVqqa azzVVzza dazVVzad daqVWzad damVVmad damddmad daaKdaaa daaadaad dddddadd daamnaad mmmnnmmm",
            )
            c.put(
                "jacket",
                "hhq..qhh .l....l. .h....h. .m....m. ..l..l.. ..hmma.. ...nn... ....K... ........ hh..K.hh mm..n.mm mmd..dmm",
                clear=True,
            )
            c.put(
                "jacket",
                "daaaaaad .hhaaah. ...dd... ........ ........ ........ ........ ........ d......d ........ ...m.... mmmdnmmm",
                "back",
                clear=True,
            )
            for side in ("left", "right"):
                for plane in RIM:
                    c.put(side + "_sleeve", "qqcq", plane, 9)
                    c.put(
                        side + "_sleeve",
                        "ahhd ...m ...d ..hd ..dh ...m h..d .ahd",
                        plane,
                        1,
                        side == "left",
                    )
        else:
            c.put("body", "ddmssmdd aamVVmad dhaUVahd daaWVmad aaaWVaad dddVVddd")
            c.put(
                "jacket",
                ".lm..ml. .d.OU.d. .a.WV.a. ...WV... ...WV... ...VV... ...VV... ...UV... ....U...",
            )
            if not d["long_skirt"]:
                c.put("body", "aaaVUaaa ahaVUahd daaUaahd daamdaad", y=6)
                c.put("jacket", "...VU... ...UV..d .d.U..d. ..d.Ud..", y=6)
    if d["double_buttons"]:
        c.put("jacket", ".G....G. ........ .G....G. ........ .G....G.", y=6)
        for side in ("left", "right"):
            if d["top"] != "tee":
                c.put(side + "_sleeve", ".G..", y=9, flip=side == "left")


def _collar(c):
    # Borrow highlights from the garment family. Muted dyes need larger
    # luminance steps on the shadowed side of a 3D model.
    if not c.d["high_collar"]:
        return
    color = np.asarray(rgb(c.d["outer"]))
    contrast = np.array(rgb(c.d["accent"]))
    blend = 0.18 * color + 0.82 * contrast
    c.ink.update(
        P=tuple(np.minimum(255, blend).astype(int)),
        Q=tuple(np.minimum(255, blend * 1.18 + 10).astype(int)),
        R=tuple(np.minimum(255, blend * 1.25 + 17).astype(int)),
        S=tuple(np.minimum(255, color * 0.53 + contrast * 0.47).astype(int)),
    )
    for plane in RIM:
        c.put(
            "jacket",
            "Phda nmmd" if plane in ("left", "right") else "PhdadaPh dmdhddmd nnmmmmnn",
            plane,
        )
    c.put(
        "jacket",
        "PQmnmdQP hmmmmdmh mnnhhnnm QS.d..PQ .QPdPP.. ..QP.... ...S.... .h.m...m ..Sh..d. ...PS... ...h.... mmmnnmmm",
    )
    c.put(
        "jacket",
        "PQPhdahP nnnnnnnn mdnmdndm .PP...Ph ...PPS.. ........ ........ .......d Sh.....m .Sd.....",
        "back",
    )
    for side in ("left", "right"):
        c.put(
            side + "_sleeve",
            "aPQQ PP.. .... .... ...d ..PS .Sh. .... mddd nmnm",
            flip=side == "left",
            clear=True,
        )
        c.put(
            side + "_sleeve",
            "QPha hP.. .... .... .... ...d ..PP .Ph. mddd nmmn",
            side,
            flip=side == "right",
            clear=True,
        )


def _legs(c):
    d = c.d
    if d["legs"] == "wide" and d["top"] not in {"varsity", "puffer", "coat"}:
        # Deep folds in loose cloth should stay visible below a low shirt hem.
        base = rgb(d["cloth"])
        if max(base) < 154:
            c.ink.update(
                f=shade(base, 0.52), u=shade(base, 0.69), t=shade(base, 0.83), v=shade(base, 0.99)
            )
    if d["tie"] and d["top"] == "jacket" and not d["long_skirt"]:
        # Separate a matching pair of suit trousers from the coat hem.
        cloth = rgb(d["cloth"])
        c.ink.update(_ramp("#%02X%02X%02X" % shade(cloth, 0.84), "ofutvg"))
        c.ink["v"] = shade(cloth, 1.11)
        c.ink["g"] = shade(cloth, 1.30)
    for arm in ("left", "right"):
        leg = arm + "_leg"
        layer = arm + "_pants"
        for plane in RIM:
            flip = (arm == "left") != (plane == "back")
            if d["long_skirt"]:
                c.put(
                    leg,
                    "utuf utuf utuf utuf utuf utuf utuf utuf fuff BCCB CDDC AAAB",
                    plane,
                    flip=flip,
                )
                c.put(
                    layer,
                    "utuf utuf utuf utuf vtu. vtu. vtu. vtu. uttf",
                    plane,
                    flip=flip,
                    clear=True,
                )
                if d["footwear"] == "boots":
                    c.ink["L"] = tuple(min(255, v + 104) for v in rgb(d["shoe"]))
                    c.put(
                        layer,
                        "BLBC CBLB DBCC" if plane == "front" else "BCBB CBDD AAAA",
                        plane,
                        9,
                        flip,
                    )
                elif d["footwear"] == "sneakers":
                    c.put(layer, "CzzC DBCD qzzq", plane, 9, flip)
            elif d["legs"] != "pleats" and d["top"] != "coat":
                if d["high_collar"]:
                    fold = ".... .... .... ...P ..PP QP.. .... h... PS.."
                    if arm == "left":
                        fold = ".... ...u ..SP .PP. P... ..h. .... PS.. .Sh."
                    if plane != "front":
                        fold = ".... ..h. .... ...h ...S ..Sh .... .h.. ...."
                    c.put(layer, fold, plane, flip=plane == "right", clear=True)
                elif d["legs"] == "wide" and d["top"] not in ("varsity", "puffer"):
                    c.put(
                        layer,
                        "utuf vtuf vtuu vttu tvuf uutf ftvu tvvu ufuf"
                        if plane == "front"
                        else "uttu vttu vtuu vttu vttu ttuu vutt uttt tuuf",
                        plane,
                        flip=flip,
                    )
                elif d["tie"]:
                    c.put(
                        layer,
                        "utuf tvuf vguf vtuf tuuf utuf vtuf tvuf utuf"
                        if plane == "front"
                        else "uttu vttu utuu vttu vttu utuf vutt uttt tuuf",
                        plane,
                        flip=flip,
                    )
                if d["footwear"] == "loafers":
                    c.put(
                        layer,
                        "uuff DEED ABBA" if plane == "front" else "uuff CDEE ABBA",
                        plane,
                        9,
                        flip,
                    )
                if d["footwear"] == "sneakers" and d["top"] in {"jacket", "tee", "hoodie"}:
                    c.put(
                        layer,
                        ("CzzC CzDD cqqc" if d["top"] == "jacket" else "CzzC DBBD cqqc")
                        if plane == "front"
                        else "BBCD DCBD cqqc",
                        plane,
                        9,
                        flip,
                    )


def _ornaments(c):
    if c.d["pockets"] and not c.d["tie"] and c.d["scarf"] == "none":
        if c.d["top"] == "jacket":
            c.ink.update(I=rgb(c.d["inner"]))
            c.put(
                "jacket",
                "alIssIla .mIIIIm. .hmIImh. ..hIIh.. ..dmmh.. ..aGaa.. ..amaa.. hh.maahh mm.Gaamm ..amaa.. ..amaa.. mmmddmmm",
                clear=True,
            )
        if c.d["top"] == "shirt":
            c.put(
                "jacket",
                "hhlsslhh ..h..h.. ...z.... hhhamhhh mzmammzm d.dz.d.d ...m.... ...z.... ...m....",
            )
        if c.d["top"] == "cardigan":
            c.put("body", "daaaahad daaaddad adaaadad daaddaad dadddaad mdmddmdm", y=6)
            c.put(
                "jacket",
                "dazsszad daqzzqad ahaqqaah daaGGaad daadaaad haaGaaad daadaaad daaGaaad hhadadhh mmaGaamm aaadaaaa mmmddmmm",
                clear=True,
            )
    if c.d["wear"] == "hood" and c.d["hood_ink"]:
        # Recolor only the existing fabric on the head. Keep hair, eyes and skin.
        src = _ramp(c.d["outer"], "nmdahl")
        dst = _ramp(c.d["hood_ink"], "nmdahl")
        for part in ("hat", "head"):
            for side in (*RIM, "top"):
                if part == "head" and side == "front":
                    continue
                tile = c.tile(part, side)
                original = tile[:, :, :3].astype(int)
                nearest = np.linalg.norm(
                    original[:, :, None, :] - np.array(list(src.values())), axis=-1
                )
                area = (nearest.min(axis=-1) < 15) & (tile[:, :, 3] > 0)
                tile[area, :3] = np.asarray(list(dst.values()))[nearest.argmin(axis=-1)[area]]
        if c.d["top"] == "zip" and c.d["scarf"] == "none":
            c.ink.update(I=dst["d"], Z=dst["a"])
            c.put(
                "jacket",
                "ZIqzzqIZ dI.zz.Id .m.zz.m. ...c.... ...q.... ...c.... ...q.... h..c...h .h.q..h. .m.c..m. ...q.... ...c....",
                clear=True,
            )
            c.put("jacket", "IIZZZZII .IIIZII.", "back")
            c.put("hat", ".mm..mm. .m....m. ........ m......m", y=1)
    badge = c.d["badge"]
    if badge != "none":
        c.ink["J"] = rgb(c.d["badge_ink"])
        if badge.startswith("sleeve"):
            side = badge.split("_")[-1]
            sleeve = side + "_sleeve"
            c.put(sleeve, "qzzc qJJc cqqc", side, 1, side == "right")
            c.put(sleeve, "...q ...J ...q", y=1, flip=side == "right")
        else:
            c.put("jacket", "....zzzz ....JzJq ....zzzz", y=2, flip=badge.endswith("right"))
    if c.d["wear"] in {"hood", "beret", "shades"} or c.d["beard"]:
        return
    if c.d["haircut"] == "waves" and c.d["fringe"] == "classic" and c.d["top"] == "cardigan":
        c.put("jacket", "23....32 42....13 31....24 12....31 3......2")
        c.put("jacket", "33422443 24433322 23423443 31233234 2.123.12 .21..21.", "back")
        for side in ("left", "right"):
            c.put(side + "_sleeve", "2223 .213 ..2.", side, flip=side == "left")
    if c.d["fringe"] == "braid":
        c.put("jacket", "2......2 3......3 2......2 1......1")
        c.put(
            "jacket",
            "...01... ..3410.. ..1241.. ..3421.. ..0132.. ..2411.. ...031.. ...10... ...3.... ...1....",
            "back",
        )
    elif c.d["fringe"] == "straight":
        c.put("jacket", "2......2 1......1")
        c.put("jacket", "23322332 34323443 34224332 23223332 12133221 1.121.21 ..1.1...", "back")
    elif c.d["fringe"] == "bob":
        if c.d["scarf"] != "none":
            return
        c.put("jacket", "2......2 1......1")
        c.put("jacket", "23322332 32.32.13 1..2...2", "back")


def build(d):
    canvas = Canvas(base_skin(_legacy(d)), d)
    _head(canvas)
    _shirt(canvas)
    _formal(canvas)
    _collar(canvas)
    _legs(canvas)
    _ornaments(canvas)
    result = Image.fromarray(canvas.pixels)
    check_skin(result, d)
    return result
