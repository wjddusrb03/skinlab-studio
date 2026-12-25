from unittest import TestCase
import numpy as np
from PIL import Image
from src.inference.auto54 import combine, sleeves, hairstyle
from src.inference.atelier54 import build, base, check_skin, inspect_design, export
from src.inference.atelier53 import build as previous
from src.inference.stitch42 import Canvas
from src.inference.limbs54 import tiles
from tests.test_auto53 import model
from tests.test_auto51 import audit


def design(**changes):
    return model(version="5.4", **dict({"sailor": None, "updo": None}, **changes))


def signals():
    return {
        side: dict(upper=0.2, forearm=0.1, wrist=0.1, hand=0.1, dark=0.5, white=0.0)
        for side in ("left", "right")
    }


def scores():
    row = dict(
        tank=0.29, shirt=0.21, cap=0.21, fold=0.19, dark=0.28, skin=0.23, hidden=0.20, white=0.17
    )
    return {k: row.copy() for k in ("hands", "left", "right", "arms", "shoulders")}


class DetailTests(TestCase):
    def test_identity_and_empty(self):
        self.assertEqual(build(design()).tobytes(), previous(model()).tobytes())
        self.assertEqual(tiles(Image.new("RGB", (3, 4)), {}), ({}, {}))
        self.assertEqual(base(design())["version"], "4.8")
        self.assertEqual(sleeves(design(), audit("white shirt"), {}, scores(), {})["glove"], None)

    def test_ponytail_is_on_back_only(self):
        d = design(updo="pony", haircut="bun", fringe="knot")
        before = Canvas(build(dict(d, updo=None)), d)
        after = Canvas(build(d), d)
        self.assertTrue(
            np.array_equal(before.tile("jacket", "front"), after.tile("jacket", "front"))
        )
        self.assertFalse(
            np.array_equal(before.tile("jacket", "back"), after.tile("jacket", "back"))
        )
        self.assertNotEqual(build(d).tobytes(), build(dict(d, updo="bun")).tobytes())

    def test_competing_accessories(self):
        for d in [
            design(updo="braid"),
            design(updo="pony", haircut="bob"),
            design(sailor="#EE3020", bow="#CC5566"),
            design(sailor="#EE3020", tie="#552244"),
            design(sailor=""),
        ]:
            with self.assertRaises(ValueError):
                build(d)

    def test_scarf_and_export_validation(self):
        old = model(bow="#AC3021")
        a = audit("white blouse")
        a["description"]["hair"] = "short"
        scores = {"neck": dict(sailor=0.30, tie=0.22, ribbon=0.23, plain=0.23)}
        d, meta = combine(None, old, a, {}, {}, {}, dict(scores=scores))
        self.assertEqual(meta["sailor"], old["bow"])
        self.assertIsNone(d["bow"])
        skin = build(d)
        _, state = inspect_design(d)
        skin.putpixel((21, 22), (1, 2, 3, 255))
        with self.assertRaises(ValueError):
            check_skin(skin, d)
        with self.assertRaises(ValueError):
            export("unused", dict(d, sailor=None), state)

    def test_glove_needs_wrist_or_second_hand(self):
        evidence = scores()
        d = design()
        a = audit("red sleeveless top")
        ends = sleeves(d, a, signals(), evidence, {})
        self.assertTrue(ends["bare"])
        self.assertEqual(ends["glove"], "wrist")
        for side in ("left", "right"):
            evidence[side]["skin"] = 0.32
        self.assertIsNone(sleeves(d, a, signals(), evidence, {})["glove"])
        self.assertFalse(sleeves(d, audit("armored jacket"), signals(), evidence, {})["bare"])

    def test_tied_hair_is_not_assumed_under_hat(self):
        a = audit("white blouse")
        a["description"]["hair"] = "red ponytail"
        s = dict(head=dict(pony=0.25, bun=0.22, short=0.20, loose=0.20))
        self.assertEqual(hairstyle(a, s, {}), "pony")
        self.assertIsNone(hairstyle(a, s, {"cover": True}))
        a["description"]["hair"] = "twin ponytails"
        self.assertIsNone(hairstyle(a, s, {}))
