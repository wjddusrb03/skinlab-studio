from unittest import TestCase
import numpy as np
from src.inference.auto55 import left_right, combine
from src.inference.atelier55 import build, check_skin, base
from src.inference.atelier54 import build as previous
from src.inference.stitch42 import Canvas
from src.inference.sleeves55 import sample
from tests.test_auto54 import design
from tests.test_auto51 import audit


def point(ink):
    return dict(
        skin=float(ink == "s"),
        dark=float(ink == "d"),
        light=float(ink == "w"),
        n=40,
        ink={"s": "#ECC6A0", "d": "#202122", "w": "#EEEEEF", "t": "#686BBD"}[ink],
    )


def arm(line, hand, **kwargs):
    return dict(
        arm=[point(c) for c in line],
        palm=point(hand),
        confidence=0.89,
        reliable=True,
        **dict({"knuckles": True}, **kwargs),
    )


def dressed(left="band", right=None, **kwargs):
    colors = {None: None, "band": "#112233", "long": "#EEEEEE", "wrist": "#292929"}
    h = {side: dict(kind=k, ink=colors[k]) for side, k in (("left", left), ("right", right))}
    return dict(
        design(arm_length="short", **kwargs),
        version="5.5",
        features={},
        handwear=h,
        glove=left if left in ("long", "wrist") else None,
        glove_ink=colors[left] if left in ("long", "wrist") else None,
    )


class AnatomyTests(TestCase):
    def test_band_leaves_hand_visible(self):
        d = dressed()
        before = Canvas(previous(design(arm_length="short")), d)
        after = Canvas(build(d), d)
        for face in ("left", "right", "front", "back"):
            for part in ("right_arm", "right_sleeve"):
                self.assertTrue(np.array_equal(before.tile(part, face), after.tile(part, face)))
            a, b = before.tile("left_arm", face), after.tile("left_arm", face)
            self.assertTrue(np.array_equal(a[10:], b[10:]))
            self.assertFalse(np.array_equal(a[8:10], b[8:10]))
        self.assertEqual(base(d)["version"], "4.8")

    def test_single_long_glove(self):
        d = dressed("long", "band", bare=True)
        pic = build(d)
        check_skin(pic, d)
        self.assertNotEqual(pic.tobytes(), build(dressed("long", "long", bare=True)).tobytes())
        d["handwear"]["right"]["kind"] = None
        with self.assertRaises(ValueError):
            build(d)

    def test_disallow_strays(self):
        d = dressed()
        for bad in (
            dict(d, glove="wrist"),
            dict(d, features={"ghost": True}),
            dict(d, arm_length="long"),
            dict(d, handwear={}),
        ):
            with self.assertRaises(ValueError):
                build(bad)
        pic = build(d)
        pic.putpixel((13, 12), (16, 44, 60, 255))
        with self.assertRaises(ValueError):
            check_skin(pic, d)

    def test_closed_wrist_and_sleeve(self):
        d = design(arm_length="short")
        sides = {"left": arm("tttsssssdd", "s"), "right": arm("tttsssssss", "s")}
        ends, h = left_right(d, audit("red t-shirt"), sides)
        self.assertIsNone(ends["glove"])
        self.assertEqual(h["left"]["kind"], "band")
        self.assertIsNone(h["right"]["kind"])
        sides["left"]["knuckles"] = False
        self.assertIsNone(left_right(d, audit(), sides)[1]["left"]["kind"])

    def test_fold(self):
        m = {s: arm("ttttttssss", "s") for s in ["left", "right"]}
        ends, _ = left_right(design(), audit("shirt"), m)
        self.assertTrue(ends["rolled"])
        self.assertFalse(ends["bare"])

    def test_occlusion_and_asymmetry(self):
        sides = {"left": arm("ssswwwwwww", "w"), "right": arm("ssssssssss", "s")}
        d = design(arm_length="short", skin="#DCA769")
        ends, h = left_right(d, audit("sleeveless dress"), sides)
        self.assertTrue(ends["bare"])
        self.assertEqual(ends["glove"], "long")
        self.assertIsNone(h["right"]["kind"])
        sides["left"]["reliable"] = False
        self.assertIsNone(left_right(d, audit(), sides)[0]["glove"])

    def test_legacy(self):
        self.assertEqual(sample(None, {}, {}), {})
        a = audit()
        a["description"]["framing"] = "upper"
        d = design()
        new, info = combine(None, d, a, {}, {}, {})
        self.assertEqual(new, d)
        self.assertEqual(build(new).tobytes(), previous(d).tobytes())
        self.assertEqual(info["measurements"], {})

    def test_ponytail(self):
        d = dressed(None, updo="pony", haircut="bun", fringe="knot")
        c = Canvas(build(d), d)
        b = Canvas(
            previous(design(arm_length="short", updo="pony", haircut="bun", fringe="knot")), d
        )
        for f in ("left", "right"):
            self.assertFalse(np.array_equal(c.tile("hat", f), b.tile("hat", f)))
        self.assertTrue(np.array_equal(c.tile("hat", "front"), b.tile("hat", "front")))
