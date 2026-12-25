from unittest import TestCase
from PIL import Image, ImageDraw
import numpy as np
from src.inference.auto53 import combine, haircut
from src.inference.atelier53 import base, build, check_skin
from src.inference.atelier52 import build as previous
from src.inference.stitch42 import Canvas
from src.inference.blueprint import RIM
from src.inference.contour53 import neckline, shape
from tests.test_auto52 import outfit, arms, scores
from tests.test_auto51 import audit


def model(**kw):
    d = outfit(
        version="5.3",
        top="shirt",
        arm_length="long",
        compact=False,
        rolled=False,
        bare=False,
        glove=None,
        glove_ink=None,
    )
    d.update(kw)
    return d


class Clothing(TestCase):
    def test_wrist_rolled(self):
        a = audit("blue shirt with rolled sleeves", accessory="black gloves")
        a["description"]["hair"] = "short"
        d = outfit(version="5.2", top="shirt", arm_length="long", cuff="rolled", glove_ink=None)
        out, _ = combine(None, d, a, {}, arms(), scores(), {})
        self.assertTrue(out["rolled"])
        self.assertEqual(out["glove"], "wrist")
        old = Canvas(previous(d), d)
        new = Canvas(build(out), out)
        for side in ("left", "right"):
            for face in RIM:
                before = old.tile(side + "_arm", face)
                after = new.tile(side + "_arm", face)
                self.assertTrue(np.array_equal(before[:9], after[:9]))
                self.assertFalse(np.array_equal(before[9:], after[9:]))

    def test_bare_and_long(self):
        d = model(arm_length="short", glove="long", bare=True, glove_ink="#231A2B")
        im = build(d)
        c = Canvas(im, d)
        for part in ("left", "right"):
            for face in (*RIM, "top"):
                self.assertFalse(c.tile(part + "_sleeve", face)[:5].any())
        im.putpixel((11, 11), (0, 0, 0, 255))
        with self.assertRaises(ValueError):
            check_skin(im, d)

    def test_bow_tie_local(self):
        d = model(compact=True, bow="#993344")
        before = Canvas(previous(dict(base(d), bow=None)), d)
        after = Canvas(build(d), d)
        for part in ("jacket", "body"):
            self.assertTrue(
                np.array_equal(before.tile(part, "front")[4:], after.tile(part, "front")[4:])
            )
            self.assertTrue(np.array_equal(before.tile(part, "back"), after.tile(part, "back")))
        with self.assertRaises(ValueError):
            build(dict(d, tie="#000000"))

    def test_invalid(self):
        for kw in (
            dict(compact=True),
            dict(glove="wrist"),
            dict(rolled=1),
            dict(rolled=True, arm_length="short"),
            dict(glove_ink="#777777"),
            dict(glove="long", glove_ink="#111111"),
            dict(bare=True),
            dict(cuff="rolled"),
        ):
            with self.subTest(**kw), self.assertRaises(ValueError):
                build(model(**kw))

    def test_sweep_requires_support(self):
        d = outfit(fringe="bob", haircut="bob")
        a = dict(description=dict(hair="straight"), focus=dict(cut="spiky, parted hair"))
        self.assertEqual(haircut(d, a, dict(zones=[120, 40, 12]))["haircut"], "sweep")
        self.assertEqual(haircut(d, a, dict(zones=[120, 55, 65])), d)
        self.assertEqual(haircut(d, a, dict(zones=[120, 50, 0], cover=True)), d)

    def test_formal(self):
        d = outfit(top="shirt", bow="#CC2222")
        a = audit("black blazer", accessory="red bow tie")
        self.assertTrue(neckline(None, d, a, {}, scores())[1])
        self.assertFalse(
            neckline(None, d, audit("school uniform", accessory="red bow tie"), {}, scores())[1]
        )

    def test_neutral_crease(self):
        im = Image.new("RGB", (120, 120), "white")
        ev = dict(origin=[60, 40], scale=[100, 100])
        self.assertFalse(shape(im, ev, [255] * 3)["loops"])
        pen = ImageDraw.Draw(im)
        for x in (44, 49, 57, 62, 70, 75):
            pen.line((x, 42, x, 64), fill="#374450", width=1)
        self.assertTrue(shape(im, ev, [255] * 3)["loops"])
        a = audit("white shirt", accessory="white bow tie")
        a["focus"]["detail"] = "white ribbon at collar"
        d = outfit(tie="#000011")
        self.assertEqual(neckline(im, d, a, ev, scores(bow=0.3))[0], d)
