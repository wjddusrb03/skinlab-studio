from unittest import TestCase
from PIL import Image
import numpy as np
from src.inference.auto52 import sleeves
from src.inference.atelier52 import build, check_skin, base, inspect_design, export
from src.inference.atelier48 import build as old
from src.inference.auto49 import extend
from src.inference.stitch42 import Canvas
from src.inference.blueprint import RIM
from src.inference.neck52 import apply, captions
from tests.test_auto51 import legacy, audit


def outfit(**kw):
    return dict(extend(legacy()), **kw)


def scores(**kw):
    row = dict(
        long=0.2,
        rolled=0.19,
        gloves=0.19,
        short=0.19,
        bare=0.19,
        plain=0.24,
        tie=0.21,
        wrap=0.22,
        bow=0.19,
    )
    row.update(kw)
    return dict(scores=dict.fromkeys(("left", "right", "outfit", "collar", "chest"), row))


def arms(run=0, upper=0):
    return dict(
        face=[235, 190, 180], left=dict(run=run, upper=upper), right=dict(run=run, upper=upper)
    )


class Cuffs(TestCase):
    def test_rolled(self):
        d = outfit(version="5.2", top="shirt", arm_length="long", cuff="rolled", glove_ink=None)
        im = build(d)
        self.assertEqual(check_skin(im, d)["base_gaps"], 0)
        c = Canvas(im, d)
        donor = Canvas(old(dict(base(d), arm_length="short")), d)
        for side in ("left", "right"):
            for face in RIM:
                a, b = side + "_arm", side + "_sleeve"
                np.testing.assert_array_equal(c.tile(a, face)[7:], donor.tile(a, face)[7:])
                self.assertTrue(c.tile(b, face)[5:7, :, 3].all())
                self.assertFalse(c.tile(b, face)[7:, :, 3].any())

    def test_gloves_and_tamper(self):
        d = outfit(
            version="5.2",
            top="shirt",
            arm_length="short",
            cuff="gloves",
            glove_ink="#28202F",
            bow="#079688",
        )
        c = Canvas(build(d), d)
        for side in ("left", "right"):
            for face in RIM:
                a = side + "_arm"
                self.assertTrue((c.tile(a, face)[2, :, :3] > 90).all())
                self.assertTrue((c.tile(a, face)[8:, :, :3] < 100).all())
            self.assertTrue((c.tile(a, "bottom")[:, :, :3] < 100).all())
        c.tile("right_arm", "back")[2, 2, :3] = 0
        with self.assertRaises(ValueError):
            check_skin(Image.fromarray(c.pixels), d)
        _, state = inspect_design(d)
        with self.assertRaises(ValueError):
            export(None, dict(d, glove_ink="#FF0000"), state)

    def test_legacy_and_invalid(self):
        d = outfit()
        self.assertEqual(build(d).tobytes(), old(d).tobytes())
        for cuff, ink in [("gloves", None), ("rolled", "#FAF8FB"), ("unknown", None)]:
            with self.assertRaises(ValueError):
                build(dict(d, version="5.2", cuff=cuff, glove_ink=ink))

    def test_length_independent_of_top(self):
        d = outfit(top="shirt")
        n, why = sleeves(d, audit("blue shirt with rolled sleeves"), arms(3), scores())
        self.assertEqual((n["arm_length"], why), ("long", "rolled"))
        n, why = sleeves(
            d, audit("sleeveless blouse", accessory="black gloves"), arms(5, 4), scores()
        )
        self.assertEqual((n["arm_length"], why), ("short", "gloves"))
        n, why = sleeves(d, audit("sleeveless blouse", accessory="black gloves"), arms(1), scores())
        self.assertNotEqual(why, "gloves")

    def test_bow_location_and_conflicts(self):
        for text in (
            "red ribbon in hair",
            "red bow at waist",
            "no red bow",
            "blue bow on shoulder",
        ):
            self.assertEqual(list(captions(audit("shirt", accessory=text))), [])
        im = Image.new("RGB", (100, 180), "#26446A")
        im.paste((181, 36, 54), (36, 52, 65, 63))
        im = Image.fromarray(np.pad(np.asarray(im), ((8, 8), (8, 8), (0, 0)), constant_values=255))
        ev = dict(origin=[50, 50], scale=[100, 110])
        d = outfit(top="shirt")
        tag = audit("blue blouse with a red ribbon bow at collar")
        n, detail = apply(im, d, tag, ev, scores(bow=0.29))
        self.assertEqual(detail["action"], "bow")
        self.assertEqual(n["bow"], "#B52436")
        self.assertIsNone(d["bow"])
        self.assertIsNone(apply(im, dict(d, high_collar=True), tag, ev, scores(bow=0.29))[0]["bow"])
        self.assertIsNone(apply(im, d, tag, {}, scores(bow=0.29))[0]["bow"])
