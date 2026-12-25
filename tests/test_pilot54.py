from unittest import TestCase
from unittest.mock import patch
from src.inference.pilot54 import refine, paint
from src.inference.atelier54 import build
from tests.test_auto53 import model


def change(d, top="white shirt", wrists=0.9):
    m = dict(cuffs=0.14, trim=0.18, calf=[0, 0, 0], textile=[0, 0, 0])
    a = dict(description=dict(framing="full", top=top, shoes="flats"))
    bands = {k: dict(forearm=0.66, wrist=wrists) for k in ["left", "right"]}
    with patch("src.inference.pilot54.sample", return_value=m):
        return refine(None, d, a, {}, dict(bands=bands))


class GarmentStudy(TestCase):
    def test_require_visible_wrist(self):
        d = model(glove="long", bare=True, arm_length="short", glove_ink="#331144")
        self.assertEqual(change(d, wrists=0.01), (d, {}))
        new, info = change(d)
        self.assertEqual(new["glove"], "wrist")
        self.assertNotEqual(paint(new, info).tobytes(), build(d).tobytes())

    def test_kerchief(self):
        d = model(tie="#CC3322", arm_length="short")
        self.assertEqual(change(d), (d, {}))
        new, info = change(d, top="white trim on a navy sailor shirt")
        self.assertTrue(info["trim"])
        self.assertEqual(new["sailor"], d["tie"])
        self.assertIsNone(new["tie"])
        self.assertNotEqual(paint(new, info).tobytes(), build(d).tobytes())

    def test_contrast_cuff(self):
        d = model(rolled=True, sleeve="#92BB98")
        self.assertEqual(change(d, top="green shirt"), (d, {}))
        new, info = change(d, top="mint shirt with white rolled sleeves")
        self.assertTrue(info["contrast_cuffs"])
        self.assertNotEqual(paint(new, info).tobytes(), build(d).tobytes())
