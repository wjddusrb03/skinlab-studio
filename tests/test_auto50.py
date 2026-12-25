import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw
import numpy as np
from src.inference import tones50, auto50


class TestTones(unittest.TestCase):
    def setUp(self):
        self.d = dict(wear="none", skin="#F5D5C0", hair="#F5D5C0")
        self.a = dict(
            description=dict(headwear="none", hair="blue", accessory="none"),
            regions=dict(eyes=dict(box=[0, 0, 128, 128])),
        )
        self.img = Image.new("RGB", (128, 128), "white")
        draw = ImageDraw.Draw(self.img)
        draw.ellipse((23, 7, 105, 119), fill="#5485b4")
        draw.ellipse((40, 44, 88, 100), fill=self.d["skin"])

    def test_hair_not_skin(self):
        sample = tones50.hair(self.img, self.a, self.d)
        self.assertTrue(sample["accept"])
        self.assertEqual(sample["ink"], "#5485B4")

    def test_absent_evidence(self):
        self.a["regions"] = {}
        self.assertEqual(tones50.hair(self.img, self.a, self.d), {})
        self.assertEqual(tones50.tie_stroke(self.img, {}), {})
        self.assertFalse(auto50.band(self.a, {}))

    def test_skip_background(self):
        self.assertFalse(tones50.hair(Image.new("RGB", (128, 128), "white"), self.a, self.d))

    def test_highlights(self):
        p = np.array([[[239, 140, 178], [46, 95, 175]]])
        self.assertEqual(tones50._hues("pink with blue highlights", p).tolist(), [[True, False]])

    def test_avoid_blindfold_pigment(self):
        self.d.update(wear="band", band_ink="#5485B4")
        self.assertFalse(tones50.hair(self.img, self.a, self.d)["accept"])

    def test_blindfold_requires_consistent_views(self):
        self.a["regions"]["eyes"]["similarities"] = dict(
            blindfold=0.25, glasses=0.22, sunglasses=0.23, bare=0.18
        )
        views = {v: dict(frames=0.22, covered=0.24, eyes=0.16) for v in ["eyes", "head"]}
        lens = dict(scores=views)
        self.assertFalse(auto50.band(self.a, lens))
        self.a["description"]["headwear"] = "mask"
        self.assertTrue(auto50.band(self.a, lens))
        views["eyes"]["frames"] = 0.25
        self.assertFalse(auto50.band(self.a, lens))

    def test_stroke_with_contrast(self):
        for ink, bg, kind in [("#26272B", "white", "dark"), ("#B0B3CA", "#343142", "silver")]:
            im = Image.new("RGB", (72, 96), bg)
            draw = ImageDraw.Draw(im)
            with patch.object(tones50, "subject", return_value=(im, None)):
                ev = dict(boxes=dict(neck=[0, 0, 72, 96]))
                draw.rectangle((32, 1, 40, 9), fill=ink)
                self.assertEqual(tones50.tie_stroke(im, ev), {})
                draw.rectangle((32, 1, 40, 55), fill=ink)
                self.assertEqual(tones50.tie_stroke(im, ev)["kind"], kind)

    def test_fallback_no_evidence_mutation(self):
        d = dict(self.d, version="4.1", scarf="none", top="shirt")
        self.a["regions"] = {}
        out, m = auto50.combine(self.img, d, self.a, {}, {}, {})
        self.assertEqual(d, out)
        self.assertIsNot(d, out)
        self.assertFalse(m["blindfold"])
