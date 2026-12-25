"""Small shape/color fixtures for regional inference and its failure paths."""

from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PIL import Image

from src.inference.auto46 import _tie_color, _tie, _layers, _arms, combine, read_design
from src.inference.regions46 import locate, observe, COLORS


def base():
    return dict(
        outer="#245080",
        inner="#FFFFFF",
        skin="#FFCCAA",
        sleeve="#245080",
        tie=None,
        scarf="none",
        top="jacket",
    )


def grid():
    v, u = np.mgrid[0:1:80j, -0.5:0.5:80j]
    pix = np.full((u.size, 3), 240.0)
    return pix, u.ravel(), v.ravel()


class RegionTests(TestCase):
    def test_tie_requires_repeated_color_bands(self):
        p, u, v = grid()
        p[(abs(u) < 0.05) & (v < 0.08)] = [65, 35, 52]
        self.assertIsNone(_tie_color(base(), p, u, v))
        p[(abs(u) < 0.05) & (v < 0.5)] = [65, 35, 52]
        self.assertEqual(_tie_color(base(), p, u, v), "#412334")

    def test_tie_competing_evidence(self):
        p, u, v = grid()
        p[(abs(u) < 0.05) & (v < 0.48)] = [90, 142, 104]
        scores = dict(
            neck=dict(tie=0.28, plain=0.25, bow=0.23, scarf=0.24), torso=dict(tie=0.27, bow=0.26)
        )
        for text, found in [
            ("suit", True),
            ("suit and green inner shirt", False),
            ("suit and ribbon", False),
            ("t-shirt", False),
        ]:
            d = base()
            _tie(d, text, {"tie": "Yes."}, scores, p, u, v)
            self.assertEqual(bool(d["tie"]), found)

    def test_side_panels_do_not_use_one_emblem(self):
        p, u, v = grid()
        colors = {c: 0.0 for c in COLORS}
        scores = {
            "inner": dict(colors, white=0.9),
            "panels": dict(colors, blue=0.9),
            "torso": dict(colors, blue=0.8),
        }
        d = dict(base(), outer="#FFFFFF")
        p[u < -0.16] = [35, 92, 189]
        _layers(d, "blue jacket", scores, p, u, v)
        self.assertEqual(d["outer"], "#FFFFFF")
        p[u > 0.16] = [35, 92, 189]
        _layers(d, "blue jacket", scores, p, u, v)
        self.assertEqual(d["outer"], "#235CBD")
        self.assertEqual(d["inner"], "#FFFFFF")

    def test_exposed_arm_vote_is_symmetric_and_rejects_hands_only(self):
        def votes(m):
            return dict(short=0.24 + m, bare=0.19, long=0.24)

        for a, b in (("left", "right"), ("right", "left")):
            scores = {a: votes(0.023), b: votes(-0.02), "torso": votes(0.021)}
            evidence = {"scores": scores, a: [0.0, 0.0, 0.38, 0.0], b: [None] * 4}
            d = base()
            _arms(d, "blue jacket", evidence, "A")
            self.assertEqual(d["top"], "tee")
            d = base()
            evidence[a] = [0.0, 0.0, 0.0, 0.85]
            _arms(d, "blue jacket", evidence, "A")
            self.assertEqual(d["top"], "jacket")

    def test_boxes_and_center_mask(self):
        im = Image.new("RGBA", (180, 300))
        im.paste("#FFCCAA", (60, 0, 120, 48))
        im.paste("#245080", (36, 48, 144, 160))
        im.paste("black", (55, 160, 125, 300))
        views, m = locate(im, base(), {"description": {"framing": "full"}})
        self.assertEqual(set(views), {"neck", "left", "right", "torso", "panels", "inner"})
        self.assertLess(m["boxes"]["left"][0], m["boxes"]["right"][0])
        self.assertTrue(all(v.getbbox() for v in views.values()))
        v = views["panels"]
        self.assertEqual(v.getpixel((v.width // 2, v.height // 2))[-1], 0)

    def test_uncertain_skips_inference_and_preserves_draft(self):
        d = base()
        self.assertFalse(observe(None, d, {"segmentation": "uncertain"}, None))
        self.assertEqual(combine(None, d, {}, {}), d)
        im = Image.new("RGBA", (60, 84), "white")
        im.paste("red", (10, 20, 50, 79))
        with patch(
            "src.inference.auto46.read42",
            return_value=(d, {"description": {"framing": "portrait"}}),
        ) as run:
            design, report = read_design(im, None)
        run.assert_called_once()
        self.assertIsNot(d, design)
        self.assertEqual(design, d)
        self.assertEqual(report["reader"], "4.6")
        self.assertFalse(report["changes46"])
