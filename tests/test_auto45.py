"""Synthetic counterexamples from garment shapes, independent of any character."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.inference.auto44 import _region
from src.inference.auto45 import _arms, _lower, _restore_tie, read_design


def fabric():
    p = np.full((64, 80, 3), [168.0, 28.0, 45.0])
    m = np.ones(p.shape[:2], bool)
    d = dict(top="jacket", outer="#A81C2D", skin="#FAC8AC", scarf="none", tie=None)
    return p, m, d


class GarmentTests(TestCase):
    def test_partial_dress_but_not_formal_shirt(self):
        p, m, d = fabric()
        for desc, expected in [
            ("long blue dress", "pleats"),
            ("white dress shirt", "jeans"),
            ("dress pants", "jeans"),
            ("without a dress", "jeans"),
        ]:
            d.update(legs="jeans", cloth="#432123")
            _lower(d, dict(description=dict(top=desc, bottom="unknown")), m)
            self.assertEqual(expected, d["legs"])

    def test_skirt_over_tights_needs_physical_hem(self):
        p, m, d = fabric()
        for drop, target in [(0.03, "jeans"), (0.40, "pleats")]:
            local = dict(
                detail=dict(garment="skirt"), cues=dict(hem=dict(drop=drop, rgb=[80, 80, 100]))
            )
            d.update(legs="jeans", long_skirt=False)
            _lower(
                d,
                dict(
                    description=dict(top="vest", bottom="black tights"), regions=dict(lower=local)
                ),
                m,
            )
            self.assertEqual(d["legs"], target)
            if target == "pleats":
                self.assertEqual(d["cloth"], "#505064")
                self.assertFalse(d["long_skirt"])

    def test_dress_pants_resolve_ambiguous_hem(self):
        _, mask, d = fabric()
        d.update(legs="pleats", tights="#FDFEFF", long_skirt=True)
        _lower(
            d,
            dict(
                description=dict(top="jacket", bottom="dress pants"),
                focus=dict(lower="trousers"),
                regions=dict(lower=dict(detail=dict(garment="pants"))),
            ),
            mask,
        )
        self.assertEqual(d["legs"], "jeans")
        self.assertFalse(d["long_skirt"])
        self.assertIsNone(d["tights"])

    def test_tie_requires_collar_shirt_and_vertical_strip(self):
        p, m, d = fabric()
        p[:32, 30:50] = [245, 244, 222]
        p[:27, 37:42] = [35, 52, 83]
        for name, expected in [
            ("suit and white shirt", "#233453"),
            ("suit and green shirt", None),
            ("suit and white shirt with bow tie", None),
            ("suit and white shirt with scarf", None),
            ("shirt", None),
        ]:
            x = d.copy()
            _restore_tie(x, {"tie": "#141414"}, {"tie": "Yes."}, name, *_region(p, m, 0, 1))
            self.assertEqual(x["tie"], expected)
        p[3:] = p[0, 0]
        _restore_tie(
            d, {"tie": "#141414"}, {"tie": "Yes."}, "suit and white shirt", *_region(p, m, 0, 1)
        )
        self.assertIsNone(d["tie"])

    def test_one_visible_arm_can_be_either_side(self):
        p, m, d = fabric()
        p[23:59, :19] = [250, 200, 172]
        for mirrored in [p, p[:, ::-1]]:
            for text, expected in [
                ("jacket", "tee"),
                ("rolled sleeves", "jacket"),
                ("long sleeved jacket", "jacket"),
            ]:
                x = d.copy()
                _arms(x, {"arms": "A."}, text, *_region(mirrored, m, 0, 1))
                self.assertEqual(x["top"], expected)

    def test_portrait_reuses_one_extraction_without_mutating_input(self):
        image = Image.new("RGBA", (60, 84), "blue")
        image.paste("red", (10, 20, 50, 71))
        design = dict(top="jacket")
        with patch(
            "src.inference.auto45.read42",
            return_value=(design, {"description": {"framing": "portrait"}}),
        ) as get:
            result, report = read_design(image, None)
        get.assert_called_once()
        self.assertEqual(result, design)
        self.assertIsNot(result, design)
        self.assertEqual(report["reader"], "4.5")
        self.assertFalse(report["changes45"])
