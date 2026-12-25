"""Check the from-scratch skin builder without models or renderers."""

import json
from pathlib import Path
import unittest

import numpy as np

from src.data.skin_format import get_body_parts, uv_masks
from src.inference.blueprint import build, OPTIONS
from src.inference.details import block, rgb
from src.inference.finish import audit
from src.inference.atelier import regions

ROOT = Path(__file__).resolve().parents[1]
BRIEFS = json.loads((ROOT / "examples" / "briefs40.json").read_bytes())
PARTS = get_body_parts("classic")


class BlueprintTests(unittest.TestCase):
    def test_library(self):
        unique = set()
        for item in BRIEFS:
            with self.subTest(item=item["code"]):
                spec = item["design"]
                img = build(spec)
                self.assertEqual(img.size, (64, 64))
                self.assertEqual(img.mode, "RGBA")
                self.assertEqual(build(dict(spec)).tobytes(), img.tobytes())
                unique.add(img.tobytes())
                result = audit(img)
                for k in ("base_gaps", "partial_outer", "unused"):
                    self.assertEqual(result[k], 0)
                if not spec["beard"]:
                    chin = block(np.array(img), PARTS, "head")[7, 2:6, :3]
                    self.assertTrue(np.all(chin == rgb(spec["skin"])))
                valid, _ = uv_masks("classic")
                self.assertFalse(np.any(np.array(img)[~valid]))
        self.assertEqual(len(unique), len(BRIEFS))

    def test_unrelated_features(self):
        spec = BRIEFS[0]["design"]
        baseline = np.asarray(build(spec))
        for k, allowed in [
            ("wear", ["head"]),
            ("haircut", ["head", "coat"]),
            ("top", ["coat"]),
            ("footwear", ["legs", "shoes"]),
            ("legs", ["legs", "coat", "shoes"]),
        ]:
            for val in OPTIONS[k]:
                with self.subTest(key=k, value=val):
                    permit = np.logical_or.reduce([regions("classic")[name] for name in allowed])
                    changed = np.any(np.asarray(build(dict(spec, **{k: val}))) != baseline, axis=-1)
                    self.assertFalse((changed & ~permit).any())

    def test_invalid(self):
        for opts in [
            dict(code="x01"),
            dict(beard="no"),
            dict(top=""),
            dict(hair="#abc"),
            dict(legs=None),
        ]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                build(dict(BRIEFS[0]["design"], **opts))

    def test_sleeve_stripe(self):
        design = next(i["design"] for i in BRIEFS if i["design"]["top"] == "stripe")
        arr = np.asarray(build(design))
        for side in ("left", "right"):
            for part in ["jacket", "left_sleeve", "right_sleeve"]:
                patch = block(arr, PARTS, part, side)[3:5]
                self.assertTrue(np.all(patch[:, :, 2] > patch[:, :, 0]))
                self.assertTrue(np.all(patch[:, :, 3] == 255))
