"""3.1 profile checks, CLIP fallback rules and clothing-only prediction."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.data.skin_format import uv_masks
from src.inference.adviser import cloth_variant, learn_counts, parse_counts, recommend, usual
from src.inference.atelier import regions
from src.inference.retouch import validate_skin
from src.models.cloth_tone import ClothTone, flatten_tones


def blank(arm):
    pixels = np.zeros((64, 64, 4), np.uint8)
    pixels[uv_masks(arm)[1]] = (81, 102, 123, 255)
    return Image.fromarray(pixels)


class RegionalAdvice(unittest.TestCase):
    def test_skip_equal_and_hidden(self):
        im = blank("classic")
        a = np.array(im)
        a[8, 8, 0] += 31
        a[8, 40, 0] += 16
        a[20, 20, 1] += 1
        profile = learn_counts([([im, im, Image.fromarray(a)], "classic", [2, 1, 1, 2])])
        self.assertEqual(profile, {"head": [0, 1], "coat": [1, 0], "legs": [0, 0], "shoes": [0, 0]})
        self.assertEqual(usual(profile), [2, 1, 2, 2])
        self.assertEqual(profile, parse_counts(json.dumps(profile)))

    def test_invalid_counts(self):
        for value in ("null", "[]", "{}", "{bad"):
            with self.assertRaises(ValueError):
                parse_counts(value)
        for value in ([True, 1], [-1, 7], [1.5, 1], [5]):
            counts = parse_counts("")
            counts["head"] = value
            with self.assertRaises(ValueError):
                parse_counts(json.dumps(counts))

    def test_head_only(self):
        im = blank("classic")
        data = np.array(im)
        data[8, 8, 0] += 10
        ref = Image.new("RGB", (120, 128), "white")
        ref.paste("#33261e", (15, 17, 103, 108))
        counts = parse_counts("")
        counts["head"] = [1, 5]

        class Reviewer:
            def encode(self, pictures, prompts):
                return np.array([[1], [0.2], [0.40], [0.399]]), None

        result, report = recommend(
            Reviewer(),
            [im, im, Image.fromarray(data)],
            "classic",
            ref,
            {"framing": "portrait"},
            counts,
        )
        self.assertEqual(result, [2, 0, 0, 0])
        self.assertEqual(report["head"]["initial"], 1)
        self.assertEqual(report["shoes"]["reason"], "hidden")

    def test_tone_locks(self):
        class Constant:
            coords = ClothTone().coords

            def __call__(self, x):
                return torch.ones_like(x[:, :1]) * 0.1 * ClothTone().mask

        for arm in ("classic", "slim"):
            skin = blank(arm)
            with (
                patch("src.inference.adviser.load_tone", return_value=Constant()),
                patch("src.inference.adviser.WEIGHTS", Path(__file__)),
            ):
                result = cloth_variant(skin, arm)
            validate_skin(result, arm)
            actual = np.array(result)
            original = np.array(skin)
            mask = regions(arm)
            change = np.any(original != actual, axis=-1)
            self.assertTrue(change.any())
            self.assertFalse((change & (mask["head"] | mask["shoes"])).any())
            np.testing.assert_array_equal(actual[:, :, 3], original[:, :, 3])
            self.assertFalse(change[30:32, 44:48].any())

    def test_synthetic_task_keeps_chroma(self):
        model = ClothTone()
        data = torch.rand((3, 3, 32, 16)) - 0.5
        diff = flatten_tones(data, model.mask, 0.85) - data
        self.assertTrue(torch.allclose(diff[:, 0], diff[:, 1], atol=1e-6))
        self.assertFalse((diff * (1 - model.mask)).any())
