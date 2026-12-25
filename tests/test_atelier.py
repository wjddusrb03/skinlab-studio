"""No GPU or network access required for the 3.0 region and input checks."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.skin_studio import PRESETS, decode_votes, geometry
from src.data.skin_format import uv_masks
from src.inference.atelier import assemble, enhance, regions
from src.inference.detail_read import refine
from src.inference.reference import parse, prepare
from src.inference.retouch import region_mask, validate_skin
from src.inference.wardrobe import variants


def plain(arm, k):
    valid, base = uv_masks(arm)
    a = np.zeros((64, 64, 4), dtype="uint8")
    a[valid, :3] = [80, k, 60]
    a[base, 3] = 255
    return Image.fromarray(a)


def reference():
    im = Image.new("RGB", (90, 320), "#fff")
    im.paste("#BA6832", (24, 4, 66, 54))
    im.paste("#1c3d58", (8, 54, 82, 155))
    im.paste("#cbb18b", (18, 155, 72, 279))
    im.paste("#A43A26", (13, 279, 77, 316))
    return prepare(im)


class AtelierTest(unittest.TestCase):
    def test_four_disjoint_masks(self):
        for arm in ("classic", "slim"):
            masks = regions(arm)
            self.assertEqual(masks["shoes"].sum(), 4 * (4 * 3 * 4 + 4 * 4))
            np.testing.assert_array_equal(masks["legs"] | masks["shoes"], region_mask("legs", arm))
            np.testing.assert_array_equal(sum(masks.values()), uv_masks(arm)[0].astype(int))
            self.assertEqual(len(geometry(arm)["faces"]), 72)

    def test_every_combination(self):
        for arm in ("classic", "slim"):
            skins = [plain(arm, k) for k in range(3)]
            for choice in itertools.product(range(3), repeat=4):
                out = assemble(skins, choice, arm)
                validate_skin(out, arm)
                for k, m in zip(choice, regions(arm).values(), strict=True):
                    self.assertTrue(np.all(np.asarray(out)[m, 1] == k))

    def test_preserve_unrecognized_regions(self):
        ref = reference()
        data = parse(
            '{"framing":"full","top":"green sweater","headwear":"helmet","hair":"red","bottom":"unknown","shoes":"red boots"}',
            manual=True,
        )
        for arm in ("classic", "slim"):
            source = plain(arm, 128)
            options, profile = variants(source, arm, ref, data)
            self.assertEqual(profile["regions"], ["coat"])
            result = enhance(options["coat"], arm, ref, data, profile)
            keep = ~region_mask("coat", arm)
            np.testing.assert_array_equal(np.asarray(source)[keep], np.asarray(result)[keep])

    def test_no_tie_assigned(self):
        data = {
            "version": "2.9",
            "dataset": "x",
            "groups": [
                dict(label=label, answers=[dict(index=0, pick="tie")])
                for label in ("완성도", "원화 재현도")
            ],
        }
        self.assertEqual(decode_votes(data, [["coat", "full"]], "x"), [("tie", "tie")])
        self.assertIsNone(PRESETS["tie"])
        with self.assertRaises(ValueError):
            decode_votes(data, [["coat", "full"]], "wrong")
        data["groups"][0]["answers"][0]["pick"] = "legs"
        with self.assertRaises(ValueError):
            decode_votes(data, [["coat", "full"]], "x")

    def test_confirm_full_body_when_feet_visible(self):
        data = parse('{"framing":"upper","hair":"red","bottom":"green pants"}', manual=True)
        with patch(
            "src.inference.detail_read.query",
            side_effect=[
                {"bottom": "cargo pants", "shoes": "brown boots"},
                {"hair": "curly", "accessory": "beard"},
            ],
        ):
            info = refine(None, None, reference(), data)
        self.assertEqual(info["framing"], "full")
        self.assertEqual(info["bottom"], "green pants")
        self.assertEqual(info["shoes"], "brown boots")
        self.assertEqual(info["accessory"], "beard")
        self.assertEqual(data["framing"], "upper")

    def test_uncertain_feet_do_not_unlock_legs(self):
        data = parse('{"framing":"upper","bottom":"jeans","hair":"black"}', manual=True)
        with patch(
            "src.inference.detail_read.query",
            side_effect=[{"shoes": "no shoes visible"}, {"accessory": "no beard"}],
        ):
            self.assertEqual(refine(None, None, reference(), data), data)
