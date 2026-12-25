"""Hold the selected outfit and validate independent head projections."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts.skin_studio import entry, studio
from src.data.skin_format import uv_masks
from src.inference import portrait32
from src.inference.retouch import region_mask, validate_skin
from src.models.head_views import HeadViews, constant_hair


def blank(arm):
    a = np.zeros((64, 64, 4), dtype=np.uint8)
    a[uv_masks(arm)[1]] = (112, 51, 26, 255)
    return Image.fromarray(a)


class PortraitTest(unittest.TestCase):
    def setUp(self):
        self.info = dict(hair="wavy", headwear="none", accessory="eyeglasses")
        self.colors = dict(hair="#6D321A", face="#D68F6C")

    def test_view_model(self):
        x = torch.rand(2, 3, 8, 8)
        net = HeadViews()
        self.assertEqual(net(x).shape, (2, 4, 3, 8, 8))
        for w in net.parameters():
            torch.nn.init.zeros_(w)
        self.assertTrue(torch.allclose(net(x), constant_hair(x)[:, None]))

    def test_missing_model(self):
        with patch.object(portrait32, "WEIGHTS", Path(__file__).with_suffix(".absent")):
            self.assertEqual(
                portrait32.portrait_options(blank("slim"), "slim", self.info, self.colors), []
            )

    @patch.object(portrait32, "WEIGHTS", Path(__file__))
    def test_unknown_or_covered(self):
        for hair, headwear in [
            ("unknown", "none"),
            ("short", "helmet"),
            ("bald", "none"),
            ("curly", "hood"),
        ]:
            info = dict(self.info, hair=hair, headwear=headwear)
            self.assertEqual(
                portrait32.portrait_options(blank("classic"), "classic", info, self.colors), []
            )

    @patch.object(portrait32, "WEIGHTS", Path(__file__))
    def test_isolated_regions(self):
        for arm in ("slim", "classic"):
            base = blank(arm)
            head, front = (region_mask(k, arm) for k in ("head", "face"))
            with patch.object(
                portrait32, "predict", return_value=np.ones((4, 8, 8, 3)) * 80
            ) as model:
                result = portrait32.portrait_options(base, arm, self.info, self.colors)
                self.assertEqual(model.call_args.args[0].size, (8, 8))
            for image in result:
                validate_skin(image, arm)
                self.assertTrue(np.array_equal(np.asarray(image)[~head], np.asarray(base)[~head]))
            both, face, hidden = map(np.asarray, result)
            self.assertTrue(np.array_equal(face[~front], np.asarray(base)[~front]))
            self.assertTrue(np.array_equal(hidden[front], np.asarray(base)[front]))
            self.assertTrue(np.array_equal(both[front], face[front]))
            self.assertTrue(np.array_equal(both[~front], hidden[~front]))
            self.assertFalse(np.array_equal(both, face))
            self.assertFalse(np.array_equal(both, hidden))

    def test_confirmed_tone_requires_clothes_and_model(self):
        base = blank("classic")
        case = entry(base, [base] * 4, "classic", confirmed=[1, 3, 3, 2])
        self.assertIn("Skin Lab 3.6", studio([case]))
        for n, choice in [
            (3, [1, 3, 3, 2]),
            (4, [3, 0, 0, 0]),
            (4, [0, 0, 0, 3]),
            (4, [0, 0, 0, -1]),
        ]:
            with self.assertRaises(ValueError):
                entry(base, [base] * n, "classic", confirmed=choice)
