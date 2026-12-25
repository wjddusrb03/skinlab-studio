"""Confirm no information leaks from withheld pixels and no changes outside the face."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.models.face_diffusion import FaceDiffusion, complete
from src.data.skin_format import uv_masks, get_body_parts
from src.inference import face33
from src.inference.details import block


class TestFace(unittest.TestCase):
    def setUp(self):
        self.colors = dict(hair="#382C19", face="#F1A260")
        self.info = dict(
            hair="short", headwear="none", accessory="beard", eyes="brown", framing="full"
        )

    def test_no_leakage(self):
        net = FaceDiffusion().eval()
        base = torch.rand(3, 3, 8, 8)
        hole = torch.zeros(3, 1, 8, 8)
        hole[:, :, 4:7, 1:7] = 1
        noise = torch.randn_like(base)
        a = complete(net, base, hole, noise, 3)
        b = complete(net, base * (1 - hole), hole, noise, 3)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(a * (1 - hole), base * (1 - hole)))
        self.assertTrue(torch.isfinite(a).all())
        with self.assertRaises(ValueError):
            complete(net, base, hole, noise, 0)

    def test_missing_model(self):
        with patch.object(face33, "WEIGHTS", Path(__file__).with_suffix(".missing")):
            self.assertEqual(
                face33.face_options(None, "classic", self.info, self.colors, None), ([], {})
            )

    @patch.object(face33, "WEIGHTS", Path(__file__))
    def test_hidden_face(self):
        for key in ("mask", "helmet", "hood"):
            info = dict(self.info, headwear=key)
            self.assertEqual(
                face33.face_options(None, "classic", info, self.colors, None), ([], {})
            )

    @patch.object(face33, "WEIGHTS", Path(__file__))
    def test_boundaries(self):
        candidates = np.random.default_rng(33).uniform(0, 255, (96, 8, 8, 3))
        for arm in ("classic", "slim"):
            a = np.zeros((64, 64, 4), dtype=np.uint8)
            a[uv_masks(arm)[1]] = (241, 162, 96, 255)
            p = get_body_parts(arm)
            block(a, p, "hat")[4, 2] = (60, 37, 28, 255)
            allowed = np.zeros((64, 64), bool)
            block(allowed, p, "head")[3:6, 1:7] = True
            block(allowed, p, "head")[4, 2] = False
            with patch.object(face33, "sample", return_value=candidates):
                skins, report = face33.face_options(
                    Image.fromarray(a), arm, self.info, self.colors, None
                )
            self.assertEqual(len(skins), 2)
            self.assertEqual(report["editable"], int(allowed.sum()))
            self.assertIsNone(report["base"])
            self.assertNotEqual(skins[0].tobytes(), skins[1].tobytes())
            for skin in skins:
                arr = np.asarray(skin)
                self.assertTrue(np.array_equal(a[~allowed], arr[~allowed]))
                self.assertTrue(np.array_equal(a[:, :, 3], arr[:, :, 3]))

    def test_known_eye_color(self):
        z = np.zeros((2, 8, 8, 3), dtype=float) + [1, 140, 151]
        out = face33.harmonize(z, np.array([241, 162, 96]), "brown", z[0].copy())
        self.assertTrue((out[:, 5, 2, 0] > out[:, 5, 2, 2]).all())
