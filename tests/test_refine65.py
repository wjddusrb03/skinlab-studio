from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
from PIL import Image, ImageDraw
from scripts.cutout65 import generate
from src.inference.refine65 import connected, refine


class CleanTests(TestCase):
    def test_island_not_connected(self):
        a = Image.new("L", (200, 240))
        draw = ImageDraw.Draw(a)
        draw.rectangle((35, 20, 124, 204), 255)
        draw.rectangle((161, 81, 185, 129), 200)
        draw.rectangle((43, 41, 73, 137), 0)
        clean, flag = connected(a)
        self.assertFalse(flag)
        self.assertEqual(clean.getbbox(), (35, 20, 125, 205))
        self.assertEqual(clean.getpixel((60, 90)), 0)

    def test_multiple_subjects_keep_both(self):
        a = Image.new("L", (220, 160))
        d = ImageDraw.Draw(a)
        d.rectangle((25, 25, 89, 128), 255)
        d.rectangle((125, 25, 189, 128), 255)
        clean, flag = connected(a)
        self.assertTrue(flag)
        self.assertEqual(a.tobytes(), clean.tobytes())

    def test_no_retry_on_accepted_mask(self):
        a = Image.new("RGBA", (144, 144), (185, 76, 66, 0))
        ImageDraw.Draw(a).rectangle((16, 12, 103, 130), (20, 80, 90, 255))
        with patch("src.inference.refine65.predict", side_effect=AssertionError):
            out, meta = refine(a, {"strategy": "isnet"})
            self.assertEqual(meta["strategy"], "clean")
            self.assertEqual(out.tobytes(), a.tobytes())
            for way in ["alpha", "off"]:
                im, info = refine(a, {"strategy": way})
                self.assertIs(im, a)
                self.assertEqual(info, {"strategy": way})

    def test_failed_retry_preserves_original(self):
        img = Image.new("RGBA", (120, 140), (10, 60, 20, 255))
        with patch("src.inference.refine65.predict", return_value=np.zeros((15, 11), np.float32)):
            out, meta = refine(img, {"strategy": "fallback"})
        self.assertEqual(meta["strategy"], "fallback")
        self.assertEqual(out.tobytes(), img.tobytes())

    def test_clean_zip(self):
        pic = Image.new("RGBA", (80, 100), (92, 80, 200, 255))
        a = np.zeros((100, 80), np.float32)
        a[13:87, 20:60] = 1
        with TemporaryDirectory() as tmp, patch("src.inference.cutout65.predict", return_value=a):
            dest = Path(tmp) / "study"
            r = generate(pic, dest, mode="clean", only=True)
            self.assertEqual(r["cutout"]["mode"], "clean")
            self.assertEqual(r["cutout"]["strategy"], "clean")
            with ZipFile(dest / "result.zip") as z:
                self.assertEqual(z.read("cutout.png"), (dest / "cutout.png").read_bytes())
