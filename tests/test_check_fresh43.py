import tempfile
import unittest
from pathlib import Path
from PIL import Image
from scripts.check_fresh43 import compare, signature, scan


class TestScreen(unittest.TestCase):
    def test_reencoded_and_reused_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            im = Image.new("RGB", (60, 90), "#667788")
            im.save(root / "a.png")
            ref = dict(signature(root / "a.png", "Show-A", "A"), id="first")
            im.save(root / "b.webp", lossless=True)
            self.assertEqual(compare(signature(root / "b.webp"), [ref])[0], "same picture")
            with self.assertRaises(ValueError):
                scan(root, [])
            im = Image.new("RGB", (60, 90), "#333333")
            im.save(root / "b.png")
            self.assertEqual(compare(signature(root / "b.png", "show A"), [ref])[0], "same series")
            self.assertIsNone(compare(signature(root / "b.png", "unrelated"), [ref]))

    def test_small_change_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.png"
            im = Image.new("RGB", (60, 90), "#667788")
            im.save(p)
            old = dict(signature(p), id="A")
            im.putpixel((2, 3), (2, 3, 4))
            im.save(p)
            self.assertEqual(compare(signature(p), [old]), ("check similar images", ["A"]))
