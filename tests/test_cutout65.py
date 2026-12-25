"""Regression tests for alpha preservation, mask geometry and the batch contract."""

from io import BytesIO, StringIO
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile
import json

from PIL import Image
import numpy as np
from src.inference import cutout65 as matte
from scripts import cutout65 as app


class CutoutTests(TestCase):
    def setUp(self):
        self.source = Image.new("RGBA", (90, 180), (201, 10, 39, 255))
        self.source.putpixel((21, 22), (44, 73, 102, 255))
        self.a = np.zeros((180, 90), np.float32)
        self.a[20:155, 10:82] = 1

    def test_invalid(self):
        for image in (
            None,
            Image.new("RGBA", (100, 110)),
            Image.new("RGB", (24, 55)),
            Image.new("RGB", (33, 770)),
        ):
            with self.assertRaises(ValueError):
                matte.extract(image)
        with self.assertRaises(ValueError):
            matte.extract(self.source, "bad")

    def test_keep_existing_transparency(self):
        self.source.putalpha(Image.fromarray(np.uint8(self.a * 255)))
        self.source.putpixel((41, 130), (6, 8, 1, 89))
        with patch.object(matte, "predict", side_effect=AssertionError):
            cut, r = matte.extract(self.source)
            self.assertEqual(r["strategy"], "alpha")
            self.assertEqual(cut.tobytes(), self.source.tobytes())

    def test_off_does_not_load_weights(self):
        with patch.object(matte, "predict", side_effect=AssertionError):
            cut, r = matte.extract(self.source, "off")
        self.assertEqual(cut.tobytes(), self.source.tobytes())
        self.assertEqual(r["source"], r["output"])

    def test_force_cannot_reveal_hidden_pixels(self):
        alpha = np.uint8(220 * self.a)
        self.source.putalpha(Image.fromarray(alpha))
        with patch.object(matte, "predict", return_value=np.flip(self.a, axis=1)):
            cut, r = matte.extract(self.source, "force")
        self.assertEqual(r["strategy"], "isnet")
        self.assertTrue((np.asarray(cut)[:, :, 3] <= alpha).all())

    def test_soft_alpha_and_unchanged_rgb(self):
        self.a[21, 53] = 0.5
        raw = self.source.tobytes()
        with patch.object(matte, "predict", return_value=self.a):
            out, r = matte.extract(self.source)
        self.assertEqual(out.convert("RGB").tobytes(), self.source.convert("RGB").tobytes())
        self.assertEqual(raw, self.source.tobytes())
        self.assertEqual(out.getchannel("A").getbbox(), (10, 20, 82, 155))
        self.assertTrue(125 <= out.getpixel((53, 21))[3] <= 130)
        self.assertNotEqual(r["source"], r["output"])

    def test_fallback_for_bad_area_confidence_and_line(self):
        line = np.zeros_like(self.a)
        line[:, 20:24] = 1
        for mask in [self.a * 0, self.a * 0 + 1, self.a * 0.55, line]:
            with patch.object(matte, "predict", return_value=mask):
                cut, info = matte.extract(self.source)
            self.assertEqual(info["strategy"], "fallback")
            self.assertTrue(info["warning"])
            self.assertEqual(self.source.tobytes(), cut.tobytes())

    def test_padding_inverse_both_orientations(self):
        class Echo:
            def run(self, outputs, input):
                return [input["img"][:, 0:1]]

        with patch.object(matte, "_engine", return_value=Echo()):
            for size in ((97, 321), (321, 97), (128, 128)):
                pic = Image.new("RGB", size, (212, 0, 0))
                p = matte.predict(pic)
                self.assertEqual(
                    p.shape, (round(size[1] * 1024 / max(size)), round(size[0] * 1024 / max(size)))
                )
                self.assertTrue(np.allclose(p, 212 / 255))

    def test_nan_error(self):
        with patch.object(matte, "_engine") as engine:
            engine.return_value.run.return_value = [np.full((1, 1, 1024, 1024), np.nan, np.float32)]
            with self.assertRaises(RuntimeError):
                matte.predict(self.source.convert("RGB"))

    def test_no_partial_output_on_failure(self):
        with TemporaryDirectory() as tmp, patch.object(app, "classic", side_effect=RuntimeError):
            out = Path(tmp) / "out"
            with self.assertRaises(RuntimeError):
                app.generate(self.source, out, object(), mode="off")
            self.assertFalse(out.exists())
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_batch_zip_and_duplicates(self):
        with TemporaryDirectory() as tmp, patch.object(matte, "predict", return_value=self.a):
            data = BytesIO()
            self.source.save(data, "PNG")
            root = Path(tmp)
            out = root / "out"
            with ZipFile(root / "batch.zip", "x") as z:
                z.writestr("a.png", data.getvalue())
                z.writestr("b.png", data.getvalue())
                z.writestr("bad.png", b"broken")
                z.writestr("skip.txt", b"skip")
            with redirect_stdout(StringIO()):
                status = app.run(root / "batch.zip", out, only=True)
            self.assertEqual(status, 1)
            rows = json.loads((out / "report.json").read_bytes())
            self.assertEqual([row["status"] for row in rows], ["ok", "duplicate", "error"])
            self.assertEqual(rows[1]["same_as"], "S001")
            with ZipFile(out / "cutouts.zip") as z:
                self.assertEqual(z.namelist(), ["S001.png"])
                self.assertEqual(z.read("S001.png"), (out / "S001/cutout.png").read_bytes())
            with self.assertRaises(FileExistsError):
                app.run(root / "batch.zip", out, only=True)
            with self.assertRaises(ValueError):
                app.run(root, root / "sub", only=True)
