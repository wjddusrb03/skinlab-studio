"""Batch plumbing tests. Synthetic fixtures do not measure character fidelity."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from scripts import batch41


def sample(n):
    data = io.BytesIO()
    image = Image.new("RGBA", (64, 64), (80, 80, 80, 255))
    image.putpixel((33, 32), (n, 5, 99, 255))
    image.save(data, "PNG")
    return data.getvalue()


def fake_result(image, reviewer, folder):
    assert not getattr(image, "filename", None)
    (folder / "views").mkdir(parents=True)
    image.save(folder / "art.png")
    image.save(folder / "skin.png")
    for view in batch41.VIEWS:
        image.save(folder / "views" / (view + ".png"))
    return dict(clip=0.5, framing="full", segmentation="border", beard=False)


class TestBatch(unittest.TestCase):
    def test_reconcile_path_keeps_legacy_reader(self):
        from src.inference.auto42 import read_design as old
        from src.inference.auto43 import read_design as new
        from src.inference.auto44 import read_design as layers
        from src.inference.auto45 import read_design as garments
        from src.inference.auto46 import read_design as regions
        from src.inference.auto47 import read_design as edges
        from src.inference.auto48 import read_design as sleeves
        from src.inference.auto49 import read_design as visible
        from src.inference.auto50 import read_design as tones
        from src.inference.auto51 import read_design as arms
        from src.inference.auto52 import read_design as cuffs

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(batch41, "Reviewer"),
            patch.object(batch41, "evaluate", return_value={}) as evaluate,
            patch.object(batch41, "report", return_value={}),
            redirect_stdout(io.StringIO()),
        ):
            root = Path(temp)
            source = root / "art"
            source.mkdir()
            (source / "one.png").write_bytes(sample(1))
            batch41.run(source, root / "new", reconcile=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], new)
            batch41.run(source, root / "layers", layers=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], layers)
            batch41.run(source, root / "garments", garments=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], garments)
            batch41.run(source, root / "regions", regions=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], regions)
            batch41.run(source, root / "edges", edges=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], edges)
            batch41.run(source, root / "sleeves", sleeves=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], sleeves)
            batch41.run(source, root / "visible", visible=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], visible)
            from src.inference.auto53 import read_design as collars

            batch41.run(source, root / "collars", collars=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], collars)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "invalid53", collars=True, cuffs=True)
            batch41.run(source, root / "cuffs", cuffs=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], cuffs)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "invalid52", arms=True, cuffs=True)
            batch41.run(source, root / "arms", arms=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], arms)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "invalid51", arms=True, tones=True)
            batch41.run(source, root / "tones", tones=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], tones)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "invalid50", tones=True, visible=True)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "invalid49", sleeves=True, visible=True)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "invalid48", edges=True, sleeves=True)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "invalid47", regions=True, edges=True)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "mix", regions=True, garments=True)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "mixed", layers=True, garments=True)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "invalid", layers=True, reconcile=True)
            batch41.run(source, root / "old", focused=True)
            self.assertIs(evaluate.call_args.kwargs["reader"], old)
            with self.assertRaises(ValueError):
                batch41.run(source, root / "both", focused=True, reconcile=True)

    def test_zip_accounting_and_gallery(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(batch41, "Reviewer"),
            patch.object(batch41, "evaluate", side_effect=fake_result) as evaluate,
        ):
            source, output = Path(temp) / "cases.zip", Path(temp) / "new"
            with ZipFile(source, "x") as z:
                z.writestr("01-invalid.png", b"bad")
                for n in range(50):
                    z.writestr(f"원화{n:02}/art.png", sample(n))
                z.writestr("중복/<x>.png", sample(0))
                z.writestr("__MACOSX/file.png", sample(51))
                z.writestr("../outside.jpg", sample(52))
                z.writestr("readme.txt", b"notes")
            with redirect_stdout(io.StringIO()):
                report = batch41.run(source, output)
            self.assertEqual(report["counts"], {"ok": 50, "duplicate": 1, "error": 1})
            self.assertEqual(evaluate.call_count, 50)
            self.assertFalse((Path(temp) / "outside.jpg").exists())
            self.assertEqual(report, json.loads((output / "report.json").read_bytes()))
            self.assertEqual(len((output / "progress.jsonl").read_text("utf8").splitlines()), 52)
            with ZipFile(output / "skins.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.namelist()), 50)
            page = (output / "review.html").read_text("utf8")
            self.assertEqual(page.count("<figure>"), 250)
            self.assertEqual(page.count("download="), 50)
            self.assertIn("&lt;x&gt;", page)
            self.assertNotIn("<x>", page)
            with self.assertRaises(FileExistsError):
                batch41.run(source, output)

    def test_folder_and_size_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "drawing.PNG").write_bytes(sample(21))
            name, length, load = next(batch41.sources(root))
            self.assertEqual(name, "drawing.PNG")
            self.assertEqual(batch41.decode(length, load).getpixel((33, 32))[0], 21)
            with self.assertRaises(ValueError):
                batch41.run(root, root / "out")
            with self.assertRaises(ValueError):
                batch41.decode(70_000_000, lambda: self.fail("must check size first"))
