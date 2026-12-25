"""Test the Gradio edit path without allocating a GPU."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from PIL import Image

from scripts import feature_ui as ui
from src.data.skin_format import uv_masks
import numpy as np


def skin(color):
    a = np.zeros((64, 64, 4), dtype=np.uint8)
    a[uv_masks("classic")[1]] = [color, 50, 68, 255]
    return Image.fromarray(a)


class TestEditor(unittest.TestCase):
    def test_source_priority_and_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            state = (root, "classic")
            (root / "reference.sha256").write_text("abc", encoding="ascii")
            skin(50).save(root / "skin.png")
            self.assertEqual(ui.source_skin(None, state, "classic", "abc")[1], "skin.png")
            skin(70).save(root / "signature.png")
            self.assertEqual(ui.source_skin(None, state, "classic", "abc")[1], "signature.png")
            self.assertEqual(
                ui.source_skin(skin(90), state, "classic", "def")[0].tobytes(), skin(90).tobytes()
            )
            for body, source in [("slim", "abc"), ("classic", "def")]:
                with self.assertRaises(ValueError):
                    ui.source_skin(None, state, body, source)
            with self.assertRaises(ValueError):
                ui.source_skin(None, None, "classic", "abc")

    def test_selection_uses_fresh_base_with_cached_observations(self):
        def analyze(im, *, audit, info_override, **kwargs):
            audit["garment"] = {"top": "shirt"}
            return info_override

        im = Image.new("RGB", (96, 240), "white")
        im.paste("#ecba46", (14, 5, 82, 232))
        ops = [dict(key="shirt", area="coat", color=[224, 155, 100], why="test")]
        release = MagicMock()
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(ui, "analyze", side_effect=analyze),
            patch.object(ui, "design", return_value=ops),
        ):

            def run(value, cache, locks=(), top="blue"):
                return ui.edit(
                    Path(d),
                    release,
                    im,
                    json.dumps({"top": top, "framing": "full"}),
                    None,
                    None,
                    "classic",
                    skin(value),
                    ["shirt"],
                    locks,
                    cache,
                )

            first = run(44, None)
            second = run(77, first[-1], ["coat"])
            self.assertEqual(release.call_count, 1)
            with Image.open(first[3]) as a, Image.open(second[3]) as b:
                self.assertNotEqual(a.tobytes(), skin(44).tobytes())
                self.assertEqual(b.tobytes(), skin(77).tobytes())
            run(77, first[-1], top="green")
            self.assertEqual(release.call_count, 2)
            im.paste("#e1122a", (14, 5, 82, 232))
            run(77, first[-1])
            self.assertEqual(release.call_count, 3)
