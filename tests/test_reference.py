"""Reference generation contracts with no GPU, weights, or Blender."""

import json
import unittest

import numpy as np
from PIL import Image

from src.data.skin_format import uv_masks
from src.inference.reference import parse, prepare, layout, palette, caption
from src.inference.reference_flow import choose, color_fit
from src.inference.reference_style import tailored
from src.inference.retouch import changes, validate_skin


def sample():
    return parse(
        json.dumps(
            dict(
                framing="upper",
                hair="teal bangs",
                eyes="brown",
                top="orange jacket with star",
                inner="white shirt",
                bottom="cargo pants",
                shoes="boots",
            )
        )
    )


def original():
    a = np.zeros((64, 64, 4), dtype=np.uint8)
    a[uv_masks("classic")[1]] = (90, 100, 130, 255)
    return Image.fromarray(a)


class ReferenceTests(unittest.TestCase):
    def test_manual_framing_wins(self):
        data = dict(sample(), framing="portrait")
        self.assertEqual(parse(json.dumps(data), manual=True)["framing"], "portrait")
        for invalid in ('{"hair":"red","framing":"half"}', '{"top":"jacket"} extra'):
            with self.assertRaises(ValueError):
                parse(invalid, manual=True)

    def test_model_json(self):
        info = sample()
        self.assertEqual(info["framing"], "full")
        self.assertEqual(info["headwear"], "unknown")
        self.assertNotIn("unknown", caption(info))
        fenced = parse(
            '~~~json {"framing":"portrait","hair":"teal","top":true,"unexpected":"extra"} ~~~'
        )
        self.assertEqual(fenced["top"], "unknown")
        self.assertNotIn("unexpected", fenced)
        self.assertEqual(fenced["framing"], "portrait")
        for malformed in ("{}", "oops", '{"hair":null}'):
            with self.assertRaises(ValueError):
                parse(malformed)

    def test_reject_blank(self):
        for image in (None, Image.new("RGBA", (100, 100)), Image.new("RGB", (100, 100), "white")):
            with self.assertRaises(ValueError):
                prepare(image)

    def test_frame_visibility(self):
        raw = Image.new("RGBA", (140, 240))
        for y, end, color in [
            (0, 44, "#324956"),
            (44, 110, "#FA8333"),
            (110, 180, "#443862"),
            (180, 200, "#A26440"),
        ]:
            raw.paste(color, (20, 20 + y, 120, 20 + end))
        image = prepare(raw)
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
        parts, _ = layout(image, "full")
        self.assertEqual(
            palette(parts),
            dict(
                hair="#324956",
                face="#324956",
                top="#FA8333",
                inner="#FA8333",
                bottom="#443862",
                shoes="#A26440",
            ),
        )
        self.assertEqual(set(layout(image, "upper")[0]), {"head", "coat"})
        self.assertEqual(set(layout(image, "portrait")[0]), {"head"})

    def test_write_only_enabled(self):
        info = sample()
        base = original()
        colors = dict(
            hair="#22444F",
            face="#DDA980",
            top="#DD7728",
            inner="#EFE9D4",
            bottom="#34304F",
            shoes="#554033",
        )
        for key in ("head", "coat", "legs"):
            out, applied = tailored(base, info, colors, [key])
            self.assertEqual(applied, [key])
            validate_skin(out, "classic")
            self.assertGreater(changes(base, out, key), 0)
            self.assertEqual(tailored(out, info, colors, [key])[0].tobytes(), out.tobytes())
        info.update(headwear="helmet", top="dress", bottom="shorts")
        out, applied = tailored(base, info, colors, ["head", "coat", "legs"])
        self.assertEqual(applied, [])
        self.assertEqual(base.tobytes(), out.tobytes())

    def test_color_fit(self):
        patch = Image.new("RGB", (8, 8), "blue")
        self.assertEqual(color_fit(patch, "#0000FF"), 1.0)
        self.assertEqual(color_fit(patch, "#FFFF00"), 0.0)

    def test_reject_regression(self):
        def row(fit, local=0.62, edges=0.22, changed=16):
            return dict(fit=fit, changed=changed, local={"head": local}, edges={"face": edges})

        base = row(0.5, changed=0)
        other = [row(0.51, 0.61), row(0.7, edges=0.01), row(0.6, changed=0), row(0.5005)]
        self.assertEqual(choose([base] + other, "head")[0], 0)
        self.assertEqual(choose([base] + other + [row(0.52)], "head")[0], 5)
        self.assertEqual(choose([base] + other, None)[0], 2)
