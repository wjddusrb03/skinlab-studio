import unittest
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.inference.auto51 import decide, combine
from src.inference.arms51 import trace, patch, measure
from src.inference.auto49 import extend, changes
from src.inference.atelier48 import build, short


def audit(text="blue hoodie", vote="B", accessory="none"):
    return dict(
        description=dict(top=text, framing="full", accessory=accessory), focus=dict(arms=vote)
    )


def views(bare=0.0, visible=0.0):
    return {
        "scores": {
            k: dict(long=0.20, bare=0.20 + bare, short=0.20 + visible)
            for k in ("torso", "left", "right")
        }
    }


def legacy():
    return dict(
        version="4.1",
        haircut="bob",
        wear="none",
        top="hoodie",
        legs="jeans",
        footwear="sneakers",
        beard=False,
        finish=True,
        skin="#F0CBAA",
        hair="#222633",
        iris="#28283A",
        outer="#346CAF",
        inner="#FFFFFF",
        cloth="#364055",
        shoe="#223344",
        sleeve="#346CAF",
        scarf="none",
        accent="#365678",
        tights=None,
    )


class Arms(unittest.TestCase):
    def test_sloped_path_not_fingers(self):
        y, x = np.mgrid[0:100, 0:150] / 100
        arm = abs(x - (0.37 + y * 0.9)) < 0.065
        run = trace(x.ravel(), y.ravel(), arm.ravel(), 10000)
        self.assertGreaterEqual(run["run"], 10)
        hand = trace(x.ravel(), y.ravel(), (arm & (y > 0.88)).ravel(), 10000)
        self.assertLessEqual(hand["run"], 2)
        self.assertEqual(hand["upper"], 0)

    def test_stitched_patch_mirror_and_fabric_veto(self):
        y, x = np.mgrid[0:100, 0:100].reshape(2, -1) / 100
        p = np.tile([45.0, 96.0, 170.0], (len(x), 1))
        p[(abs(x - 0.45) < 0.06) & (abs(y - 0.20) < 0.045)] = 242
        p[(abs(x - 0.45) < 0.04) & (abs(y - 0.20) < 0.03)] = [175, 55, 60]
        for sign, side in ((1, "left"), (-1, "right")):
            mark = patch(sign * x, y, p, 10000, "#2D60AA")
            self.assertEqual(mark, dict(badge="sleeve_" + side, badge_ink="#AF373C"))
        self.assertIsNone(patch(x, y, p, 10000, "#FBF1B3"))
        p[p[:, 0] == 242] = [45, 96, 170]
        self.assertIsNone(patch(x, y, p, 10000, "#2D60AA"))

    def test_skin_swatch_and_garment_veto(self):
        im = Image.new("RGB", (130, 200), "#346CAF")
        d = legacy()
        draw = ImageDraw.Draw(im)
        draw.rectangle((45, 18, 85, 56), fill=d["skin"])
        draw.rectangle((10, 60, 24, 134), fill=d["skin"])
        im = ImageOps.expand(im.convert("RGBA"), border=12, fill=(0, 0, 0, 0))
        ev = dict(origin=[65, 60], scale=[100, 100])
        m = measure(im, d, ev)
        self.assertGreaterEqual(m["left"]["upper"], 5)
        self.assertEqual(m["right"]["upper"], 0)
        flipped = measure(ImageOps.mirror(im), d, ev)
        self.assertGreaterEqual(flipped["right"]["upper"], 5)
        self.assertEqual(measure(im, dict(d, sleeve=d["skin"]), ev)["left"]["run"], 0)

    def test_detached_glove_and_layer(self):
        d = legacy()
        m = {k: dict(upper=4, run=4) for k in ("left", "right")}
        ev = views(0.023, 0.014)
        self.assertEqual(
            decide(d, audit("black top", "B", "black gloves"), ev, m, {}), ("short", "upper")
        )
        self.assertIsNone(decide(d, audit("jacket over a black top", "A"), ev, m, {})[0])
        self.assertIsNone(decide(d, audit("black top"), views(-0.02, -0.01), m, {})[0])
        self.assertIsNone(decide(d, audit("vest"), ev, {}, {})[0])

    def test_new_design_does_not_change_source(self):
        prior = legacy()
        im = Image.new("RGB", (96, 128), "white")
        current, meta = combine(im, prior, audit(), {}, {}, {})
        self.assertEqual(prior, legacy())
        self.assertTrue(meta["hood"])
        self.assertFalse(short(current))
        self.assertEqual(build(current).size, (64, 64))
        self.assertFalse(changes(prior, current))
        second, _ = combine(im, current, audit(), {}, {}, {})
        self.assertEqual(second, current)
        new, _ = combine(im, dict(prior, top="knit"), audit("navy tank top"), {}, {}, {})
        self.assertTrue(short(new))
        self.assertEqual(new["top"], "knit")
        self.assertEqual(build(new).size, (64, 64))
        self.assertIsNone(decide(prior, audit("tank top under a coat"), {}, {}, {})[0])

    def test_unsupported_tee_and_known_tee(self):
        d = extend(dict(legacy(), top="tee"))
        self.assertEqual(
            decide(d, audit("unknown, unknown"), views(), {"face": [240, 210, 180]}, {}),
            ("long", "unsupported"),
        )
        self.assertIsNone(
            decide(d, audit("gray t-shirt"), views(), {"face": [240, 210, 180]}, {})[0]
        )
        self.assertIsNone(decide(d, audit("unknown"), views(), {}, {})[0])
