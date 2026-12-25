from unittest import TestCase
import numpy as np

from eval.hold60.promotion import assess
from src.inference.atelier60 import build, parent, check_skin
from src.inference.atelier59 import build as before
from src.inference.auto60 import hem, neck, strand, length
from tests.test_auto51 import audit
from tests.test_auto59 import outfit as earlier


def outfit():
    return dict(earlier(), version="6.0", details60={})


class Evidence(TestCase):
    def test_tail(self):
        p = np.zeros((95, 100, 3))
        valid = np.ones((95, 100), bool)
        p[10:93, 45:54] = (212, 102, 71)
        self.assertTrue(strand(p, valid, "#D46647"))
        p[20:88, 47:52] = 0
        p[24:68, 40:46] = (212, 102, 71)
        self.assertFalse(strand(p, valid, "#D46647"))
        p.fill(0)
        for y in range(15, 70):
            x = 42 + (y - 15) // 2
            p[y, x:x+6] = (212, 102, 71)
        self.assertTrue(strand(p, valid, "#D46647"))
        self.assertTrue(strand(p[:, ::-1], valid, "#D46647"))
        self.assertFalse(strand(p, ~valid, "#D46647"))

    def test_location(self):
        d = dict(outfit(), top="shirt", sailor=None, scarf="none", bow="#DDEE00",
                 tie=None, high_collar=False, compact=False)
        a = audit("dress", accessory="golden bow on waist")
        self.assertEqual(neck(None, None, d, a, {}), "waist_bow")
        self.assertIsNone(d["bow"])
        a = audit("white shirt")
        a["focus"].update(tie="Yes", detail="red bow on belt")
        self.assertIsNone(neck(None, None, d, a, {}))
        a["focus"].update(detail="red bow on collar")
        self.assertEqual(neck(None, None, d, a, {}), "collar_bow")

    def test_hair_requires_pigment_below_neck(self):
        d = dict(hair="#372931", outer="#E2E4ED")
        p = np.full((95, 100, 3), 225.)
        m = np.ones((95, 100), bool)
        p[:12, 12:25] = [55, 41, 49]
        self.assertEqual(length((p, m), d), "shoulders")
        p[:42, 12:25] = [55, 41, 49]
        self.assertEqual(length((p, m), d), "long")
        self.assertEqual(length((p, ~m), d), "crop")
        self.assertEqual(length((p, m), dict(d, outer=d["hair"])), "crop")

    def test_sleeves(self):
        d = dict(outfit(), top="shirt", rolled=False, arm_length="long")
        lines = {k:dict(edge=12, valid=1., forearm=.91, elbow_cloth=.05) for k in ("left","right")}
        a = audit("shirt","A")
        lines["left"]["edge"] = 26
        self.assertIsNone(hem(d, a, lines, {}))
        lines["left"]["edge"] = 17
        self.assertEqual(hem(d, a, lines, {}), "upper_hem")
        self.assertEqual(d["arm_length"], "short")
        d.update(rolled=True, arm_length="long")
        self.assertIsNone(hem(d, a, lines, {}))

    def test_frame(self):
        d = dict(outfit(), wear="specs", fringe="classic", beard=False)
        baseline = before(parent(d))
        self.assertEqual(build(d).tobytes(), baseline.tobytes())
        d["details60"]["locks"] = "long"
        skin = build(d)
        self.assertNotEqual(skin.tobytes(), baseline.tobytes())
        contents = skin.tobytes()
        skin.putpixel((10, 10), (2, 3, 4, 0))
        self.assertEqual(build(d).tobytes(), contents)
        with self.assertRaises(ValueError):
            check_skin(skin, d)
        with self.assertRaises(ValueError):
            check_skin(baseline, d)
        with self.assertRaises(ValueError):
            parent(dict(d, wear="none"))
        for bad in ({"nothing": True}, {"bun": True}, {"fold": "#22EE33"}, {"school": "wide"}):
            with self.assertRaises(ValueError):
                parent(dict(d, details60=bad))

    def test_rare_gate(self):
        records = {
            f"{p}{i:03d}": {
                v: dict(rolled=i <= 4, glove=i in (3, 6), band=i in (2, 5)) for v in ("v59", "v60")
            }
            for p, n in zip("UWL", [6, 4, 4])
            for i in range(1, n + 1)
        }
        self.assertTrue(assess(records)["rare_pass"])
        records["U006"]["v60"]["rolled"] = True
        self.assertFalse(assess(records)["rare_pass"])
