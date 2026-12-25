from unittest import TestCase
from unittest.mock import patch

import numpy as np

from eval.hold59.promotion import assess
from src.inference.atelier59 import build, parent, check_skin
from src.inference.atelier58 import build as before
from src.inference.auto59 import collar, sleeves
from tests.test_auto55 import dressed
from tests.test_auto51 import audit


def outfit():
    return dict(dressed(None), version="5.9", accents={}, finishing={}, tailoring={}, couture={})


class Evidence(TestCase):
    def test_tie_requires_drop(self):
        d = dict(outfit(), top="shirt", sailor="#336699", tie=None, bow=None)
        a = audit("shirt", accessory="blue tie")
        a["focus"].update(tie="Yes", detail="shirt with blue necktie")
        p = np.zeros((95, 100, 3))
        valid = np.ones((95, 100), bool)
        with patch("src.inference.auto59.window", return_value=(p, valid)):
            p[30:55, 34:66] = (51, 102, 153)
            self.assertFalse(collar(None, None, a, d, {}))
            p[55:, 45:54] = (51, 102, 153)
            self.assertEqual(collar(None, None, a, d, {}), "tie_drop")
        self.assertEqual(d["tie"], "#336699")
        self.assertIsNone(d["sailor"])

    def test_knot_and_scarf(self):
        d = dict(outfit(), top="shirt", outer="#EEEEEE", tie=None, bow=None, sailor=None)
        a = audit("shirt", accessory="black bow tie")
        a["focus"].update(tie="Yes", detail="bow tie and scarf")
        self.assertIsNone(collar(None, None, a, d, {}))
        a["focus"]["detail"] = "small bow tie"
        self.assertEqual(collar(None, None, a, d, {}), "dark_knot")
        self.assertTrue(d["compact"])
        self.assertIsNone(d["tie"])

    def test_two_arms(self):
        d = outfit()
        a = audit("shirt", "A")
        p = {
            side: dict(valid=0.92, edge=22, elbow_cloth=0.78, forearm=0.75, upper_skin=0.1)
            for side in ("right", "left")
        }
        p["left"]["edge"] = None
        self.assertIsNone(sleeves(d, a, p, {}))
        p["left"]["edge"] = 23
        self.assertEqual(sleeves(d, a, p, {}), "past_elbow")
        for line in p.values():
            line.update(elbow_cloth=0.05, edge=None)
        self.assertEqual(sleeves(d, a, p, {}), "free_elbow")
        self.assertEqual(d["arm_length"], "short")
        d.update(arm_length="long", rolled=True)
        self.assertIsNone(sleeves(d, a, p, {}))

    def test_frame(self):
        d = dict(outfit(), wear="specs", fringe="classic", beard=False)
        baseline = before(parent(d))
        self.assertEqual(build(d).tobytes(), baseline.tobytes())
        d["couture"]["spectacles"] = "wine"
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
                parent(dict(d, couture=bad))

    def test_rare_gate(self):
        records = {
            f"{p}{i:03d}": {
                v: dict(rolled=i <= 4, glove=i in (3, 6), band=i in (2, 5)) for v in ("v58", "v59")
            }
            for p, n in zip("UVL", [6, 4, 4])
            for i in range(1, n + 1)
        }
        self.assertTrue(assess(records)["rare_pass"])
        records["U006"]["v59"]["rolled"] = True
        self.assertFalse(assess(records)["rare_pass"])
