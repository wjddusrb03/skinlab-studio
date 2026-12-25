import unittest
import numpy as np
from src.inference.auto47 import _collar, _face, _sleeves, combine
from src.inference.atelier47 import finish, build


class LocalTest(unittest.TestCase):
    def setUp(self):
        self.d = dict(top="tee", sleeve="#AF8760", outer="#AF8760", tie=None, skin="#654B39")
        self.old = dict(self.d, top="jacket", sleeve="#BB9988")
        self.m = dict(
            face=[212, 176, 152],
            skin_delta=104,
            left=[0, 0, 0, 0, 0.52, 0.8],
            right=[0, 0, 0, 0, 0.51, 0.73],
        )
        self.ev = dict(
            frame="full",
            scores={k: dict(short=0.18, bare=0.13, long=0.21) for k in ("torso", "left", "right")},
        )

    def test_wrist_only(self):
        _sleeves(self.d, self.old, self.m, self.ev, "coat")
        self.assertEqual(self.d, self.old)

    def test_arms_ignore_incomplete_crop(self):
        for variant in ("upper", "missing", "contradiction"):
            m = dict(self.m)
            ev = dict(self.ev)
            if variant == "upper":
                ev["frame"] = "upper"
            if variant == "missing":
                m["left"] = [None] * 6
            if variant == "contradiction":
                ev["scores"]["left"]["short"] = 0.24
            _sleeves(self.d, self.old, m, ev, "coat")
            self.assertEqual(self.d["top"], "tee")

    def test_both_forearms(self):
        for k in ("left", "right"):
            self.m[k] = [0, 0.05, 0.45, 0.32, 0.15, 0]
            self.ev["scores"][k]["short"] = 0.23
        self.ev["scores"]["torso"]["short"] = 0.24
        for text, expected in [("rolled shirt", "jacket"), ("shirt", "tee")]:
            draft = self.old.copy()
            _sleeves(draft, self.old, self.m, self.ev, text)
            self.assertEqual(draft["top"], expected)

    def test_neck_conflict(self):
        for text, keep in [
            ("military collar with scarf", True),
            ("blouse with neckerchief", False),
            ("blue tie and scarf", True),
        ]:
            d = {"tie": "#913A19"}
            _collar(
                d,
                text,
                dict(neck_span=0.19, tail="left"),
                dict(scores={"neck": dict(tie=0.24, scarf=0.20)}),
            )
            self.assertEqual(keep, bool(d["tie"]))
            if not keep:
                self.assertEqual(d["scarf"], "left")
                self.assertEqual(d["accent"], "#913A19")

    def test_uncertain_face_and_missing_observation(self):
        self.assertIsNone(_face(np.full((6, 3), 140.0), np.zeros(6), np.zeros(6), 0.5))
        out, m = combine(None, self.old, self.d, {}, {})
        self.assertEqual((out, m), (self.d, {}))

    def test_skin_sample_not_hat(self):
        pixels = np.array([[93.0, 58.0, 44.0]] * 40 + [[220.0, 181.0, 161.0]] * 60)
        np.testing.assert_allclose(
            _face(pixels, np.zeros(100), np.linspace(-0.8, 0, 100), 1), pixels[-1]
        )

    def test_keep_earlier_schema(self):
        self.assertEqual(finish(dict(version="4.1")), {"version": "4.1"})
        self.assertEqual(finish(dict(version="4.2", long_skirt=True))["version"], "4.7")
        self.assertEqual(finish(dict(version="4.2", fringe="knot", wear="hood"))["version"], "4.2")
        with self.assertRaises(ValueError):
            build({"version": "4.7"})
