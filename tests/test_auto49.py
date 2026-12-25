import unittest
from tests.test_auto42 import INFO, AUDIT, sample
from src.inference.auto42 import compose
from src.inference.atelier48 import build, upgrade
from src.inference.auto49 import combine, changes, palette
from src.inference.pigments49 import pigments
from src.inference.upper49 import windows
from src.inference.visible49 import vote, details
from src.inference.reference import prepare
from src.inference.stitch42 import EXTENSIONS


class TestVisible(unittest.TestCase):
    def setUp(self):
        self.pic = prepare(sample())
        self.d = upgrade(dict(compose(self.pic, INFO, AUDIT), top="shirt"))
        self.base = {k: v for k, v in self.d.items() if k not in EXTENSIONS | {"arm_length", "bow"}}
        self.base["version"] = "4.1"
        self.a = dict(description=dict(INFO, framing="upper", top="white shirt with navy tie"))
        score = dict(short=0.26, long=0.22, bare=0.22, bow=0.1, tie=0.24, plain=0.20)
        self.ev = dict(
            scale=[60, 90],
            origin=[44, 44],
            left=[0.1, 0.4, 0.45, 0.12],
            right=[0.1, 0.3, 0.3, 0.1],
            scores={k: score for k in ("torso", "neck", "left", "right")},
        )
        self.extra = dict(
            upper=dict(
                scores=dict(
                    shoulders=dict(open=0.3, covered=0.2, hidden=0.21),
                    collar=dict(bow=0.13, tie=0.19, other=0.11),
                )
            ),
            answers=dict(length="A", neck="A navy"),
            dyes=[],
        )

    def decide(self):
        return combine(self.base, self.a, self.ev, {}, self.extra)

    def test_visible_without_feet(self):
        d, r = self.decide()
        self.assertTrue(r["lower_estimated"])
        self.assertTrue(d["tie"])
        self.assertEqual(d["arm_length"], "short")
        self.assertEqual((d["cloth"], d["shoe"]), (self.base["cloth"], self.base["shoe"]))
        self.assertEqual(build(d).size, (64, 64))
        self.assertNotIn("tie", self.base)
        self.assertEqual(set(changes(self.base, d)), {"arm_length", "tie"})

    def test_hidden_arms_independent(self):
        self.extra["answers"]["length"] = "C"
        d, r = self.decide()
        self.assertEqual(r["length"], "estimated")
        self.assertTrue(d["tie"])

    def test_portrait_and_empty(self):
        self.a["description"]["framing"] = "portrait"
        self.assertEqual(self.decide()[0], self.base)
        self.assertEqual(windows(self.pic, self.a, self.ev), {})
        self.assertEqual(details(None, {}), {})
        self.assertEqual(vote("blue"), "C")
        self.assertEqual(vote("B. Green"), "B")

    def test_visible_ribbon(self):
        self.a["description"]["top"] = "white blouse with red ribbon"
        self.extra["answers"]["neck"] = "B red"
        d, _ = self.decide()
        self.assertTrue(d["bow"])
        self.assertFalse(d["tie"])
        build(d)

    def test_ribbon_outside_collar(self):
        self.a["description"].update(top="blue jacket", accessory="pink hair clip")
        self.extra["answers"]["neck"] = "B pink"
        self.assertFalse(self.decide()[0].get("bow"))

    def test_unconfirmed_neckwear(self):
        self.extra["answers"] = dict(neck="C", length="C")
        self.assertEqual(self.decide()[0], self.base)

    def test_conservative_arms_and_top(self):
        self.a["description"]["top"] = "white long-sleeved shirt"
        self.assertNotEqual(self.decide()[0].get("arm_length"), "short")
        self.a["description"]["top"] = "unknown"
        self.assertEqual(self.decide()[0], self.base)

    def test_repeated_vest_and_unilateral_patch(self):
        d = dict(self.d, outer="#FEFFFF", inner="#74898F", sleeve="#FEFFFF")
        dye = dict(ink="#74898A", share=0.48, bands=[0.32, 0.56, 0.41], levels=4)
        white = dict(ink="#FEFFFF", share=0.32, bands=[0.40, 0.12, 0.41], levels=5)
        palette(d, [dict(dye, bands=[0.03, 0.56, 0.70])], "vest over shirt")
        self.assertEqual(d["outer"], "#FEFFFF")
        second = palette(d, [dye, white], "vest over shirt")
        self.assertEqual(d["outer"], "#74898A")
        self.assertEqual(second, d["sleeve"])
        self.assertEqual(d["inner"], "#FEFFFF")

    def test_swatch_replay(self):
        a = pigments(self.pic, self.d, self.ev, {})
        self.assertTrue(a)
        self.assertEqual(a, pigments(self.pic, self.d, self.ev, {}))
        self.assertEqual([], pigments(self.pic, self.d, {}, {}))
