import unittest
from src.inference.auto42 import compose
from src.inference.auto48 import combine, changes
from src.inference.atelier48 import build, upgrade, short, inspect_design, export
from src.inference.atelier47 import build as legacy
from src.inference.stitch42 import Canvas
from src.inference.reference import prepare
from src.inference.lenses48 import views
from tests.test_auto42 import INFO, AUDIT, sample
import numpy as np


class Test48(unittest.TestCase):
    def setUp(self):
        self.d = dict(compose(prepare(sample()), INFO, AUDIT), top="shirt")
        self.a = dict(
            focus=dict(arms="A.", specs="No", detail="Blue shirt with red bow tie"),
            description=dict(top="short-sleeved shirt"),
            regions=dict(eyes=dict(similarities=dict(bare=0.2, glasses=0.19), box=[1, 1, 82, 80])),
        )
        self.ev = dict(
            scores={k: dict(short=0.22, bare=0.20, long=0.19) for k in ("left", "right", "torso")}
        )
        self.lens = dict(
            scores={k: dict(frames=0.19, eyes=0.20, covered=0.17) for k in ("head", "eyes")}
        )

    def decide(self, **kw):
        return combine(dict(self.d, **kw), self.a, self.ev, {}, self.lens)

    def test_short_shirt(self):
        for tie in ("#DDAACC", None):
            d = self.decide(tie=tie)
            self.assertEqual((d["top"], d["tie"], short(d)), ("shirt", tie, True))
            self.assertEqual(bool(d["bow"]), not tie)
            new = Canvas(build(d), d)
            old = Canvas(build(dict(d, arm_length="long")), d)
            for part in ("head", "hat", "body", "jacket"):
                for face in ("front", "back", "left", "right", "bottom", "top"):
                    np.testing.assert_array_equal(old.tile(part, face), new.tile(part, face))
            self.assertFalse(
                np.array_equal(old.tile("left_arm", "back"), new.tile("left_arm", "back"))
            )

    def test_lapel(self):
        for text in (
            "no red bow tie",
            "blouse with red ribbon in her hair",
            "blue ribbon on the belt",
            "blue bow at the waist",
        ):
            self.a["focus"]["detail"] = text
            self.assertIsNone(self.decide()["bow"])
        self.a["focus"]["detail"] = "blouse with blue ribbon at the collar"
        self.assertTrue(self.decide()["bow"])
        self.assertIsNone(self.decide(scarf="left")["bow"])

    def test_conflicting_sleeves(self):
        self.a["focus"]["detail"] = "rolled long sleeves"
        self.assertFalse(short(self.decide()))
        self.a["focus"]["detail"] = "blouse"
        del self.ev["scores"]["left"]
        self.assertFalse(short(self.decide()))

    def test_lenses(self):
        self.assertEqual(self.decide(wear="specs")["wear"], "none")
        for k in ("shades", "band", "hood"):
            self.assertEqual(self.decide(wear=k)["wear"], k)
        self.lens["scores"]["head"]["frames"] = 0.26
        self.assertEqual(self.decide(wear="specs")["wear"], "specs")
        self.a["focus"]["specs"] = "Yes"
        self.lens["scores"]["eyes"]["frames"] = 0.22
        self.assertEqual(self.decide(wear="none")["wear"], "specs")
        self.lens = {}
        self.assertEqual(self.decide(wear="none")["wear"], "none")

    def test_views(self):
        self.assertEqual(set(views(sample(), self.a)), {"head", "eyes"})
        for rect in ([1, 2, 3, 4], [-2, 1, 82, 90], [1, 1, 1000, 52]):
            self.a["regions"]["eyes"]["box"] = rect
            self.assertFalse(views(sample(), self.a))

    def test_legacy_and_bad_inputs(self):
        d = upgrade(self.d)
        self.assertFalse(changes(self.d, d))
        self.assertEqual(build(d).tobytes(), legacy(self.d).tobytes())
        self.assertEqual(build(self.d).tobytes(), legacy(self.d).tobytes())
        for kw in (dict(bow="#001122", tie="#332211"), dict(bow="xyz"), dict(arm_length="half")):
            with self.assertRaises(ValueError):
                build(dict(d, **kw))
        _, state = inspect_design(d)
        with self.assertRaises(ValueError):
            export(None, dict(d, arm_length="short"), state)
