from unittest import TestCase
from unittest.mock import patch
import numpy as np

from src.inference.atelier61 import build, check_skin, parent
from src.inference.auto61 import hands, shirt, dark_cuffs
from tests.test_auto60 import outfit


def design():
    return dict(outfit(), version="6.1", arm_length="long", details61={})


def arms(color="#CBC3E3"):
    return {k:dict(arm=[dict(ink=color) for _ in range(10)],
                   palm=dict(ink="#986953", n=185, dark=.32, skin=.4, light=.12))
            for k in ("left","right")}


class ReadClothing(TestCase):
    def test_requires_two_fabric_panels(self):
        img = np.full((95,100,3), [203.,195.,227.])
        img[:,42:55] = [52,108,175]
        d = dict(design(), tie="#405DB2")
        with patch("src.inference.auto61.window", return_value=(img,np.ones((95,100),bool))):
            self.assertIsNone(shirt(None, None, d, arms(), "shirt under a coat"))
            img[:,:38] = 0
            self.assertIsNone(shirt(None, None, d, arms(), "shirt"))
            img[:,:38] = [203,195,227]
            self.assertEqual(shirt(None, None, d, arms(), "shirt"), "shirt_panels")
            self.assertEqual(d["outer"].upper(), "#CBC3E3")
            self.assertEqual(d["tie"].upper(), "#346CAF")

    def test_no_dark_gloves_from_trouser_pixels_alone(self):
        d = dict(design(), rolled=True, glove="wrist", glove_ink="#364055")
        samples = arms()
        profiles = {k:dict(forearm=.8, wrist_skin=.64) for k in samples}
        pose = dict(size=[300,765], joints={k:[[0,0],[0,0],[100,330]] for k in samples})
        for k in samples:
            d["handwear"][k].update(kind="wrist", ink=d["cloth"])
            samples[k]["palm"].update(ink=d["cloth"], skin=0)
        self.assertIsNone(hands(None, pose, d, samples, profiles, "shirt and gloves"))
        self.assertEqual(hands(None, pose, d, samples, profiles, "shirt"),"trouser_overlap")
        self.assertIsNone(d["glove"])
        check_skin(build(d), d)

    def test_partial_white_gloves_need_both_wrists(self):
        d = design()
        a = arms()
        a["left"]["palm"].update(ink=d["cloth"], skin=0)
        a["right"]["palm"].update(ink="#DCDDE0", skin=.01, light=.72)
        pose = dict(size=[330,750], joints={k:[[0,0],[0,0],[190,315]] for k in a})
        with patch("src.inference.auto61.pale_wrist", side_effect=[True,False,True,True]):
            self.assertIsNone(hands(None, pose, d, a, a, "shirt"))
            self.assertEqual(hands(None, pose, d, a, a, "shirt"), "white_wrists")
        self.assertTrue(all(h["kind"]=="wrist" for h in d["handwear"].values()))
        check_skin(build(d), d)

    def test_fingerless_and_strict_validation(self):
        d = design()
        self.assertFalse(dark_cuffs(d, arms(d["cloth"]), d["details61"]))
        self.assertTrue(dark_cuffs(d, arms("#17172A"), d["details61"]))
        self.assertTrue(d["details61"]["open_tips"])
        pic = build(d)
        check_skin(pic,d)
        pic.putpixel((10,11),(1,2,3,255))
        with self.assertRaises(ValueError):
            check_skin(pic,d)
        for m in [{"frame":"#323234"},{"flaps":True},{"bad":True},{"open_tips":True},{"watch":"right"}]:
            with self.assertRaises(ValueError):
                parent(dict(design(),details61=m))
