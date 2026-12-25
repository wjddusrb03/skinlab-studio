from unittest import TestCase
import numpy as np

from src.inference.auto64 import pair_colour, centre_panel
from src.inference.atelier64 import build, check_skin, parent
from tests.test_auto61 import design


class Occlusion(TestCase):
    def setUp(self):
        self.p = np.full((95,100,3), [220.,156.,131.])
        self.valid = np.ones((95,100),bool)
        self.patch = self.p,self.valid

    def test_two_offset_tracks(self):
        for shift in (-14,0,14):
            self.setUp()
            for x in [18,74]:
                self.p[22:65,x+shift:x+shift+8] = [43,60,45]
            self.assertEqual(pair_colour(self.patch,"#DC9C83"),"#2B3C2D")
            self.assertEqual(pair_colour((self.p[:,::-1],self.valid),"#DC9C83"),"#2B3C2D")

    def test_one_track_or_solid_panel(self):
        self.p[:,30:39]=[40,70,40]
        self.assertIsNone(pair_colour(self.patch,"#DC9C83"))
        self.p[:,30:74]=[40,70,40]
        self.assertIsNone(pair_colour(self.patch,"#DC9C83"))

    def test_two_dissimilar_tracks(self):
        self.p[:,12:22]=[25,90,34]
        self.p[:,70:80]=[90,25,66]
        self.assertIsNone(pair_colour(self.patch,"#DC9C83"))

    def test_opening_rejects_skin_and_gaps(self):
        d=dict(outer="#DC9C83",skin="#975337",high_collar=False)
        self.p[:,25:63]=[36,26,31]
        self.assertEqual(centre_panel(self.patch,d),"#241A1F")
        self.valid[:,30:65]=False
        self.assertIsNone(centre_panel(self.patch,d))
        self.valid[:]=True
        self.p[:,25:63]=[151,83,55]
        self.assertIsNone(centre_panel(self.patch,d))

    def test_round_trip_and_tamper(self):
        d=dict(design(),version="6.4",details62={},details63={},rolled=True,
               details64={"lapels":"#261D20"},inner="#261D20",tie=None,bow=None)
        self.assertEqual(parent(d)["version"],"6.3")
        im=build(d)
        check_skin(im,d)
        im.putpixel((23,26),(0,255,0,255))
        with self.assertRaises(ValueError):
            check_skin(im,d)
        for bad in ({"wrong":True},{"webbing":"#010101"},{"puff":True},{"lapels":"#121212"},{},None):
            with self.assertRaises(ValueError):
                build(dict(d,details64=bad))
