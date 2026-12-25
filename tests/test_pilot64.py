from unittest import TestCase
from PIL import Image
import numpy as np
from unittest.mock import patch
from src.inference.pilot64 import shirt_width, collar_tie, hemline, paint, refine
from src.inference.finish import audit
from src.inference.atelier64 import build
from tests.test_auto61 import design


class GarmentReview(TestCase):
    def setUp(self):
        self.p = np.full((95,100,3),[60.,51.,71.])
        self.mask = np.ones((95,100),bool)
        self.patch = self.p,self.mask

    def test_width_is_continuous(self):
        self.p[:,44:56] = [20,132,152]
        self.assertFalse(shirt_width(self.patch,"#148498"))
        self.p[:,31:67] = [20,132,152]
        self.assertTrue(shirt_width(self.patch,"#148498"))
        self.mask[:,:]=False
        self.assertFalse(shirt_width(self.patch,"#148498"))

    def test_wrong_tie_requires_clear_stripe(self):
        d = dict(tie="#3C3347",outer="#3C3347",skin="#D69054",inner="#FFFFFF")
        self.assertIsNone(collar_tie(self.patch,d))
        self.p[:,45:55]=[20,132,152]
        self.assertEqual(collar_tie(self.patch,d),"#148498")
        self.assertIsNone(collar_tie(self.patch,dict(d,tie="#ECAB7A")))

    def test_short_inputs_unchanged(self):
        old = design()
        self.assertEqual(refine(None,old,dict(description=dict(framing="partial")),True,None),(old,{}))
        self.assertEqual(refine(None,old,{},None,None),(old,{}))

    def test_cloth_tracks_both_width_and_color(self):
        pixels = np.full((400,160,3), [43,51,66],dtype=np.uint8)
        valid = np.ones((400,160),bool)
        pixels[318:]=[210,171,116]
        art = Image.fromarray(pixels)
        with patch("src.inference.pilot64.subject",return_value=(art,valid)):
            self.assertIsNone(hemline(art,"#2B3342"))
            valid[319:]=False
            valid[319:,49:67]=True
            valid[319:,94:112]=True
            self.assertIn(hemline(art,"#2B3342"),range(78,81))
            self.assertIsNone(hemline(art,"#D2AB74"))

    def test_nonmutating_paint(self):
        d=dict(design(),version="6.3",details62={},details63={})
        old=build(d)
        self.assertEqual(paint(d,{}).tobytes(),old.tobytes())
        for marks in [{"coil":True},{"open":"#534B43"},{"ivory":"#EEECEF"},{"ankles":True},{"calves":True}]:
            skin=paint(d,marks)
            self.assertNotEqual(old.tobytes(),skin.tobytes())
            status=audit(skin)
            self.assertFalse(any(status[k] for k in ("unused","base_gaps","partial_outer")))
        self.assertEqual(build(d).tobytes(),old.tobytes())
