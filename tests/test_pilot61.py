import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

from src.inference.pilot61 import seam, lower_legs, ribbon, white_fold, layers, paint
from src.inference.atelier61 import build
from tests.test_auto61 import design


class Finishing(unittest.TestCase):
    def test_seam_needs_contrast_on_one_side(self):
        pixels = np.full((95,100,3),200.)
        mask = np.ones((95,100),bool)
        self.assertIsNone(seam((pixels,mask)))
        pixels[52,63:86]=110
        self.assertEqual(seam((pixels,mask)),"left")
        self.assertEqual(seam((pixels[:,::-1],mask)),"right")
        pixels[52,13:34]=122
        self.assertIsNone(seam((pixels,mask)))
        self.assertIsNone(seam((pixels,~mask)))

    def test_separate_skin_below_hem(self):
        d = dict(design(),tights="#364057",skin="#F0D0CF")
        img = Image.new("RGB",(60,200),d["skin"])
        mask = np.ones((200,60),bool)
        with patch("src.inference.pilot61.subject", return_value=(img,mask)):
            self.assertTrue(lower_legs(img,d))
            self.assertFalse(lower_legs(img,dict(d,tights="#C84217")))
            mask[160:172] = False
            self.assertFalse(lower_legs(img,d))

    def test_scarf_and_bow_coverage(self):
        pixels = np.full((95,100,3),222.)
        d = dict(design(),outer="#DEDEDE",bow="#3366AA")
        mask = np.ones((95,100),bool)
        pixels[27:60,39:46] = [40,34,58]
        self.assertIsNone(ribbon((pixels,mask),d))
        pixels[27:60,53:63]=[40,34,58]
        self.assertEqual(ribbon((pixels,mask),d).lower(),"#28223a")

    def test_ignore_blank_background(self):
        pose=dict(joints=dict(left=[[20,30,1]]*24),size=[50,80])
        with patch("src.inference.pilot61.pale_wrist",return_value=False), patch(
            "src.inference.pilot61.subject",return_value=(Image.new("RGB",(50,80),"white"),np.ones((80,50),bool))
        ):
            self.assertFalse(white_fold(None,pose,"left"))

    def test_independent_paint(self):
        d=design()
        result=layers(d,{})
        result["handwear"]["left"]["kind"]="wrist"
        self.assertIsNone(d["handwear"]["left"]["kind"])
        self.assertEqual(paint(d,{}).tobytes(),build(d).tobytes())
        self.assertNotEqual(paint(d,{"chest":"right"}).tobytes(),build(d).tobytes())
