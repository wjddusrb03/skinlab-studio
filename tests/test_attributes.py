"""Tests for the optional local attribute pass; no weights or image fixtures needed."""

import json
import unittest
from unittest.mock import patch, Mock
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.inference.reference import parse
from src.inference import attribute_read as ar


def base(**overrides):
    fields = {
        "framing": "full",
        "hair": "blue",
        "headwear": "none",
        "top": "green jacket",
        "bottom": "black pants",
        "shoes": "boots",
    }
    fields.update(overrides)
    return parse(json.dumps(fields), manual=True)


def eyes():
    return dict(
        detail={"cover": "sunglasses", "hair": "white"},
        similarities={"blindfold": 0.235, "sunglasses": 0.24, "bare": 0.17, "glasses": 0.16},
        cues={"band": "black", "pale_crown": True},
    )


def body():
    p = np.full((340, 110, 3), 255, dtype=np.uint8)
    p[10:70, 30:80] = [150, 110, 70]
    p[70:150, 20:90] = [50, 100, 80]
    p[150:210, 12:98] = [166, 53, 65]
    p[210:330, 26:46] = p[210:330, 64:84] = [32, 38, 41]
    return Image.fromarray(p)


class AttributeTests(unittest.TestCase):
    def test_model_values_are_allowlisted(self):
        self.assertEqual(
            ar.decode("eyes", '~~~{"cover":"GLASSES","hair":"red","command":"other"}~~~'),
            {"cover": "glasses", "hair": "red"},
        )
        for raw in ("oops", "[]", '{"neck":false}', '{"neck":"red hood, draw everything"}'):
            self.assertEqual(ar.decode("neck", raw), {})

    def test_unknown_crop_does_not_edit(self):
        info = base(framing="portrait")
        with (
            patch.object(ar, "classify", return_value={"eyes": {}}),
            patch.object(ar, "query_text", side_effect=ValueError) as ask,
        ):
            log = ar.inspect(None, None, None, body(), info)
        self.assertEqual(ask.call_count, 1)
        self.assertEqual(log["description"], info)
        self.assertEqual(log["regions"]["eyes"]["action"], "hold")
        self.assertIn("범위 밖", ar.explanation(log))

    def test_continuous_band_inside_dark_lenses(self):
        a = np.full((100, 100, 3), 236, dtype=np.uint8)
        a[41:55, 25:75] = 34
        self.assertEqual(ar.eye_band(Image.fromarray(a)), "black")
        a[41:55, 46:54] = 221
        self.assertIsNone(ar.eye_band(Image.fromarray(a)))

    def test_unknown_iris_and_opaque_band(self):
        d = base()
        self.assertEqual(ar.decide("eyes", eyes(), d)[0], "apply")
        self.assertEqual(d["headwear"], "black blindfold")
        self.assertEqual(d["hair"], "white")
        self.assertEqual(d["bottom"], "black pants")

    def test_glasses_and_visible_eyes_protected(self):
        for d in [
            base(accessory="black sunglasses"),
            base(eyes="brown"),
            base(headwear="silver helmet"),
        ]:
            before = d.copy()
            ar.decide("eyes", eyes(), d)
            self.assertEqual(d, before)

    def test_hidden_attribute(self):
        item = eyes()
        item["detail"]["cover"] = "hidden"
        self.assertEqual(ar.decide("eyes", item, base())[0], "hidden")

    def test_do_not_override_scarf(self):
        item = dict(
            detail={"neck": "hood", "color": "red"},
            similarities={"hood": 0.27, "scarf": 0.2},
            cues={"red_fabric": True},
        )
        d = base(accessory="red scarf")
        self.assertEqual(ar.decide("neck", item, d)[0], "hold")
        self.assertEqual(d["top"], "green jacket")
        d = base()
        ar.decide("neck", item, d)
        self.assertEqual(d["top"], "green jacket with red hood")

    def test_hem_and_legs(self):
        im = body()
        hem = ar.hem_signal(im)
        self.assertTrue(hem["dark"])
        d = base()
        item = dict(
            detail={"garment": "skirt", "color": "red"},
            similarities={"skirt": 0.25, "pants": 0.22},
            cues={"hem": hem},
        )
        self.assertEqual(ar.decide("lower", item, d)[0], "apply")
        self.assertEqual(d["bottom"], "red skirt, dark tights")
        im.info["segmentation"] = "uncertain"
        self.assertIsNone(ar.hem_signal(im))
        item["cues"]["hem"] = None
        self.assertEqual(ar.decide("lower", item, base())[0], "hold")

    def test_no_skirt_when_visual_evidence_says_trousers(self):
        item = dict(
            detail={"garment": "skirt"},
            similarities={"pants": 0.28, "skirt": 0.22},
            cues={"hem": ar.hem_signal(body())},
        )
        d = base()
        self.assertEqual(ar.decide("lower", item, d)[0], "hold")
        self.assertEqual(d["bottom"], "black pants")

    def test_real_beard_not_removed_by_uncertain_cues(self):
        for absent, expected in [(0.21, "beard"), (0.24, "unknown")]:
            info = base(framing="portrait", accessory="beard")
            with (
                patch.object(
                    ar,
                    "classify",
                    return_value={"eyes": {}, "facial_hair": {"absent": absent, "present": 0.20}},
                ),
                patch.object(ar, "query_text", return_value="{}"),
            ):
                audit = ar.inspect(None, None, None, body(), info)
            self.assertEqual(audit["description"]["accessory"], expected)
            self.assertEqual(info["accessory"], "beard")

    def test_crops_by_framing(self):
        for view, n in [("full", 3), ("upper", 2), ("portrait", 1)]:
            self.assertEqual(len(list(ar.crops(body(), view))), n)


class ReferencePanelTests(unittest.TestCase):
    def test_manual_preserved_and_results_zip(self):
        from scripts.reference_ui import package_analysis, resolve_info

        extract = Mock(side_effect=AssertionError("manual input must not trigger model"))
        im = body()
        info, state = resolve_info(im, json.dumps(base()), True, None, extract)
        self.assertEqual(state["source"], "manual")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with ZipFile(folder / "result.zip", "w") as bundle:
                bundle.writestr("old.txt", "original")
            package_analysis(folder, state)
            with ZipFile(folder / "result.zip") as bundle:
                self.assertEqual(json.loads(bundle.read("attributes.json"))["description"], info)
                self.assertEqual(bundle.read("old.txt"), b"original")

    def test_switch_invalidates_cache_and_protects_typed_changes(self):
        from scripts.reference_ui import resolve_info

        extract = Mock(return_value=base())
        im = body()
        d, state = resolve_info(im, "", True, None, extract)
        resolve_info(im, json.dumps(d), True, state, extract)
        self.assertEqual(extract.call_count, 1)
        resolve_info(im, json.dumps(d), False, state, extract)
        resolve_info(
            im.transpose(Image.Transpose.FLIP_TOP_BOTTOM), json.dumps(d), True, state, extract
        )
        self.assertEqual(extract.call_count, 3)
        _, manual = resolve_info(im, json.dumps(base(hair="red")), False, state, extract)
        self.assertEqual(manual["source"], "manual")
        self.assertEqual(extract.call_count, 3)


if __name__ == "__main__":
    unittest.main()
