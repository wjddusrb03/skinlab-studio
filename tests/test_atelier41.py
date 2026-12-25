"""Design replay, image-only analysis, UV checks and review safeguards, without GPU."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.blind41 import ballot
from src.inference import atelier41 as workflow
from src.inference.brief_read import read_design, to_design
from src.inference.details import block
from src.inference.tailoring import PARTS, CHOICES, build, check_skin

BRIEFS = json.loads((Path(__file__).resolve().parents[1] / "examples/briefs40.json").read_bytes())
EXPECTED = {
    "X01": "1a885589a2d0d9288171cdf987211fb5daebc8cf9c0fd817d9e2dabca1e5bddf",
    "X04": "d8f181da56d07344724c3c5cf883bf75021f2d600245e766476fe0efe598d0de",
    "X12": "58070e999fc0c36415686e8fe0856fdbc23de9ed581bbfbc381268b42785898c",
    "R01": "7a730e747c06c83ed555ad173654b72a04c20b915c0bd7df228dbcd30d9dae7a",
    "R02": "bccd555182d45b0693dbcbea27651267bb7ba3f7a5c37aaab7e46079e71ceb01",
    "R03": "21d758f1dc71f744260d89c17cb0175be4453be6bd9571f55c4e58e8e8bfd0f3",
    "R06": "f286df34fb6dcca366a4abb2236b23ab476cb546851d0429e358cf4dbe1a6349",
}
DESIGN = dict(
    BRIEFS[0]["design"],
    version="4.1",
    wear="none",
    top="coat",
    sleeve="#383741",
    scarf="left",
    accent="#eeac36",
    tights=None,
    haircut="sweep",
)
INFO = dict(
    framing="full",
    hair="black curls",
    eyes="brown",
    accessory="none",
    top="blue hoodie",
    headwear="hood",
    inner="yellow shirt",
    bottom="cargo trousers",
    shoes="white sneakers",
)


def figure():
    im = Image.new("RGB", (100, 256), "white")
    im.paste("#233A84", (15, 38, 85, 119))
    im.paste("#FAE678", (40, 48, 60, 119))
    im.paste("#221D1B", (33, 1, 67, 17))
    im.paste("#BA764B", (33, 17, 67, 38))
    im.paste("#BD9857", (25, 119, 75, 235))
    im.paste("#ACA597", (25, 235, 75, 255))
    return im


class DesignFlow(unittest.TestCase):
    def test_published_pixels_and_preview(self):
        self.assertEqual({b["code"] for b in BRIEFS}, set(EXPECTED))
        for item in BRIEFS:
            d = workflow.parse(json.dumps(item))
            preview, _ = workflow.inspect_design(d)
            self.assertEqual(preview.height, 320)
            self.assertEqual(hashlib.sha256(build(d).tobytes()).hexdigest(), EXPECTED[item["code"]])

    def test_all_options_and_chin(self):
        for key, values in CHOICES.items():
            for value in values:
                for beard in (False, True):
                    with self.subTest(key=key, value=value, beard=beard):
                        d = dict(DESIGN, beard=beard)
                        d[key] = value
                        stats = check_skin(build(d), d)
                        self.assertEqual(
                            stats["base_gaps"] + stats["partial_outer"] + stats["unused"], 0
                        )

    def test_no_identifier_or_unknown_schema(self):
        for change in (
            dict(name="hi"),
            dict(version="4"),
            dict(top=""),
            dict(beard=1),
            dict(finish="true"),
            dict(skin="red"),
        ):
            with self.assertRaises(ValueError):
                build(dict(DESIGN, **change))
        for bad in ("", "[]", "null", "{not valid}"):
            with self.assertRaises(ValueError):
                workflow.parse(bad)

    def test_analysis_is_independent_of_filename(self):
        a, b = figure(), figure()
        a.filename, b.filename = "first.png", "unrelated.png"
        with patch("src.inference.brief_read.analyze", return_value=INFO):
            d, log = read_design(a, None)
            self.assertEqual(read_design(b, None), (d, log))
            self.assertEqual((d["wear"], d["top"], d["legs"]), ("hood", "zip", "cargo"))
            self.assertEqual((d["outer"], d["inner"]), ("#233A84", "#FAE678"))
            b.paste("#5E2378", (15, 38, 85, 119))
            self.assertNotEqual(read_design(b, None)[0]["outer"], d["outer"])

    def test_hidden_lower_and_beard_evidence(self):
        im = figure()
        info = dict(INFO, framing="portrait", accessory="beard")
        d = to_design(im, info, {})
        self.assertFalse(d["beard"])
        cues = {"facial_hair": {"present": 0.28, "absent": 0.19}}
        yes = to_design(im, info, {"regions": {"eyes": {"cues": cues}}})
        self.assertTrue(yes["beard"])
        check_skin(build(d), d)

    def test_chin_hands_and_invalid_uv_are_rejected(self):
        for key, side, y, x in (
            ("head", "front", 7, 1),
            ("head", "front", 6, 3),
            ("hat", "front", 7, 6),
            ("right_arm", "left", 10, 1),
            ("left_sleeve", "back", 11, 0),
            ("right_arm", "bottom", 0, 1),
        ):
            arr = np.array(build(DESIGN))
            block(arr, PARTS, key, side)[y, x] = [237, 13, 212, 255]
            with self.assertRaises(ValueError):
                check_skin(Image.fromarray(arr), DESIGN)
        for x, y, alpha in ((0, 0, 255), (9, 10, 0), (41, 9, 128)):
            skin = build(DESIGN)
            skin.putpixel((x, y), (55, 55, 55, alpha))
            with self.assertRaises(ValueError):
                check_skin(skin, DESIGN)

    def test_scarf_edit_preserves_face_and_legs(self):
        a = np.array(build(DESIGN))
        b = np.array(build(dict(DESIGN, scarf="right")))
        self.assertFalse(np.array_equal(a, b))
        for name in ("head", "hat", "left_leg", "left_pants", "right_leg", "right_pants"):
            for face in PARTS[name].faces():
                np.testing.assert_array_equal(
                    block(a, PARTS, name, face), block(b, PARTS, name, face)
                )

    def test_finish_only_touches_relevant_faces(self):
        cases = [
            (dict(wear="specs", legs="jeans"), {"head": ["front"]}),
            (dict(legs="cargo"), {s + "_pants": ["front", s] for s in ("left", "right")}),
            (
                dict(legs="pleats", tights="#301920", footwear="loafers"),
                {s + "_pants": ["front", "left", "right", "back"] for s in ("left", "right")},
            ),
        ]
        for change, permitted in cases:
            d = dict(DESIGN, top="jacket", **change)
            delta = np.any(np.asarray(build(d)) != np.asarray(build(dict(d, finish=True))), axis=2)
            self.assertTrue(delta.any())
            for part, faces in permitted.items():
                for face in faces:
                    block(delta, PARTS, part, face)[:] = False
            self.assertFalse(delta.any())

    def test_sleeve_colour_does_not_bleed(self):
        for style in ("varsity", "puffer", "coat"):
            d = dict(DESIGN, top=style)
            a, b = (np.asarray(build(dict(d, sleeve=colour))) for colour in ("#de2332", "#5050dd"))
            self.assertTrue(np.any(a != b))
            for part in ("head", "hat", "body", "jacket", "right_leg", "left_leg"):
                # Varsity cuffs, snaps and hem trim share one contrast fabric.
                if part == "jacket" and style == "varsity":
                    continue
                for face in PARTS[part].faces():
                    np.testing.assert_array_equal(
                        block(a, PARTS, part, face), block(b, PARTS, part, face)
                    )

    def test_stale_preview_and_no_overwrite(self):
        def renders(src, out, *, four_views):
            self.assertTrue(four_views)
            out.mkdir()
            for name in workflow.VIEWS:
                Image.new("RGBA", (360, 480), "green").save(out / (name + ".png"))

        image = figure()
        _, state = workflow.inspect_design(DESIGN, image)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(workflow, "blender_job", renders),
        ):
            out = Path(folder) / "new"
            for d, s, ref in (
                (DESIGN, None, image),
                (dict(DESIGN, beard=True), state, image),
                (DESIGN, state, None),
                (DESIGN, dict(state, pixels="bad"), image),
            ):
                with self.assertRaises(ValueError):
                    workflow.export(out, d, s, ref)
                self.assertFalse(out.exists())
            workflow.export(out, DESIGN, state, image)
            with ZipFile(out / "result.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(z.read("skin.png"), (out / "skin.png").read_bytes())
                self.assertEqual(len([p for p in z.namelist() if p.startswith("views/")]), 4)
                self.assertEqual(json.loads(z.read("design.json")), DESIGN)
            with self.assertRaises(FileExistsError):
                workflow.export(out, DESIGN, state, image)

    def test_order_bias_cancels_and_finish_is_blind_to_art(self):
        def biased(prompt, a, b, art):
            return dict(A=3, B=0, mass=1)

        pair = ["left", "right"]
        self.assertEqual(ballot(biased, "art", pair)["finish"]["winner"], "tie")

        def prefer(prompt, a, b, art):
            return dict(
                A=int(a == ("left" if art else "right")),
                B=int(b == ("left" if art else "right")),
                mass=1,
            )

        row = ballot(prefer, "art", pair)
        self.assertEqual((row["fidelity"]["winner"], row["finish"]["winner"]), ("a", "b"))
