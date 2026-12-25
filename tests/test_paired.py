"""Lightweight checks for paired data, LoRA and the last-stage edit contract."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.paired_data import prepare, prompt
from src.data.front import composite
from src.data.skin_format import uv_masks
from src.inference.reference import parse, verify_clothing
from src.inference.reference_flow import make_finishes
from src.inference.front_detail import METHODS
from src.inference.retouch import validate_skin


def skin(arm="classic"):
    a = np.zeros((64, 64, 4), np.uint8)
    a[uv_masks(arm)[1]] = [120, 80, 40, 255]
    return Image.fromarray(a)


class PairTest(unittest.TestCase):
    def test_missing_top_and_feet(self):
        image = Image.new("RGB", (100, 300), "white")
        image.paste("green", (20, 10, 80, 290))
        original = parse(
            '{"framing":"upper","top":"yellow","bottom":"brown pants","inner":"yellow"}'
        )
        feet = parse('{"shoes":"tan boots"}')
        coat = parse('{"top":"green cardigan","inner":"yellow shirt"}')
        with patch("src.inference.reference.query", side_effect=[feet, coat]):
            result = verify_clothing(None, None, image, original)
        self.assertEqual(result["framing"], "full")
        self.assertEqual(result["top"], "green cardigan")
        self.assertEqual(original["framing"], "upper")
        with patch("src.inference.reference.query", side_effect=ValueError):
            self.assertEqual(verify_clothing(None, None, image, original), original)

    def test_caption(self):
        data = {
            "swatches": dict(
                hair_zone="#452c23",
                torso="#43824a",
                sleeves="#edece7",
                lower="#243050",
                footwear="#c6a07d",
            ),
            "hints": ["jacket", "boots", "glasses"],
        }
        self.assertEqual(
            prompt(data),
            "mcskin_v1, dark brown hair, green jacket, white sleeves, navy pants, tan boots, glasses",
        )

    def test_pair_selection(self):
        import hashlib
        from scripts.curate_parts import annotate

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            images = np.stack([np.array(skin())] * 4)
            images[:, 10, 9, 0] = range(4)
            images.tofile(d / "atlases.rgba")
            fronts = composite(images)
            np.savez(d / "parts.npz", front=fronts)
            src = []
            parts = []
            for i, split in enumerate(["train", "valid", "train", "test"]):
                src.append(
                    dict(
                        sha256=str(i),
                        license="mit",
                        digest=hashlib.sha256(images[i].tobytes()).hexdigest(),
                    )
                )
                parts.append(
                    dict(
                        sha256=str(i),
                        group=i,
                        source_index=i,
                        split=split,
                        hints=[],
                        swatches=annotate(fronts[i], "")[0],
                    )
                )
            for name, rows in (("parts", parts), ("records", src), ("old", [src[0]])):
                (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            prepare(d, d / "old.jsonl", d / "new", 1, 1, 27)
            rows = [json.loads(r) for r in (d / "new/pairs.jsonl").read_text().splitlines()]
            self.assertEqual([r["sha256"] for r in rows], ["2", "1"])
            self.assertTrue((d / "new/reference/train_0000.png").is_file())
            self.assertTrue((d / "new/skin/valid_0000.png").is_file())

    def test_same_parent_for_both_finishes(self):
        chosen = skin("slim")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("src.inference.reference_flow.blender_job") as job,
            patch("src.inference.reference_flow.refine", return_value=chosen) as run,
        ):
            root = Path(tmp) / "final"
            self.assertEqual(make_finishes(chosen, "slim", root, 13), list(METHODS))
            for method, call in zip(METHODS, run.call_args_list, strict=True):
                self.assertIs(call.args[0], chosen)
                self.assertEqual(call.args[1], "slim")
                self.assertEqual(call.kwargs, dict(method=method, seed=13))
                with Image.open(root / f"{method}.png") as im:
                    validate_skin(im, "slim")
            job.assert_called_once_with(root / "models", root / "renders", batch=True, blend=True)


@unittest.skipUnless(find_spec("torch") and find_spec("safetensors"), "optional ML dependencies")
class AdapterTest(unittest.TestCase):
    def test_merge(self):
        import copy
        import torch
        from torch import nn
        from src.models.paired_lora import attach, merge_adapter, save_adapter

        base = nn.Module()
        base.block = nn.Module()
        base.block.attn2 = nn.Module()
        base.block.attn2.to_k = nn.Linear(5, 4)
        base.block.attn1 = nn.Linear(5, 4)
        original = copy.deepcopy(base)
        trainable = copy.deepcopy(base)
        layers = attach(trainable.requires_grad_(False), rank=2)
        self.assertEqual(list(layers), ["block.attn2.to_k"])
        x = torch.randn(3, 5)
        torch.testing.assert_close(trainable.block.attn2.to_k(x), base.block.attn2.to_k(x))
        with torch.no_grad():
            layers["block.attn2.to_k"].up.weight.fill_(0.25)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "demo.safetensors"
            save_adapter(layers, file, "source")
            with self.assertRaises(ValueError):
                merge_adapter(base, file, "other")
            torch.testing.assert_close(base.block.attn2.to_k(x), original.block.attn2.to_k(x))
            merge_adapter(base, file, "source")
            torch.testing.assert_close(trainable.block.attn2.to_k(x), base.block.attn2.to_k(x))
            torch.testing.assert_close(original.block.attn1(x), base.block.attn1(x))
            with self.assertRaises(ValueError):
                merge_adapter(base, file, "source")
