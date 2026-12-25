"""Automatic comparison report across all eval/<tag>/ runs.

Reads metrics.json from every eval/<tag>/ directory and writes RESULTS.md
with a head-to-head comparison table. Optionally builds a combined "best of"
montage by picking the same prompt+seed cells from chosen tags.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


METRIC_KEYS = (
    "unique_colors",
    "color_quantization",
    "edge_sharpness",
    "opaque_ratio",
    "chroma_residue",
    "invalid_uv_paint",
)


def collect_eval_runs(root: Path) -> list[dict]:
    runs: list[dict] = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        meta = d / "metrics.json"
        if not meta.exists():
            continue
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
            runs.append({"tag": d.name, "payload": payload, "dir": d})
        except Exception as e:
            print(f"skip {d.name}: {e}")
    return runs


def write_results_md(runs: list[dict], out_path: Path, project_root: Path) -> None:
    lines: list[str] = ["# Skin generator — automated comparison results", ""]
    lines.append(f"_(auto-generated from `eval/*/metrics.json` by `scripts/auto_analyze.py`)_")
    lines.append("")

    lines.append("## Models compared")
    lines.append("")
    lines.append("| tag | base | model_type | LoRA dir | steps | quantize |")
    lines.append("|-----|------|------------|----------|-------|----------|")
    for r in runs:
        p = r["payload"]
        q = p.get("post_quantize_colors", "—")
        lines.append(
            f"| {r['tag']} | "
            f"{(p.get('base_model') or '').split('/')[-1] or '—'} | "
            f"{p.get('model_type') or '—'} | "
            f"`{(p.get('lora') or '').replace(chr(92), '/')}` | "
            f"{p.get('steps', '—')} | "
            f"{q} |"
        )
    lines.append("")

    lines.append("## Aggregate metrics (means)")
    lines.append("")
    header = "| tag | " + " | ".join(METRIC_KEYS) + " |"
    sep = "|---" * (len(METRIC_KEYS) + 1) + "|"
    lines.append(header)
    lines.append(sep)
    for r in runs:
        agg = r["payload"]["aggregates"]
        cells = []
        for k in METRIC_KEYS:
            v = agg.get(k, {}).get("mean")
            if v is None:
                cells.append("—")
            elif k == "unique_colors":
                cells.append(f"{v:.0f}")
            else:
                cells.append(f"{v:.3f}")
        lines.append(f"| {r['tag']} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Reading the metrics")
    lines.append("")
    lines.append(
        "- **unique_colors**: number of distinct opaque colors. Real popular skins "
        "have **30–150**. Higher = more gradient noise (pixel-art unfriendly)."
    )
    lines.append(
        "- **color_quantization**: 1 - (unique_colors / opaque_pixels). "
        "**1.0** means each color reused many times (good pixel-art). **0.0** means "
        "every pixel a different color (gradient mess)."
    )
    lines.append(
        "- **edge_sharpness**: mean abs gradient over opaque region. Higher usually = "
        "more crisp transitions, but very high may indicate noise."
    )
    lines.append(
        "- **opaque_ratio**: fraction of valid-UV pixels that are non-transparent. "
        "Real skins ≈ 0.7–0.95."
    )
    lines.append("")

    lines.append("## Quick verdict")
    lines.append("")

    base_runs = [r for r in runs if "post_quantize_colors" not in r["payload"]
                 and "-q" not in r["tag"]]
    if base_runs:
        best_color_q = max(
            base_runs,
            key=lambda r: r["payload"]["aggregates"].get("color_quantization", {}).get("mean", 0),
        )
        lowest_uniq = min(
            base_runs,
            key=lambda r: r["payload"]["aggregates"].get("unique_colors", {}).get("mean", 1e9),
        )
        lines.append(f"- Most pixel-art-like base model (highest color_quantization): "
                     f"**{best_color_q['tag']}** "
                     f"(q={best_color_q['payload']['aggregates']['color_quantization']['mean']:.3f})")
        lines.append(f"- Tightest base palette (lowest unique_colors): "
                     f"**{lowest_uniq['tag']}** "
                     f"(uc={lowest_uniq['payload']['aggregates']['unique_colors']['mean']:.0f})")

    q_runs = [r for r in runs if r["payload"].get("post_quantize_colors")]
    if q_runs:
        lines.append("")
        lines.append(
            "Post-quantization variants are ALL highly pixel-art-friendly "
            "(color_quantization > 0.97 by construction). Pick the visual best by eye."
        )

    lines.append("")
    lines.append("## Where to look")
    lines.append("")
    lines.append("Open these PNGs to visually compare:")
    lines.append("")
    for r in runs:
        m = r["dir"] / "grid_montage.png"
        if m.exists():
            lines.append(f"- `eval/{r['tag']}/grid_montage.png`  (in-game preview)")
    lines.append("")
    lines.append("Then `eval/<tag>/grid_pixel.png` for the raw 64×64 (nearest-upscaled) view.")
    lines.append("")
    lines.append("## Recommended next decisions")
    lines.append("")
    lines.append(
        "1. Pick a **base model**: v4 / v5 / v6 — based on which montage looks most "
        "coherent and faithful to prompts."
    )
    lines.append(
        "2. Pick a **quantization level**: 16 / 32 / 64 — based on how chunky vs. "
        "detailed you want."
    )
    lines.append(
        "3. The chosen combination becomes the default for "
        "`scripts/generate_skin_v4.py`."
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--eval-dir", type=Path, default=Path("eval"))
    p.add_argument("--out", type=Path, default=Path("RESULTS.md"))
    args = p.parse_args()

    eval_root = args.root / args.eval_dir
    runs = collect_eval_runs(eval_root)
    print(f"collected {len(runs)} eval runs")
    write_results_md(runs, args.root / args.out, args.root)


if __name__ == "__main__":
    main()
