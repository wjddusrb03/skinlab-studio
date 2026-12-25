# Skin Lab Studio · 6.6

[한국어](README.md) · [English](README.en.md) · [简体中文](README.zh-CN.md)

Turn a full-body illustration into a **64×64 Minecraft Classic skin**. Skin Lab separates the subject from the scene, reads colors and clothing details, and paints a pixel texture. It then applies the texture to a 3D model and renders four views in Blender.

**[Compare all 24 examples](examples/README.md)** · **[Download 24 skin PNGs](examples/Skins24.zip)** · [Version comparison with Korean captions](examples/comparison-ko.png) · [Evaluation data](docs/metrics)

| ID | Illustration | Cutout | Blender front | Back | Files |
|:--|:--:|:--:|:--:|:--:|:--|
| **E02** | <img src="examples/E02/input.png" height="198" alt="E02 · Illustration"> | <img src="examples/E02/cutout.png" height="198" alt="E02 · Cutout"> | <img src="examples/E02/front.png" height="198" alt="E02 · Blender front"> | <img src="examples/E02/back.png" height="198" alt="E02 · Back"> | [PNG](examples/E02/skin.png) · [GLB](examples/E02/skin.glb)<br>[JSON](examples/E02/details.json) |
| **E06** | <img src="examples/E06/input.png" height="198" alt="E06 · Illustration"> | <img src="examples/E06/cutout.png" height="198" alt="E06 · Cutout"> | <img src="examples/E06/front.png" height="198" alt="E06 · Blender front"> | <img src="examples/E06/back.png" height="198" alt="E06 · Back"> | [PNG](examples/E06/skin.png) · [GLB](examples/E06/skin.glb)<br>[JSON](examples/E06/details.json) |
| **H01** | <img src="examples/H01/input.png" height="198" alt="H01 · Illustration"> | <img src="examples/H01/cutout.png" height="198" alt="H01 · Cutout"> | <img src="examples/H01/front.png" height="198" alt="H01 · Blender front"> | <img src="examples/H01/back.png" height="198" alt="H01 · Back"> | [PNG](examples/H01/skin.png) · [GLB](examples/H01/skin.glb)<br>[JSON](examples/H01/details.json) |
| **I04** | <img src="examples/I04/input.png" height="198" alt="I04 · Illustration"> | <img src="examples/I04/cutout.png" height="198" alt="I04 · Cutout"> | <img src="examples/I04/front.png" height="198" alt="I04 · Blender front"> | <img src="examples/I04/back.png" height="198" alt="I04 · Back"> | [PNG](examples/I04/skin.png) · [GLB](examples/I04/skin.glb)<br>[JSON](examples/I04/details.json) |

Look for the 24 and 27 on the two jerseys, the sweater stripes at the flower market and the bib on the café worker’s overalls. The examples retain the automatic output, including the unusual knee color on number 27.

## Explore without installing Python

- **Wear a skin** — Extract [Skins24.zip](examples/Skins24.zip) or open a PNG link above and choose **Download raw file**. Import the 64×64 PNG as a custom skin and select **Classic / wide arms**. The flat image contains the pieces that wrap around the body.
- **Inspect four angles** — Use **Code → Download ZIP**, extract the repository and open [examples/index.html](examples/index.html) locally. The offline gallery lets you change characters, inspect the sides and enlarge the texture. On GitHub use the [comparison table](examples/README.md).
- **Inspect a model** — Import the GLB with Blender’s glTF 2.0 importer and switch to Material Preview. Compare the [left](examples/I04/left.png) and [right](examples/I04/right.png) views of I04 to check the knee pad.

## First run

These instructions use Windows x64, PowerShell, Python 3.12 and [uv](https://docs.astral.sh/uv/). Start with **one nearly front-facing person, visible from head to shoes, at least 320 pixels tall**. The CLI accepts still PNG, JPEG and WebP images up to 64 MiB and 32 million pixels each.

### 1. Try a cutout on the CPU

```powershell
git clone https://github.com/wjddusrb03/skinlab-studio.git
cd skinlab-studio
uv sync --locked --python 3.12
.\.venv\Scripts\python.exe -m scripts.setup_studio
.\.venv\Scripts\python.exe -m scripts.cutout65 examples/H01/input.png generated/cafe --mode full --only
```

Open `generated/cafe/cutout.png` and inspect the hair, fingertips and ground around the feet. The cutout uses CPU inference. Blender and the large language model are optional for this step. The default environment includes the full PyTorch stack, so the package download is large. The model setup command downloads about 310 MB of segmentation and pose weights.

### 2. Generate the skin and Blender previews

Full generation uses an NVIDIA GPU with CUDA and BF16 support plus [Blender](https://www.blender.org/download/). Testing used a 16 GB RTX 5070 Ti and Blender 4.5.13. Minimum hardware requirements have yet to be measured. Set the executable path to your installation in each new PowerShell session.

```powershell
$env:SKIN_BLENDER = 'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe'
.\.venv\Scripts\python.exe -m scripts.setup_studio --full
.\.venv\Scripts\python.exe -m scripts.setup_studio --full --check
.\.venv\Scripts\python.exe -m scripts.cutout65 examples/E02/input.png generated/basketball --mode full
```

`--full` adds about 9.2 GB of CLIP and Qwen weights. Reserve extra disk space for packages, caches and a project copy of CLIP. `--check` validates model hashes, ONNX Runtime, GPU support and the Blender path without downloading files. The 6.6 pipeline runs locally after setup. No paid API key is required.

### 3. Use the Korean web interface

Run `.\run_web_ui.bat` in the same terminal and open [localhost](http://127.0.0.1:7860). Select **6.6 · 정밀 누끼와 의상**, upload an illustration and keep **6.6 자동 복원** selected. Click **누끼만 확인** to preview the cutout, then **배경 제거부터 스킨 생성까지** to generate and download the full ZIP. Files remain under `generated/web_ui_session/`. The older SDXL and Gepo tabs require separate weights.

## Batch processing and files

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.cutout65 examples/I04/input.png generated/soccer --mode full
& $py -m scripts.cutout65 illustrations generated/batch --mode full
& $py -m scripts.cutout65 art.zip generated/mattes --mode full --only
& $py -m scripts.cutout65 examples/E02/input.png generated/baseline --mode clean
```

Replace `illustrations` and `art.zip` with your own input folder and archive. Choose a **new output path outside the input folder**. The CLI defaults to the older 6.5 `auto` mode. Pass `--mode full` for 6.6. Use `detail` to reproduce the early 6.6 approach or `clean` for the 6.5 baseline.

| Output | What it contains |
| --- | --- |
| `cutout.png` | The original colors with a new alpha channel. If confidence is low, the original image may be retained. |
| `skin.png` | The game texture, 64×64 RGBA with four-pixel-wide arms. |
| `skin.glb` and `views/*.png` | A textured model and four 360×480 previews. |
| `review.json` and `result.zip` | Cutout warnings, `detail66` clothing features, number evidence in `ocr66` and `chest66`, UV checks, and the result bundle. |
| `progress.jsonl` and `report.json` | Batch progress, duplicate detection and errors. Successful images go into `skins.zip` or `cutouts.zip`. |

**Privacy** — Transparent pixels retain the original RGB values. Inspect the background, filenames and review records before sharing a cutout or result ZIP.

## How it works

1. [Segmentation](src/inference/matte66.py) uses alpha and pose estimates to remove floor between the legs and reflections under shoes. Small images may trigger a second attempt.
2. [Garment analysis](src/inference/garment66.py) measures stripes, straps, shorts and pads relative to the shoulders and hips. When a large print is visible but a number is missing, a [second read](src/inference/chest66.py) checks for matching digits in two crops.
3. [Texture generation](scripts/detail66.py) and [export](scripts/cutout65.py) check the Classic layout for missing base pixels and invalid transparency. The back is inferred from visible features. The renderer leaves an unseen back number blank.

## Evidence and limits

The evaluation used 29 newly generated original characters. The gallery shows the 24 drawn in scenes. Five more had reference masks for compositing tests. File hashes, pixel hashes and thumbnails were compared with 1,362 previous inputs. Resizing a character did not increase the sample count.

| Test | Earlier result | After the change |
| --- | --- | --- |
| [Subject preservation and major residue](docs/metrics/totals.json) | 6/12 passed in 6.5 | 10/12 in early 6.6 |
| [Clothing and overall preference](docs/metrics/results.json) | 1 win for 6.5 | 7 wins for early 6.6, 4 ties |
| [Median foreground IoU at 192 px](docs/metrics/summary.json) | 20.4%, 1/5 passed | 83.6%, 3/5 passed |
| [Overall bibs](docs/metrics/bib.json) | 1/2 | 2/2, no false positives in two controls |
| [Final jersey test](docs/metrics/digits.json) | 1/3 in early 6.6 | 3/3, no false positive on the blank control |

Three AI reviewers judged the illustration and anonymized four-view renders. A win required two votes. **The 7–4–1 win/tie/loss record belongs to early 6.6.** Foreground IoU divides the intersection of predicted and reference masks by their union. The pass threshold was 80%. At 256, 320 and 640 pixels, all five passed at each size. The [first number test](docs/metrics/numbers.json) scored 0/3. After changes prompted by those misses, fresh examples yielded 16, 4 and 27. Some final gallery runs reused saved automatic descriptions.

See [lost blue hair](examples/E07) and [a yellow shirt mistaken for skin](examples/I02). Thin vertical lines, small text, props and overlapping figures remain difficult. These are small tests. Wearing the skins in the game client has yet to be verified.

## Troubleshooting and development

- If `--full --check` fails, check the model files and `SKIN_BLENDER`. For GPU memory errors, close other GPU workloads and retry a single image.
- If the destination exists, choose a fresh directory. To use another port, set `$env:SKIN_PORT = '7861'` before launching the UI.
- The first command below checks the PNGs, embedded GLB textures, 96 renders, ZIP, metrics and documentation links without loading models. The second runs the unit suite.

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_examples
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

[Contributing](CONTRIBUTING.md) · [MIT code license](LICENSE) · [Attribution and model notices](NOTICE)

[IS-Net](https://huggingface.co/skytnt/anime-seg) · [DWPose](https://huggingface.co/yzd-v/DWPose) · [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) · [Qwen2.5-VL-3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)

The example illustrations were generated for the evaluation. Model weights and training data are distributed separately. Review the terms for your artwork and models before sharing outputs. This is an independent project, unaffiliated with Mojang or Microsoft.
