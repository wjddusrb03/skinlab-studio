# Skin Lab Studio · 6.6

[한국어](README.md) · [English](README.en.md) · [简体中文](README.zh-CN.md)

只需一张全身插画，即可制作 **64×64 的 Minecraft Classic 经典模型皮肤**。程序先分离人物与背景，再识别发色、衣服配色、袖口和球衣号码等细节，绘制像素贴图。最后将贴图应用到三维模型上，用 Blender 渲染正面、左侧、背面和右侧。

**[对比全部 24 个示例](examples/README.md)** · **[下载 24 张游戏皮肤 PNG](examples/Skins24.zip)** · [版本对比图，韩文标注](examples/comparison-ko.png) · [测试数据](docs/metrics)

| ID | 原画 | 自动抠图 | Blender 正面 | 背面 | 结果文件 |
|:--|:--:|:--:|:--:|:--:|:--|
| **E02** | <img src="examples/E02/input.png" height="198" alt="E02 · 原画"> | <img src="examples/E02/cutout.png" height="198" alt="E02 · 自动抠图"> | <img src="examples/E02/front.png" height="198" alt="E02 · Blender 正面"> | <img src="examples/E02/back.png" height="198" alt="E02 · 背面"> | [PNG](examples/E02/skin.png) · [GLB](examples/E02/skin.glb)<br>[JSON](examples/E02/details.json) |
| **E06** | <img src="examples/E06/input.png" height="198" alt="E06 · 原画"> | <img src="examples/E06/cutout.png" height="198" alt="E06 · 自动抠图"> | <img src="examples/E06/front.png" height="198" alt="E06 · Blender 正面"> | <img src="examples/E06/back.png" height="198" alt="E06 · 背面"> | [PNG](examples/E06/skin.png) · [GLB](examples/E06/skin.glb)<br>[JSON](examples/E06/details.json) |
| **H01** | <img src="examples/H01/input.png" height="198" alt="H01 · 原画"> | <img src="examples/H01/cutout.png" height="198" alt="H01 · 自动抠图"> | <img src="examples/H01/front.png" height="198" alt="H01 · Blender 正面"> | <img src="examples/H01/back.png" height="198" alt="H01 · 背面"> | [PNG](examples/H01/skin.png) · [GLB](examples/H01/skin.glb)<br>[JSON](examples/H01/details.json) |
| **I04** | <img src="examples/I04/input.png" height="198" alt="I04 · 原画"> | <img src="examples/I04/cutout.png" height="198" alt="I04 · 自动抠图"> | <img src="examples/I04/front.png" height="198" alt="I04 · Blender 正面"> | <img src="examples/I04/back.png" height="198" alt="I04 · 背面"> | [PNG](examples/I04/skin.png) · [GLB](examples/I04/skin.glb)<br>[JSON](examples/I04/details.json) |

可以对照篮球服上的 24 号、足球服上的 27 号、花市人物的横条纹毛衣，以及咖啡店人物的背带和胸前布片。图中保留了自动生成的原始结果，包括 27 号人物膝盖处不太自然的颜色。

## 无需安装即可查看

- **在游戏中使用** — 解压 [Skins24.zip](examples/Skins24.zip)，或打开表中的 PNG 链接并选择 **Download raw file**。导入自定义皮肤时，请选择 **Classic 经典模型（宽手臂）**。平面 PNG 中分散的色块会分别贴到模型各部位。
- **查看四个角度** — 选择 **Code → Download ZIP**，解压整个仓库后，在本地浏览器中打开 [examples/index.html](examples/index.html)。可以离线切换角色、查看侧面和放大贴图。在 GitHub 上可直接浏览[对比表](examples/README.md)。
- **检查三维模型** — 在 Blender 中通过 glTF 2.0 导入 GLB，切换到材质预览。对比 I04 的[左侧](examples/I04/left.png)与[右侧](examples/I04/right.png)，即可检查护膝的位置。

## 首次运行

以下命令适用于 Windows x64、PowerShell、Python 3.12 和 [uv](https://docs.astral.sh/uv/)。建议使用**接近正面、从头到鞋都清晰可见的单人全身图，图片高度至少为 320 像素**。命令行支持 PNG、JPEG、WebP 静态图片，单张上限为 64 MiB 和 3200 万像素。

### 1. 先在 CPU 上测试抠图

```powershell
git clone https://github.com/wjddusrb03/skinlab-studio.git
cd skinlab-studio
uv sync --locked --python 3.12
.\.venv\Scripts\python.exe -m scripts.setup_studio
.\.venv\Scripts\python.exe -m scripts.cutout65 examples/H01/input.png generated/cafe --mode full --only
```

打开 `generated/cafe/cutout.png`，查看头发、指尖和脚下的地面。抠图使用 CPU，无需 Blender 或大型语言模型。默认环境也会安装完整流程所需的 PyTorch，因此依赖包下载量较大。模型准备命令会下载约 310 MB 的分割和姿态识别权重。

### 2. 生成皮肤和 Blender 预览

完整流程需要支持 CUDA 和 BF16 的 NVIDIA 显卡以及 [Blender](https://www.blender.org/download/)。测试环境使用 RTX 5070 Ti 16 GB 和 Blender 4.5.13，尚未测定最低硬件要求。请将下方路径改为本机的可执行文件路径。每次打开新的 PowerShell 窗口时需要重新设置环境变量。

```powershell
$env:SKIN_BLENDER = 'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe'
.\.venv\Scripts\python.exe -m scripts.setup_studio --full
.\.venv\Scripts\python.exe -m scripts.setup_studio --full --check
.\.venv\Scripts\python.exe -m scripts.cutout65 examples/E02/input.png generated/basketball --mode full
```

`--full` 还会下载约 9.2 GB 的 CLIP 和 Qwen 权重。请为依赖包、缓存和项目中的 CLIP 副本预留额外空间。`--check` 会离线检查模型哈希值、ONNX Runtime、显卡支持情况及 Blender 路径。准备完成后，6.6 在本机推理，无需付费 API 密钥。

### 3. 使用韩文网页界面

在同一个终端运行 `.\run_web_ui.bat`，打开[本地网页](http://127.0.0.1:7860)。进入 **6.6 · 정밀 누끼와 의상** 标签，上传插画，保留默认选项 **6.6 자동 복원**。先点击 **누끼만 확인** 查看抠图，再点击 **배경 제거부터 스킨 생성까지** 生成皮肤并下载完整 ZIP。文件保存在 `generated/web_ui_session/`。旧版 SDXL 和 Gepo 实验标签需要另外准备权重。

## 批量转换和输出文件

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.cutout65 examples/I04/input.png generated/soccer --mode full
& $py -m scripts.cutout65 illustrations generated/batch --mode full
& $py -m scripts.cutout65 art.zip generated/mattes --mode full --only
& $py -m scripts.cutout65 examples/E02/input.png generated/baseline --mode clean
```

请把 `illustrations` 和 `art.zip` 换成自己的文件夹或压缩包，输出路径必须是**输入目录之外尚不存在的新目录**。命令行默认使用 6.5 的 `auto` 模式。使用 6.6 时请明确指定 `--mode full`。`detail` 对应 6.6 初版，`clean` 对应 6.5 对照版本。

| 文件 | 用途 |
| --- | --- |
| `cutout.png` | 保留原始颜色，只调整透明度。分割置信度不足时可能保留原图。 |
| `skin.png` | 64×64 RGBA 游戏贴图，手臂宽 4 像素。 |
| `skin.glb` 和 `views/*.png` | 内嵌贴图的模型及四张 360×480 预览图。 |
| `review.json` 和 `result.zip` | 分割警告、`detail66` 服装特征、`ocr66` 和 `chest66` 号码识别依据、UV 检查及完整结果包。 |
| `progress.jsonl` 和 `report.json` | 批量处理进度、重复输入和错误记录。成功的图片会打包为 `skins.zip` 或 `cutouts.zip`。 |

**隐私提示** — 完全透明的像素仍保留原始 RGB 值。分享抠图或结果 ZIP 前，请检查原图背景、文件名及识别记录。

## 工作原理

1. [背景分割](src/inference/matte66.py)结合透明度和关节位置，清理腿间残留的地面和鞋底反光。小图可能会触发重试。
2. [服装分析](src/inference/garment66.py)参考肩部和髋部的位置识别横条纹、背带、短裤和护具。若检测到较大的印花却没有读出号码，[二次识别](src/inference/chest66.py)会检查上半身和胸前两个裁剪区域的数字是否一致。
3. [贴图绘制](scripts/detail66.py)和[导出](scripts/cutout65.py)会检查基础图层是否缺少像素以及透明度是否异常。背面根据可见特征推断，不会擅自补上看不见的背号。

## 测试结果与局限

测试使用了 29 个新生成的原创人物。其中 24 个带有完整背景，已收入图库，另外 5 个有参考蒙版，用于合成测试。通过文件哈希、像素哈希和缩略图与之前的 1362 个输入进行比对。同一人物的多个分辨率只计为一个人物。

| 测试 | 改进前 | 改进后 |
| --- | --- | --- |
| [主体保留和大块背景残留](docs/metrics/totals.json) | 6.5 通过 6/12 | 6.6 初版通过 10/12 |
| [服装和整体偏好](docs/metrics/results.json) | 6.5 胜 1 次 | 6.6 初版胜 7 次，平 4 次 |
| [192 像素前景 IoU 中位数](docs/metrics/summary.json) | 20.4%，通过 1/5 | 83.6%，通过 3/5 |
| [背带裤胸前布片](docs/metrics/bib.json) | 1/2 | 2/2，两个对照均无误报 |
| [最后一轮球衣号码](docs/metrics/digits.json) | 初版 1/3 | 最终版 3/3，无号码对照无误报 |

三名 AI 评审根据原画和匿名四视角渲染图独立判断，至少两票才算胜出。**7 胜 4 平 1 负是 6.6 初版的成绩**。前景 IoU 为预测蒙版与参考蒙版的交集面积除以并集面积，达到 80% 计为通过。256、320、640 像素三个高度下均为 5 人全部通过。[首轮号码测试](docs/metrics/numbers.json)为 0/3。根据失败案例改进后，在新图上识别出了 16、4 和 27。部分最终示例复用了已保存的自动描述。

还可以查看[蓝色头发丢失](examples/E07)和[黄色上衣被误判为肤色](examples/I02)的案例。细竖条纹、小字、手持物和相互遮挡的人物仍是难点。测试样本较少，尚未在游戏客户端内验证穿戴效果。

## 故障排查和开发

- 如果 `--full --check` 失败，请检查模型文件和 `SKIN_BLENDER`。显存不足时，关闭其他占用显卡的任务，再用单张图片重试。
- 输出目录已存在时，请换用新名称。默认端口被占用时，可在启动前运行 `$env:SKIN_PORT = '7861'`。
- 第一条命令无需模型即可检查 PNG、GLB 内嵌贴图、96 张渲染图、压缩包、统计结果和文档链接。第二条运行单元测试。

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_examples
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

[贡献指南](CONTRIBUTING.md) · [MIT 代码许可证](LICENSE) · [来源与模型说明](NOTICE)

[IS-Net](https://huggingface.co/skytnt/anime-seg) · [DWPose](https://huggingface.co/yzd-v/DWPose) · [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) · [Qwen2.5-VL-3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)

示例原画为测试生成的原创插画。仓库不包含模型权重或训练数据。分享前请确认原画和模型的使用条件。本项目由社区独立开发，与 Mojang 或 Microsoft 无隶属关系。
