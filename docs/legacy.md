# Previous experiments · 이전 실험 · 旧版实验

[한국어](../README.md) · [English](../README.en.md) · [简体中文](../README.zh-CN.md)

**한국어** — 웹 화면에는 이전 실험 탭도 있습니다. 6.6 원화 변환에 아래 모델은 필요하지 않습니다. SDXL, 정면 보정, 의상 교체와 Paired LoRA의 학습 결과는 이 저장소에서 배포하지 않습니다. 모델이 없는 탭에서는 가중치 오류가 표시될 수 있습니다. 아래는 이전 실험을 복원할 때 사용하는 경로입니다.

**English** — Earlier experiments remain in the web UI. The 6.6 illustration workflow works independently of these weights. The trained adapters for SDXL, front detail, wardrobe changes and paired LoRA are excluded. An older tab may report missing weights. These are the paths for users with their own compatible checkpoints.

**简体中文** — 网页仍保留旧版实验标签。6.6 原画转换无需下列权重。仓库未提供 SDXL、正面细节、换装以及配对 LoRA 的训练结果。旧版标签可能提示缺少权重。已有相应模型时可参考以下路径。

| Component | Local path | Code |
| --- | --- | --- |
| SDXL LoRA | `checkpoints/sdxl_lora_pa_v2/final` or `SKIN_LORA_DIR` | [UI](../scripts/web_ui.py) |
| Gepo | `checkpoints/gepo` | [Setup](../scripts/prepare_gepo.py) |
| Front detail | `checkpoints/front_detail` | [Training](../scripts/train_front_detail.py) |
| Paired LoRA | `checkpoints/paired_v27/paired.safetensors` and pa_v4 | [Training](../scripts/train_paired.py) |
| Wardrobe | `checkpoints/cloth_v31/cloth.safetensors` for the cloth advisor | [Training](../scripts/train_cloth.py) |

### Gepo

[Gepo source](https://github.com/lopleec/Gepo-MCSkin-Pixel-EDM) · [Gepo weights](https://huggingface.co/Lopleec/Gepo-MCSkin-Pixel-EDM/tree/50bb1f8abeac6828cc6317ee1f0865a3ba62615d) · [CLIP](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) · [NOTICE](../NOTICE)

`scripts.setup_studio --full` → `checkpoints/reviewer`. Choose a new output folder for `prepare_gepo`. Supply your own path to the Gepo UNet.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_gepo --unet "path/to/diffusion_pytorch_model.safetensors" --clip checkpoints/reviewer/clip.safetensors --tokenizer checkpoints/reviewer --out checkpoints/gepo
```
