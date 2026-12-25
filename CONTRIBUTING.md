# Contributing to Skin Lab Studio

[한국어](README.md) · [English](README.en.md) · [简体中文](README.zh-CN.md)

## 한국어

- 문제를 보고할 때 실행 모드, 운영체제, GPU, Blender 버전, 입력 크기, 재현 명령과 예상 결과를 적어 주세요. 공개 권한이 있는 예시만 첨부하고 경로와 원화 배경을 확인하세요.
- 변경 전후의 스킨 PNG와 같은 카메라의 네 방향 렌더를 비교해 주세요. 누끼 수정이라면 손과 머리카락 보존 여부, 배경 잔여물, 정답이 있을 경우 전경 IoU를 기록하세요.
- 갤러리 24개는 회귀 시험에 쓸 수 있습니다. 새로운 성능을 주장할 때는 규칙과 판정 방법을 먼저 정하고 개발 중 보지 않은 원화와 무늬가 없는 대조군을 준비하세요. 동일 인물의 변형은 한 그룹입니다.

## English

- In a bug report, include the mode, OS, GPU, Blender version, input dimensions, command and expected result. Share only material you may publish. Inspect file paths and background pixels.
- Compare the before and after textures and the same four camera views. For cutout changes, report hair and hand preservation, background residue and foreground IoU when a reference mask is available.
- Use the 24 examples for regression testing. For claims about generalization, fix the rules and criteria first, then evaluate unseen illustrations and negative controls. Group all variants of a character together.

## 简体中文

- 报告问题时请附上运行模式、操作系统、显卡、Blender 版本、图片尺寸、复现命令和预期结果。仅分享有权公开的素材，并检查路径及背景像素。
- 请对比修改前后的皮肤贴图与相同机位的四视角渲染。改进抠图时，请记录手部、头发和背景残留情况。如果有参考蒙版，请报告前景 IoU。
- 图库中的 24 个示例可用于回归测试。评估泛化能力时，请先固定规则和评判标准，再用开发阶段未见过的原画与阴性对照进行测试。同一人物的所有变体归为一组。

## Tests · 테스트 · 测试

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_examples
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

| Path | 한국어 | English | 简体中文 |
| --- | --- | --- | --- |
| [scripts](scripts) | 웹·CLI와 모델 준비 | UI, CLI and model setup | 界面、命令行和模型准备 |
| [src/inference](src/inference) | 분리·판독·채색 | Segmentation, analysis and painting | 分割、识别和绘制 |
| [src/data](src/data) | UV와 3D 내보내기 | UV layout and 3D export | UV 布局和三维导出 |
| [tests](tests) | 단위 시험 | Unit tests | 单元测试 |
| [docs/metrics](docs/metrics) | 단계별 측정값 | Stage-specific results | 各阶段测试数据 |

Keep model weights, local settings, session logs and private images outside Git. The historical training scripts require their own datasets and checkpoints.
