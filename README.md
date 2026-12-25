# Skin Lab Studio · 6.6

[한국어](README.md) · [English](README.en.md) · [简体中文](README.zh-CN.md)

전신 일러스트 한 장으로 **마인크래프트 Classic 64×64 스킨**을 만듭니다. 배경을 지우고 머리와 옷의 색, 소매, 가슴 번호 등을 읽어 픽셀로 그립니다. 같은 스킨을 3D 모델에 입혀 Blender로 앞·왼쪽·뒤·오른쪽을 렌더링합니다.

**[24개 전체 비교](examples/README.md)** · **[게임용 PNG 24개 묶음](examples/Skins24.zip)** · [버전별 비교 사진](examples/comparison-ko.png) · [실험 수치](docs/metrics)

| ID | 원화 | 자동 누끼 | Blender 정면 | 뒷면 | 결과 파일 |
|:--|:--:|:--:|:--:|:--:|:--|
| **E02** | <img src="examples/E02/input.png" height="198" alt="E02 · 원화"> | <img src="examples/E02/cutout.png" height="198" alt="E02 · 자동 누끼"> | <img src="examples/E02/front.png" height="198" alt="E02 · Blender 정면"> | <img src="examples/E02/back.png" height="198" alt="E02 · 뒷면"> | [PNG](examples/E02/skin.png) · [GLB](examples/E02/skin.glb)<br>[JSON](examples/E02/details.json) |
| **E06** | <img src="examples/E06/input.png" height="198" alt="E06 · 원화"> | <img src="examples/E06/cutout.png" height="198" alt="E06 · 자동 누끼"> | <img src="examples/E06/front.png" height="198" alt="E06 · Blender 정면"> | <img src="examples/E06/back.png" height="198" alt="E06 · 뒷면"> | [PNG](examples/E06/skin.png) · [GLB](examples/E06/skin.glb)<br>[JSON](examples/E06/details.json) |
| **H01** | <img src="examples/H01/input.png" height="198" alt="H01 · 원화"> | <img src="examples/H01/cutout.png" height="198" alt="H01 · 자동 누끼"> | <img src="examples/H01/front.png" height="198" alt="H01 · Blender 정면"> | <img src="examples/H01/back.png" height="198" alt="H01 · 뒷면"> | [PNG](examples/H01/skin.png) · [GLB](examples/H01/skin.glb)<br>[JSON](examples/H01/details.json) |
| **I04** | <img src="examples/I04/input.png" height="198" alt="I04 · 원화"> | <img src="examples/I04/cutout.png" height="198" alt="I04 · 자동 누끼"> | <img src="examples/I04/front.png" height="198" alt="I04 · Blender 정면"> | <img src="examples/I04/back.png" height="198" alt="I04 · 뒷면"> | [PNG](examples/I04/skin.png) · [GLB](examples/I04/skin.glb)<br>[JSON](examples/I04/details.json) |

24번 농구복과 27번 축구복은 가슴의 숫자를, 꽃시장 원화는 가로 줄무늬를, 카페 원화는 멜빵과 가슴받이를 보여 줍니다. 27번의 무릎 색처럼 자동 판독이 어색한 부분도 그대로 실었습니다.

## 설치 없이 먼저 보기

- **스킨 착용** — [ZIP](examples/Skins24.zip)을 풀거나 위 표의 PNG를 열어 **Download raw file**로 저장하세요. 게임에서 사용자 지정 스킨을 불러올 때 **Classic 또는 넓은 팔**을 선택하세요. `skin.png`가 여러 조각으로 펼쳐진 모습은 정상입니다.
- **네 방향 검토** — 저장소의 **Code → Download ZIP**을 풀고 [examples/index.html](examples/index.html)을 브라우저로 여세요. 인터넷 없이 24개 결과를 전환하고 픽셀을 확대해 볼 수 있습니다. GitHub에서는 [비교표](examples/README.md)를 이용하세요.
- **3D로 보기** — GLB를 Blender의 glTF 2.0 가져오기로 열고 재질 미리보기로 전환하세요. [I04 왼쪽](examples/I04/left.png)과 [오른쪽](examples/I04/right.png)을 비교하면 보호대 위치를 확인할 수 있습니다.

## 첫 실행

Windows x64, Python 3.12, [uv](https://docs.astral.sh/uv/)와 PowerShell을 기준으로 안내합니다. **한 사람의 머리부터 신발까지 보이는 세로 320픽셀 이상**의 정면 그림을 권장합니다. CLI는 정지 PNG·JPEG·WebP 한 장당 최대 64 MiB, 3,200만 픽셀을 허용합니다.

### 1. 배경 제거만 해 보기

```powershell
git clone https://github.com/wjddusrb03/skinlab-studio.git
cd skinlab-studio
uv sync --locked --python 3.12
.\.venv\Scripts\python.exe -m scripts.setup_studio
.\.venv\Scripts\python.exe -m scripts.cutout65 examples/H01/input.png generated/cafe --mode full --only
```

`generated/cafe/cutout.png`에서 머리카락, 손끝, 발밑을 확인하세요. 누끼는 CPU에서 실행되며 Blender와 대형 언어 모델을 사용하지 않습니다. 기본 설치에는 전체 기능용 PyTorch도 들어 있어 패키지 다운로드가 큽니다. 첫 번째 설치 명령은 배경과 관절 모델 약 310 MB를 준비합니다.

### 2. 스킨과 Blender 미리보기 만들기

CUDA와 BF16을 지원하는 NVIDIA GPU 및 [Blender](https://www.blender.org/download/)가 필요합니다. 테스트에 사용한 장비는 RTX 5070 Ti 16 GB와 Blender 4.5.13입니다. 최소 사양은 측정하지 않았습니다. 아래 경로를 실제 실행 파일 위치로 바꾸세요. PowerShell을 새로 열 때마다 환경 변수를 다시 지정합니다.

```powershell
$env:SKIN_BLENDER = 'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe'
.\.venv\Scripts\python.exe -m scripts.setup_studio --full
.\.venv\Scripts\python.exe -m scripts.setup_studio --full --check
.\.venv\Scripts\python.exe -m scripts.cutout65 examples/E02/input.png generated/basketball --mode full
```

`--full`은 CLIP과 Qwen 가중치 약 9.2 GB를 추가로 받습니다. 패키지와 캐시, CLIP의 프로젝트 사본 때문에 디스크 공간이 더 필요합니다. `--check`는 다운로드 없이 파일 해시, ONNX Runtime, GPU 지원 및 Blender 경로를 검사합니다. 준비 후 6.6 추론은 로컬에서 실행합니다. 유료 API 키는 필요하지 않습니다.

### 3. 웹 화면 사용하기

같은 터미널에서 `.\run_web_ui.bat`을 실행하고 [로컬 화면](http://127.0.0.1:7860)을 엽니다. **6.6 · 정밀 누끼와 의상** 탭에서 그림을 올리고 **6.6 자동 복원 · 번호와 멜빵 확인**을 선택하세요. **누끼만 확인** 후 **배경 제거부터 스킨 생성까지**를 눌러 ZIP을 받습니다. 화면은 주로 한국어이며 결과는 `generated/web_ui_session/` 아래에 남습니다. 기존 SDXL·Gepo 실험 탭은 별도 가중치를 사용합니다.

## 일괄 변환과 결과 읽기

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.cutout65 examples/I04/input.png generated/soccer --mode full
& $py -m scripts.cutout65 illustrations generated/batch --mode full
& $py -m scripts.cutout65 art.zip generated/mattes --mode full --only
& $py -m scripts.cutout65 examples/E02/input.png generated/baseline --mode clean
```

`illustrations`와 `art.zip`은 사용자 입력 예시입니다. 입력 폴더 밖의 **존재하지 않는 출력 경로**를 지정하세요. 명령행 기본값은 6.5 `auto`입니다. 6.6에는 `--mode full`을 명시하세요. `detail`은 6.6 초기 방식, `clean`은 6.5 비교 방식입니다.

| 파일 | 확인할 내용 |
| --- | --- |
| `cutout.png` | 투명도만 조정한 원화. 분리가 불확실하면 원본을 유지할 수 있습니다. |
| `skin.png` | 게임용 64×64 RGBA. 팔 두께는 4픽셀입니다. |
| `skin.glb`, `views/*.png` | 텍스처가 포함된 모델과 360×480 네 방향 미리보기입니다. |
| `review.json`, `result.zip` | 분리 경고, `detail66` 의상 정보, `ocr66`·`chest66` 번호 판독 근거, UV 검사와 전체 결과입니다. |
| `progress.jsonl`, `report.json` | 일괄 처리 내역과 중복·실패 사유입니다. 성공한 파일은 `skins.zip` 또는 `cutouts.zip`에 모입니다. |

**개인정보에 주의하세요.** 투명 영역에도 원래 RGB 색상이 남습니다. 누끼와 결과 ZIP을 공유하기 전에 원화의 배경, 파일 이름과 검토 기록을 확인하세요.

## 처리 원리

1. [배경 분리](src/inference/matte66.py)에서 알파와 관절 위치를 확인하고 다리 사이의 바닥, 신발 아래 반사를 정리합니다. 작은 원화는 조건을 달리해 재시도합니다.
2. [의상 분석](src/inference/garment66.py)은 어깨와 골반을 기준으로 가로줄, 멜빵, 반바지와 보호대를 찾습니다. [번호 재판독](src/inference/chest66.py)은 큰 인쇄가 의심되는데 번호가 없을 때 상체와 가슴 확대본에서 같은 숫자가 나오는지 봅니다.
3. [픽셀 생성](scripts/detail66.py)과 [내보내기](scripts/cutout65.py) 단계에서 Classic 표면을 그린 뒤 빈 기본 레이어와 잘못된 투명도를 검사합니다. 보이지 않는 뒷면은 추정하며 뒷번호를 임의로 추가하지 않습니다.

## 검증 결과와 한계

AI로 새로 그린 인물 29명을 사용했습니다. 배경이 포함된 24명은 갤러리에 실었고 나머지 5명은 정답 마스크를 이용한 합성 시험에 사용했습니다. 이전 1,362개 입력과 파일·픽셀 해시 및 축소본을 비교했습니다. 같은 인물의 다른 해상도는 한 명으로 셌습니다.

| 시험 | 이전 | 변경 후 |
| --- | --- | --- |
| [배경 잔여물과 인물 보존](docs/metrics/totals.json) | 6.5 통과 6/12 | 6.6 초기 10/12 |
| [의상 및 전체 선호](docs/metrics/results.json) | 6.5 우세 1명 | 6.6 초기 우세 7명, 동률 4명 |
| [192px 전경 IoU 중앙값](docs/metrics/summary.json) | 20.4%, 1/5 통과 | 83.6%, 3/5 통과 |
| [멜빵 가슴받이](docs/metrics/bib.json) | 1/2 | 2/2, 대조 2명 오탐 0 |
| [마지막 번호 시험](docs/metrics/digits.json) | 초기 1/3 | 최종 3/3, 무번호 1명 오탐 0 |

세 AI 평가자가 원화와 익명 네 방향 렌더를 비교했습니다. 두 표 미만은 무승부입니다. **7승 4무 1패는 6.6 초기 버전의 결과**입니다. 전경 IoU는 정답과 추정 영역의 교집합을 합집합으로 나눈 값이며 80%부터 통과로 집계했습니다. 256·320·640픽셀은 모두 각 5명 통과입니다. [첫 번호 시험](docs/metrics/numbers.json)은 0/3으로 실패했습니다. 이 사례를 보고 개선한 뒤 새 그림에서 16·4·27번을 확인했습니다. 일부 최종 예시는 저장한 자동 설명을 재사용했습니다.

[파란 머리 손실](examples/E07)과 [노란 셔츠를 피부색으로 처리한 사례](examples/I02)도 확인하세요. 얇은 세로줄, 작은 글자, 손에 든 물건과 겹친 인물은 어려운 과제입니다. 표본이 작고 실제 게임 클라이언트 착용은 검증하지 않았습니다.

## 문제 해결과 개발

- `--full --check`가 실패하면 위의 모델 설치와 `SKIN_BLENDER` 경로를 확인하세요. GPU 메모리가 부족하면 다른 GPU 작업을 종료한 뒤 단일 입력부터 다시 실행하세요.
- 이미 존재하는 폴더 오류가 나면 새 출력 이름을 사용하세요. 웹 포트가 사용 중이면 실행 전 `$env:SKIN_PORT = '7861'`로 바꾸세요.
- 아래 첫 명령은 모델 없이 예시 PNG와 GLB 내부 텍스처, 렌더 96장, ZIP, 수치 및 문서 링크를 확인합니다. 두 번째는 단위 테스트입니다.

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_examples
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

[기여 안내](CONTRIBUTING.md) · [MIT 코드 라이선스](LICENSE) · [출처와 모델별 고지](NOTICE)

[IS-Net](https://huggingface.co/skytnt/anime-seg) · [DWPose](https://huggingface.co/yzd-v/DWPose) · [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) · [Qwen2.5-VL-3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)

예시 원화는 검증을 위해 생성한 창작 일러스트입니다. 모델 가중치와 학습 데이터는 저장소에 포함하지 않습니다. 사용하는 원화와 모델의 이용 조건을 확인하세요. 이 프로젝트는 Mojang 또는 Microsoft의 공식 제품이 아닙니다.
