# MLCL · Make LoRA, Collect LoRA

Windows에서 로컬 모델과 데이터로 LoRA를 학습하는 데스크톱 앱입니다. LLM과 이미지 학습을 별도 Python 환경에서 실행합니다. 학습은 NVIDIA CUDA GPU에서 진행하며 GPU를 찾을 수 없으면 중단합니다.

[MIT License](LICENSE) · [Windows용 ZIP 다운로드](https://github.com/ggk1035/make-lora-collect-lora/archive/refs/heads/main.zip) · [설치와 실행](#설치와-실행) · [처음 학습하기](#처음-학습하기) · [데이터 준비](#데이터-준비) · [결과 확인](#학습과-결과-관리)

## 실행 화면

### Beginner · LLM 학습 준비

기본 모델과 학습 자료를 고른 뒤 학습 용량, 범위, 반복 횟수를 선택합니다. 오른쪽에서 GPU 여유 메모리와 학습 계획을 확인할 수 있습니다.

[![MLCL의 LLM Beginner 화면. 모델 선택, 학습 자료, 학습 범위와 GPU 상태](docs/screenshots/llm-beginner.png)](docs/screenshots/llm-beginner.png)

### Advanced · ANIMA 이미지 학습

ANIMA 탭에서 Qwen3와 VAE를 지정하고 랭크, 학습률, 해상도, 저장 간격을 직접 설정할 수 있습니다. 아래는 이미지 학습 환경을 설치하기 전의 화면입니다. **설치 필요**가 표시되면 설치 메뉴에서 2번 또는 3번을 선택하세요.

[![MLCL의 ANIMA Advanced 화면. 보조 모델과 학습 세부 설정, 이미지 환경 설치 안내](docs/screenshots/anima-advanced.png)](docs/screenshots/anima-advanced.png)

## 어떤 모델을 선택해야 하나요?

| 모드 | 기본 모델 | 학습 대상 | 결과 |
| --- | --- | --- | --- |
| LLM | Hugging Face 형식의 로컬 모델 | 지원되는 언어 어텐션 레이어, 선택적 NF4 QLoRA | PEFT 어댑터 폴더 |
| ANIMA | DiT safetensors + Qwen3 0.6B + Qwen Image VAE | DiT 셀프·크로스 어텐션 | kohya 형식의 lora.safetensors |
| SDXL | SDXL 기본 구조의 Diffusers 폴더 또는 단일 safetensors | UNet 어텐션 | Diffusers 형식의 lora.safetensors |
| SD 1.5 | SD 1.5 기본 구조의 Diffusers 폴더 또는 단일 safetensors | UNet 어텐션 | Diffusers 형식의 lora.safetensors |

## 언어와 학습 화면

오른쪽 위 언어 메뉴에서 한국어, English, 简体中文, 日本語를 선택합니다. 선택한 언어는 이 PC에 저장됩니다. 언어를 바꿔도 작성 중인 설정과 진행률이 유지됩니다. 학습 프로세스가 출력하는 메시지는 시작 시 선택한 언어를 따릅니다. 외부 라이브러리 로그는 원문으로 표시합니다.

- **English** · Select English in the top-right menu. Choose a model and dataset, check settings, then start GPU training.
- **简体中文** · 在右上角切换为简体中文。选择模型和数据集，检查设置后开始 GPU 训练。
- **日本語** · 右上のメニューで日本語を選び、モデルとデータを指定して設定を確認し、GPU 学習を開始します。

오른쪽 패널에서 완료한 스텝, 현재 에포크와 손실값을 확인할 수 있습니다. 그래프는 최근 150스텝의 학습 손실을 표시합니다.

## 설치와 실행

ZIP을 쓰기 가능한 폴더에 풀고 **install.cmd**를 실행하세요. 설치가 끝나면 **start.cmd**나 바탕화면 바로가기로 시작합니다.

| 설치 메뉴 | 선택하는 경우 |
| --- | --- |
| 1 · LLM | Qwen 등 언어 모델에 텍스트를 학습할 때 |
| 2 · 이미지 | ANIMA, SDXL, SD 1.5에 이미지와 캡션을 학습할 때 |
| 3 · Both | 텍스트와 이미지 학습 환경이 모두 필요할 때 |

1. Windows x64에 NVIDIA 드라이버와 Python 3.12 이상을 준비하세요. Python 설치 시 Tcl/Tk와 PATH 옵션을 포함하세요.
2. `install.cmd`에서 1은 LLM, 2는 이미지, 3은 두 환경을 설치합니다. 최초 설치 시 인터넷이 필요합니다. 프로젝트 안에 uv와 Python 3.12 환경을 만들고 CUDA용 PyTorch를 설치합니다. 이미지 모드는 [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)과 [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)의 설정과 토크나이저를 받습니다.
3. 설치가 끝나면 현재 사용자의 Windows 바탕화면에 **MLCL** 바로가기가 생성됩니다. 바로가기 또는 `start.cmd`를 실행하고 모드와 기본 모델, 데이터 경로를 선택하세요. 모델 가중치는 직접 준비합니다. 학습 중 Hugging Face는 오프라인으로 동작합니다.
4. 처음에는 Beginner에서 1스텝 테스트를 선택해 저장까지 확인하세요. 전체 학습은 학습 범위를 전체로 바꿔 새 작업을 시작합니다. 설정 확인은 입력 경로와 값만 검사합니다. 실제 VRAM 사용량은 모델과 학습 설정에 따라 달라집니다.

설치 폴더는 프로그램 실행에 필요합니다. 폴더를 옮겼거나 바로가기를 삭제했다면 MLCL 폴더에서 `python shortcut.py`를 실행해 다시 만들 수 있습니다. Windows에서 바로가기 생성이 차단되면 `start.cmd`로 실행하세요.

## 처음 학습하기

1. **모델 선택**에서 LLM 폴더, config.json 또는 model.safetensors 조각 하나를 선택하세요. 같은 폴더에 토크나이저와 모든 가중치가 필요합니다. GGUF와 Strata 파일로는 이 앱에서 학습할 수 없습니다. 이미지 탭에서 표준 SDXL, SD 1.5 또는 ANIMA 파일을 선택하면 감지한 탭으로 이동합니다.
2. **학습 자료**에서 파일 또는 폴더를 선택하세요.
3. **학습 준비**에서 추천값과 여유 VRAM을 확인한 뒤 GPU 학습 시작을 누르세요. Beginner에서는 학습 용량, 범위, 반복 횟수와 중간 저장 간격을 선택합니다. 1스텝 테스트에서는 반복과 중간 저장을 생략하고 최종 결과를 한 번 저장합니다. 이미지 작업량은 파일 수와 누적 횟수로 계산하며 텍스트는 토큰 분할 후에 스텝이 정해집니다. 기존 어댑터, 최대 스텝, 랭크 등을 직접 설정하려면 Advanced를 선택하세요. 두 모드의 설정은 따로 유지됩니다. 모델 구조와 사용 가능한 메모리에 따라 학습이 실패할 수 있습니다.

LLM 탭의 **모델 검색**은 사용자가 검색을 요청할 때 Hugging Face에 연결합니다. 공개된 일반 safetensors 언어 모델을 대상으로 하며, 검색 결과가 학습 호환성을 보장하지는 않습니다. 다운로드 용량과 이용 조건을 확인하세요. 내려받은 파일은 local/models에 저장되고 자동으로 선택됩니다. 개인 학습 데이터는 전송하지 않습니다. 다운로드 없이 로컬 파일만 사용해도 됩니다.

파일 또는 폴더 선택은 입력된 경로에서 시작합니다. 파일 경로는 상위 폴더를 열고, 경로가 사라졌다면 가장 가까운 기존 폴더를 엽니다. 작은 창에서는 마우스 휠 또는 Page Up / Page Down으로 설정을 이동할 수 있습니다.

## 데이터 준비

**LLM**은 config.json, 토크나이저, safetensors 가중치가 있는 폴더를 사용합니다. GGUF 및 원격 사용자 정의 코드가 필요한 모델은 지원하지 않습니다. q_proj, k_proj, v_proj, o_proj 또는 c_attn 구조가 필요합니다. 텍스트 파일 하나 또는 폴더 안의 UTF-8 TXT·JSONL을 사용합니다. JSONL은 한 줄에 아래 형식 중 하나를 넣습니다.

```jsonl
{"text":"학습할 문장입니다."}
{"messages":[{"role":"user","content":"어떤 계절이야?"},{"role":"assistant","content":"가을이야."}]}
```

messages는 모델의 대화 템플릿이 필요합니다. 사용자와 어시스턴트 토큰 모두에 손실을 계산합니다. 긴 문서는 설정한 토큰 길이로 나눕니다. NF4는 기본 모델을 4비트로 읽고 LoRA 파라미터만 업데이트합니다.

**이미지**는 PNG, JPG, JPEG, WebP와 같은 이름의 UTF-8 TXT 캡션을 한 폴더에 둡니다. 예를 들어 `001.png`와 `001.txt`를 짝지으세요. 캡션 파일이 없거나 비어 있으면 기본 캡션을 사용합니다. 이미지는 중앙을 정사각형으로 잘라 크기를 맞춥니다. 잠재 표현과 캡션 임베딩을 시스템 메모리에 보관하므로 큰 데이터셋은 RAM 사용량을 확인하세요. 단일 파일은 해당 모델 계열의 표준 구조와 텍스트 인코더, VAE를 갖춰야 합니다.

### ANIMA

1. 이미지 환경을 설치합니다. 기존 MLCL 사용자도 이미지 환경을 업데이트하세요. 설치 시 [sd-scripts](https://github.com/kohya-ss/sd-scripts/tree/88ff6b5391e89822d0463df8769591273d0d28b1)의 모델 코드와 토크나이저를 받아 SHA-256을 확인합니다. 모델 가중치는 포함하지 않습니다.
2. 이미지 · ANIMA 탭에서 기본 모델로 ANIMA DiT 단일 safetensors 파일을 선택합니다. 기본 모델 파일의 net. 및 model.diffusion_model. 접두사를 인식합니다.
3. ANIMA 보조 모델 버튼으로 Qwen3 0.6B 텍스트 인코더와 Qwen Image VAE를 각각 safetensors 파일로 지정하세요. [ANIMA 모델 페이지](https://huggingface.co/circlestone-labs/Anima)에서 파일과 이용 조건을 확인할 수 있습니다.
4. 이미지와 캡션을 지정하고 처음에는 해상도 512, 랭크 8, 최대 스텝 1로 확인하세요. T5와 Qwen3로 캡션을 처리하며 두 인코딩은 512토큰까지 사용합니다. Qwen3와 VAE를 해제한 뒤 DiT를 로드합니다. 학습에는 rectified flow와 그래디언트 체크포인팅을 사용합니다.

기존 LoRA로는 MLCL ANIMA가 만든 같은 구조와 랭크의 결과 폴더를 사용하세요. 별도 추론 앱에서의 적용은 해당 앱의 ANIMA LoRA 지원 여부에 따라 달라집니다.

## 학습과 결과 관리

- 랭크는 LoRA의 크기를, 에포크는 데이터 반복 횟수를 정합니다. 한 번에 한 샘플을 처리하고 누적 횟수만큼 그래디언트를 모아 가중치를 갱신합니다.
- 최대 스텝은 전체 에포크에서 실행할 업데이트 수의 상한입니다. 저장 간격은 업데이트 단위이며 0이면 중간 저장을 끕니다.
- `runs/<작업별 폴더>/final`에 완료된 LoRA를 저장합니다. LLM은 adapter_config.json과 adapter_model.safetensors를 함께 사용합니다. 기본 모델은 별도입니다.
- 저장 후 중지는 다음 처리 경계에서 적용됩니다. 완료된 업데이트가 있으면 partial 폴더에 저장합니다. 모델을 읽는 동안에는 시간이 걸릴 수 있습니다.
- 이전 작업 불러오기는 job.json 설정을 복원합니다. 추가 학습은 기존 LoRA 항목에 같은 모델과 랭크로 만든 MLCL의 final, partial 또는 step 폴더를 지정합니다. 새 옵티마이저로 시작하며 결과는 새 폴더에 저장합니다.

## 라이선스

MLCL의 자체 소스 코드는 [MIT 라이선스](LICENSE)로 배포합니다. 설치 과정에서 내려받는 외부 라이브러리와 모델에는 각 배포처의 라이선스와 이용 조건이 적용됩니다.

## 비공개 파일

`local/`에는 로컬 설정과 경로, `runs/`에는 학습 결과, 로그, 설정이 들어갑니다. Git은 배포용 파일 이름만 허용합니다. 새 소스 파일 추가 시 .gitignore에 이름을 등록하세요. 공유 전 `git ls-files`로 목록을 확인하세요. 작업 폴더에는 모델 경로 등 개인 정보가 있을 수 있으므로 통째로 공유하지 마세요.

## 개발자 테스트

저장소 최상위 폴더에서 실행하세요. [tests/](tests/)에는 UI, 모델 검색, 학습 관련 테스트가 있습니다. 앱 사용을 위해 실행할 필요는 없습니다.

모델 검색과 다운로드 파일 검사는 인터넷이나 GPU 없이 실행할 수 있습니다.

~~~powershell
python -m tests.test_models
~~~

`python -m tests.test_ui`로 네 언어의 모드 전환과 진행 표시를 확인할 수 있습니다. 학습은 시작하지 않습니다.

테스트는 임시 폴더에 작은 무작위 모델과 합성 데이터를 만들어 학습, 저장, 재로딩, 추가 학습 후 가중치 변화를 확인합니다. GPU 테스트는 PyTorch 할당량을 VRAM의 4%로 제한합니다. 일반 학습에는 이 제한이 없습니다.

```powershell
.\.venv-llm\Scripts\python.exe -m tests.test_train llm --gpu
.\.venv-llm\Scripts\python.exe -m tests.test_train llm --gpu --nf4
.\.venv-image\Scripts\python.exe -m tests.test_train sdxl --gpu
.\.venv-image\Scripts\python.exe -m tests.test_train sd15 --gpu
.\.venv-image\Scripts\python.exe -m tests.test_anima --gpu
```

CPU 테스트는 --gpu와 --nf4를 모두 생략하세요. 이 테스트는 특정 대형 모델의 호환성이나 결과 품질을 보장하지 않습니다.
