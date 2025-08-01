# Recapture Classification 프로젝트

이 프로젝트는 이미지가 원본인지, 아니면 모니터나 스마트폰 화면을 다시 촬영한 '재촬영된' 이미지인지를 분류하는 딥러닝 모델을 학습하고 추론하기 위한 시스템입니다.

## 📝 프로젝트 구조

```
rechapture/
│
├── data/
│   ├── new_dataset/      # 원본 데이터셋 (클래스별 폴더로 구성)
│   │   ├── monitor/
│   │   ├── normal/
│   │   └── phone/
│   ├── split_dataset/    # 학습/검증용으로 분리된 데이터셋 (자동 생성)
│   └── test_data/        # 추론에 사용할 테스트 이미지
│
├── output/
│   ├── best_model.pth          # 학습된 모델 가중치 파일
│   ├── inference_results.csv   # 추론 결과 CSV 파일
│   └── training_log_...        # 학습 로그 파일
│
├── .gitignore
├── dockerfile            # 프로젝트 실행 환경을 위한 Dockerfile
├── inference.py          # 학습된 모델로 추론을 실행하는 스크립트
├── train.py              # 모델 학습을 실행하는 스크립트
├── README.md             # 프로젝트 설명서
└── train_multiple_models.sh # 여러 모델을 순차적으로 학습시키는 쉘 스크립트
```

## ⚙️ 요구사항

프로젝트 실행에 필요한 모든 패키지는 `requirements.txt` 파일에 명시되어 있습니다. 이 파일은 `pip freeze`와 같은 도구를 통해 생성되었으며, 정확한 버전의 패키지를 설치하여 개발 환경을 동일하게 복제할 수 있습니다.

다음 명령어를 사용하여 모든 의존성을 설치하세요.

```bash
# 의존성 설치
pip install -r requirements.txt
```
* **참고:** `requirements.txt` 파일은 Conda 환경에서 생성되어 `@ file:///...` 과 같은 로컬 경로 참조를 포함할 수 있습니다. 다른 환경에서 이 파일로 설치 시 문제가 발생한다면, `torch`, `torchvision`, `scikit-learn`, `pillow` 등 핵심 라이브러리만 포함된 새로운 `requirements.txt` 파일을 직접 생성하여 사용해야 할 수 있습니다.


## 🚀 사용 방법

### 1. 데이터셋 준비

`data/new_dataset` 디렉토리 안에 각 클래스의 이름(e.g., `monitor`, `normal`, `phone`)으로 하위 디렉토리를 만들고, 각 디렉토리에 해당하는 이미지를 넣습니다. `train.py` 실행 시 이 데이터를 기반으로 `data/split_dataset`에 학습 및 검증용 데이터셋이 자동으로 생성됩니다.

### 2. 모델 학습

`train.py` 스크립트를 사용하여 모델을 학습합니다. 다양한 옵션을 통해 모델 아키텍처, 손실 함수, 학습률 등을 조절할 수 있습니다.

```bash
python train.py --model efficientnet_b0 --loss cross_entropy --num_epochs 20 --batch_size 32 --learning_rate 1e-4
```

**주요 인자:**
- `--model`: 학습할 모델 아키텍처 (e.g., `efficientnet_b0~7`, `efficientnet_v2_s` , `mobilenet_v3_large`)
- `--loss`: 사용할 손실 함수 (`cross_entropy`, `focal_loss`)
- `--num_epochs`: 학습 에포크 수
- `--batch_size`: 배치 크기
- `--output_dir`: 모델과 로그가 저장될 경로 (기본값: `output`)

학습이 완료되면 최적 성능의 모델이 `output` 디렉토리에 `.pth` 파일로 저장됩니다.

### 3. 추론

`inference.py` 스크립트와 학습된 모델(`*.pth` 파일)을 사용하여 새로운 이미지에 대한 예측을 수행합니다. 추론 결과는 각 이미지에 대한 **Top-3 예측 클래스와 신뢰도(Confidence)**를 포함하는 **CSV 파일**로 저장됩니다.

```bash
python inference.py --model_path output/efficientnet_b0_cross_entropy_epoch15.pth --image_folder data/test_data --output_csv output/my_results.csv
```

**주요 인자:**
- `--model_path`: 사용할 학습된 모델의 경로. 모델 아키텍처는 파일 이름에서 자동으로 감지됩니다.
- `--image_folder`: 추론을 수행할 이미지가 담긴 폴더 (기본값: `data/test_data`).
- `--output_csv`: 추론 결과를 저장할 CSV 파일 경로 (기본값: `output/inference_results.csv`).
- `--data_dir`: 클래스 이름을 가져올 원본 데이터셋 경로 (기본값: `data/new_dataset`).

**출력 CSV 형식:**
| image_path | pred_1 | conf_1 | pred_2 | conf_2 | pred_3 | conf_3 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| image1.jpg | normal | 99.87% | phone | 0.10% | monitor | 0.03% |
| image2.png | monitor| 85.45% | phone | 12.32%| normal | 2.23% |


## 🐳 Docker 사용법

### 1. Docker 이미지 빌드

프로젝트의 기본 환경을 포함하는 Docker 이미지를 빌드합니다.

```bash
docker build -t hd_card/recaptured:0.0.1 .
```

### 2. Docker를 이용한 학습

로컬 코드를 Docker 컨테이너에 마운트하여 모델 학습을 실행할 수 있습니다. 이렇게 하면 로컬 환경에 직접 의존성을 설치할 필요가 없습니다.

```bash
# 현재 작업 디렉토리를 컨테이너의 /workspace에 마운트하여 학습 실행
docker run --rm --gpus all \
    -v $(pwd):/workspace \
    -w /workspace \
    hd_card/recaptured:0.0.1 \
    python train.py --model efficientnet_b1 --num_epochs 10
```
* **참고:** `$(pwd)`는 Linux/macOS 기준입니다. Windows PowerShell에서는 `${PWD}`를 사용하세요.

### 3. Trivy를 이용한 이미지 보안 스캔

빌드된 Docker 이미지의 취약점을 스캔합니다.

```bash
# 스캔 결과를 저장할 디렉토리 생성 (예: $HOME/test/trivy)
mkdir -p $HOME/test/trivy

docker run \
    --rm \
    # 스캔 결과(HTML)가 저장될 호스트 경로를 컨테이너의 작업공간(/workspace)에 연결
    -v $HOME/test/trivy:/workspace \
    # 호스트의 Docker 소켓을 컨테이너에 연결 (Trivy가 호스트의 이미지를 인식하도록 함)
    # -v /var/run/docker.sock:/var/run/docker.sock \
    -v $XDG_RUNTIME_DIR/docker.sock:/var/run/docker.sock \
    # 취약점 DB 캐시를 호스트에 저장하여 다음 스캔 시 속도 향상
    -v $HOME/test/trivy/Caches:/root/.cache/ \
    \
    # 사용할 Trivy 이미지
    aquasec/trivy:latest \
    # 'image' 서브커맨드로 Docker 이미지 스캔 지정
    image \
    # 스캔할 대상 이미지 이름
    hd_card/recaptured:0.0.1 \
    # 출력 형식을 HTML 템플릿으로 지정
    --format template \
    --template "@contrib/html.tpl" \
    # 결과 리포트를 저장할 경로와 파일명 지정
    -o /workspace/recaptured_0.0.1.html \
    # 스캔 최대 실행 시간을 2시간으로 제한
    --timeout 2h
```
* **참고:** Rootless Docker 환경에서는 Docker 소켓 경로가 `$XDG_RUNTIME_DIR/docker.sock`일 수 있습니다.
