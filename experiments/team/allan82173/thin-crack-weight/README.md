# 가는 균열 픽셀 손실 가중치

샘플링은 균등 무작위로 고정하고, BCE 항에서 가는 균열(폭 3px 이하) 픽셀의 가중치만 키웠을 때 가는 균열 재현율이 얼마나 오르고 굵은 균열 재현율은 얼마나 내려가는지 비교하는 실험입니다. 난이도 기반 타일 샘플링이 균등 학습을 넘지 못한 뒤, 기본 손실 안에서 가는 균열 픽셀 비중이 1%도 안 된다는 점을 보고 학습 단위를 타일에서 픽셀로 바꿨습니다.

## 가설과 대조군

- 확인할 질문은 가는 균열 픽셀의 BCE 가중치를 키우면 같은 오탐 수준에서 가는 균열 재현율이 오르는지, 그 대가로 굵은 균열 재현율이 얼마나 내려가는지입니다.
- 대조군은 같은 시드의 기본 손실(BCE + soft Dice, `--weight 1`)입니다. 비교 조건은 같은 실행 안에서 함께 학습합니다.
- 변경한 조건은 BCE 항의 가는 균열 픽셀 가중치(×2·×3·×4·×5·×8·×12·×20)입니다. 범위 대조군으로 가중치를 준 픽셀을 가는 균열 + 주변 3px(`--region band`)과 균열 전체(`--region crack`)로 넓힌 조건과, 배수 없이 어려운 픽셀을 키우는 Focal loss(`--loss focal`)를 같이 돌립니다.
- 유지한 조건은 데이터 분할, 타일, 모델, 옵티마이저, 학습량, 증강, 타일 순서입니다. 같은 시드에서는 모든 조건이 기본 손실 모델의 1에포크 뒤 상태(모델과 옵티마이저)에서 출발하므로, 다른 것은 2~60에포크의 손실뿐입니다.
- 채택 기준은 시드 4개 짝 차이 평균에서 가는 균열 재현율이 오르고 굵은 균열 재현율 하락이 1%p 안인지입니다. 가는 균열을 더 찾는 데 집중할 때는 하락 폭을 함께 보고 배수를 고릅니다.

[`deepcrack-bottleneck`](../../../deepcrack-bottleneck/)의 `thinw` 조건(가는 균열과 주변 3px의 BCE ×4)과 같은 방향의 실험입니다. 이 폴더는 그 코드를 쓰지 않고 팀 공통 기준으로 따로 구현했고, 가는 균열 픽셀에만 가중치를 주는 것을 주 조건으로 삼았습니다. 원본 폴더는 바꾸지 않았습니다.

## 실행 환경과 입력

| 항목 | 설정 |
|---|---|
| 환경 | 저장소 루트의 `requirements.txt`. 원 실행은 Kaggle GPU T4 ×2(혼합 정밀도), 확인 실행은 CPU |
| 데이터 | DeepCrack, [실험 당시 커밋](https://github.com/yhlleo/DeepCrack/tree/8202a60701068645c883ed68b95fd3f30914d90c/dataset)의 `DeepCrack.zip`. 압축을 풀어 `train_img`, `train_lab`, `test_img`, `test_lab`이 있는 폴더를 `--data`로 넘깁니다 |
| 분할 | 공식 학습 300장 → 학습 270 / 검증 30(`src/data.py`의 `VAL_NAMES` 고정 목록), 공식 시험 237장 |
| 전처리 | 세로 사진은 반시계 90° 회전(384×544). 학습 사진마다 256×256 타일 8개(x ∈ {0, 96, 192, 288}, y ∈ {0, 128}) → 2,160타일. 좌우·상하 반전과 밝기 ×U(0.8, 1.2). 가는 균열은 중심선까지 거리 r로 폭을 2r−1로 근사해 3px 이하인 균열 픽셀 |
| 모델 | U-Net 16-32-64-128-256, 파라미터 1,942,577개, 사전학습 없음 |
| 학습 예산 | 시드 307·919·1234·2026, 배치 16 × 135스텝 × 60에포크(매 에포크 2,160타일을 한 번씩), AdamW(lr 1e-3, wd 1e-4), 100스텝 워밍업 후 코사인 |
| 평가 | 시험 237장 픽셀 단위. 주 지표는 가는 균열 재현율, 함께 굵은 균열 재현율, 전체 재현율, IoU, 2px 허용 지표, 균열 조각 탐지율, 시험 배경 오탐률 0.1~1% 구간 평균 재현율 |
| 임계값 | ① 기본 손실 모델의 검증 배경 오탐률에 맞춘 임계값(같은 오탐 수준 비교, 주 비교) ② 각 모델의 검증 F1 최적 임계값 ③ 시험 배경 오탐률 0.6% 고정(사후 확인용, `--test_fprs`) |
| 생성 파일 | `--out` 폴더에 조건별 `{이름}_s{시드}.json`, 사진별 집계 `_img.npz`, 최종 가중치 `_final.pt`, 시드별 1에포크 상태 `epoch1_s{시드}.pt`, 기준 오탐률 `reference_s{시드}.json`. 모두 Git에서 제외되는 `outputs/` 아래에 두세요 |

## 실행 방법

저장소 루트에서 실행합니다. 경로는 예시입니다.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 학습 없이 확인 (CPU, 몇 초): 파라미터 수, 출력 크기, 가는 균열 마스크, ×1 손실 = 기본 손실
python experiments/team/allan82173/thin-crack-weight/src/check.py

# 데이터 준비
mkdir -p datasets
curl -fL https://raw.githubusercontent.com/yhlleo/DeepCrack/8202a60701068645c883ed68b95fd3f30914d90c/dataset/DeepCrack.zip -o datasets/DeepCrack.zip
python -c "import zipfile; zipfile.ZipFile('datasets/DeepCrack.zip').extractall('datasets/deepcrack')"

E=experiments/team/allan82173/thin-crack-weight
O=$E/outputs

# 짧은 실행 (CPU 약 3분): 2에포크, 에포크당 타일 32개. 숫자는 의미 없고 경로와 순서만 확인합니다
python $E/src/train.py --data datasets/deepcrack --out $O/smoke --cache $O/cache.npz --seed 307 --weight 1 --epochs 2 --debug_tiles 32
python $E/src/train.py --data datasets/deepcrack --out $O/smoke --cache $O/cache.npz --seed 307 --weight 5 --epochs 2 --debug_tiles 32

# 학습 1회 (T4 1장 약 11분). 시드마다 기본 손실(--weight 1)을 먼저 돌려야 다른 조건이 같은 출발점을 씁니다
python $E/src/train.py --data datasets/deepcrack --out $O/runs --cache $O/cache.npz --seed 307 --weight 1
python $E/src/train.py --data datasets/deepcrack --out $O/runs --cache $O/cache.npz --seed 307 --weight 5
python $E/src/train.py --data datasets/deepcrack --out $O/runs --cache $O/cache.npz --seed 307 --weight 5 --region band
python $E/src/train.py --data datasets/deepcrack --out $O/runs --cache $O/cache.npz --seed 307 --weight 5 --region crack
python $E/src/train.py --data datasets/deepcrack --out $O/runs --cache $O/cache.npz --seed 307 --weight 1 --loss focal

# 짝 차이 요약
python $E/src/analyze.py --out $O/runs --seeds 307 --weights 5

# 전체 실행 (GPU 2장, 시드 2개씩 병렬)
bash $E/run_sweep.sh datasets/deepcrack $O/sweep        # 배수 스윕 ×1~×20, 약 3시간
bash $E/run_controls.sh datasets/deepcrack $O/v12       # 범위 대조군 + ×3 재실행 + 시험 오탐률 0.6%, 약 3.2시간
```

`notebooks/`에는 같은 코드를 Kaggle에서 돌린 노트북 4개가 있습니다. Import 후 Session options에서 GPU T4 x2와 Internet On을 켜고 Save & Run All로 실행합니다. 출력은 지웠습니다.

| 노트북 | 내용 |
|---|---|
| `kaggle_weight_sweep.ipynb` | 배수 스윕 ×1·×2·×3·×4·×5·×8·×12·×20, 시드 4개 |
| `kaggle_v10_testfpr_recheck.ipynb` | ×1·×5·×12를 시험 배경 오탐률 0.6%에 맞춰 다시 평가하고, 학습 기울기가 가는 균열 손실과 반대 방향인 스텝 비율을 측정 |
| `kaggle_v11_grad_conflict.ipynb` | 기울기 방향 측정을 샘플링 실험 코드(`dc_common.py`)로 재확인. 학습은 바꾸지 않고 측정만 추가 |
| `kaggle_v12_controls_rerun.ipynb` | 범위 대조군·Focal loss, 같은 코드와 시드로 ×3 재실행, 손실 상위 타일의 가는 균열 픽셀 비중 기록 |

## 파일

| 파일 | 내용 |
|---|---|
| `src/data.py` | DeepCrack 불러오기, 분할·회전·타일, 가는 균열 마스크, 캐시 |
| `src/model.py` | U-Net |
| `src/losses.py` | 기본 손실, 가는 균열 가중치 손실, 범위 대조군, Focal loss |
| `src/train.py` | 학습 1회와 평가. `--weight`, `--region thin/band/crack`, `--loss focal`, `--test_fprs`, `--log_conflict` |
| `src/metrics.py` | 임계값 선택(F1, 오탐 맞춤, 시험 오탐률 고정)과 지표 |
| `src/analyze.py` | 배수 스윕 요약: 조건별 평균과 기본 손실 대비 시드별 짝 차이 |
| `src/summarize_v12.py` | `run_controls.sh` 결과 요약 |
| `src/check.py` | 학습 없이 확인하는 CPU 점검 |
| `run_sweep.sh`, `run_controls.sh` | GPU 2장 전체 실행 |

## 검증 범위

- CPU에서 `src/check.py`와 위의 짧은 실행 두 줄, `analyze.py --seeds 307 --weights 5`를 실제로 돌려 끝까지 실행되는 것을 확인했습니다. 60에포크 학습과 `run_*.sh`는 Kaggle T4 ×2에서 실행한 코드와 같고, 이번에 다시 돌리지는 않았습니다.
- 검증 사진 30장은 모두 학습 사진과 같은 촬영 묶음입니다. 그래서 검증으로 맞춘 임계값 외에 시험 배경 오탐률 0.6% 고정 평가와 구간 평균 재현율을 함께 남겼습니다. 시험 오탐률 고정 평가는 결과를 본 뒤 추가한 사후 확인입니다.
- 같은 코드와 시드로 다시 돌려도 GPU 연산 순서 차이로 가는 균열 재현율이 시드 하나에서 1%p 안팎 달라집니다. 배수 하나의 단일 실행보다 여러 실행의 평균으로 읽으세요.
- 결과 표, 로그, 사진별 집계와 예측 그림은 저장소 규칙에 따라 올리지 않았습니다.
