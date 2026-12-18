# CrackSeg9k와 SegFormer-B2에서 손실 순위 샘플링 다시 확인

## 가설과 대조군

- DeepCrack U-Net에서 손실 순위 샘플링이 균등 샘플링보다 나아지지 않은 이유가 데이터(학습 270장)와 모델(194만 파라미터)이 작아서인지 확인합니다. 규모를 키우면 손실 순위 샘플링이 가는 균열 재현율을 올릴 것이라고 예상했습니다.
- 대조군은 같은 코드의 `uniform`입니다. 에포크마다 모든 학습 사진을 무작위 순서로 한 번씩 봅니다. 손실 순위 규칙은 팀 실험 L의 `hard4x`([deepcrack-bottleneck/train.py](../../../deepcrack-bottleneck/train.py), 기준 커밋 c7d2219)와 같은 식(순위 r에 4^r 비례, 최상위 약 1.85배, 최하위 약 0.46배)으로 옮겨 구현했습니다.
- 바꾼 조건은 추출 규칙 하나입니다.
  - `hard4x`: 2에포크부터 손실 순위로 뽑습니다.
  - `late`: 처음 30% 에포크는 균등으로 학습하고 그 뒤부터 `hard4x`로 뽑습니다.
  - `late_c`: `late`와 같지만 균열이 있는 사진끼리만 순위를 매깁니다.
  - 코드에는 `hard4x_c`도 있지만 실행하지 않았습니다.
- 고정한 조건은 데이터 분할, 모델, 최적화, 증강, 에포크마다 뽑는 사진 수(학습 사진 수와 같음)입니다. 시드가 같으면 다른 규칙도 균등 실행이 저장한 중간 상태에서 출발합니다.
- 채택 기준을 수치로 미리 정해 두지는 않았습니다. 시험 세트 3개와 규칙 3개로 만든 9칸에서 균등 대비 차이의 95% 구간이 0보다 큰지를 봤습니다.

## 실행 환경과 입력

| 항목 | 설정 |
|---|---|
| 환경 | Google Colab T4 GPU, Colab 기본 Python과 PyTorch, transformers(버전 기록 없음). `big.py`는 CUDA가 필요합니다 |
| 데이터 | CrackSeg9k Final-Dataset-Vol1·Vol2(Harvard Dataverse 파일 10273101, 10273100)와 DeepCrack 공식 시험 237장. `prep_big.py`가 둘 다 내려받습니다. DeepCrack은 버전을 고정하지 않고 기본 브랜치를 복제했습니다 |
| 분할 | CrackSeg9k 공식 train.txt에서 DeepCrack 시험 사진과 이름이 같은 161장을 뺐습니다. 남은 사진에서 원본 사진 묶음 단위로 약 8%를 검증으로 떼었습니다(시드 0). 학습 6,641장, 검증 530장입니다. 시험은 CrackSeg9k 공식 test.txt 1,827장, DeepCrack 시험 237장, 그리고 CrackSeg9k 시험 중 학습과 원본 사진을 공유하지 않는 329장입니다 |
| 전처리 | CrackSeg9k는 400×400으로 맞추고, DeepCrack 세로 사진은 반시계로 90도 돌립니다. 라벨은 0 배경, 1 굵은 균열, 2 가는 균열(국소 폭 3px 이하, 팀 정의)입니다. 학습할 때 384×384 무작위 자르기, 좌우·상하 반전, 밝기 ×U(0.8, 1.2)를 씁니다 |
| 학습 예산 | ImageNet 사전학습 `nvidia/mit-b2`(약 2,700만 파라미터), 시드 0·1·2, 배치 16, 8에포크. AdamW(인코더 lr 1e-4, 헤드 1e-3, weight decay 0.01), 300스텝 워밍업 뒤 코사인, 혼합 정밀도 |
| 평가 | 가는 균열 재현율의 균등 대비 차이입니다. DeepCrack 시험은 시험 배경 오탐률 0.6% 임계값(팀 L과 같은 관례)을 씁니다. CrackSeg9k 시험은 같은 시드 균등 모델의 검증 F1 임계값에서 나온 검증 배경 오탐률에 맞춘 임계값을 씁니다. 구간은 시험 사진 2,000번 복원 추출입니다 |
| 생성 파일 | `outputs/cs9k/`: 원본 압축본과 배열(학습 배열만 약 3.2GB). `outputs/bigres/`: 실행별 json·npz·로그·체크포인트. `outputs/figs/`: 집계 json과 그림. 위치는 `BIG_WORK`로 바꿀 수 있습니다 |

## 실행 방법

저장소 루트에서 실행합니다.

```sh
python -m pip install -r requirements.txt -r experiments/team/wjsrkdals0716/crackseg9k-scale/requirements.txt

# 데이터 준비: CrackSeg9k와 DeepCrack을 내려받아 outputs/cs9k에 배열로 저장
python experiments/team/wjsrkdals0716/crackseg9k-scale/prep_big.py

# 짧은 확인: 학습 사진 64장으로 20스텝만 학습하고 검증 32장을 평가한 뒤 끝냄 (GPU 필요)
python experiments/team/wjsrkdals0716/crackseg9k-scale/big.py --arm uniform --seed 0 --epochs 1 --sub 64 --limit 20 \
    --out experiments/team/wjsrkdals0716/crackseg9k-scale/outputs/smoke

# 학습: 시드마다 uniform이 먼저 돌아야 다른 규칙이 같은 출발점을 씁니다
SEEDS="0 1 2" ARMS="uniform hard4x late late_c" EP=8 sh experiments/team/wjsrkdals0716/crackseg9k-scale/run_big.sh

# 평가와 그림
python experiments/team/wjsrkdals0716/crackseg9k-scale/ana_big.py \
    experiments/team/wjsrkdals0716/crackseg9k-scale/outputs/bigres \
    experiments/team/wjsrkdals0716/crackseg9k-scale/outputs/figs
```

그림 글꼴은 실행 위치의 `./fonts/`에 Pretendard가 있으면 쓰고, 없으면 matplotlib 기본 글꼴을 씁니다.

## 검증 범위

- 원래 실행은 Colab의 `/content`에서 했습니다. 저장소에 올리면서 작업 폴더 경로만 `BIG_WORK`(기본값 `outputs/`)와 `--out`으로 바꿨습니다. 계산 코드는 바꾸지 않았습니다. `run_big.sh`는 준비 로그를 기다리던 Colab용 대기 줄을 빼고 경로를 인자로 넘기게 고쳤습니다.
- 올리기 전에 `python -m compileall`과 `big.py --help`만 확인했습니다. 로컬에 GPU와 CrackSeg9k가 없어서 경로를 바꾼 뒤 준비, 학습, 평가를 다시 돌리지는 않았습니다. 위의 짧은 실행 예시도 확인하지 못했습니다.
- Colab 결과에서 균등 대비 95% 구간이 0보다 큰 칸은 9칸 중 하나였습니다. CrackSeg9k 새 사진 329장에서 `hard4x`가 +0.94%p [+0.20, +1.78]였습니다. 손실 순위는 cracktree200 사진을 1.71배, Ceramic 사진을 1.50배 더 뽑았고 균열 없는 사진은 0.61배로 덜 뽑았습니다. 결과 파일은 올리지 않았습니다.
