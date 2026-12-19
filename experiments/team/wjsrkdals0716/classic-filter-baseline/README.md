# 딥러닝 없이 필터만 쓴 균열 검출 기준선

## 가설과 대조군

- 딥러닝을 쓰지 않고 밝기와 모양만 보는 필터로 가는 균열을 얼마나 찾을 수 있는지 측정합니다. U-Net이 이 기준선보다 얼마나 나은지 보려는 실험이고, 필터가 U-Net보다 낮을 것이라고 예상했습니다.
- 대조군은 팀 U-Net(균등 샘플링, 기본 손실)입니다. 가중치가 없어서 다시 계산하지 않았고, 팀 실험에 기록된 값을 `baseline.py`의 `UNET` 상수에 출처와 함께 적었습니다.
- 비교한 방법은 여섯 가지입니다.
  - `dark_global`: 어두운 정도(회색조 반전)
  - `dark_local`: 주변 중앙값보다 어두운 정도
  - `blackhat`: 형태학 black-hat
  - `hessian`: Hessian 능선 필터(sato, frangi)
  - `combo`: 위 네 점수를 학습 픽셀에서 로지스틱 회귀로 합친 것
  - `canny`: 이진 경계, (오탐률, 재현율) 점으로만 기록
- 고정한 조건은 데이터 분할, 세로 사진 회전, 가는 균열 정의, 지표 함수입니다. 모두 팀 코드의 `data.py`, `metrics.py`를 그대로 불러 씁니다.
- 기준선을 재는 실험이라 채택 기준은 따로 두지 않았습니다.

## 실행 환경과 입력

| 항목 | 설정 |
|---|---|
| 환경 | 노트북 CPU(Windows), Python 3, OpenCV, scikit-image. GPU를 쓰지 않습니다 |
| 데이터 | DeepCrack. [실행 안내](../../../../docs/RUNNING.md)의 고정 커밋 압축본을 풀어 `train_img`, `train_lab`, `test_img`, `test_lab` 폴더를 씁니다 |
| 분할 | 학습 270장, 검증 30장(팀 고정 목록 `VAL_NAMES`), 시험 237장 |
| 전처리 | 세로 사진은 반시계로 90도 돌려 384×544로 맞춥니다. 가는 균열은 국소 폭 3px 이하인 균열 픽셀입니다. 필터 점수는 학습 픽셀 400만 개의 분포로 0~1에 단조 변환합니다(순위는 그대로입니다) |
| 학습 예산 | 학습하는 모델은 없습니다. 방법마다 설정 후보를 학습 270장에서만 비교해 고릅니다(가는 균열 band 재현율 기준, 학습 배경 오탐률 0.1~1% 구간 평균) |
| 평가 | 시험 배경 오탐률 0.6% 임계값(팀 L과 같은 관례)에서 가는 균열과 굵은 균열 재현율을 잽니다. 검증 30장은 팀 README 방식의 오탐률 맞춤 임계값에만 쓰고, 시험 237장은 최종 수치에만 씁니다 |
| 생성 파일 | `--out` 폴더: `results.json`, `cache/`(이미지 배열, 라벨, 최고 방법의 시험 점수), 그림 PNG 2장(방법별 재현율, 시험 사진 예시) |

`vendor/data.py`, `vendor/metrics.py`는 팀 가는 균열 가중치 실험 코드(`crack_thinweight/src`)에서 수정 없이 복사했습니다. 이 저장소에는 원본 폴더가 없고, 팀에서 공유한 압축본에도 커밋 기록이 없습니다. 다른 위치의 같은 파일을 쓰려면 `--src`로 지정합니다.

## 실행 방법

저장소 루트에서 실행합니다. `<DeepCrack 폴더>`에는 압축을 푼 폴더를 줍니다.

```sh
python -m pip install -r requirements.txt -r experiments/team/wjsrkdals0716/classic-filter-baseline/requirements.txt

# 계산 (설정 비교 → 결합 → 시험 평가 → 그림)
python -E -P experiments/team/wjsrkdals0716/classic-filter-baseline/baseline.py \
    --data <DeepCrack 폴더> --out experiments/team/wjsrkdals0716/classic-filter-baseline/outputs

# 요약 출력, 카메라 사진(IMG_) 묶음 재현율
python experiments/team/wjsrkdals0716/classic-filter-baseline/print_results_summary.py experiments/team/wjsrkdals0716/classic-filter-baseline/outputs
python experiments/team/wjsrkdals0716/classic-filter-baseline/img_group_breakdown.py experiments/team/wjsrkdals0716/classic-filter-baseline/outputs

# 계산 없이 그림만 다시 그리기
python -E -P experiments/team/wjsrkdals0716/classic-filter-baseline/baseline.py \
    --data <DeepCrack 폴더> --out experiments/team/wjsrkdals0716/classic-filter-baseline/outputs --figs_only
```

학습하는 모델이 없어서 따로 짧은 실행을 두지 않았습니다. 아래 검증용 가짜 데이터(시험 24장)로는 노트북 CPU 프로세스 6개에서 약 15분 걸렸습니다. 그림 글꼴은 실행 위치의 `./fonts/`에 Pretendard가 있으면 쓰고, 없으면 matplotlib 기본 글꼴을 씁니다.

## 검증 범위

- 저장소에 올리면서 `--src`의 기본값을 `vendor/`로 바꿨습니다. 글꼴 파일이 없어도 그림이 그려지게 했고, 요약 스크립트 두 개는 결과 폴더를 인자로 받게 했습니다. 계산 코드는 바꾸지 않았습니다.
- 올리기 전에 DeepCrack과 같은 폴더 구조로 만든 가짜 이미지(학습 300장, 시험 24장)로 위의 계산, 요약, 그림만 다시 그리기 명령을 모두 돌렸고 오류 없이 끝났습니다. 가짜 사진에는 `IMG_` 이름이 없어서 카메라 사진 묶음 값은 nan으로 나옵니다. 실제 DeepCrack으로 다시 돌리지는 않았습니다.
- 원래 결과(시험 오탐률 0.6%, 가는 균열 / 굵은 균열 재현율)는 전역 밝기 37.0 / 57.7%, 국소 어두움 47.3 / 36.0%, black-hat 42.6 / 16.3%, Hessian 52.9 / 35.7%, 결합 55.1 / 35.6%였습니다. 카메라 사진(IMG_) 묶음의 가는 균열 재현율은 45.7%였습니다. 결과 파일은 올리지 않았습니다.
