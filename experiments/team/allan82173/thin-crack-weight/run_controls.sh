#!/usr/bin/env bash
# v12 runs: controls + rerun of x3 + test-FPR evaluation (same as notebooks/kaggle_v12_controls_rerun.ipynb).
#   r1: x1, x3, x5, x12 (thin only), thin+3px band x5/x12, all cracks x5/x12, focal loss
#   r2: x1, x3 again with the same code and seeds (run-to-run variability)
# Every run is also evaluated at a fixed TEST background FPR of 0.6 % (--test_fprs, default 0.006).
# Two GPUs: seeds 307, 919 on GPU 0 and 1234, 2026 on GPU 1. About 3.2 h on Kaggle T4 x2.
#   bash run_controls.sh <DeepCrack dir> [results dir]
set -e
DATA=$(realpath "${1:?usage: bash run_controls.sh <DeepCrack dir> [results dir]}")
mkdir -p "${2:-results_v12}"; OUT=$(realpath "${2:-results_v12}"); mkdir -p "$OUT/r1" "$OUT/r2"
cd "$(dirname "$0")/src"
python -c "from data import load_dataset; load_dataset('$DATA', '$OUT/deepcrack_cache.npz')"

run_seeds () {   # $1 = GPU id, rest = seeds
  local gpu=$1; shift
  for s in "$@"; do
    T="python train.py --data $DATA --cache $OUT/deepcrack_cache.npz --seed $s"
    export CUDA_VISIBLE_DEVICES=$gpu
    $T --out "$OUT/r1" --weight 1                      # baseline first: saves the shared epoch-1 state
    for w in 3 5 12; do $T --out "$OUT/r1" --weight $w; done
    for w in 5 12; do $T --out "$OUT/r1" --weight $w --region band; done
    for w in 5 12; do $T --out "$OUT/r1" --weight $w --region crack; done
    $T --out "$OUT/r1" --weight 1 --loss focal
    $T --out "$OUT/r2" --weight 1
    $T --out "$OUT/r2" --weight 3
  done
}

run_seeds 0 307 919   > "$OUT/log_gpu0.txt" 2>&1 &
run_seeds 1 1234 2026 > "$OUT/log_gpu1.txt" 2>&1 &
wait
python summarize_v12.py "$OUT" | tee "$OUT/summary_v12.txt"
