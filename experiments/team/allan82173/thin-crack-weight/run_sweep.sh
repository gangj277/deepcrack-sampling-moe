#!/usr/bin/env bash
# Thin-crack loss weight sweep: baseline (x1) first, then each weight, for every seed.
# Two GPUs: seeds are split between GPU 0 and GPU 1 and run in parallel.
#   bash run_sweep.sh <DeepCrack dir> [results dir]
set -e
DATA=$(realpath "${1:?usage: bash run_sweep.sh <DeepCrack dir> [results dir]}")
mkdir -p "${2:-results}"; OUT=$(realpath "${2:-results}")
WEIGHTS="2 3 4 5 8 12 20"
SEEDS_GPU0="307 919"
SEEDS_GPU1="1234 2026"
cd "$(dirname "$0")/src"
python -c "from data import load_dataset; load_dataset('$DATA', '$OUT/deepcrack_cache.npz')"   # build the cache once

run_seeds () {   # $1 = GPU id, rest = seeds
  local gpu=$1; shift
  for s in "$@"; do
    CUDA_VISIBLE_DEVICES=$gpu python train.py --data "$DATA" --out "$OUT" --cache "$OUT/deepcrack_cache.npz" --seed "$s" --weight 1
    for w in $WEIGHTS; do
      CUDA_VISIBLE_DEVICES=$gpu python train.py --data "$DATA" --out "$OUT" --cache "$OUT/deepcrack_cache.npz" --seed "$s" --weight "$w"
    done
  done
}

run_seeds 0 $SEEDS_GPU0 > "$OUT/log_gpu0.txt" 2>&1 &
run_seeds 1 $SEEDS_GPU1 > "$OUT/log_gpu1.txt" 2>&1 &
wait
python analyze.py --out "$OUT" --seeds 307,919,1234,2026 --weights 2,3,4,5,8,12,20 --csv "$OUT/summary.csv" | tee "$OUT/summary.txt"
