#!/bin/sh
# Same order as the Colab notebook that produced the reported numbers (T4, about 12 min per run):
# reference models -> seed 1201 four rules -> seeds 3407, 5701 uniform and gen4 -> seeds 3407, 5701 loss4 and rho4.
# usage: DATA=<DeepCrack dir> [OUT=<output dir>] [EXTRA="--quick --epochs 1"] sh experiments/team/wjsrkdals0716/generalizable-hardness/run.sh
set -e
D=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-$D/outputs}
: "${DATA:?set DATA to the DeepCrack folder with train_img, train_lab, test_img, test_lab}"
run() { python "$D/gen_rule.py" --root "$DATA" --out "$OUT" $EXTRA "$@"; }
[ -f "$OUT/ref_unseen.npz" ] || run --ref
for arm in uniform gen4 loss4 rho4; do run --arm $arm --seed 1201; run --summary; done
for s in 3407 5701; do for arm in uniform gen4; do run --arm $arm --seed $s; run --summary; done; done
for s in 3407 5701; do for arm in loss4 rho4; do run --arm $arm --seed $s; run --summary; done; done
