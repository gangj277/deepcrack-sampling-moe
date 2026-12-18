#!/bin/sh
# queue of large-scale runs; skips finished ones so it can be restarted after a runtime loss
# usage: SEEDS="0 1 2" ARMS="uniform hard4x late late_c" EP=8 sh experiments/team/wjsrkdals0716/crackseg9k-scale/run_big.sh
# (run prep_big.py first; the Colab version waited for its log and ran from /content)
D=$(cd "$(dirname "$0")" && pwd); O=${BIG_WORK:-$D/outputs}/bigres; mkdir -p "$O"; EP=${EP:-10}
for s in $SEEDS; do for arm in $ARMS; do
  [ -f "$O/${arm}_s${s}.json" ] || python "$D/big.py" --arm "$arm" --seed "$s" --epochs "$EP" --out "$O" >> "$O/log_big.txt" 2>&1
done; done
echo BIGDONE >> "$O/log_big.txt"
