#!/usr/bin/env bash
# ARM=control: adopted mix (riskmix 40 + mid 20). ARM=candidate: riskmix 40 + mid 30, same budget.
# Metric is the holdout score of the freshly trained model; wall must stay within noise.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
arm=${ARM:-candidate}
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-both-v1.dmp
[[ -f "$d" && -f "$s" ]]
if [[ "$arm" == control ]]; then
  share=20 out=/tmp/game2048-mix-score-control.bin
else
  share=30 out=/tmp/game2048-mix-score-candidate.bin
fi
cp ai/solver/nn_weights.bin "$out"
GAME2048_BATCH_SIZE=6 GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT=$share \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0.0003 1 riskmix 30 "$out" 1 par "$d" 2 40 2>&1 | tee "/tmp/game2048-mix-$arm.log"
line=$(grep 'trained 3250 games,' "/tmp/game2048-mix-$arm.log" | tail -1)
printf 'METRIC training_seconds=%s\n' "$(printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')"
printf 'METRIC training_moves=%s\n' "$(printf '%s' "$line" | sed -E 's/.*trained 3250 games, ([0-9]+) moves.*/\1/')"
# Score arm: the metric is the holdout score of the produced model.
zig build nn -Doptimize=ReleaseFast -- 0 40 29000 0 2 riskmix 30 "$out" 1 - "$d" 40 2 2>&1 | tee "/tmp/game2048-mix-eval-$arm.log"
score=$(grep -o 'avg score=[0-9.]*' "/tmp/game2048-mix-eval-$arm.log" | tail -1 | cut -d= -f2)
printf 'METRIC holdout_score=%s\n' "$score"
