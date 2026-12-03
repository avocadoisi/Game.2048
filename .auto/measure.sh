#!/usr/bin/env bash
# ARM=control trains the adopted batch-6 arm; ARM=candidate trains batch 8 with merge scale
# 2 * sqrt(8/6) = 2.3 so both arms apply comparable per-game step sizes.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
arm=${ARM:-candidate}
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-both-v1.dmp
[[ -f "$d" && -f "$s" ]]
if [[ "$arm" == control ]]; then
  batch=6 scale=2 out=/tmp/game2048-b8-control.bin
else
  batch=8 scale=2.3 out=/tmp/game2048-b8-candidate.bin
fi
cp ai/solver/nn_weights.bin "$out"
GAME2048_BATCH_SIZE=$batch GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT=20 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0.0003 1 riskmix 30 "$out" 1 par "$d" "$scale" 40 2>&1 | tee "/tmp/game2048-b8-$arm.log"
line=$(grep 'trained 3250 games,' "/tmp/game2048-b8-$arm.log" | tail -1)
printf 'METRIC training_seconds=%s\n' "$(printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')"
printf 'METRIC training_moves=%s\n' "$(printf '%s' "$line" | sed -E 's/.*trained 3250 games, ([0-9]+) moves.*/\1/')"
