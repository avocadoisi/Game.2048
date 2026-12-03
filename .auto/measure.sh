#!/usr/bin/env bash
# Screen: does a pool with both halves of the mid-depth band (9..13 and 7..8 empties) pay at 20%?
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
arm=${1:-old}
d=/tmp/game2048-risk-v1.dmp
old=/tmp/game2048-shallow-v1.dmp
both=/tmp/game2048-shallow-both-v1.dmp
[[ -f "$d" && -f "$old" ]]
if [[ ! -f "$both" ]]; then
  GAME2048_SHALLOW_DUMP="$both" GAME2048_SHALLOW_RECORD=1 \
    zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 1000 0 9000 0.0003 1 riskdump 0 ai/solver/nn_weights.bin 1 - /tmp/game2048-risk-check.dmp 2>&1 | tee /tmp/game2048-shallow-both-pool.log
fi
case "$arm" in
  old) s="$old"; bin=/tmp/game2048-band-old.bin ;;
  both) s="$both"; bin=/tmp/game2048-band-both.bin ;;
  *) echo "usage: measure.sh old|both" >&2; exit 2 ;;
esac
cp ai/solver/nn_weights.bin "$bin"
GAME2048_BATCH_SIZE=6 GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT=20 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$bin" 1 par "$d" 2 40 2>&1 | tee "/tmp/game2048-band-$arm.log"
line=$(grep 'trained 100 games,' "/tmp/game2048-band-$arm.log" | tail -1)
printf 'METRIC training_moves=%s\n' "$(printf '%s' "$line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')"
printf 'METRIC training_seconds=%s\n' "$(printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')"
