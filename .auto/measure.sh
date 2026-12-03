#!/usr/bin/env bash
# Screen: does the wider mid-depth class (max 512..2048, 7..13 empties) still pay?
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
arm=${1:-old}
d=/tmp/game2048-risk-v1.dmp
old=/tmp/game2048-shallow-v1.dmp
new=/tmp/game2048-shallow-wide-v1.dmp
[[ -f "$d" && -f "$old" ]]
if [[ ! -f "$new" ]]; then
  GAME2048_SHALLOW_DUMP="$new" GAME2048_SHALLOW_RECORD=1 \
    zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 1000 0 9000 0.0003 1 riskdump 0 ai/solver/nn_weights.bin 1 - /tmp/game2048-risk-check.dmp 2>&1 | tee /tmp/game2048-shallow-wide-pool.log
fi
case "$arm" in
  old) s="$old"; bin=/tmp/game2048-mid-old.bin ;;
  new) s="$new"; bin=/tmp/game2048-mid-new.bin ;;
  *) echo "usage: measure.sh old|new" >&2; exit 2 ;;
esac
cp ai/solver/nn_weights.bin "$bin"
GAME2048_BATCH_SIZE=6 GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT=20 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$bin" 1 par "$d" 2 40 2>&1 | tee "/tmp/game2048-mid-$arm.log"
line=$(grep 'trained 100 games,' "/tmp/game2048-mid-$arm.log" | tail -1)
printf 'METRIC training_moves=%s\n' "$(printf '%s' "$line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')"
printf 'METRIC training_seconds=%s\n' "$(printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')"
