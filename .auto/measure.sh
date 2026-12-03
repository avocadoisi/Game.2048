#!/usr/bin/env bash
# 100-game screen: 40% risk starts (control) vs 40% risk + 20% shallow starts (candidate).
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-v1.dmp
c=/tmp/game2048-screen-control.bin
x=/tmp/game2048-screen-shallow20.bin
[[ -f "$d" && -f "$s" ]]
cp ai/solver/nn_weights.bin "$c"
cp ai/solver/nn_weights.bin "$x"
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$c" 1 par "$d" 2 40 2>&1 | tee /tmp/game2048-screen-control.log
GAME2048_BATCH_SIZE=6 GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT=20 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2 40 2>&1 | tee /tmp/game2048-screen-shallow.log
moves() {
  local line
  line=$(grep 'trained 100 games,' "$1" | tail -1)
  printf '%s' "$line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/'
}
seconds() {
  local line
  line=$(grep 'trained 100 games,' "$1" | tail -1)
  printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/'
}
printf 'METRIC training_moves=%s\n' "$(moves /tmp/game2048-screen-shallow.log)"
printf 'METRIC training_seconds=%s\n' "$(seconds /tmp/game2048-screen-shallow.log)"
printf 'METRIC control_moves=%s\n' "$(moves /tmp/game2048-screen-control.log)"
printf 'METRIC control_seconds=%s\n' "$(seconds /tmp/game2048-screen-control.log)"
