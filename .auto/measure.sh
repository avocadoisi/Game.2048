#!/usr/bin/env bash
# Screen: does leaning the mid-depth draw to its deeper half pay at the adopted 20% share?
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
arm=${1:-half}
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-both-v1.dmp
[[ -f "$d" && -f "$s" ]]
bin="/tmp/game2048-lean-$arm.bin"
cp ai/solver/nn_weights.bin "$bin"
GAME2048_BATCH_SIZE=6 GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT=20 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$bin" 1 par "$d" 2 40 2>&1 | tee "/tmp/game2048-lean-$arm.log"
line=$(grep 'trained 100 games,' "/tmp/game2048-lean-$arm.log" | tail -1)
printf 'METRIC training_moves=%s\n' "$(printf '%s' "$line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')"
printf 'METRIC training_seconds=%s\n' "$(printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')"
