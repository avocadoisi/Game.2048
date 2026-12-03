#!/usr/bin/env bash
# Screen: with the two-half pool in place, does a larger mid-depth share still pay?
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
arm=${1:-p20}
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-both-v1.dmp
[[ -f "$d" && -f "$s" ]]
case "$arm" in
  p20) pct=20 ;;
  p28) pct=28 ;;
  *) echo "usage: measure.sh p20|p28" >&2; exit 2 ;;
esac
bin="/tmp/game2048-share-$arm.bin"
cp ai/solver/nn_weights.bin "$bin"
GAME2048_BATCH_SIZE=6 GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT="$pct" \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$bin" 1 par "$d" 2 40 2>&1 | tee "/tmp/game2048-share-$arm.log"
line=$(grep 'trained 100 games,' "/tmp/game2048-share-$arm.log" | tail -1)
printf 'METRIC training_moves=%s\n' "$(printf '%s' "$line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')"
printf 'METRIC training_seconds=%s\n' "$(printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')"
