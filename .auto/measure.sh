#!/usr/bin/env bash
# 100-game screen, one arm per run so the primary metric is comparable:
#   $1 = adopted (risk 40 + shallow 20) or shallow35 (risk 40 + shallow 35).
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-v1.dmp
[[ -f "$d" && -f "$s" ]]
arm=${1:?arm must be adopted or shallow35}
case "$arm" in
  adopted)   pct=20; bin=/tmp/game2048-screen-adopted.bin ;;
  shallow35) pct=35; bin=/tmp/game2048-screen-shallow35.bin ;;
  *) echo "unknown arm $arm"; exit 1 ;;
esac
cp ai/solver/nn_weights.bin "$bin"
log=/tmp/game2048-screen-$arm.log
GAME2048_BATCH_SIZE=6 GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT=$pct \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$bin" 1 par "$d" 2 40 2>&1 | tee "$log"
line=$(grep 'trained 100 games,' "$log" | tail -1)
printf 'METRIC training_moves=%s\n' "$(printf '%s' "$line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')"
printf 'METRIC training_seconds=%s\n' "$(printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')"
