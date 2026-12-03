#!/usr/bin/env bash
# Canonical reproduction of the adopted recipe: 3,250 games, risk 40% + shallow 20%, batch 6,
# merged scale 2, lr 0.0003, seed 1, SIMD. Emits the training work and wall of that run.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-v1.dmp
x=/tmp/game2048-canonical-shallow20.bin
[[ -f "$d" ]]
# One `riskdump` pass writes both pools: the risk file as before and the mid-depth file separately.
if [[ ! -f "$s" ]]; then
  GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_RECORD=1 \
    zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 1000 0 9000 0.0003 1 riskdump 0 ai/solver/nn_weights.bin 1 - /tmp/game2048-risk-check.dmp 2>&1 | tee /tmp/game2048-shallow-pool.log
fi
cp ai/solver/nn_weights.bin "$x"
GAME2048_BATCH_SIZE=6 GAME2048_SHALLOW_DUMP="$s" GAME2048_SHALLOW_PERCENT=20 \
  zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2 40 2>&1 | tee /tmp/game2048-canonical-shallow.log
line=$(grep 'trained 3250 games,' /tmp/game2048-canonical-shallow.log | tail -1)
printf 'METRIC training_moves=%s\n' "$(printf '%s' "$line" | sed -E 's/.*trained 3250 games, ([0-9]+) moves.*/\1/')"
printf 'METRIC training_seconds=%s\n' "$(printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')"
