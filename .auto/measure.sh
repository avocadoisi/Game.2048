#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp;x=/tmp/game2048-b7s1-full.bin
[[ -f "$d" ]];cp ai/solver/nn_weights.bin "$x"
GAME2048_BATCH_SIZE=7 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 1 40 2>&1|tee /tmp/game2048-b7s1-full.log
line=$(grep 'trained 3250 games,' /tmp/game2048-b7s1-full.log|tail -1);moves=$(printf '%s' "$line"|sed -E 's/.*trained 3250 games, ([0-9]+) moves.*/\1/');seconds=$(printf '%s' "$line"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC reference_training_seconds=11.7\nMETRIC reference_training_moves=7009245\n' "$seconds" "$moves"
