#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp;x=/tmp/game2048-riskmix45-b6s2-simd-screen.bin
[[ -f "$d" ]];cp ai/solver/nn_weights.bin "$x"
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2 45 2>&1|tee /tmp/game2048-riskmix45-b6s2-simd-screen.log
a=$(grep 'trained 100 games,' /tmp/game2048-riskmix45-b6s2-simd-screen.log|tail -1);m=$(printf '%s' "$a"|sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/');s=$(printf '%s' "$a"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_moves=%s\nMETRIC training_seconds=%s\nMETRIC reference_training_moves=205660\nMETRIC reference_training_seconds=0.4\n' "$m" "$s"
