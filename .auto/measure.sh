#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp
x=/tmp/game2048-persistentpool-1k.bin
[[ -f "$d" && -f /tmp/game2048-time64-1k.bin ]]
cp ai/solver/nn_weights.bin "$x"
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 1000 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2 40 2>&1 | tee /tmp/game2048-persistentpool-1k.log
line=$(grep 'trained 1000 games,' /tmp/game2048-persistentpool-1k.log | tail -1)
moves=$(printf '%s' "$line" | sed -E 's/.*trained 1000 games, ([0-9]+) moves.*/\1/')
seconds=$(printf '%s' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC reference_training_seconds=3.7\nMETRIC reference_training_moves=2116245\n' "$seconds" "$moves"
