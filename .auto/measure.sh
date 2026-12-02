#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp;x=/tmp/game2048-riskmix40-par5b-3250.bin;[[ -f "$d" ]];cp ai/solver/nn_weights.bin "$x";l=/tmp/game2048-riskmix40-par5b-3250.log
GAME2048_BATCH_SIZE=5 zig build nn -Doptimize=ReleaseFast -- 3250 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2.23606797749979 40 2>&1|tee "$l"
a=$(grep 'trained 3250 games,' "$l"|tail -1);m=$(printf '%s' "$a"|sed -E 's/.*trained 3250 games, ([0-9]+) moves.*/\1/');s=$(printf '%s' "$a"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC control_training_seconds=54.3\n' "$s" "$m"
