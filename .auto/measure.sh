#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp;r=/tmp/game2048-generic-1k.bin;x=/tmp/game2048-native-1k.bin
[[ -f "$d" ]];cp ai/solver/nn_weights.bin "$r";cp ai/solver/nn_weights.bin "$x"
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 1000 0 9000 0.0003 1 riskmix 30 "$r" 1 par "$d" 2 40 2>&1|tee /tmp/game2048-generic-1k.log
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -Dcpu=native -- 1000 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2 40 2>&1|tee /tmp/game2048-native-1k.log
for p in /tmp/game2048-generic-1k.log /tmp/game2048-native-1k.log; do grep 'trained 1000 games,' "$p"|tail -1; done
a=$(grep 'trained 1000 games,' /tmp/game2048-native-1k.log|tail -1);m=$(printf '%s' "$a"|sed -E 's/.*trained 1000 games, ([0-9]+) moves.*/\1/');s=$(printf '%s' "$a"|sed -E 's/.* in ([0-9.]+) s .*/\1/');g=$(grep 'trained 1000 games,' /tmp/game2048-generic-1k.log|tail -1);gs=$(printf '%s' "$g"|sed -E 's/.* in ([0-9.]+) s .*/\1/');gm=$(printf '%s' "$g"|sed -E 's/.*trained 1000 games, ([0-9]+) moves.*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC reference_training_seconds=%s\nMETRIC reference_training_moves=%s\n' "$s" "$m" "$gs" "$gm"
