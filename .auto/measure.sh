#!/usr/bin/env bash
# Accepted reproduction: 3,250 games, 40% risk starts, six-game batches, scale 2.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp
c=/tmp/game2048-batch6-scale2-3500-control.bin
x=/tmp/game2048-batch6-scale2-3250.bin
[[ -f "$d" ]]
cp ai/solver/nn_weights.bin "$c"; cp ai/solver/nn_weights.bin "$x"
cl=/tmp/game2048-batch6-scale2-3500-control.log; xl=/tmp/game2048-batch6-scale2-3250.log
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -- 3500 0 9000 0.0003 1 riskmix 30 "$c" 1 par "$d" 2 40 2>&1 | tee "$cl"
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -- 3250 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2 40 2>&1 | tee "$xl"
a=$(grep 'trained 3250 games,' "$xl"|tail -1); b=$(grep 'trained 3500 games,' "$cl"|tail -1)
am=$(printf '%s' "$a"|sed -E 's/.*trained 3250 games, ([0-9]+) moves.*/\1/'); as=$(printf '%s' "$a"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
bm=$(printf '%s' "$b"|sed -E 's/.*trained 3500 games, ([0-9]+) moves.*/\1/'); bs=$(printf '%s' "$b"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC control_training_seconds=%s\nMETRIC control_training_moves=%s\n' "$as" "$am" "$bs" "$bm"
