#!/usr/bin/env bash
# Accepted reproduction: 3,500 games, 40% balanced risk starts, five-game batches.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp
c=/tmp/game2048-riskmix40-serial-3500c.bin
x=/tmp/game2048-riskmix40-par5b-3500.bin
[[ -f "$d" ]]
cp ai/solver/nn_weights.bin "$c"
cp ai/solver/nn_weights.bin "$x"
cl=/tmp/game2048-riskmix40-serial-3500c.log
xl=/tmp/game2048-riskmix40-par5b-3500.log
zig build nn -Doptimize=ReleaseFast -- 3500 0 9000 0.0003 1 riskmix 30 "$c" 1 - "$d" 40 2>&1 | tee "$cl"
GAME2048_BATCH_SIZE=5 zig build nn -Doptimize=ReleaseFast -- 3500 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2.23606797749979 40 2>&1 | tee "$xl"
a=$(grep 'trained 3500 games,' "$xl"|tail -1);b=$(grep 'trained 3500 games,' "$cl"|tail -1)
am=$(printf '%s' "$a"|sed -E 's/.*trained 3500 games, ([0-9]+) moves.*/\1/');as=$(printf '%s' "$a"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
bm=$(printf '%s' "$b"|sed -E 's/.*trained 3500 games, ([0-9]+) moves.*/\1/');bs=$(printf '%s' "$b"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC control_training_seconds=%s\nMETRIC control_training_moves=%s\n' "$as" "$am" "$bs" "$bm"
