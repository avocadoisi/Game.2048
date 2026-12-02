#!/usr/bin/env bash
# Cheap screen: parallel 8-game batches versus the accepted serial 40% recipe.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
dump=/tmp/game2048-risk-v1.dmp
control=/tmp/game2048-riskmix40-serial-screen.bin
candidate=/tmp/game2048-riskmix40-par-screen.bin
[[ -f "$dump" ]]
cp ai/solver/nn_weights.bin "$control"
cp ai/solver/nn_weights.bin "$candidate"
control_log=/tmp/game2048-riskmix40-serial-screen.log
candidate_log=/tmp/game2048-riskmix40-par-screen.log
zig build nn -Doptimize=ReleaseFast -- 100 0 9000 0.0003 1 riskmix 30 "$control" 1 - "$dump" 40 2>&1 | tee "$control_log"
zig build nn -Doptimize=ReleaseFast -- 100 0 9000 0.0003 1 riskmix 30 "$candidate" 1 par "$dump" 2.8284271247461903 40 2>&1 | tee "$candidate_log"
line=$(grep 'trained 100 games,' "$candidate_log" | tail -1)
control_line=$(grep 'trained 100 games,' "$control_log" | tail -1)
moves=$(printf '%s\n' "$line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')
seconds=$(printf '%s\n' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
control_moves=$(printf '%s\n' "$control_line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')
control_seconds=$(printf '%s\n' "$control_line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\n' "$seconds"
printf 'METRIC training_moves=%s\n' "$moves"
printf 'METRIC control_training_seconds=%s\n' "$control_seconds"
printf 'METRIC control_training_moves=%s\n' "$control_moves"
