#!/usr/bin/env bash
# Confirm that 4,000 games at 40% balanced risk starts match the 5,000-game 25% recipe.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

dump=/tmp/game2048-risk-v1.dmp
candidate=/tmp/game2048-riskmix40-3k.bin
[[ -f "$dump" ]]
[[ -f /tmp/game2048-riskmix25.bin ]]
cp ai/solver/nn_weights.bin "$candidate"
log=/tmp/game2048-riskmix40-3k.log
zig build nn -Doptimize=ReleaseFast -- 3000 0 9000 0.0003 1 riskmix 30 "$candidate" 1 - "$dump" 40 2>&1 | tee "$log"
line=$(grep 'trained 3000 games,' "$log" | tail -1)
control_line=$(grep 'trained 5000 games,' /tmp/game2048-riskmix25-full.log | tail -1)
moves=$(printf '%s\n' "$line" | sed -E 's/.*trained 3000 games, ([0-9]+) moves.*/\1/')
seconds=$(printf '%s\n' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
control_moves=$(printf '%s\n' "$control_line" | sed -E 's/.*trained 5000 games, ([0-9]+) moves.*/\1/')
control_seconds=$(printf '%s\n' "$control_line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_moves=%s\n' "$moves"
printf 'METRIC training_seconds=%s\n' "$seconds"
printf 'METRIC control_training_moves=%s\n' "$control_moves"
printf 'METRIC control_training_seconds=%s\n' "$control_seconds"
