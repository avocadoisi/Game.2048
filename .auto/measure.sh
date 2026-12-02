#!/usr/bin/env bash
# Test the 3,250-game boundary below the independently confirmed 3,500-game model.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
dump=/tmp/game2048-risk-v1.dmp
candidate=/tmp/game2048-riskmix40-3375.bin
[[ -f "$dump" ]]
cp ai/solver/nn_weights.bin "$candidate"
log=/tmp/game2048-riskmix40-3375.log
zig build nn -Doptimize=ReleaseFast -- 3375 0 9000 0.0003 1 riskmix 30 "$candidate" 1 - "$dump" 40 2>&1 | tee "$log"
line=$(grep 'trained 3375 games,' "$log" | tail -1)
moves=$(printf '%s\n' "$line" | sed -E 's/.*trained 3375 games, ([0-9]+) moves.*/\1/')
seconds=$(printf '%s\n' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_moves=%s\n' "$moves"
printf 'METRIC training_seconds=%s\n' "$seconds"
printf 'METRIC control_training_moves=10795169\n'
printf 'METRIC control_training_seconds=208.6\n'
