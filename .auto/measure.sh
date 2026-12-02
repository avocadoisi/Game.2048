#!/usr/bin/env bash
# Test the midpoint between accepted 4k and rejected 3k using the confirmed 40% mix.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
dump=/tmp/game2048-risk-v1.dmp
candidate=/tmp/game2048-riskmix40-3500.bin
[[ -f "$dump" ]]
cp ai/solver/nn_weights.bin "$candidate"
log=/tmp/game2048-riskmix40-3500.log
zig build nn -Doptimize=ReleaseFast -- 3500 0 9000 0.0003 1 riskmix 30 "$candidate" 1 - "$dump" 40 2>&1 | tee "$log"
line=$(grep 'trained 3500 games,' "$log" | tail -1)
moves=$(printf '%s\n' "$line" | sed -E 's/.*trained 3500 games, ([0-9]+) moves.*/\1/')
seconds=$(printf '%s\n' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_moves=%s\n' "$moves"
printf 'METRIC training_seconds=%s\n' "$seconds"
printf 'METRIC control_training_moves=10795169\n'
printf 'METRIC control_training_seconds=208.6\n'
