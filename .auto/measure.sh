#!/usr/bin/env bash
# Screen a faster 100-game 40% fine-tune before spending 3,000 games on it.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

dump=/tmp/game2048-risk-v1.dmp
control=/tmp/game2048-riskmix40-lr3-screen.bin
candidate=/tmp/game2048-riskmix40-lr4-screen.bin
[[ -f "$dump" ]]
cp ai/solver/nn_weights.bin "$control"
cp ai/solver/nn_weights.bin "$candidate"
control_log=/tmp/game2048-riskmix40-lr3-screen.log
candidate_log=/tmp/game2048-riskmix40-lr4-screen.log
zig build nn -Doptimize=ReleaseFast -- 100 0 9000 0.0003 1 riskmix 30 "$control" 1 - "$dump" 40 2>&1 | tee "$control_log"
zig build nn -Doptimize=ReleaseFast -- 100 0 9000 0.0004 1 riskmix 30 "$candidate" 1 - "$dump" 40 2>&1 | tee "$candidate_log"
line=$(grep 'trained 100 games,' "$candidate_log" | tail -1)
control_line=$(grep 'trained 100 games,' "$control_log" | tail -1)
moves=$(printf '%s\n' "$line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')
seconds=$(printf '%s\n' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
control_moves=$(printf '%s\n' "$control_line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')
control_seconds=$(printf '%s\n' "$control_line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_moves=%s\n' "$moves"
printf 'METRIC training_seconds=%s\n' "$seconds"
printf 'METRIC control_training_moves=%s\n' "$control_moves"
printf 'METRIC control_training_seconds=%s\n' "$control_seconds"
