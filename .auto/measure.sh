#!/usr/bin/env bash
# Training-efficiency campaign: fixed 5,000-game recipe with 25% balanced risk starts.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

dump=/tmp/game2048-risk-v1.dmp
candidate=/tmp/game2048-deepmix40.bin
control=/tmp/game2048-riskmix40-screen.bin
if [[ ! -f "$dump" ]]; then
  cp ai/solver/nn_weights.bin /tmp/game2048-risk-source.bin
  zig build nn -Doptimize=ReleaseFast -- 1000 0 9000 0 1 riskdump 30 /tmp/game2048-risk-source.bin 1 - "$dump"
fi
cp ai/solver/nn_weights.bin "$control"
control_log=/tmp/game2048-riskmix40-screen.log
zig build nn -Doptimize=ReleaseFast -- 100 0 9000 0.0003 1 riskmix 30 "$control" 1 - "$dump" 40 2>&1 | tee "$control_log"

cp ai/solver/nn_weights.bin "$candidate"
log=/tmp/game2048-deepmix40-screen.log
zig build nn -Doptimize=ReleaseFast -- 100 0 9000 0.0003 1 deepmix 30 "$candidate" 1 - "$dump" 40 2>&1 | tee "$log"
line=$(grep 'trained 100 games,' "$log" | tail -1)
control_line=$(grep 'trained 100 games,' "$control_log" | tail -1)
moves=$(printf '%s\n' "$line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')
seconds=$(printf '%s\n' "$line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
control_moves=$(printf '%s\n' "$control_line" | sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/')
control_seconds=$(printf '%s\n' "$control_line" | sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_moves=%s\n' "$moves"
printf 'METRIC training_seconds=%s\n' "$seconds"
printf 'METRIC control_training_moves=%s\n' "$control_moves"
printf 'METRIC control_training_seconds=%s\n' "$control_seconds"
