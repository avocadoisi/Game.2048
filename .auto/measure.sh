#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
dump=/tmp/game2048-risk-v1.dmp; control=/tmp/game2048-riskmix40-serial-3500c.bin; candidate=/tmp/game2048-riskmix40-par5b-3500.bin
[[ -f "$dump" ]]; cp ai/solver/nn_weights.bin "$control"; cp ai/solver/nn_weights.bin "$candidate"
cl=/tmp/game2048-riskmix40-serial-3500c.log; xl=/tmp/game2048-riskmix40-par5b-3500.log
zig build nn -Doptimize=ReleaseFast -- 3500 0 9000 0.0003 1 riskmix 30 "$control" 1 - "$dump" 40 2>&1 | tee "$cl"
GAME2048_BATCH_SIZE=5 zig build nn -Doptimize=ReleaseFast -- 3500 0 9000 0.0003 1 riskmix 30 "$candidate" 1 par "$dump" 2.23606797749979 40 2>&1 | tee "$xl"
x=$(grep 'trained 3500 games,' "$xl"|tail -1); c=$(grep 'trained 3500 games,' "$cl"|tail -1)
xm=$(printf '%s\n' "$x"|sed -E 's/.*trained 3500 games, ([0-9]+) moves.*/\1/'); xs=$(printf '%s\n' "$x"|sed -E 's/.* in ([0-9.]+) s .*/\1/'); cm=$(printf '%s\n' "$c"|sed -E 's/.*trained 3500 games, ([0-9]+) moves.*/\1/'); cs=$(printf '%s\n' "$c"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC control_training_seconds=%s\nMETRIC control_training_moves=%s\n' "$xs" "$xm" "$cs" "$cm"
