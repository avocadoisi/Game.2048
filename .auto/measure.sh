#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
dump=/tmp/game2048-risk-v1.dmp; control=/tmp/game2048-riskmix40-serial-screen6b.bin; candidate=/tmp/game2048-riskmix40-par6b-screen.bin
[[ -f "$dump" ]]; cp ai/solver/nn_weights.bin "$control"; cp ai/solver/nn_weights.bin "$candidate"
cl=/tmp/game2048-riskmix40-serial-screen6b.log; xl=/tmp/game2048-riskmix40-par6b-screen.log
zig build nn -Doptimize=ReleaseFast -- 100 0 9000 0.0003 1 riskmix 30 "$control" 1 - "$dump" 40 2>&1|tee "$cl"
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -- 100 0 9000 0.0003 1 riskmix 30 "$candidate" 1 par "$dump" 2.449489742783178 40 2>&1|tee "$xl"
x=$(grep 'trained 100 games,' "$xl"|tail -1); c=$(grep 'trained 100 games,' "$cl"|tail -1); xm=$(printf '%s' "$x"|sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/'); xs=$(printf '%s' "$x"|sed -E 's/.* in ([0-9.]+) s .*/\1/'); cm=$(printf '%s' "$c"|sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/'); cs=$(printf '%s' "$c"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC control_training_seconds=%s\nMETRIC control_training_moves=%s\n' "$xs" "$xm" "$cs" "$cm"
