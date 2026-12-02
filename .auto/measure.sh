#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp;base=/tmp/game2048-leafselect-base;c=/tmp/game2048-leafselect-control-screen.bin;x=/tmp/game2048-leafselect-candidate-screen.bin
[[ -f "$d" ]]
rm -rf "$base";git worktree add --detach "$base" HEAD >/dev/null
trap 'git worktree remove --force "$base" >/dev/null 2>&1 || true' EXIT
cp ai/solver/nn_weights.bin "$c";cp ai/solver/nn_weights.bin "$x"
cl=/tmp/game2048-leafselect-control-screen.log;xl=/tmp/game2048-leafselect-candidate-screen.log
(cd "$base" && GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -- 100 0 9000 0.0003 1 riskmix 30 "$c" 1 par "$d" 2 40) 2>&1|tee "$cl"
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -- 100 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2 40 2>&1|tee "$xl"
a=$(grep 'trained 100 games,' "$xl"|tail -1);b=$(grep 'trained 100 games,' "$cl"|tail -1)
am=$(printf '%s' "$a"|sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/');as=$(printf '%s' "$a"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
bm=$(printf '%s' "$b"|sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/');bs=$(printf '%s' "$b"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC control_training_seconds=%s\nMETRIC control_training_moves=%s\n' "$as" "$am" "$bs" "$bm"
