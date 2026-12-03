#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp;r=/tmp/game2048-b6s2-100.bin;x=/tmp/game2048-b7s1-100.bin
[[ -f "$d" ]];cp ai/solver/nn_weights.bin "$r";cp ai/solver/nn_weights.bin "$x"
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$r" 1 par "$d" 2 40 2>&1|tee /tmp/game2048-b6s2-100.log
GAME2048_BATCH_SIZE=7 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 1 40 2>&1|tee /tmp/game2048-b7s1-100.log
get(){ local f=$1; grep 'trained 100 games,' "$f"|tail -1; }
a=$(get /tmp/game2048-b7s1-100.log);b=$(get /tmp/game2048-b6s2-100.log)
parse(){ printf '%s' "$1"|sed -E "$2"; }
ms=$(parse "$a" 's/.*trained 100 games, ([0-9]+) moves.*/\1/');ts=$(parse "$a" 's/.* in ([0-9.]+) s .*/\1/');mrs=$(parse "$b" 's/.*trained 100 games, ([0-9]+) moves.*/\1/');trs=$(parse "$b" 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC reference_training_seconds=%s\nMETRIC reference_training_moves=%s\n' "$ts" "$ms" "$trs" "$mrs"
