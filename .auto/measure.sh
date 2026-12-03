#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp;r=/tmp/game2048-b6s2-current-100.bin;x=/tmp/game2048-b6s15-100.bin
[[ -f "$d" ]];cp ai/solver/nn_weights.bin "$r";cp ai/solver/nn_weights.bin "$x"
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$r" 1 par "$d" 2 40 2>&1|tee /tmp/game2048-b6s2-current-100.log
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 100 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 1.5 40 2>&1|tee /tmp/game2048-b6s15-100.log
for p in /tmp/game2048-b6s2-current-100.log /tmp/game2048-b6s15-100.log; do grep 'trained 100 games,' "$p"|tail -1; done
a=$(grep 'trained 100 games,' /tmp/game2048-b6s15-100.log|tail -1);m=$(printf '%s' "$a"|sed -E 's/.*trained 100 games, ([0-9]+) moves.*/\1/');s=$(printf '%s' "$a"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_moves=%s\nMETRIC training_seconds=%s\n' "$m" "$s"
