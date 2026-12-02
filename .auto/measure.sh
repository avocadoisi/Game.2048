#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
d=/tmp/game2048-risk-v1.dmp;c=/tmp/game2048-riskmix40-3250-all-simd-control.bin;x=/tmp/game2048-riskmix40-3250-all-simd-features.bin
[[ -f "$d" ]];cp ai/solver/nn_weights.bin "$c";cp ai/solver/nn_weights.bin "$x"
cp ai/solver/nn.zig /tmp/game2048-all-simd-features-nn.zig;trap 'cp /tmp/game2048-all-simd-features-nn.zig ai/solver/nn.zig' EXIT
git show 400d70e:ai/solver/nn.zig > ai/solver/nn.zig
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0.0003 1 riskmix 30 "$c" 1 par "$d" 2 40 2>&1|tee /tmp/game2048-all-simd-features-control.log
cp /tmp/game2048-all-simd-features-nn.zig ai/solver/nn.zig
GAME2048_BATCH_SIZE=6 zig build nn -Doptimize=ReleaseFast -Dnn-simd -- 3250 0 9000 0.0003 1 riskmix 30 "$x" 1 par "$d" 2 40 2>&1|tee /tmp/game2048-all-simd-features-candidate.log
a=$(grep 'trained 3250 games,' /tmp/game2048-all-simd-features-candidate.log|tail -1);b=$(grep 'trained 3250 games,' /tmp/game2048-all-simd-features-control.log|tail -1)
am=$(printf '%s' "$a"|sed -E 's/.*trained 3250 games, ([0-9]+) moves.*/\1/');as=$(printf '%s' "$a"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
bm=$(printf '%s' "$b"|sed -E 's/.*trained 3250 games, ([0-9]+) moves.*/\1/');bs=$(printf '%s' "$b"|sed -E 's/.* in ([0-9.]+) s .*/\1/')
printf 'METRIC training_seconds=%s\nMETRIC training_moves=%s\nMETRIC control_training_seconds=%s\nMETRIC control_training_moves=%s\n' "$as" "$am" "$bs" "$bm"
