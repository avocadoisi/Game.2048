#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-singlemerge-full.bin
r=/tmp/game2048-simd-fused-3250.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$r" && -f "$d" ]]
cmp "$x" "$r"
zig build nn -Doptimize=ReleaseFast -- 0 10 22400 0 4 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-singlemerge-full-quality.log
