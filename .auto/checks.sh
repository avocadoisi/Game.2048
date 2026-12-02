#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd;zig build test-nn-main -Dslow-tests=false
x=/tmp/game2048-simd-merge-1k.bin;r=/tmp/game2048-simd-feat-candidate-1k.bin
[[ -f "$x" && -f "$r" ]]
cmp "$x" "$r"
