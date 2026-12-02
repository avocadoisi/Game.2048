#!/usr/bin/env bash
set -euo pipefail;cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false;zig build test-nn-main -Dslow-tests=false
c=/tmp/game2048-batchctx-control-1000.bin;x=/tmp/game2048-batchctx-candidate-1000.bin;d=/tmp/game2048-risk-v1.dmp
cmp "$c" "$x"
zig build nn -Doptimize=ReleaseFast -- 0 10 14400 0 2 riskmix 30 "$x" 1 - "$d" 40 2 2>&1|tee /tmp/game2048-batchctx-candidate-1000-eval.log
