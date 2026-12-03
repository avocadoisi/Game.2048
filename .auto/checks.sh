#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
c=/tmp/game2048-risk40-balanced-1k.bin
x=/tmp/game2048-risk40-4096bias-screen.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$c" && -f "$x" && -f "$d" ]]
run_eval() {
  local w=$1 out=$2
  zig build nn -Doptimize=ReleaseFast -- 0 5 23200 0 4 riskmix 30 "$w" 1 - "$d" 40 2 2>&1 | tee "$out"
}
run_eval "$c" /tmp/game2048-risk40-balanced-quality.log
run_eval "$x" /tmp/game2048-risk40-4096bias-quality.log
python3 - <<'PY'
import re

def stats(path):
    row = next(x for x in open(path) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', row).group(1)),
            int(re.search(r'reach4096=(\d+)', row).group(1)),
            int(re.search(r'reach8192=(\d+)', row).group(1)))
c = stats('/tmp/game2048-risk40-balanced-quality.log')
x = stats('/tmp/game2048-risk40-4096bias-quality.log')
print('quality control=', c, 'candidate=', x, 'ratio=', x[0] / c[0])
assert x[0] / c[0] >= 0.97
assert x[1] >= c[1] - 2 and x[2] >= c[2] - 2
PY
