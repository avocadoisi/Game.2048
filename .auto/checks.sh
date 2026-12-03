#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
c=/tmp/game2048-risk40-screen.bin
x=/tmp/game2048-risk50early-screen.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$c" && -f "$x" && -f "$d" ]]
for pair in "$c /tmp/game2048-risk40-quality.log" "$x /tmp/game2048-risk50early-quality.log"; do
  read -r w out <<<"$pair"
  zig build nn -Doptimize=ReleaseFast -- 0 40 24900 0 4 riskmix 30 "$w" 1 - "$d" 40 2 2>&1 | tee "$out"
done
python3 - <<'PY'
import re

def stats(path):
    row = next(x for x in open(path) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', row).group(1)), int(re.search(r'reach4096=(\d+)', row).group(1)), int(re.search(r'reach8192=(\d+)', row).group(1)))
c = stats('/tmp/game2048-risk40-quality.log')
x = stats('/tmp/game2048-risk50early-quality.log')
print('quality control=', c, 'candidate=', x, 'ratio=', x[0] / c[0])
assert x[0] / c[0] >= .97 and x[1] >= c[1] - 2 and x[2] >= c[2] - 2
PY
