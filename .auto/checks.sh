#!/usr/bin/env bash
# Gate: batch 8 must keep the trained model within reach of the batch-6 arm on a fresh holdout.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
c=/tmp/game2048-b8-control.bin
x=/tmp/game2048-b8-candidate.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$c" && -f "$x" ]]
zig build test-nn -Dslow-tests=false
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
for bin in "$c" "$x"; do
  tag=$(basename "$bin" .bin)
  zig build nn -Doptimize=ReleaseFast -- 0 40 28200 0 4 riskmix 30 "$bin" 1 - "$d" 40 2 2>&1 | tee "/tmp/game2048-b8-$tag.log"
done
python3 - <<'PY'
import re
def read(p):
    line = next(x for x in open(p) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', line).group(1)),
            int(re.search(r'reach4096=(\d+)', line).group(1)),
            int(re.search(r'reach8192=(\d+)', line).group(1)))
c = read('/tmp/game2048-b8-game2048-b8-control.log')
n = read('/tmp/game2048-b8-game2048-b8-candidate.log')
print('batch 6', c[0], c[1], c[2])
print('batch 8', n[0], n[1], n[2])
ratio = n[0] / c[0]
print('ratio', round(ratio, 6))
assert ratio >= 0.97, 'score ratio below 0.97'
assert n[1] >= c[1] - 4, 'reach4096 regression'
assert n[2] >= c[2] - 4, 'reach8192 regression'
PY
