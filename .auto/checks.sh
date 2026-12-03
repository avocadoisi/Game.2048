#!/usr/bin/env bash
# Screen gate: leaning to the deeper half must not degrade the model the screen produces.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false
zig build test-nn -Dslow-tests=false -Dnn-simd
c=/tmp/game2048-lean-half.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$c" && -f "$d" ]]
# control is the same code with a count-proportional draw, measured in the previous run
ctl=/tmp/game2048-share-p20.bin
[[ -f "$ctl" ]]
for bin in "$ctl" "$c"; do
  tag=$(basename "$bin" .bin)
  zig build nn -Doptimize=ReleaseFast -- 0 20 28000 0 2 riskmix 30 "$bin" 1 - "$d" 1 2 2>&1 | tee "/tmp/game2048-lean-$tag.log"
done
python3 - <<'PY'
import re
def read(p):
    line = next(x for x in open(p) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', line).group(1)),
            int(re.search(r'reach4096=(\d+)', line).group(1)),
            int(re.search(r'reach8192=(\d+)', line).group(1)))
c = read('/tmp/game2048-lean-game2048-share-p20.log')
n = read('/tmp/game2048-lean-game2048-lean-half.log')
print('50/50 halves', c[0], c[1], c[2])
print('leaned 6/8  ', n[0], n[1], n[2])
ratio = n[0] / c[0]
print('ratio', round(ratio, 6))
assert ratio >= 0.97, 'score ratio below 0.97'
assert n[1] >= c[1] - 2, 'reach4096 regression'
assert n[2] >= c[2] - 2, 'reach8192 regression'
PY
