#!/usr/bin/env bash
# Gate for the two-half pool: produced model against the adopted shallow-only model, 160 games.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false
zig build test-nn -Dslow-tests=false -Dnn-simd
x=/tmp/game2048-band-full.bin
c=/tmp/game2048-canonical-shallow20.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$x" && -f "$c" && -f "$d" ]]
for bin in "$c" "$x"; do
  tag=$(basename "$bin" .bin)
  zig build nn -Doptimize=ReleaseFast -- 0 40 27400 0 4 riskmix 30 "$bin" 1 - "$d" 40 2 2>&1 | tee "/tmp/game2048-bandfull-$tag.log"
done
python3 - <<'PY'
import re
def read(p):
    line = next(x for x in open(p) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', line).group(1)),
            int(re.search(r'reach4096=(\d+)', line).group(1)),
            int(re.search(r'reach8192=(\d+)', line).group(1)))
c = read('/tmp/game2048-bandfull-game2048-canonical-shallow20.log')
n = read('/tmp/game2048-bandfull-game2048-band-full.log')
print('control  ', c[0], c[1], c[2])
print('two-half ', n[0], n[1], n[2])
ratio = n[0] / c[0]
print('ratio', round(ratio, 6))
assert ratio >= 0.97, 'score ratio below 0.97'
assert n[1] >= c[1] - 4, 'reach4096 regression'
assert n[2] >= c[2] - 4, 'reach8192 regression'
PY
