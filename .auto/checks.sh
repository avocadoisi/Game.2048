#!/usr/bin/env bash
# Screen gate: a larger mid-depth share must not degrade the model the screen produces.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false
zig build test-nn -Dslow-tests=false -Dnn-simd
c=/tmp/game2048-share-p20.bin
x=/tmp/game2048-share-p28.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$c" && -f "$d" ]]
if [[ ! -f "$x" ]]; then
  echo "candidate arm not trained yet: baseline run, paired gate skipped"
  exit 0
fi
for bin in "$c" "$x"; do
  tag=$(basename "$bin" .bin)
  zig build nn -Doptimize=ReleaseFast -- 0 20 27900 0 2 riskmix 30 "$bin" 1 - "$d" 1 2 2>&1 | tee "/tmp/game2048-share-$tag.log"
done
python3 - <<'PY'
import re
def read(p):
    line = next(x for x in open(p) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', line).group(1)),
            int(re.search(r'reach4096=(\d+)', line).group(1)),
            int(re.search(r'reach8192=(\d+)', line).group(1)))
c = read('/tmp/game2048-share-game2048-share-p20.log')
n = read('/tmp/game2048-share-game2048-share-p28.log')
print('20% share', c[0], c[1], c[2])
print('28% share', n[0], n[1], n[2])
ratio = n[0] / c[0]
print('ratio', round(ratio, 6))
assert ratio >= 0.97, 'score ratio below 0.97'
assert n[1] >= c[1] - 2, 'reach4096 regression'
assert n[2] >= c[2] - 2, 'reach8192 regression'
PY
