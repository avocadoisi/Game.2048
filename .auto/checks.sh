#!/usr/bin/env bash
# Screen gate: the two-half band must not degrade the trained model versus the shallow-only pool.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false
zig build test-nn -Dslow-tests=false -Dnn-simd
o=/tmp/game2048-band-old.bin
n=/tmp/game2048-band-both.bin
d=/tmp/game2048-risk-v1.dmp
[[ -f "$o" && -f "$d" ]]
if [[ ! -f "$n" ]]; then
  echo "candidate arm not trained yet: baseline run, paired gate skipped"
  exit 0
fi
for bin in "$o" "$n"; do
  tag=$(basename "$bin" .bin)
  zig build nn -Doptimize=ReleaseFast -- 0 20 26900 0 2 riskmix 30 "$bin" 1 - "$d" 1 2 2>&1 | tee "/tmp/game2048-band-$tag.log"
done
python3 - <<'PY'
import re
def read(p):
    line = next(x for x in open(p) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', line).group(1)),
            int(re.search(r'reach4096=(\d+)', line).group(1)),
            int(re.search(r'reach8192=(\d+)', line).group(1)))
o = read('/tmp/game2048-band-game2048-band-old.log')
n = read('/tmp/game2048-band-game2048-band-both.log')
print('shallow-only', o[0], o[1], o[2])
print('both halves ', n[0], n[1], n[2])
ratio = n[0] / o[0]
print('ratio', round(ratio, 6))
assert ratio >= 0.97, 'score ratio below 0.97'
assert n[1] >= o[1] - 2, 'reach4096 regression'
assert n[2] >= o[2] - 2, 'reach8192 regression'
PY
