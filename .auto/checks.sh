#!/usr/bin/env bash
# Screen gate: fast tests, then both produced models on one untouched 20-game 2-ply holdout.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
zig build test-nn -Dslow-tests=false -Dnn-simd
zig build test-nn-main -Dslow-tests=false
d=/tmp/game2048-risk-v1.dmp
s=/tmp/game2048-shallow-v1.dmp
c=/tmp/game2048-screen-adopted.bin
x=/tmp/game2048-screen-shallow35.bin
[[ -f "$c" && -f "$d" && -f "$s" ]]
# The baseline arm trains only the control model; the paired gate needs both, so it runs on the
# candidate arm's run instead of failing the baseline.
if [[ ! -f "$x" ]]; then
  echo "candidate arm not trained yet: baseline run, paired gate skipped"
  exit 0
fi
zig build nn -Doptimize=ReleaseFast -- 0 20 26200 0 2 riskmix 30 "$c" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-screen-adopted-quality.log
zig build nn -Doptimize=ReleaseFast -- 0 20 26200 0 2 riskmix 30 "$x" 1 - "$d" 40 2 2>&1 | tee /tmp/game2048-screen-shallow35-quality.log
python3 - <<'PY'
import re
def read(path):
    line = next(x for x in open(path) if x.startswith('nn 2-ply'))
    return (float(re.search(r'avg score=([0-9.]+)', line).group(1)),
            int(re.search(r'reach4096=(\d+)', line).group(1)),
            int(re.search(r'reach8192=(\d+)', line).group(1)))
cs, c4, c8 = read('/tmp/game2048-screen-adopted-quality.log')
xs, x4, x8 = read('/tmp/game2048-screen-shallow35-quality.log')
print(f'adopted   score {cs:.1f} reach4096 {c4}/20 reach8192 {c8}/20')
print(f'shallow35 score {xs:.1f} reach4096 {x4}/20 reach8192 {x8}/20')
print(f'ratio {xs/cs:.6f}')
assert xs / cs >= 0.97, 'score ratio below 0.97'
assert x4 >= c4 - 1, 'reach4096 fell'
assert x8 >= c8 - 1, 'reach8192 fell'
PY
